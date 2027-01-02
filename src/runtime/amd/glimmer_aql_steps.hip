#include "glimmer_aql_steps.hpp"
using namespace uka::glimmer::gpu;
using namespace uka::glimmer::gpu::chain;
// ROCm OCKL operations use the global address space for HSA queues.
// A single 256-thread workgroup submits on a dedicated multi-producer
// queue. Its next invocation is ordered after the target commit.
using queue_ptr = __attribute__((address_space(1))) hsa_queue_t*;

extern "C" __device__ uint64_t __ockl_hsa_queue_load_read_index(queue_ptr, int);
extern "C" __device__ uint64_t __ockl_hsa_queue_load_write_index(queue_ptr, int);
extern "C" __device__ uint64_t __ockl_hsa_queue_cas_write_index(queue_ptr, uint64_t, uint64_t, int);
extern "C" __device__ void __ockl_hsa_signal_store(uint64_t, int64_t, int);

extern "C" __global__ void uka_step_done(Program* p) { p->finished = 1; }

extern "C" __global__ __launch_bounds__(256) void uka_publish_step(Program* p) {
    __shared__ uint64_t start;
    __shared__ Path path;
    queue_ptr q = (queue_ptr)p->queue;
    const int tid = threadIdx.x;
    if (!tid) {
        start = __ockl_hsa_queue_load_write_index(q, __ATOMIC_ACQUIRE);
        const uint64_t read = __ockl_hsa_queue_load_read_index(q, __ATOMIC_ACQUIRE);
        int slot = p->route->next;
        if (slot < 0 || slot > spec::stop || p->remaining > p->limit || p->limit > 256) {
            p->route->error = 11;
        }
        if (p->route->error || !p->remaining) slot = spec::stop;
        path = p->paths[slot];
        if (!path.list || !path.count || path.count > q->size / 2 || read > start ||
            start - read > q->size - path.count) {
            p->route->error = 12;
            path = p->paths[spec::stop];
            if (read > start || start - read >= q->size) path.count = 0;
        } else if (slot != spec::stop)
            --p->remaining;
        if (path.count && __ockl_hsa_queue_cas_write_index(q, start, start + path.count,
                                                           __ATOMIC_ACQ_REL) != start) {
            p->route->error = 13;
            path.count = 0;
        }
    }
    __syncthreads();
    if (!path.count) return; // fail closed under the host-side deadline
    auto* ring = static_cast<hsa_kernel_dispatch_packet_t*>(q->base_address);
    for (unsigned j = tid; j < path.count; j += blockDim.x) {
        const auto* src = path.list + j;
        auto* dst = ring + ((start + j) & (q->size - 1));
        // Publish the header last. The other 60 bytes include the
        // prevalidated object, grid dimensions and kernarg pointer.
        __builtin_memcpy(reinterpret_cast<char*>(dst) + 4, reinterpret_cast<const char*>(src) + 4,
                         60);
        uint32_t first;
        __builtin_memcpy(&first, src, 4);
        __atomic_store_n(reinterpret_cast<uint32_t*>(dst), first, __ATOMIC_RELEASE);
    }
    // Wait for all packet headers before ringing the HSA doorbell.
    __threadfence_system();
    __syncthreads();
    if (!tid) {
        const uint64_t end = start + path.count;
        __ockl_hsa_signal_store(q->doorbell_signal.handle, end - 1, __ATOMIC_RELEASE);
    }
}
