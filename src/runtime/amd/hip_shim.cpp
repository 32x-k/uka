// HIP host-API replacement backed by the direct KFD/PM4 native runtime.
// This translation unit is linked only into uka-native; the production HIP
// binary continues to use libamdhip64 unchanged.

#include "readback_stats.hpp"
#include "native.hpp"
#include "hcq_template.hpp"

#include <hip/hip_runtime_api.h>

// After the HIP host types: a section records the stream handles the model
// passed to the shim.
#include "native_direct_section.hpp"
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

extern "C" void uka_native_memset_kernel(std::byte*, uint32_t, uint64_t);
extern "C" void uka_native_memcpy_kernel(std::byte*, const std::byte*, uint64_t);
extern "C" void uka_native_memcpy_2d_kernel(std::byte*, const std::byte*, uint64_t,
                                            uint64_t, uint64_t, uint64_t);
extern "C" void uka_native_perf_dump(int generated_tokens);
#ifdef UKA_NANO_ACCESS
std::string_view nano_kernel_access(const void* function);
#endif

namespace {

using uka::amd::KernelImage;
using uka::amd::MemoryDomain;
using uka::amd::NativeAllocation;
using uka::amd::NativeDevice;
using uka::amd::NativeQueue;
using uka::amd::NativeSdmaQueue;
using uka::amd::NativeHcqChain;
using uka::amd::HcqChainStep;
using uka::amd::HcqReplayStep;
using uka::amd::Recorder;

constexpr auto kWaitTimeout = std::chrono::milliseconds(30000);

thread_local hipError_t tls_last_error = hipSuccess;
thread_local std::string tls_error_text;
thread_local dim3 tls_config_grid{1, 1, 1};
thread_local dim3 tls_config_block{1, 1, 1};
thread_local size_t tls_config_shared = 0;
thread_local hipStream_t tls_config_stream = nullptr;

hipError_t fail(hipError_t code, const char* message) {
    tls_last_error = code;
    tls_error_text = message ? message : "native HIP shim error";
    return code;
}

hipError_t fail_exception(hipError_t code, const char* operation, const std::exception& e) {
    tls_error_text = std::string(operation) + ": " + e.what();
    tls_last_error = code;
    return code;
}

struct ModuleImage {
    struct FunctionRecord {
        std::string name;
    };
    std::vector<std::byte> fat_binary;
    std::unordered_map<std::string, std::vector<std::byte>> hsaco;
    std::unordered_map<std::string, std::unique_ptr<uka::amd::HsacoModule>> parsed;
    std::unordered_map<const void*, std::string> kernel_names;
    std::unordered_map<std::string, std::unique_ptr<FunctionRecord>> functions;
    std::unordered_map<std::string, std::unordered_map<std::string, std::unique_ptr<KernelImage>>> kernels;
};

struct AllocationRecord {
    std::unique_ptr<NativeAllocation> allocation;
    size_t requested_bytes = 0;
    bool host = false;
    bool shared = false;
    bool registration = false;
    int device = -1;
    size_t registration_offset = 0;
    // A new allocation at the same VA must not revive a captured copy.
    std::shared_ptr<int> lifetime = std::make_shared<int>(0);
    // Identity the direct binding carries: a fresh id per allocation and the
    // epoch of the address space it was created in. Both are stamped when the
    // record is inserted, never inferred from the address.
    uint64_t id = 0, epoch = 0;
};

struct StreamState {
    int device = 0;
    int queue_index = -1;
    bool capturing = false;
    bool capture_invalid = false;
    std::vector<struct ShimGraphNode*> capture_nodes;
    uka::amd::NativeFence copy_dependency;
};

struct EventState {
    uint64_t fence = 0;
    int device = -1;
    NativeQueue* queue = nullptr;
    uka::amd::NativeFence token;
    uka::amd::NativeFence sdma_token;
    bool recorded = false;
    bool timing = true;
    std::chrono::steady_clock::time_point stamp{};
};

struct CopyRows {
    uint64_t count = 1, dpitch = 0, spitch = 0;
    static constexpr unsigned threads = 128;
    dim3 grid(size_t width) const {
        constexpr size_t tile = threads * 16;
        return dim3(unsigned(std::min<size_t>(1 + (width - 1) / tile, 256)),
                    unsigned(std::min<uint64_t>(count, 65535)));
    }
};

struct ShimGraphNode {
    bool origin = false;
    enum class Kind { kernel, copy, memset, write_value, wait_value, event_record, event_wait } kind = Kind::kernel;
    int device = 0;
    hipStream_t stream = nullptr;
    hipEvent_t event = nullptr;
    const KernelImage* kernel = nullptr;
    const void* function = nullptr;
    std::vector<std::vector<std::byte>> values;
    std::vector<void*> params;
    std::array<uint32_t, 3> groups{1, 1, 1};
    std::array<uint32_t, 3> threads{1, 1, 1};
    uint32_t dynamic_lds = 0;
    void* copy_dst = nullptr;
    const void* copy_src = nullptr;
    size_t copy_bytes = 0;
    CopyRows copy_rows;
    std::vector<std::weak_ptr<int>> copy_allocations;
    int memset_value = 0;
    uint32_t value32 = 0;
    uint32_t wait_flags = 0;
    uint32_t wait_mask = UINT32_MAX;

    ShimGraphNode() = default;
    ShimGraphNode(const ShimGraphNode& other) { *this = other; }
    ShimGraphNode& operator=(const ShimGraphNode& other) {
        if (this == &other) return *this;
        kind = other.kind;
        origin = other.origin;
        device = other.device;
        stream = other.stream;
        event = other.event;
        kernel = other.kernel;
        function = other.function;
        values = other.values;
        groups = other.groups;
        threads = other.threads;
        dynamic_lds = other.dynamic_lds;
        copy_dst = other.copy_dst;
        copy_src = other.copy_src;
        copy_bytes = other.copy_bytes;
        copy_rows = other.copy_rows;
        copy_allocations = other.copy_allocations;
        memset_value = other.memset_value;
        value32 = other.value32;
        wait_flags = other.wait_flags;
        wait_mask = other.wait_mask;
        params.assign(values.size(), nullptr);
        for (size_t i = 0; i < values.size(); ++i)
            params[i] = values[i].data();
        // kernelParams repointed by hipGraphExecKernelNodeSetParams are part of
        // the executable node's semantic state and must be preserved.
        if (other.params.size() == params.size()) {
            for (size_t i = 0; i < params.size(); ++i) {
                const bool owned = other.params[i] >= static_cast<const void*>(other.values[i].data()) &&
                    other.params[i] < static_cast<const void*>(other.values[i].data() + other.values[i].size());
                if (!owned) params[i] = other.params[i];
            }
        }
        return *this;
    }

    void refresh_values() {
        for (size_t i = 0; i < values.size() && i < params.size(); ++i) {
            if (params[i] && params[i] != values[i].data())
                std::memcpy(values[i].data(), params[i], values[i].size());
        }
    }
};

struct ShimGraph {
    int device = 0;
    std::vector<std::unique_ptr<ShimGraphNode>> nodes;
};

struct ShimHcqBatch {
    std::vector<size_t> node_indices;
    std::vector<std::unique_ptr<KernelImage>> images;
    std::unique_ptr<NativeHcqChain> chain;
    std::vector<std::vector<uint64_t>> arguments;
    std::vector<HcqReplayStep> updates;
};

struct ShimGraphExec {
    int device = 0;
    std::vector<std::unique_ptr<ShimGraphNode>> nodes;
    std::unordered_map<hipGraphNode_t, size_t> source_index;
    std::vector<ShimHcqBatch> hcq_batches;
    std::vector<std::weak_ptr<int>> copy_allocations;
    NativeQueue* hcq_queue = nullptr;
    bool hcq_attempted = false;
    bool hcq_active = false;
    bool fixed_ib = false;
};

struct DeviceContext {
    int ordinal = -1;
    uint32_t arch_version = 0;
    std::string arch_name;
    std::string device_name;
    std::filesystem::path node;
    size_t memory_bytes = 0;
    int cu_count = 0;
    bool integrated = false;
    std::unique_ptr<NativeDevice> device;
    std::unique_ptr<NativeQueue> queue;
    std::unique_ptr<uka::amd::NativeSdmaQueue> sdma;
    std::vector<std::unique_ptr<NativeQueue>> stream_queues;
    // Events may outlive a stream. Keep each queue and its fence timeline
    // intact, recycling only the one-based indices of fully drained queues.
    std::vector<int> idle_stream_queues;
    uka::amd::NativeFence sdma_latest;
    std::unique_ptr<NativeAllocation> readback_stage;
    // Nonzero and unique per device: the direct binding identifies an owner by
    // (device, context, epoch), never by the KFD node or the ordinal alone.
    uint64_t context_id = 0;
    bool init_attempted = false;
    std::string init_error;
};

struct State {
    std::mutex mutex;
    Recorder recorder;
    std::vector<DeviceContext> devices;
    bool discovery_attempted = false;
    bool device_objects_attempted = false;
    std::string init_error;

    std::unordered_map<void**, std::shared_ptr<ModuleImage>> modules;
    std::unordered_map<hipModule_t, std::shared_ptr<ModuleImage>> driver_modules;
    std::unordered_map<const void*, std::shared_ptr<ModuleImage>> kernel_module;
    // __hipRegisterVar records the host shadow variable, the module it lives in
    // and the ELF symbol name, so hipMemcpyToSymbol can resolve a GPU address.
    struct DeviceVar {
        std::shared_ptr<ModuleImage> module;
        std::string name;
        size_t bytes = 0;
    };
    std::unordered_map<const void*, DeviceVar> device_vars;
    std::unordered_map<void*, AllocationRecord> allocations;
    std::unordered_map<hipStream_t, std::unique_ptr<StreamState>> streams;
    std::unordered_map<hipEvent_t, std::unique_ptr<EventState>> events;
    std::unordered_map<std::string, uint64_t> kernel_launch_counts;
    // N5: the model section bracket. `allocation_epoch` is bumped whenever the
    // address space changes, so a binding built against the previous one is
    // rejected instead of resolving a stale pointer.
    uka::amd::direct::SectionState section;
    uint64_t allocation_epoch = 1;
    uint64_t allocation_ids = 0;
    uint64_t section_plan_ids = 0;
    std::unordered_map<std::string, uint64_t> section_kernel_ids;
    // Two page-sized device buffers per GPU stand in for the buffers a
    // dispatch's views name. They are the section's own, so the allocation
    // table is never asked about a pointer the model did not allocate.
    // Two stand-in buffers per device. The binding refuses a dispatch whose
    // output view names the same allocation as its weights view, so the weight
    // tile a section stands on must not share bytes with the argument views.
    struct SectionToken {
        std::array<std::unique_ptr<uka::amd::NativeAllocation>, 2> allocation;
        uka::amd::MemoryDomain domain = uka::amd::MemoryDomain::gtt;
        std::array<uint64_t, 2> id{}, va{};
        uint64_t epoch = 0;
    };
    std::array<SectionToken, 2> section_token;
    // The first fact that refused a section's binding, for the perf report.
    std::string section_error;
    std::unordered_map<hipGraph_t, std::unique_ptr<ShimGraph>> graphs;
    std::unordered_map<hipGraphExec_t, std::unique_ptr<ShimGraphExec>> execs;
    std::array<StreamState, 2> default_streams;
    // Cross-device copies of two device-local allocations bounce through a
    // shim-owned shared GTT surface: D2H on the source card's SDMA queue, H2D
    // on the destination card's, the second half waiting in hardware on the
    // first half's fence. A slot's own last-use fence orders its next use, so
    // neither device is drained and no host memcpy touches the payload.
    struct BounceSlot {
        std::unique_ptr<uka::amd::NativeAllocation> allocation;
        uka::amd::NativeFence fence;
        int device = -1; // whose SDMA timeline `fence` belongs to
    };
    std::vector<BounceSlot> bounce;
    size_t bounce_bytes = 0;
    size_t bounce_next = 0;
    // The null stream denotes a different default stream on each GPU.
    // Keep the original owner even when capture switches devices.
    StreamState* capture_owner = nullptr;
    const bool debug = std::getenv("UKA_NATIVE_DEBUG") != nullptr;
    uint64_t launch_count = 0;
};

struct NativePerf {
    uint64_t copies = 0, copy_bytes = 0, memsets = 0, memset_bytes = 0, write_values = 0;
    double copy_wait_ms = 0, copy_cpu_ms = 0, memset_wait_ms = 0, memset_cpu_ms = 0;
    // Peer copies that took the asynchronous bounce path, and the only host
    // wait it can still need: reusing a bounce slot whose previous reader has
    // not retired yet.
    uint64_t bounce_copies = 0, bounce_bytes = 0;
    double copy_slot_wait_ms = 0;
    // Copies that fell through to the host memcpy, by hipMemcpyKind, with the
    // full device drain they paid for. Indexed by kind so a drain is
    // attributable to the transfers that caused it instead of only being
    // visible in the total.
    uka::amd::detail::DependencyStats dependencies0;
    uka::amd::ReadbackStats readback;
    uint64_t fallback_copies[5] = {};
    double fallback_wait_ms[5] = {};
    double fallback_cpu_ms[5] = {};
    double write_value_wait_ms = 0;
    uint64_t direct_kernels = 0, graph_pm4_nodes = 0;
    // N5 model sections: issued directly, replayed through the shim because the
    // bracket or the binding refused it, and the drains either path paid.
    uint64_t direct_sections = 0, direct_section_fallbacks = 0;
    uint64_t direct_section_dispatches = 0, direct_section_copies = 0;
    uint64_t direct_section_drains = 0;
    double direct_submit_ms = 0, graph_pm4_submit_ms = 0;
    uint64_t graph_launches = 0, graph_nodes = 0, hcq_graph_launches = 0;
    uint64_t hcq_batches = 0, hcq_steps = 0;
    double graph_launch_ms = 0, hcq_replay_ms = 0;
    uint64_t stream_syncs = 0, device_syncs = 0, event_syncs = 0, event_queries = 0;
    uint64_t queue_submitted0 = 0, ring_waits0 = 0, slot_waits0 = 0;
    uint64_t host_waits0 = 0, host_wait_ns0 = 0;
    uint64_t empty_submits0 = 0;
    uint64_t gpu_idle_ns0 = 0, gpu_busy_ns0 = 0, gpu_wait_ns0 = 0;
    uint64_t gpu_gaps0 = 0, gpu_stamp_errors0 = 0, gpu_stamp_dropped0 = 0;
    // Host clock at the window start, so a GPU-clock window can be checked
    // against the host's own decode wall time instead of being trusted alone.
    uint64_t reset_at_ns = 0;
    // Diagnostic: H2D copies grouped by size bucket (log2 of bytes).
    std::array<uint64_t, 32> h2d_buckets{};
    uint64_t h2d_total = 0;
    // Set by the first dump of a window. uka_native_perf_reset() replaces the
    // whole struct, which is what opens the next window.
    bool dumped = false;
};

NativePerf& perf() {
    static NativePerf* p = new NativePerf();
    return *p;
}

bool perf_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("UKA_NATIVE_PERF");
        if (!env || env[0] == '0') return false;
        // A standalone binary (uka-nano-generate-native) has no place to call
        // the dump, so the counters are printed at exit instead. The server
        // still calls uka_native_perf_dump() itself and prints twice.
        static const bool at_exit = [] {
            std::atexit([] { uka_native_perf_dump(0); });
            return true;
        }();
        (void)at_exit;
        return true;
    }();
    return enabled;
}

double perf_now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

State& state() {
    static State* s = new State();
    return *s;
}

// N5: defined with the section implementation below. Declared here because every
// global drain has to close the bracket first: a recorded command is not on a
// queue yet, so draining without closing would retire a partial layer.
void section_close_locked(State& s, const char* why);

// Allocation identity the direct binding carries.
void stamp_allocation_locked(State& s, AllocationRecord& record) {
    record.id = ++s.allocation_ids;
    record.epoch = s.allocation_epoch;
}

thread_local int tls_current_device = 0;

void discover_devices_locked(State& s) {
    if (s.discovery_attempted) return;
    s.discovery_attempted = true;
    struct Spec {
        uint32_t version;
        const char* arch;
        const char* name;
        size_t memory;
        int cu;
        bool integrated;
    };
    constexpr Spec specs[] = {
        {120001, "gfx1201", "AMD Radeon AI PRO R9700 (native KFD)", 32ull << 30, 64, false},
        {110501, "gfx1151", "AMD Radeon 8060S (native KFD)", 96ull << 30, 40, true},
    };
    for (const auto& spec : specs) {
        try {
            DeviceContext ctx;
            ctx.ordinal = static_cast<int>(s.devices.size());
            ctx.context_id = uint64_t(ctx.ordinal) + 1;
            ctx.arch_version = spec.version;
            ctx.arch_name = spec.arch;
            ctx.device_name = spec.name;
            ctx.memory_bytes = spec.memory;
            ctx.cu_count = spec.cu;
            ctx.integrated = spec.integrated;
            ctx.node = uka::amd::find_native_node(spec.version);
            s.devices.push_back(std::move(ctx));
        } catch (const std::exception&) {
            // Absent architectures are ordinary on single-GPU systems. Duplicate or
            // malformed topology is reported when a device is actually initialized.
        }
    }
}

int device_count_locked(State& s) {
    discover_devices_locked(s);
    return static_cast<int>(s.devices.size());
}

bool valid_device_locked(State& s, int device) {
    return device >= 0 && device < device_count_locked(s);
}

bool ensure_device_objects_locked(State& s) {
    if (s.device_objects_attempted) {
        return std::ranges::all_of(s.devices, [](const DeviceContext& ctx) { return ctx.device != nullptr; });
    }
    s.device_objects_attempted = true;
    try {
        for (size_t i = 0; i < s.devices.size(); ++i) {
            auto& ctx = s.devices[i];
            if (i == 0) {
                ctx.device = std::make_unique<NativeDevice>(ctx.node, s.recorder);
            } else {
                ctx.device = std::make_unique<NativeDevice>(ctx.node, s.recorder, *s.devices[0].device);
            }
        }
        return true;
    } catch (const std::exception& e) {
        s.init_error = e.what();
        for (auto& ctx : s.devices) {
            ctx.device.reset();
            ctx.init_error = e.what();
        }
        return false;
    }
}

bool ensure_device_locked(State& s, int ordinal) {
    if (!valid_device_locked(s, ordinal)) {
        s.init_error = "invalid native device ordinal";
        return false;
    }
    auto& ctx = s.devices[ordinal];
    if (ctx.queue) return true;
    if (ctx.init_attempted) return false;
    ctx.init_attempted = true;
    if (!ensure_device_objects_locked(s)) {
        ctx.init_error = s.init_error;
        return false;
    }
    try {
        const NativeDevice* peer = nullptr;
        if (s.devices.size() > 1) {
            const int other = ordinal == 0 ? 1 : 0;
            peer = s.devices[other].device.get();
        }
        // Use the deepest slot table supported by the KFD runtime wrapper and
        // a large PM4 ring so graph replay does not stall on every dispatch.
        // Timelines live in shared system memory so WAIT_REG_MEM can synchronize
        // the two compute queues without a CPU round trip.
        ctx.queue = std::make_unique<NativeQueue>(*ctx.device, 1024, 32768, 4, peer);
        ctx.sdma = std::make_unique<NativeSdmaQueue>(*ctx.device, peer);
        // The copy engine stamps a global counter and the compute queue stamps
        // the device's own clock, so the two windows are minutes apart. The
        // offset is measured once, bracketed by compute readings, and both
        // queues then share the compute rate. Without this the overlay would
        // report the gap between two epochs as GPU idle.
        if (const uint64_t hz = ctx.queue->probe_gpu_clock_hz()) {
            const uint64_t before = ctx.queue->probe_gpu_clock();
            const uint64_t own = ctx.sdma->probe_gpu_clock();
            const uint64_t after = ctx.queue->probe_gpu_clock();
            const uint64_t mid = before + (after - before) / 2;
            ctx.sdma->align_clock(mid, own, double(hz) / 1e9);
            std::fprintf(stderr,
                "[native-gpu-ts] gpu=%u sdma_offset_ms=%.3f bracket_us=%.3f "
                "compute_s=%.3f sdma_s=%.3f\n",
                ctx.queue->stats().gpu, (double(mid) - double(own)) / 1e6,
                double(after - before) / (double(hz) / 1e9) / 1e3,
                double(mid) / (double(hz) / 1e9) / 1e9,
                double(own) / (double(hz) / 1e9) / 1e9);
        }
        return true;
    } catch (const std::exception& e) {
        ctx.init_error = e.what();
        ctx.queue.reset();
        return false;
    }
}

DeviceContext& device_context_locked(State& s, int ordinal) {
    return s.devices.at(size_t(ordinal));
}

std::unique_ptr<NativeQueue> make_compute_queue_locked(State& s, int ordinal) {
    const NativeDevice* peer = nullptr;
    if (s.devices.size() > 1) {
        const int other = ordinal == 0 ? 1 : 0;
        peer = s.devices[other].device.get();
    }
    return std::make_unique<NativeQueue>(*device_context_locked(s, ordinal).device,
                                         1024, 32768, 4, peer);
}

// Intervals from two queues of one device are only unionable once they share an
// epoch and a rate, and they do not share either by default: the counter's
// absolute value is the machine uptime (~1e9 s), so a 2e-5 relative rate
// difference between two independent calibrations moves the epochs tens of
// seconds apart. Bracket the new queue's first reading with two readings on the
// device's reference queue and install the offset.
void align_queue_clock(DeviceContext& ctx, NativeQueue& queue) {
    if (!ctx.queue || &queue == ctx.queue.get()) return;
    const uint64_t hz = ctx.queue->probe_gpu_clock_hz();
    if (!hz) return;
    const uint64_t before = ctx.queue->probe_gpu_clock();
    const uint64_t own = queue.probe_gpu_clock();
    const uint64_t after = ctx.queue->probe_gpu_clock();
    if (!own || !after) return;
    queue.align_clock(before + (after - before) / 2, own, double(hz) / 1e9);
}

NativeQueue& stream_queue_locked(State& s, StreamState& ss) {
    auto& ctx = device_context_locked(s, ss.device);
    if (ss.queue_index < 0) {
        if (!ctx.idle_stream_queues.empty()) {
            ss.queue_index = ctx.idle_stream_queues.back();
            ctx.idle_stream_queues.pop_back();
        } else {
            ctx.stream_queues.push_back(make_compute_queue_locked(s, ss.device));
            ss.queue_index = static_cast<int>(ctx.stream_queues.size());
            align_queue_clock(ctx, *ctx.stream_queues.back());
        }
    }
    if (!ss.queue_index) return *ctx.queue;
    return *ctx.stream_queues.at(size_t(ss.queue_index - 1));
}

void wait_idle_queue(NativeQueue& queue) {
    const uint64_t fence = queue.last_submitted();
    if (fence) queue.wait(fence, kWaitTimeout);
}

void wait_idle_device_locked(DeviceContext& ctx) {
    if (!ctx.queue) return;
    wait_idle_queue(*ctx.queue);
    for (auto& queue : ctx.stream_queues)
        if (queue) wait_idle_queue(*queue);
    if (ctx.sdma && ctx.sdma_latest.value())
        ctx.sdma->wait(ctx.sdma_latest, kWaitTimeout);
}

void wait_idle_locked(State& s) {
    // A recorded command is not on a queue yet, so draining without closing the
    // bracket would retire a partial layer.
    section_close_locked(s, "drain");
    for (auto& ctx : s.devices) {
        if (ctx.device) wait_idle_device_locked(ctx);
    }
}

// A copy dependency retires on whichever copy engine ran the transfer, which
// for a cross-device bounce is the destination card's, not the card the stream
// belongs to. Await it on the queue that owns it (keeping its fault reporting)
// and poll the fence itself otherwise: both timelines live in GTT pages mapped
// into both VMs, so any component of this process can observe them.
void wait_copy_dependency_locked(DeviceContext& ctx, const uka::amd::NativeFence& fence) {
    if (!fence.value()) return;
    if (ctx.sdma && ctx.sdma->owns(fence)) {
        ctx.sdma->wait(fence, kWaitTimeout);
        return;
    }
    if (!fence.wait(kWaitTimeout)) throw std::runtime_error("native copy fence timeout");
}

bool copy_dependency_ready_locked(DeviceContext& ctx, const uka::amd::NativeFence& fence) {
    if (!fence.value()) return true;
    if (ctx.sdma && ctx.sdma->owns(fence)) return ctx.sdma->complete(fence);
    return fence.ready();
}

bool allocation_accessible(const AllocationRecord& record, int device) {
    return record.shared || record.device == device;
}

// A copy between two device-local allocations that live in different GPU VMs
// cannot be issued as one transfer: neither card's copy engine can address the
// other's VRAM, and `hipMalloc` has no peer-addressable form, so the shim cannot
// make an existing allocation reachable from the other card's VM. It used to
// fall through to a host memcpy behind a full drain of both devices, which
// measured 0.16 ms per exchange copy - about 0.65 ms per layer across the four
// copies a dispatched layer makes - and made the dispatched control plane 35 %
// slower than the host route it replaces. Bounce instead through a shim-owned
// shared GTT surface, which both VMs map at the same address: D2H on the source
// card's SDMA queue, H2D on the destination card's, and the second half ordered
// in hardware on the first half's fence.
//
// Slots are reused round-robin. A slot's own last-use fence orders the next
// D2H into it, so no slot can be overwritten while the previous H2D is still
// reading it. Only a payload that outgrows the slots retires them, and that is
// once per process at worst, because a model's exchange shapes are fixed.
// Four is enough to keep the round-robin ahead of the two SDMA queues, but the
// number is also the only lever that can tell "the peer copies are short of
// slots" apart from "the copies are waiting for compute". Raise it with
// UKA_NATIVE_BOUNCE_SLOTS to test that; the measurement, not the default,
// decides.
size_t bounce_slots() {
    static const size_t slots = [] {
        const char* text = std::getenv("UKA_NATIVE_BOUNCE_SLOTS");
        const long value = text ? std::strtol(text, nullptr, 10) : 0;
        if (value >= 2 && value <= 64) return size_t(value);
        return size_t(4);
    }();
    return slots;
}

State::BounceSlot& bounce_slot_locked(State& s, size_t bytes) {
    const size_t want = std::max<size_t>(4096, (bytes + 4095) & ~size_t(4095));
    if (!s.bounce.empty() && want > s.bounce_bytes) {
        // The live slots may still be in flight, so retire them through the
        // same conservative drain the free path uses before unmapping.
        wait_idle_locked(s);
        s.bounce.clear();
        s.bounce_bytes = 0;
    }
    if (s.bounce.empty()) {
        s.bounce.resize(bounce_slots());
        for (auto& slot : s.bounce) {
            slot.allocation = std::make_unique<uka::amd::NativeAllocation>(
                s.devices[0].device->allocate_shared_gtt(want, *s.devices[1].device));
            slot.fence = uka::amd::NativeFence{};
            slot.device = -1;
        }
        s.bounce_bytes = want;
        s.bounce_next = 0;
    }
    auto& slot = s.bounce[s.bounce_next];
    s.bounce_next = (s.bounce_next + 1) % s.bounce.size();
    return slot;
}

hipError_t synchronize_unlocked(State& s) {
    std::lock_guard lock(s.mutex);
    // This host wait drains both GPUs, including any capture participant.
    if (s.capture_owner) {
        s.capture_owner->capture_invalid = true;
        return hipErrorStreamCaptureUnsupported;
    }
    if (!valid_device_locked(s, tls_current_device))
        return fail(hipErrorInvalidDevice, "invalid current native device");
    if (!ensure_device_locked(s, tls_current_device))
        return fail(hipErrorNotInitialized, device_context_locked(s, tls_current_device).init_error.c_str());
    try {
        // The native shim exposes one compute queue per device. A conservative
        // drain of every initialized queue preserves ordering for cross-device
        // producers while remaining simple and fail-closed.
        wait_idle_locked(s);
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native queue wait", e);
    }
}

uint16_t as_u16(uint32_t v) { return static_cast<uint16_t>(v); }

void write_scalar(std::byte* dst, uint32_t value) {
    std::memcpy(dst, &value, sizeof(value));
}
void write_scalar16(std::byte* dst, uint16_t value) {
    std::memcpy(dst, &value, sizeof(value));
}

std::vector<std::byte> pack_kernel_arguments(
    const KernelImage& image, void* const* params, std::array<uint32_t, 3> groups,
    std::array<uint32_t, 3> threads, uint32_t dynamic_lds) {
    std::vector<std::byte> packed(image.kernarg_size);
    size_t explicit_index = 0;
    for (const auto& arg : image.arguments) {
        if (arg.offset >= packed.size() || arg.size > packed.size() - arg.offset)
            throw std::runtime_error("kernel argument escapes HSACO kernarg segment");
        std::byte* dst = packed.data() + arg.offset;
        if (!arg.hidden) {
            if (!params || !params[explicit_index])
                throw std::runtime_error("missing explicit HIP kernel argument");
            std::memcpy(dst, params[explicit_index], arg.size);
            ++explicit_index;
            continue;
        }
        if (arg.kind == "hidden_block_count_x") write_scalar(dst, groups[0]);
        else if (arg.kind == "hidden_block_count_y") write_scalar(dst, groups[1]);
        else if (arg.kind == "hidden_block_count_z") write_scalar(dst, groups[2]);
        else if (arg.kind == "hidden_group_size_x") write_scalar16(dst, as_u16(threads[0]));
        else if (arg.kind == "hidden_group_size_y") write_scalar16(dst, as_u16(threads[1]));
        else if (arg.kind == "hidden_group_size_z") write_scalar16(dst, as_u16(threads[2]));
        else if (arg.kind == "hidden_grid_dims") {
            const uint16_t dims = 1 + uint16_t(groups[1] * threads[1] != 1) +
                                  uint16_t(groups[2] * threads[2] != 1);
            write_scalar16(dst, dims);
        }
        else if (arg.kind == "hidden_dynamic_lds_size") write_scalar(dst, dynamic_lds);
        // Remainder/global-offset/printf-like fields intentionally stay zero.
    }
    if (explicit_index != image.explicit_argument_count)
        throw std::runtime_error("HIP kernel explicit argument count mismatch");
    return packed;
}

std::vector<std::byte> extract_hsaco(const void* bundle, const char* arch);

const KernelImage& kernel_image_locked(State& s, const void* function, int device) {
    auto module_it = s.kernel_module.find(function);
    if (module_it == s.kernel_module.end())
        throw std::runtime_error("unregistered HIP kernel function");
    ModuleImage& module = *module_it->second;
    const std::string& name = module.kernel_names.at(function);
    const auto& arch = device_context_locked(s, device).arch_name;
    auto hsaco_it = module.hsaco.find(arch);
    if (hsaco_it == module.hsaco.end())
        throw std::runtime_error("embedded HSACO for " + arch + " not found");
    auto& per_arch = module.kernels[arch];
    auto loaded = per_arch.find(name);
    if (loaded != per_arch.end()) return *loaded->second;
    auto& parsed = module.parsed[arch];
    if (!parsed) parsed = std::make_unique<uka::amd::HsacoModule>(hsaco_it->second, arch);
    auto image = std::make_unique<KernelImage>(parsed->load(name));
    const KernelImage& ref = *image;
    per_arch.emplace(name, std::move(image));
    return ref;
}

StreamState& stream_state_locked(State& s, hipStream_t stream) {
    if (!stream) {
        const int device = valid_device_locked(s, tls_current_device) ? tls_current_device : 0;
        auto& result = s.default_streams[device];
        result.device = device;
        result.queue_index = 0;
        return result;
    }
    auto it = s.streams.find(stream);
    if (it == s.streams.end()) throw std::runtime_error("invalid HIP stream");
    return *it->second;
}

bool capture_active_locked(const State& s) {
    return s.capture_owner != nullptr;
}

StreamState& capture_state_locked(State& s) {
    return *s.capture_owner;
}

void push_capture_node_locked(State& s, std::unique_ptr<ShimGraphNode> node) {
    capture_state_locked(s).capture_nodes.push_back(node.release());
}


bool reject_captured_stream_locked(State& s, hipStream_t stream, const StreamState& ss) {
    if (!capture_active_locked(s)) return false;
    auto& capture = capture_state_locked(s);
    if (!ss.capturing && !std::ranges::any_of(capture.capture_nodes, [&](const auto* node) {
            return node->stream == stream && node->device == ss.device;
        })) return false;
    capture.capture_invalid = true;
    return true;
}

// A captured record represents future work. Its old fence says nothing
// about the data a host consumer would read during capture.
bool reject_captured_event_locked(State& s, hipEvent_t event) {
    if (!capture_active_locked(s)) return false;
    auto& capture = capture_state_locked(s);
    for (const auto* node : capture.capture_nodes) {
        if (node->kind == ShimGraphNode::Kind::event_record && node->event == event) {
            capture.capture_invalid = true;
            return true;
        }
    }
    return false;
}

AllocationRecord* allocation_containing_locked(State& s, const void* ptr) {
    if (!ptr) return nullptr;
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    for (auto& [base, record] : s.allocations) {
        if (!record.allocation) continue;
        const uint64_t va = record.allocation->va();
        const size_t size = record.allocation->size();
        if (address >= va && address - va < size) return &record;
    }
    return nullptr;
}

bool valid_range(const AllocationRecord* record, const void* ptr, size_t bytes) {
    if (!ptr) return false;
    if (!record) return true; // pageable host memory
    const uintptr_t begin = record->allocation->va() + record->registration_offset;
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    if (address < begin) return false;
    const size_t offset = address - begin;
    return offset <= record->requested_bytes && bytes <= record->requested_bytes - offset;
}

// Use the entire owning allocation for each direct pointer. This overstates
// aliasing for suballocations but cannot miss an overlap. An empty span is an
// opaque dispatch, including every unrecognized or indirect argument layout.
std::span<const uka::amd::detail::Region> kernel_regions(
    State& s, int device, uint32_t arch, const void* function, const KernelImage& image,
    std::span<const std::byte> packed, std::span<uka::amd::detail::Region> storage) {
    using namespace uka::amd::detail;
    std::string_view layout;
    if (function == reinterpret_cast<const void*>(&uka_native_memcpy_kernel))
        layout = "wr-";
    else if (function == reinterpret_cast<const void*>(&uka_native_memcpy_2d_kernel))
        layout = "wr----";
    else if (function == reinterpret_cast<const void*>(&uka_native_memset_kernel))
        layout = "w--";
#ifdef UKA_NANO_ACCESS
    else
        layout = nano_kernel_access(function);
#endif
    if (layout.empty()) return {};
    size_t count = 0;
    for (const auto& arg : image.arguments) {
        if (arg.hidden) continue;
        if (layout.empty()) return {};
        const char mode = layout.front();
        layout.remove_prefix(1);
        if (mode == '-' && arg.kind == "by_value") continue;
        if ((mode != 'r' && mode != 'w' && mode != 'm') ||
            arg.kind != "global_buffer" || arg.size != sizeof(uintptr_t) ||
            arg.offset > packed.size() || arg.size > packed.size() - arg.offset ||
            count == storage.size()) return {};
        uintptr_t address;
        std::memcpy(&address, packed.data() + arg.offset, sizeof(address));
        const auto* ptr = reinterpret_cast<const void*>(address);
        const auto* record = allocation_containing_locked(s, ptr);
        if (!record || !valid_range(record, ptr, 1)) return {};
        const bool peer = record->shared || record->device != device;
        const bool host = record->host || record->registration || arch != 120001;
        storage[count++] = {
            record->allocation->va(), record->requested_bytes,
            mode == 'r' ? Access::read : mode == 'w' ? Access::write : Access::modify,
            peer ? Placement::shared : host ? Placement::host : Placement::local_vram,
            peer ? Producer::peer : host ? Producer::cpu : Producer::acquired};
    }
    if (!layout.empty()) return {};
    return storage.first(count);
}

uint64_t submit_kernel_with_dependency(State& s, DeviceContext& ctx, StreamState& ss,
                                       const KernelImage& image,
                                       std::span<const std::byte> packed,
                                       std::array<uint32_t, 3> groups,
                                       std::array<uint32_t, 3> threads,
                                       const void* function = nullptr) {
    auto& queue = stream_queue_locked(s, ss);
    if (ss.copy_dependency.value()) {
        const auto fence = queue.submit_after_bytes(
            ss.copy_dependency, image, packed, groups, threads, kWaitTimeout);
        // The compute queue itself now carries the dependency forward. Keeping
        // the token would make every later kernel redundantly wait on the same
        // already-ordered SDMA epoch.
        ss.copy_dependency = uka::amd::NativeFence{};
        return fence;
    }
    std::array<uka::amd::detail::Region, 4> storage;
    const auto regions = queue.tracks_dependencies()
        ? kernel_regions(s, ss.device, ctx.arch_version, function, image, packed, storage)
        : std::span<const uka::amd::detail::Region>{};
    return queue.submit_bytes(image, packed, groups, threads, kWaitTimeout, 0, regions);
}

std::byte* cpu_pointer_locked(State& s, const void* ptr) {
    AllocationRecord* record = allocation_containing_locked(s, ptr);
    if (!record) return nullptr;
    auto cpu = record->allocation->cpu();
    if (cpu.empty()) return nullptr;
    const uintptr_t offset = reinterpret_cast<uintptr_t>(ptr) - record->allocation->va();
    if (offset > cpu.size()) return nullptr;
    return cpu.data() + offset;
}

// ---------------------------------------------------------------------------
// N5: model sections.
//
// `hcp_finish` describes the 8060S's share of a dispatched MoE layer as a
// straight line of launches on one stream plus one DMA. A bracket records that
// line instead of submitting it, then binds the recorded commands to the N1-N4
// contract and issues them through NativeDirectBackend. The rules that keep
// this fail-closed live in native_direct_section.hpp; this half owns the
// translation from HIP calls to the typed binding.
//
// Nothing here is a placement decision. The commands, the geometry, the kernarg
// segments and the views are the ones the model already chose; the direct path
// changes who submits them and nothing else.

namespace nd = uka::amd::direct;
namespace hx = nano::hcp::exec;
namespace hf = nano::hcp::foundation;

// The section's own residency stamp. It names the bracket, not a layout: the
// placement it describes is the one the model already built.
constexpr uint64_t kSectionResidency = 0x4e35;
constexpr uint64_t kSectionTokenBytes = 128;
constexpr uint32_t kSectionViewCols = 64;

bool section_active_locked(const State& s) {
    return s.section.active && !s.section.passthrough;
}

// The one copy path the shim and a section replay share, so a replayed copy is
// the submission the original call would have made.
void issue_sdma_copy_locked(State& s, StreamState& ss, AllocationRecord* dst_record,
                            size_t dst_offset, const AllocationRecord* src_record,
                            size_t src_offset, size_t bytes, hipMemcpyKind kind,
                            bool synchronous) {
    auto& ctx = device_context_locked(s, ss.device);
    auto& queue = stream_queue_locked(s, ss);
    uka::amd::NativeFence dependency;
    const uint64_t compute_epoch = queue.last_submitted();
    if (compute_epoch) dependency = queue.published_fence(compute_epoch);
    // KFD GTT/UMA mappings can be write-combined. Make host payload stores
    // globally visible before the doorbell lets the copy engine consume them.
#if defined(__x86_64__) || defined(__i386__)
    if (kind == hipMemcpyHostToDevice) _mm_sfence();
#endif
    auto fence = ctx.sdma->copy(*src_record->allocation, src_offset,
                                *dst_record->allocation, dst_offset, bytes,
                                dependency, kWaitTimeout);
    ss.copy_dependency = fence;
    ctx.sdma_latest = fence;
    if (synchronous) {
        ctx.sdma->wait(fence, kWaitTimeout);
        ss.copy_dependency = uka::amd::NativeFence{};
    }
}

// Everything captured so far, submitted through the shim in the order the model
// issued it. A fallback and a rejected binding both end here, so either one
// leaves the GPU in exactly the state the shim path would have produced.
void section_replay_locked(State& s) {
    std::vector<uka::amd::direct::SectionOp> ops = std::move(s.section.ops);
    s.section.ops.clear();
    for (auto& op : ops) {
        auto& ss = stream_state_locked(s, op.stream);
        if (op.kind == uka::amd::direct::SectionOp::Kind::Dispatch) {
            auto& ctx = device_context_locked(s, op.device);
            submit_kernel_with_dependency(s, ctx, ss, *op.image, op.packed, op.groups,
                                          op.threads);
            continue;
        }
        auto* dst = allocation_containing_locked(s, op.destination);
        const auto* src = allocation_containing_locked(s, op.source);
        if (!dst || !src) continue;
        // The dependency is recomputed here, so it names the newest publication
        // of the same queue. That is a superset of the ordering the original
        // call would have taken and never a weaker one.
        issue_sdma_copy_locked(s, ss, dst, op.destination_offset, src,
                               op.source_offset, op.bytes, hipMemcpyDeviceToDevice,
                               false);
    }
}

bool section_capture_launch_locked(State& s, const StreamState& ss, hipStream_t stream,
                                   const KernelImage& image,
                                   std::span<const std::byte> packed,
                                   std::array<uint32_t, 3> groups,
                                   std::array<uint32_t, 3> threads) {
    if (!section_active_locked(s) || stream != s.section.stream ||
        ss.device != s.section.device)
        return false;
    uka::amd::direct::SectionOp op;
    op.kind = uka::amd::direct::SectionOp::Kind::Dispatch;
    op.stream = stream;
    op.device = ss.device;
    op.image = std::make_unique<KernelImage>(image);
    op.packed.assign(packed.begin(), packed.end());
    op.groups = groups;
    op.threads = threads;
    s.section.ops.push_back(std::move(op));
    return true;
}

bool section_capture_copy_locked(State& s, const StreamState& ss, hipStream_t stream,
                                 void* destination, size_t destination_offset,
                                 const void* source, size_t source_offset, size_t bytes) {
    if (!section_active_locked(s) || stream != s.section.stream ||
        ss.device != s.section.device)
        return false;
    uka::amd::direct::SectionOp op;
    op.kind = uka::amd::direct::SectionOp::Kind::Copy;
    op.stream = stream;
    op.device = ss.device;
    op.queue_device = ss.device;
    op.destination = destination;
    op.source = source;
    op.destination_offset = destination_offset;
    op.source_offset = source_offset;
    op.bytes = bytes;
    s.section.ops.push_back(std::move(op));
    return true;
}

// Live facts for one allocation, in the terms bind_direct() re-checks.
struct SectionMemory {
    nd::Memory facts{};
    uka::amd::NativeAllocation* allocation = nullptr;
};

bool section_memory_locked(State& s, const AllocationRecord& record, SectionMemory& out) {
    if (!record.allocation || !record.id || !record.epoch) return false;
    const int device = record.device;
    if (!valid_device_locked(s, device)) return false;
    const auto& ctx = device_context_locked(s, device);
    if (!ctx.context_id) return false;
    const uint64_t va = record.allocation->va();
    const uint64_t bytes = record.allocation->size();
    if (!va || !bytes) return false;
    const auto owner_device = device == 0 ? nd::Device::R9700 : nd::Device::Igpu;
    out.allocation = record.allocation.get();
    out.facts.owner = nd::Owner{owner_device, ctx.context_id, s.allocation_epoch};
    // Byte alignment: the binding proves the view's bytes are in range, not
    // that the model's buffer happened to be page aligned.
    out.facts.allocation = hf::Allocation{record.id, record.epoch, bytes, 1, owner_device};
    out.facts.domain = (record.shared || record.host || device != 0)
                           ? MemoryDomain::gtt
                           : MemoryDomain::visible_vram;
    out.facts.va = va;
    out.facts.mapped = {record.shared || device == 0, record.shared || device == 1};
    out.facts.retired = true;
    return out.facts.allocation.valid();
}

// The two small device buffers a dispatch's views name when its own arguments do
// not resolve. They belong to the section, so the allocation table is never
// asked about a pointer the model did not allocate.
bool section_token_locked(State& s, int device, State::SectionToken*& out) {
    if (device != 0 && device != 1) return false;
    auto& token = s.section_token[size_t(device)];
    if (token.allocation[0] && token.allocation[1]) {
        out = &token;
        return true;
    }
    if (!ensure_device_locked(s, device)) return false;
    auto& ctx = device_context_locked(s, device);
    const auto domain = ctx.arch_version == 120001 ? MemoryDomain::visible_vram
                                                   : MemoryDomain::gtt;
    for (size_t slot = 0; slot < token.allocation.size(); ++slot) {
        if (token.allocation[slot]) continue;
        auto allocation = std::make_unique<uka::amd::NativeAllocation>(
            ctx.device->allocate(kSectionTokenBytes, domain));
        const uint64_t va = allocation->va();
        if (!va) return false;
        token.va[slot] = va;
        token.id[slot] = 0x53450000ull + uint64_t(device) * 2 + slot + 1;
        token.allocation[slot] = std::move(allocation);
    }
    token.domain = domain;
    token.epoch = 1;
    out = &token;
    return true;
}

// Translate the recorded line into the typed binding. Returns false only when
// nothing was submitted; a submission that may have reached a queue throws.
bool section_issue_locked(State& s) {
    const auto bad = [&s](const char* w) {
        if (s.section_error.empty()) s.section_error = w;
        return false;
    };
    const auto& section = s.section;
    const int device = section.device;
    if (device != 0 && device != 1) return bad("section device");
    if (s.devices.size() != 2) return bad("device count");
    for (const auto& ctx : s.devices)
        if (!ctx.queue || !ctx.sdma || !ctx.context_id) return bad("device context");
    auto& ss = stream_state_locked(s, section.stream);
    if (ss.device != device) return bad("stream device");
    auto& queue = stream_queue_locked(s, ss);
    auto& own_ctx = device_context_locked(s, device);
    const int peer = device ? 0 : 1;

    // The recorded line is dispatches followed by a run of DMAs. The queue
    // contract carries one dependency per queue, so only the first copy takes
    // the edge out of the dispatches and the rest follow it on the same FIFO.
    std::vector<const uka::amd::direct::SectionOp*> dispatches, copies;
    for (const auto& op : section.ops) {
        if (op.kind == uka::amd::direct::SectionOp::Kind::Dispatch) {
            if (!copies.empty()) return bad("dispatch after copy");
            dispatches.push_back(&op);
        } else {
            copies.push_back(&op);
        }
    }
    if (dispatches.empty()) return bad("no dispatch recorded");

    const auto section_device = device == 0 ? nd::Device::R9700 : nd::Device::Igpu;
    const auto peer_device = peer == 0 ? nd::Device::R9700 : nd::Device::Igpu;
    const uint64_t epoch = s.allocation_epoch;
    const nd::Owner owner{section_device, own_ctx.context_id, epoch};
    const nd::Owner peer_owner{peer_device, device_context_locked(s, peer).context_id, epoch};
    const nd::Owner hot = device == 0 ? owner : peer_owner;
    const nd::Owner cold = device == 0 ? peer_owner : owner;
    const nd::Compute compute_handle{owner, uint64_t(ss.queue_index) + 1, epoch};
    const nd::Sdma sdma_handle{owner, 1, epoch};

    hf::Encoding encoding{};
    encoding.quant = hf::QuantFormat::Exl3Int8;
    encoding.metadata = 1;
    encoding.block_elements = 1;
    encoding.block_bytes = 1;

    State::SectionToken* token = nullptr;
    if (!section_token_locked(s, device, token)) return bad("token buffer");
    const auto token_memory_of = [&](size_t slot) {
        SectionMemory m{};
        m.allocation = token->allocation[slot].get();
        m.facts.owner = owner;
        m.facts.allocation =
            hf::Allocation{token->id[slot], token->epoch, kSectionTokenBytes, 1,
                           section_device};
        m.facts.domain = token->domain;
        m.facts.va = token->va[slot];
        m.facts.mapped = {device == 0, device == 1};
        m.facts.retired = m.facts.allocation.valid() && m.facts.va;
        return m;
    };
    const SectionMemory weights_memory = token_memory_of(0);
    const SectionMemory token_memory = token_memory_of(1);
    if (!weights_memory.facts.retired || !token_memory.facts.retired)
        return bad("token buffer");

    // A view names the allocation's own owner and domain, never the section's:
    // a pinned host buffer stays owned by the device that allocated it even when
    // the section runs on the other one, and the binding re-checks exactly that.
    const auto view_of = [&](const hf::Allocation& allocation, const nd::Owner& allocation_owner,
                             uint64_t offset, uint64_t cols, MemoryDomain domain) {
        hf::View v{};
        v.allocation = allocation;
        v.encoding = encoding;
        v.layout = hf::Layout::RowMajor;
        v.rows = 1;
        v.cols = uint32_t(cols);
        v.offset = offset;
        v.stride = cols;
        return nd::Buffer{allocation_owner, v, domain};
    };
    const auto weights_buffer = view_of(weights_memory.facts.allocation,
                                        weights_memory.facts.owner, 0, kSectionViewCols,
                                        weights_memory.facts.domain);
    const auto io_buffer = view_of(token_memory.facts.allocation, token_memory.facts.owner,
                                   0, kSectionViewCols, token_memory.facts.domain);
    if (!weights_buffer.view.payload() || !io_buffer.view.payload()) return bad("token view");

    struct SectionProgram {
        std::vector<nd::Operation> operations;
        std::vector<nd::FenceDep> dependencies;
        std::vector<nd::NativeQueueRef> compute;
        std::vector<nd::NativeSdmaRef> sdma;
        std::vector<nd::NativeAllocationRef> allocations;
        std::vector<nd::NativeFenceRef> fences;
        std::vector<nd::DirectLaunch> launches;
        hf::Registry registry;
        hx::Subplan plan;
        hx::RuntimeFacts facts;
    } program;

    program.facts.model = nano::hcp::Model::Exl3Int8;
    program.facts.quant = hf::QuantFormat::Exl3Int8;
    program.facts.plan_abi = 1;
    program.facts.workload = nano::hcp::Workload::Plain;
    program.facts.rows = section.rows;
    program.facts.arch = {0x1201, 0x1151, 0};
    program.facts.queues = {1, 1, 0};
    program.facts.usable_bytes = {1ull << 40, 1ull << 40, 0};
    program.facts.reserved_bytes = {0, 0, 0};
    program.facts.ctx = 1;
    program.facts.ctx_capacity = 1;
    program.facts.layers = 1;
    program.facts.residency = kSectionResidency;
    program.facts.allocation_epoch = epoch;
    program.facts.descriptor_fits = true;
    program.facts.descriptor_slots = 1;
    program.facts.descriptor_stride = 1;
    program.facts.route_admissible = true;
    program.facts.descriptor_resident = true;
    program.facts.kernel_fold = false;
    program.facts.layout_ok = true;

    hf::Contract contract{};
    contract.op = hf::Op::Moe;
    contract.arch = device == 0 ? hf::Arch::gfx1201 : hf::Arch::gfx1151;
    contract.phase = nano::hcp::specialize::plan_phase(program.facts.workload);
    contract.precision = hf::Precision::StrictLossless;
    contract.mode = nano::hcp::ExecutionMode::HostDriven;
    contract.encoding = encoding;
    contract.layout = hf::Layout::RowMajor;
    contract.abi = program.facts.plan_abi;
    contract.build = 1;
    contract.reference = 1;

    std::vector<uint64_t> memories, kernels;
    const auto add_memory = [&](const SectionMemory& m) {
        if (std::ranges::find(memories, m.facts.allocation.id) != memories.end()) return;
        memories.push_back(m.facts.allocation.id);
        program.allocations.push_back(nd::NativeAllocationRef{m.facts, m.allocation});
    };
    add_memory(weights_memory);
    add_memory(token_memory);

    // A view over the payload a copy names. The copy is contiguous, so the view
    // is one row of exactly `bytes`.
    const auto copy_view_of = [&](const SectionMemory& m, uint64_t offset, uint64_t bytes)
        -> std::optional<nd::Buffer> {
        if (!bytes || bytes > UINT32_MAX || offset > m.facts.allocation.bytes ||
            bytes > m.facts.allocation.bytes - offset)
            return std::nullopt;
        return view_of(m.facts.allocation, m.facts.owner, offset, bytes, m.facts.domain);
    };
    // A view over a dispatch argument. Only its identity and accessibility are
    // read, so a small window at the pointer is enough; a pointer at the very end
    // of its allocation falls back to the allocation's first bytes.
    const auto argument_view = [&](const SectionMemory& m, uint64_t offset) {
        if (offset > m.facts.allocation.bytes ||
            m.facts.allocation.bytes - offset < kSectionViewCols)
            offset = 0;
        return view_of(m.facts.allocation, m.facts.owner, offset, kSectionViewCols,
                       m.facts.domain);
    };
    const auto resolve = [&](const uka::amd::direct::SectionOp& op, bool write) {
        std::pair<const AllocationRecord*, uint64_t> found{nullptr, 0};
        for (const auto& arg : op.image->arguments) {
            if (arg.hidden || arg.kind != "global_buffer" || arg.size != 8) continue;
            if (arg.offset + 8 > op.packed.size()) continue;
            const bool reads = arg.access.find("read") != std::string::npos;
            const bool writes = arg.access.find("write") != std::string::npos;
            if (write ? !writes : !reads) continue;
            uint64_t pointer = 0;
            std::memcpy(&pointer, op.packed.data() + arg.offset, sizeof pointer);
            if (!pointer) continue;
            auto* record = allocation_containing_locked(s, reinterpret_cast<const void*>(pointer));
            if (!record || record->device != device || !record->allocation) continue;
            return std::pair<const AllocationRecord*, uint64_t>{
                record, pointer - record->allocation->va()};
        }
        return found;
    };
    const auto kernel_id_of = [&](const uka::amd::direct::SectionOp& op) {
        const auto& name = op.image->name;
        const auto it = s.section_kernel_ids.find(name);
        if (it != s.section_kernel_ids.end()) return it->second;
        const uint64_t id = 0x4b000000ull + uint64_t(s.section_kernel_ids.size()) + 1;
        s.section_kernel_ids.emplace(name, id);
        return id;
    };

    program.operations.reserve(dispatches.size() + 1);
    program.dependencies.reserve(1);
    program.launches.resize(dispatches.size());
    program.plan.plan.steps.reserve(dispatches.size());
    for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto& op = *dispatches[i];
        auto input = resolve(op, false);
        auto output = resolve(op, true);
        if (!input.first) input = output;
        if (!output.first) output = input;
        auto input_buffer = io_buffer;
        auto output_buffer = io_buffer;
        if (input.first) {
            SectionMemory m{};
            if (!section_memory_locked(s, *input.first, m)) return bad("input memory");
            add_memory(m);
            input_buffer = argument_view(m, input.second);
        }
        if (output.first) {
            SectionMemory m{};
            if (!section_memory_locked(s, *output.first, m)) return bad("output memory");
            add_memory(m);
            output_buffer = argument_view(m, output.second);
        }
        if (output_buffer.view.allocation.id == weights_buffer.view.allocation.id)
            return bad("output aliases weights");
        const uint64_t kernel_id = kernel_id_of(op);
        if (std::ranges::find(kernels, kernel_id) == kernels.end()) {
            hf::Kernel entry{};
            entry.id = kernel_id;
            entry.contract = contract;
            entry.min_rows = 1;
            entry.max_rows = kSectionViewCols;
            entry.col_multiple = 1;
            entry.alignment = 1;
            entry.allows_alias = true;
            entry.measured = hf::Resources{0, 0};
            if (!program.registry.add(entry)) return bad("registry");
            kernels.push_back(kernel_id);
        }
        nd::Dispatch dispatch{};
        dispatch.queue = compute_handle;
        dispatch.step = i;
        dispatch.kernel = kernel_id;
        dispatch.contract = contract;
        dispatch.weights = weights_buffer;
        dispatch.input = input_buffer;
        dispatch.output = output_buffer;
        program.operations.push_back(dispatch);
        program.launches[i].kernel_id = kernel_id;
        program.launches[i].image = op.image.get();
        program.launches[i].groups = op.groups;
        program.launches[i].threads = op.threads;
        program.launches[i].pack = [packed = op.packed](const nd::Dispatch&) {
            return std::optional<std::vector<std::byte>>(packed);
        };
        nano::hcp::Step step{};
        step.layer = nano::hcp::Layer::Moe;
        step.device = section_device;
        step.stream = 0;
        if (i) step.waits.push_back(i - 1);
        program.plan.plan.steps.push_back(std::move(step));
    }

    uint64_t layout_bytes = 0;
    for (size_t i = 0; i < copies.size(); ++i) {
        const auto& copy = *copies[i];
        auto* dst_record = allocation_containing_locked(s, copy.destination);
        const auto* src_record = allocation_containing_locked(s, copy.source);
        if (!dst_record || !src_record) return bad("copy allocation");
        SectionMemory dst_memory{}, src_memory{};
        if (!section_memory_locked(s, *dst_record, dst_memory) ||
            !section_memory_locked(s, *src_record, src_memory))
            return bad("memory facts");
        add_memory(dst_memory);
        add_memory(src_memory);
        const auto destination = copy_view_of(dst_memory, copy.destination_offset, copy.bytes);
        const auto source = copy_view_of(src_memory, copy.source_offset, copy.bytes);
        if (!destination || !source) return bad("copy view");
        const auto cost = hf::conversion(source->view, destination->view);
        if (!cost || cost->kind != hf::Conversion::Copy || cost->read_bytes != copy.bytes)
            return bad("copy view");
        nd::Copy transfer{};
        transfer.queue = sdma_handle;
        transfer.source = *source;
        transfer.destination = *destination;
        transfer.bytes = copy.bytes;
        program.operations.push_back(transfer);
        layout_bytes += cost->transfer_bytes;
        if (!i) {
            // Only the first copy needs an edge: the rest follow it on the same
            // SDMA FIFO, which is the ordering the queue already provides.
            const nd::Fence slot{owner, 1, 1};
            program.fences.push_back(nd::NativeFenceRef{slot});
            program.dependencies.push_back(
                nd::FenceDep{dispatches.size() - 1, program.operations.size() - 1, slot});
        }
    }
    program.facts.layout_bytes = layout_bytes;

    program.compute.push_back(nd::NativeQueueRef{compute_handle, &queue, peer_device});
    program.sdma.push_back(nd::NativeSdmaRef{sdma_handle, own_ctx.sdma.get(), peer_device});

    program.facts.kernel_unfused_id = program.launches.front().kernel_id;
    program.facts.kernel_fold_id = 0;
    program.plan.id = ++s.section_plan_ids + 0x4e350000ull;
    program.plan.name = "moe.section";
    program.plan.phase = contract.phase;
    program.plan.rows = section.rows;
    program.plan.residency = program.facts.residency;
    program.plan.descriptor = hx::DescriptorPolicy::Resident;
    program.plan.kernel = hx::KernelVariant::Unfused;
    program.plan.plane = hx::Plane::Host;
    program.plan.features = nano::hcp::specialize::NoFeature;
    program.plan.kernel_id = program.facts.kernel_unfused_id;
    program.plan.validity = hx::impl::live_signature(program.facts);
    program.plan.plan = nano::hcp::ExecutionPlan{nano::hcp::Model::Exl3Int8,
                                                 int(section.rows),
                                                 std::move(program.plan.plan.steps),
                                                 nano::hcp::Recovery::RestoreHost};

    nd::Binding binding{};
    binding.plan_id = program.plan.id;
    binding.allocation_epoch = epoch;
    binding.ticket = hf::Ticket{0x4e35, epoch};
    binding.operations = program.operations;
    binding.dependencies = program.dependencies;

    nd::NativeDirectBackend backend(hot, cold, binding.ticket, epoch, program.compute,
                                    program.sdma, program.allocations, program.fences,
                                    program.launches);
    // The section appends to a queue that already carries the layer's producer.
    backend.admit_inflight_queues(true);
    const auto issue = nd::execute_direct(program.plan, program.facts, program.registry,
                                          binding, backend, backend);
    if (issue == nd::Issue::Submitted) {
        if (!copies.empty()) {
            if (const auto last = backend.last_sdma(sdma_handle)) {
                // The event the model records next reads this, so the copy is
                // ordered behind the section without a host wait.
                ss.copy_dependency = *last;
                own_ctx.sdma_latest = *last;
            }
        }
        if (perf_enabled()) {
            perf().direct_section_dispatches += uint64_t(dispatches.size());
            perf().direct_section_copies += uint64_t(copies.size());
        }
        return true;
    }
    if (issue == nd::Issue::Rejected) {
        // Re-derive the refusal so the run can name the fact that stopped it.
        // A rejected binding submitted nothing, so asking twice is free.
        if (s.section_error.empty()) {
            const char* why = nullptr;
            (void)nd::bind_direct(program.plan, program.facts, program.registry, binding,
                                  backend, &why);
            s.section_error = why ? why : "rejected";
        }
        return bad("section shape");
    }
    throw std::runtime_error("native direct section: " + backend.last_error());
}

bool section_begin_locked(hipStream_t stream, uint32_t rows) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (!nd::native_direct_enabled()) return false;
    if (s.section.active) return false;
    if (capture_active_locked(s)) return false;
    if (!stream) return false;
    if (rows != 1 && rows != 2 && rows != 4) return false;
    if (device_count_locked(s) != 2) return false;
    try {
        auto& ss = stream_state_locked(s, stream);
        if (ss.device != 0 && ss.device != 1) return false;
        if (!ensure_device_locked(s, 0) || !ensure_device_locked(s, 1)) return false;
        auto& queue = stream_queue_locked(s, ss);
        // The model already ordered the section behind its producer with an
        // event wait. A pending copy dependency is the one thing the queue would
        // otherwise have to carry on every launch.
        if (ss.copy_dependency.value()) {
            queue.submit_wait(ss.copy_dependency, kWaitTimeout);
            ss.copy_dependency = uka::amd::NativeFence{};
        }
        s.section = uka::amd::direct::SectionState{};
        s.section.active = true;
        s.section.device = ss.device;
        s.section.stream = stream;
        s.section.rows = rows;
        return true;
    } catch (const std::exception&) {
        s.section = uka::amd::direct::SectionState{};
        return false;
    }
}

void section_close_locked(State& s, const char* why) {
    if (!section_active_locked(s)) return;
    if (s.debug)
        std::fprintf(stderr, "[native-shim] section closed at %s after %zu command(s)\n",
                     why ? why : "?", s.section.ops.size());
    s.section.passthrough = true;
    s.section.why = why ? why : "";
    if (perf_enabled()) ++perf().direct_section_fallbacks;
    // From here on the recorded prefix is the shim's to submit, in the order the
    // model issued it. Replay may throw; the state is cleared either way so a
    // caller never sees a half-replayed bracket.
    try {
        section_replay_locked(s);
    } catch (const std::exception&) {
        s.section = uka::amd::direct::SectionState{};
        throw;
    }
    s.section = uka::amd::direct::SectionState{};
}

bool section_end_locked() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (!s.section.active) return false;
    if (s.section.passthrough || s.section.ops.empty()) {
        s.section = uka::amd::direct::SectionState{};
        return false;
    }
    bool issued = false;
    try {
        issued = section_issue_locked(s);
    } catch (const std::exception&) {
        // A command may already be on a queue, so the recorded line cannot be
        // replayed; report the failure instead of submitting it twice.
        s.section = uka::amd::direct::SectionState{};
        throw;
    }
    if (issued) {
        s.section = uka::amd::direct::SectionState{};
        if (perf_enabled()) ++perf().direct_sections;
        return true;
    }
    // Rejected: nothing was submitted, so the recorded line runs through the
    // shim exactly as it would have without the bracket.
    section_close_locked(s, "rejected");
    return false;
}

hipError_t launch_locked(State& s, const void* function, dim3 grid, dim3 block,
                         void** args, size_t shared, hipStream_t stream);

bool capture_access_allowed(State& s, int device, bool synchronous,
                            const AllocationRecord* dst, const AllocationRecord* src = nullptr) {
    if (!synchronous && (!dst || allocation_accessible(*dst, device)) &&
        (!src || allocation_accessible(*src, device))) return true;
    capture_state_locked(s).capture_invalid = true;
    return false;
}

hipError_t capture_copy_locked(State& s, hipStream_t stream, int device, bool synchronous,
                               void* dst, const void* src, size_t bytes,
                               const AllocationRecord* dst_record, const AllocationRecord* src_record,
                               CopyRows rows = {}) {
    // A CPU mapping of visible VRAM does not imply a peer GPU mapping.
    // Replay may turn this copy into a shader on the recording device.
    if (!capture_access_allowed(s, device, synchronous, dst_record, src_record))
        return fail(hipErrorStreamCaptureUnsupported, "synchronous or unmapped native graph copy");
    auto node = std::make_unique<ShimGraphNode>();
    if (dst_record) node->copy_allocations.push_back(dst_record->lifetime);
    if (src_record) node->copy_allocations.push_back(src_record->lifetime);
    node->kind = ShimGraphNode::Kind::copy;
    node->device = device;
    node->stream = stream;
    node->copy_dst = dst;
    node->copy_src = src;
    node->copy_bytes = bytes;
    node->copy_rows = rows;
    push_capture_node_locked(s, std::move(node));
    return hipSuccess;
}

// Pageable D2H retains its global drain and synchronous completion. After
// the drain, avoid CPU reads over the VRAM BAR. The shim mutex and a wait
// before each reuse protect the private GTT slice across all streams.
bool staged_readback(DeviceContext& ctx, NativeAllocation& source, size_t offset,
                     std::byte* dst, size_t bytes) {
    constexpr size_t slice = 1u << 20;
    if (!ctx.readback_stage) {
        try {
            ctx.readback_stage = std::make_unique<NativeAllocation>(
                ctx.device->allocate(slice, MemoryDomain::gtt));
        } catch (const std::bad_alloc&) {
            return false;
        } catch (const std::system_error& e) {
            if (e.code() != std::errc::not_enough_memory) throw;
            return false;
        }
    }
    auto& stage = *ctx.readback_stage;
    for (size_t pos = 0; pos < bytes;) {
        const size_t n = std::min(slice, bytes - pos);
        const double start = perf_enabled() ? perf_now_ms() : 0.0;
        ctx.sdma_latest = ctx.sdma->copy(source, offset + pos, stage, 0, n, {}, kWaitTimeout);
        ctx.sdma->wait(ctx.sdma_latest, kWaitTimeout);
        const double ready = perf_enabled() ? perf_now_ms() : 0.0;
        std::memcpy(dst + pos, stage.cpu().data(), n);
        if (perf_enabled()) {
            const double copied = perf_now_ms() - ready;
            perf().copy_wait_ms += ready - start;
            perf().fallback_wait_ms[hipMemcpyDeviceToHost] += ready - start;
            perf().copy_cpu_ms += copied;
            perf().fallback_cpu_ms[hipMemcpyDeviceToHost] += copied;
        }
        pos += n;
    }
    return true;
}

hipError_t copy_memory_impl(State& s, void* dst, const void* src, size_t bytes,
                            hipMemcpyKind kind, hipStream_t stream, bool synchronous,
                            bool draft = false) {
    if (!bytes) return hipSuccess;
    std::lock_guard lock(s.mutex);
    try {
        auto& ss = stream_state_locked(s, stream);
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        auto* dst_record = allocation_containing_locked(s, dst);
        auto* src_record = allocation_containing_locked(s, src);
        if (!valid_range(dst_record, dst, bytes) || !valid_range(src_record, src, bytes) ||
            (!dst_record && (kind == hipMemcpyDeviceToDevice || kind == hipMemcpyHostToDevice)) ||
            (!src_record && (kind == hipMemcpyDeviceToDevice || kind == hipMemcpyDeviceToHost)))
            return fail(hipErrorInvalidValue, "native copy outside allocation");
        if (capture_active_locked(s))
            return capture_copy_locked(s, stream, ss.device, synchronous, dst, src, bytes,
                                       dst_record, src_record);
        // N5: a recorded section owns the submissions it captured. A copy the
        // binding cannot express closes the bracket, so the prefix is replayed
        // and this copy takes the shim path below.
        if (section_active_locked(s)) {
            const bool same_device =
                dst_record && src_record && dst_record->allocation && src_record->allocation &&
                dst_record->device == ss.device && src_record->device == ss.device;
            if (same_device &&
                section_capture_copy_locked(
                    s, ss, stream, dst,
                    size_t(reinterpret_cast<uintptr_t>(dst) - dst_record->allocation->va()),
                    src,
                    size_t(reinterpret_cast<uintptr_t>(src) - src_record->allocation->va()),
                    bytes))
                return hipSuccess;
            section_close_locked(s, "copy");
        }
        auto& ctx = device_context_locked(s, ss.device);
        if (perf_enabled()) {
            ++perf().copies;
            perf().copy_bytes += bytes;
            if (kind == hipMemcpyHostToDevice) {
                ++perf().h2d_total;
                size_t b = 0;
                for (size_t v = bytes; v > 1; v >>= 1) ++b;
                ++perf().h2d_buckets[std::min<size_t>(b, 31)];
            }
        }
        // Use the copy engine whenever both endpoints are KFD allocations in
        // this GPU's VM. Pinned host allocations are shared GTT in dual-GPU
        // mode, so H2D/D2H and peer exchange buffers take this path. The copy
        // waits in hardware on the compute queue epoch; the next compute
        // submission waits in hardware on the returned SDMA epoch.
        static const bool disable_sdma = std::getenv("UKA_NATIVE_DISABLE_SDMA") != nullptr;
        // Host-to-device SDMA is conservative by default: current gfx12 user
        // queues do not yet provide lossless payload visibility for the
        // producer patterns used by model load/prefill. Device-originated and
        // shared exchange copies remain hardware SDMA; H2D can be forced on
        // for isolated debugging with UKA_NATIVE_ENABLE_SDMA_H2D.
        static const bool disable_sdma_h2d =
            std::getenv("UKA_NATIVE_DISABLE_SDMA_H2D") != nullptr ||
            std::getenv("UKA_NATIVE_ENABLE_SDMA_H2D") == nullptr;
        static const bool disable_sdma_d2h = std::getenv("UKA_NATIVE_DISABLE_SDMA_D2H") != nullptr;
        static const bool disable_sdma_d2d = std::getenv("UKA_NATIVE_DISABLE_SDMA_D2D") != nullptr;
        const bool direction_disabled =
            (disable_sdma_h2d && kind == hipMemcpyHostToDevice) ||
            (disable_sdma_d2h && kind == hipMemcpyDeviceToHost) ||
            (disable_sdma_d2d && kind == hipMemcpyDeviceToDevice);
        const bool dst_local = dst_record && allocation_accessible(*dst_record, ss.device);
        const bool src_local = src_record && allocation_accessible(*src_record, ss.device);
        if (!disable_sdma && !direction_disabled && dst_local && src_local && ctx.sdma) {
            const uintptr_t src_offset = reinterpret_cast<uintptr_t>(src) - src_record->allocation->va();
            const uintptr_t dst_offset = reinterpret_cast<uintptr_t>(dst) - dst_record->allocation->va();
            static const bool debug_copy = std::getenv("UKA_NATIVE_DEBUG_COPY") != nullptr;
            if (debug_copy)
                std::fprintf(stderr,
                             "[native-copy] kind=%d bytes=%zu src_off=%zx dst_off=%zx src_align=%zx dst_align=%zx\n",
                             int(kind), bytes, size_t(src_offset), size_t(dst_offset),
                             size_t(reinterpret_cast<uintptr_t>(src) & 63),
                             size_t(reinterpret_cast<uintptr_t>(dst) & 63));
            issue_sdma_copy_locked(s, ss, dst_record, dst_offset, src_record, src_offset,
                                   bytes, kind, synchronous);
            if (perf_enabled() && kind == hipMemcpyDeviceToHost)
                perf().readback.submitted(dst_record->host, synchronous, draft);
            return hipSuccess;
        }

        // Both endpoints are device-local and at least one is outside the
        // issuing GPU's VM, so neither copy engine can address the whole
        // transfer. Bounce through the shared GTT slot instead of draining both
        // devices for a host memcpy.
        static const bool disable_peer_bounce =
            std::getenv("UKA_NATIVE_DISABLE_PEER_BOUNCE") != nullptr;
        const bool both_device_local =
            dst_record && src_record && dst_record->device >= 0 &&
            src_record->device >= 0 && !dst_record->shared && !src_record->shared;
        if (!disable_sdma && !disable_sdma_d2d && !disable_peer_bounce &&
            both_device_local && !(dst_local && src_local) &&
            s.devices.size() > 1 && s.devices[0].device && s.devices[1].device) {
            const int src_device = src_record->device;
            const int dst_device = dst_record->device;
            if (!valid_device_locked(s, src_device) || !valid_device_locked(s, dst_device))
                return fail(hipErrorInvalidValue, "native peer copy endpoint is not a native device");
            if (!ensure_device_locked(s, src_device) || !ensure_device_locked(s, dst_device))
                return fail(hipErrorNotInitialized, "native peer copy endpoint device is not initialized");
            auto& src_ctx = device_context_locked(s, src_device);
            auto& dst_ctx = device_context_locked(s, dst_device);
            if (!src_ctx.sdma || !dst_ctx.sdma)
                return fail(hipErrorNotInitialized, "native peer copy endpoint has no SDMA queue");
            const uintptr_t src_offset =
                reinterpret_cast<uintptr_t>(src) - src_record->allocation->va();
            const uintptr_t dst_offset =
                reinterpret_cast<uintptr_t>(dst) - dst_record->allocation->va();
            // The issuing stream still orders this copy: the source was written
            // by the kernels published on it before this call.
            auto& queue = stream_queue_locked(s, ss);
            uka::amd::NativeFence dependency;
            const uint64_t compute_epoch = queue.last_submitted();
            if (compute_epoch) dependency = queue.published_fence(compute_epoch);
            if (src_device == dst_device) {
                auto fence = src_ctx.sdma->copy(*src_record->allocation, src_offset,
                                                *dst_record->allocation, dst_offset,
                                                bytes, dependency, kWaitTimeout);
                ss.copy_dependency = fence;
                src_ctx.sdma_latest = fence;
                if (synchronous) {
                    src_ctx.sdma->wait(fence, kWaitTimeout);
                    ss.copy_dependency = uka::amd::NativeFence{};
                }
                return hipSuccess;
            }
            auto& slot = bounce_slot_locked(s, bytes);
            if (slot.fence.value() && slot.device >= 0) {
                auto& holder = device_context_locked(s, slot.device);
                if (holder.sdma && !holder.sdma->complete(slot.fence)) {
                    const double wait0 = perf_enabled() ? perf_now_ms() : 0.0;
                    holder.sdma->wait(slot.fence, kWaitTimeout);
                    if (perf_enabled()) perf().copy_slot_wait_ms += perf_now_ms() - wait0;
                }
            }
            const auto first = src_ctx.sdma->copy(*src_record->allocation, src_offset,
                                                  *slot.allocation, 0, bytes,
                                                  dependency, kWaitTimeout);
            // Record the slot as owned by the source timeline straight away: if
            // the second half fails, the next D2H into this slot still waits for
            // the read that is already in flight.
            slot.fence = first;
            slot.device = src_device;
            const auto second = dst_ctx.sdma->copy(*slot.allocation, 0,
                                                   *dst_record->allocation, dst_offset,
                                                   bytes, first, kWaitTimeout);
            slot.fence = second;
            slot.device = dst_device;
            src_ctx.sdma_latest = first;
            dst_ctx.sdma_latest = second;
            ss.copy_dependency = second;
            if (perf_enabled()) {
                ++perf().bounce_copies;
                perf().bounce_bytes += bytes;
            }
            if (synchronous) {
                dst_ctx.sdma->wait(second, kWaitTimeout);
                ss.copy_dependency = uka::amd::NativeFence{};
            }
            return hipSuccess;
        }

        // If SDMA is disabled for this direction but both endpoints are in the
        // issuing GPU VM, use a queue-ordered copy kernel rather than draining
        // the device for a CPU memcpy. This preserves asynchronous stream
        // semantics and, unlike the copy engine, consumes the payload through
        // the same coherent shader memory path as the model kernels.
        if (dst_local && src_local) {
            const void* function = reinterpret_cast<const void*>(&uka_native_memcpy_kernel);
            void* dst_arg = dst;
            const void* src_arg = src;
            uint64_t bytes_arg = bytes;
            void* params[] = {&dst_arg, &src_arg, &bytes_arg};
            const uint64_t blocks = (bytes + 255) / 256;
            const hipError_t launched = launch_locked(
                s, function, dim3(unsigned(std::max<uint64_t>(1, std::min<uint64_t>(blocks, 4096))), 1, 1),
                dim3(256, 1, 1), params, 0, stream);
            if (launched != hipSuccess) return launched;
            if (perf_enabled() && kind == hipMemcpyDeviceToHost)
                perf().readback.submitted(dst_record->host, synchronous, draft);
            if (synchronous) wait_idle_device_locked(ctx);
            return hipSuccess;
        }

        // Unregistered ordinary host memory cannot be addressed by KFD SDMA.
        // Keep the conservative CPU fallback for those cases, preserving full
        // ordering by draining both device timelines before touching memory.
        const size_t kind_index = size_t(kind) < 5 ? size_t(kind) : 4;
        if (perf_enabled()) ++perf().fallback_copies[kind_index];
        const double wait0 = perf_enabled() ? perf_now_ms() : 0.0;
        wait_idle_locked(s);
        if (perf_enabled()) {
            const double drained = perf_now_ms() - wait0;
            perf().copy_wait_ms += drained;
            perf().fallback_wait_ms[kind_index] += drained;
        }
        std::byte* d = cpu_pointer_locked(s, dst);
        std::byte* sp = cpu_pointer_locked(s, src);
        if (dst_record && !d)
            return fail(hipErrorInvalidValue, "native copy destination is not CPU-visible GPU memory");
        if (src_record && !sp)
            return fail(hipErrorInvalidValue, "native copy source is not CPU-visible GPU memory");
        if (!d) d = static_cast<std::byte*>(dst);
        if (!sp) sp = reinterpret_cast<std::byte*>(const_cast<void*>(src));
        const double cpu0 = perf_enabled() ? perf_now_ms() : 0.0;
        if (kind == hipMemcpyDeviceToHost && !dst_record && src_local &&
            !src_record->host && src_record->device == ss.device &&
            ctx.arch_version == 120001 && bytes >= (64u << 10) &&
            !disable_sdma && !disable_sdma_d2h && ctx.sdma &&
            staged_readback(ctx, *src_record->allocation,
                            reinterpret_cast<uintptr_t>(src) - src_record->allocation->va(), d, bytes))
            return hipSuccess;
        std::memcpy(d, sp, bytes);
        if (perf_enabled()) {
            const double copied = perf_now_ms() - cpu0;
            perf().copy_cpu_ms += copied;
            perf().fallback_cpu_ms[kind_index] += copied;
        }
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native memory copy", e);
    }
}

// Large device fills otherwise write through the CPU mapping of VRAM. Leave
// small ranges, host allocations and cross-device mappings on the CPU path.
bool device_fill(const AllocationRecord* record, int device, void* dst, size_t bytes) {
    return record && !record->host && record->device == device && bytes >= 65536 &&
           ((reinterpret_cast<uintptr_t>(dst) | bytes) & 15) == 0;
}

uint32_t fill_word(int value) { return uint32_t(uint8_t(value)) * 0x01010101u; }

unsigned fill_blocks(size_t bytes) {
    return unsigned(std::min<size_t>(4096, (bytes / 16 + 255) / 256));
}

hipError_t memset_impl(State& s, void* dst, int value, size_t bytes, hipStream_t stream, bool synchronous) {
    std::lock_guard lock(s.mutex);
    // A memset is not one of the operations a binding carries, so it ends the
    // bracket: the recorded prefix is replayed and the memset follows it.
    section_close_locked(s, "memset");
    if (!bytes) return hipSuccess;
    try {
        auto& ss = stream_state_locked(s, stream);
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        auto* record = allocation_containing_locked(s, dst);
        if (!record || !valid_range(record, dst, bytes))
            return fail(hipErrorInvalidValue, "native memset outside allocation");
        if (capture_active_locked(s)) {
            if (!capture_access_allowed(s, ss.device, synchronous, record))
                return fail(hipErrorStreamCaptureUnsupported, "synchronous or unmapped native graph memset");
            auto node = std::make_unique<ShimGraphNode>();
            node->copy_allocations.push_back(record->lifetime);
            node->kind = ShimGraphNode::Kind::memset;
            node->device = ss.device;
            node->stream = stream;
            node->copy_dst = dst;
            node->copy_bytes = bytes;
            node->memset_value = value;
            push_capture_node_locked(s, std::move(node));
            return hipSuccess;
        }
        const bool fill = device_fill(record, ss.device, dst, bytes);
        const double wait0 = perf_enabled() ? perf_now_ms() : 0.0;
        if (synchronous || !fill) wait_idle_locked(s);
        if (perf_enabled()) {
            perf().memset_wait_ms += perf_now_ms() - wait0;
            ++perf().memsets;
            perf().memset_bytes += bytes;
        }
        if (fill) {
            uint32_t word = fill_word(value);
            void* args[] = {&dst, &word, &bytes};
            const auto status = launch_locked(
                s, reinterpret_cast<const void*>(&uka_native_memset_kernel),
                dim3(fill_blocks(bytes)), dim3(256), args, 0, stream);
            if (status == hipSuccess && synchronous)
                wait_idle_device_locked(device_context_locked(s, ss.device));
            return status;
        }
        std::byte* d = cpu_pointer_locked(s, dst);
        if (!d) return fail(hipErrorInvalidValue, "native memset destination is not CPU-visible GPU memory");
        const double cpu0 = perf_enabled() ? perf_now_ms() : 0.0;
        std::memset(d, value, bytes);
        if (perf_enabled()) perf().memset_cpu_ms += perf_now_ms() - cpu0;
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native memset", e);
    }
}

hipError_t launch_locked(State& s, const void* function, dim3 grid, dim3 block,
                         void** args, size_t shared, hipStream_t stream) {
    try {
        if (!function) return fail(hipErrorInvalidDeviceFunction, "null HIP kernel function");
        auto& ss = stream_state_locked(s, stream);
        const int device = ss.device;
        if (!ensure_device_locked(s, device))
            return fail(hipErrorNotInitialized, device_context_locked(s, device).init_error.c_str());
        auto& ctx = device_context_locked(s, device);
        const KernelImage& image = kernel_image_locked(s, function, device);
        std::array<uint32_t, 3> groups{grid.x, grid.y, grid.z};
        std::array<uint32_t, 3> threads{block.x, block.y, block.z};
        if (s.debug) {
            const auto& module = *s.kernel_module.at(function);
            std::fprintf(stderr,
                "[native-shim] launch #%llu dev=%d %s grid=%u,%u,%u block=%u,%u,%u shared=%zu capture=%d\n",
                (unsigned long long)++s.launch_count, device,
                module.kernel_names.at(function).c_str(), groups[0], groups[1], groups[2],
                threads[0], threads[1], threads[2], shared, ss.capturing ? 1 : 0);
        }
        if (capture_active_locked(s)) {
            auto node = std::make_unique<ShimGraphNode>();
            node->kind = ShimGraphNode::Kind::kernel;
            node->device = device;
            node->stream = stream;
            node->kernel = &image;
            node->function = function;
            node->groups = groups;
            node->threads = threads;
            node->dynamic_lds = uint32_t(shared);
            for (const auto& arg : image.arguments) {
                if (arg.hidden) continue;
                node->values.emplace_back(arg.size);
                if (!args || !args[node->values.size() - 1])
                    return fail(hipErrorInvalidValue, "null captured HIP kernel argument");
                std::memcpy(node->values.back().data(), args[node->values.size() - 1], arg.size);
            }
            node->params.assign(node->values.size(), nullptr);
            for (size_t i = 0; i < node->values.size(); ++i) node->params[i] = node->values[i].data();
            push_capture_node_locked(s, std::move(node));
            return hipSuccess;
        }
        const auto packed = pack_kernel_arguments(image, args, groups, threads, uint32_t(shared));
        // N5: a recorded section owns the submissions it captured, including the
        // dynamic LDS a launch carries. A launch the binding cannot express
        // closes the bracket, so the prefix is replayed and this launch takes
        // the shim path below.
        if (section_active_locked(s)) {
            KernelImage dispatch_image = image;
            dispatch_image.lds_bytes += uint32_t(shared);
            if (section_capture_launch_locked(s, ss, stream, dispatch_image, packed, groups,
                                              threads))
                return hipSuccess;
            section_close_locked(s, "launch");
        }
        const double submit0 = perf_enabled() ? perf_now_ms() : 0.0;
        if (shared) {
            KernelImage dynamic_image = image;
            dynamic_image.lds_bytes += uint32_t(shared);
            submit_kernel_with_dependency(s, ctx, ss, dynamic_image, packed, groups, threads);
        } else {
            submit_kernel_with_dependency(s, ctx, ss, image, packed, groups, threads, function);
        }
        if (perf_enabled()) {
            perf().direct_submit_ms += perf_now_ms() - submit0;
            ++perf().direct_kernels;
            ++s.kernel_launch_counts[image.name];
            static bool trace_kernels = std::getenv("UKA_NATIVE_TRACE") != nullptr;
            if (trace_kernels) {
                std::fprintf(stderr, "[native-trace] dev=%d g=%u,%u,%u %s", ss.device,
                             groups[0], groups[1], groups[2], image.name.c_str());
                for (const auto& arg : image.arguments) {
                    if (arg.hidden || arg.kind != "global_buffer" || arg.offset + 8 > packed.size()) continue;
                    uint64_t ptr = 0;
                    std::memcpy(&ptr, packed.data() + arg.offset, 8);
                    std::fprintf(stderr, " %c%llx", arg.access.empty() ? '?' : (arg.access == "read_only" ? 'r' : arg.access == "write_only" ? 'w' : 'b'), (unsigned long long)ptr);
                }
                std::fprintf(stderr, "\n");
            }
            static bool dump_args = std::getenv("UKA_NATIVE_DUMP_ARGS") != nullptr;
            if (dump_args) {
                static std::unordered_map<std::string, bool> dumped;
                if (!dumped[image.name]) {
                    dumped[image.name] = true;
                    std::fprintf(stderr, "[native-args] %s", image.name.c_str());
                    for (const auto& arg : image.arguments)
                        std::fprintf(stderr, " {%u,%u,%s,h%d,%s}", arg.offset, arg.size,
                                     arg.kind.c_str(), int(arg.hidden), arg.access.c_str());
                    std::fprintf(stderr, "\n");
                }
            }
        }
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native kernel launch", e);
    }
}

bool memory_access_valid_locked(State& s, const void* ptr, int device) {
    const AllocationRecord* record = allocation_containing_locked(s, ptr);
    return record && valid_range(record, ptr, sizeof(uint32_t)) && allocation_accessible(*record, device);
}

void wait_compare_fields(unsigned int flags, uint32_t value, uint32_t mask,
                         uint32_t& function, uint32_t& reference, uint32_t& out_mask) {
    switch (flags) {
    case hipStreamWaitValueEq:
        function = 3; reference = value; out_mask = mask; break;
    case hipStreamWaitValueAnd:
        function = 4; reference = 0; out_mask = mask & value; break;
    case hipStreamWaitValueNor:
        function = 3; reference = 0; out_mask = mask; break;
    case hipStreamWaitValueGte:
    default:
        function = 5; reference = value; out_mask = mask; break;
    }
}

hipError_t execute_write_value_locked(State& s, DeviceContext& ctx, NativeQueue& queue, void* ptr, uint32_t value) {
    if (!memory_access_valid_locked(s, ptr, ctx.ordinal))
        return fail(hipErrorInvalidValue, "native stream write target is not accessible on the issuing GPU");
    queue.submit_write32(reinterpret_cast<uint64_t>(ptr), value, kWaitTimeout);
    return hipSuccess;
}

hipError_t execute_wait_value_locked(State& s, DeviceContext& ctx, NativeQueue& queue, void* ptr,
                                     uint32_t value, unsigned int flags, uint32_t mask) {
    if (!memory_access_valid_locked(s, ptr, ctx.ordinal))
        return fail(hipErrorInvalidValue, "native stream wait target is not accessible on the waiting GPU");
    uint32_t function = 5, reference = value, effective_mask = mask;
    wait_compare_fields(flags, value, mask, function, reference, effective_mask);
    queue.submit_wait32(reinterpret_cast<uint64_t>(ptr), reference, function,
                        effective_mask, kWaitTimeout);
    return hipSuccess;
}

struct CapturedEventFence {
    NativeQueue* queue = nullptr;
    uka::amd::NativeFence token;
};
using CapturedEventMap = std::unordered_map<hipEvent_t, CapturedEventFence>;

// Replay bypasses submit_kernel_with_dependency. Join earlier async copies
// on each participating stream, including helper streams and event producers.
NativeQueue& graph_queue_locked(State& s, StreamState& ss) {
    auto& queue = stream_queue_locked(s, ss);
    if (ss.copy_dependency.value()) {
        queue.submit_wait(ss.copy_dependency, kWaitTimeout);
        ss.copy_dependency = uka::amd::NativeFence{};
    }
    return queue;
}

NativeQueue& graph_node_queue_locked(State& s, const ShimGraphNode& node,
                                     hipStream_t launch_stream, NativeQueue& launch_queue, int launch_queue_device) {
    if ((node.origin || node.stream == launch_stream) && node.device == launch_queue_device)
        return launch_queue;
    if (!node.stream) {
        auto& ss = s.default_streams[node.device];
        ss.device = node.device;
        ss.queue_index = 0;
        return graph_queue_locked(s, ss);
    }
    auto& ss = stream_state_locked(s, node.stream);
    if (ss.device != node.device) throw std::runtime_error("graph stream device changed");
    return graph_queue_locked(s, ss);
}

hipError_t execute_graph_node(State& s, ShimGraphNode& node, NativeQueue& queue, int launch_device,
                              hipStream_t launch_stream, CapturedEventMap& captured_events) {
    if (!ensure_device_locked(s, node.device))
        return fail(hipErrorNotInitialized, device_context_locked(s, node.device).init_error.c_str());
    auto& ctx = device_context_locked(s, node.device);
    if (node.kind == ShimGraphNode::Kind::kernel) {
        node.refresh_values();
        const auto packed = pack_kernel_arguments(*node.kernel, node.params.data(),
                                                  node.groups, node.threads, node.dynamic_lds);
        const double submit0 = perf_enabled() ? perf_now_ms() : 0.0;
        auto& node_queue = graph_node_queue_locked(s, node, launch_stream, queue, launch_device);
        // Dynamic LDS belongs to the dispatch. Copying a KernelImage here
        // would also copy the entire code object on every graph replay.
        node_queue.submit_bytes(*node.kernel, packed, node.groups, node.threads,
                                kWaitTimeout, node.dynamic_lds);
        if (perf_enabled()) {
            perf().graph_pm4_submit_ms += perf_now_ms() - submit0;
            ++perf().graph_pm4_nodes;
        }
        return hipSuccess;
    }
    auto& node_queue = graph_node_queue_locked(s, node, launch_stream, queue, launch_device);
    if (node.kind == ShimGraphNode::Kind::event_record) {
        CapturedEventFence captured;
        captured.queue = &node_queue;
        const uint64_t fence = node_queue.last_submitted();
        if (fence) captured.token = node_queue.published_fence(fence);
        captured_events[node.event] = captured;
        return hipSuccess;
    }
    if (node.kind == ShimGraphNode::Kind::event_wait) {
        const auto it = captured_events.find(node.event);
        if (it == captured_events.end())
            return fail(hipErrorInvalidValue, "captured event wait has no replay-time record");
        if (it->second.token.value() && it->second.queue != &node_queue)
            node_queue.submit_wait(it->second.token, kWaitTimeout);
        return hipSuccess;
    }
    if (node.kind == ShimGraphNode::Kind::write_value)
        return execute_write_value_locked(s, ctx, node_queue, node.copy_dst, node.value32);
    if (node.kind == ShimGraphNode::Kind::wait_value)
        return execute_wait_value_locked(s, ctx, node_queue, node.copy_dst, node.value32,
                                         node.wait_flags, node.wait_mask);
    // CPU-mediated copies are correct but must observe stream order. Native
    // decode graphs are normally kernel/sync-only; this path is a conservative fallback.
    wait_idle_device_locked(ctx);
    if (node.kind == ShimGraphNode::Kind::copy) {
        std::byte* dst = cpu_pointer_locked(s, node.copy_dst);
        std::byte* src = cpu_pointer_locked(s, node.copy_src);
        if (!src) src = reinterpret_cast<std::byte*>(const_cast<void*>(node.copy_src));
        if (!dst || !src) return fail(hipErrorInvalidValue, "captured copy is not CPU-visible");
        for (uint64_t r = 0; r < node.copy_rows.count; ++r)
            std::memcpy(dst + r * node.copy_rows.dpitch, src + r * node.copy_rows.spitch,
                        node.copy_bytes);
        return hipSuccess;
    }
    std::byte* dst = cpu_pointer_locked(s, node.copy_dst);
    if (!dst) return fail(hipErrorInvalidValue, "captured memset is not CPU-visible");
    std::memset(dst, node.memset_value, node.copy_bytes);
    return hipSuccess;
}

std::vector<uint64_t> hcq_words_from_bytes(const std::vector<std::byte>& bytes) {
    std::vector<uint64_t> words((bytes.size() + sizeof(uint64_t) - 1) / sizeof(uint64_t));
    if (!bytes.empty()) std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

bool build_hcq_batches_locked(State& s, ShimGraphExec& exec, NativeQueue& queue) {
    const char* env = std::getenv("UKA_NATIVE_HCQ");
    if (exec.nodes.empty()) return false;
    // The fixed graph opts in independently of general segmented HCQ.
    if (env ? env[0] == '0' : !exec.fixed_ib) return false;
    if (exec.fixed_ib && exec.nodes.size() > uka::amd::hcq::max_steps) return false;
    if (s.debug) {
        size_t kernels = 0, copies = 0, memsets = 0, records = 0, waits = 0;
        for (const auto& node : exec.nodes) {
            if (node->kind == ShimGraphNode::Kind::kernel) ++kernels;
            else if (node->kind == ShimGraphNode::Kind::copy) ++copies;
            else if (node->kind == ShimGraphNode::Kind::event_record) ++records;
            else if (node->kind == ShimGraphNode::Kind::event_wait) ++waits;
            else if (node->kind == ShimGraphNode::Kind::memset) ++memsets;
        }
        std::fprintf(stderr, "[native-shim] graph nodes=%zu kernel=%zu copy=%zu memset=%zu record=%zu wait=%zu\n",
                     exec.nodes.size(), kernels, copies, memsets, records, waits);
    }
    for (const auto& node : exec.nodes)
        if (node->kind != ShimGraphNode::Kind::kernel || node->device != exec.device) return false;
    try {
        const size_t max_steps = exec.fixed_ib ? uka::amd::hcq::max_steps : 256;
        for (size_t begin = 0; begin < exec.nodes.size(); begin += max_steps) {
            const size_t count = std::min(max_steps, exec.nodes.size() - begin);
            ShimHcqBatch batch;
            batch.node_indices.reserve(count);
            batch.images.reserve(count);
            batch.arguments.reserve(count);
            std::vector<HcqChainStep> steps;
            steps.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                auto& node = *exec.nodes[begin + i];
                node.refresh_values();
                const auto packed = pack_kernel_arguments(*node.kernel, node.params.data(),
                                                          node.groups, node.threads,
                                                          node.dynamic_lds);
                auto words = hcq_words_from_bytes(packed);
                const auto* kernel = node.kernel;
                if (node.dynamic_lds) {
                    auto image = std::make_unique<KernelImage>(*kernel);
                    image->lds_bytes += node.dynamic_lds;
                    kernel = image.get();
                    batch.images.push_back(std::move(image));
                }
                steps.push_back({kernel, words, node.groups, node.threads});
                batch.arguments.push_back(std::move(words));
                batch.node_indices.push_back(begin + i);
            }
            batch.chain = std::make_unique<NativeHcqChain>(queue, steps, exec.fixed_ib ? 1 : 8);
            batch.updates.resize(count);
            exec.hcq_batches.push_back(std::move(batch));
        }
        return true;
    } catch (const std::exception& e) {
        if (s.debug)
            std::fprintf(stderr, "[native-shim] HCQ graph setup failed: %s\n", e.what());
        exec.hcq_batches.clear();
        return false;
    }
}

hipError_t execute_hcq_graph_locked(State& s, ShimGraphExec& exec) {
    try {
        const double replay0 = perf_enabled() ? perf_now_ms() : 0.0;
        for (auto& batch : exec.hcq_batches) {
            if (perf_enabled()) {
                ++perf().hcq_batches;
                perf().hcq_steps += batch.node_indices.size();
            }
            // Fixed M=1 graphs use mapped token/position/PLE and immutable
            // node arguments. SetParams invalidates this specialization.
            if (exec.fixed_ib) {
                batch.chain->replay(batch.updates, kWaitTimeout);
                continue;
            }
            for (size_t i = 0; i < batch.node_indices.size(); ++i) {
                auto& node = *exec.nodes[batch.node_indices[i]];
                node.refresh_values();
                const auto packed = pack_kernel_arguments(*node.kernel, node.params.data(),
                                                          node.groups, node.threads,
                                                          node.dynamic_lds);
                auto& words = batch.arguments[i];
                const size_t expected = (packed.size() + sizeof(uint64_t) - 1) / sizeof(uint64_t);
                if (words.size() != expected)
                    return fail(hipErrorInvalidValue, "HCQ replay kernel argument layout changed");
                std::memset(words.data(), 0, words.size() * sizeof(uint64_t));
                if (!packed.empty()) std::memcpy(words.data(), packed.data(), packed.size());
                batch.updates[i].arguments = std::span<const uint64_t>(words.data(), words.size());
                batch.updates[i].groups = node.groups;
            }
            batch.chain->replay(batch.updates, kWaitTimeout);
        }
        if (perf_enabled()) perf().hcq_replay_ms += perf_now_ms() - replay0;
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native HCQ graph replay", e);
    }
}

uint64_t rd64le(const unsigned char* p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

std::vector<std::byte> extract_hsaco(const void* bundle, const char* arch) {
    static constexpr unsigned char magic[] = "__CLANG_OFFLOAD_BUNDLE__";
    const auto* bytes = static_cast<const unsigned char*>(bundle);
    if (!bytes || std::memcmp(bytes, magic, 24) != 0)
        throw std::runtime_error("invalid clang offload bundle magic");
    const uint64_t count = rd64le(bytes + 24);
    size_t pos = 32;
    const std::string wanted1 = std::string("hip-amdgcn-amd-amdhsa--") + arch;
    const std::string wanted2 = std::string("hipv4-amdgcn-amd-amdhsa--") + arch;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t offset = rd64le(bytes + pos);
        const uint64_t size = rd64le(bytes + pos + 8);
        const uint64_t id_size = rd64le(bytes + pos + 16);
        pos += 24;
        const std::string id(reinterpret_cast<const char*>(bytes + pos), id_size);
        pos += id_size;
        if ((id == wanted1 || id == wanted2) && size) {
            std::vector<std::byte> out(size);
            std::memcpy(out.data(), bytes + offset, size);
            if (std::getenv("UKA_NATIVE_DEBUG")) {
                const auto* eh = reinterpret_cast<const unsigned char*>(out.data());
                std::fprintf(stderr,
                    "[native-shim] hsaco id=%s offset=%llu size=%llu ident=%02x%02x%02x%02x%02x%02x%02x%02x%02x flags=%02x%02x%02x%02x\n",
                    id.c_str(), (unsigned long long)offset, (unsigned long long)size,
                    eh[0],eh[1],eh[2],eh[3],eh[4],eh[5],eh[6],eh[7],eh[8],
                    eh[48],eh[49],eh[50],eh[51]);
            }
            return out;
        }
    }
    throw std::runtime_error(std::string("embedded HSACO for ") + arch + " not found");
}

hipError_t allocate_impl(void** ptr, size_t bytes, bool host) {
    if (!ptr) return hipErrorInvalidValue;
    *ptr = nullptr;
    if (!bytes) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    const int device = valid_device_locked(s, tls_current_device) ? tls_current_device : 0;
    if (!ensure_device_locked(s, device))
        return fail(hipErrorNotInitialized, device_context_locked(s, device).init_error.c_str());
    try {
        auto& ctx = device_context_locked(s, device);
        std::unique_ptr<NativeAllocation> allocation;
        bool shared = false;
        int owner = device;
        if (host) {
            if (device_count_locked(s) > 1) {
                if (!ensure_device_objects_locked(s))
                    return fail(hipErrorNotInitialized, s.init_error.c_str());
                // A single KFD GTT allocation is mapped into both GPU VMs at the
                // same VA. This is the zero-copy exchange surface used for
                // R9700<->8060S MoE activations and hardware sync words.
                allocation = std::make_unique<NativeAllocation>(
                    s.devices[0].device->allocate_shared_gtt(bytes, *s.devices[1].device));
                owner = 0;
                shared = true;
            } else {
                allocation = std::make_unique<NativeAllocation>(
                    ctx.device->allocate(bytes, MemoryDomain::gtt));
            }
        } else {
            const MemoryDomain domain = ctx.arch_version == 120001
                ? MemoryDomain::visible_vram : MemoryDomain::gtt;
            allocation = std::make_unique<NativeAllocation>(ctx.device->allocate(bytes, domain));
        }
        void* base = reinterpret_cast<void*>(allocation->va());
        AllocationRecord record{std::move(allocation), bytes, host, shared, false, owner};
        stamp_allocation_locked(s, record);
        s.allocations.emplace(base, std::move(record));
        *ptr = base;
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorOutOfMemory, host ? "native host allocation" : "native device allocation", e);
    }
}

hipError_t free_impl(void* ptr) {
    if (!ptr) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        wait_idle_locked(s);
        const auto it = s.allocations.find(ptr);
        if (it == s.allocations.end()) return fail(hipErrorInvalidValue, "free of unknown native allocation");
        s.allocations.erase(it);
        // The address may be handed out again, so every binding built against
        // the previous address space is stale from here on.
        ++s.allocation_epoch;
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native allocation free", e);
    }
}

size_t hsaco_image_size(const void* image) {
    if (!image) throw std::invalid_argument("null HSACO image");
    Elf64_Ehdr header{};
    std::memcpy(&header, image, sizeof(header));
    if (std::memcmp(header.e_ident, "\177ELF\002\001\001\100", 8) != 0 ||
        header.e_machine != EM_AMDGPU || header.e_type != ET_DYN ||
        header.e_phentsize != sizeof(Elf64_Phdr) ||
        header.e_shentsize != sizeof(Elf64_Shdr))
        throw std::invalid_argument("image is not an AMDGCN HSACO ELF");
    constexpr uint64_t limit = 1ull << 28;
    uint64_t end = header.e_ehsize;
    const uint64_t ph_end = uint64_t(header.e_phoff) + uint64_t(header.e_phnum) * sizeof(Elf64_Phdr);
    const uint64_t sh_end = uint64_t(header.e_shoff) + uint64_t(header.e_shnum) * sizeof(Elf64_Shdr);
    end = std::max({end, ph_end, sh_end});
    if (end > limit) throw std::invalid_argument("malformed HSACO header extent");
    const auto* bytes = static_cast<const std::byte*>(image);
    for (size_t i = 0; i < header.e_shnum; ++i) {
        Elf64_Shdr section{};
        std::memcpy(&section, bytes + header.e_shoff + i * sizeof(section), sizeof(section));
        if (section.sh_type == SHT_NOBITS) continue;
        if (section.sh_offset > limit || section.sh_size > limit - section.sh_offset)
            throw std::invalid_argument("malformed HSACO section extent");
        end = std::max(end, section.sh_offset + section.sh_size);
    }
    if (end > limit || end > SIZE_MAX) throw std::invalid_argument("HSACO image is too large");
    return size_t(end);
}

const char* hsaco_arch(const void* image) {
    Elf64_Ehdr header{};
    std::memcpy(&header, image, sizeof(header));
    if (header.e_flags == 0x4eu) return "gfx1201";
    if (header.e_flags == 0x4au) return "gfx1151";
    throw std::invalid_argument("unsupported HSACO target flags");
}

// A code object's ELF symbol value is an offset from the start of the loaded
// image, which the queue maps as one allocation. Device globals live in the
// PT_LOAD extent, so base + st_value is the address the GPU reads.
uint64_t hsaco_symbol_value(std::span<const std::byte> image, std::string_view name) {
    Elf64_Ehdr header{};
    if (image.size() < sizeof(header)) throw std::invalid_argument("truncated HSACO");
    std::memcpy(&header, image.data(), sizeof(header));
    if (header.e_shentsize != sizeof(Elf64_Shdr)) throw std::invalid_argument("malformed HSACO sections");
    const auto section = [&](size_t index) {
        Elf64_Shdr sh{};
        std::memcpy(&sh, image.data() + header.e_shoff + index * sizeof(sh), sizeof(sh));
        return sh;
    };
    for (size_t index = 0; index < header.e_shnum; ++index) {
        const auto symtab = section(index);
        if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) continue;
        if (symtab.sh_entsize < sizeof(Elf64_Sym) || symtab.sh_link >= header.e_shnum) continue;
        const auto strtab = section(symtab.sh_link);
        if (symtab.sh_offset > image.size() || symtab.sh_size > image.size() - symtab.sh_offset ||
            strtab.sh_offset > image.size() || strtab.sh_size > image.size() - strtab.sh_offset)
            continue;
        for (size_t off = 0; off + sizeof(Elf64_Sym) <= symtab.sh_size; off += symtab.sh_entsize) {
            Elf64_Sym symbol{};
            std::memcpy(&symbol, image.data() + symtab.sh_offset + off, sizeof(symbol));
            if (!symbol.st_name || symbol.st_name >= strtab.sh_size) continue;
            const char* text = reinterpret_cast<const char*>(image.data() + strtab.sh_offset + symbol.st_name);
            const size_t room = strtab.sh_size - symbol.st_name;
            const size_t length = strnlen(text, room);
            if (length == room) continue;
            if (std::string_view(text, length) == name) return symbol.st_value;
        }
    }
    throw std::runtime_error("device symbol not found: " + std::string(name));
}

// The render minor for a topology node comes from the node's own properties;
// amdgpu then publishes whole-GPU VRAM counters under that render node.
uint32_t render_minor(const std::filesystem::path& node) {
    std::ifstream file(node / "properties");
    if (!file) throw std::runtime_error("cannot read KFD node properties");
    std::string key;
    while (file >> key) {
        if (key != "drm_render_minor") continue;
        uint32_t value = 0;
        file >> value;
        return value;
    }
    throw std::runtime_error("KFD node has no render minor");
}

std::shared_ptr<ModuleImage> load_module_hsaco_image(const void* image) {
    const size_t bytes = hsaco_image_size(image);
    auto module = std::make_shared<ModuleImage>();
    const auto* arch = hsaco_arch(image);
    auto& out = module->hsaco[arch];
    out.resize(bytes);
    std::memcpy(out.data(), image, bytes);
    return module;
}

std::shared_ptr<ModuleImage> load_module_hsaco_file(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot open HSACO: ") + path);
    file.seekg(0, std::ios::end);
    const auto length = file.tellg();
    if (length <= 0) throw std::invalid_argument("truncated HSACO file");
    file.seekg(0, std::ios::beg);
    std::vector<std::byte> bytes{size_t(length)};
    file.read(reinterpret_cast<char*>(bytes.data()), length);
    if (!file) throw std::invalid_argument("truncated HSACO file");
    if (bytes.size() < sizeof(Elf64_Ehdr)) throw std::invalid_argument("truncated HSACO file");
    auto module = std::make_shared<ModuleImage>();
    const auto* arch = hsaco_arch(bytes.data());
    if (bytes.size() < hsaco_image_size(bytes.data()))
        throw std::invalid_argument("truncated HSACO file");
    module->hsaco[arch] = std::move(bytes);
    return module;
}

hipModule_t register_driver_module(State& s, std::shared_ptr<ModuleImage> image) {
    auto module = std::move(image);
    const hipModule_t handle = reinterpret_cast<hipModule_t>(module.get());
    s.driver_modules.emplace(handle, std::move(module));
    return handle;
}


} // namespace

// The N5 model adapter's only entry points. They are deliberately thin: the
// bracket either records and issues a section, or reports that the section was
// replayed through the shim and the model should keep going.
namespace uka::amd::direct {
bool section_begin(hipStream_t stream, uint32_t rows) {
    return section_begin_locked(stream, rows);
}
bool section_end() { return section_end_locked(); }
} // namespace uka::amd::direct

extern "C" {

void uka_native_perf_reset() {
    if (!perf_enabled()) return;
    State& s = state();
    std::lock_guard lock(s.mutex);
    perf() = NativePerf{};
    perf().reset_at_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    uint64_t submitted = 0, ring = 0, slots = 0, waits = 0, wait_ns = 0;
    uka::amd::detail::DependencyStats deps;
    uint64_t empty_submits = 0;
    uint64_t gpu_idle_ns = 0, gpu_busy_ns = 0, gpu_wait_ns = 0;
    uint64_t gpu_gaps = 0, gpu_stamp_errors = 0, gpu_stamp_dropped = 0;
    const auto add_queue_stats = [&](NativeQueue& queue) {
        const auto q = queue.stats();
        submitted += q.submitted; ring += q.ring_waits; slots += q.slot_waits;
        waits += q.host_waits; wait_ns += q.host_wait_ns;
        empty_submits += q.empty_submits;
        deps.add(q.dependencies);
        gpu_idle_ns += q.gpu_idle_ns; gpu_busy_ns += q.gpu_busy_ns;
        gpu_wait_ns += q.gpu_wait_ns;
        gpu_gaps += q.gpu_gaps; gpu_stamp_errors += q.gpu_stamp_errors;
        gpu_stamp_dropped += q.gpu_stamp_dropped;
    };
    for (auto& ctx : s.devices) {
        if (!ctx.queue) continue;
        ctx.queue->reset_gpu_ts();
        for (auto& queue : ctx.stream_queues)
            if (queue) queue->reset_gpu_ts();
        if (ctx.sdma) ctx.sdma->reset_gpu_ts();
    }
    for (auto& ctx : s.devices) {
        if (!ctx.queue) continue;
        add_queue_stats(*ctx.queue);
        for (auto& queue : ctx.stream_queues)
            if (queue) add_queue_stats(*queue);
    }
    perf().queue_submitted0 = submitted;
    perf().ring_waits0 = ring;
    perf().slot_waits0 = slots;
    perf().host_waits0 = waits;
    perf().host_wait_ns0 = wait_ns;
    perf().dependencies0 = deps;
    perf().empty_submits0 = empty_submits;
    perf().gpu_idle_ns0 = gpu_idle_ns;
    perf().gpu_busy_ns0 = gpu_busy_ns;
    perf().gpu_wait_ns0 = gpu_wait_ns;
    perf().gpu_gaps0 = gpu_gaps;
    perf().gpu_stamp_errors0 = gpu_stamp_errors;
    perf().gpu_stamp_dropped0 = gpu_stamp_dropped;
}

void uka_native_perf_dump(int generated_tokens) {
    if (!perf_enabled()) return;
    State& s = state();
    std::lock_guard lock(s.mutex);
    // One window, one dump. The generator closes the window at the end of its
    // decode and the atexit hook would then print the same window again with a
    // longer host span and no token count, which reads as a second, worse
    // measurement. uka_native_perf_reset() opens a new window and clears this.
    if (perf().dumped) return;
    perf().dumped = true;
    uint64_t submits = 0, ring_waits = 0, slot_waits = 0, host_waits = 0, host_wait_ns = 0;
    uint64_t submitted = 0, ring = 0, slots = 0, waits = 0, wait_ns = 0;
    uka::amd::detail::DependencyStats deps;
    uint64_t empty_submits = 0;
    uint64_t gpu_idle_ns = 0, gpu_busy_ns = 0, gpu_wait_ns = 0;
    uint64_t gpu_gaps = 0, gpu_stamp_errors = 0, gpu_stamp_dropped = 0;
    const auto add_queue_stats = [&](NativeQueue& queue) {
        const auto q = queue.stats();
        submitted += q.submitted; ring += q.ring_waits; slots += q.slot_waits;
        waits += q.host_waits; wait_ns += q.host_wait_ns;
        empty_submits += q.empty_submits;
        deps.add(q.dependencies);
        gpu_idle_ns += q.gpu_idle_ns; gpu_busy_ns += q.gpu_busy_ns;
        gpu_wait_ns += q.gpu_wait_ns;
        gpu_gaps += q.gpu_gaps; gpu_stamp_errors += q.gpu_stamp_errors;
        gpu_stamp_dropped += q.gpu_stamp_dropped;
    };
    for (auto& ctx : s.devices) {
        if (!ctx.queue) continue;
        add_queue_stats(*ctx.queue);
        for (auto& queue : ctx.stream_queues)
            if (queue) add_queue_stats(*queue);
    }
    submits = submitted - perf().queue_submitted0;
    ring_waits = ring - perf().ring_waits0;
    slot_waits = slots - perf().slot_waits0;
    host_waits = waits - perf().host_waits0;
    host_wait_ns = wait_ns - perf().host_wait_ns0;
    empty_submits -= perf().empty_submits0;
    gpu_idle_ns -= perf().gpu_idle_ns0;
    gpu_busy_ns -= perf().gpu_busy_ns0;
    gpu_wait_ns -= perf().gpu_wait_ns0;
    gpu_gaps -= perf().gpu_gaps0;
    gpu_stamp_errors -= perf().gpu_stamp_errors0;
    gpu_stamp_dropped -= perf().gpu_stamp_dropped0;
    const auto& base = perf().dependencies0;
    const auto skipped_acquires = deps.skipped_acquires - base.skipped_acquires;
    const auto skipped_flushes = deps.skipped_flushes - base.skipped_flushes;
    std::fprintf(stderr, "[native-perf] dependency_optimized=%llu dependency_fallback=%llu "
                 "skipped_acquires=%llu skipped_partial_flushes=%llu "
                 "sdma_fences=%llu peer_or_shared=%llu host_or_uma=%llu\n",
                 (unsigned long long)(deps.optimized - base.optimized),
                 (unsigned long long)(deps.fallback - base.fallback),
                 (unsigned long long)skipped_acquires, (unsigned long long)skipped_flushes,
                 (unsigned long long)(deps.sdma - base.sdma),
                 (unsigned long long)(deps.peer - base.peer),
                 (unsigned long long)(deps.cpu - base.cpu));
    const uint64_t acquire_mem = perf().direct_kernels + perf().graph_pm4_nodes +
        perf().hcq_steps - skipped_acquires;
    const uint64_t release_mem = perf().direct_kernels + perf().graph_pm4_nodes + perf().hcq_batches;
    const uint64_t partial_flush = perf().direct_kernels + perf().graph_pm4_nodes +
        (perf().hcq_steps >= perf().hcq_batches ? perf().hcq_steps - perf().hcq_batches : 0) - skipped_flushes;
    std::fprintf(stderr,
        "[native-perf] tokens=%d doorbells=%llu host_waits=%llu host_wait_ms=%.3f "
        "ring_waits=%llu slot_waits=%llu\n",
        generated_tokens, (unsigned long long)submits, (unsigned long long)host_waits,
        host_wait_ns / 1e6, (unsigned long long)ring_waits, (unsigned long long)slot_waits);
    std::fprintf(stderr,
        "[native-perf] empty_doorbells=%llu empty_doorbells_per_token=%.3f\n",
        (unsigned long long)empty_submits,
        generated_tokens > 0 ? double(empty_submits) / generated_tokens : 0.0);
    // There is deliberately no sum of the per-queue GPU-timestamp figures here.
    // Overlapping queues each count their own gaps, so a sum over queues is not
    // GPU-wide idle -- it can exceed wall clock -- and it was read as one often
    // enough that the number is gone rather than deprecated. The per-queue
    // lines below are authoritative for one queue; the overlay line below them
    // is the GPU-wide answer.
    (void)gpu_idle_ns; (void)gpu_busy_ns; (void)gpu_wait_ns;
    (void)gpu_gaps; (void)gpu_stamp_errors; (void)gpu_stamp_dropped;
    // GPU-wide overlay: every compute queue and the SDMA queue of one device
    // merged on the GPU clock, so the uncovered time is time when *no* queue was
    // executing. The floor is the smallest gap the hardware leaves when the host
    // feeds it back to back (UKA_NATIVE_MIN_GAP_NS, measured by
    // uka-native-gpu-ts-probe); a gap at or below it is not recoverable by any
    // launch mechanism and is subtracted before the 3% judgement.
    const bool floor_given = [] {
        const char* env = std::getenv("UKA_NATIVE_MIN_GAP_NS");
        return env && *env;
    }();
    const uint64_t floor_env = floor_given
        ? strtoull(std::getenv("UKA_NATIVE_MIN_GAP_NS"), nullptr, 10) : 0;
    for (auto& ctx : s.devices) {
        if (!ctx.queue) continue;
        std::vector<uka::amd::GpuInterval> intervals;
        const auto append = [&intervals](const std::vector<uka::amd::GpuInterval>& more) {
            intervals.insert(intervals.end(), more.begin(), more.end());
        };
        append(ctx.queue->gpu_intervals());
        for (auto& queue : ctx.stream_queues)
            if (queue) append(queue->gpu_intervals());
        uka::amd::SdmaQueueStats sdma;
        double sdma_window_ms = 0;
        double sdma_window_start_s = 0, sdma_window_end_s = 0;
        size_t sdma_intervals = 0;
        if (ctx.sdma) {
            sdma = ctx.sdma->stats();
            const auto copies = ctx.sdma->gpu_intervals();
            const auto own = uka::amd::merge_gpu_intervals(copies, 0);
            sdma_window_ms = own.intervals
                ? double(own.end_ns - own.start_ns) / 1e6 : 0.0;
            sdma_window_start_s = double(own.start_ns) / 1e9;
            sdma_window_end_s = double(own.end_ns) / 1e9;
            sdma_intervals = own.intervals;
            append(copies);
        }
        if (intervals.empty()) continue;
        // Without an explicit floor, subtract the smallest gap this window
        // actually saw: under continuous submission that is the interval the
        // hardware cannot go below, so it is the part no launch can recover.
        const auto raw = uka::amd::merge_gpu_intervals(intervals, 0);
        const uint64_t floor_ns = floor_given ? floor_env : raw.min_gap_ns;
        const auto window = floor_ns == 0
            ? raw : uka::amd::merge_gpu_intervals(intervals, floor_ns);
        std::fprintf(stderr,
            "[native-perf-gpu] gpu=%u queues=%zu sdma_queue=%u intervals=%zu "
            "window_ms=%.3f busy_ms=%.3f idle_ms=%.3f recoverable_ms=%.3f "
            "floor_ns=%llu gaps=%llu gap_min_ns=%llu gap_p1_ns=%llu gap_p5_ns=%llu "
            "gap_median_ns=%llu idle_per_token_ms=%.3f recoverable_per_token_ms=%.3f "
            "sdma_busy_ms=%.3f sdma_wait_ms=%.3f sdma_clock_mhz=%.3f "
            "sdma_window_ms=%.3f sdma_intervals=%zu sdma_start_s=%.6f "
            "sdma_end_s=%.6f host_ms=%.3f\n",
            ctx.queue->stats().gpu,
            size_t(1) + ctx.stream_queues.size(),
            sdma.queue, window.intervals,
            double(window.end_ns - window.start_ns) / 1e6,
            window.busy_ns / 1e6, window.idle_ns / 1e6,
            window.recoverable_ns / 1e6, (unsigned long long)floor_ns,
            (unsigned long long)window.gaps,
            (unsigned long long)window.min_gap_ns,
            (unsigned long long)window.p1_gap_ns,
            (unsigned long long)window.p5_gap_ns,
            (unsigned long long)window.median_gap_ns,
            generated_tokens > 0 ? window.idle_ns / 1e6 / generated_tokens : 0.0,
            generated_tokens > 0 ? window.recoverable_ns / 1e6 / generated_tokens : 0.0,
            sdma.gpu_busy_ns / 1e6, sdma.gpu_wait_ns / 1e6,
            double(sdma.gpu_clock_hz) / 1e6, sdma_window_ms, sdma_intervals,
            sdma_window_start_s, sdma_window_end_s,
            perf().reset_at_ns
                ? double(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch()).count()
                      - perf().reset_at_ns) / 1e6
                : 0.0);
    }
    std::fprintf(stderr,
        "[native-perf] direct_kernels=%llu direct_submit_ms=%.3f graph_launches=%llu "
        "graph_nodes=%llu graph_pm4_nodes=%llu graph_pm4_submit_ms=%.3f graph_launch_ms=%.3f\n",
        (unsigned long long)perf().direct_kernels, perf().direct_submit_ms,
        (unsigned long long)perf().graph_launches, (unsigned long long)perf().graph_nodes,
        (unsigned long long)perf().graph_pm4_nodes, perf().graph_pm4_submit_ms,
        perf().graph_launch_ms);
    std::fprintf(stderr,
        "[native-perf] hcq_graph_launches=%llu hcq_batches=%llu hcq_steps=%llu "
        "hcq_replay_ms=%.3f\n",
        (unsigned long long)perf().hcq_graph_launches, (unsigned long long)perf().hcq_batches,
        (unsigned long long)perf().hcq_steps, perf().hcq_replay_ms);
    if (perf().h2d_total) {
        std::fprintf(stderr, "[native-perf] h2d_total=%llu", (unsigned long long)perf().h2d_total);
        for (size_t i = 0; i < perf().h2d_buckets.size(); ++i)
            if (perf().h2d_buckets[i])
                std::fprintf(stderr, " 2^%zu=%llu", i, (unsigned long long)perf().h2d_buckets[i]);
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr,
        "[native-perf] copies=%llu copy_bytes=%llu copy_wait_ms=%.3f copy_cpu_ms=%.3f "
        "memsets=%llu memset_bytes=%llu memset_wait_ms=%.3f memset_cpu_ms=%.3f "
        "write_values=%llu write_value_wait_ms=%.3f\n",
        (unsigned long long)perf().copies, (unsigned long long)perf().copy_bytes,
        perf().copy_wait_ms, perf().copy_cpu_ms,
        (unsigned long long)perf().memsets, (unsigned long long)perf().memset_bytes,
        perf().memset_wait_ms, perf().memset_cpu_ms,
        (unsigned long long)perf().write_values, perf().write_value_wait_ms);
    std::fprintf(stderr,
        "[native-perf] direct_sections=%llu direct_section_fallbacks=%llu "
        "direct_section_dispatches=%llu direct_section_copies=%llu "
        "direct_section_drains=%llu\n",
        (unsigned long long)perf().direct_sections,
        (unsigned long long)perf().direct_section_fallbacks,
        (unsigned long long)perf().direct_section_dispatches,
        (unsigned long long)perf().direct_section_copies,
        (unsigned long long)perf().direct_section_drains);
    if (!s.section_error.empty())
        std::fprintf(stderr, "[native-perf] direct_section_error=%s\n",
                     s.section_error.c_str());
    std::fprintf(stderr,
        "[native-perf] peer_bounce_copies=%llu peer_bounce_bytes=%llu "
        "peer_bounce_slot_wait_ms=%.3f\n",
        (unsigned long long)perf().bounce_copies,
        (unsigned long long)perf().bounce_bytes, perf().copy_slot_wait_ms);
    std::fprintf(stderr, "[native-perf] pinned_async_d2h=%llu draft_pinned_async_d2h=%llu\n",
                 (unsigned long long)perf().readback.pinned,
                 (unsigned long long)perf().readback.drafts);
    std::fprintf(stderr,
        "[native-perf] copy_fallback h2h=%llu/%.3f/%.3f h2d=%llu/%.3f/%.3f "
        "d2h=%llu/%.3f/%.3f d2d=%llu/%.3f/%.3f other=%llu/%.3f/%.3f\n",
        (unsigned long long)perf().fallback_copies[0], perf().fallback_wait_ms[0],
        perf().fallback_cpu_ms[0],
        (unsigned long long)perf().fallback_copies[1], perf().fallback_wait_ms[1],
        perf().fallback_cpu_ms[1],
        (unsigned long long)perf().fallback_copies[2], perf().fallback_wait_ms[2],
        perf().fallback_cpu_ms[2],
        (unsigned long long)perf().fallback_copies[3], perf().fallback_wait_ms[3],
        perf().fallback_cpu_ms[3],
        (unsigned long long)perf().fallback_copies[4], perf().fallback_wait_ms[4],
        perf().fallback_cpu_ms[4]);
    std::fprintf(stderr,
        "[native-perf] syncs stream=%llu event=%llu device=%llu event_queries=%llu "
        "pm4_acquire_mem=%llu pm4_release_mem=%llu cs_partial_flush=%llu "
        "gl2_inv=%llu gl2_wb=%llu gli_inv=%llu\n",
        (unsigned long long)perf().stream_syncs, (unsigned long long)perf().event_syncs,
        (unsigned long long)perf().device_syncs, (unsigned long long)perf().event_queries,
        (unsigned long long)acquire_mem, (unsigned long long)release_mem,
        (unsigned long long)partial_flush, (unsigned long long)acquire_mem,
        (unsigned long long)(acquire_mem + release_mem), (unsigned long long)acquire_mem);
    for (auto& ctx : s.devices) {
        if (!ctx.queue) continue;
        const auto print_queue = [&](NativeQueue& queue) {
            const auto q = queue.stats();
            // One queue on its own: the window is this queue's own span, so a
            // per-queue line can never be read as the device's idle.
            const auto own = uka::amd::merge_gpu_intervals(queue.gpu_intervals(), 0);
            std::fprintf(stderr,
                "[native-perf-queue] gpu=%u queue=%u submitted=%llu completed=%llu slot_waits=%llu ring_waits=%llu ib_replays=%llu ib_builds=%llu empty_doorbells=%llu gpu_ts_window_ms=%.3f gpu_ts_start_s=%.6f gpu_ts_end_s=%.6f gpu_ts_idle_ms=%.3f gpu_ts_idle_max_ms=%.3f gpu_ts_busy_ms=%.3f gpu_ts_wait_ms=%.3f gpu_ts_wait_max_ms=%.3f gpu_ts_gaps=%llu gpu_ts_stamp_errors=%llu gpu_ts_stamp_dropped=%llu gpu_ts_stamped=%llu gpu_ts_read=%llu gpu_ts_skipped=%llu gpu_clock_mhz=%.3f gpu_ts_stamp_entries=%llu\n",
                q.gpu, q.queue, (unsigned long long)q.submitted,
                (unsigned long long)q.completed, (unsigned long long)q.slot_waits,
                (unsigned long long)q.ring_waits, (unsigned long long)q.ib_replays,
                (unsigned long long)q.ib_builds, (unsigned long long)q.empty_submits,
                own.intervals ? double(own.end_ns - own.start_ns) / 1e6 : 0.0,
                double(own.start_ns) / 1e9, double(own.end_ns) / 1e9,
                q.gpu_idle_ns / 1e6,
                q.gpu_idle_max_ns / 1e6, q.gpu_busy_ns / 1e6,
                q.gpu_wait_ns / 1e6, q.gpu_wait_max_ns / 1e6,
                (unsigned long long)q.gpu_gaps,
                (unsigned long long)q.gpu_stamp_errors,
                (unsigned long long)q.gpu_stamp_dropped,
                (unsigned long long)q.gpu_stamp_written,
                (unsigned long long)q.gpu_stamp_read,
                (unsigned long long)q.gpu_stamp_skipped,
                double(q.gpu_clock_hz) / 1e6,
                (unsigned long long)q.gpu_stamp_entries);
        };
        print_queue(*ctx.queue);
        for (auto& queue : ctx.stream_queues)
            if (queue) print_queue(*queue);
        // Per-dispatch clock table (UKA_NATIVE_GPU_KERNELS). Each line is one
        // dispatch in submission order on that queue, so a reader can pair the
        // kernel name with the GPU interval and with the bytes the model-side
        // UKA_NATIVE_KERNEL_BYTES line reported for the same projection.
        if (std::getenv("UKA_NATIVE_GPU_KERNELS")) {
            const auto dump_kernels = [](uka::amd::NativeQueue& queue) {
                for (const auto& timing : queue.kernel_timings())
                    std::fprintf(stderr,
                        "[native-kernel-ts] gpu=%u queue=%u index=%llu name=%s start_ns=%llu end_ns=%llu ns=%llu\n",
                        timing.gpu, timing.queue,
                        (unsigned long long)timing.index, timing.name.c_str(),
                        (unsigned long long)timing.start_ns,
                        (unsigned long long)timing.end_ns,
                        (unsigned long long)(timing.end_ns - timing.start_ns));
            };
            dump_kernels(*ctx.queue);
            for (auto& queue : ctx.stream_queues)
                if (queue) dump_kernels(*queue);
        }
    }
    std::vector<std::pair<std::string, uint64_t>> counts(
        s.kernel_launch_counts.begin(), s.kernel_launch_counts.end());
    std::sort(counts.begin(), counts.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });
    const size_t limit = std::min<size_t>(counts.size(), 24);
    for (size_t i = 0; i < limit; ++i)
        std::fprintf(stderr, "[native-perf-kernel] %s count=%llu\n",
                     counts[i].first.c_str(), (unsigned long long)counts[i].second);
}

void** __hipRegisterFatBinary(const void* data) {
    try {
        struct Wrapper {
            uint32_t magic;
            uint32_t version;
            const void* binary;
            const void* unused;
        };
        const auto* wrapper = static_cast<const Wrapper*>(data);
        if (!wrapper || wrapper->magic != 0x48495046 || wrapper->version != 1 || !wrapper->binary)
            return nullptr;
        auto module = std::make_shared<ModuleImage>();
        try { module->hsaco["gfx1201"] = extract_hsaco(wrapper->binary, "gfx1201"); } catch (...) {}
        try { module->hsaco["gfx1151"] = extract_hsaco(wrapper->binary, "gfx1151"); } catch (...) {}
        if (module->hsaco.empty()) return nullptr;
        auto** handle = new (std::nothrow) void*(const_cast<void*>(data));
        if (!handle) return nullptr;
        State& s = state();
        std::lock_guard lock(s.mutex);
        s.modules.emplace(handle, std::move(module));
        return handle;
    } catch (...) {
        return nullptr;
    }
}

void __hipRegisterFunction(void** modules, const void* hostFunction, char*,
                           const char* deviceName, unsigned int, uint3*, uint3*,
                           dim3*, dim3*, int*) {
    if (!modules || !hostFunction || !deviceName) return;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.modules.find(modules);
    if (it == s.modules.end()) return;
    it->second->kernel_names[hostFunction] = deviceName;
    s.kernel_module[hostFunction] = it->second;
}

void __hipRegisterVar(void** modules, void* hostVar, char*, const char* deviceName,
                      int, size_t size, int, int) {
    if (!modules || !hostVar || !deviceName) return;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.modules.find(modules);
    if (it == s.modules.end()) return;
    s.device_vars[hostVar] = State::DeviceVar{it->second, deviceName, size};
}

void __hipUnregisterFatBinary(void**) {}

hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared,
                                      hipStream_t stream) {
    tls_config_grid = grid;
    tls_config_block = block;
    tls_config_shared = shared;
    tls_config_stream = stream;
    return hipSuccess;
}

hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared,
                                     hipStream_t* stream) {
    if (!grid || !block || !shared || !stream) return hipErrorInvalidValue;
    *grid = tls_config_grid;
    *block = tls_config_block;
    *shared = tls_config_shared;
    *stream = tls_config_stream;
    return hipSuccess;
}

hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                           void** args, size_t sharedMemBytes, hipStream_t stream) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    return launch_locked(s, function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
}

hipError_t hipGetDeviceCount(int* count) {
    if (!count) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    *count = device_count_locked(s);
    return hipSuccess;
}

hipError_t hipGetDevice(int* device) {
    if (!device) return hipErrorInvalidValue;
    *device = tls_current_device;
    return hipSuccess;
}

hipError_t hipSetDevice(int device) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (!valid_device_locked(s, device)) return hipErrorInvalidDevice;
    tls_current_device = device;
    return hipSuccess;
}

hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int device) {
    if (!prop) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (!valid_device_locked(s, device)) return hipErrorInvalidDevice;
    const auto& ctx = device_context_locked(s, device);
    std::memset(prop, 0, sizeof(*prop));
    std::snprintf(prop->name, sizeof(prop->name), "%s", ctx.device_name.c_str());
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s", ctx.arch_name.c_str());
    prop->totalGlobalMem = ctx.memory_bytes;
    prop->multiProcessorCount = ctx.cu_count;
    prop->integrated = ctx.integrated ? 1 : 0;
    prop->warpSize = 32;
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->maxThreadsPerBlock = 1024;
    prop->sharedMemPerBlock = 65536;
    prop->canMapHostMemory = 1;
    prop->unifiedAddressing = 1;
    return hipSuccess;
}

hipError_t hipRuntimeGetVersion(int* version) {
    if (!version) return hipErrorInvalidValue;
    *version = 70000000;
    return hipSuccess;
}

const char* hipGetErrorString(hipError_t error) {
    if (error == hipSuccess) return "hipSuccess";
    if (!tls_error_text.empty()) return tls_error_text.c_str();
    switch (error) {
    case hipErrorNotInitialized: return "native KFD runtime initialization failed";
    case hipErrorOutOfMemory: return "native allocation failed";
    case hipErrorInvalidValue: return "invalid value";
    case hipErrorInvalidDevice: return "invalid device";
    case hipErrorInvalidDeviceFunction: return "invalid device function";
    case hipErrorNotSupported: return "operation not supported by native runtime";
    case hipErrorNotReady: return "not ready";
    case hipErrorStreamCaptureUnsupported: return "unsupported operation during capture";
    case hipErrorCapturedEvent: return "host wait on a captured event";
    default: return "native runtime error";
    }
}

hipError_t hipGetLastError() {
    const hipError_t result = tls_last_error;
    tls_last_error = hipSuccess;
    return result;
}

hipError_t hipDeviceSynchronize() {
    if (perf_enabled()) ++perf().device_syncs;
    return synchronize_unlocked(state());
}

hipError_t hipMalloc(void** ptr, size_t size) {
    return allocate_impl(ptr, size, false);
}

hipError_t hipFree(void* ptr) {
    return free_impl(ptr);
}

hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int) {
    return allocate_impl(ptr, size, true);
}

hipError_t hipHostFree(void* ptr) {
    return free_impl(ptr);
}

hipError_t hipHostGetDevicePointer(void** device, void* host, unsigned int) {
    if (!device || !host) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    const AllocationRecord* record = allocation_containing_locked(s, host);
    if (!record || !allocation_accessible(*record, tls_current_device))
        return hipErrorInvalidValue;
    *device = host;
    return hipSuccess;
}

hipError_t hipHostRegister(void* ptr, size_t bytes, unsigned int) {
    if (!ptr || !bytes) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    const int device = valid_device_locked(s, tls_current_device) ? tls_current_device : 0;
    if (!ensure_device_locked(s, device))
        return fail(hipErrorNotInitialized, device_context_locked(s, device).init_error.c_str());
    try {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t begin = raw & ~(page - 1);
        if (raw > UINTPTR_MAX - (page - 1) || bytes > UINTPTR_MAX - (page - 1) - raw)
            return hipErrorInvalidValue;
        const uintptr_t end = (raw + bytes + page - 1) & ~(page - 1);
        if (end <= begin) return hipErrorInvalidValue;
        void* base = reinterpret_cast<void*>(begin);
        const size_t length = end - begin;
        if (s.allocations.contains(base)) return hipErrorInvalidValue;
        auto allocation = std::make_unique<NativeAllocation>(
            device_context_locked(s, device).device->register_userptr(base, length));
        AllocationRecord record{std::move(allocation), bytes, true, false, true, device, raw - begin};
        stamp_allocation_locked(s, record);
        s.allocations.emplace(base, std::move(record));
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native host registration", e);
    }
}

hipError_t hipHostUnregister(void* ptr) {
    if (!ptr) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        wait_idle_locked(s);
        const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
        for (auto it = s.allocations.begin(); it != s.allocations.end(); ++it) {
            const auto& record = it->second;
            if (!record.registration) continue;
            const uintptr_t base = record.allocation->va();
            if (address >= base && address < base + record.allocation->size()) {
                s.allocations.erase(it);
                // The address may be registered again, so bindings built against
                // the previous address space are stale from here on.
                ++s.allocation_epoch;
                return hipSuccess;
            }
        }
        return hipErrorInvalidValue;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native host unregistration", e);
    }
}

hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    return copy_memory_impl(state(), dst, src, bytes, kind, nullptr, true);
}

hipError_t uka_native_draft_readback(void* dst, const void* src, size_t bytes) {
    return copy_memory_impl(state(), dst, src, bytes, hipMemcpyDeviceToHost, nullptr, false, true);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t stream) {
    return copy_memory_impl(state(), dst, src, bytes, kind, stream, false);
}

hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                            size_t width, size_t height, hipMemcpyKind kind,
                            hipStream_t stream) {
    if (!height || !width) return hipSuccess;
    if (dpitch < width || spitch < width || (height - 1) > (SIZE_MAX - width) / std::max(dpitch, spitch))
        return hipErrorInvalidValue;
    if (dpitch == width && spitch == width)
        return copy_memory_impl(state(), dst, src, width * height, kind, stream, false);
    State& s = state();
    try {
        std::lock_guard lock(s.mutex);
        const auto* to = allocation_containing_locked(s, dst);
        const auto* from = allocation_containing_locked(s, src);
        const size_t dst_span = (height - 1) * dpitch + width;
        const size_t src_span = (height - 1) * spitch + width;
        if (!valid_range(to, dst, dst_span) || !valid_range(from, src, src_span))
            return hipErrorInvalidValue;
        // Batch local strided D2D copies on the compute queue. Peer and
        // host copies retain their transfer engine and ordering policy.
        const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t a = reinterpret_cast<uintptr_t>(src);
        const bool disjoint = d >= a ? d - a >= src_span : a - d >= dst_span;
        if (kind == hipMemcpyDeviceToDevice && height > 1 && disjoint &&
            ((d | a | width | dpitch | spitch) & 15) == 0 && to && from &&
            !to->host && !from->host && !section_active_locked(s)) {
            const int device = stream_state_locked(s, stream).device;
            if (to->device == device && from->device == device) {
                CopyRows rows{height, dpitch, spitch};
                if (capture_active_locked(s))
                    return capture_copy_locked(s, stream, device, false, dst, src, width,
                                               to, from, rows);
                if (perf_enabled()) {
                    ++perf().copies;
                    perf().copy_bytes += width * height;
                }
                void* args[] = {&dst, &src, &width, &rows.count, &rows.dpitch, &rows.spitch};
                return launch_locked(s, reinterpret_cast<const void*>(&uka_native_memcpy_2d_kernel),
                                     rows.grid(width), dim3(CopyRows::threads), args, 0, stream);
            }
        }
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native 2D copy", e);
    }
    for (size_t row = 0; row < height; ++row) {
        const hipError_t st = copy_memory_impl(
            s, static_cast<std::byte*>(dst) + row * dpitch,
            static_cast<const std::byte*>(src) + row * spitch, width, kind, stream, false);
        if (st != hipSuccess) return st;
    }
    return hipSuccess;
}

hipError_t hipMemset(void* dst, int value, size_t bytes) {
    return memset_impl(state(), dst, value, bytes, nullptr, true);
}

hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t stream) {
    return memset_impl(state(), dst, value, bytes, stream, false);
}

hipError_t hipMemcpyToSymbol(const void* symbol, const void* src, size_t count,
                             size_t offset, hipMemcpyKind kind) {
    if (!symbol || (!src && count)) return hipErrorInvalidValue;
    if (!count) return hipSuccess;
    if (kind != hipMemcpyHostToDevice && kind != hipMemcpyDefault)
        return fail(hipErrorInvalidValue, "hipMemcpyToSymbol supports host sources only");
    if (count % 4 || offset % 4)
        return fail(hipErrorInvalidValue, "hipMemcpyToSymbol requires dword alignment");
    State& s = state();
    std::lock_guard lock(s.mutex);
    const auto registered = s.device_vars.find(const_cast<void*>(symbol));
    if (registered == s.device_vars.end())
        return fail(hipErrorInvalidSymbol, "unregistered device symbol");
    const State::DeviceVar& var = registered->second;
    const int device = valid_device_locked(s, tls_current_device) ? tls_current_device : 0;
    if (!ensure_device_locked(s, device))
        return fail(hipErrorNotInitialized, device_context_locked(s, device).init_error.c_str());
    auto& ctx = device_context_locked(s, device);
    const auto hsaco = var.module->hsaco.find(ctx.arch_name);
    if (hsaco == var.module->hsaco.end())
        return fail(hipErrorNoBinaryForGpu, "module has no HSACO for this architecture");
    try {
        // Any kernel of the module materializes the shared load image, so the
        // symbol's image offset can be turned into a GPU address.
        const void* anchor = nullptr;
        for (const auto& [function, module] : s.kernel_module)
            if (module == var.module) { anchor = function; break; }
        if (!anchor) return fail(hipErrorInvalidSymbol, "module has no registered kernel");
        const KernelImage& image = kernel_image_locked(s, anchor, device);
        const uint64_t base = ctx.queue->image_va(image);
        const uint64_t address = base + hsaco_symbol_value(hsaco->second, var.name) + offset;
        const auto bytes = std::span<const std::byte>(static_cast<const std::byte*>(src), count);
        const uint64_t fence = ctx.queue->submit_write_bytes(address, bytes);
        ctx.queue->wait(fence, kWaitTimeout);
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "hipMemcpyToSymbol", e);
    }
}

hipError_t hipMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    if (!free_bytes || !total_bytes) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    const int device = valid_device_locked(s, tls_current_device) ? tls_current_device : 0;
    if (!valid_device_locked(s, device)) return hipErrorInvalidDevice;
    const auto& ctx = device_context_locked(s, device);
    try {
        if (ctx.integrated) {
            // An APU carves out a small VRAM window and serves large allocations
            // from system memory, so the render node's counters say nothing
            // about what this process can still map. Report the device's
            // allocatable size minus what this process already holds, which is
            // what HIP reports for the same device.
            size_t used = 0;
            for (const auto& [address, record] : s.allocations) {
                (void)address;
                if (record.device == device && !record.registration)
                    used += record.requested_bytes;
            }
            *total_bytes = ctx.memory_bytes;
            *free_bytes = ctx.memory_bytes > used ? ctx.memory_bytes - used : 0;
            return hipSuccess;
        }
        // amdgpu publishes whole-GPU VRAM counters for the render node, which is
        // what HIP reports as well: free memory is process independent.
        const auto counter = [&](const char* name) {
            std::ifstream file("/sys/class/drm/renderD" + std::to_string(render_minor(ctx.node)) +
                               "/device/" + name);
            size_t value = 0;
            if (!(file >> value)) throw std::runtime_error(std::string("cannot read ") + name);
            return value;
        };
        const size_t total = counter("mem_info_vram_total");
        const size_t used = counter("mem_info_vram_used");
        *total_bytes = total;
        *free_bytes = total > used ? total - used : 0;
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "hipMemGetInfo", e);
    }
}

hipError_t hipDeviceEnablePeerAccess(int peerDevice, unsigned int) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (!valid_device_locked(s, peerDevice)) return hipErrorInvalidDevice;
    // Every device this shim exposes lives in the same KFD process, so their
    // allocations are already addressable from each other's VM.
    return peerDevice == tls_current_device ? hipErrorInvalidDevice : hipSuccess;
}

hipError_t hipMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice,
                              size_t bytes, hipStream_t stream) {
    if (!bytes) return hipSuccess;
    {
        State& s = state();
        std::lock_guard lock(s.mutex);
        if (!valid_device_locked(s, dstDevice) || !valid_device_locked(s, srcDevice))
            return hipErrorInvalidDevice;
    }
    // Both endpoints are shared allocations, so the copy runs on the
    // destination device's queue and the peer VM sees the same addresses.
    const int saved = tls_current_device;
    tls_current_device = dstDevice;
    const hipError_t status = copy_memory_impl(state(), dst, src, bytes,
                                               hipMemcpyDeviceToDevice, stream, false);
    tls_current_device = saved;
    return status;
}

hipError_t hipStreamCreate(hipStream_t* stream) {
    return hipStreamCreateWithFlags(stream, 0);
}

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
    if (!stream) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto owned = std::make_unique<StreamState>();
    owned->device = valid_device_locked(s, tls_current_device) ? tls_current_device : 0;
    StreamState* raw = owned.get();
    hipStream_t handle = reinterpret_cast<hipStream_t>(raw);
    s.streams.emplace(handle, std::move(owned));
    *stream = handle;
    return hipSuccess;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
    if (!stream) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.streams.find(stream);
    if (it == s.streams.end()) return hipErrorInvalidResourceHandle;
    if (reject_captured_stream_locked(s, stream, *it->second)) return hipErrorStreamCaptureUnsupported;
    try {
        const int device = it->second->device;
        if (s.section.active && s.section.stream == stream) section_close_locked(s, "stream-destroy");
        if (ensure_device_locked(s, device)) {
            auto& ctx = device_context_locked(s, device);
            if (it->second->queue_index >= 0)
                wait_idle_queue(stream_queue_locked(s, *it->second));
            if (it->second->copy_dependency.value() && ctx.sdma)
                wait_copy_dependency_locked(ctx, it->second->copy_dependency);
            if (it->second->queue_index > 0)
                ctx.idle_stream_queues.push_back(it->second->queue_index);
        }
    } catch (...) {
        return hipErrorUnknown;
    }
    s.streams.erase(it);
    return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
    if (perf_enabled()) ++perf().stream_syncs;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        auto& ss = stream_state_locked(s, stream);
        if (reject_captured_stream_locked(s, stream, ss)) return hipErrorStreamCaptureUnsupported;
        section_close_locked(s, "stream-sync");
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        wait_idle_queue(stream_queue_locked(s, ss));
        auto& ctx = device_context_locked(s, ss.device);
        if (ss.copy_dependency.value() && ctx.sdma)
            wait_copy_dependency_locked(ctx, ss.copy_dependency);
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native stream synchronize", e);
    }
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned int) {
    if (!event) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.events.find(event);
    if (it == s.events.end()) return hipErrorInvalidResourceHandle;
    try {
        auto& ss = stream_state_locked(s, stream);
        // A wait is a submission, so it has to come after everything the bracket
        // recorded; otherwise the section's commands could be issued behind a
        // wait the model placed before them.
        section_close_locked(s, "event-wait");
        if (capture_active_locked(s)) {
            auto node = std::make_unique<ShimGraphNode>();
            node->kind = ShimGraphNode::Kind::event_wait;
            node->device = ss.device;
            node->stream = stream;
            node->event = event;
            push_capture_node_locked(s, std::move(node));
            return hipSuccess;
        }
        if (!it->second->recorded || (!it->second->fence && !it->second->sdma_token.value())) return hipSuccess;
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        auto& target_queue = stream_queue_locked(s, ss);
        if (it->second->token.value() && it->second->queue != &target_queue)
            target_queue.submit_wait(it->second->token, kWaitTimeout);
        if (it->second->sdma_token.value())
            target_queue.submit_wait(it->second->sdma_token, kWaitTimeout);
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native stream wait event", e);
    }
}

hipError_t hipEventCreate(hipEvent_t* event) {
    return hipEventCreateWithFlags(event, 0);
}

hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int flags) {
    if (!event) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto owned = std::make_unique<EventState>();
    owned->timing = !(flags & hipEventDisableTiming);
    EventState* raw = owned.get();
    hipEvent_t handle = reinterpret_cast<hipEvent_t>(raw);
    s.events.emplace(handle, std::move(owned));
    *event = handle;
    return hipSuccess;
}

hipError_t hipEventDestroy(hipEvent_t event) {
    if (!event) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.events.find(event);
    if (it == s.events.end()) return hipErrorInvalidResourceHandle;
    s.events.erase(it);
    return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
    return hipEventRecordWithFlags(event, stream, 0);
}

hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream, unsigned int flags) {
    if (!event) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.events.find(event);
    if (it == s.events.end()) return hipErrorInvalidResourceHandle;
    try {
        auto& ss = stream_state_locked(s, stream);
        if (capture_active_locked(s)) {
            // External publication events are consumed outside the device dependency
            // graph by the engine's diagnostic/publishing infrastructure. Ordinary
            // events become replay-time fence markers so multi-stream capture can
            // preserve cross-queue dependencies without freezing capture-time fences.
            if (!(flags & hipEventRecordExternal)) {
                auto node = std::make_unique<ShimGraphNode>();
                node->kind = ShimGraphNode::Kind::event_record;
                node->device = ss.device;
                node->stream = stream;
                node->event = event;
                push_capture_node_locked(s, std::move(node));
            }
            return hipSuccess;
        }
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        // The event publishes everything recorded so far, so the bracket has to
        // end before the fence is taken.
        section_close_locked(s, "event-record");
        auto& queue = stream_queue_locked(s, ss);
        it->second->device = ss.device;
        it->second->queue = &queue;
        it->second->fence = queue.last_submitted();
        if (it->second->fence)
            it->second->token = queue.published_fence(it->second->fence);
        else
            it->second->token = uka::amd::NativeFence{};
        // Stream copies retire on the SDMA timeline, not on the compute
        // timeline. Preserve both endpoints so EventSynchronize cannot let a
        // pinned staging producer overwrite memory while the copy engine is
        // still reading it.
        it->second->sdma_token = ss.copy_dependency;
        it->second->recorded = true;
        it->second->stamp = std::chrono::steady_clock::now();
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native event record", e);
    }
}

hipError_t hipEventQuery(hipEvent_t event) {
    if (!event) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.events.find(event);
    if (it == s.events.end()) return hipErrorInvalidResourceHandle;
    if (reject_captured_event_locked(s, event)) return hipErrorCapturedEvent;
    if (!it->second->recorded) return hipSuccess;
    if (perf_enabled()) ++perf().event_queries;
    if (!valid_device_locked(s, it->second->device)) return hipErrorInvalidDevice;
    auto& ctx = device_context_locked(s, it->second->device);
    NativeQueue* queue = it->second->queue ? it->second->queue : ctx.queue.get();
    if (queue && queue->poll_completed() < it->second->fence) return hipErrorNotReady;
    if (it->second->sdma_token.value() && ctx.sdma &&
        !copy_dependency_ready_locked(ctx, it->second->sdma_token))
        return hipErrorNotReady;
    return hipSuccess;
}

hipError_t hipEventSynchronize(hipEvent_t event) {
    if (!event) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.events.find(event);
    if (it == s.events.end()) return hipErrorInvalidResourceHandle;
    if (reject_captured_event_locked(s, event)) return hipErrorCapturedEvent;
    try {
        if (perf_enabled()) ++perf().event_syncs;
        if (it->second->recorded) {
            if (!ensure_device_locked(s, it->second->device))
                return fail(hipErrorNotInitialized, device_context_locked(s, it->second->device).init_error.c_str());
            auto& ctx = device_context_locked(s, it->second->device);
            if (it->second->sdma_token.value() && ctx.sdma)
                wait_copy_dependency_locked(ctx, it->second->sdma_token);
            NativeQueue* queue = it->second->queue ? it->second->queue : ctx.queue.get();
            if (it->second->fence && queue) queue->wait(it->second->fence, kWaitTimeout);
        }
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native event wait", e);
    }
}

hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
    if (!ms) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto a = s.events.find(start), b = s.events.find(stop);
    if (a == s.events.end() || b == s.events.end()) return hipErrorInvalidResourceHandle;
    *ms = std::chrono::duration<float, std::milli>(b->second->stamp - a->second->stamp).count();
    return hipSuccess;
}

hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        section_close_locked(s, "begin-capture");
        auto& ss = stream_state_locked(s, stream);
        if (ss.capturing || capture_active_locked(s)) return hipErrorStreamCaptureIsolation;
        ss.capturing = true;
        ss.capture_invalid = false;
        ss.capture_nodes.clear();
        s.capture_owner = &ss;
        return hipSuccess;
    } catch (...) {
        return hipErrorInvalidResourceHandle;
    }
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* out) {
    if (!out) return hipErrorInvalidValue;
    *out = nullptr;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        auto& ss = stream_state_locked(s, stream);
        if (!ss.capturing) return hipErrorStreamCaptureInvalidated;
        ss.capturing = false;
        s.capture_owner = nullptr;
        std::unordered_set<hipEvent_t> captured_records;
        for (const auto* node : ss.capture_nodes) {
            if (node->kind == ShimGraphNode::Kind::event_record)
                captured_records.insert(node->event);
            else if (node->kind == ShimGraphNode::Kind::event_wait && !captured_records.contains(node->event))
                ss.capture_invalid = true;
        }
        if (ss.capture_invalid) {
            for (auto* node : ss.capture_nodes) delete node;
            ss.capture_nodes.clear();
            return hipErrorStreamCaptureInvalidated;
        }
        auto graph = std::make_unique<ShimGraph>();
        graph->device = ss.device;
        graph->nodes.reserve(ss.capture_nodes.size());
        // A replay can target a different stream, even after the capturing
        // stream is gone. Only the origin follows the launch queue. Keep
        // explicit branches on their own device and event dependencies.
        for (auto* node : ss.capture_nodes) {
            node->origin = node->stream == stream && node->device == ss.device;
            graph->nodes.emplace_back(node);
        }
        ss.capture_nodes.clear();
        ShimGraph* raw = graph.get();
        hipGraph_t handle = reinterpret_cast<hipGraph_t>(raw);
        s.graphs.emplace(handle, std::move(graph));
        *out = handle;
        return hipSuccess;
    } catch (...) {
        return hipErrorInvalidResourceHandle;
    }
}

hipError_t hipGraphDestroy(hipGraph_t graph) {
    if (!graph) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.graphs.find(graph);
    if (it == s.graphs.end()) return hipErrorInvalidValue;
    s.graphs.erase(it);
    return hipSuccess;
}


void append_value(ShimGraphNode& node, const void* data, size_t bytes) {
    std::vector<std::byte> value(bytes);
    std::memcpy(value.data(), data, bytes);
    node.values.push_back(std::move(value));
}

bool convert_copy_node_locked(State& s, ShimGraphNode& node) {
    const bool fill = node.kind == ShimGraphNode::Kind::memset;
    if ((!fill && node.kind != ShimGraphNode::Kind::copy) || !node.copy_bytes) return true;
    if (fill && !device_fill(allocation_containing_locked(s, node.copy_dst),
                             node.device, node.copy_dst, node.copy_bytes)) return true;
    // Only lower endpoints whose mappings and lifetimes were both checked
    // during capture. A pageable pointer might have been registered since.
    if (node.copy_allocations.size() != (fill ? 1u : 2u)) return false;
    try {
        const auto& rows = node.copy_rows;
        const void* function = fill ? reinterpret_cast<const void*>(&uka_native_memset_kernel)
            : rows.count > 1
            ? reinterpret_cast<const void*>(&uka_native_memcpy_2d_kernel)
            : reinterpret_cast<const void*>(&uka_native_memcpy_kernel);
        const KernelImage& image = kernel_image_locked(s, function, node.device);
        node.kind = ShimGraphNode::Kind::kernel;
        node.kernel = &image;
        node.function = function;
        node.values.clear();
        append_value(node, &node.copy_dst, sizeof(node.copy_dst));
        if (fill) {
            const uint32_t word = fill_word(node.memset_value);
            append_value(node, &word, sizeof(word));
        } else {
            append_value(node, &node.copy_src, sizeof(node.copy_src));
        }
        append_value(node, &node.copy_bytes, sizeof(node.copy_bytes));
        if (rows.count > 1) {
            append_value(node, &rows.count, sizeof(rows.count));
            append_value(node, &rows.dpitch, sizeof(rows.dpitch));
            append_value(node, &rows.spitch, sizeof(rows.spitch));
        }
        node.params.assign(node.values.size(), nullptr);
        for (size_t i = 0; i < node.values.size(); ++i)
            node.params[i] = node.values[i].data();
        if (fill) {
            node.threads = {256, 1, 1};
            node.groups = {fill_blocks(node.copy_bytes), 1, 1};
        } else if (rows.count > 1) {
            const dim3 grid = rows.grid(node.copy_bytes);
            node.threads = {CopyRows::threads, 1, 1};
            node.groups = {grid.x, grid.y, grid.z};
        } else {
            node.threads = {256, 1, 1};
            const uint64_t blocks = (node.copy_bytes + node.threads[0] - 1) / node.threads[0];
            node.groups = {uint32_t(std::max<uint64_t>(1, std::min<uint64_t>(blocks, 4096))), 1, 1};
        }
        node.dynamic_lds = 0;
        return true;
    } catch (...) {
        return false;
    }
}

hipError_t hipGraphInstantiate(hipGraphExec_t* out, hipGraph_t graph,
                               hipGraphNode_t*, char*, size_t) {
    if (!out || !graph) return hipErrorInvalidValue;
    *out = nullptr;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto git = s.graphs.find(graph);
    if (git == s.graphs.end()) return hipErrorInvalidValue;
    auto exec = std::make_unique<ShimGraphExec>();
    exec->device = git->second->device;
    exec->nodes.reserve(git->second->nodes.size());
    for (size_t i = 0; i < git->second->nodes.size(); ++i) {
        exec->nodes.push_back(std::make_unique<ShimGraphNode>(*git->second->nodes[i]));
        for (const auto& allocation : exec->nodes.back()->copy_allocations) {
            if (allocation.expired()) return hipErrorInvalidValue;
            exec->copy_allocations.push_back(allocation);
        }
        convert_copy_node_locked(s, *exec->nodes.back());
        exec->source_index[reinterpret_cast<hipGraphNode_t>(git->second->nodes[i].get())] = i;
    }
    ShimGraphExec* raw = exec.get();
    hipGraphExec_t handle = reinterpret_cast<hipGraphExec_t>(raw);
    s.execs.emplace(handle, std::move(exec));
    *out = handle;
    return hipSuccess;
}

#ifdef UKA_TEST_NATIVE_SHIM
// Count allocated queues only if both live streams own distinct non-default queues.
size_t uka_test_stream_queue_count(hipStream_t a, hipStream_t b) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    const auto& x = stream_state_locked(s, a);
    const auto& y = stream_state_locked(s, b);
    if (x.device != y.device || x.queue_index <= 0 || y.queue_index <= 0 ||
        x.queue_index == y.queue_index) return 0;
    return device_context_locked(s, x.device).stream_queues.size();
}

// Isolated CPU fixture. No device discovery, allocations or submissions.
bool uka_test_capture_guards() {
    State& s = state();
    if (s.discovery_attempted) return false;
    s.discovery_attempted = true;
    hipStream_t stream{};
    hipEvent_t event{};
    hipGraph_t graph{};
    if (hipStreamCreate(&stream) != hipSuccess || hipEventCreate(&event) != hipSuccess) return false;
    auto begin = [&] { return hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess; };
    auto rejected = [&] {
        return hipStreamEndCapture(stream, &graph) == hipErrorStreamCaptureInvalidated && !graph;
    };
    if (!begin() || hipStreamSynchronize(stream) != hipErrorStreamCaptureUnsupported || !rejected())
        return false;
    if (!begin() || hipDeviceSynchronize() != hipErrorStreamCaptureUnsupported || !rejected())
        return false;
    if (!begin() || hipStreamDestroy(stream) != hipErrorStreamCaptureUnsupported || !rejected())
        return false;
    uint32_t unmapped = 0;
    if (!begin() || hipStreamWriteValue32(stream, &unmapped, 1, 0) != hipErrorInvalidValue || !rejected())
        return false;
    if (!begin() || hipStreamWaitValue32(stream, &unmapped, 1, hipStreamWaitValueEq, UINT32_MAX)
                        != hipErrorInvalidValue || !rejected()) return false;
    for (auto observe : {hipEventQuery, hipEventSynchronize}) {
        if (!begin() || hipEventRecord(event, stream) != hipSuccess ||
            observe(event) != hipErrorCapturedEvent || !rejected()) return false;
    }
    // A helper record must still belong to the primary default capture.
    s.devices.resize(2);
    if (hipStreamBeginCapture(nullptr, hipStreamCaptureModeRelaxed) != hipSuccess ||
        hipSetDevice(1) != hipSuccess || hipEventRecord(event, nullptr) != hipSuccess ||
        hipSetDevice(0) != hipSuccess || hipEventQuery(event) != hipErrorCapturedEvent ||
        hipStreamEndCapture(nullptr, &graph) != hipErrorStreamCaptureInvalidated || graph)
        return false;
    s.devices.clear();
    AllocationRecord primary, shared;
    primary.device = 0;
    shared.shared = true;
    if (!begin() || capture_access_allowed(s, 1, false, &primary) || !rejected()) return false;
    if (!begin() || capture_access_allowed(s, 0, true, &shared) || !rejected()) return false;
    if (!begin() || !capture_access_allowed(s, 1, false, &shared) ||
        hipStreamEndCapture(stream, &graph) != hipSuccess || !graph ||
        hipGraphDestroy(graph) != hipSuccess) return false;
    auto copy = [&](int device, bool sync, bool reverse) {
        return capture_copy_locked(s, stream, device, sync, &shared, &primary, 1,
                                   reverse ? &primary : &shared, reverse ? &shared : &primary);
    };
    for (bool reverse : {false, true}) {
        if (!begin() || copy(1, false, reverse) != hipErrorStreamCaptureUnsupported || !rejected())
            return false;
    }
    if (!begin() || copy(0, true, false) != hipErrorStreamCaptureUnsupported || !rejected())
        return false;
    return begin() && copy(0, false, false) == hipSuccess &&
           hipEventRecord(event, stream) == hipSuccess && hipStreamWaitEvent(stream, event, 0) == hipSuccess &&
           hipStreamEndCapture(stream, &graph) == hipSuccess && graph &&
           hipGraphDestroy(graph) == hipSuccess && hipEventDestroy(event) == hipSuccess &&
           hipStreamDestroy(stream) == hipSuccess;
}

bool uka_test_replayed_fixed_ib(hipGraphExec_t exec) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    const auto it = s.execs.find(exec);
    return it != s.execs.end() && it->second->fixed_ib && it->second->hcq_active &&
           it->second->hcq_batches.size() == 1 &&
           it->second->hcq_batches.front().chain->stats().replay_count == 1;
}
#endif

bool uka_native_fixed_ib(hipGraphExec_t exec) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.execs.find(exec);
    if (it == s.execs.end() || it->second->hcq_attempted) return false;
    const auto& nodes = it->second->nodes;
    if (nodes.empty() || nodes.size() > uka::amd::hcq::max_steps) return false;
    for (const auto& node : nodes)
        if (node->kind != ShimGraphNode::Kind::kernel ||
            node->stream != nodes.front()->stream || node->device != it->second->device)
            return false;
    it->second->fixed_ib = true;
    return true;
}

hipError_t hipGraphUpload(hipGraphExec_t, hipStream_t) {
    return hipSuccess;
}

hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) try {
    if (!exec) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.execs.find(exec);
    if (it == s.execs.end()) return hipErrorInvalidValue;
    auto& graph = *it->second;
    // Bounds are immutable for the lifetime checked here, including copies
    // lowered to kernels or HCQ batches. Check before submitting any node.
    for (const auto& allocation : graph.copy_allocations)
        if (allocation.expired()) return hipErrorInvalidValue;
    if (!ensure_device_locked(s, graph.device))
        return fail(hipErrorNotInitialized, device_context_locked(s, graph.device).init_error.c_str());
    section_close_locked(s, "graph-launch");
    auto& ss = stream_state_locked(s, stream);
    if (ss.device != graph.device)
        return fail(hipErrorInvalidDevice, "native graph launched on a different device stream");
    auto& queue = graph_queue_locked(s, ss);
    const double launch0 = perf_enabled() ? perf_now_ms() : 0.0;
    if (perf_enabled()) {
        ++perf().graph_launches;
        perf().graph_nodes += graph.nodes.size();
    }
    if (!graph.hcq_attempted || graph.hcq_queue != &queue) {
        graph.hcq_batches.clear();
        graph.hcq_attempted = true;
        graph.hcq_queue = &queue;
        graph.hcq_active = build_hcq_batches_locked(s, graph, queue);
        if (s.debug && graph.hcq_active)
            std::fprintf(stderr, "[native-shim] HCQ graph replay active: batches=%zu nodes=%zu\n",
                         graph.hcq_batches.size(), graph.nodes.size());
    }
    if (graph.hcq_active) {
        if (perf_enabled()) ++perf().hcq_graph_launches;
        const hipError_t st = execute_hcq_graph_locked(s, graph);
        if (perf_enabled()) perf().graph_launch_ms += perf_now_ms() - launch0;
        return st;
    }
    CapturedEventMap captured_events;
    for (auto& node : graph.nodes) {
        const hipError_t st = execute_graph_node(s, *node, queue, ss.device, stream, captured_events);
        if (st != hipSuccess) {
            if (perf_enabled()) perf().graph_launch_ms += perf_now_ms() - launch0;
            return st;
        }
    }
    if (perf_enabled()) perf().graph_launch_ms += perf_now_ms() - launch0;
    return hipSuccess;
} catch (const std::exception& e) {
    return fail_exception(hipErrorUnknown, "native graph launch", e);
}

hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
    if (!exec) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.execs.find(exec);
    if (it == s.execs.end()) return hipErrorInvalidValue;
    s.execs.erase(it);
    return hipSuccess;
}

hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t* nodes, size_t* count) {
    if (!count) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.graphs.find(graph);
    if (it == s.graphs.end()) return hipErrorInvalidValue;
    const size_t n = it->second->nodes.size();
    if (!nodes) {
        *count = n;
        return hipSuccess;
    }
    if (*count < n) return hipErrorInvalidValue;
    for (size_t i = 0; i < n; ++i)
        nodes[i] = reinterpret_cast<hipGraphNode_t>(it->second->nodes[i].get());
    *count = n;
    return hipSuccess;
}

hipError_t hipGraphNodeGetType(hipGraphNode_t node, hipGraphNodeType* type) {
    if (!node || !type) return hipErrorInvalidValue;
    const auto* n = reinterpret_cast<const ShimGraphNode*>(node);
    switch (n->kind) {
    case ShimGraphNode::Kind::kernel: *type = hipGraphNodeTypeKernel; break;
    case ShimGraphNode::Kind::copy: *type = hipGraphNodeTypeMemcpy; break;
    case ShimGraphNode::Kind::memset: *type = hipGraphNodeTypeMemset; break;
    case ShimGraphNode::Kind::write_value:
    case ShimGraphNode::Kind::wait_value:
    case ShimGraphNode::Kind::event_record:
    case ShimGraphNode::Kind::event_wait: *type = hipGraphNodeTypeEmpty; break;
    }
    return hipSuccess;
}

hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node, hipKernelNodeParams* out) {
    if (!node || !out) return hipErrorInvalidValue;
    auto* n = reinterpret_cast<ShimGraphNode*>(node);
    if (n->kind != ShimGraphNode::Kind::kernel) return hipErrorInvalidValue;
    out->blockDim = dim3(n->threads[0], n->threads[1], n->threads[2]);
    out->gridDim = dim3(n->groups[0], n->groups[1], n->groups[2]);
    out->sharedMemBytes = n->dynamic_lds;
    out->func = const_cast<void*>(n->function);
    out->extra = nullptr;
    out->kernelParams = n->params.data();
    return hipSuccess;
}

hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node, const hipKernelNodeParams* params) {
    if (!node || !params) return hipErrorInvalidValue;
    auto* n = reinterpret_cast<ShimGraphNode*>(node);
    if (n->kind != ShimGraphNode::Kind::kernel) return hipErrorInvalidValue;
    n->threads = {params->blockDim.x, params->blockDim.y, params->blockDim.z};
    n->groups = {params->gridDim.x, params->gridDim.y, params->gridDim.z};
    n->dynamic_lds = params->sharedMemBytes;
    n->function = params->func;
    if (params->kernelParams) {
        // HIP copies kernel argument values into the node when SetParams is
        // called. Do not retain pointers into caller or source-graph storage.
        for (size_t i = 0; i < n->values.size(); ++i) {
            if (!params->kernelParams[i]) return hipErrorInvalidValue;
            std::memcpy(n->values[i].data(), params->kernelParams[i], n->values[i].size());
            n->params[i] = n->values[i].data();
        }
    }
    return hipSuccess;
}

hipError_t hipGraphExecKernelNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                           const hipKernelNodeParams* params) {
    if (!exec || !node || !params) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.execs.find(exec);
    if (it == s.execs.end()) return hipErrorInvalidValue;
    auto index = it->second->source_index.find(node);
    if (index == it->second->source_index.end()) return hipErrorInvalidValue;
    if (it->second->fixed_ib) it->second->hcq_attempted = false;
    return hipGraphKernelNodeSetParams(
        reinterpret_cast<hipGraphNode_t>(it->second->nodes[index->second].get()), params);
}

hipError_t hipStreamWriteValue32(hipStream_t stream, void* ptr, uint32_t value, unsigned int) {
    if (!ptr) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        auto& ss = stream_state_locked(s, stream);
        if (capture_active_locked(s)) {
            auto node = std::make_unique<ShimGraphNode>();
            if (!memory_access_valid_locked(s, ptr, ss.device)) {
                capture_state_locked(s).capture_invalid = true;
                return hipErrorInvalidValue;
            }
            node->copy_allocations.push_back(allocation_containing_locked(s, ptr)->lifetime);
            node->kind = ShimGraphNode::Kind::write_value;
            node->device = ss.device;
            node->stream = stream;
            node->copy_dst = ptr;
            node->value32 = value;
            push_capture_node_locked(s, std::move(node));
            return hipSuccess;
        }
        section_close_locked(s, "write-value");
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        if (perf_enabled()) ++perf().write_values;
        return execute_write_value_locked(s, device_context_locked(s, ss.device),
                                          stream_queue_locked(s, ss), ptr, value);
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native stream write value", e);
    }
}

hipError_t hipStreamWaitValue32(hipStream_t stream, void* ptr, uint32_t value, unsigned int flags,
                                uint32_t mask) {
    if (!ptr) return hipErrorInvalidValue;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        auto& ss = stream_state_locked(s, stream);
        if (capture_active_locked(s)) {
            auto node = std::make_unique<ShimGraphNode>();
            if (!memory_access_valid_locked(s, ptr, ss.device)) {
                capture_state_locked(s).capture_invalid = true;
                return hipErrorInvalidValue;
            }
            node->copy_allocations.push_back(allocation_containing_locked(s, ptr)->lifetime);
            node->kind = ShimGraphNode::Kind::wait_value;
            node->device = ss.device;
            node->stream = stream;
            node->copy_dst = ptr;
            node->value32 = value;
            node->wait_flags = flags;
            node->wait_mask = mask;
            push_capture_node_locked(s, std::move(node));
            return hipSuccess;
        }
        section_close_locked(s, "wait-value");
        if (!ensure_device_locked(s, ss.device))
            return fail(hipErrorNotInitialized, device_context_locked(s, ss.device).init_error.c_str());
        return execute_wait_value_locked(s, device_context_locked(s, ss.device),
                                         stream_queue_locked(s, ss), ptr,
                                         value, flags, mask);
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native stream wait value", e);
    }
}

// MIX1 ships its wave32 kernels as a standalone HSACO rather than through the
// compiler-generated fat-binary registration path.  These driver-module entry
// points map that object directly onto the same KernelImage cache used by
// ordinary native kernel launches.
hipError_t hipModuleLoadData(hipModule_t* out, const void* image) {
    if (!out || !image) return hipErrorInvalidValue;
    *out = nullptr;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        *out = register_driver_module(s, load_module_hsaco_image(image));
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native module load", e);
    }
}

hipError_t hipModuleLoad(hipModule_t* out, const char* path) {
    if (!out || !path) return hipErrorInvalidValue;
    *out = nullptr;
    State& s = state();
    std::lock_guard lock(s.mutex);
    try {
        *out = register_driver_module(s, load_module_hsaco_file(path));
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native module file load", e);
    }
}

hipError_t hipModuleUnload(hipModule_t module) {
    if (!module) return hipSuccess;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.driver_modules.find(module);
    if (it == s.driver_modules.end()) return hipErrorInvalidResourceHandle;
    s.driver_modules.erase(it);
    return hipSuccess;
}

hipError_t hipModuleGetFunction(hipFunction_t* out, hipModule_t module, const char* name) {
    if (!out || !module || !name || !*name) return hipErrorInvalidValue;
    *out = nullptr;
    State& s = state();
    std::lock_guard lock(s.mutex);
    auto it = s.driver_modules.find(module);
    if (it == s.driver_modules.end()) return hipErrorInvalidResourceHandle;
    try {
        ModuleImage& image = *it->second;
        bool validated = false;
        for (const auto& [arch, bytes] : image.hsaco) {
            (void)uka::amd::load_hsaco(bytes, arch, name);
            validated = true;
        }
        if (!validated) return fail(hipErrorInvalidDeviceFunction, "native module has no supported HSACO");
        auto& record = image.functions[name];
        if (!record) record = std::make_unique<ModuleImage::FunctionRecord>(ModuleImage::FunctionRecord{name});
        const void* key = record.get();
        image.kernel_names[key] = name;
        s.kernel_module[key] = it->second;
        *out = reinterpret_cast<hipFunction_t>(record.get());
        return hipSuccess;
    } catch (const std::exception& e) {
        return fail_exception(hipErrorInvalidDeviceFunction, "native module function lookup", e);
    }
}

hipError_t hipModuleLaunchKernel(hipFunction_t function, unsigned gx, unsigned gy, unsigned gz,
                                unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                hipStream_t stream, void** params, void** extra) {
    State& s = state();
    if (params) {
        std::lock_guard lock(s.mutex);
        return launch_locked(s, reinterpret_cast<const void*>(function), dim3(gx, gy, gz),
                             dim3(bx, by, bz), params, shared, stream);
    }
    if (!extra) return hipErrorInvalidValue;
    void* buffer = nullptr;
    size_t buffer_size = 0;
    for (size_t i = 0; extra[i] != HIP_LAUNCH_PARAM_END; i += 2) {
        if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) buffer = extra[i + 1];
        else if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) {
            if (!extra[i + 1]) return hipErrorInvalidValue;
            buffer_size = *static_cast<size_t*>(extra[i + 1]);
        } else {
            return hipErrorInvalidValue;
        }
    }
    if (!buffer) return hipErrorInvalidValue;
    std::lock_guard lock(s.mutex);
    try {
        auto& ss = stream_state_locked(s, stream);
        const KernelImage& image = kernel_image_locked(s, reinterpret_cast<const void*>(function), ss.device);
        std::vector<void*> unpacked;
        unpacked.reserve(image.explicit_argument_count);
        const auto* bytes = static_cast<const std::byte*>(buffer);
        for (const auto& arg : image.arguments) {
            if (arg.hidden) continue;
            if (arg.offset >= buffer_size || arg.size > buffer_size - arg.offset)
                return fail(hipErrorInvalidValue, "native module launch argument buffer is too small");
            unpacked.push_back(const_cast<std::byte*>(bytes + arg.offset));
        }
        return launch_locked(s, reinterpret_cast<const void*>(function), dim3(gx, gy, gz),
                             dim3(bx, by, bz), unpacked.data(), shared, stream);
    } catch (const std::exception& e) {
        return fail_exception(hipErrorUnknown, "native module kernel launch", e);
    }
}

} // extern "C"
