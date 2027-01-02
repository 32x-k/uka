// The PCLQ object uses per-thread default stream launch symbols. Both
// Glimmer direct workers have a single submitter. Preserve the stream
// identity for capture, with blocking copies on the same implicit queue.
#include <hip/hip_runtime_api.h>

extern "C" {
hipError_t hipLaunchKernel_spt(const void* fn, dim3 grid, dim3 block, void** args,
                               size_t shared, hipStream_t stream) {
    return hipLaunchKernel(fn, grid, block, args, shared, stream ? stream : hipStreamPerThread);
}
hipError_t hipMemcpyAsync_spt(void* dst, const void* src, size_t bytes,
                              hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, bytes, kind, stream ? stream : hipStreamPerThread);
}
hipError_t hipMemcpy_spt(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    return hipMemcpy(dst, src, bytes, kind);
}
hipError_t hipMemsetAsync_spt(void* dst, int value, size_t bytes, hipStream_t stream) {
    return hipMemsetAsync(dst, value, bytes, stream ? stream : hipStreamPerThread);
}
hipError_t hipStreamSynchronize_spt(hipStream_t stream) {
    return hipStreamSynchronize(stream ? stream : hipStreamPerThread);
}
} // extern "C"
