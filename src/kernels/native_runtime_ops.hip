#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

extern "C" __global__ void uka_native_memcpy_kernel(std::byte* dst, const std::byte* src,
                                                    uint64_t bytes) {
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if ((reinterpret_cast<uintptr_t>(dst) & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(src) & 3) == 0) {
    const uint64_t words = bytes >> 2;
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    for (uint64_t i = tid; i < words; i += stride) d32[i] = s32[i];
    for (uint64_t i = (words << 2) + tid; i < bytes; i += stride) dst[i] = src[i];
    return;
  }
  for (uint64_t i = tid; i < bytes; i += stride) dst[i] = src[i];
}
