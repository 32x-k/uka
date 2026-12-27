#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

// The shim has checked the device mapping and both 16-byte boundaries.
extern "C" __global__ void uka_native_memset_kernel(std::byte* dst, uint32_t word,
                                                    uint64_t bytes) {
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint4 value = make_uint4(word, word, word, word);
  auto* data = reinterpret_cast<uint4*>(dst);
  for (uint64_t i = tid; i < bytes / sizeof(uint4); i += stride)
    data[i] = value;
}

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

// The shim validates both complete spans and 16-byte alignment, including
// pitches. One dispatch covers all rows without reading or writing padding.
extern "C" __global__ void uka_native_memcpy_2d_kernel(
    std::byte* dst, const std::byte* src, uint64_t width, uint64_t rows,
    uint64_t dpitch, uint64_t spitch) {
  const uint64_t col = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t r = blockIdx.y; r < rows; r += gridDim.y) {
    auto* d = reinterpret_cast<uint4*>(dst + r * dpitch);
    auto* s = reinterpret_cast<const uint4*>(src + r * spitch);
    for (uint64_t i = col; i < width / sizeof(uint4); i += stride)
      d[i] = s[i];
  }
}
