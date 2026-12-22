#pragma once
// KV cache writes. Kept out of the model header so the zero-peak rule below can
// be exercised on a device without building the whole engine.
#include "device.hpp"
#include "exl3_int8.hpp"
#include <hip/hip_runtime.h>

namespace nano {

// The FP8 codebook of reference.hpp, evaluated instead of looked up.
__device__ __forceinline__ float exl3_fp8(byte x) {
  int m = x & 127, e = m >> 3;
  if (m == 127)
    return NAN;
  float v = ldexpf(float((m & 7) + (e ? 8 : 0)), max(1, e) - 10);
  return x & 128 ? -v : v;
}

// Interleave the k/v projections of one attention layer into the FP8 KV cache.
// The host interleaves k then v per row and runs quantize(k, 128); this does the
// same, one block per row, four 128-wide groups each.
//
// A group whose peak is zero has to be written as zeros. The host's quantize()
// does that (its scale is 1), and the cache is append-only, so skipping the
// write would leave whatever the previous request left in this position: a
// zero row would silently attend over an old key. The barrier at the end of
// the group is what makes the `continue` safe, because the shared peak array is
// reused by the next group.
__global__ __launch_bounds__(128) void kv_store(const float *__restrict__ qkv,
                                                float *__restrict__ kv,
                                                int rows, int pos, int query,
                                                bool fp8) {
  const float *k = qkv + size_t(rows) * query + size_t(blockIdx.x) * 256;
  const float *v = qkv + size_t(rows) * (query + 256) + size_t(blockIdx.x) * 256;
  float *dst = kv + size_t(pos + blockIdx.x) * 512;
  auto at = [&](int i) { return i < 256 ? k[i] : v[i - 256]; };
  for (int g = 0; g < 4; g++) {
    const int b = g * 128;
    __shared__ float sp[128];
    float peak = 0;
    for (int j = threadIdx.x; j < 128; j += blockDim.x)
      peak = fmaxf(peak, fabsf(at(b + j)));
    sp[threadIdx.x] = peak;
    __syncthreads();
    for (int step = 1; step < 128; step *= 2) {
      if (!(threadIdx.x & (2 * step - 1)))
        sp[threadIdx.x] = fmaxf(sp[threadIdx.x], sp[threadIdx.x + step]);
      __syncthreads();
    }
    peak = sp[0];
    // The scale is a power of two, so a last-bit difference in log2f cannot
    // move it: the ceiling pins it and exp2f of an integer is exact. A zero
    // peak leaves z at 1, which writes zeros rather than nothing.
    const float z = (fp8 && peak) ? exp2f(ceilf(log2f(peak / 448.f))) : 1.f;
    for (int j = threadIdx.x; j < 128; j += blockDim.x) {
      float x = at(b + j);
      dst[b + j] = fp8 ? exl3_fp8(encode8(x / z)) * z : x;
    }
    __syncthreads();
  }
}
} // namespace nano
