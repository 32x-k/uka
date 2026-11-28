#include "uka/exl3.hpp"
#include <cstring>
#include <hip/hip_runtime.h>

namespace uka {
namespace {
using half = _Float16;
using half8 = half __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

__device__ half weight(Exl3Matrix w, int k, int n) {
  const int words = w.bits * 16;
  auto p = static_cast<const uint16_t *>(w.trellis) +
           (size_t(k / 16) * (w.rows / 16) + n / 16) * words;
  int r = k % 16, c = n % 16;
  int pos =
      ((c % 8) * 4 + (r % 8) / 2) * 8 + (r % 2) + (r / 8) * 2 + (c / 8) * 4;
  int end = (pos + 1) * w.bits - 1;
  int word = end / 16;
  int prev = word ? word - 1 : words - 1;
  uint32_t window = (uint32_t(p[prev ^ 1]) << 16) | p[word ^ 1];
  uint32_t x = uint16_t(window >> (15 - end % 16));
  if (w.cb == Exl3Codebook::MUL1) {
    x *= 0x83dcd12d;
    int sum =
        1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    return sum * float(__builtin_bit_cast(half, uint16_t(0x1eee))) +
           float(__builtin_bit_cast(half, uint16_t(0xc931)));
  }
  x = w.cb == Exl3Codebook::MCG ? x * 0xcbac1fed : x * 89226354u + 64248484u;
  x = (x & 0x8fff8fff) ^ 0x3b603b60;
  return float(__builtin_bit_cast(half, uint16_t(x))) +
         float(__builtin_bit_cast(half, uint16_t(x >> 16)));
}

template <bool Input>
__global__ void hadamard(const half *x, const half *scale, half *scratch,
                         float *y, int width) {
  __shared__ float lds[128];
  int lane = threadIdx.x;
  int col = blockIdx.x * 128 + lane;
  size_t idx = size_t(blockIdx.y) * width + col;
  float v;
  if constexpr (Input)
    v = float(x[idx]) * float(scale[col]);
  else
    v = y[idx];
  for (int bit = 1; bit < 128; bit *= 2) {
    float other;
    if (bit < 32)
      other = __shfl_xor(v, bit, 32);
    else {
      lds[lane] = v;
      __syncthreads();
      other = lds[lane ^ bit];
      __syncthreads();
    }
    v = other + ((lane & bit) ? -v : v);
  }
  constexpr float norm = 0.08838834764831844f;
  if constexpr (Input)
    scratch[idx] = v * norm;
  else
    y[idx] = v * norm * float(scale[col]);
}

__global__ void gemv(Exl3Matrix w, const half *x, float *y) {
  int lane = threadIdx.x % 32;
  int n = blockIdx.x * 8 + threadIdx.x / 32;
  float acc = 0;
  for (int k = lane; k < w.cols; k += 32)
    acc = fmaf(float(weight(w, k, n)),
               float(x[size_t(blockIdx.y) * w.cols + k]), acc);
  for (int i = 16; i; i /= 2)
    acc += __shfl_down(acc, i, 32);
  if (!lane)
    y[size_t(blockIdx.y) * w.rows + n] = acc;
}

__global__ void gemm(Exl3Matrix w, const half *x, float *y, int m) {
#if defined(__gfx1201__)
  __shared__ half tile[16][16];
  int lane = threadIdx.x, col = lane % 16, halfbase = (lane / 16) * 8;
  int n = blockIdx.x * 16 + col, token = blockIdx.y * 16 + col;
  float8 acc{};
  for (int k = 0; k < w.cols; k += 16) {
    for (int i = lane; i < 256; i += 32)
      tile[i % 16][i / 16] = weight(w, k + i / 16, blockIdx.x * 16 + i % 16);
    __syncthreads();
    half8 a, b;
    for (int i = 0; i < 8; ++i) {
      a[i] = token < m ? x[size_t(token) * w.cols + k + halfbase + i] : half(0);
      b[i] = tile[col][halfbase + i];
    }
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
    __syncthreads();
  }
  for (int i = 0; i < 8; ++i) {
    int row = blockIdx.y * 16 + halfbase + i;
    if (row < m)
      y[size_t(row) * w.rows + n] = acc[i];
  }
#endif
}

hipError_t launch(bool multi, Exl3Matrix w, const half *x, float *y,
                  half *scratch, int m, hipStream_t s) {
  if (!w.valid() || !x || !y || !scratch || w.rows <= 0 || w.cols <= 0 ||
      w.rows % 128 || w.cols % 128 || w.bits < 2 || w.bits > 3 || w.half_k ||
      w.trellis_bytes != size_t(w.rows) * w.cols / 8 * w.bits || m < 1 ||
      (multi ? m < 8 : m > 8))
    return hipErrorInvalidValue;
  if (multi) {
    int device;
    hipDeviceProp_t props;
    auto err = hipGetDevice(&device);
    if (err != hipSuccess)
      return err;
    err = hipGetDeviceProperties(&props, device);
    if (err != hipSuccess)
      return err;
    if (strncmp(props.gcnArchName, "gfx1201", 7))
      return hipErrorNotSupported;
  }
  hadamard<true><<<dim3(w.cols / 128, m), 128, 0, s>>>(
      x, static_cast<const half *>(w.suh), scratch, y, w.cols);
  auto err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (multi)
    gemm<<<dim3(w.rows / 16, (unsigned(m) + 15) / 16), 32, 0, s>>>(w, scratch,
                                                                   y, m);
  else
    gemv<<<dim3(w.rows / 8, m), 256, 0, s>>>(w, scratch, y);
  err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  hadamard<false><<<dim3(w.rows / 128, m), 128, 0, s>>>(
      x, static_cast<const half *>(w.svh), scratch, y, w.rows);
  return hipGetLastError();
}
} // namespace
hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const half *x, float *y,
                                half *scratch, int m, hipStream_t s) {
  return launch(false, w, x, y, scratch, m, s);
}
hipError_t launch_exl3_gemm_wmma(Exl3Matrix w, const half *x, float *y,
                                 half *scratch, int m, hipStream_t s) {
  return launch(true, w, x, y, scratch, m, s);
}
} // namespace uka
