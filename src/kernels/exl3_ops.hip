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

using float4 = float __attribute__((ext_vector_type(4)));
using half2 = half __attribute__((ext_vector_type(2)));

__device__ float4 rotate128(float4 v, int lane) {
#pragma unroll
  for (int bit = 1; bit <= 2; bit *= 2) {
    float4 old = v;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = old[i ^ bit] + ((i & bit) ? -old[i] : old[i]);
  }
#pragma unroll
  for (int bit = 1; bit < 32; bit *= 2)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = __shfl_xor(v[i], bit, 32) + ((lane & bit) ? -v[i] : v[i]);
  return v * 0.08838834764831844f;
}

template <Exl3Codebook CB>
__device__ half decode(uint32_t state) {
  uint32_t x = uint16_t(state);
  if constexpr (CB == Exl3Codebook::MUL1) {
    x *= 0x83dcd12d;
    unsigned sum = __builtin_amdgcn_sad_u8(x, 0, 1024);
    return float(sum) * float(__builtin_bit_cast(half, uint16_t(0x1eee))) +
           float(__builtin_bit_cast(half, uint16_t(0xc931)));
  }
  x = CB == Exl3Codebook::MCG ? x * 0xcbac1fed : x * 89226354u + 64248484u;
  x = (x & 0x8fff8fff) ^ 0x3b603b60;
  half2 pair = __builtin_bit_cast(half2, x);
  return pair[0] + pair[1];
}

template <int Bits, Exl3Codebook CB>
__global__ void fused(Exl3Matrix w, const half *x, float *y) {
  constexpr int waves = 32, chunk = waves * 128;
  __shared__ half input[chunk];
  __shared__ float partial[waves][16];
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = blockIdx.x * 128, token = blockIdx.y;
  float acc[2]{};
  for (int base = 0; base < w.cols; base += chunk) {
    int col = base + wave * 128 + lane * 4;
    if (col < w.cols) {
      float4 v;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = float(x[size_t(token) * w.cols + col + i]) *
               float(static_cast<const half *>(w.suh)[col + i]);
      v = rotate128(v, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        input[col - base + i] = v[i];
    }
    __syncthreads();
    // Eight waves cover 128 outputs. Each group of eight takes a K slice.
    for (int k = (wave / 8) * 16; k < min(chunk, w.cols - base); k += 64) {
      auto tile = static_cast<const uint32_t *>(w.trellis) +
          (size_t((base + k) / 16) * (w.rows / 16) + n / 16 + wave % 8) *
              (Bits * 8);
      // The MSB-first stream wraps within a tile. Align its last 32 bits
      // to the end of this lane's eight consecutive codes.
      int end = (lane + 1) * Bits * 8;
      int word = (end - 1) / 32, shift = (32 - end % 32) % 32;
      uint32_t tail = __builtin_amdgcn_alignbit(
          tile[word ? word - 1 : Bits * 8 - 1], tile[word], shift);
      uint32_t prev = __shfl(tail, (lane + 31) % 32, 32);
      uint32_t head = (prev << (Bits * 4)) |
                      ((tail & ((1u << (Bits * 8)) - 1)) >> (Bits * 4));
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        uint32_t codes = side ? tail : head;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          half2 weights, values;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            weights[i] = decode<CB>(codes >> ((3 - 2 * r - i) * Bits));
            values[i] = input[k + 2 * (lane % 4) + 8 * r + i];
          }
          acc[side] = __builtin_amdgcn_fdot2(weights, values, acc[side], false);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    float v = acc[side];
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    if (lane % 4 == 0)
      partial[wave][lane / 4 + side * 8] = v;
  }
  __syncthreads();
  if (wave == 0) {
    float4 v{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int out = lane * 4 + i;
#pragma unroll
      for (int split = 0; split < waves / 8; ++split)
        v[i] += partial[split * 8 + out / 16][out % 16];
    }
    v = rotate128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int col = n + lane * 4 + i;
      y[size_t(token) * w.rows + col] = v[i] * float(static_cast<const half *>(w.svh)[col]);
    }
  }
}

template <Exl3Codebook CB>
void launch_fused(Exl3Matrix w, const half *x, float *y, int m, hipStream_t s) {
  dim3 grid(w.rows / 128, m);
  if (w.bits == 2)
    fused<2, CB><<<grid, 1024, 0, s>>>(w, x, y);
  else
    fused<3, CB><<<grid, 1024, 0, s>>>(w, x, y);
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
  if (!multi) {
    if (w.cb == Exl3Codebook::MUL1)
      launch_fused<Exl3Codebook::MUL1>(w, x, y, m, s);
    else if (w.cb == Exl3Codebook::MCG)
      launch_fused<Exl3Codebook::MCG>(w, x, y, m, s);
    else
      launch_fused<Exl3Codebook::ThreeInst>(w, x, y, m, s);
    return hipGetLastError();
  }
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
  gemm<<<dim3(w.rows / 16, (unsigned(m) + 15) / 16), 32, 0, s>>>(w, scratch,
                                                                   y, m);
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
