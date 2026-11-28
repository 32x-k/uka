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

template <Exl3Codebook CB> __device__ half decode(uint32_t state) {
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

template <bool Input>
__global__ void hadamard(const half *x, const half *scale, half *scratch,
                         float *y, int width) {
  int lane = threadIdx.x;
  int col = blockIdx.x * 128 + lane * 4;
  size_t idx = size_t(blockIdx.y) * width + col;
  float4 v;
  for (int i = 0; i < 4; ++i)
    v[i] = Input ? float(x[idx + i]) * float(scale[col + i]) : y[idx + i];
  v = rotate128(v, lane);
  for (int i = 0; i < 4; ++i)
    if constexpr (Input)
      scratch[idx + i] = v[i];
    else
      y[idx + i] = v[i] * float(scale[col + i]);
}

template <int Bits>
__device__ uint32_t tile_tail(const uint32_t *tile, int lane) {
  int end = (lane + 1) * Bits * 8;
  int word = (end - 1) / 32, shift = (32 - end % 32) % 32;
  return __builtin_amdgcn_alignbit(tile[word ? word - 1 : Bits * 8 - 1],
                                   tile[word], shift);
}

template <int Bits, Exl3Codebook CB, bool Rotated = false>
__device__ float4 project(Exl3Matrix w, const half *x) {
  constexpr int waves = 32, chunk = waves * 128;
  __shared__ half input[chunk];
  __shared__ float partial[waves][16];
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = blockIdx.x * 128;
  float acc[2]{};
  for (int base = 0; base < w.cols; base += chunk) {
    int col = base + wave * 128 + lane * 4;
    if (col < w.cols) {
      if constexpr (Rotated) {
        for (int i = 0; i < 4; ++i)
          input[col - base + i] = x[col + i];
      } else {
        float4 v;
        for (int i = 0; i < 4; ++i)
          v[i] = float(x[col + i]) *
                 float(static_cast<const half *>(w.suh)[col + i]);
        v = rotate128(v, lane);
        for (int i = 0; i < 4; ++i)
          input[col - base + i] = v[i];
      }
    }
    __syncthreads();
    // Eight waves cover 128 outputs. Each group of eight takes a K slice.
    for (int k = (wave / 8) * 16; k < min(chunk, w.cols - base); k += 64) {
      auto tile =
          static_cast<const uint32_t *>(w.trellis) +
          (size_t((base + k) / 16) * (w.rows / 16) + n / 16 + wave % 8) *
              (Bits * 8);
      // The MSB-first stream wraps within a tile. Align its last 32 bits
      // to the end of this lane's eight consecutive codes.
      uint32_t tail = tile_tail<Bits>(tile, lane);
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
  float4 v{};
  if (wave == 0) {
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
      v[i] *= float(static_cast<const half *>(w.svh)[col]);
    }
  }
  __syncthreads();
  return v;
}

template <int Bits, Exl3Codebook CB>
__global__ void fused(Exl3Matrix w, const half *x, float *y) {
  float4 v = project<Bits, CB>(w, x + size_t(blockIdx.y) * w.cols);
  if (threadIdx.x < 32)
    for (int i = 0; i < 4; ++i)
      y[size_t(blockIdx.y) * w.rows + blockIdx.x * 128 + threadIdx.x * 4 + i] =
          v[i];
}

__global__ void moe_gate(const Exl3Expert *experts, const half *x,
                         half *scratch) {
  auto e = experts[blockIdx.y];
  float4 g = project<2, Exl3Codebook::MUL1>(e.gate, x);
  float4 u = project<2, Exl3Codebook::MUL1>(e.up, x);
  if (threadIdx.x < 32) {
    int col = blockIdx.x * 128 + threadIdx.x * 4;
    for (int i = 0; i < 4; ++i)
      g[i] = (g[i] / (1.f + expf(-g[i]))) * u[i] *
             float(static_cast<const half *>(e.down.suh)[col + i]);
    g = rotate128(g, threadIdx.x);
    for (int i = 0; i < 4; ++i)
      scratch[size_t(blockIdx.y) * e.down.cols + col + i] = g[i];
  }
}

__global__ void moe_down(const Exl3Expert *experts, int count,
                         const half *scratch, const float *router, float *y) {
  float4 sum{};
  for (int e = 0; e < count; ++e) {
    auto w = experts[e].down;
    float4 v =
        project<2, Exl3Codebook::MUL1, true>(w, scratch + size_t(e) * w.cols);
    sum += v * router[e];
  }
  if (threadIdx.x < 32)
    for (int i = 0; i < 4; ++i)
      y[blockIdx.x * 128 + threadIdx.x * 4 + i] = sum[i];
}

template <Exl3Codebook CB>
void launch_fused(Exl3Matrix w, const half *x, float *y, int m, hipStream_t s) {
  dim3 grid(w.rows / 128, m);
  if (w.bits == 2)
    fused<2, CB><<<grid, 1024, 0, s>>>(w, x, y);
  else
    fused<3, CB><<<grid, 1024, 0, s>>>(w, x, y);
}

// Each wave owns a disjoint K slice and reuses its decoded tile for all
// 16-row WMMA fragments. Reduce the slices after the last matrix operation.
template <int Groups, int Bits, Exl3Codebook CB>
__global__ void tiled_gemm(Exl3Matrix w, const half *x, float *y) {
#if defined(__gfx1201__)
  constexpr int waves = 8;
  __shared__ union {
    half tile[waves][16][16];
    float partial[waves][256];
  } lds;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int col = lane % 16, base = lane / 16 * 8;
  float8 acc[Groups]{};
  for (int k = wave * 16; k < w.cols; k += waves * 16) {
    auto tile = static_cast<const uint32_t *>(w.trellis) +
                (size_t(k / 16) * (w.rows / 16) + blockIdx.x) * (Bits * 8);
    uint32_t tail = tile_tail<Bits>(tile, lane);
    uint32_t prev = __shfl(tail, (lane + 31) % 32, 32);
    uint32_t head = (prev << (Bits * 4)) |
                    ((tail & ((1u << (Bits * 8)) - 1)) >> (Bits * 4));
    for (int j = 0; j < 8; ++j)
      lds.tile[wave][lane / 4 + (j / 4) * 8]
              [lane % 4 * 2 + (j % 2) + (j % 4 / 2) * 8] =
          decode<CB>((j < 4 ? head : tail) >> ((3 - j % 4) * Bits));
    __syncthreads();
    half8 b;
    for (int i = 0; i < 8; ++i)
      b[i] = lds.tile[wave][col][base + i];
    for (int g = 0; g < Groups; ++g) {
      half8 a;
      for (int i = 0; i < 8; ++i)
        a[i] = x[size_t(g * 16 + col) * w.cols + k + base + i];
      acc[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[g]);
    }
    __syncthreads();
  }
  for (int g = 0; g < Groups; ++g) {
    for (int i = 0; i < 8; ++i)
      lds.partial[wave][(base + i) * 16 + col] = acc[g][i];
    __syncthreads();
    float sum = 0;
    for (int j = 0; j < waves; ++j)
      sum += lds.partial[j][threadIdx.x];
    y[size_t(g * 16 + threadIdx.x / 16) * w.rows + blockIdx.x * 16 +
      threadIdx.x % 16] = sum;
    __syncthreads();
  }
#endif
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
  hadamard<true><<<dim3(w.cols / 128, m), 32, 0, s>>>(
      x, static_cast<const half *>(w.suh), scratch, y, w.cols);
  auto err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (m == 16 || m == 64) {
    auto dispatch = [&]<Exl3Codebook CB>() {
      auto grid = w.rows / 16;
      if (m == 16 && w.bits == 2)
        tiled_gemm<1, 2, CB><<<grid, 256, 0, s>>>(w, scratch, y);
      else if (m == 16)
        tiled_gemm<1, 3, CB><<<grid, 256, 0, s>>>(w, scratch, y);
      else if (w.bits == 2)
        tiled_gemm<4, 2, CB><<<grid, 256, 0, s>>>(w, scratch, y);
      else
        tiled_gemm<4, 3, CB><<<grid, 256, 0, s>>>(w, scratch, y);
    };
    if (w.cb == Exl3Codebook::MUL1)
      dispatch.template operator()<Exl3Codebook::MUL1>();
    else if (w.cb == Exl3Codebook::MCG)
      dispatch.template operator()<Exl3Codebook::MCG>();
    else
      dispatch.template operator()<Exl3Codebook::ThreeInst>();
  } else
    gemm<<<dim3(w.rows / 16, (unsigned(m) + 15) / 16), 32, 0, s>>>(w, scratch,
                                                                   y, m);
  err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  hadamard<false><<<dim3(w.rows / 128, m), 32, 0, s>>>(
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
hipError_t launch_exl3_moe_gate_up_swiglu(const Exl3Expert *experts, int count,
                                          int ffn, const half *x, half *scratch,
                                          hipStream_t stream) {
  if (!experts || count <= 0 || ffn <= 0 || ffn % 128 || !x || !scratch)
    return hipErrorInvalidValue;
  moe_gate<<<dim3(ffn / 128, count), 1024, 0, stream>>>(experts, x, scratch);
  return hipGetLastError();
}
hipError_t launch_exl3_moe_down_weighted(const Exl3Expert *experts, int count,
                                         int hidden, const half *scratch,
                                         const float *router, float *y,
                                         hipStream_t stream) {
  if (!experts || count <= 0 || hidden <= 0 || hidden % 128 || !scratch ||
      !router || !y)
    return hipErrorInvalidValue;
  moe_down<<<hidden / 128, 1024, 0, stream>>>(experts, count, scratch, router,
                                              y);
  return hipGetLastError();
}
} // namespace uka
