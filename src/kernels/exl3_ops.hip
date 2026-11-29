#include "uka/exl3.hpp"
#include <cstring>
#include <hip/hip_runtime.h>

namespace uka {
namespace {
using half = _Float16;
using half8 = half __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

__device__ half mul1(uint32_t state) {
  uint32_t x = state * 0x83dcd12du;
  unsigned sum = __builtin_amdgcn_sad_u8(x, 0, 0);
  half h = __builtin_bit_cast(half, uint16_t(0x6400 + sum));
  return __builtin_elementwise_fma(h,
                                   __builtin_bit_cast(half, uint16_t(0x1eee)),
                                   __builtin_bit_cast(half, uint16_t(0xc931)));
}

#if defined(__gfx1201__) || defined(__gfx1151__)
__device__ inline half weight(Exl3Matrix w, int k, int n) {
  const int words = w.bits_x2() * 8;
  auto p = static_cast<const uint16_t *>(w.trellis) +
           (size_t(k / 16) * (w.rows / 16) + n / 16) * words;
  int r = k % 16, c = n % 16;
  int pos =
      ((c % 8) * 4 + (r % 8) / 2) * 8 + (r % 2) + (r / 8) * 2 + (c / 8) * 4;
  int end = (pos + 1) * w.bits_x2() / 2 - 1;
  int word = end / 16;
  int prev = word ? word - 1 : words - 1;
  uint32_t window = (uint32_t(p[prev ^ 1]) << 16) | p[word ^ 1];
  uint32_t x = uint16_t(window >> (15 - end % 16));
  if (w.cb == Exl3Codebook::MUL1)
    return mul1(x);
  x = w.cb == Exl3Codebook::MCG ? x * 0xcbac1fed : x * 89226354u + 64248484u;
  x = (x & 0x8fff8fff) ^ 0x3b603b60;
  return float(__builtin_bit_cast(half, uint16_t(x))) +
         float(__builtin_bit_cast(half, uint16_t(x >> 16)));
}

#endif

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
  if constexpr (CB == Exl3Codebook::MUL1)
    return mul1(x);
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

#if defined(__gfx1201__)
constexpr float weight_scale = 128.0f;

struct Mul1Lut {
  uint8_t code[1021]{};
  // E4M3 has three fraction bits and an exponent bias of seven.
  static constexpr float magnitude(int code) {
    int exp = code >> 3;
    return exp ? float((8 + (code & 7)) * (1 << (exp - 1))) / 512
               : float(code) / 512;
  }
  constexpr Mul1Lut() {
    for (int sum = 0; sum <= 1020; ++sum) {
      // The FP16 bit pattern 0x6400 + sum represents 1024 + sum.
      half value = half((1024 + sum) *
                            float(__builtin_bit_cast(half, uint16_t(0x1eee))) +
                        float(__builtin_bit_cast(half, uint16_t(0xc931))));
      float v = (value < 0 ? -float(value) : float(value)) * weight_scale;
      int lo = 0, hi = 126;
      while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (magnitude(mid) <= v)
          lo = mid;
        else
          hi = mid;
      }
      float midpoint = (magnitude(lo) + magnitude(hi)) * 0.5f;
      code[sum] = (value < 0 ? 128 : 0) |
                  (v > midpoint || (v == midpoint && (lo & 1)) ? hi : lo);
    }
  }
};
__constant__ Mul1Lut mul1_lut{};
using int2_frag = int __attribute__((ext_vector_type(2)));
#endif

// Each row uses its existing 2*K scratch bytes for K FP8 codes and a scale.
__global__ void prepare_fp8(const half *x, const half *suh, half *scratch,
                            int k) {
#if defined(__gfx1201__)
  __shared__ float maxima[8];
  int lane = threadIdx.x % 32;
  size_t row = size_t(blockIdx.x) * k;
  auto packed = reinterpret_cast<uint8_t *>(scratch + row);
  auto transform = [&](int col) {
    float4 v;
    for (int i = 0; i < 4; ++i)
      v[i] = float(x[row + col + i]) * float(suh[col + i]);
    return rotate128(v, lane);
  };
  float peak = 0;
  for (int col = threadIdx.x * 4; col < k; col += 1024) {
    auto v = transform(col);
    for (int i = 0; i < 4; ++i)
      peak = fmaxf(peak, fabsf(v[i]));
  }
  for (int step = 16; step; step /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, step, 32));
  if (!lane)
    maxima[threadIdx.x / 32] = peak;
  __syncthreads();
  peak = 0;
  for (float v : maxima)
    peak = fmaxf(peak, v);
  float scale = peak ? peak / 448.f : 1.f;
  if (!threadIdx.x)
    *reinterpret_cast<float *>(packed + k) = scale / weight_scale;
  for (int col = threadIdx.x * 4; col < k; col += 1024) {
    auto v = transform(col) / scale;
    int pair = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0, false);
    int quad = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], pair, true);
    __builtin_memcpy(packed + col, &quad, sizeof(quad));
  }
#endif
}

template <int BitsX2, bool Streaming = false>
__device__ uint32_t tile_tail(const uint32_t *tile, int lane) {
  int end = (lane + 1) * BitsX2 * 4;
  int word = (end - 1) / 32, shift = (32 - end % 32) % 32;
#if defined(__gfx1201__)
  if constexpr (Streaming)
    return __builtin_amdgcn_alignbit(
        __builtin_nontemporal_load(tile + (word ? word - 1 : BitsX2 * 4 - 1)),
        __builtin_nontemporal_load(tile + word), shift);
#endif
  return __builtin_amdgcn_alignbit(tile[word ? word - 1 : BitsX2 * 4 - 1],
                                   tile[word], shift);
}

// Each lane decodes eight successive states. At six bits per weight a
// four-code group spans more than one 32-bit window, including its history.
template <int Rate, bool Streaming = false> struct LaneCodes {
  const uint32_t *tile;
  int lane;
  uint32_t head, tail;
  __device__ LaneCodes(const uint32_t *p, int l) : tile(p), lane(l) {
    if constexpr (Rate <= 8) {
      tail = tile_tail<Rate, Streaming>(tile, lane);
      uint32_t prev = __shfl(tail, (lane + 31) % 32, 32);
      head = (prev << (Rate * 2)) |
             ((tail >> (Rate * 2)) & ((1u << (Rate * 2)) - 1));
    }
  }
  __device__ uint16_t state(int j) const {
    if constexpr (Rate > 8) {
      int end = (lane * 8 + j + 1) * Rate / 2;
      int word = (end - 1) / 32;
      return __builtin_amdgcn_alignbit(tile[word ? word - 1 : Rate * 4 - 1],
                                       tile[word], (32 - end % 32) % 32);
    } else {
      return (j < 4 ? head : tail) >> (2 * Rate - (j % 4 + 1) * Rate / 2);
    }
  }
};

template <int BitsX2, Exl3Codebook CB, bool Rotated = false,
          bool Streaming = false>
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
              (BitsX2 * 4);
      // The MSB-first stream wraps within a tile. Align its last 32 bits
      // to the end of this lane's eight consecutive codes.
      LaneCodes<BitsX2, Streaming> codes(tile, lane);
#pragma unroll
      for (int side = 0; side < 2; ++side) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          half2 weights, values;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            weights[i] = decode<CB>(codes.state(side * 4 + r * 2 + i));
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

template <int BitsX2, Exl3Codebook CB>
__global__ void fused(Exl3Matrix w, const half *x, float *y) {
  float4 v =
      project<BitsX2, CB, false, true>(w, x + size_t(blockIdx.y) * w.cols);
  if (threadIdx.x < 32)
    for (int i = 0; i < 4; ++i)
      y[size_t(blockIdx.y) * w.rows + blockIdx.x * 128 + threadIdx.x * 4 + i] =
          v[i];
}

template <bool Rotated = false>
__device__ float4 expert_project(Exl3Matrix w, const half *x) {
  if (w.half_k)
    return project<5, Exl3Codebook::MUL1, Rotated>(w, x);
  return project<4, Exl3Codebook::MUL1, Rotated>(w, x);
}

__global__ void moe_gate(const Exl3Expert *experts, const half *x,
                         half *scratch) {
  auto e = experts[blockIdx.y];
  float4 g = expert_project(e.gate, x);
  float4 u = expert_project(e.up, x);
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
    float4 v = expert_project<true>(w, scratch + size_t(e) * w.cols);
    sum += v * router[e];
  }
  if (threadIdx.x < 32)
    for (int i = 0; i < 4; ++i)
      y[blockIdx.x * 128 + threadIdx.x * 4 + i] = sum[i];
}

template <class F> void dispatch_rate(int bits_x2, F f) {
  switch (bits_x2) {
  case 3:
    f.template operator()<3>();
    break;
  case 4:
    f.template operator()<4>();
    break;
  case 5:
    f.template operator()<5>();
    break;
  case 6:
    f.template operator()<6>();
    break;
  case 8:
    f.template operator()<8>();
    break;
  case 12:
    f.template operator()<12>();
    break;
  case 7:
    f.template operator()<7>();
    break;
  }
}

template <Exl3Codebook CB>
void launch_fused(Exl3Matrix w, const half *x, float *y, int m, hipStream_t s) {
  dispatch_rate(w.bits_x2(), [&]<int Rate>() {
    fused<Rate, CB><<<dim3(w.rows / 128, m), 1024, 0, s>>>(w, x, y);
  });
}

#if defined(__gfx1151__)
using fragment = half __attribute__((ext_vector_type(16)));
constexpr int fragment_size = 16;
__device__ int fragment_row(int lane, int i) { return 2 * i + lane / 16; }
__device__ float8 wmma(fragment a, fragment b, float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#elif defined(__gfx1201__)
using fragment = half8;
constexpr int fragment_size = 8;
__device__ int fragment_row(int lane, int i) { return lane / 16 * 8 + i; }
__device__ float8 wmma(fragment a, fragment b, float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#endif

// Each wave owns a disjoint K slice and reuses its decoded tile for all
// 16-row WMMA fragments. Reduce the slices after the last matrix operation.
template <int Groups, int BitsX2, Exl3Codebook CB>
__global__ void tiled_gemm(Exl3Matrix w, const half *x, float *y, int m) {
#if defined(__gfx1201__) || defined(__gfx1151__)
#if defined(__gfx1201__)
  constexpr bool fp8 = CB == Exl3Codebook::MUL1;
#else
  constexpr bool fp8 = false;
#endif
  int first_row = blockIdx.y * Groups * 16;
  constexpr int waves = 8;
  __shared__ union {
    std::conditional_t<fp8, uint8_t, half> tile[waves][16][16];
    float partial[waves][256];
  } lds;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int col = lane % 16, base = lane / 16 * (16 - fragment_size);
  float8 acc[Groups]{};
  for (int k = wave * 16; k < w.cols; k += waves * 16) {
    auto tile = static_cast<const uint32_t *>(w.trellis) +
                (size_t(k / 16) * (w.rows / 16) + blockIdx.x) * (BitsX2 * 4);
    LaneCodes<BitsX2> codes(tile, lane);
    for (int j = 0; j < 8; ++j) {
      uint16_t state = codes.state(j);
      auto &v = lds.tile[wave][lane / 4 + (j / 4) * 8]
                        [lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8];
#if defined(__gfx1201__)
      if constexpr (fp8)
        v = mul1_lut.code[__builtin_amdgcn_sad_u8(state * 0x83dcd12du, 0, 0)];
      else
#endif
        v = decode<CB>(state);
    }
    __syncthreads();
#if defined(__gfx1201__)
    if constexpr (fp8) {
      int2_frag b;
      __builtin_memcpy(&b, &lds.tile[wave][col][base], sizeof(b));
      for (int g = 0; g < Groups; ++g) {
        int row = first_row + g * 16 + col;
        int2_frag a{};
        if (row < m)
          __builtin_memcpy(
              &a,
              reinterpret_cast<const uint8_t *>(x + size_t(row) * w.cols) + k +
                  base,
              sizeof(a));
        acc[g] =
            __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc[g]);
      }
    } else
#endif
    {
      fragment b;
      for (int i = 0; i < fragment_size; ++i)
        b[i] = lds.tile[wave][col][base + i];
      for (int g = 0; g < Groups; ++g) {
        fragment a;
        for (int i = 0; i < fragment_size; ++i)
          a[i] = x[size_t(g * 16 + col) * w.cols + k + base + i];
        acc[g] = wmma(a, b, acc[g]);
      }
    }
    __syncthreads();
  }
  for (int g = 0; g < Groups; ++g) {
    for (int i = 0; i < 8; ++i)
      lds.partial[wave][fragment_row(lane, i) * 16 + col] = acc[g][i];
    __syncthreads();
    float sum = 0;
    for (int j = 0; j < waves; ++j)
      sum += lds.partial[j][threadIdx.x];
    int row = first_row + g * 16 + threadIdx.x / 16;
    if (row < m) {
      if constexpr (fp8)
        sum *= *reinterpret_cast<const float *>(x + size_t(row) * w.cols +
                                                w.cols / 2);
      y[size_t(row) * w.rows + blockIdx.x * 16 + threadIdx.x % 16] = sum;
    }
    __syncthreads();
  }
#endif
}

__global__ void gemm(Exl3Matrix w, const half *x, float *y, int m) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  __shared__ half tile[16][16];
  int lane = threadIdx.x, col = lane % 16,
      halfbase = lane / 16 * (16 - fragment_size);
  int n = blockIdx.x * 16 + col, token = blockIdx.y * 16 + col;
  float8 acc{};
  for (int k = 0; k < w.cols; k += 16) {
    for (int i = lane; i < 256; i += 32)
      tile[i % 16][i / 16] = weight(w, k + i / 16, blockIdx.x * 16 + i % 16);
    __syncthreads();
    fragment a, b;
    for (int i = 0; i < fragment_size; ++i) {
      a[i] = token < m ? x[size_t(token) * w.cols + k + halfbase + i] : half(0);
      b[i] = tile[col][halfbase + i];
    }
    acc = wmma(a, b, acc);
    __syncthreads();
  }
  for (int i = 0; i < 8; ++i) {
    int row = blockIdx.y * 16 + fragment_row(lane, i);
    if (row < m)
      y[size_t(row) * w.rows + n] = acc[i];
  }
#endif
}

hipError_t launch(bool multi, Exl3Matrix w, const half *x, float *y,
                  half *scratch, int m, hipStream_t s) {
  if (!w.valid() || !x || !y || !scratch || w.rows <= 0 || w.cols <= 0 ||
      w.rows % 128 || w.cols % 128 || w.bits_x2() < 3 ||
      (w.bits_x2() > 8 && w.bits_x2() != 12) ||
      w.trellis_bytes != size_t(w.rows) * w.cols / 16 * w.bits_x2() || m < 1 ||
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
  bool fp8 = false;
  {
    int device;
    hipDeviceProp_t props;
    auto err = hipGetDevice(&device);
    if (err != hipSuccess)
      return err;
    err = hipGetDeviceProperties(&props, device);
    if (err != hipSuccess)
      return err;
    fp8 = !strncmp(props.gcnArchName, "gfx1201", 7) && m >= 16 &&
          w.cb == Exl3Codebook::MUL1;
    if (strncmp(props.gcnArchName, "gfx1201", 7) &&
        strncmp(props.gcnArchName, "gfx1151", 7))
      return hipErrorNotSupported;
  }
  if (fp8)
    prepare_fp8<<<m, 256, 0, s>>>(x, static_cast<const half *>(w.suh), scratch,
                                  w.cols);
  else
    hadamard<true><<<dim3(w.cols / 128, m), 32, 0, s>>>(
        x, static_cast<const half *>(w.suh), scratch, y, w.cols);
  auto err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (fp8 || m == 16 || m == 64) {
    auto dispatch = [&]<Exl3Codebook CB>() {
      auto grid = w.rows / 16;
      dispatch_rate(w.bits_x2(), [&]<int Rate>() {
        if (m != 64)
          tiled_gemm<1, Rate, CB>
              <<<dim3(grid, (unsigned(m) + 15) / 16), 256, 0, s>>>(w, scratch,
                                                                   y, m);
        else
          tiled_gemm<4, Rate, CB><<<grid, 256, 0, s>>>(w, scratch, y, m);
      });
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
static __global__ void embed_bf16(const uint16_t* row, float* residual, int hidden) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) residual[blockIdx.y * hidden + i] = __builtin_bit_cast(float, uint32_t(row[i]) << 16);
}
void launch_exl3_embed(const uint16_t* row, float* residual, int hidden, int streams, hipStream_t stream) {
  embed_bf16<<<dim3((hidden+255)/256, streams), 256, 0, stream>>>(row, residual, hidden);
}
// Native value heads are contiguous within each key group.
static __global__ void expand_qk(const float* qk, float* expanded, int groups, int heads, int dim) {
  int head = blockIdx.x, d = threadIdx.x;
  expanded[(blockIdx.y * heads + head) * dim + d] =
      qk[(blockIdx.y * groups + head / (heads / groups)) * dim + d];
}
void launch_exl3_expand_qk(const float* qk, float* expanded, int groups, int heads, int dim, hipStream_t stream) {
  expand_qk<<<dim3(heads, 2), dim, 0, stream>>>(qk, expanded, groups, heads, dim);
}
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
