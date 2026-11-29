#include "uka/exl3.hpp"
#include <cstring>
#include <hip/hip_runtime.h>
#include <cstdlib>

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
  // Issues the tile loads for a lane early so the next K step's memory
  // latency overlaps the current decode; the shfl stays with the consumer.
  __device__ static uint32_t prefetch_tail(const uint32_t *p, int l) {
    return tile_tail<Rate, Streaming>(p, l);
  }
  __device__ void init_tail(uint32_t t) {
    tail = t;
    uint32_t prev = __shfl(tail, (lane + 31) % 32, 32);
    head = (prev << (Rate * 2)) |
           ((tail >> (Rate * 2)) & ((1u << (Rate * 2)) - 1));
  }
  __device__ LaneCodes(const uint32_t *p, int l) : tile(p), lane(l) {
    if constexpr (Rate <= 8)
      init_tail(prefetch_tail(tile, lane));
  }
  __device__ LaneCodes(const uint32_t *p, int l, uint32_t pre)
      : tile(p), lane(l) {
    if constexpr (Rate <= 8)
      init_tail(pre);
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

// Per-lane register ring that keeps this lane's trellis window resident for
// the next `depth` K-steps. The old LDS staging issued a global load and then
// immediately stalled the whole wave on the dependent LDS store, exposing the
// full DRAM latency every iteration; here each load's data is not consumed
// for `depth` iterations, so all loads stay in flight without any LDS traffic
// or wave syncs. Ring entry layout per tile (all word indices per-lane const):
//   BitsX2<=8: {cur, prev} — the two words of the tail window (alignbit later)
//   BitsX2>8 : {w0-1, w0, w0+1} — the three words spanning the lane's 8 states
template <int BitsX2, bool Streaming = false> struct KPipe {
  static constexpr int words = BitsX2 * 4;
  static constexpr int nw = BitsX2 <= 8 ? 2 : 3;
  static constexpr int depth = BitsX2 <= 8 ? 8 : 6;
  uint32_t ring[depth][nw];
  const uint32_t *tp;
  size_t step;
  int lane, ia, ib, ic, shift, e0, r0;

  __device__ void init(Exl3Matrix w, int base, int n, int wave, int l,
                       int limit, int k) {
    lane = l;
    if constexpr (BitsX2 <= 8) {
      int end = (lane + 1) * BitsX2 * 4;
      ia = (end - 1) / 32;
      ib = ia ? ia - 1 : words - 1;
      shift = (32 - end % 32) % 32;
    } else {
      int w0 = ((lane * 8 + 1) * BitsX2 - 2) / 64;
      ia = w0 ? w0 - 1 : words - 1;
      ib = w0;
      ic = w0 + 1 == words ? 0 : w0 + 1;
      e0 = lane * 4 * BitsX2;
      r0 = ((lane * 8 + 1) * BitsX2 - 2) % 64;
    }
    step = size_t(w.rows) * BitsX2;
    tp = static_cast<const uint32_t *>(w.trellis) +
         (size_t((base + k) / 16) * (w.rows / 16) + n / 16 + wave % 8) * words;
    const uint32_t *p = tp;
#pragma unroll
    for (int d = 0; d < depth; ++d, p += step)
      if (k + d * 64 < limit)
        fetch(p, ring[d]);
  }

  __device__ void fetch(const uint32_t *t, uint32_t *o) {
    if constexpr (Streaming) {
      o[0] = __builtin_nontemporal_load(t + ia);
      o[1] = __builtin_nontemporal_load(t + ib);
      if constexpr (nw > 2)
        o[2] = __builtin_nontemporal_load(t + ic);
    } else {
      o[0] = t[ia];
      o[1] = t[ib];
      if constexpr (nw > 2)
        o[2] = t[ic];
    }
  }

  // Rotate the ring left one step, then load the tile `depth` steps out into
  // the freed tail slot. All indices are compile-time constants so the ring
  // stays in registers.
  __device__ void advance(int k, int limit) {
#pragma unroll
    for (int d = 0; d + 1 < depth; ++d)
#pragma unroll
      for (int i = 0; i < nw; ++i)
        ring[d][i] = ring[d + 1][i];
    if (k + depth * 64 < limit)
      fetch(tp + size_t(depth) * step, ring[depth - 1]);
    tp += step;
  }

  __device__ uint32_t tail(const uint32_t *o) const {
    return __builtin_amdgcn_alignbit(o[1], o[0], shift);
  }

  // BitsX2>8 state extraction: word_j - (w0-1) = 1 + (j*BitsX2 + r0)/64.
  __device__ uint16_t state(const uint32_t *o, int j) const {
    int e = e0 + (j + 1) * (BitsX2 / 2);
    int jit = 1 + ((j * BitsX2 + r0) >> 6);
    uint32_t cur = jit == 2 ? o[2] : o[1];
    uint32_t prv = jit == 2 ? o[1] : o[0];
    return __builtin_amdgcn_alignbit(prv, cur, (32 - e % 32) % 32);
  }
};

// Register-ring twin of LaneCodes: state(j) is bitwise identical for both
// rate families (BitsX2<=8 uses the shared-history head/tail pair).
template <int BitsX2> struct WinCodes {
  const uint32_t *o;
  int lane, shift, e0, r0;
  uint32_t head, tail;
  const KPipe<BitsX2> *pipe;

  __device__ void init() {
    if constexpr (BitsX2 <= 8) {
      tail = pipe->tail(o);
      uint32_t prev = __shfl(tail, (lane + 31) % 32, 32);
      head = (prev << (BitsX2 * 2)) |
             ((tail >> (BitsX2 * 2)) & ((1u << (BitsX2 * 2)) - 1));
    }
  }
  __device__ uint16_t state(int j) const {
    if constexpr (BitsX2 <= 8)
      return (j < 4 ? head : tail) >>
             (2 * BitsX2 - (j % 4 + 1) * BitsX2 / 2);
    return pipe->state(o, j);
  }
};

// Reduces a [k0,k1) slice of the K dimension into raw dot products on wave 0
// (four outputs per lane over the block's 128 rows). Callers apply the output
// Hadamard and svh, both linear, so K-split partials sum correctly.
template <int BitsX2, Exl3Codebook CB, bool Rotated = false,
          bool Streaming = false>
__device__ float4 project(Exl3Matrix w, const half *x, int k0, int k1,
                          int bx = -1) {
  constexpr int waves = 32, chunk = waves * 128;
  __shared__ half input[chunk];
  __shared__ float partial[waves][16];
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = (bx < 0 ? blockIdx.x : bx) * 128;
  float acc[2]{};
  for (int base = k0; base < k1; base += chunk) {
    int col = base + wave * 128 + lane * 4;
    if (col < k1) {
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
    int limit = min(chunk, k1 - base);
    // Eight waves cover 128 outputs. Each group of eight takes a K slice.
    int k = (wave / 8) * 16;
    KPipe<BitsX2> pipe;
    pipe.init(w, base, n, wave, lane, limit, k);
    for (; k < limit; k += 64) {
      WinCodes<BitsX2> codes{pipe.ring[0], lane, pipe.shift,
                             pipe.e0,     pipe.r0,    {},
                             {},
                             &pipe};
      codes.init();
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
          acc[side] =
              __builtin_amdgcn_fdot2(weights, values, acc[side], false);
        }
      }
      pipe.advance(k, limit);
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
  }
  __syncthreads();
  return v;
}

// Multi-row variant of project(): every row in an expert's group shares each
// decoded trellis tile, so the weights are fetched and decoded once per block
// instead of once per token row. Each row accumulates in exactly the
// single-row order, keeping results bitwise identical to project(). The emit
// callback runs on wave 0 once per row with that row's raw 128-output
// partial, before the output Hadamard/svh (callers apply it, both linear).
template <int BitsX2, Exl3Codebook CB, int MaxRows, bool Rotated = false,
          bool Streaming = false, class Emit>
__device__ void project_rows(Exl3Matrix w, const half *const *x, int m, int k0,
                             int k1, Emit emit) {
  constexpr int waves = 32, chunk = waves * 128 / MaxRows;
  __shared__ half input[MaxRows][chunk];
  __shared__ float partial[waves][16];
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = blockIdx.x * 128;
  float acc[MaxRows][2]{};
  for (int base = k0; base < k1; base += chunk) {
    int limit = min(chunk, k1 - base);
    // All threads cooperatively stage every row's K slice via a linear index;
    // each element gets the same input Hadamard math as project().
    for (int idx = threadIdx.x * 4; idx < m * chunk; idx += waves * 128) {
      int p = idx / chunk, c = idx % chunk;
      if (c >= limit)
        continue;
      if constexpr (Rotated) {
        for (int i = 0; i < 4; ++i)
          input[p][c + i] = x[p][base + c + i];
      } else {
        float4 v;
        for (int i = 0; i < 4; ++i)
          v[i] = float(x[p][base + c + i]) *
                 float(static_cast<const half *>(w.suh)[base + c + i]);
        v = rotate128(v, lane);
        for (int i = 0; i < 4; ++i)
          input[p][c + i] = v[i];
      }
    }
    __syncthreads();
    // Same 16x16 tile decomposition as project(): each wave owns a disjoint
    // K residue class (wave/8) and a 16-output tile (wave%8).
    int k = (wave / 8) * 16;
    KPipe<BitsX2> pipe;
    pipe.init(w, base, n, wave, lane, limit, k);
    for (; k < limit; k += 64) {
      WinCodes<BitsX2> codes{pipe.ring[0], lane, pipe.shift,
                             pipe.e0,     pipe.r0,    {},
                             {},
                             &pipe};
      codes.init();
#pragma unroll
      for (int side = 0; side < 2; ++side) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          half2 weights;
#pragma unroll
          for (int i = 0; i < 2; ++i)
            weights[i] = decode<CB>(codes.state(side * 4 + r * 2 + i));
#pragma unroll
          for (int p = 0; p < MaxRows; ++p) {
            if (p >= m)
              break;
            half2 values = *reinterpret_cast<const half2 *>(
                &input[p][k + 2 * (lane % 4) + 8 * r]);
            acc[p][side] =
                __builtin_amdgcn_fdot2(weights, values, acc[p][side], false);
          }
        }
      }
      pipe.advance(k, limit);
    }
    __syncthreads();
  }
  // Wave-local partial -> cross-split reduce -> raw 128 outputs, per row.
  for (int p = 0; p < m; ++p) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      float v = acc[p][side];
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
      emit(p, v);
    }
    __syncthreads();
  }
}

template <int MaxRows, bool Rotated, class Emit>
__device__ void expert_project_rows(Exl3Matrix w, const half *const *x, int m,
                                    int k0, int k1, Emit emit) {
  if (w.half_k)
    project_rows<5, Exl3Codebook::MUL1, MaxRows, Rotated, false>(w, x, m, k0,
                                                               k1, emit);
  else
    project_rows<4, Exl3Codebook::MUL1, MaxRows, Rotated, false>(w, x, m, k0,
                                                               k1, emit);
}

// Applies the output Hadamard and svh to a raw wave-0 partial and stores or
// atomically accumulates the block's 128 outputs.
template <bool Atomic>
__device__ void emit(float4 v, const void *svh, int col, float *dst,
                     float scale) {
  if (threadIdx.x >= 32)
    return;
  v = rotate128(v, threadIdx.x);
  for (int i = 0; i < 4; ++i) {
    float val =
        v[i] * float(static_cast<const half *>(svh)[col + i]) * scale;
    if constexpr (Atomic)
      atomicAdd(&dst[col + i], val);
    else
      dst[col + i] = val;
  }
}

template <int BitsX2, Exl3Codebook CB, bool Split = false>
__global__ void fused(Exl3Matrix w, const half *x, float *y, int kslice = 0) {
  int k0 = 0, k1 = w.cols;
  if constexpr (Split) {
    k0 = blockIdx.z * kslice;
    k1 = min(w.cols, k0 + kslice);
  }
  float4 v = project<BitsX2, CB, false, false>(
      w, x + size_t(blockIdx.y) * w.cols, k0, k1);
  emit<Split>(v, w.svh, blockIdx.x * 128 + threadIdx.x * 4,
              y + size_t(blockIdx.y) * w.rows, 1.f);
}

// Deterministic split path: each (row-tile, token, split) block stores its
// rotated+svh partial to part[(split*m + tok)*rows + col] and fused_reduce
// sums the splits in a fixed order, so repeated launches are bitwise
// identical (unlike atomicAdd accumulation).
template <int BitsX2, Exl3Codebook CB>
__global__ void fused_part(Exl3Matrix w, const half *x, float *part,
                           int kslice, int m) {
  int k0 = blockIdx.z * kslice;
  int k1 = min(w.cols, k0 + kslice);
  float4 v = project<BitsX2, CB, false, false>(
      w, x + size_t(blockIdx.y) * w.cols, k0, k1);
  if (threadIdx.x >= 32)
    return;
  v = rotate128(v, threadIdx.x);
  int col = blockIdx.x * 128 + threadIdx.x * 4;
  float *dst = part + (size_t(blockIdx.z) * m + blockIdx.y) * w.rows + col;
  for (int i = 0; i < 4; ++i)
    dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
}

// Two same-shape EXL3 projections over the same input in one launch:
// blockIdx.x < w0.rows/128 selects w0/part0, the rest select w1/part1.
// Each block runs the identical fused_part body, so results are bitwise
// identical to two separate fused_part launches.
template <int BitsX2, Exl3Codebook CB>
__global__ void fused_part_pair(Exl3Matrix w0, Exl3Matrix w1, const half *x,
                                float *part0, float *part1, int kslice,
                                int m) {
  int hx = w0.rows / 128;
  bool second = int(blockIdx.x) >= hx;
  Exl3Matrix w = second ? w1 : w0;
  float *part = second ? part1 : part0;
  int bx = second ? blockIdx.x - hx : blockIdx.x;
  int k0 = blockIdx.z * kslice;
  int k1 = min(w.cols, k0 + kslice);
  float4 v = project<BitsX2, CB, false, false>(
      w, x + size_t(blockIdx.y) * w.cols, k0, k1, bx);
  if (threadIdx.x >= 32)
    return;
  v = rotate128(v, threadIdx.x);
  int col = bx * 128 + threadIdx.x * 4;
  float *dst = part + (size_t(blockIdx.z) * m + blockIdx.y) * w.rows + col;
  for (int i = 0; i < 4; ++i)
    dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
}

__global__ void fused_reduce(const float *part, float *y, int splits, int m,
                             int rows) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= m * rows)
    return;
  const float *base = part + size_t(idx / rows) * rows + idx % rows;
  float acc = 0.f;
  for (int s = 0; s < splits; ++s)
    acc += base[size_t(s) * m * rows];
  y[idx] = acc;
}

// Paired counterpart of fused_reduce: the flattened index covers y0's
// m*rows0 elements then y1's; per-element summation order is unchanged.
__global__ void fused_reduce_pair(const float *part0, const float *part1,
                                  float *y0, float *y1, int splits, int m,
                                  int rows0, int rows1) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n0 = m * rows0;
  bool second = idx >= n0;
  const float *part = second ? part1 : part0;
  float *y = second ? y1 : y0;
  int rows = second ? rows1 : rows0;
  int i = second ? idx - n0 : idx;
  if (i >= m * rows)
    return;
  const float *base = part + size_t(i / rows) * rows + i % rows;
  float acc = 0.f;
  for (int s = 0; s < splits; ++s)
    acc += base[size_t(s) * m * rows];
  y[i] = acc;
}

template <bool Rotated = false, bool Streaming = false>
__device__ float4 expert_project(Exl3Matrix w, const half *x, int k0, int k1) {
  if (w.half_k)
    return project<5, Exl3Codebook::MUL1, Rotated, Streaming>(w, x, k0, k1);
  return project<4, Exl3Codebook::MUL1, Rotated, Streaming>(w, x, k0, k1);
}

__host__ __device__ int moe_kslice(int cols, int splits) {
  return ((cols + splits - 1) / splits + 127) / 128 * 128;
}

// Writes raw gate/up dots for one expert FFN tile into a fp32 buffer laid out
// gu[(split*2 + which) * count * ffn + e * ffn + col], one slot per K split so
// no atomics or pre-zeroing are needed. blockIdx.z: even gate, odd up.
__global__ void moe_prep(const Exl3Expert *experts, int count, int ffn,
                         const half *x, float *gu, int splits) {
  auto w = (blockIdx.z & 1) ? experts[blockIdx.y].up : experts[blockIdx.y].gate;
  int k0 = (blockIdx.z >> 1) * moe_kslice(w.cols, splits);
  if (k0 >= w.cols)
    return;
  float4 v = expert_project<false, false>(
      w, x, k0, min(w.cols, k0 + moe_kslice(w.cols, splits)));
  if (threadIdx.x < 32) {
    float *dst = gu + (size_t(blockIdx.z >> 1) * 2 + (blockIdx.z & 1)) * count *
                          ffn +
                 size_t(blockIdx.y) * ffn + blockIdx.x * 128 + threadIdx.x * 4;
    for (int i = 0; i < 4; ++i)
      dst[i] = v[i];
  }
}

// Applies the output Hadamards, svh scales and silu(gate)*up*suh(down), then
// rotates into the down projection's input domain. One wave per 128-FFN tile.
__global__ void moe_swiglu(const Exl3Expert *experts, int count, int ffn,
                           const float *gu, half *scratch, int splits) {
  int lane = threadIdx.x % 32;
  int tiles = ffn / 128;
  int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (tile >= count * tiles)
    return;
  int e = tile / tiles, t = tile % tiles;
  auto &w = experts[e];
  int live = (w.gate.cols + moe_kslice(w.gate.cols, splits) - 1) /
             moe_kslice(w.gate.cols, splits);
  const float *base = gu + size_t(e) * ffn + t * 128 + lane * 4;
  float4 gv{}, uv{};
  for (int s = 0; s < live; ++s) {
    const float *g = base + size_t(s) * 2 * count * ffn;
    const float *u = g + size_t(count) * ffn;
    for (int i = 0; i < 4; ++i) {
      gv[i] += g[i];
      uv[i] += u[i];
    }
  }
  gv = rotate128(gv, lane);
  uv = rotate128(uv, lane);
  int col = t * 128 + lane * 4;
  auto sg = static_cast<const half *>(w.gate.svh);
  auto su = static_cast<const half *>(w.up.svh);
  auto sd = static_cast<const half *>(w.down.suh);
  float4 h;
  for (int i = 0; i < 4; ++i) {
    float gg = gv[i] * float(sg[col + i]);
    float uu = uv[i] * float(su[col + i]);
    h[i] = gg / (1.f + expf(-gg)) * uu * float(sd[col + i]);
  }
  h = rotate128(h, lane);
  for (int i = 0; i < 4; ++i)
    scratch[size_t(e) * w.down.cols + col + i] = h[i];
}

// One block per (output tile, expert, K split). Linear epilogue means split
// partials accumulate atomically after rotation and the router weight.
__global__ void moe_down(const Exl3Expert *experts, int count,
                         const half *scratch, const float *router, float *y,
                         int splits) {
  auto w = experts[blockIdx.y].down;
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  int k0 = blockIdx.z * kslice;
  if (k0 >= w.cols)
    return;
  float4 v = expert_project<true, false>(w, scratch + size_t(blockIdx.y) * w.cols,
                                        k0, min(w.cols, k0 + kslice));
  if (count * splits > 1)
    emit<true>(v, w.svh, blockIdx.x * 128 + threadIdx.x * 4, y,
               router[blockIdx.y]);
  else
    emit<false>(v, w.svh, blockIdx.x * 128 + threadIdx.x * 4, y,
                router[blockIdx.y]);
}

// Deterministic moe_down: each (output tile, expert, split) block stores its
// rotated+svh partial to part[(split*count + expert)*hidden + col], then
// moe_down_reduce applies the router weights and sums in a fixed order —
// bitwise reproducible unlike atomicAdd accumulation.
__global__ void moe_down_part(const Exl3Expert *experts, int count,
                              const half *scratch, float *part, int splits,
                              int hidden) {
  auto w = experts[blockIdx.y].down;
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  int k0 = blockIdx.z * kslice;
  int col = blockIdx.x * 128 + threadIdx.x * 4;
  float *dst = part + (size_t(blockIdx.z) * count + blockIdx.y) * hidden + col;
  if (k0 >= w.cols) {
    if (threadIdx.x < 32)
      for (int i = 0; i < 4; ++i)
        dst[i] = 0.f;
    return;
  }
  float4 v = expert_project<true, false>(w, scratch + size_t(blockIdx.y) * w.cols,
                                        k0, min(w.cols, k0 + kslice));
  if (threadIdx.x >= 32)
    return;
  v = rotate128(v, threadIdx.x);
  for (int i = 0; i < 4; ++i)
    dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
}

__global__ void moe_down_reduce(const float *part, const float *router,
                                float *y, int count, int splits, int hidden) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= hidden)
    return;
  float acc = 0.f;
  for (int e = 0; e < count; ++e) {
    const float w = router[e];
    for (int s = 0; s < splits; ++s)
      acc += w * part[(size_t(s) * count + e) * hidden + col];
  }
  y[col] = acc;
}

// ============================================================================
// Expert-Union Grouped MoE (batched verify). One launch per stage per layer:
// blockIdx.y selects an expert group whose <=8 token rows share every decoded
// trellis tile, while each pair keeps the per-token kernel's bitwise
// accumulation order (same K-split count => same grouping). gu layout mirrors
// moe_prep: gu[((split*2) + which) * pairs * ffn + pair * ffn + col].
// ============================================================================
__global__ void gmoe_prep(const Exl3Expert *experts, const int *off,
                          const int *gsplits, const int *tok, const half *x,
                          float *gu, int pairs, int ffn) {
  const int g = blockIdx.y;
  Exl3Matrix w = (blockIdx.z & 1) ? experts[g].up : experts[g].gate;
  const int sp = gsplits[g];
  const int split = blockIdx.z >> 1;
  if (split >= sp)
    return;
  const int ksl = moe_kslice(w.cols, sp);
  const int k0 = split * ksl;
  if (k0 >= w.cols)
    return;
  const int p0 = off[g], m = off[g + 1] - p0;
  const half *xrows[8];
  for (int i = 0; i < m; ++i)
    xrows[i] = x + size_t(tok[p0 + i]) * w.cols;
  const int which = blockIdx.z & 1;
  expert_project_rows<8, false>(
      w, xrows, m, k0, min(w.cols, k0 + ksl), [&](int i, float4 v) {
        float *dst = gu + (size_t(split) * 2 + which) * pairs * ffn +
                     size_t(p0 + i) * ffn + blockIdx.x * 128 + threadIdx.x * 4;
        for (int e = 0; e < 4; ++e)
          dst[e] = v[e];
      });
}

// Same math as moe_swiglu per (pair, ffn tile): split partial sums, output
// Hadamards + svh scales, silu(gate)*up, then rotate into the down domain.
__global__ void gmoe_swiglu(const Exl3Expert *experts, const int *grp,
                            const int *gsplits, int pairs, int ffn,
                            const float *gu, half *scratch) {
  int lane = threadIdx.x % 32;
  int tiles = ffn / 128;
  int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (tile >= pairs * tiles)
    return;
  int p = tile / tiles, t = tile % tiles;
  auto &w = experts[grp[p]];
  int ksl = moe_kslice(w.gate.cols, gsplits[grp[p]]);
  int live = (w.gate.cols + ksl - 1) / ksl;
  const float *base = gu + size_t(p) * ffn + t * 128 + lane * 4;
  float4 gv{}, uv{};
  for (int s = 0; s < live; ++s) {
    const float *g = base + size_t(s) * 2 * pairs * ffn;
    const float *u = g + size_t(pairs) * ffn;
    for (int i = 0; i < 4; ++i) {
      gv[i] += g[i];
      uv[i] += u[i];
    }
  }
  gv = rotate128(gv, lane);
  uv = rotate128(uv, lane);
  int col = t * 128 + lane * 4;
  auto sg = static_cast<const half *>(w.gate.svh);
  auto su = static_cast<const half *>(w.up.svh);
  auto sd = static_cast<const half *>(w.down.suh);
  float4 h;
  for (int i = 0; i < 4; ++i) {
    float gg = gv[i] * float(sg[col + i]);
    float uu = uv[i] * float(su[col + i]);
    h[i] = gg / (1.f + expf(-gg)) * uu * float(sd[col + i]);
  }
  h = rotate128(h, lane);
  for (int i = 0; i < 4; ++i)
    scratch[size_t(p) * w.down.cols + col + i] = h[i];
}

// Grouped moe_down_part: deterministic partials part[(split*pairs + pair) *
// hidden + col], same zero-fill for splits beyond the live range.
__global__ void gmoe_down_part(const Exl3Expert *experts, const int *off,
                               const int *gsplits, const half *scratch,
                               float *part, int pairs, int hidden) {
  const int g = blockIdx.y;
  Exl3Matrix w = experts[g].down;
  const int sp = gsplits[g];
  const int z = blockIdx.z;
  if (z >= sp)
    return;
  const int ksl = moe_kslice(w.cols, sp);
  const int k0 = z * ksl;
  const int p0 = off[g], m = off[g + 1] - p0;
  const int col = blockIdx.x * 128 + threadIdx.x * 4;
  float *dst = part + (size_t(z) * pairs + p0) * hidden + col;
  if (k0 >= w.cols) {
    if (threadIdx.x < 32)
      for (int i = 0; i < m; ++i)
        for (int e = 0; e < 4; ++e)
          dst[i * hidden + e] = 0.f;
    return;
  }
  const half *xrows[8];
  for (int i = 0; i < m; ++i)
    xrows[i] = scratch + size_t(p0 + i) * w.cols;
  expert_project_rows<8, true>(w, xrows, m, k0, min(w.cols, k0 + ksl),
                               [&](int i, float4 v) {
                                 v = rotate128(v, threadIdx.x);
                                 for (int e = 0; e < 4; ++e)
                                   dst[i * hidden + e] =
                                       v[e] * float(static_cast<const half *>(
                                                w.svh)[col + e]);
                               });
}

// Per-token router-ordered reduce: for each token walks its picks in router
// order and sums the pair's split partials, matching moe_down_reduce's
// (expert, split) accumulation order bitwise.
__global__ void gmoe_down_reduce(const float *part, const int *tpair,
                                 const float *trw, const int *grp,
                                 const int *gsplits, int T, int k_used,
                                 int pairs, int hidden, float *y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * hidden)
    return;
  int t = idx / hidden, col = idx % hidden;
  float acc = 0.f;
  for (int j = 0; j < k_used; ++j) {
    int p = tpair[t * k_used + j];
    if (p < 0)
      continue;
    float w = trw[t * k_used + j];
    int sp = gsplits[grp[p]];
    for (int s = 0; s < sp; ++s)
      acc += w * part[(size_t(s) * pairs + p) * hidden + col];
  }
  y[size_t(t) * hidden + col] = acc;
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

__global__ void zero_f32(float *p, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    p[i] = 0.f;
}

// M=1 GEMV launches far too few workgroups on 64 CUs when rows/128*m is small,
// so the K dimension is split across blockIdx.z and reduced with atomics.
// Target ~160 blocks; keep each split at least 256 K-elements to amortize the
// per-block staging and epilogue.
int pick_splits(int blocks, int cols, int target = 160) {
  if (blocks >= target || cols < 256)
    return 1;
  int splits = (target + blocks - 1) / blocks;
  int bound = cols / 256;
  if (splits > bound)
    splits = bound;
  return splits > 32 ? 32 : splits;
}

float *moe_buffer(size_t floats);

// Shared-expert gate+up style fusion: one fused_part_pair + one
// fused_reduce_pair replace two (fused_part + fused_reduce) pairs while
// producing bitwise-identical outputs to the separate launches. Requires
// equal bits_x2/cols and equal auto-computed split counts so the K slices
// match what each matrix would get alone (env overrides apply equally to
// both, so they keep equality too).
template <Exl3Codebook CB>
hipError_t launch_fused_pair(Exl3Matrix w0, Exl3Matrix w1, const half *x,
                             float *y0, float *y1, int m, hipStream_t s) {
  int s0 = pick_splits(w0.rows / 128, w0.cols);
  int s1 = pick_splits(w1.rows / 128, w1.cols);
  if (s0 != s1)
    return hipErrorInvalidValue;
  int splits = s0;
  if (const char *e = getenv("UKA_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  int kslice = ((w0.cols + splits - 1) / splits + 127) / 128 * 128;
  unsigned z = (w0.cols + kslice - 1) / kslice;
  if (z < 2)
    return hipErrorInvalidValue; // unsplittable: caller runs two fused<>
  float *buf = moe_buffer(size_t(z) * m * (w0.rows + w1.rows));
  if (!buf)
    return hipErrorMemoryAllocation;
  float *part0 = buf;
  float *part1 = buf + size_t(z) * m * w0.rows;
  dispatch_rate(w0.bits_x2(), [&]<int Rate>() {
    fused_part_pair<Rate, CB>
        <<<dim3(w0.rows / 128 + w1.rows / 128, m, z), 1024, 0, s>>>(
            w0, w1, x, part0, part1, kslice, m);
  });
  int n = m * (w0.rows + w1.rows);
  fused_reduce_pair<<<(unsigned(n) + 255) / 256, 256, 0, s>>>(
      part0, part1, y0, y1, z, m, w0.rows, w1.rows);
  return hipGetLastError();
}

template <Exl3Codebook CB>
void launch_fused(Exl3Matrix w, const half *x, float *y, int m, hipStream_t s) {
  // Split count is fixed as if m==1 so a batched call produces bitwise the
  // same per-token results as m=1 decode calls (verify relies on this).
  int splits = pick_splits(w.rows / 128, w.cols);
  if (const char *e = getenv("UKA_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  unsigned z = (w.cols + kslice - 1) / kslice;
  if (z > 1) {
    if (float *part = moe_buffer(size_t(z) * m * w.rows)) {
      dispatch_rate(w.bits_x2(), [&]<int Rate>() {
        fused_part<Rate, CB><<<dim3(w.rows / 128, m, z), 1024, 0, s>>>(
            w, x, part, kslice, m);
      });
      int n = m * w.rows;
      fused_reduce<<<(unsigned(n) + 255) / 256, 256, 0, s>>>(part, y, z, m,
                                                           w.rows);
      return;
    }
    size_t n = size_t(m) * w.rows;
    zero_f32<<<(unsigned(n) + 255) / 256, 256, 0, s>>>(y, n);
  }
  dispatch_rate(w.bits_x2(), [&]<int Rate>() {
    if (z > 1)
      fused<Rate, CB, true><<<dim3(w.rows / 128, m, z), 1024, 0, s>>>(w, x, y,
                                                                     kslice);
    else
      fused<Rate, CB><<<dim3(w.rows / 128, m), 1024, 0, s>>>(w, x, y, 0);
  });
}

// Lazily grown fp32 gate/up dot buffer for the fused MoE epilogue (the API's
// fp16 scratch is only count*ffn halves, too small for raw dot pairs).
float *moe_buffer(size_t floats) {
  static float *buf[16];
  static size_t cap[16];
  // Retired buffers must stay allocated: kernel args baked into captured HIP
  // graphs still hold their addresses, and freeing would let the allocator
  // hand those pages to a new buffer that graph replays then corrupt.
  static float *retired[16][64];
  static int nret[16];
  int dev;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16)
    return nullptr;
  if (cap[dev] < floats) {
    if (buf[dev] && nret[dev] < 64)
      retired[dev][nret[dev]++] = buf[dev];
    if (hipMalloc(&buf[dev], floats * sizeof(float)) != hipSuccess) {
      buf[dev] = nullptr;
      cap[dev] = 0;
      return nullptr;
    }
    cap[dev] = floats;
  }
  return buf[dev];
}

// Second per-device partials buffer for the parallel cold-chunk stream: fused
// slots are strided by the stage's output width, so two streams running
// different stages must not share one scratch.
float *moe_buffer2(size_t floats) {
  static float *buf[16];
  static size_t cap[16];
  int dev;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16)
    return nullptr;
  if (cap[dev] < floats) {
    if (hipMalloc(&buf[dev], floats * sizeof(float)) != hipSuccess) {
      buf[dev] = nullptr;
      cap[dev] = 0;
      return nullptr;
    }
    cap[dev] = floats;
  }
  return buf[dev];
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
        const int row = first_row + g * 16 + col;
        for (int i = 0; i < fragment_size; ++i)
          a[i] = row < m ? x[size_t(row) * w.cols + k + base + i] : half(0);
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
// Batched BF16 row gather: out[t, :] = table[tok_ids[t], :] with token ids read on-device.
static __global__ void embed_bf16_batch(const uint16_t* table, const int32_t* tok_ids, float* out, int hidden) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) out[size_t(blockIdx.y) * hidden + i] =
      __builtin_bit_cast(float, uint32_t(table[size_t(tok_ids[blockIdx.y]) * hidden + i]) << 16);
}
void launch_exl3_embed_batch(const uint16_t* table, const int32_t* tok_ids, float* out, int T, int hidden, hipStream_t stream) {
  embed_bf16_batch<<<dim3((hidden+255)/256, T), 256, 0, stream>>>(table, tok_ids, out, hidden);
}
// Variant replicating each row into hc channels: out[t*hc*hidden + c*hidden + i] (matches launch_exl3_embed).
static __global__ void embed_bf16_batch_hc(const uint16_t* table, const int32_t* tok_ids, float* out, int hidden, int hc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  const float v = __builtin_bit_cast(float, uint32_t(table[size_t(tok_ids[blockIdx.y]) * hidden + i]) << 16);
  for (int c = 0; c < hc; ++c) out[(size_t(blockIdx.y) * hc + c) * hidden + i] = v;
}
void launch_exl3_embed_batch_hc(const uint16_t* table, const int32_t* tok_ids, float* out, int T, int hidden, int hc, hipStream_t stream) {
  embed_bf16_batch_hc<<<dim3((hidden+255)/256, T), 256, 0, stream>>>(table, tok_ids, out, hidden, hc);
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
// Batched for EXL3 verify: blockIdx.z selects the token row; out is at
// expanded + t*out_stride, input at qk + t*in_stride.
static __global__ void expand_qk_batch(const float* qk, float* expanded, int groups, int heads, int dim,
                                       size_t in_stride, size_t out_stride) {
  int head = blockIdx.x, d = threadIdx.x;
  const size_t t = blockIdx.z;
  expanded[t * out_stride + (blockIdx.y * heads + head) * dim + d] =
      qk[t * in_stride + (blockIdx.y * groups + head / (heads / groups)) * dim + d];
}
void launch_exl3_expand_qk_batch(const float* qk, float* expanded, int groups, int heads, int dim,
                                 int T, size_t in_stride, size_t out_stride, hipStream_t stream) {
  expand_qk_batch<<<dim3(heads, 2, T), dim, 0, stream>>>(qk, expanded, groups, heads, dim, in_stride, out_stride);
}
hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const half *x, float *y,
                                half *scratch, int m, hipStream_t s) {
  return launch(false, w, x, y, scratch, m, s);
}
hipError_t launch_exl3_gemv_f16_pair(Exl3Matrix w0, Exl3Matrix w1,
                                     const half *x, float *y0, float *y1,
                                     half *scratch, int m, hipStream_t s) {
  if (!w0.valid() || !w1.valid() || !x || !y0 || !y1 || !scratch || m < 1 ||
      m > 8 || w0.bits_x2() != w1.bits_x2() || w0.cb != w1.cb ||
      w0.cols != w1.cols || w0.rows % 128 || w1.rows % 128 || w0.cols % 128)
    return hipErrorInvalidValue;
  hipError_t st;
  if (w0.cb == Exl3Codebook::MUL1)
    st = launch_fused_pair<Exl3Codebook::MUL1>(w0, w1, x, y0, y1, m, s);
  else if (w0.cb == Exl3Codebook::MCG)
    st = launch_fused_pair<Exl3Codebook::MCG>(w0, w1, x, y0, y1, m, s);
  else
    st = launch_fused_pair<Exl3Codebook::ThreeInst>(w0, w1, x, y0, y1, m, s);
  if (st != hipErrorInvalidValue)
    return st;
  st = launch(false, w0, x, y0, scratch, m, s);
  if (st == hipSuccess)
    st = launch(false, w1, x, y1, scratch, m, s);
  return st;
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
  int splits = pick_splits((ffn / 128) * count * 2, 4096, 640);
  if (const char *e = getenv("UKA_PREP_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  float *gu = moe_buffer(2 * size_t(splits) * count * ffn);
  if (!gu)
    return hipErrorMemoryAllocation;
  moe_prep<<<dim3(ffn / 128, count, 2 * splits), 1024, 0, stream>>>(
      experts, count, ffn, x, gu, splits);
  int tiles = count * (ffn / 128);
  moe_swiglu<<<(tiles + 7) / 8, 256, 0, stream>>>(experts, count, ffn, gu,
                                                  scratch, splits);
  return hipGetLastError();
}
hipError_t launch_exl3_moe_down_weighted(const Exl3Expert *experts, int count,
                                         int hidden, const half *scratch,
                                         const float *router, float *y,
                                         hipStream_t stream) {
  if (!experts || count <= 0 || hidden <= 0 || hidden % 128 || !scratch ||
      !router || !y)
    return hipErrorInvalidValue;
  int splits = pick_splits((hidden / 128) * count, 4096);
  if (const char *e = getenv("UKA_DOWN_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  if (count * splits > 1) {
    if (float *part = moe_buffer(size_t(splits) * count * hidden)) {
      moe_down_part<<<dim3(hidden / 128, count, splits), 1024, 0, stream>>>(
          experts, count, scratch, part, splits, hidden);
      moe_down_reduce<<<(unsigned(hidden) + 255) / 256, 256, 0, stream>>>(
          part, router, y, count, splits, hidden);
      return hipGetLastError();
    }
    size_t n = hidden;
    zero_f32<<<(unsigned(n) + 255) / 256, 256, 0, stream>>>(y, n);
    auto err = hipGetLastError();
    if (err != hipSuccess)
      return err;
  }
  moe_down<<<dim3(hidden / 128, count, splits), 1024, 0, stream>>>(
      experts, count, scratch, router, y, splits);
  return hipGetLastError();
}
hipError_t launch_exl3_moe_grouped_gate_up_swiglu(
    const Exl3Expert *experts, const int32_t *off, const int32_t *tok,
    const int32_t *grp, const int32_t *splits, int groups, int pairs,
    int splits_max, int ffn, const _Float16 *x, _Float16 *scratch,
    hipStream_t stream) {
  if (!experts || !off || !tok || !grp || !splits || groups <= 0 || pairs <= 0 ||
      splits_max <= 0 || ffn <= 0 || ffn % 128 || !x || !scratch)
    return hipErrorInvalidValue;
  float *gu = moe_buffer(2 * size_t(splits_max) * pairs * ffn);
  if (!gu)
    return hipErrorMemoryAllocation;
  gmoe_prep<<<dim3(ffn / 128, groups, 2 * splits_max), 1024, 0, stream>>>(
      experts, off, splits, tok, reinterpret_cast<const half *>(x), gu, pairs,
      ffn);
  int tiles = pairs * (ffn / 128);
  gmoe_swiglu<<<(tiles + 7) / 8, 256, 0, stream>>>(
      experts, grp, splits, pairs, ffn, gu, reinterpret_cast<half *>(scratch));
  return hipGetLastError();
}
hipError_t launch_exl3_moe_grouped_down_weighted(
    const Exl3Expert *experts, const int32_t *off, const int32_t *grp,
    const int32_t *splits, int groups, int pairs, int splits_max, int hidden,
    const _Float16 *scratch, const int32_t *tpair, const float *trw, int T,
    int k_used, float *y, hipStream_t stream) {
  if (!experts || !off || !grp || !splits || groups <= 0 || pairs <= 0 ||
      splits_max <= 0 || hidden <= 0 || hidden % 128 || !scratch || !tpair ||
      !trw || !y || T <= 0 || k_used <= 0)
    return hipErrorInvalidValue;
  float *part = moe_buffer(size_t(splits_max) * pairs * hidden);
  if (!part)
    return hipErrorMemoryAllocation;
  gmoe_down_part<<<dim3(hidden / 128, groups, splits_max), 1024, 0, stream>>>(
      experts, off, splits, reinterpret_cast<const half *>(scratch), part,
      pairs, hidden);
  gmoe_down_reduce<<<(unsigned(T) * hidden + 255) / 256, 256, 0, stream>>>(
      part, tpair, trw, grp, splits, T, k_used, pairs, hidden, y);
  return hipGetLastError();
}

// ============================================================================
// Prefill MoE gather/scatter: keeps the (token, expert) pair pipeline fully on
// device. pair slots are ordered cold-first ([0,pc) cold experts on the 8060S
// UMA pinned buffer, [pc,P) hot experts in R9700 VRAM); each block copies one
// token row into its assigned slot, replacing the host memcpy gather.
// ============================================================================
static __global__ void moe_gather_rows(const half *__restrict__ x,
                                       const int32_t *__restrict__ pair_src,
                                       half *__restrict__ cold_x,
                                       half *__restrict__ hot_x, int pc,
                                       int p0, int width) {
  const int p = p0 + blockIdx.x;
  const half *src = x + size_t(pair_src[p]) * width;
  half *dst = (p < pc) ? cold_x + size_t(p) * width
                      : hot_x + size_t(p) * width;
  const int vec = width / 8;
  auto *s = reinterpret_cast<const uint4 *>(src);
  auto *d = reinterpret_cast<uint4 *>(dst);
  for (int i = threadIdx.x; i < vec; i += blockDim.x)
    d[i] = s[i];
  for (int i = vec * 8 + threadIdx.x; i < width; i += blockDim.x)
    dst[i] = src[i];
}

// Weighted scatter into token rows: out[t] = sum_j w_p * out[p] over the
// token's pair slots in append order — the same accumulation sequence as the
// host loop it replaces, so results stay bitwise identical. Cold slice rows
// live in the UMA pinned buffer (read over the interconnect), hot rows in VRAM.
static __global__ void moe_scatter_rows(const float *__restrict__ cold_out,
                                       const float *__restrict__ hot_out,
                                       int pc,
                                       const int32_t *__restrict__ tok_off,
                                       const int32_t *__restrict__ tok_list,
                                       const float *__restrict__ pair_w,
                                       int width, float *__restrict__ out) {
  const int t = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width)
    return;
  float acc = 0.f;
  for (int j = tok_off[t]; j < tok_off[t + 1]; ++j) {
    const int p = tok_list[j];
    const float *src = (p < pc) ? cold_out + size_t(p) * width
                                : hot_out + size_t(p) * width;
    acc += pair_w[p] * src[col];
  }
  out[size_t(t) * width + col] = acc;
}

void launch_exl3_moe_gather(const _Float16 *x, const int32_t *pair_src,
                            _Float16 *cold_x, _Float16 *hot_x, int pc, int p0,
                            int pairs, int width, hipStream_t stream) {
  moe_gather_rows<<<pairs, 128, 0, stream>>>(
      reinterpret_cast<const half *>(x), pair_src,
      reinterpret_cast<half *>(cold_x), reinterpret_cast<half *>(hot_x), pc,
      p0, width);
}

void launch_exl3_moe_scatter(const float *cold_out, const float *hot_out,
                             int pc, const int32_t *tok_off,
                             const int32_t *tok_list, const float *pair_w,
                             int T, int width, float *out, hipStream_t stream) {
  moe_scatter_rows<<<dim3((unsigned(width) + 255) / 256, T), 256, 0, stream>>>(
      cold_out, hot_out, pc, tok_off, tok_list, pair_w, width, out);
}

// ============================================================================
// Prefill grouped MoE dispatch: one launch per stage covers every routed hot
// expert instead of ~9 launches per expert slice. Each pair slot keeps the
// exact kernel path launch() would have picked for its slice (m>=16 fp8
// tiled, 8<=m<16 gemm, m<8 fused_part+reduce), so outputs are bitwise
// identical to per-slice dispatch. Device metadata per layer:
//   experts[g]  compacted Exl3Expert table (g = group id)
//   grp[p]      group id of pair slot p (hot region [pair0, pair0+ph))
//   path[p]     0=fp8 tiled, 1=gemm, 2=fused
//   ata[t*3]    {g, row0, m<=16} 16-row tile tasks for m>=16 slices
//   bta[t*3]    {g, row0, m}     one task per 8..15-row slice
//   cpa[i]      pair slot of each m<8 pair
// ============================================================================
__device__ inline Exl3Matrix gmoe_w(const Exl3Expert *ex, int g, int which) {
  const Exl3Expert &e = ex[g];
  return which == 0 ? e.gate : (which == 1 ? e.up : e.down);
}

// Rotated-input prep for every hot pair row: fp8-packed for tiled slices
// (prepare_fp8 semantics) and fp16-rotated for gemm slices (hadamard<true>).
__global__ void gmoe_prep_x(const Exl3Expert *experts, const int32_t *grp,
                            const int32_t *path, int pair0, int which,
                            const half *x, half *xr, int k) {
  const int p = pair0 + blockIdx.x;
  const int mode = path[p];
  if (mode >= 2) // 2=fused (no prep), 3=handled per-slice (cold m==16/64)
    return;
  const Exl3Matrix w = gmoe_w(experts, grp[p], which);
  const half *suh = static_cast<const half *>(w.suh);
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#if defined(__gfx1201__)
  if (mode == 0) {
    __shared__ float maxima[8];
    const size_t row = size_t(p) * k;
    auto packed = reinterpret_cast<uint8_t *>(xr + row);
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
      maxima[wave] = peak;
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
    return;
  }
#endif
  for (int tile = wave; tile * 128 < k; tile += blockDim.x / 32) {
    const int col = tile * 128 + lane * 4;
    float4 v;
    for (int i = 0; i < 4; ++i)
      v[i] = float(x[size_t(p) * k + col + i]) * float(suh[col + i]);
    v = rotate128(v, lane);
    for (int i = 0; i < 4; ++i)
      xr[size_t(p) * k + col + i] = v[i];
  }
}

// fp8 tiled_gemm (m>=16): identical math to tiled_gemm<1,BitsX2,MUL1> with the
// task's (row0,m) replacing (blockIdx.y*16, m). Rate-mismatched tasks exit so
// one launch per bits_x2 covers all experts.
// fp8 tiled_gemm (m>=16): identical math to tiled_gemm<4,BitsX2,MUL1> — one
// LaneCodes decode per k-step feeds up to 4 stacked 16-row tiles of a task
// {g,row0,m<=64}. Per-wave K accumulation is unchanged.
template <int BitsX2>
__global__ void gmoe_tiled_fp8(const Exl3Expert *experts, const int32_t *tasks,
                               int which, const half *x, float *y) {
#if defined(__gfx1201__)
  const int32_t *t = tasks + blockIdx.y * 3;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() != BitsX2)
    return;
  const int first_row = t[1], m_end = t[1] + t[2];
  constexpr int waves = 8;
  __shared__ union {
    uint8_t tile[waves][16][16];
    float partial[waves][256];
  } lds;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int col = lane % 16, base = lane / 16 * (16 - fragment_size);
  float8 acc[4]{};
  for (int k = wave * 16; k < w.cols; k += waves * 16) {
    auto tile = static_cast<const uint32_t *>(w.trellis) +
                (size_t(k / 16) * (w.rows / 16) + blockIdx.x) * (BitsX2 * 4);
    LaneCodes<BitsX2> codes(tile, lane);
    for (int j = 0; j < 8; ++j) {
      uint16_t state = codes.state(j);
      lds.tile[wave][lane / 4 + (j / 4) * 8]
              [lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8] =
          mul1_lut.code[__builtin_amdgcn_sad_u8(state * 0x83dcd12du, 0, 0)];
    }
    __syncthreads();
    int2_frag b;
    __builtin_memcpy(&b, &lds.tile[wave][col][base], sizeof(b));
    for (int g = 0; g < 4 && first_row + g * 16 < m_end; ++g) {
      int row = first_row + g * 16 + col;
      int2_frag a{};
      if (row < m_end)
        __builtin_memcpy(
            &a, reinterpret_cast<const uint8_t *>(x + size_t(row) * w.cols) + k +
                    base,
            sizeof(a));
      acc[g] =
          __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc[g]);
    }
    __syncthreads();
  }
  for (int g = 0; g < 4 && first_row + g * 16 < m_end; ++g) {
    for (int i = 0; i < 8; ++i)
      lds.partial[wave][fragment_row(lane, i) * 16 + col] = acc[g][i];
    __syncthreads();
    float sum = 0;
    for (int j = 0; j < waves; ++j)
      sum += lds.partial[j][threadIdx.x];
    int row = first_row + g * 16 + threadIdx.x / 16;
    if (row < m_end) {
      sum *= *reinterpret_cast<const float *>(x + size_t(row) * w.cols +
                                              w.cols / 2);
      y[size_t(row) * w.rows + blockIdx.x * 16 + threadIdx.x % 16] = sum;
    }
    __syncthreads();
  }
#endif
}

// fp16 tiled_gemm (cold m==16/64 on gfx1151): identical math to the non-fp8
// branch of tiled_gemm<4,BitsX2,MUL1> — one decoded tile per k-step feeds up
// to 4 stacked 16-row tiles of a task {g,row0,m<=64}.
template <int BitsX2>
__global__ void gmoe_tiled_h16(const Exl3Expert *experts, const int32_t *tasks,
                               int which, const half *x, float *y) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  const int32_t *t = tasks + blockIdx.y * 3;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() != BitsX2 || w.cb != Exl3Codebook::MUL1)
    return;
  const int first_row = t[1], m_end = t[1] + t[2];
  constexpr int waves = 8;
  __shared__ union {
    half tile[waves][16][16];
    float partial[waves][256];
  } lds;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int col = lane % 16, base = lane / 16 * (16 - fragment_size);
  float8 acc[4]{};
  for (int k = wave * 16; k < w.cols; k += waves * 16) {
    auto tile = static_cast<const uint32_t *>(w.trellis) +
                (size_t(k / 16) * (w.rows / 16) + blockIdx.x) * (BitsX2 * 4);
    LaneCodes<BitsX2> codes(tile, lane);
    for (int j = 0; j < 8; ++j) {
      uint16_t state = codes.state(j);
      lds.tile[wave][lane / 4 + (j / 4) * 8]
              [lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8] =
          decode<Exl3Codebook::MUL1>(state);
    }
    __syncthreads();
    fragment b;
    for (int i = 0; i < fragment_size; ++i)
      b[i] = lds.tile[wave][col][base + i];
    for (int g = 0; g < 4 && first_row + g * 16 < m_end; ++g) {
      fragment a;
      const int row = first_row + g * 16 + col;
      for (int i = 0; i < fragment_size; ++i)
        a[i] = row < m_end ? x[size_t(row) * w.cols + k + base + i] : half(0);
      acc[g] = wmma(a, b, acc[g]);
    }
    __syncthreads();
  }
  for (int g = 0; g < 4 && first_row + g * 16 < m_end; ++g) {
    for (int i = 0; i < 8; ++i)
      lds.partial[wave][fragment_row(lane, i) * 16 + col] = acc[g][i];
    __syncthreads();
    float sum = 0;
    for (int j = 0; j < waves; ++j)
      sum += lds.partial[j][threadIdx.x];
    int row = first_row + g * 16 + threadIdx.x / 16;
    if (row < m_end)
      y[size_t(row) * w.rows + blockIdx.x * 16 + threadIdx.x % 16] = sum;
    __syncthreads();
  }
#endif
}

// Stages one 16x16 weight tile into shared[n'][k'] via LaneCodes — the same
// states weight() would produce for MUL1 codebooks, read lane-structured
// instead of per-element gathers.
template <int BitsX2>
__device__ inline void gmoe_stage_mul1(const Exl3Matrix &w, int k, int nblk,
                                       int lane, half (&tile)[16][16]) {
  auto tp = static_cast<const uint32_t *>(w.trellis) +
            (size_t(k / 16) * (w.rows / 16) + nblk) * (BitsX2 * 4);
  LaneCodes<BitsX2> codes(tp, lane);
  for (int j = 0; j < 8; ++j)
    tile[lane / 4 + (j / 4) * 8][lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8] =
        mul1(codes.state(j));
}

// gemm path: one task per <=64-row chunk {g,row0,m}; each block computes 16
// n-columns x up to 4 stacked 16-row tiles, sharing one decoded weight tile
// per k-step. Per-row math is identical to emitting one 16-row task per tile.
__global__ void gmoe_gemm(const Exl3Expert *experts, const int32_t *tasks,
                          int which, const half *x, float *y) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  const int32_t *t = tasks + blockIdx.y * 3;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  const int r0 = t[1], m_end = t[1] + t[2];
  __shared__ half tile[16][16];
  int lane = threadIdx.x, col = lane % 16,
      halfbase = lane / 16 * (16 - fragment_size);
  int n = blockIdx.x * 16 + col;
  // gfx1201 stages via LaneCodes (same states, lane-structured reads); on
  // gfx1151 the extra code paths measurably regress, so keep weight() there.
#if defined(__gfx1201__)
  const bool mul1 = w.cb == Exl3Codebook::MUL1;
#endif
  float8 acc[4];
  for (int rt = 0; rt < 4; ++rt)
    for (int i = 0; i < 8; ++i) acc[rt][i] = 0.f;
  for (int k = 0; k < w.cols; k += 16) {
#if defined(__gfx1201__)
    if (mul1) {
      switch (w.bits_x2()) {
        case 2: gmoe_stage_mul1<2>(w, k, blockIdx.x, lane, tile); break;
        case 3: gmoe_stage_mul1<3>(w, k, blockIdx.x, lane, tile); break;
        case 4: gmoe_stage_mul1<4>(w, k, blockIdx.x, lane, tile); break;
        case 5: gmoe_stage_mul1<5>(w, k, blockIdx.x, lane, tile); break;
        case 6: gmoe_stage_mul1<6>(w, k, blockIdx.x, lane, tile); break;
        case 7: gmoe_stage_mul1<7>(w, k, blockIdx.x, lane, tile); break;
        case 8: gmoe_stage_mul1<8>(w, k, blockIdx.x, lane, tile); break;
        default:
          for (int i = lane; i < 256; i += 32)
            tile[i % 16][i / 16] =
                weight(w, k + i / 16, blockIdx.x * 16 + i % 16);
      }
    } else {
      for (int i = lane; i < 256; i += 32)
        tile[i % 16][i / 16] = weight(w, k + i / 16, blockIdx.x * 16 + i % 16);
    }
#else
    for (int i = lane; i < 256; i += 32)
      tile[i % 16][i / 16] = weight(w, k + i / 16, blockIdx.x * 16 + i % 16);
#endif
    __syncthreads();
    fragment b;
    for (int i = 0; i < fragment_size; ++i)
      b[i] = tile[col][halfbase + i];
    for (int rt = 0; rt < 4 && r0 + 16 * rt < m_end; ++rt) {
      const int token = r0 + 16 * rt + col;
      fragment a;
      for (int i = 0; i < fragment_size; ++i)
        a[i] = token < m_end ? x[size_t(token) * w.cols + k + halfbase + i]
                             : half(0);
      acc[rt] = wmma(a, b, acc[rt]);
    }
    __syncthreads();
  }
  for (int rt = 0; rt < 4; ++rt)
    for (int i = 0; i < 8; ++i) {
      int row = r0 + 16 * rt + fragment_row(lane, i);
      if (row < m_end)
        y[size_t(row) * w.rows + n] = acc[rt][i];
    }
#endif
}

// fused path (m<8): one task per slice {g,p0,m,c0} runs project_rows over the
// slice's contiguous rows — every row accumulates in the identical order to
// fused_part (per project_rows contract) while each decoded trellis tile is
// shared across rows. Partials land in cpa-ordinal rows (c0+p) so the same
// gmoe_fused_reduce scatters them back to pair slots.
template <int BitsX2>
__global__ void gmoe_fused_rows(const Exl3Expert *experts, const int32_t *tasks,
                                int which, int npairs, int kslice,
                                const half *x, float *part) {
  const int32_t *t = tasks + blockIdx.y * 4;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() != BitsX2 || w.cb != Exl3Codebook::MUL1)
    return;
  const int p0 = t[1], m = t[2], c0 = t[3];
  const int k0 = blockIdx.z * kslice, k1 = min(w.cols, k0 + kslice);
  const half *xrows[8];
  for (int p = 0; p < m; ++p)
    xrows[p] = x + size_t(p0 + p) * w.cols;
  const int col0 = blockIdx.x * 128;
  project_rows<BitsX2, Exl3Codebook::MUL1, 8, false, false>(
      w, xrows, m, k0, k1, [&](int p, float4 v) {
        v = rotate128(v, threadIdx.x);
        const int col = col0 + threadIdx.x * 4;
        float *dst = part + (size_t(blockIdx.z) * npairs + c0 + p) * w.rows + col;
        for (int i = 0; i < 4; ++i)
          dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
      });
}

__global__ void gmoe_fused_reduce(const float *part, const int32_t *cp,
                                  float *y, int splits, int count, int pbase,
                                  int pstride, int rows) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count * rows)
    return;
  const int i = idx / rows, col = idx % rows;
  float acc = 0.f;
  for (int s = 0; s < splits; ++s)
    acc += part[(size_t(s) * pstride + pbase + i) * rows + col];
  y[size_t(cp[i]) * rows + col] = acc;
}

// Output Hadamard + svh for every non-fused pair (hadamard<false> semantics).
__global__ void gmoe_epilogue(const Exl3Expert *experts, const int32_t *grp,
                              const int32_t *path, int pair0, int which,
                              float *y, int width) {
  const int p = pair0 + blockIdx.y;
  if (path[p] >= 2)
    return;
  const Exl3Matrix w = gmoe_w(experts, grp[p], which);
  const int lane = threadIdx.x;
  const int col = blockIdx.x * 128 + lane * 4;
  const size_t idx = size_t(p) * width + col;
  float4 v;
  for (int i = 0; i < 4; ++i)
    v[i] = y[idx + i];
  v = rotate128(v, lane);
  auto svh = static_cast<const half *>(w.svh);
  for (int i = 0; i < 4; ++i)
    y[idx + i] = v[i] * float(svh[col + i]);
}

hipError_t launch_exl3_pf_moe_stage(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *ata, int nA, const int32_t *bta, int nB, const int32_t *cpa,
    int nC, const int32_t *cta, int nCt, const int32_t *fta, int nF, int npairs,
    int c0_base, int which, int pair0, int ph, int rows, int cols,
    const _Float16 *x, _Float16 *xr, float *y, hipStream_t stream,
    int part_id) {
  if (!experts || !grp || !path || !x || !xr || !y || ph < 0 || rows <= 0 ||
      cols <= 0 || rows % 128 || cols % 128)
    return hipErrorInvalidValue;
  const half *xh = reinterpret_cast<const half *>(x);
  half *xrh = reinterpret_cast<half *>(xr);
  if (nA + nB + nCt > 0) {
    gmoe_prep_x<<<ph, 256, 0, stream>>>(experts, grp, path, pair0, which, xh,
                                        xrh, cols);
    auto err = hipGetLastError();
    if (err != hipSuccess)
      return err;
  }
  if (nA > 0) {
    gmoe_tiled_fp8<4><<<dim3(rows / 16, nA), 256, 0, stream>>>(experts, ata,
                                                              which, xrh, y);
    gmoe_tiled_fp8<5><<<dim3(rows / 16, nA), 256, 0, stream>>>(experts, ata,
                                                              which, xrh, y);
  }
  if (nCt > 0) {
    gmoe_tiled_h16<4><<<dim3(rows / 16, nCt), 256, 0, stream>>>(experts, cta,
                                                              which, xrh, y);
    gmoe_tiled_h16<5><<<dim3(rows / 16, nCt), 256, 0, stream>>>(experts, cta,
                                                              which, xrh, y);
  }
  if (nB > 0)
    gmoe_gemm<<<dim3(rows / 16, nB), 32, 0, stream>>>(experts, bta, which, xrh,
                                                     y);
  auto err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (nF > 0) {
    int splits = pick_splits(rows / 128, cols);
    if (const char *e = getenv("UKA_SPLITS"))
      splits = atoi(e) < 1 ? 1 : atoi(e);
    const int kslice = ((cols + splits - 1) / splits + 127) / 128 * 128;
    const unsigned z = (cols + kslice - 1) / kslice;
    float *part = part_id ? moe_buffer2(size_t(z) * npairs * rows)
                          : moe_buffer(size_t(z) * npairs * rows);
    if (!part)
      return hipErrorMemoryAllocation;
    gmoe_fused_rows<4><<<dim3(rows / 128, nF, z), 1024, 0, stream>>>(
        experts, fta, which, npairs, kslice, xh, part);
    gmoe_fused_rows<5><<<dim3(rows / 128, nF, z), 1024, 0, stream>>>(
        experts, fta, which, npairs, kslice, xh, part);
    gmoe_fused_reduce<<<(unsigned(nC) * rows + 255) / 256, 256, 0, stream>>>(
        part, cpa, y, z, nC, c0_base, npairs, rows);
  }
  err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (nA + nB + nCt > 0)
    gmoe_epilogue<<<dim3(rows / 128, ph), 32, 0, stream>>>(experts, grp, path,
                                                          pair0, which, y,
                                                          rows);
  return hipGetLastError();
}

// Pre-grow the per-device scratch before HIP graph capture: any realloc
// inside capture (or after pointers were baked into captured kernels) would
// leave graphs replaying into a stale/moved allocation.
void exl3_moe_reserve(size_t floats) { (void)moe_buffer(floats); }
} // namespace uka
