#include "m1_route.cuh"
#include "uka/env_flags.hpp"
#include "uka/exl3.hpp"
#include "uka/lmhead_fused.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <type_traits>

namespace uka {
namespace {
using half = _Float16;

#if defined(__gfx1201__) && defined(UKA_RDNA4_NT_WEIGHTS) && UKA_RDNA4_NT_WEIGHTS
#define UKA_EXL3_NT_STREAMING true
#else
#define UKA_EXL3_NT_STREAMING false
#endif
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
#if defined(__gfx1201__) && defined(UKA_RDNA4_NT_WEIGHTS) && UKA_RDNA4_NT_WEIGHTS
  uint32_t window =
      (uint32_t(__builtin_nontemporal_load(p + (prev ^ 1))) << 16) |
      __builtin_nontemporal_load(p + (word ^ 1));
#else
  uint32_t window = (uint32_t(p[prev ^ 1]) << 16) | p[word ^ 1];
#endif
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

// Both SAD results fit in ten bits. Accumulate them directly into the two
// half encodings, then issue one packed FMA for the pair consumed by fdot2.
template <Exl3Codebook CB, bool Tuned = false>
__device__ half2 decode_pair(uint16_t lo, uint16_t hi) {
#if defined(__gfx1201__) || defined(__gfx1151__)
#if defined(__gfx1201__)
  constexpr bool packed_sad = true;
#else
  constexpr bool packed_sad = Tuned;
#endif
  if constexpr (CB == Exl3Codebook::MUL1 && packed_sad) {
    uint32_t packed = __builtin_amdgcn_sad_u8(lo * 0x83dcd12du, 0, 0x64006400u);
    asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(packed)
        : "v"(hi * 0x83dcd12du), "v"(packed));
    return __builtin_elementwise_fma(__builtin_bit_cast(half2, packed),
        __builtin_bit_cast(half2, 0x1eee1eeeu),
        __builtin_bit_cast(half2, 0xc931c931u));
  }
#endif
  return half2{decode<CB>(lo), decode<CB>(hi)};
}

// Runtime-codebook variant used only by the separate mixed-format kernels.
// Keeping one projection body avoids duplicating the whole trellis pipeline
// once per codebook; the cb predicate is uniform across a matrix.
__device__ half2 decode_pair_runtime(uint16_t lo, uint16_t hi, Exl3Codebook cb) {
  if (cb == Exl3Codebook::MUL1)
    return half2{mul1(lo), mul1(hi)};
  auto other = [cb](uint32_t x) {
    x = cb == Exl3Codebook::MCG ? x * 0xcbac1fed : x * 89226354u + 64248484u;
    x = (x & 0x8fff8fff) ^ 0x3b603b60;
    half2 pair = __builtin_bit_cast(half2, x);
    return pair[0] + pair[1];
  };
  return half2{other(lo), other(hi)};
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

// Pack M*K activation bytes followed by M scales in the 2*M*K scratch bytes.
__global__ void prepare_fp8(const half *x, const half *suh, half *scratch,
                            int k) {
#if defined(__gfx1201__)
  __shared__ float maxima[8];
  int lane = threadIdx.x % 32;
  size_t row = size_t(blockIdx.x) * k;
  // Store consecutive 16-column fragments for all rows together so
  // that a wave can fetch its activation tile with contiguous reads.
  // The m float scales follow the m*k FP8 bytes in the same scratch.
  auto packed = reinterpret_cast<uint8_t *>(scratch);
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
    reinterpret_cast<float *>(packed + size_t(gridDim.x) * k)[blockIdx.x] =
        scale / weight_scale;
  for (int col = threadIdx.x * 4; col < k; col += 1024) {
    auto v = transform(col) / scale;
    int pair = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0, false);
    int quad = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], pair, true);
    size_t offset = (size_t(col / 16) * gridDim.x + blockIdx.x) * 16 + col % 16;
    __builtin_memcpy(packed + offset, &quad, sizeof(quad));
  }
#endif
}

template <int BitsX2, bool Streaming = UKA_EXL3_NT_STREAMING>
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

template <bool Streaming>
__device__ uint16_t unpack_state(const uint32_t *tile, int position, int rate) {
  const auto window = exl3_state_window(position, rate);
#if defined(__gfx1201__) && defined(UKA_RDNA4_NT_WEIGHTS) && UKA_RDNA4_NT_WEIGHTS
  if constexpr (Streaming)
    return __builtin_amdgcn_alignbit(
        __builtin_nontemporal_load(tile + window.previous),
        __builtin_nontemporal_load(tile + window.current), window.shift);
#endif
  return __builtin_amdgcn_alignbit(tile[window.previous], tile[window.current],
                                   window.shift);
}

// Each lane decodes eight successive states. At six bits per weight a
// four-code group spans more than one 32-bit window, including its history.
template <int Rate, bool Streaming = UKA_EXL3_NT_STREAMING> struct LaneCodes {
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
    if constexpr (Rate > 8)
      return unpack_state<Streaming>(tile, lane * 8 + j, Rate);
    else
      return (j < 4 ? head : tail) >> (2 * Rate - (j % 4 + 1) * Rate / 2);
  }


};

// Per-lane register ring that keeps this lane's trellis window resident for
// the next `depth` K-steps. The old LDS staging issued a global load and then
// immediately stalled the whole wave on the dependent LDS store, exposing the
// full DRAM latency every iteration; here each load's data is not consumed
// for `depth` iterations, so all loads stay in flight without any LDS traffic
// or wave syncs. Adjacent pairs of lanes share history for the common 2- and 6-bit
// layouts. KStep is 16, 32 or 64 for 8, 16 or 32 waves, respectively.
template <int BitsX2, bool Streaming = UKA_EXL3_NT_STREAMING, int Depth = (BitsX2 <= 8 ? 4 : 6),
          bool Repacked = false, int KStep = 64>
struct KPipe {
  static_assert(KStep == 16 || KStep == 32 || KStep == 64);
  static constexpr int words = BitsX2 * 4;
  static constexpr int nw =
      BitsX2 == 4 ? 1 : (BitsX2 <= 8 || BitsX2 == 12) ? 2 : 3;
  static constexpr int depth = Depth;
  // A final chunk can contain fewer tiles than the ring depth. advance()
  // still rotates the unused entries, so give those a defined value.
  uint32_t ring[depth][nw]{};
  const uint32_t *tp;
  size_t step;
  int lane, ia, ib, ic, shift = 0, e0 = 0, r0 = 0;

  __device__ void init_lane(int l) {
    lane = l;
    if constexpr (BitsX2 == 4) {
      // Each pair ends on a word boundary. The even lane supplies the
      // preceding word including wrapped history at the tile seam.
      ia = (lane / 2 + (lane & 1) + 15) & 15;
    } else if constexpr (BitsX2 == 12) {
      int i = lane * 3 / 2 + (lane & 1);
      ia = i ? i - 1 : words - 1;
      ib = i;
    } else if constexpr (BitsX2 <= 8) {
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
  }

  __device__ void init(Exl3Matrix w, int base, int n, int wave, int l,
                       int limit, int k) {
    init_lane(l);
    if constexpr (Repacked) {
      // Each 64-column superblock contains four consecutive groups
      // of eight 16x16 tiles. A base always starts at a group boundary.
      const size_t tile = size_t(n / 128) * (w.cols / 2) + base / 2 + wave;
      step = size_t(KStep / 2) * words;
      tp = static_cast<const uint32_t *>(w.trellis) + tile * words;
    } else {
      step = size_t(w.rows) * BitsX2 / (64 / KStep);
      tp = static_cast<const uint32_t *>(w.trellis) +
           (size_t((base + k) / 16) * (w.rows / 16) + n / 16 + wave % 8) * words;
    }
#pragma unroll
    for (int d = 0; d < depth; ++d)
      if (k + d * KStep < limit)
        fetch(tp + d * step, ring[d]);
  }

  __device__ void fetch(const uint32_t *t, uint32_t *o) {
    if constexpr (Streaming) {
      o[0] = __builtin_nontemporal_load(t + ia);
      if constexpr (nw > 1)
        o[1] = __builtin_nontemporal_load(t + ib);
      if constexpr (nw > 2)
        o[2] = __builtin_nontemporal_load(t + ic);
    } else {
      o[0] = t[ia];
      if constexpr (nw > 1)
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
    if (k + depth * KStep < limit)
      fetch(tp + size_t(depth) * step, ring[depth - 1]);
    if (k + KStep < limit) tp += step;
  }

  __device__ uint32_t tail(const uint32_t *o) const {
    return __builtin_amdgcn_alignbit(o[1], o[0], shift);
  }

  // BitsX2>8 state extraction: word_j - (w0-1) = 1 + (j*BitsX2 + r0)/64.
  __device__ uint32_t window(const uint32_t *o, int j) const {
    int e = e0 + (j + 1) * (BitsX2 / 2);
    int jit = 1 + ((j * BitsX2 + r0) >> 6);
    uint32_t cur = jit == 2 ? o[2] : o[1];
    uint32_t prv = jit == 2 ? o[1] : o[0];
    return __builtin_amdgcn_alignbit(prv, cur, (32 - e % 32) % 32);
  }
};

// Register-ring twin of LaneCodes: state(j) is bitwise identical for both
// rate families (BitsX2<=8 uses the shared-history head/tail pair).
template <int BitsX2, class Pipe = KPipe<BitsX2>> struct WinCodes {
  const uint32_t *o;
  int lane, shift, e0, r0;
  uint32_t head, tail;
  const Pipe *pipe;
  uint32_t middle = 0;

  __device__ void init() {
    if constexpr (BitsX2 == 4 || BitsX2 == 12) {
#if defined(__gfx1201__) || defined(__gfx1151__)
      uint32_t other = __hip_move_dpp(o[0], 0x161, 15, 15, true);
#else
      uint32_t other = __shfl_xor(o[0], 1, 32);
#endif
      if constexpr (BitsX2 == 4) {
        // Eight 2-bit states and 14 history bits fit in one window.
        tail = (lane & 1) ? o[0] : __builtin_amdgcn_alignbit(o[0], other, 16);
        head = tail >> 8;
      } else {
        // At 6 bits an even lane's third word is its neighbour's first.
        // Odd lanes need no third word. Align the windows at states 2/5/7.
        bool odd = lane & 1;
        uint32_t a = odd ? o[0] : o[1];
        uint32_t b = odd ? o[1] : other;
        head = __builtin_amdgcn_alignbit(o[0], o[1], odd ? 30 : 14);
        middle = __builtin_amdgcn_alignbit(a, b, odd ? 12 : 28);
        tail = __builtin_amdgcn_alignbit(a, b, odd ? 0 : 16);
      }
    } else if constexpr (BitsX2 <= 8) {
      tail = pipe->tail(o);
      uint32_t prev = __shfl(tail, (lane + 31) % 32, 32);
      head = (prev << (BitsX2 * 2)) |
             ((tail >> (BitsX2 * 2)) & ((1u << (BitsX2 * 2)) - 1));
    } else if constexpr (BitsX2 == 10) {
      // Three consecutive 16-bit states span 26/28 bits at 5/6 bpw. Align
      // one window per triplet and reuse it for the adjacent states.
      head = pipe->window(o, 2);
      middle = pipe->window(o, 5);
      tail = pipe->window(o, 7);
    }
  }
  __device__ uint16_t state(int j) const {
    if constexpr (BitsX2 <= 8)
      return (j < 4 ? head : tail) >>
             (2 * BitsX2 - (j % 4 + 1) * BitsX2 / 2);
    else if constexpr (BitsX2 == 10) {
      if (j < 3) return head >> ((2 - j) * 5);
      if (j < 6) return middle >> ((5 - j) * 5);
      return tail >> ((7 - j) * 5);
    } else if constexpr (BitsX2 == 12) {
      if (j < 3) return head >> ((2 - j) * 6);
      if (j < 6) return middle >> ((5 - j) * 6);
      return tail >> ((7 - j) * 6);
    } else {
      return pipe->window(o, j);
    }
  }
};

// Rate 0 selects word extraction using the matrix's runtime bitrate. The
// specialized ring remains in use for the original GEMV rates.
template <int Rate, bool Streaming, bool Repacked, int Depth, int KStep = 64>
struct ProjectCodes {
  using Pipe = KPipe<Rate, UKA_EXL3_NT_STREAMING, Depth, Repacked, KStep>;
  Pipe pipe;
  __device__ ProjectCodes(Exl3Matrix w, int base, int n, int wave, int lane,
                          int limit, int k) {
    pipe.init(w, base, n, wave, lane, limit, k);
  }
  __device__ auto codes(int lane) const {
    WinCodes<Rate, Pipe> result{pipe.ring[0], lane, pipe.shift, pipe.e0,
                                pipe.r0, {}, {}, &pipe};
    result.init();
    return result;
  }
  __device__ void advance(int k, int limit) { pipe.advance(k, limit); }
};

template <bool Streaming, bool Repacked, int Depth, int KStep>
struct ProjectCodes<0, Streaming, Repacked, Depth, KStep> {
  struct Codes {
    const uint32_t *tile;
    int lane, rate;
    __device__ uint16_t state(int j) const {
      return unpack_state<Streaming>(tile, lane * 8 + j, rate);
    }
  };
  Codes current;
  size_t step;

  __device__ ProjectCodes(Exl3Matrix w, int base, int n, int wave, int lane,
                          int, int k) {
    const int rate = w.bits_x2();
    const size_t tile = Repacked
        ? size_t(n / 128) * (w.cols / 2) + base / 2 + wave
        : size_t((base + k) / 16) * (w.rows / 16) + n / 16 + wave % 8;
    current = {static_cast<const uint32_t *>(w.trellis) + tile * rate * 4,
               lane, rate};
    step = Repacked ? size_t(KStep / 2) * rate * 4
                    : size_t(w.rows) * rate / (64 / KStep);
  }
  __device__ Codes codes(int) const { return current; }
  __device__ void advance(int k, int limit) {
    if (k + KStep < limit) current.tile += step;
  }
};

// A wave produces 16 of 128 outputs. Keep all four logical K splits
// in its registers and retire them in the original FP32 order.
constexpr unsigned kProjectThreads = 8 * 32;

// Reduces a [k0,k1) slice of the K dimension into raw dot products on wave 0
// (four outputs per lane over the block's 128 rows). Callers apply the output
// Hadamard and svh, both linear, so K-split partials sum correctly.
template <int BitsX2, Exl3Codebook CB, bool Rotated = false,
          bool Streaming = UKA_EXL3_NT_STREAMING, bool Repacked = false,
          bool RuntimeCb = false, int Depth = BitsX2 <= 8 ? 4 : 6,
          bool Packed = false>
__device__ __forceinline__ float4 project(Exl3Matrix w, const half *x, int k0,
                                           int k1, int bx = -1) {
  constexpr int waves = kProjectThreads / 32, chunk = waves * 128;
  __shared__ half input[chunk];
  __shared__ float partial[4][waves][16];
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = (bx < 0 ? blockIdx.x : bx) * 128;
  float acc[4][2]{};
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
    ProjectCodes<BitsX2, Streaming, Repacked, Depth, 16>
        decoder(w, base, n, wave, lane, limit, 0);
    // K slices are multiples of 128, so every step has four full tiles.
    for (int off = 0; off < limit; off += 64) {
#pragma unroll
      for (int split = 0; split < 4; ++split) {
        int k = off + 16 * split;
        auto codes = decoder.codes(lane);
#pragma unroll
        for (int side = 0; side < 2; ++side) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            int j = side * 4 + r * 2;
            half2 weights = RuntimeCb
                ? decode_pair_runtime(codes.state(j), codes.state(j + 1), w.cb)
                : decode_pair<CB, Packed>(codes.state(j), codes.state(j + 1));
            half2 values;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              values[i] = input[k + 2 * (lane % 4) + 8 * r + i];
            }
            acc[split][side] =
                __builtin_amdgcn_fdot2(weights, values, acc[split][side], false);
          }
        }
        decoder.advance(k, limit);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int split = 0; split < 4; ++split) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      float v = acc[split][side];
      v += __shfl_xor(v, 1, 32);
      v += __shfl_xor(v, 2, 32);
      if (lane % 4 == 0)
        partial[split][wave][lane / 4 + side * 8] = v;
    }
  }
  __syncthreads();
  float4 v{};
  if (wave == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int out = lane * 4 + i;
#pragma unroll
      for (int split = 0; split < 4; ++split)
        v[i] += partial[split][out / 16][out % 16];
    }
  }
  __syncthreads();
  return v;
}

union RowTile {
  half input[4096];
  float partial[4][32][16];
};

__device__ RowTile &row_tile() {
  __shared__ RowTile tile;
  return tile;
}

bool tuned_exl3_rows() {
  static const bool enabled = [] {
    const char *value = getenv("UKA_EXL3_TUNED_ROWS");
    return !value || atoi(value) != 0;
  }();
  return enabled;
}

// Multi-row variant of project(): every row in an expert's group shares each
// decoded trellis tile, so the weights are fetched and decoded once per block
// instead of once per token row. Each row accumulates in exactly the
// single-row order, keeping results bitwise identical to project(). The emit
// callback runs on wave 0 once per row with that row's raw 128-output
// partial, before the output Hadamard/svh (callers apply it, both linear).
template <int BitsX2, Exl3Codebook CB, int MaxRows, bool Rotated = false,
          bool Streaming = UKA_EXL3_NT_STREAMING, bool Tuned = false, bool FullRows = false,
          bool RuntimeCb = false, class Rows, class Emit>
__device__ void project_rows(Exl3Matrix w, Rows x, int m, int k0,
                             int k1, Emit emit, int tile_index = -1) {
  constexpr int waves = 32, chunk = waves * 128 / MaxRows;
  if constexpr (FullRows)
    m = MaxRows;
  half *input = row_tile().input;
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = (tile_index < 0 ? int(blockIdx.x) : tile_index) * 128;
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
          input[p * chunk + c + i] = x[p][base + c + i];
      } else {
        float4 v;
        for (int i = 0; i < 4; ++i)
          v[i] = float(x[p][base + c + i]) *
                 float(static_cast<const half *>(w.suh)[base + c + i]);
        v = rotate128(v, lane);
        for (int i = 0; i < 4; ++i)
          input[p * chunk + c + i] = v[i];
      }
    }
    __syncthreads();
    // Same 16x16 tile decomposition as project(): each wave owns a disjoint
    // K residue class (wave/8) and a 16-output tile (wave%8).
    int k = (wave / 8) * 16;
    // Down projections and full eight-row tiles have short K chunks.
    // Four in-flight tiles leave registers for the independent row sums.
    constexpr bool short_pipe = Rotated || (Tuned && FullRows && MaxRows == 8);
    ProjectCodes<BitsX2, Streaming, false, (short_pipe || BitsX2 <= 8 ? 4 : 6)>
        decoder(w, base, n, wave, lane, limit, k);
    for (; k < limit; k += 64) {
      auto codes = decoder.codes(lane);
      // Both output halves consume the same activation pair. Load it once
      // per row, keeping the two fdot2 updates in their original K order.
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int j = r * 2;
        const half2 lo = RuntimeCb
            ? decode_pair_runtime(codes.state(j), codes.state(j + 1), w.cb)
            : decode_pair<CB, Tuned>(codes.state(j), codes.state(j + 1));
        const half2 hi = RuntimeCb
            ? decode_pair_runtime(codes.state(j + 4), codes.state(j + 5), w.cb)
            : decode_pair<CB, Tuned>(codes.state(j + 4), codes.state(j + 5));
#pragma unroll
        for (int p = 0; p < MaxRows; ++p) {
          if (p >= m)
            break;
          const half2 values = *reinterpret_cast<const half2 *>(
              &input[p * chunk + k + 2 * (lane % 4) + 8 * r]);
          acc[p][0] = __builtin_amdgcn_fdot2(lo, values, acc[p][0], false);
          acc[p][1] = __builtin_amdgcn_fdot2(hi, values, acc[p][1], false);
        }
      }
      decoder.advance(k, limit);
    }
    __syncthreads();
  }
  // Reuse the input LDS after the final K barrier. Up to four rows can
  // publish their wave sums before a single cross-wave barrier.
  constexpr int batch = MaxRows < 4 ? MaxRows : 4;
  for (int first = 0; first < m; first += batch) {
#pragma unroll
    for (int r = 0; r < batch; ++r) {
      if (first + r < m) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          float v = acc[MaxRows <= 4 ? r : first + r][side];
          v += __shfl_xor(v, 1, 32);
          v += __shfl_xor(v, 2, 32);
          if (lane % 4 == 0)
            row_tile().partial[r][wave][lane / 4 + side * 8] = v;
        }
      }
    }
    __syncthreads();
    if (wave == 0) {
      for (int r = 0; r < batch && first + r < m; ++r) {
        float4 v{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int out = lane * 4 + i;
#pragma unroll
          for (int split = 0; split < waves / 8; ++split)
            v[i] += row_tile().partial[r][split * 8 + out / 16][out % 16];
        }
        emit(first + r, v);
      }
    }
    __syncthreads();
  }
}

struct RoutedRows {
  const half *base;
  const int *tokens;
  int stride;
  __device__ const half *operator[](int p) const {
    return base + size_t(tokens ? tokens[p] : p) * stride;
  }
};

template <int MaxRows, bool Rotated, bool Tuned, bool LowRatesOnly, bool MixedCb, class Emit>
__device__ void expert_project_rows(Exl3Matrix w, RoutedRows x, int m,
                                    int k0, int k1, Emit emit) {
  auto run = [&]<int Bits, int Rows, bool RuntimeCb = false>(
                 RoutedRows xr, int mm, auto em) {
    project_rows<Bits, Exl3Codebook::MUL1, Rows, Rotated, UKA_EXL3_NT_STREAMING, Tuned,
                 Tuned && Rows <= 2, RuntimeCb>(
        w, xr, Rows == 1 ? 1 : mm, k0, k1, em);
  };
  auto dispatch = [&]<int Bits, bool RuntimeCb = false>() {
    if (m == 1) return run.template operator()<Bits, 1, RuntimeCb>(x, m, emit);
    if constexpr (Tuned) {
      if (m == 2) return run.template operator()<Bits, 2, RuntimeCb>(x, m, emit);
    }
    if (MaxRows == 4 || m <= 4) return run.template operator()<Bits, 4, RuntimeCb>(x, m, emit);
    if (MaxRows == 8 || m <= 8) return run.template operator()<Bits, 8, RuntimeCb>(x, m, emit);
    // m > 8: process row batches of <=8 — each row keeps the identical
    // per-row K traversal and accumulation order as the single-pass kernel,
    // so results are bitwise identical while register pressure stays at the
    // Rows=8 level (the Rows=16/32 accumulators spilled to scratch).
    for (int base_r = 0; base_r < m; base_r += 8) {
      const int bm = min(8, m - base_r);
      RoutedRows xr{x.base + (x.tokens ? 0 : size_t(base_r) * x.stride),
                    x.tokens ? x.tokens + base_r : nullptr, x.stride};
      auto em = [&](int i, float4 v) { emit(base_r + i, v); };
      run.template operator()<Bits, 8, RuntimeCb>(xr, bm, em);
    }
  };
  if constexpr (MixedCb) {
    dispatch.template operator()<0, true>();
  } else if constexpr (LowRatesOnly) {
    if (w.half_k) dispatch.template operator()<5>();
    else dispatch.template operator()<4>();
  } else {
    if (w.bits_x2() == 4) dispatch.template operator()<4>();
    else if (w.bits_x2() == 5) dispatch.template operator()<5>();
#if defined(__gfx1151__)
    else if (w.bits_x2() == 8) dispatch.template operator()<8>();
#endif
    else dispatch.template operator()<0>();
  }
}


// Persistent-only row projection. This is a separate instantiation path so
// the fixed-grid kernels keep their original code generation; unlike
// project_rows(), the output tile index is supplied by the work-stealing
// scheduler and the decode pipeline depth is fixed to one to satisfy the
// R9700 VGPR<=64 resource gate.
template <int BitsX2, Exl3Codebook CB, int MaxRows, bool Rotated = false,
          bool Streaming = UKA_EXL3_NT_STREAMING, bool Tuned = false, bool FullRows = false,
          bool RuntimeCb = false, class Rows, class Emit>
__device__ void project_rows_persistent(Exl3Matrix w, Rows x, int m, int k0,
                                        int k1, Emit emit, int nblk) {
  constexpr int waves = 32, chunk = waves * 128 / MaxRows;
  if constexpr (FullRows)
    m = MaxRows;
  half *input = row_tile().input;
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  int n = nblk * 128;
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
          input[p * chunk + c + i] = x[p][base + c + i];
      } else {
        float4 v;
        for (int i = 0; i < 4; ++i)
          v[i] = float(x[p][base + c + i]) *
                 float(static_cast<const half *>(w.suh)[base + c + i]);
        v = rotate128(v, lane);
        for (int i = 0; i < 4; ++i)
          input[p * chunk + c + i] = v[i];
      }
    }
    __syncthreads();
    // Same 16x16 tile decomposition as project(): each wave owns a disjoint
    // K residue class (wave/8) and a 16-output tile (wave%8).
    int k = (wave / 8) * 16;
    ProjectCodes<BitsX2, Streaming, false, 1>
        decoder(w, base, n, wave, lane, limit, k);
    for (; k < limit; k += 64) {
      auto codes = decoder.codes(lane);
      // Both output halves consume the same activation pair. Load it once
      // per row, keeping the two fdot2 updates in their original K order.
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int j = r * 2;
        const half2 lo = decode_pair<CB, Tuned>(codes.state(j), codes.state(j + 1));
        const half2 hi = decode_pair<CB, Tuned>(codes.state(j + 4), codes.state(j + 5));
#pragma unroll
        for (int p = 0; p < MaxRows; ++p) {
          if (p >= m)
            break;
          const half2 values = *reinterpret_cast<const half2 *>(
              &input[p * chunk + k + 2 * (lane % 4) + 8 * r]);
          acc[p][0] = __builtin_amdgcn_fdot2(lo, values, acc[p][0], false);
          acc[p][1] = __builtin_amdgcn_fdot2(hi, values, acc[p][1], false);
        }
      }
      decoder.advance(k, limit);
    }
    __syncthreads();
  }
  // Reuse the input LDS after the final K barrier. Up to four rows can
  // publish their wave sums before a single cross-wave barrier.
  constexpr int batch = MaxRows < 4 ? MaxRows : 4;
  for (int first = 0; first < m; first += batch) {
#pragma unroll
    for (int r = 0; r < batch; ++r) {
      if (first + r < m) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          float v = acc[MaxRows <= 4 ? r : first + r][side];
          v += __shfl_xor(v, 1, 32);
          v += __shfl_xor(v, 2, 32);
          if (lane % 4 == 0)
            row_tile().partial[r][wave][lane / 4 + side * 8] = v;
        }
      }
    }
    __syncthreads();
    if (wave == 0) {
      for (int r = 0; r < batch && first + r < m; ++r) {
        float4 v{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int out = lane * 4 + i;
#pragma unroll
          for (int split = 0; split < waves / 8; ++split)
            v[i] += row_tile().partial[r][split * 8 + out / 16][out % 16];
        }
        emit(first + r, v);
      }
    }
    __syncthreads();
  }
}

// Persistent rows are deliberately capped at two per decode. The compile-time
// bitrate removes the dynamic-rate worst-case register allocation, while the
// row chunking preserves each row's original K traversal and accumulation.
template <int MaxRows, bool Rotated, bool Tuned, int PersistentRate, class Emit>
__device__ void expert_project_rows_persistent(Exl3Matrix w, RoutedRows x, int m,
                                               int k0, int k1, Emit emit, int nblk) {
  static_assert(MaxRows == 2);
  constexpr int batch_rows = PersistentRate >= 10 ? 1 : 2;
  auto run = [&]<int Rows>(RoutedRows xr, int mm, auto em) {
    project_rows_persistent<PersistentRate, Exl3Codebook::MUL1, Rows, Rotated,
                            UKA_EXL3_NT_STREAMING, Tuned, Tuned && Rows <= 2>(
        w, xr, Rows == 1 ? 1 : mm, k0, k1, em, nblk);
  };
  if (m == 1) return run.template operator()<1>(x, m, emit);
  if constexpr (Tuned && batch_rows == 2) {
    if (m == 2) return run.template operator()<2>(x, m, emit);
  }
  for (int base_r = 0; base_r < m; base_r += batch_rows) {
    const int bm = min(batch_rows, m - base_r);
    RoutedRows xr{x.base + (x.tokens ? 0 : size_t(base_r) * x.stride),
                  x.tokens ? x.tokens + base_r : nullptr, x.stride};
    auto em = [&](int i, float4 v) { emit(base_r + i, v); };
    if (bm == 1) run.template operator()<1>(xr, bm, em);
    else run.template operator()<2>(xr, bm, em);
  }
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

// ban penalty first, then one repeat-penalty step per histogram occurrence —
// identical order to apply_logit_bias_kernel / argmax_f32_kernel.
__device__ __forceinline__ float
lmh_penalize(float v, int idx, const uint8_t *__restrict__ ban_mask,
             float ban_penalty, const uint32_t *__restrict__ tok_hist,
             float repeat_penalty) {
  if (ban_mask && ban_mask[idx])
    v += ban_penalty;
  if (tok_hist) {
    for (uint32_t c = tok_hist[idx]; c; --c)
      v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
  }
  return v;
}

// Fused LM-head + exact argmax epilogue for the unsplit (z == 1) fused<> path:
// identical project()+rotate+svh math, but instead of storing 128 logits the
// block emits a single (value, index) partial with the argmax_f32_kernel
// tie-break (greater wins, lowest index on exact ties).
__device__ void emit_argmax(Exl3Matrix w, float4 v, int row,
                             const uint8_t *__restrict__ ban_mask,
                             float ban_penalty,
                             const uint32_t *__restrict__ tok_hist,
                             float repeat_penalty,
                             kernels::LmhPart *__restrict__ part) {
  const int lane = threadIdx.x % 32;
  v = rotate128(v, lane);
  const int col = blockIdx.x * 128 + int(lane) * 4;
  float best = __int_as_float(0xFF800000); // -inf
  int32_t bi = 0x7FFFFFFF;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float val = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
    val = lmh_penalize(val, col + i, ban_mask, ban_penalty, tok_hist,
                       repeat_penalty);
    if (val > best || (val == best && col + i < bi)) {
      best = val;
      bi = col + i;
    }
  }
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    float ov = __shfl_xor(best, mask, 32);
    int32_t oi = __shfl_xor(bi, mask, 32);
    if (ov > best || (ov == best && oi < bi)) {
      best = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    part[size_t(row) * gridDim.x + blockIdx.x].v = best;
    part[size_t(row) * gridDim.x + blockIdx.x].i = bi;
  }
}

// A block produces one 128-output tile for up to Rows independent tokens.
// Keep the four original K residues in their original order. Each wave
// computes 32 / Waves of them, then each row has a separate wave for the
// reduction and output Hadamard.
template <int Waves, int Rows, int Depth, bool Rotated>
__device__ __forceinline__ float4 verify_tile(Exl3Matrix w, const half *x,
                                               int k0, int k1, int n, int live) {
  constexpr int repeats = 32 / Waves;
  constexpr int step = Waves * 2;
  constexpr int chunk = Rows == 16 ? 256 : Rotated ? 1280 : (Rows == 8 ? 512 : 1024);
  constexpr int kept = Waves == 8 ? 1 : 4;
  static_assert(Waves == 8 || Waves == 16 || Waves == 32);
  static_assert(Rows <= Waves);
  static_assert(!Rotated || 2560 % chunk == 0);
  __shared__ union alignas(8) {
    half input[Rows][chunk];
    float sums[Rows][kept][128];
  } tile;

  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  // Fully unrolling the K loops spills at 16 rows on both architectures.
  float accum[repeats][2][Rows]{};
#pragma unroll 1
  for (int base = k0; base < k1; base += chunk) {
    const int limit = Rotated ? chunk : min(chunk, k1 - base);
    for (int i = threadIdx.x * 4; i < Rows * chunk; i += Waves * 128) {
      const int p = i / chunk, col = i % chunk;
      if constexpr (Rotated) {
        using half4 = half __attribute__((ext_vector_type(4)));
        half4 val{};
        if (p < live)
          val = *reinterpret_cast<const half4 *>(x + p * 2560 + base + col);
        *reinterpret_cast<half4 *>(&tile.input[p][col]) = val;
      } else if (col < limit) {
        float4 a{};
        if (p < live) {
          const auto *src = x + size_t(p) * w.cols + base + col;
          const auto *s = static_cast<const half *>(w.suh) + base + col;
#pragma unroll
          for (int r = 0; r < 4; ++r) a[r] = float(src[r]) * float(s[r]);
          a = rotate128(a, lane);
#pragma unroll
          for (int r = 0; r < 4; ++r) tile.input[p][col + r] = a[r];
        } else {
#pragma unroll
          for (int r = 0; r < 4; ++r) tile.input[p][col + r] = 0;
        }
      }
    }
    __syncthreads();
    const int offset = (wave / 8) * 16;
    ProjectCodes<12, UKA_EXL3_NT_STREAMING, false, Depth, step>
        decoder(w, base, n, wave, lane, limit, offset);
#pragma unroll 1
    for (int start = offset; start < limit; start += 64) {
#pragma unroll
      for (int i = 0; i < repeats; ++i) {
        const int k = start + i * step;
        auto codes = decoder.codes(lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int j = r * 2;
          const half2 lo = decode_pair<Exl3Codebook::MUL1, true>(codes.state(j), codes.state(j + 1));
          const half2 hi = decode_pair<Exl3Codebook::MUL1, true>(codes.state(j + 4), codes.state(j + 5));
#pragma unroll
          for (int p = 0; p < Rows; ++p) {
            const auto v = *reinterpret_cast<const half2 *>(
                &tile.input[p][k + 2 * (lane % 4) + 8 * r]);
            accum[i][0][p] = __builtin_amdgcn_fdot2(lo, v, accum[i][0][p], false);
            accum[i][1][p] = __builtin_amdgcn_fdot2(hi, v, accum[i][1][p], false);
          }
        }
        decoder.advance(k, limit);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int p = 0; p < Rows; ++p) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int col = (wave % 8) * 16 + lane / 4 + side * 8;
      float partial = 0.f;
#pragma unroll
      for (int i = 0; i < repeats; ++i) {
        float v = accum[i][side][p];
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        if constexpr (Waves == 8) {
          partial += v;
        } else if (lane % 4 == 0) {
          tile.sums[p][wave / 8 + i * (Waves / 8)][col] = v;
        }
      }
      if constexpr (Waves == 8)
        if (lane % 4 == 0) tile.sums[p][0][col] = partial;
    }
  }
  __syncthreads();

  float4 v{};
  if (wave < live) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int r = 0; r < kept; ++r)
        v[i] += tile.sums[wave][r][lane * 4 + i];
    }
  }
  return v;
}

template <int Waves, int Rows, int Depth, bool Pair>
__global__ void verify_tiles(Exl3Matrix w0, Exl3Matrix w1, const half *x,
                             float *part0, float *part1, int kslice0,
                             int kslice1, int z0, int z1, int m) {
  const bool second = Pair && int(blockIdx.x) >= w0.rows / 128;
  if (int(blockIdx.z) >= (second ? z1 : z0)) return;
  const Exl3Matrix w = second ? w1 : w0;
  const int n = int(blockIdx.x) * 128 - (second ? w0.rows : 0);
  const int slice = second ? kslice1 : kslice0;
  const int k0 = blockIdx.z * slice;
  const int k1 = min(w.cols, k0 + slice);
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  float4 v = verify_tile<Waves, Rows, Depth, false>(w, x, k0, k1, n, m);
  if (wave < m) {
    v = rotate128(v, lane);
    const int col = n + lane * 4;
    auto *dst = (second ? part1 : part0) +
                (size_t(blockIdx.z) * m + wave) * w.rows + col;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
  }
}

// Rotate the input once for all vocabulary tiles. A block shares each
// decoded 6-bit tile across up to 16 tokens.
// Each live row gets a separate wave for the final Hadamard and argmax.
template <int Rows>
constexpr int verify_head_waves = Rows == 8 ? 32 : 16;

template <int Rows>
__global__ void verify_head(Exl3Matrix w, const half *rotated,
                            const uint8_t *ban_mask, float ban_penalty,
                            const uint32_t *tok_hist, float repeat_penalty,
                            kernels::LmhPart *part, int m) {
  static_assert(Rows == 4 || Rows == 8 || Rows == 16);
  constexpr int waves = verify_head_waves<Rows>;
  constexpr int depth = Rows == 16 ? 8 : 4;
  const int n = int(blockIdx.x) * 128;
  const int wave = threadIdx.x / 32;
  float4 v = verify_tile<waves, Rows, depth, true>(w, rotated, 0, 2560, n, m);
  if (wave < m) {
    emit_argmax(w, v, wave, ban_mask, ban_penalty, tok_hist, repeat_penalty, part);
  }
}

template <int Bits, Exl3Codebook CB, int Rows>
__global__ void fused_argmax(Exl3Matrix w, const half *x,
                             const uint8_t *ban_mask, float ban_penalty,
                             const uint32_t *tok_hist, float repeat_penalty,
                             kernels::LmhPart *part, int m) {
  int row = blockIdx.y * Rows;
  x += size_t(row) * w.cols;
  if constexpr (Rows == 1) {
    float4 v = project<Bits, CB>(w, x, 0, w.cols);
    if (threadIdx.x < 32)
      emit_argmax(w, v, row, ban_mask, ban_penalty, tok_hist, repeat_penalty, part);
  } else {
    project_rows<Bits, CB, Rows>(w, RoutedRows{x, nullptr, w.cols},
        min(Rows, m - row), 0, w.cols, [&](int p, float4 v) {
          emit_argmax(w, v, row + p, ban_mask, ban_penalty, tok_hist, repeat_penalty, part);
        });
  }
}

template <int BitsX2, Exl3Codebook CB, bool Split = false>
__global__ void fused(Exl3Matrix w, const half *x, float *y, int kslice = 0) {
  int k0 = 0, k1 = w.cols;
  if constexpr (Split) {
    k0 = blockIdx.z * kslice;
    k1 = min(w.cols, k0 + kslice);
  }
  float4 v = project<BitsX2, CB, false, UKA_EXL3_NT_STREAMING>(
      w, x + size_t(blockIdx.y) * w.cols, k0, k1);
  emit<Split>(v, w.svh, blockIdx.x * 128 + threadIdx.x * 4,
              y + size_t(blockIdx.y) * w.rows, 1.f);
}

// Unsplit test projection using only the repacked tile ordinal and stride.
// Production dispatch uses the checkpoint layout.
template <int BitsX2, Exl3Codebook CB>
__global__ void fused_wave32_repack_probe(Exl3Matrix w, const half *x,
                                         float *y, int kslice) {
  float4 v = project<BitsX2, CB, false, UKA_EXL3_NT_STREAMING, true>(
      w, x + size_t(blockIdx.y) * w.cols, 0, w.cols);
  emit<false>(v, w.svh, blockIdx.x * 128 + threadIdx.x * 4,
              y + size_t(blockIdx.y) * w.rows, 1.f);
}

// Deterministic split path: each (row-tile, token, split) block stores its
// rotated+svh partial to part[(split*m + tok)*rows + col] and fused_reduce
// sums the splits in a fixed order, so repeated launches are bitwise
// identical (unlike atomicAdd accumulation).
template <int Bits, int Rows, bool Tuned, bool FullRows>
__global__ void fused_part_rows(Exl3Matrix w, const half *x, float *part,
                                int kslice, int m) {
  int row = blockIdx.y * Rows;
  int k0 = blockIdx.z * kslice;
  RoutedRows input{x + size_t(row) * w.cols, nullptr, w.cols};
  project_rows<Bits, Exl3Codebook::MUL1, Rows, false, UKA_EXL3_NT_STREAMING, Tuned, FullRows>(
      w, input, min(Rows, m - row), k0, min(w.cols, k0 + kslice),
      [&](int p, float4 v) {
        emit<false>(v, w.svh, blockIdx.x * 128 + threadIdx.x * 4,
                    part + (size_t(blockIdx.z) * m + row + p) * w.rows, 1.f);
      });
}

// Multi-row counterpart of fused_part_pair: each half of the flattened X
// grid selects one projection, while row tiling shares every decoded trellis
// tile exactly as the separate fused_part_rows launches do.
template <int Bits, int Rows, bool Tuned, bool FullRows>
__global__ void fused_part_rows_pair(Exl3Matrix w0, Exl3Matrix w1, const half *x,
                                     float *part0, float *part1, int kslice0,
                                     int kslice1, int z0, int z1, int m) {
  int hx = w0.rows / 128;
  bool second = int(blockIdx.x) >= hx;
  Exl3Matrix w = second ? w1 : w0;
  float *part = second ? part1 : part0;
  const int zcount = second ? z1 : z0;
  if (int(blockIdx.z) >= zcount)
    return;
  const int kslice = second ? kslice1 : kslice0;
  int bx = second ? blockIdx.x - hx : blockIdx.x;
  int row = blockIdx.y * Rows;
  int k0 = blockIdx.z * kslice;
  RoutedRows input{x + size_t(row) * w.cols, nullptr, w.cols};
  project_rows<Bits, Exl3Codebook::MUL1, Rows, false, UKA_EXL3_NT_STREAMING, Tuned, FullRows>(
      w, input, min(Rows, m - row), k0, min(w.cols, k0 + kslice),
      [&](int p, float4 v) {
        emit<false>(v, w.svh, bx * 128 + threadIdx.x * 4,
                    part + (size_t(blockIdx.z) * m + row + p) * w.rows, 1.f);
      }, bx);
}

template <int BitsX2, Exl3Codebook CB>
__global__ void fused_part(Exl3Matrix w, const half *x, float *part,
                           int kslice, int m) {
  int k0 = blockIdx.z * kslice;
  int k1 = min(w.cols, k0 + kslice);
  float4 v = project<BitsX2, CB, false, UKA_EXL3_NT_STREAMING>(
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
                                float *part0, float *part1, int kslice0,
                                int kslice1, int z0, int z1, int m) {
  int hx = w0.rows / 128;
  bool second = int(blockIdx.x) >= hx;
  Exl3Matrix w = second ? w1 : w0;
  float *part = second ? part1 : part0;
  const int zcount = second ? z1 : z0;
  if (int(blockIdx.z) >= zcount)
    return;
  const int kslice = second ? kslice1 : kslice0;
  int bx = second ? blockIdx.x - hx : blockIdx.x;
  int k0 = blockIdx.z * kslice;
  int k1 = min(w.cols, k0 + kslice);
  float4 v = project<BitsX2, CB, false, UKA_EXL3_NT_STREAMING>(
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
                                  float *y0, float *y1, int splits0,
                                  int splits1, int m, int rows0, int rows1) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int n0 = m * rows0;
  bool second = idx >= n0;
  const float *part = second ? part1 : part0;
  float *y = second ? y1 : y0;
  int rows = second ? rows1 : rows0;
  const int splits = second ? splits1 : splits0;
  int i = second ? idx - n0 : idx;
  if (i >= m * rows)
    return;
  const float *base = part + size_t(i / rows) * rows + i % rows;
  float acc = 0.f;
  for (int s = 0; s < splits; ++s)
    acc += base[size_t(s) * m * rows];
  y[i] = acc;
}

template <bool Rotated, bool LowRatesOnly, bool MixedCb = false,
          Exl3Codebook KernelCb = Exl3Codebook::MUL1>
__device__ __forceinline__ float4 expert_project(Exl3Matrix w, const half *x, int k0, int k1) {
  if constexpr (MixedCb) {
    static_assert(!LowRatesOnly);
    if constexpr (KernelCb == Exl3Codebook::MCG)
      return project<0, Exl3Codebook::MCG, Rotated>(w, x, k0, k1);
    else if constexpr (KernelCb == Exl3Codebook::ThreeInst)
      return project<0, Exl3Codebook::ThreeInst, Rotated>(w, x, k0, k1);
    else if (w.bits_x2() == 4) return project<4, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
  }
  if constexpr (LowRatesOnly) {
    if (w.half_k) return project<5, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
    return project<4, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
  } else {
    if (w.bits_x2() == 4) return project<4, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
    if (w.bits_x2() == 5) return project<5, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
#if defined(__gfx1151__)
    // Use the fixed four-bit trellis loads while retaining the dot and split order.
    if (w.bits_x2() == 8) return project<8, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
#endif
    return project<0, Exl3Codebook::MUL1, Rotated>(w, x, k0, k1);
  }
}

__host__ __device__ int moe_kslice(int cols, int splits) {
  return ((cols + splits - 1) / splits + 127) / 128 * 128;
}

__host__ __device__ int pick_splits(int blocks, int cols, int target = 160);

__device__ __forceinline__ int m1_splits(int blocks, int target, int override_splits) {
  return override_splits ? override_splits : pick_splits(blocks, 4096, target);
}

static __global__ void m1_route(
    const int32_t* ids, const float* weights, int capacity,
    int n_experts, const int32_t* hot_slot, const Exl3Expert* experts,
    Exl3Expert* hot, float* hot_w, int* hot_count,
    Exl3Expert* cold, float* cold_w, int* cold_count, int32_t* routed_ids) {
  const int lane = threadIdx.x;
  const int id = lane < capacity ? ids[lane] : -1;
  const float w = lane < capacity ? weights[lane] : 0.f;
  partition_m1(id, w, capacity, n_experts,
               {hot_slot, experts, hot, hot_w, hot_count, cold, cold_w, cold_count, routed_ids});
}

// Writes raw gate/up dots for one expert FFN tile into a fp32 buffer laid out
// gu[(split*2 + which) * count * ffn + e * ffn + col], one slot per K split so
// no atomics or pre-zeroing are needed. blockIdx.z: even gate, odd up.
template <bool DeviceCount, bool LowRatesOnly, bool MixedCb = false,
          Exl3Codebook KernelCb = Exl3Codebook::MUL1>
__global__ void moe_prep(const Exl3Expert *experts, int count, int ffn,
                         const half *x, float *gu, int splits,
                         const int* active = nullptr, int override_splits = 0) {
  int expert = blockIdx.y;
  int projection = blockIdx.z;
  if constexpr (DeviceCount) {
    const int live = *active;
    if (!live) return;
    splits = m1_splits((ffn / 128) * live * 2, 640, override_splits);
    if (expert >= live * 2 * splits) return;
    projection = expert / live;
    expert %= live;
  }
  auto w = (projection & 1) ? experts[expert].up : experts[expert].gate;
  if constexpr (MixedCb)
    if (w.cb != KernelCb)
      return;
  int k0 = (projection >> 1) * moe_kslice(w.cols, splits);
  if (k0 >= w.cols)
    return;
  float4 v = expert_project<false, LowRatesOnly, MixedCb, KernelCb>(
      w, x, k0, min(w.cols, k0 + moe_kslice(w.cols, splits)));
  if (threadIdx.x < 32) {
    float *dst = gu + (size_t(projection) * count + expert) * ffn +
                 blockIdx.x * 128 + threadIdx.x * 4;
    for (int i = 0; i < 4; ++i)
      dst[i] = v[i];
  }
}

// Applies the output Hadamards, svh scales and silu(gate)*up*suh(down), then
// rotates into the down projection's input domain. One wave per 128-FFN tile.
template <bool DeviceCount = false>
__global__ void moe_swiglu(const Exl3Expert *experts, int count, int ffn,
                           const float *gu, half *scratch, int splits,
                           const int* active = nullptr, int override_splits = 0) {
  const int live_count = DeviceCount ? *active : count;
  int lane = threadIdx.x % 32;
  int tiles = ffn / 128;
  int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (tile >= live_count * tiles)
    return;
  int e = tile / tiles, t = tile % tiles;
  auto &w = experts[e];
  if (DeviceCount) splits = m1_splits(tiles * live_count * 2, 640, override_splits);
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
template <bool LowRatesOnly, bool MixedCb = false,
          Exl3Codebook KernelCb = Exl3Codebook::MUL1>
__global__ void moe_down(const Exl3Expert *experts, int count,
                         const half *scratch, const float *router, float *y,
                         int splits) {
  auto w = experts[blockIdx.y].down;
  if constexpr (MixedCb)
    if (w.cb != KernelCb)
      return;
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  int k0 = blockIdx.z * kslice;
  if (k0 >= w.cols)
    return;
  float4 v = expert_project<true, LowRatesOnly, MixedCb, KernelCb>(w, scratch + size_t(blockIdx.y) * w.cols,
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
template <bool DeviceCount, bool LowRatesOnly, bool MixedCb = false,
          Exl3Codebook KernelCb = Exl3Codebook::MUL1>
__global__ void moe_down_part(const Exl3Expert *experts, int count,
                              const half *scratch, float *part, int splits,
                              int hidden, const int* active = nullptr, int override_splits = 0) {
  int expert = blockIdx.y;
  int split = blockIdx.z;
  if constexpr (DeviceCount) {
    const int live = *active;
    if (!live) return;
    splits = m1_splits((hidden / 128) * live, 160, override_splits);
    if (expert >= live * splits) return;
    split = expert / live;
    expert %= live;
  }
  auto w = experts[expert].down;
  if constexpr (MixedCb)
    if (w.cb != KernelCb)
      return;
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  int k0 = split * kslice;
  int col = blockIdx.x * 128 + threadIdx.x * 4;
  float *dst = part + (size_t(split) * count + expert) * hidden + col;
  if (k0 >= w.cols) {
    if (threadIdx.x < 32)
      for (int i = 0; i < 4; ++i)
        dst[i] = 0.f;
    return;
  }
  float4 v = expert_project<true, LowRatesOnly, MixedCb, KernelCb>(w, scratch + size_t(expert) * w.cols,
                                        k0, min(w.cols, k0 + kslice));
  if (threadIdx.x >= 32)
    return;
  v = rotate128(v, threadIdx.x);
  for (int i = 0; i < 4; ++i)
    dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
}

template <bool DeviceCount = false>
__global__ void moe_down_reduce(const float *part, const float *router,
                                std::conditional_t<DeviceCount, half, float> *y, int count, int splits, int hidden,
                                const int* active = nullptr, int override_splits = 0) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= hidden)
    return;
  const int live_count = DeviceCount ? *active : count;
  if (DeviceCount && live_count) {
    splits = m1_splits((hidden / 128) * live_count, 160, override_splits);
    // The original single-expert, unsplit path uses a plain multiply.
    if (live_count == 1 && splits == 1) {
      y[col] = router[0] * part[col];
      return;
    }
  }
  float acc = 0.f;
  for (int e = 0; e < live_count; ++e) {
    const float w = router[e];
    for (int s = 0; s < splits; ++s)
      acc += w * part[(size_t(s) * count + e) * hidden + col];
  }
  y[col] = acc;
}

// ============================================================================
// Expert-Union Grouped MoE (batched verify). One launch per stage per layer:
// blockIdx.y selects an expert group whose up to 32 token rows share every decoded
// trellis tile, while each pair keeps the per-token kernel's bitwise
// accumulation order (same K-split count => same grouping). gu layout mirrors
// moe_prep: gu[((split*2) + which) * pairs * ffn + pair * ffn + col].
// ============================================================================
template <int MaxRows, bool Tuned, bool LowRatesOnly, bool MixedCb = false>
__global__ void gmoe_prep(const Exl3Expert *experts, const int *off,
                          const int *gsplits, const int *tok, const half *x,
                          float *gu, int pairs, int ffn,
                          const int *device_group_count = nullptr) {
  const int g = blockIdx.y;
  if (device_group_count && g >= *device_group_count)
    return;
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
  RoutedRows xrows{x, tok + p0, w.cols};
  const int which = blockIdx.z & 1;
  expert_project_rows<MaxRows, false, Tuned, LowRatesOnly, MixedCb>(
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
                            const float *gu, half *scratch,
                            const int *device_pair_count = nullptr) {
  int lane = threadIdx.x % 32;
  int tiles = ffn / 128;
  int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int live_pairs = device_pair_count ? *device_pair_count : pairs;
  if (tile >= live_pairs * tiles)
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
template <int MaxRows, bool Tuned, bool LowRatesOnly, bool MixedCb = false>
__global__ void gmoe_down_part(const Exl3Expert *experts, const int *off,
                               const int *gsplits, const half *scratch,
                               float *part, int pairs, int hidden,
                               const int *device_group_count = nullptr) {
  const int g = blockIdx.y;
  if (device_group_count && g >= *device_group_count)
    return;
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
  RoutedRows xrows{scratch + size_t(p0) * w.cols, nullptr, w.cols};
  // The packed decoder helps this short projection on the 8060S.
  // Keep the original grouped down projection on the R9700.
#if defined(__gfx1151__)
  constexpr bool tune_down = Tuned;
#else
  constexpr bool tune_down = false;
#endif
  expert_project_rows<MaxRows, true, tune_down, LowRatesOnly, MixedCb>(w, xrows, m, k0,
                               min(w.cols, k0 + ksl),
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
template <class Out>
__global__ void gmoe_down_reduce(const float *part, const int *tpair,
                                 const float *trw, const int *grp,
                                 const int *gsplits, int T, int k_used,
                                 int pairs, int hidden, Out *y) {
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
  y[size_t(t) * hidden + col] = Out(acc);
}

// Persistent grouped MoE work stealing. Tasks are compacted over the live expert
// groups and their valid split counts, unlike the fixed grid whose y/z extents
// are capacity/max-split sized. Output slots remain exactly the same disjoint
// partials written by the fixed grid; only block scheduling changes.
constexpr int kHotMoePersistentBlocks = 64;
extern __shared__ int gmoe_ws_prefix[];

unsigned *moe_persistent_queue() {
  static unsigned *buf[16];
  int dev;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16)
    return nullptr;
  if (!buf[dev]) {
    if (hipMalloc(&buf[dev], 4 * sizeof(unsigned)) != hipSuccess) {
      buf[dev] = nullptr;
      return nullptr;
    }
    if (hipMemset(buf[dev], 0, 4 * sizeof(unsigned)) != hipSuccess) {
      hipFree(buf[dev]);
      buf[dev] = nullptr;
      return nullptr;
    }
  }
  return buf[dev];
}

bool grouped_moe_persistent_enabled(bool device_groups) {
  static const bool requested = [] {
    return env_flag_default_on(getenv("UKA_HOT_MOE_PERSISTENT"));
  }();
  if (!requested)
    return false;
  int dev;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16)
    return false;
  static bool checked[16], primary[16], native_helper[16];
  if (!checked[dev]) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, dev) != hipSuccess)
      return false;
    primary[dev] = !strncmp(props.gcnArchName, "gfx1201", 7);
    native_helper[dev] = !strncmp(props.gcnArchName, "gfx1151", 7) &&
                         std::strstr(props.name, "native KFD");
    checked[dev] = true;
  }
  // The native helper can consume the device counts and pair map directly.
  return primary[dev] || (native_helper[dev] && device_groups);
}

bool hot_moe_persistent_rate_supported(int rate_x2) {
  return (rate_x2 >= 4 && rate_x2 <= 8) || rate_x2 == 10;
}

__device__ int gmoe_ws_uniform(int v) {
  return __builtin_amdgcn_readfirstlane(v);
}

__device__ void gmoe_ws_finish(unsigned *queue) {
  if (threadIdx.x != 0)
    return;
  const unsigned done = atomicAdd(queue + 1, 1u) + 1;
  if (done == gridDim.x) {
    atomicExch(queue, 0u);
    atomicExch(queue + 1, 0u);
  }
}

__device__ int gmoe_ws_group(const int *prefix, int live, unsigned task) {
  int lo = 0, hi = live - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (gmoe_ws_uniform(prefix[mid]) <= int(task))
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

// The group builder already gives us the group for each live pair.
// Keep the matrix and split width in registers for an entire output tile.
// Grid Y includes capacity padding, but off[live] counts actual pairs.
// Grid Z partitions independent K slices without changing their order in
// the partials buffer. Down still writes zero for declared empty slices.
template <int Rate, bool Down>
__global__ void gmoe_project(const Exl3Expert *experts, const int *off,
                             const int *splits, const int *tokens, const half *x,
                             float *parts, int capacity, int pairs, int rows,
                             const int *group_count, const int *group) {
  const int live = max(0, min(capacity, *group_count));
  const int p = blockIdx.y;
  if (!live || p >= off[live]) return;
  const int g = group[p];
  const int tile = Down ? blockIdx.x : blockIdx.x / 2;
  const int which = Down ? 0 : blockIdx.x % 2;
  const Exl3Matrix w = Down ? experts[g].down
                            : (which ? experts[g].up : experts[g].gate);
  const int token = Down ? p : tokens[p];
  const int width = moe_kslice(w.cols, splits[g]);
  const int count = Down ? splits[g] : (w.cols + width - 1) / width;
  for (int split = blockIdx.z; split < count; split += gridDim.z) {
    const int k0 = split * width;
    float4 v{};
    if (k0 < w.cols) {
      v = project<Rate, Exl3Codebook::MUL1, Down, UKA_EXL3_NT_STREAMING,
                  false, false, Rate == 5 ? 1 : 4, true>(
          w, x + size_t(token) * w.cols, k0, min(w.cols, k0 + width), tile);
    }
    if (threadIdx.x < 32) {
      const int col = tile * 128 + threadIdx.x * 4;
      const int part = Down ? split : split * 2 + which;
      float *dst = parts + (size_t(part) * pairs + p) * rows + col;
      if constexpr (Down) {
        if (k0 < w.cols) {
          v = rotate128(v, threadIdx.x);
          for (int e = 0; e < 4; ++e)
            v[e] *= float(static_cast<const half *>(w.svh)[col + e]);
        }
      }
      for (int e = 0; e < 4; ++e)
        dst[e] = v[e];
    }
  }
}

template <int MaxRows, bool Tuned, int RateX2>
__global__ void gmoe_prep_persistent(const Exl3Expert *experts, const int *off,
                                     const int *gsplits, const int *tok,
                                     const half *x, float *gu, int groups,
                                     int pairs, int ffn,
                                     const int *device_group_count,
                                     unsigned *queue) {
  int live = device_group_count ? *device_group_count : groups;
  live = max(0, min(groups, live));
  const int ntiles = ffn / 128;
  const int per_split = 2 * ntiles;
  if (threadIdx.x == 0) {
    int acc = 0;
    gmoe_ws_prefix[0] = 0;
    for (int g = 0; g < live; ++g) {
      acc += gsplits[g] * per_split;
      gmoe_ws_prefix[g + 1] = acc;
    }
  }
  __syncthreads();
  const int total = live ? gmoe_ws_uniform(gmoe_ws_prefix[live]) : 0;
  __shared__ unsigned task_shared;
  for (;;) {
    if (threadIdx.x == 0)
      task_shared = atomicAdd(queue, 1u);
    __syncthreads();
    const unsigned task = unsigned(gmoe_ws_uniform(int(task_shared)));
    if (int(task) >= total)
      break;
    const int g = gmoe_ws_group(gmoe_ws_prefix, live, task);
    const int local = int(task) - gmoe_ws_prefix[g];
    const int sp = gmoe_ws_uniform(gsplits[g]);
    const int tile = local % ntiles;
    const int rem = local / ntiles;
    const int which = rem & 1;
    const int split = rem >> 1;
    Exl3Matrix w = which ? experts[g].up : experts[g].gate;
    const int ksl = moe_kslice(w.cols, sp);
    const int k0 = split * ksl;
    if (k0 < w.cols) {
      const int p0 = gmoe_ws_uniform(off[g]);
      const int m = gmoe_ws_uniform(off[g + 1]) - p0;
      RoutedRows xrows{x, tok + p0, w.cols};
      expert_project_rows_persistent<MaxRows, false, Tuned, RateX2>(
          w, xrows, m, k0, min(w.cols, k0 + ksl), [&](int i, float4 v) {
            float *dst = gu + (size_t(split) * 2 + which) * pairs * ffn +
                         size_t(p0 + i) * ffn + tile * 128 + threadIdx.x * 4;
            for (int e = 0; e < 4; ++e)
              dst[e] = v[e];
          }, tile);
    }
    __syncthreads();
  }
  gmoe_ws_finish(queue);
}

template <int MaxRows, bool Tuned, int RateX2>
__global__ void gmoe_down_part_persistent(const Exl3Expert *experts,
                                          const int *off, const int *gsplits,
                                          const half *scratch, float *part,
                                          int groups, int pairs, int hidden,
                                          const int *device_group_count,
                                          unsigned *queue) {
  int live = device_group_count ? *device_group_count : groups;
  live = max(0, min(groups, live));
  const int ntiles = hidden / 128;
  if (threadIdx.x == 0) {
    int acc = 0;
    gmoe_ws_prefix[0] = 0;
    for (int g = 0; g < live; ++g) {
      acc += gsplits[g] * ntiles;
      gmoe_ws_prefix[g + 1] = acc;
    }
  }
  __syncthreads();
  const int total = live ? gmoe_ws_uniform(gmoe_ws_prefix[live]) : 0;
  __shared__ unsigned task_shared;
  for (;;) {
    if (threadIdx.x == 0)
      task_shared = atomicAdd(queue, 1u);
    __syncthreads();
    const unsigned task = unsigned(gmoe_ws_uniform(int(task_shared)));
    if (int(task) >= total)
      break;
    const int g = gmoe_ws_group(gmoe_ws_prefix, live, task);
    const int local = int(task) - gmoe_ws_prefix[g];
    const int sp = gmoe_ws_uniform(gsplits[g]);
    const int tile = local % ntiles;
    const int split = local / ntiles;
    Exl3Matrix w = experts[g].down;
    const int ksl = moe_kslice(w.cols, sp);
    const int k0 = split * ksl;
    const int p0 = gmoe_ws_uniform(off[g]);
    const int m = gmoe_ws_uniform(off[g + 1]) - p0;
    if (k0 >= w.cols) {
      const int col = tile * 128 + threadIdx.x * 4;
      float *dst = part + (size_t(split) * pairs + p0) * hidden + col;
      if (threadIdx.x < 32)
        for (int i = 0; i < m; ++i)
          for (int e = 0; e < 4; ++e)
            dst[i * hidden + e] = 0.f;
    } else {
      RoutedRows xrows{scratch + size_t(p0) * w.cols, nullptr, w.cols};
#if defined(__gfx1151__)
      constexpr bool tune_down = Tuned;
#else
      constexpr bool tune_down = false;
#endif
      expert_project_rows_persistent<MaxRows, true, tune_down, RateX2>(
          w, xrows, m, k0, min(w.cols, k0 + ksl), [&](int i, float4 v) {
            const int col = tile * 128 + threadIdx.x * 4;
            float *dst = part + (size_t(split) * pairs + p0) * hidden + col;
            v = rotate128(v, threadIdx.x);
            for (int e = 0; e < 4; ++e)
              dst[i * hidden + e] =
                  v[e] * float(static_cast<const half *>(w.svh)[col + e]);
          }, tile);
    }
    __syncthreads();
  }
  gmoe_ws_finish(queue);
}

__global__ void tree_moe_group_build(
    const int32_t *__restrict__ rids, int T, int k_used, int n_exp,
    const int32_t *__restrict__ hot_slot, const Exl3Expert *__restrict__ experts,
    Exl3TreeMoeSplits splits, int max_pairs,
    Exl3Expert *__restrict__ hot_e, int32_t *__restrict__ hot_off,
    int32_t *__restrict__ hot_tok, int32_t *__restrict__ hot_grp,
    int32_t *__restrict__ hot_sgu, int32_t *__restrict__ hot_sdn,
    int32_t *__restrict__ hot_tpair,
    Exl3Expert *__restrict__ cold_e, int32_t *__restrict__ cold_off,
    int32_t *__restrict__ cold_tok, int32_t *__restrict__ cold_grp,
    int32_t *__restrict__ cold_sgu, int32_t *__restrict__ cold_sdn,
    int32_t *__restrict__ cold_tpair,
    int32_t *__restrict__ flags, int32_t *__restrict__ counts_device,
    int32_t *__restrict__ counts_pinned, int32_t *__restrict__ scratch) {
  int32_t *b_head = scratch;
  int32_t *b_active = b_head + size_t(n_exp) * 32;
  int32_t *b_next = b_active + max_pairs;
  int32_t *b_tok = b_next + max_pairs;
  int32_t *b_jdx = b_tok + max_pairs;
  int32_t *a_len = b_jdx + max_pairs;
  int32_t *a_pair = a_len + max_pairs;
  int32_t *a_group = a_pair + max_pairs;
  __shared__ int sh_nact;

  for (int i = threadIdx.x; i < n_exp * 32; i += blockDim.x) b_head[i] = -1;
  const int npicks = T * k_used;
  for (int i = threadIdx.x; i < npicks; i += blockDim.x) {
    hot_tpair[i] = -1;
    cold_tpair[i] = -1;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int n_act = 0, n_p = 0;
    for (int t = 0; t < T; ++t) {
      int kh = 0, kc = 0;
      for (int j = 0; j < k_used; ++j) {
        const int eid = rids[t * k_used + j];
        if (unsigned(eid) < unsigned(n_exp)) {
          if (hot_slot[eid] >= 0) ++kh;
          else ++kc;
        }
      }
      flags[t] = (kh ? 1 : 0) | (kc ? 2 : 0);

      for (int j = 0; j < k_used; ++j) {
        const int eid = rids[t * k_used + j];
        if (unsigned(eid) >= unsigned(n_exp)) continue;
        const bool hot = hot_slot[eid] >= 0;
        const int cnt = hot ? kh : kc;
        const int key = (eid << 5) | (hot ? 16 : 0) | splits.split_class[cnt];
        if (b_head[key] < 0) b_active[n_act++] = key;
        b_tok[n_p] = t;
        b_jdx[n_p] = j;
        b_next[n_p] = b_head[key];
        b_head[key] = n_p++;
      }
    }

    int hg = 0, hp = 0, cg = 0, cp = 0;
    for (int ai = 0; ai < n_act; ++ai) {
      const int key = b_active[ai];
      int len = 0;
      for (int idx = b_head[key]; idx >= 0; idx = b_next[idx]) ++len;
      const int groups = (len + 31) / 32;
      a_len[ai] = len;
      if ((key >> 4) & 1) {
        a_pair[ai] = hp;
        a_group[ai] = hg;
        hp += len;
        hg += groups;
      } else {
        a_pair[ai] = cp;
        a_group[ai] = cg;
        cp += len;
        cg += groups;
      }
    }
    hot_off[0] = 0;
    cold_off[0] = 0;
    for (int i = 0; i < kExl3TreeMoeCountInts; ++i) {
      counts_device[i] = 0;
      counts_pinned[i] = 0;
    }
    counts_device[kExl3TreeMoeHotGroups] = hg;
    counts_device[kExl3TreeMoeHotPairs] = hp;
    counts_device[kExl3TreeMoeColdGroups] = cg;
    counts_device[kExl3TreeMoeColdPairs] = cp;
    counts_pinned[kExl3TreeMoeHotGroups] = hg;
    counts_pinned[kExl3TreeMoeHotPairs] = hp;
    counts_pinned[kExl3TreeMoeColdGroups] = cg;
    counts_pinned[kExl3TreeMoeColdPairs] = cp;
    sh_nact = n_act;
  }
  __syncthreads();

  for (int ai = threadIdx.x; ai < sh_nact; ai += blockDim.x) {
    const int key = b_active[ai];
    const bool hot = (key >> 4) & 1;
    const int eid = key >> 5;
    const int cnt = key & 15;
    const int sgu = splits.gu[cnt];
    const int sdn = splits.down[cnt];
    Exl3Expert *ge = hot ? hot_e : cold_e;
    int32_t *goff = hot ? hot_off : cold_off;
    int32_t *gtok = hot ? hot_tok : cold_tok;
    int32_t *ggrp = hot ? hot_grp : cold_grp;
    int32_t *gsgu = hot ? hot_sgu : cold_sgu;
    int32_t *gsdn = hot ? hot_sdn : cold_sdn;
    int32_t *tpair = hot ? hot_tpair : cold_tpair;
    int idx = b_head[key];
    int g = a_group[ai];
    int p = a_pair[ai];
    while (idx >= 0) {
      ge[g] = experts[eid];
      gsgu[g] = sgu;
      gsdn[g] = sdn;
      for (int r = 0; r < 32 && idx >= 0; ++r) {
        const int t = b_tok[idx];
        gtok[p] = t;
        ggrp[p] = g;
        tpair[t * k_used + b_jdx[idx]] = p;
        ++p;
        idx = b_next[idx];
      }
      goff[g + 1] = p;
      ++g;
    }
  }
}

constexpr int kTreeFusedGroupMaxT = 16;
constexpr int kTreeFusedGroupMaxK = 10;

__global__ void tree_moe_group_build_fused(
    const int32_t *__restrict__ rids, int T, int k_used, int n_exp,
    const int32_t *__restrict__ hot_slot, const Exl3Expert *__restrict__ experts,
    Exl3TreeMoeSplits splits, int max_pairs,
    Exl3Expert *__restrict__ hot_e, int32_t *__restrict__ hot_off,
    int32_t *__restrict__ hot_tok, int32_t *__restrict__ hot_grp,
    int32_t *__restrict__ hot_sgu, int32_t *__restrict__ hot_sdn,
    int32_t *__restrict__ hot_tpair,
    Exl3Expert *__restrict__ cold_e, int32_t *__restrict__ cold_off,
    int32_t *__restrict__ cold_tok, int32_t *__restrict__ cold_grp,
    int32_t *__restrict__ cold_sgu, int32_t *__restrict__ cold_sdn,
    int32_t *__restrict__ cold_tpair,
    int32_t *__restrict__ flags, int32_t *__restrict__ counts_device,
    int32_t *__restrict__ counts_pinned) {
  // A half-wave owns a token. Keep the route index order even for
  // repeated and invalid experts; only equal split classes may share a tile.
  constexpr int rows = kTreeFusedGroupMaxT;
  constexpr int threads = rows * 16;
  constexpr int buckets = 256;
  static_assert(rows * kTreeFusedGroupMaxK < 256);
  __shared__ unsigned masks[threads / 32][buckets];
  __shared__ int keys[threads];
  __shared__ unsigned ends[threads / 32], offsets[threads];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int token = tid >> 4, j = tid & 15, pick = token * k_used + j;
  const int nw = blockDim.x / 32;
  const bool live = token < T && j < k_used;
  const int eid = live ? rids[pick] : -1;
  const bool valid = unsigned(eid) < unsigned(n_exp);
  const bool hot = valid && hot_slot[eid] >= 0;
  for (int b = lane; b < buckets; b += 32) masks[wave][b] = 0;
  for (int i = tid + T * k_used; i < max_pairs; i += blockDim.x) {
    hot_tpair[i] = -1;
    cold_tpair[i] = -1;
  }

  const unsigned hot_mask = __ballot(hot), cold_mask = __ballot(valid && !hot);
  const int nh = __popc((hot_mask >> (lane & 16)) & 0xffffu);
  const int nc = __popc((cold_mask >> (lane & 16)) & 0xffffu);
  if (live && j == 0) flags[token] = int(nh != 0) + 2 * int(nc != 0);
  const int cls = splits.split_class[hot ? nh : nc];
  const int key = valid ? (eid << 5) | (hot ? 16 : 0) | cls : -1;
  const int bucket = eid & (buckets - 1);
  __syncthreads();
  keys[tid] = key;
  if (valid) atomicOr(&masks[wave][bucket], 1u << lane);
  __syncthreads();

  // A mask narrows the candidates. Always check the complete key. Rank
  // from the end to reproduce the linked-list order of the serial builder.
  int first = tid, rank = 0;
  if (valid) {
    for (int w = 0; w < nw; ++w) {
      unsigned candidates = masks[w][bucket];
      while (candidates) {
        const int i = w * 32 + __builtin_ctz(candidates);
        if (keys[i] == key) {
          if (i < first) first = i;
          if (i > tid) ++rank;
        }
        candidates &= candidates - 1;
      }
    }
  }

  // Four independent byte counters (groups, pairs for each device).
  // Each is bounded by the number of picks, so additions cannot carry.
  const bool leader = valid && tid == first;
  const int len = rank + 1, groups = (len + 31) / 32;
  const int shift = hot ? 0 : 16;
  const unsigned contribution = leader ? unsigned(groups + (len << 8)) << shift : 0;
  unsigned sum = contribution;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const unsigned before = __shfl_up(sum, d, 32);
    if (lane >= d) sum += before;
  }
  if (lane == 31) ends[wave] = sum;
  __syncthreads();
  unsigned total = 0, before = 0;
  for (int w = 0; w < nw; ++w) {
    if (w < wave) before += ends[w];
    total += ends[w];
  }
  if (tid == 0) hot_off[0] = cold_off[0] = 0;
  if (tid < kExl3TreeMoeCountInts) {
    const int value = tid < 4 ? (total >> (tid * 8)) & 255 : 0;
    counts_device[tid] = counts_pinned[tid] = value;
  }
  const unsigned start = (before + sum - contribution) >> shift;
  if (leader) offsets[tid] = start;
  __syncthreads();

  if (live) {
    const unsigned off = valid ? offsets[first] : 0;
    const int p = ((off >> 8) & 255) + rank;
    const int g = (off & 255) + rank / 32;
    hot_tpair[pick] = hot ? p : -1;
    cold_tpair[pick] = valid && !hot ? p : -1;
    if (valid) {
      (hot ? hot_tok : cold_tok)[p] = token;
      (hot ? hot_grp : cold_grp)[p] = g;
    }
  }
  if (leader) {
    const int gid = start & 255, pair = (start >> 8) & 255;
    for (int q = 0; q < groups; ++q) {
      const int g = gid + q;
      (hot ? hot_e : cold_e)[g] = experts[eid];
      (hot ? hot_sgu : cold_sgu)[g] = splits.gu[cls];
      (hot ? hot_sdn : cold_sdn)[g] = splits.down[cls];
      (hot ? hot_off : cold_off)[g + 1] = pair + ((q + 1) * 32 < len ? (q + 1) * 32 : len);
    }
  }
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
  default:
    f.template operator()<0>();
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
__host__ __device__ int pick_splits(int blocks, int cols, int target) {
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
  int splits0 = s0, splits1 = s1;
  if (const char *e = getenv("UKA_SPLITS"))
    splits0 = splits1 = atoi(e) < 1 ? 1 : atoi(e);
  const int kslice0 = ((w0.cols + splits0 - 1) / splits0 + 127) / 128 * 128;
  const int kslice1 = ((w1.cols + splits1 - 1) / splits1 + 127) / 128 * 128;
  const unsigned z0 = (w0.cols + kslice0 - 1) / kslice0;
  const unsigned z1 = (w1.cols + kslice1 - 1) / kslice1;
  if (z0 < 2 || z1 < 2)
    return hipErrorInvalidValue; // unsplittable: caller runs two fused<>
  float *buf = moe_buffer(size_t(z0) * m * w0.rows + size_t(z1) * m * w1.rows);
  if (!buf)
    return hipErrorMemoryAllocation;
  float *part0 = buf;
  float *part1 = buf + size_t(z0) * m * w0.rows;
  const unsigned z = std::max(z0, z1);
  dispatch_rate(w0.bits_x2(), [&]<int Rate>() {
    if constexpr (CB == Exl3Codebook::MUL1) {
      if (m >= 2) {
        auto launch_rows = [&]<bool Tuned, int Rows, bool FullRows = false>() {
          fused_part_rows_pair<Rate, Rows, Tuned, FullRows>
              <<<dim3(w0.rows / 128 + w1.rows / 128, (m + Rows - 1) / Rows, z), 1024, 0, s>>>(
                  w0, w1, x, part0, part1, kslice0, kslice1, int(z0), int(z1), m);
        };
        if (tuned_exl3_rows()) {
          if (m == 2) launch_rows.template operator()<true, 2, true>();
          else if (m == 4) launch_rows.template operator()<true, 4, true>();
          else if (m == 3) launch_rows.template operator()<true, 4>();
          else if (m % 8 == 0) launch_rows.template operator()<true, 8, true>();
          else launch_rows.template operator()<true, 8>();
        } else {
          if (m <= 4) launch_rows.template operator()<false, 4>();
          else launch_rows.template operator()<false, 8>();
        }
        return;
      }
    }
    fused_part_pair<Rate, CB>
        <<<dim3(w0.rows / 128 + w1.rows / 128, m, z), kProjectThreads, 0, s>>>(
            w0, w1, x, part0, part1, kslice0, kslice1, int(z0), int(z1), m);
  });
  int n = m * (w0.rows + w1.rows);
  fused_reduce_pair<<<(unsigned(n) + 255) / 256, 256, 0, s>>>(
      part0, part1, y0, y1, int(z0), int(z1), m, w0.rows, w1.rows);
  return hipGetLastError();
}

template <Exl3Codebook CB>
void launch_fused(Exl3Matrix w, const half *x, float *y, int m, hipStream_t s,
                  int force_splits = 0) {
  // Split count is fixed as if m==1 so a batched call produces bitwise the
  // same per-token results as m=1 decode calls (verify relies on this).
  int splits = force_splits > 0 ? force_splits : pick_splits(w.rows / 128, w.cols);
  if (const char *e = getenv("UKA_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  unsigned z = (w.cols + kslice - 1) / kslice;
  if (z > 1) {
    if (float *part = moe_buffer(size_t(z) * m * w.rows)) {
      dispatch_rate(w.bits_x2(), [&]<int Rate>() {
        if constexpr (CB == Exl3Codebook::MUL1) {
          if (m >= 2) {
            auto launch = [&]<bool Tuned, int Rows, bool FullRows = false>() {
              fused_part_rows<Rate, Rows, Tuned, FullRows>
                  <<<dim3(w.rows / 128, (m + Rows - 1) / Rows, z), 1024, 0, s>>>(
                      w, x, part, kslice, m);
            };
            if (tuned_exl3_rows()) {
              if (m == 2) launch.template operator()<true, 2, true>();
              else if (m == 4) launch.template operator()<true, 4, true>();
              else if (m == 3) launch.template operator()<true, 4>();
              else if (m % 8 == 0) launch.template operator()<true, 8, true>();
              else launch.template operator()<true, 8>();
            } else {
              if (m <= 4) launch.template operator()<false, 4>();
              else launch.template operator()<false, 8>();
            }
            return;
          }
        }
        fused_part<Rate, CB><<<dim3(w.rows / 128, m, z), kProjectThreads, 0, s>>>(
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
      fused<Rate, CB, true><<<dim3(w.rows / 128, m, z), kProjectThreads, 0, s>>>(w, x, y,
                                                                     kslice);
    else
      fused<Rate, CB><<<dim3(w.rows / 128, m), kProjectThreads, 0, s>>>(w, x, y, 0);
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
    if (const char *fe = getenv("UKA_ALLOC_FILL"); fe && atoi(fe) >= 0) {
      const char *t255 = getenv("UKA_ALLOC_FILL255");
      hipMemset(buf[dev], t255 && strstr("moe_buf", t255) ? 255 : atoi(fe),
                floats * sizeof(float));
      hipDeviceSynchronize();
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
    if (const char *fe = getenv("UKA_ALLOC_FILL"); fe && atoi(fe) >= 0) {
      const char *t255 = getenv("UKA_ALLOC_FILL255");
      hipMemset(buf[dev], t255 && strstr("moe_buf2", t255) ? 255 : atoi(fe),
                floats * sizeof(float));
      hipDeviceSynchronize();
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


#if defined(__gfx1201__)
// Reuse the per-lane trellis windows from GEMV. The LUT uses the same
// binary16 FMA and power-of-two scaling. A pair fits in one LDS store.
template <int Rate, int Stride>
__device__ __forceinline__ void fp8_tile(const uint32_t *tile, int lane,
                                         uint8_t (&dst)[16][Stride]) {
  static_assert(Rate == 4 || Rate == 5 || Rate == 12);
  using Pipe = KPipe<Rate, UKA_EXL3_NT_STREAMING, 1>;
  Pipe p;
  p.init_lane(lane);
  p.fetch(tile, p.ring[0]);
  WinCodes<Rate, Pipe> codes{p.ring[0], lane, p.shift, 0, 0, {}, {}, &p};
  codes.init();
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    float a = float(mul1(codes.state(j))) * weight_scale;
    float b = float(mul1(codes.state(j + 1))) * weight_scale;
    uint16_t pair = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    __builtin_memcpy(
        &dst[lane / 4 + (j / 4) * 8][lane % 4 * 2 + (j % 4 / 2) * 8], &pair, 2);
  }
}
#endif

// Each wave owns a disjoint K slice and reuses its decoded tile for all
// 16-row WMMA fragments. Reduce the slices after the last matrix operation.
template <int Groups, int BitsX2, Exl3Codebook CB, bool WaveLocal = false>
__global__ void tiled_gemm(Exl3Matrix w, const half *x, float *y, int m) {
#if defined(__gfx1201__) || defined(__gfx1151__)
#if defined(__gfx1201__)
  constexpr bool fp8 = CB == Exl3Codebook::MUL1 && BitsX2 != 0;
#else
  constexpr bool fp8 = false;
#endif
  int first_row = blockIdx.y * Groups * 16;
  constexpr int waves = 8;
  constexpr int stride = Groups == 8 && fp8 ? 24 : 16;
  __shared__ union {
    std::conditional_t<fp8, uint8_t, half> tile[waves][16][stride];
    float partial[waves][256];
  } lds;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int col = lane % 16, base = lane / 16 * (16 - fragment_size);
  float8 acc[Groups]{};
  for (int k = wave * 16; k < w.cols; k += waves * 16) {
    const int rate = BitsX2 ? BitsX2 : w.bits_x2();
    auto tile = static_cast<const uint32_t *>(w.trellis) +
                (size_t(k / 16) * (w.rows / 16) + blockIdx.x) * (rate * 4);
#if defined(__gfx1201__)
    if constexpr (fp8 && BitsX2 == 12 && WaveLocal) {
      fp8_tile<BitsX2>(tile, lane, lds.tile[wave]);
    } else
#endif
    {
      LaneCodes<(BitsX2 ? BitsX2 : 12)> codes(tile, lane);
      for (int j = 0; j < 8; ++j) {
        uint16_t state = BitsX2 ? codes.state(j)
                                : unpack_state<UKA_EXL3_NT_STREAMING>(tile, lane * 8 + j, rate);
        auto &v = lds.tile[wave][lane / 4 + (j / 4) * 8]
                          [lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8];
#if defined(__gfx1201__)
        if constexpr (fp8)
          v = mul1_lut.code[__builtin_amdgcn_sad_u8(state * 0x83dcd12du, 0, 0)];
        else
#endif
          v = decode<CB>(state);
      }
    }
    if constexpr (WaveLocal)
      __syncwarp();
    else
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
              reinterpret_cast<const uint8_t *>(x) + size_t(k) * m +
                  size_t(row) * 16 + base,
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
    if constexpr (WaveLocal)
      __syncwarp();
    else
      __syncthreads();
  }
  // The partial sums alias the decoded tiles, including other waves' tiles.
  if constexpr (WaveLocal)
    __syncthreads();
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
        sum *= reinterpret_cast<const float *>(x + size_t(m) * w.cols / 2)[row];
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

static bool moe_prefill_reuse_enabled() {
  static const bool enabled = [] {
    const char *value = getenv("UKA_EXL3_MOE_PREFILL_REUSE");
    return !value || strcmp(value, "0") != 0;
  }();
  return enabled;
}

static bool pf_wmma_enabled() {
  static const bool enabled = [] {
    const char *value = getenv("UKA_EXL3_PF_WMMA");
    return value && atoi(value) != 0;
  }();
  return enabled;
}

bool valid_projection(const Exl3Matrix &w) {
  return w.valid() && w.rows > 0 && w.cols > 0 && w.rows % 128 == 0 &&
         w.cols % 128 == 0 && exl3_supported_rate(w.bits_x2()) &&
         w.trellis_bytes == size_t(w.rows) * w.cols / 16 * w.bits_x2();
}

hipError_t launch(bool multi, Exl3Matrix w, const half *x, float *y,
                  half *scratch, int m, hipStream_t s, int force_splits = 0,
                  bool shared_prefill = false, bool fp16_only = false) {
  if (!valid_projection(w) || !x || !y || !scratch ||
      (multi ? m < 8 : (m < 1 || m > 8)))
    return hipErrorInvalidValue;
  if (!multi) {
    if (w.cb == Exl3Codebook::MUL1)
      launch_fused<Exl3Codebook::MUL1>(w, x, y, m, s, force_splits);
    else if (w.cb == Exl3Codebook::MCG)
      launch_fused<Exl3Codebook::MCG>(w, x, y, m, s, force_splits);
    else
      launch_fused<Exl3Codebook::ThreeInst>(w, x, y, m, s, force_splits);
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
    fp8 = !fp16_only && !strncmp(props.gcnArchName, "gfx1201", 7) && m >= 16 &&
          w.cb == Exl3Codebook::MUL1 &&
          (w.bits_x2() <= 8 || w.bits_x2() == 12);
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
  if (fp8 || m == 16 || m == 32 || m == 64 || (pf_wmma_enabled() && m > 64)) {
    auto dispatch = [&]<Exl3Codebook CB>() {
      auto grid = w.rows / 16;
      auto launch_tiled = [&]<int Rate>() {
        if constexpr (CB == Exl3Codebook::MUL1 && Rate != 0) {
          const char *reuse = getenv("UKA_EXL3_DENSE_PREFILL_REUSE");
          // The larger tile carries more live accumulators. Use it only
          // when the full tiles supply enough workgroups to fill the R9700.
          if (fp8 && shared_prefill && grid * (unsigned(m) / 128) >= 128 &&
              moe_prefill_reuse_enabled() && (!reuse || strcmp(reuse, "0") != 0)) {
            tiled_gemm<8, Rate, CB, true>
                <<<dim3(grid, (unsigned(m) + 127) / 128), 256, 0, s>>>(
                    w, scratch, y, m);
            return;
          }
          if (fp8 && m > 64 && (!reuse || strcmp(reuse, "0") != 0)) {
            tiled_gemm<4, Rate, CB, true>
                <<<dim3(grid, (unsigned(m) + 63) / 64), 256, 0, s>>>(
                    w, scratch, y, m);
            return;
          }
        }
        if (m == 32)
          tiled_gemm<2, Rate, CB><<<grid, 256, 0, s>>>(w, scratch, y, m);
        else if (m == 64 || (pf_wmma_enabled() && m > 64))
          tiled_gemm<4, Rate, CB>
              <<<dim3(grid, (unsigned(m) + 63) / 64), 256, 0, s>>>(w, scratch,
                                                                   y, m);
        else
          tiled_gemm<1, Rate, CB>
              <<<dim3(grid, (unsigned(m) + 15) / 16), 256, 0, s>>>(w, scratch,
                                                                   y, m);
      };
      if (fp16_only) launch_tiled.template operator()<0>();
      else dispatch_rate(w.bits_x2(), launch_tiled);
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
hipError_t launch_exl3_tree_moe_group_build(
    const int32_t *rids, int T, int k_used, int n_exp,
    const int32_t *hot_slot, const Exl3Expert *experts,
    Exl3TreeMoeSplits splits, int max_pairs,
    Exl3Expert *hot_e, int32_t *hot_off, int32_t *hot_tok,
    int32_t *hot_grp, int32_t *hot_sgu, int32_t *hot_sdn, int32_t *hot_tpair,
    Exl3Expert *cold_e, int32_t *cold_off, int32_t *cold_tok,
    int32_t *cold_grp, int32_t *cold_sgu, int32_t *cold_sdn, int32_t *cold_tpair,
    int32_t *flags, int32_t *counts_device, int32_t *counts_pinned,
    int32_t *scratch, int scratch_ints, hipStream_t stream) {
  if (!rids || !hot_slot || !experts || !hot_e || !hot_off || !hot_tok ||
      !hot_grp || !hot_sgu || !hot_sdn || !hot_tpair || !cold_e || !cold_off ||
      !cold_tok || !cold_grp || !cold_sgu || !cold_sdn || !cold_tpair ||
      !flags || !counts_device || !counts_pinned || !scratch || T <= 0 ||
      T > kExl3TreeMoeMaxK || k_used <= 0 || k_used > kExl3TreeMoeMaxK ||
      n_exp <= 0 || max_pairs < T * k_used)
    return hipErrorInvalidValue;
  const int need = n_exp * 32 + 7 * max_pairs;
  if (scratch_ints < need) return hipErrorInvalidValue;
  tree_moe_group_build<<<1, 128, 0, stream>>>(
      rids, T, k_used, n_exp, hot_slot, experts, splits, max_pairs,
      hot_e, hot_off, hot_tok, hot_grp, hot_sgu, hot_sdn, hot_tpair,
      cold_e, cold_off, cold_tok, cold_grp, cold_sgu, cold_sdn, cold_tpair,
      flags, counts_device, counts_pinned, scratch);
  return hipGetLastError();
}

hipError_t launch_exl3_tree_moe_group_build_fused(
    const int32_t *rids, int T, int k_used, int n_exp,
    const int32_t *hot_slot, const Exl3Expert *experts,
    Exl3TreeMoeSplits splits, int max_pairs,
    Exl3Expert *hot_e, int32_t *hot_off, int32_t *hot_tok,
    int32_t *hot_grp, int32_t *hot_sgu, int32_t *hot_sdn, int32_t *hot_tpair,
    Exl3Expert *cold_e, int32_t *cold_off, int32_t *cold_tok,
    int32_t *cold_grp, int32_t *cold_sgu, int32_t *cold_sdn, int32_t *cold_tpair,
    int32_t *flags, int32_t *counts_device, int32_t *counts_pinned,
    hipStream_t stream) {
  if (!rids || !hot_slot || !experts || !hot_e || !hot_off || !hot_tok ||
      !hot_grp || !hot_sgu || !hot_sdn || !hot_tpair || !cold_e || !cold_off ||
      !cold_tok || !cold_grp || !cold_sgu || !cold_sdn || !cold_tpair ||
      !flags || !counts_device || !counts_pinned || T <= 0 ||
      T > kTreeFusedGroupMaxT || k_used <= 0 || k_used > kTreeFusedGroupMaxK ||
      n_exp <= 0 || max_pairs < T * k_used)
    return hipErrorInvalidValue;
  // Two tokens per wave, padding an odd last token with invalid lanes.
  const int threads = ((T + 1) / 2) * 32;
  tree_moe_group_build_fused<<<1, threads, 0, stream>>>(
      rids, T, k_used, n_exp, hot_slot, experts, splits, max_pairs,
      hot_e, hot_off, hot_tok, hot_grp, hot_sgu, hot_sdn, hot_tpair,
      cold_e, cold_off, cold_tok, cold_grp, cold_sgu, cold_sdn, cold_tpair,
      flags, counts_device, counts_pinned);
  return hipGetLastError();
}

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
static hipError_t verify_device() {
  int dev;
  hipDeviceProp_t prop{};
  if (const auto status = hipGetDevice(&dev); status != hipSuccess) return status;
  if (const auto status = hipGetDeviceProperties(&prop, dev); status != hipSuccess) return status;
  return strncmp(prop.gcnArchName, "gfx1201", 7) ? hipErrorNotSupported : hipSuccess;
}

// Flash-Next dense layers only. All supported matrices have a deterministic
// split-K path. Keep decode's exact K boundaries, including unequal pairs.
hipError_t launch_exl3_verify_dense(Exl3Matrix w, const half *x, float *y, int m,
                                    hipStream_t s, Exl3Matrix other, float *y1) {
  const bool pair = y1 != nullptr;
  if (!x || !y || !valid_projection(w) || (pair ? !valid_projection(other) : other.rows != 0))
    return hipErrorInvalidValue;
  // Nine tokens end with the original single-row projection.
  if (m < 2 || m == 9 || m > 16 || !tuned_exl3_rows() || getenv("UKA_SPLITS") ||
      w.cb != Exl3Codebook::MUL1 || w.bits_x2() != 12 ||
      (pair && (other.cb != w.cb || other.bits_x2() != 12 || w.cols != other.cols)))
    return hipErrorNotSupported;

  const bool thin = (w.cols == 640 && w.rows == 2560) ||
                    (w.cols == 2560 && (w.rows == 512 || w.rows == 128));
  const bool wide = w.cols == 2560 && (w.rows == 10240 || w.rows == 12288);
  const bool medium = (w.cols == 6144 && w.rows == 2560) ||
                      (w.cols == 2560 && (w.rows == 6144 || w.rows == 4096));
  const bool gdn = w.cols == 2560 && w.rows == 6144 && other.rows == 10240;
  const bool twins = w.cols == 2560 && w.rows == other.rows &&
                     (w.rows == 640 || w.rows == 512);
  if (pair ? !(twins || gdn) : !(thin || wide || medium))
    return hipErrorNotSupported;
  if (const auto status = verify_device(); status != hipSuccess) return status;

  auto slice = [](Exl3Matrix a) {
    const int splits = pick_splits(a.rows / 128, a.cols);
    return ((a.cols + splits - 1) / splits + 127) / 128 * 128;
  };
  const int k0 = slice(w), k1 = pair ? slice(other) : 0;
  const int z0 = (w.cols + k0 - 1) / k0;
  const int z1 = pair ? (other.cols + k1 - 1) / k1 : 0;
  const int n1 = pair ? other.rows : 0;
  float *p = moe_buffer(size_t(m) * (z0 * w.rows + z1 * n1));
  if (!p) return hipErrorMemoryAllocation;
  float *p1 = pair ? p + size_t(m) * z0 * w.rows : nullptr;
  const dim3 grid((w.rows + n1) / 128, 1, std::max(z0, z1));
  auto launch = [&]<bool Pair, int Waves, int Rows, int Depth = 4>() {
    verify_tiles<Waves, Rows, Depth, Pair><<<grid, Waves * 32, 0, s>>>(
        w, other, x, p, p1, k0, k1, z0, z1, m);
  };
  if (pair) {
    if (m > 8) launch.template operator()<true, 16, 16>();
    else if (gdn) {
      if (m <= 4) launch.template operator()<true, 16, 4>();
      else launch.template operator()<true, 32, 8, 8>();
    } else if (m == 2) launch.template operator()<true, 8, 2>();
    else if (m <= 4) launch.template operator()<true, 8, 4>();
    else launch.template operator()<true, 8, 8>();
  } else if (m > 8) launch.template operator()<false, 16, 16>();
  else if (thin) {
    if (m == 2) launch.template operator()<false, 32, 2>();
    else if (m <= 4) launch.template operator()<false, 32, 4>();
    else launch.template operator()<false, 32, 8>();
  } else if (m == 2) launch.template operator()<false, 8, 2>();
  else if (m <= 4) {
    if (w.rows == 12288 || w.rows == 6144) launch.template operator()<false, 16, 4>();
    else launch.template operator()<false, 8, 4>();
  } else if (wide) launch.template operator()<false, 32, 8, 8>();
  else launch.template operator()<false, 16, 8>();

  const unsigned blocks = (unsigned(m * (w.rows + n1)) + 255) / 256;
  if (pair)
    fused_reduce_pair<<<blocks, 256, 0, s>>>(p, p1, y, y1, z0, z1, m, w.rows, n1);
  else
    fused_reduce<<<blocks, 256, 0, s>>>(p, y, z0, m, w.rows);
  return hipGetLastError();
}

hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const half *x, float *y,
                                half *scratch, int m, hipStream_t s) {
  return launch(false, w, x, y, scratch, m, s);
}
hipError_t launch_exl3_wave32_repack_probe(Exl3Matrix w, const half *x,
                                          float *y, int m, hipStream_t s) {
  if (!valid_projection(w) || !x || !y || m < 1 || m > 8)
    return hipErrorInvalidValue;
  auto launch_cb = [&]<Exl3Codebook CB>() {
    dispatch_rate(w.bits_x2(), [&]<int Rate>() {
      fused_wave32_repack_probe<Rate, CB>
          <<<dim3(w.rows / 128, m), kProjectThreads, 0, s>>>(w, x, y, 0);
    });
  };
  if (w.cb == Exl3Codebook::MUL1)
    launch_cb.template operator()<Exl3Codebook::MUL1>();
  else if (w.cb == Exl3Codebook::MCG)
    launch_cb.template operator()<Exl3Codebook::MCG>();
  else
    launch_cb.template operator()<Exl3Codebook::ThreeInst>();
  return hipGetLastError();
}
hipError_t launch_exl3_gemv_f16_rows(Exl3Matrix w, const half *x, float *y,
                                     int m, hipStream_t s) {
  if (!valid_projection(w) || !x || !y || m < 2 || m > 8 ||
      w.cb != Exl3Codebook::MUL1)
    return hipErrorInvalidValue;
  auto launch_rate = [&]<int Rate>() {
    auto launch_rows = [&]<bool Tuned, int Rows, bool FullRows = false>() {
      fused_part_rows<Rate, Rows, Tuned, FullRows>
          <<<dim3(w.rows / 128, (m + Rows - 1) / Rows, 1), 1024, 0, s>>>(
              w, x, y, w.cols, m);
    };
    if (tuned_exl3_rows()) {
      if (m == 2) launch_rows.template operator()<true, 2, true>();
      else if (m == 4) launch_rows.template operator()<true, 4, true>();
      else if (m == 3) launch_rows.template operator()<true, 4>();
      else if (m % 8 == 0) launch_rows.template operator()<true, 8, true>();
      else launch_rows.template operator()<true, 8>();
    } else {
      if (m <= 4) launch_rows.template operator()<false, 4>();
      else launch_rows.template operator()<false, 8>();
    }
  };
  dispatch_rate(w.bits_x2(), launch_rate);
  return hipGetLastError();
}
// Explicit K-split override for callers that do not need m=1-equivalent
// accumulation order (e.g. the DFlash2 draft head, whose logits only steer
// candidate proposals).
hipError_t launch_exl3_gemv_f16_sp(Exl3Matrix w, const half *x, float *y,
                                   half *scratch, int m, int splits,
                                   hipStream_t s) {
  return launch(false, w, x, y, scratch, m, s, splits);
}
hipError_t launch_exl3_gemv_f16_pair(Exl3Matrix w0, Exl3Matrix w1,
                                     const half *x, float *y0, float *y1,
                                     half *scratch, int m, hipStream_t s) {
  if (!valid_projection(w0) || !valid_projection(w1) || !x || !y0 || !y1 ||
      !scratch || m < 1 || m > 8)
    return hipErrorInvalidValue;
  hipError_t st = hipErrorInvalidValue;
  if (w0.bits_x2() == w1.bits_x2() && w0.cb == w1.cb && w0.cols == w1.cols) {
    if (w0.cb == Exl3Codebook::MUL1)
      st = launch_fused_pair<Exl3Codebook::MUL1>(w0, w1, x, y0, y1, m, s);
    else if (w0.cb == Exl3Codebook::MCG)
      st = launch_fused_pair<Exl3Codebook::MCG>(w0, w1, x, y0, y1, m, s);
    else
      st = launch_fused_pair<Exl3Codebook::ThreeInst>(w0, w1, x, y0, y1, m, s);
  }
  if (st != hipErrorInvalidValue)
    return st;
  st = launch(false, w0, x, y0, scratch, m, s);
  if (st == hipSuccess)
    st = launch(false, w1, x, y1, scratch, m, s);
  return st;
}
hipError_t launch_exl3_gemm_wmma(Exl3Matrix w, const half *x, float *y,
                                 half *scratch, int m, hipStream_t s, bool fp16_only) {
  return launch(true, w, x, y, scratch, m, s, 0, false, fp16_only);
}
hipError_t launch_exl3_shared_prefill(Exl3Matrix w, const half *x, float *y,
                                      half *scratch, int m, hipStream_t s) {
  return launch(true, w, x, y, scratch, m, s, 0, true);
}
hipError_t launch_exl3_moe_gate_up_swiglu(const Exl3Expert *experts, int count,
                                          int ffn, const half *x, half *scratch,
                                          hipStream_t stream, bool low_rates_only, bool mixed_codebook) {
  if (!experts || count <= 0 || ffn <= 0 || ffn % 128 || !x || !scratch)
    return hipErrorInvalidValue;
  int splits = pick_splits((ffn / 128) * count * 2, 4096, 640);
  if (const char *e = getenv("UKA_PREP_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  float *gu = moe_buffer(2 * size_t(splits) * count * ffn);
  if (!gu)
    return hipErrorMemoryAllocation;
  if (mixed_codebook) {
    auto mixed = [&]<Exl3Codebook CB>() {
      moe_prep<false, false, true, CB><<<dim3(ffn / 128, count, 2 * splits), kProjectThreads, 0, stream>>>(
        experts, count, ffn, x, gu, splits);
    };
    mixed.template operator()<Exl3Codebook::MUL1>();
    mixed.template operator()<Exl3Codebook::MCG>();
    mixed.template operator()<Exl3Codebook::ThreeInst>();
  }
  else if (low_rates_only)
    moe_prep<false, true><<<dim3(ffn / 128, count, 2 * splits), kProjectThreads, 0, stream>>>(
      experts, count, ffn, x, gu, splits);
  else
    moe_prep<false, false><<<dim3(ffn / 128, count, 2 * splits), kProjectThreads, 0, stream>>>(
      experts, count, ffn, x, gu, splits);
  int tiles = count * (ffn / 128);
  moe_swiglu<><<<(tiles + 7) / 8, 256, 0, stream>>>(experts, count, ffn, gu,
                                                  scratch, splits);
  return hipGetLastError();
}
hipError_t launch_exl3_moe_down_weighted(const Exl3Expert *experts, int count,
                                         int hidden, const half *scratch,
                                         const float *router, float *y,
                                         hipStream_t stream, bool low_rates_only, bool mixed_codebook) {
  if (!experts || count <= 0 || hidden <= 0 || hidden % 128 || !scratch ||
      !router || !y)
    return hipErrorInvalidValue;
  int splits = pick_splits((hidden / 128) * count, 4096);
  if (const char *e = getenv("UKA_DOWN_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  if (count * splits > 1) {
    if (float *part = moe_buffer(size_t(splits) * count * hidden)) {
      if (mixed_codebook) {
        auto mixed = [&]<Exl3Codebook CB>() {
          moe_down_part<false, false, true, CB><<<dim3(hidden / 128, count, splits), kProjectThreads, 0, stream>>>(
            experts, count, scratch, part, splits, hidden);
        };
        mixed.template operator()<Exl3Codebook::MUL1>();
        mixed.template operator()<Exl3Codebook::MCG>();
        mixed.template operator()<Exl3Codebook::ThreeInst>();
      }
      else if (low_rates_only)
        moe_down_part<false, true><<<dim3(hidden / 128, count, splits), kProjectThreads, 0, stream>>>(
          experts, count, scratch, part, splits, hidden);
      else
        moe_down_part<false, false><<<dim3(hidden / 128, count, splits), kProjectThreads, 0, stream>>>(
          experts, count, scratch, part, splits, hidden);
      moe_down_reduce<><<<(unsigned(hidden) + 255) / 256, 256, 0, stream>>>(
          part, router, y, count, splits, hidden);
      return hipGetLastError();
    }
    size_t n = hidden;
    zero_f32<<<(unsigned(n) + 255) / 256, 256, 0, stream>>>(y, n);
    auto err = hipGetLastError();
    if (err != hipSuccess)
      return err;
  }
  if (mixed_codebook) {
    auto mixed = [&]<Exl3Codebook CB>() {
      moe_down<false, true, CB><<<dim3(hidden / 128, count, splits), kProjectThreads, 0, stream>>>(
        experts, count, scratch, router, y, splits);
    };
    mixed.template operator()<Exl3Codebook::MUL1>();
    mixed.template operator()<Exl3Codebook::MCG>();
    mixed.template operator()<Exl3Codebook::ThreeInst>();
  }
  else if (low_rates_only)
    moe_down<true><<<dim3(hidden / 128, count, splits), kProjectThreads, 0, stream>>>(
      experts, count, scratch, router, y, splits);
  else
    moe_down<false><<<dim3(hidden / 128, count, splits), kProjectThreads, 0, stream>>>(
      experts, count, scratch, router, y, splits);
  return hipGetLastError();
}
hipError_t launch_exl3_m1_route(
    const int32_t* ids, const float* weights, int capacity,
    int n_experts, const int32_t* hot_slot, const Exl3Expert* experts,
    Exl3Expert* hot, float* hot_w, int* hot_count,
    Exl3Expert* cold, float* cold_w, int* cold_count, int32_t* routed_ids,
    hipStream_t stream) {
  m1_route<<<1, 32, 0, stream>>>(ids, weights, capacity, n_experts, hot_slot,
      experts, hot, hot_w, hot_count, cold, cold_w, cold_count, routed_ids);
  return hipGetLastError();
}

hipError_t launch_exl3_m1_experts(
    const Exl3Expert* experts, const float* weights, const int* count, int capacity,
    int hidden, int ffn, const half* input, half* scratch, half* output,
    hipStream_t stream, bool low_rates_only, bool mixed_codebook) {
  static const int prep_override = [] {
    const char* e = getenv("UKA_PREP_SPLITS");
    return e ? std::max(1, atoi(e)) : 0;
  }();
  static const int down_override = [] {
    const char* e = getenv("UKA_DOWN_SPLITS");
    return e ? std::max(1, atoi(e)) : 0;
  }();
  const int tiles = ffn / 128;
  const int prep_max = prep_override ? prep_override : pick_splits(tiles * 2, 4096, 640);
  const int down_max = down_override ? down_override : pick_splits(hidden / 128, 4096);
  float* partial = moe_buffer(std::max(2 * size_t(prep_max) * capacity * ffn,
                                      size_t(down_max) * capacity * hidden));
  if (!partial) return hipErrorMemoryAllocation;
  // Pack expert/split work into one grid dimension. The maximum depends on
  // their product, since layers with fewer experts use more K splits.
  int prep_tasks = 0, down_tasks = 0;
  for (int live = 1; live <= capacity; ++live) {
    const int prep = prep_override ? prep_override : pick_splits(tiles * live * 2, 4096, 640);
    const int down = down_override ? down_override : pick_splits((hidden / 128) * live, 4096);
    prep_tasks = std::max(prep_tasks, live * 2 * prep);
    down_tasks = std::max(down_tasks, live * down);
  }
  if (mixed_codebook) {
    auto mixed = [&]<Exl3Codebook CB>() {
      moe_prep<true, false, true, CB><<<dim3(tiles, prep_tasks), kProjectThreads, 0, stream>>>(
        experts, capacity, ffn, input, partial, prep_max, count, prep_override);
    };
    mixed.template operator()<Exl3Codebook::MUL1>();
    mixed.template operator()<Exl3Codebook::MCG>();
    mixed.template operator()<Exl3Codebook::ThreeInst>();
  }
  else if (low_rates_only)
    moe_prep<true, true><<<dim3(tiles, prep_tasks), kProjectThreads, 0, stream>>>(
      experts, capacity, ffn, input, partial, prep_max, count, prep_override);
  else
    moe_prep<true, false><<<dim3(tiles, prep_tasks), kProjectThreads, 0, stream>>>(
      experts, capacity, ffn, input, partial, prep_max, count, prep_override);
  moe_swiglu<true><<<(capacity * tiles + 7) / 8, 256, 0, stream>>>(
      experts, capacity, ffn, partial, scratch, prep_max, count, prep_override);
  if (mixed_codebook) {
    auto mixed = [&]<Exl3Codebook CB>() {
      moe_down_part<true, false, true, CB><<<dim3(hidden / 128, down_tasks), kProjectThreads, 0, stream>>>(
        experts, capacity, scratch, partial, down_max, hidden, count, down_override);
    };
    mixed.template operator()<Exl3Codebook::MUL1>();
    mixed.template operator()<Exl3Codebook::MCG>();
    mixed.template operator()<Exl3Codebook::ThreeInst>();
  }
  else if (low_rates_only)
    moe_down_part<true, true><<<dim3(hidden / 128, down_tasks), kProjectThreads, 0, stream>>>(
      experts, capacity, scratch, partial, down_max, hidden, count, down_override);
  else
    moe_down_part<true, false><<<dim3(hidden / 128, down_tasks), kProjectThreads, 0, stream>>>(
      experts, capacity, scratch, partial, down_max, hidden, count, down_override);
  moe_down_reduce<true><<<(hidden + 255) / 256, 256, 0, stream>>>(
      partial, weights, output, capacity, down_max, hidden, count, down_override);
  return hipGetLastError();
}

hipError_t launch_exl3_moe_grouped_gate_up_swiglu(
    const Exl3Expert *experts, const int32_t *off, const int32_t *tok,
    const int32_t *grp, const int32_t *splits, int groups, int pairs,
    int splits_max, int ffn, const _Float16 *x, _Float16 *scratch,
    hipStream_t stream, int max_rows, bool low_rates_only,
    const int32_t *device_group_count, const int32_t *device_pair_count,
    int rate_x2, bool mixed_codebook) {
  if (!experts || !off || !tok || !grp || !splits || groups <= 0 || pairs <= 0 ||
      max_rows <= 0 || splits_max <= 0 || ffn <= 0 || ffn % 128 || !x || !scratch)
    return hipErrorInvalidValue;
  float *gu = moe_buffer2(2 * size_t(splits_max) * pairs * ffn);
  if (!gu)
    return hipErrorMemoryAllocation;
  const bool persistent = grouped_moe_persistent_enabled(
                              device_group_count && !mixed_codebook) &&
                          groups <= 256 &&
                          rate_x2 >= 4 && rate_x2 <= 8;
  const bool compact = persistent && device_group_count && !mixed_codebook &&
                       rate_x2 <= 5 && max_rows <= 16 && tuned_exl3_rows();
  unsigned *queue = persistent && !compact ? moe_persistent_queue() : nullptr;
  if (compact) {
    auto project_rows = [&]<int Rate>() {
      // Tiny grids need an extra workgroup per tile to fill the helper.
      gmoe_project<Rate, false>
          <<<dim3(2 * (ffn / 128), pairs, max_rows <= 2 ? 5 : 4), kProjectThreads, 0, stream>>>(
              experts, off, splits, tok, reinterpret_cast<const half *>(x), gu,
              groups, pairs, ffn, device_group_count, grp);
    };
    if (rate_x2 == 4) project_rows.template operator()<4>();
    else project_rows.template operator()<5>();
  } else if (queue) {
    auto launch_rate = [&]<bool Tuned, int RateX2>() {
      gmoe_prep_persistent<2, Tuned, RateX2>
          <<<kHotMoePersistentBlocks, 1024, (groups + 1) * sizeof(int), stream>>>(
              experts, off, splits, tok, reinterpret_cast<const half *>(x), gu,
              groups, pairs, ffn, device_group_count, queue);
    };
    auto launch_tuning = [&]<int RateX2>() {
      if (tuned_exl3_rows()) launch_rate.template operator()<true, RateX2>();
      else launch_rate.template operator()<false, RateX2>();
    };
    switch (rate_x2) {
      case 4: launch_tuning.template operator()<4>(); break;
      case 5: launch_tuning.template operator()<5>(); break;
      case 6: launch_tuning.template operator()<6>(); break;
      case 7: launch_tuning.template operator()<7>(); break;
      case 8: launch_tuning.template operator()<8>(); break;
    }
  } else {
    auto launch = [&]<bool Tuned, int Rows, bool LowRatesOnly, bool MixedCb>() {
      gmoe_prep<Rows, Tuned, LowRatesOnly, MixedCb><<<dim3(ffn / 128, groups, 2 * splits_max), 1024, 0, stream>>>(
        experts, off, splits, tok, reinterpret_cast<const half *>(x), gu, pairs,
        ffn, device_group_count);
    };
    auto dispatch = [&]<bool Tuned, bool LowRatesOnly, bool MixedCb>() {
      if constexpr (MixedCb) {
        if (max_rows <= 4) launch.template operator()<Tuned, 4, LowRatesOnly, MixedCb>();
        else launch.template operator()<Tuned, 8, LowRatesOnly, MixedCb>();
      } else {
        if (max_rows <= 4) launch.template operator()<Tuned, 4, LowRatesOnly, MixedCb>();
        else if (max_rows <= 8) launch.template operator()<Tuned, 8, LowRatesOnly, MixedCb>();
        else launch.template operator()<Tuned, 32, LowRatesOnly, MixedCb>();
      }
    };
    auto dispatch_tuning = [&]<bool LowRatesOnly, bool MixedCb>() {
      if (tuned_exl3_rows()) dispatch.template operator()<true, LowRatesOnly, MixedCb>();
      else dispatch.template operator()<false, LowRatesOnly, MixedCb>();
    };
    if (mixed_codebook) dispatch_tuning.template operator()<false, true>();
    else if (low_rates_only) dispatch_tuning.template operator()<true, false>();
    else dispatch_tuning.template operator()<false, false>();
  }
  int tiles = pairs * (ffn / 128);
  gmoe_swiglu<<<(tiles + 7) / 8, 256, 0, stream>>>(
      experts, grp, splits, pairs, ffn, gu, reinterpret_cast<half *>(scratch),
      device_pair_count);
  return hipGetLastError();
}
hipError_t launch_exl3_moe_grouped_down_weighted(
    const Exl3Expert *experts, const int32_t *off, const int32_t *grp,
    const int32_t *splits, int groups, int pairs, int splits_max, int hidden,
    const _Float16 *scratch, const int32_t *tpair, const float *trw, int T,
    int k_used, float *y, hipStream_t stream, bool low_rates_only,
    const int32_t *device_group_count, int rate_x2, bool mixed_codebook,
    _Float16 *rounded) {
  if (!experts || !off || !grp || !splits || groups <= 0 || pairs <= 0 ||
      splits_max <= 0 || hidden <= 0 || hidden % 128 || !scratch || !tpair ||
      !trw || bool(y) == bool(rounded) || T <= 0 || k_used <= 0)
    return hipErrorInvalidValue;
  float *part = moe_buffer2(size_t(splits_max) * pairs * hidden);
  if (!part)
    return hipErrorMemoryAllocation;
  const bool persistent = grouped_moe_persistent_enabled(
                              device_group_count && !mixed_codebook) &&
                          groups <= 256 &&
                          hot_moe_persistent_rate_supported(rate_x2);
  const bool compact = persistent && device_group_count && !mixed_codebook &&
                       rate_x2 <= 5 && T <= 16 && tuned_exl3_rows();
  unsigned *queue = persistent && !compact ? moe_persistent_queue() : nullptr;
  if (compact) {
    auto project_rows = [&]<int Rate>() {
      gmoe_project<Rate, true>
          <<<dim3(hidden / 128, pairs, 2), kProjectThreads, 0, stream>>>(
              experts, off, splits, nullptr, reinterpret_cast<const half *>(scratch),
              part, groups, pairs, hidden, device_group_count, grp);
    };
    if (rate_x2 == 4) project_rows.template operator()<4>();
    else project_rows.template operator()<5>();
  } else if (queue) {
    auto launch_rate = [&]<bool Tuned, int RateX2>() {
      gmoe_down_part_persistent<2, Tuned, RateX2>
          <<<kHotMoePersistentBlocks, 1024, (groups + 1) * sizeof(int), stream>>>(
              experts, off, splits, reinterpret_cast<const half *>(scratch),
              part, groups, pairs, hidden, device_group_count, queue + 2);
    };
    auto launch_tuning = [&]<int RateX2>() {
      if (tuned_exl3_rows()) launch_rate.template operator()<true, RateX2>();
      else launch_rate.template operator()<false, RateX2>();
    };
    switch (rate_x2) {
      case 4: launch_tuning.template operator()<4>(); break;
      case 5: launch_tuning.template operator()<5>(); break;
      case 6: launch_tuning.template operator()<6>(); break;
      case 7: launch_tuning.template operator()<7>(); break;
      case 8: launch_tuning.template operator()<8>(); break;
      case 10: launch_tuning.template operator()<10>(); break;
    }
  } else {
    auto launch = [&]<bool Tuned, int Rows, bool LowRatesOnly, bool MixedCb>() {
      gmoe_down_part<Rows, Tuned, LowRatesOnly, MixedCb><<<dim3(hidden / 128, groups, splits_max), 1024, 0, stream>>>(
        experts, off, splits, reinterpret_cast<const half *>(scratch), part,
        pairs, hidden, device_group_count);
    };
    auto dispatch = [&]<bool Tuned, bool LowRatesOnly, bool MixedCb>() {
      if constexpr (MixedCb) {
        if (T <= 4) launch.template operator()<Tuned, 4, LowRatesOnly, MixedCb>();
        else launch.template operator()<Tuned, 8, LowRatesOnly, MixedCb>();
      } else {
        if (T <= 4) launch.template operator()<Tuned, 4, LowRatesOnly, MixedCb>();
        else if (T <= 8) launch.template operator()<Tuned, 8, LowRatesOnly, MixedCb>();
        else launch.template operator()<Tuned, 32, LowRatesOnly, MixedCb>();
      }
    };
    auto dispatch_tuning = [&]<bool LowRatesOnly, bool MixedCb>() {
      if (tuned_exl3_rows()) dispatch.template operator()<true, LowRatesOnly, MixedCb>();
      else dispatch.template operator()<false, LowRatesOnly, MixedCb>();
    };
    if (mixed_codebook) dispatch_tuning.template operator()<false, true>();
    else if (low_rates_only) dispatch_tuning.template operator()<true, false>();
    else dispatch_tuning.template operator()<false, false>();
  }
  auto finish = [&](auto *dest) {
    gmoe_down_reduce<<<(unsigned(T) * hidden + 255) / 256, 256, 0, stream>>>(
        part, tpair, trw, grp, splits, T, k_used, pairs, hidden, dest);
  };
  if (rounded)
    finish(rounded);
  else
    finish(y);
  return hipGetLastError();
}

// ============================================================================
// Prefill MoE gather/scatter: keeps the (token, expert) pair pipeline fully on
// device. pair slots are ordered cold-first ([0,pc) cold experts on the 8060S
// UMA pinned buffer, [pc,P) hot experts in R9700 VRAM); each block copies one
// token row into its assigned slot, replacing the host memcpy gather.
// ============================================================================
// Slot-range filter shared by every self-pruning MoE kernel. mode: -1 = hot
// stage (pairs [pc,P)), 0 = cold chunk A ([0, sp or pc)), 1 = cold chunk B
// ([sp,pc) — empty when the host/device split set sp==0).
__device__ inline bool moe_slot_active(const int32_t *hdr, int mode, int p) {
  const int pc = hdr[kMoePc], P = hdr[kMoeP], sp = hdr[kMoeSp];
  if (mode < 0)
    return p >= pc && p < P;
  if (mode == 0)
    return sp == 0 ? p < pc : p < sp;
  return sp > 0 && p >= sp && p < pc;
}

// Same partition, as a contiguous [lo,hi) slot range for grid-stride loops.
__device__ inline void moe_slot_range(const int32_t *hdr, int mode, int &lo,
                                      int &hi) {
  const int pc = hdr[kMoePc], P = hdr[kMoeP], sp = hdr[kMoeSp];
  if (mode < 0) {
    lo = pc;
    hi = P;
  } else if (mode == 0) {
    lo = 0;
    hi = sp ? sp : pc;
  } else {
    lo = sp;
    hi = sp > 0 ? pc : sp;
  }
}

template <bool cold_chunk>
static __global__ void moe_gather_rows(const half *__restrict__ x,
                                       const int32_t *__restrict__ pair_src,
                                       half *__restrict__ cold_x,
                                       half *__restrict__ hot_x,
                                       const int32_t *__restrict__ hdr,
                                       int p0, int pairs, int width,
                                       bool hot_only) {
  const int pc = hdr[kMoePc];
  int begin, end;
  if constexpr (cold_chunk) {
    moe_slot_range(hdr, p0, begin, end);
  } else {
    begin = hot_only ? max(p0, pc) : p0;
    end = min(p0 + pairs, hdr[kMoeP]);
  }
  const int vec = width / 8;
  for (int p = begin + blockIdx.x; p < end; p += gridDim.x) {
    const half *src = x + size_t(pair_src[p]) * width;
    half *dst = (p < pc) ? cold_x + size_t(p) * width
                        : hot_x + size_t(p) * width;
    auto *s = reinterpret_cast<const uint4 *>(src);
    auto *d = reinterpret_cast<uint4 *>(dst);
    for (int i = threadIdx.x; i < vec; i += blockDim.x)
      d[i] = s[i];
    for (int i = vec * 8 + threadIdx.x; i < width; i += blockDim.x)
      dst[i] = src[i];
  }
}

// Weighted scatter into token rows: out[t] = sum_j w_p * out[p] over the
// token's pair slots in append order — the same accumulation sequence as the
// host loop it replaces, so results stay bitwise identical. Cold slice rows
// live in the UMA pinned buffer (read over the interconnect), hot rows in VRAM.
// The split path reduces cold rows on the helper, then uses that sum as
// the initial accumulator for the hot rows.
enum class MoeScatter { ExpertOrder, ColdSum, AddHot };
template <MoeScatter mode>
static __global__ void moe_scatter_rows(const float *__restrict__ cold_out,
                                       const float *__restrict__ hot_out,
                                       const int32_t *__restrict__ hdr,
                                       const int32_t *__restrict__ tok_off,
                                       const int32_t *__restrict__ tok_list,
                                       const float *__restrict__ pair_w,
                                       int width, float *__restrict__ out) {
  const int t = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width)
    return;
  const int pc = hdr[kMoePc];
  float acc = 0.f;
  if constexpr (mode == MoeScatter::AddHot)
    if (cold_out && pc > 0) acc = cold_out[size_t(t) * width + col];
  for (int j = tok_off[t]; j < tok_off[t + 1]; ++j) {
    const int p = tok_list[j];
    if constexpr (mode == MoeScatter::ColdSum)
      if (p >= pc) continue;
    if constexpr (mode == MoeScatter::AddHot)
      if (p < pc) continue;
    const float *src = (p < pc) ? cold_out + size_t(p) * width
                                : hot_out + size_t(p) * width;
    acc += pair_w[p] * src[col];
  }
  out[size_t(t) * width + col] = acc;
}

// Cold rows occupy a contiguous prefix that hot GEMMs leave unwritten.
static __global__ void moe_stage_cold_rows(
    const float4 *__restrict__ cold_out, const int32_t *__restrict__ hdr,
    int width, int chunk, float4 *__restrict__ slots) {
  int lo, hi;
  moe_slot_range(hdr, chunk, lo, hi);
  for (int i = lo * width + blockIdx.x * blockDim.x + threadIdx.x; i < hi * width;
       i += gridDim.x * blockDim.x)
    __builtin_nontemporal_store(__builtin_nontemporal_load(cold_out + i), slots + i);
}

// GEMMs write each expert result to a unique slot. tok_list maps each
// token back to those slots in the original (expert-ascending) order.
// Read two slots independently to overlap UMA loads, then consume them in
// order. Each lane owns four adjacent hidden elements for vector loads.
static __global__ void moe_ordered_combine(
    const float4 *__restrict__ cold_out,
    const float4 *__restrict__ hot_out,
    const int32_t *__restrict__ hdr, const int32_t *__restrict__ tok_off,
    const int32_t *__restrict__ tok_list, const float *__restrict__ pair_w,
    int width, float4 *__restrict__ out) {
  const int t = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width)
    return;
  const int pc = hdr[kMoePc];
  const int end = tok_off[t + 1];
  float4 acc{};
  int j = tok_off[t];
  for (; j + 1 < end; j += 2) {
    const int p0 = tok_list[j];
    const int p1 = tok_list[j + 1];
    const float4 a = (p0 < pc ? cold_out : hot_out)[size_t(p0) * width + col];
    const float4 b = (p1 < pc ? cold_out : hot_out)[size_t(p1) * width + col];
    acc += pair_w[p0] * a;
    acc += pair_w[p1] * b;
  }
  if (j < end) {
    const int p = tok_list[j];
    acc += pair_w[p] * (p < pc ? cold_out : hot_out)[size_t(p) * width + col];
  }
  out[size_t(t) * width + col] = acc;
}

void launch_exl3_moe_gather(const _Float16 *x, const int32_t *pair_src,
                            _Float16 *cold_x, _Float16 *hot_x,
                            const int32_t *hdr, int p0,
                            int pairs, int width, hipStream_t stream,
                            bool hot_only) {
  moe_gather_rows<false><<<std::min(pairs, 2048), 128, 0, stream>>>(
      reinterpret_cast<const half *>(x), pair_src,
      reinterpret_cast<half *>(cold_x), reinterpret_cast<half *>(hot_x), hdr,
      p0, pairs, width, hot_only);
}

void launch_exl3_moe_stage_cold_rows(const float *cold_out, const int32_t *hdr,
                                    int width, int chunk, float *slots,
                                    hipStream_t stream) {
  // Limit transfer occupancy so the primary stream can run its GEMMs.
  constexpr int blocks = 2;
  moe_stage_cold_rows<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const float4 *>(cold_out), hdr, width / 4, chunk,
      reinterpret_cast<float4 *>(slots));
}

void launch_exl3_moe_scatter(const float *cold_out, const float *hot_out,
                             const int32_t *hdr, const int32_t *tok_off,
                             const int32_t *tok_list, const float *pair_w,
                             int T, int width, float *out, hipStream_t stream,
                             bool cold_partial, bool ordered_combine) {
  const dim3 grid((unsigned(width) + 255) / 256, T);
  if (cold_partial)
    moe_scatter_rows<MoeScatter::AddHot><<<grid, 256, 0, stream>>>(
        cold_out, hot_out, hdr, tok_off, tok_list, pair_w, width, out);
  else if (ordered_combine && width % 4 == 0) {
    constexpr int threads = 128;
    const int vector_width = width / 4;
    const dim3 tiled_grid((vector_width + threads - 1) / threads, T);
    moe_ordered_combine<<<tiled_grid, threads, 0, stream>>>(
        reinterpret_cast<const float4 *>(cold_out),
        reinterpret_cast<const float4 *>(hot_out), hdr, tok_off, tok_list,
        pair_w, vector_width, reinterpret_cast<float4 *>(out));
  } else
    moe_scatter_rows<MoeScatter::ExpertOrder><<<grid, 256, 0, stream>>>(
        cold_out, hot_out, hdr, tok_off, tok_list, pair_w, width, out);
}

void launch_exl3_moe_cold_reduce(const float *cold_out, const int32_t *meta,
                                 Exl3MoeMeta lay, int T, int width,
                                 float *out, hipStream_t stream) {
  const dim3 grid((unsigned(width) + 255) / 256, T);
  moe_scatter_rows<MoeScatter::ColdSum><<<grid, 256, 0, stream>>>(
      cold_out, nullptr, meta + lay.o_hdr(), meta + lay.o_off(),
      meta + lay.o_list(), reinterpret_cast<const float *>(meta + lay.o_w()),
      width, out);
}

void launch_exl3_moe_cold_gather(const _Float16 *x, const int32_t *src,
                                 _Float16 *out, const int32_t *hdr, int mode,
                                 int capacity, int width, hipStream_t stream) {
  moe_gather_rows<true><<<std::min(capacity, 2048), 128, 0, stream>>>(
      reinterpret_cast<const half *>(x), src, reinterpret_cast<half *>(out),
      nullptr, hdr, mode, 0, width, false);
}

// Elementwise ops bounded to a chunk's pair-slot range: element i of pair
// i/ffn is processed iff the pair is in the mode's slot range.
__device__ __forceinline__ float moe_silu_f(float x) {
  return x / (1.0f + expf(-x));
}
static __global__ void moe_swiglu_rng(float *__restrict__ g,
                                    const float *__restrict__ u,
                                    const int32_t *__restrict__ hdr, int mode,
                                    int ffn) {
  int lo, hi;
  moe_slot_range(hdr, mode, lo, hi);
  for (int i = lo * ffn + blockIdx.x * blockDim.x + threadIdx.x; i < hi * ffn;
       i += gridDim.x * blockDim.x)
    g[i] = moe_silu_f(g[i]) * u[i];
}

static __global__ void moe_f2h_rng(const float *__restrict__ src,
                                   half *__restrict__ dst,
                                   const int32_t *__restrict__ hdr, int mode,
                                   int ffn) {
  int lo, hi;
  moe_slot_range(hdr, mode, lo, hi);
  for (int i = lo * ffn + blockIdx.x * blockDim.x + threadIdx.x; i < hi * ffn;
       i += gridDim.x * blockDim.x)
    dst[i] = half(src[i]);
}

void launch_exl3_moe_swiglu_rng(float *g, const float *u, const int32_t *hdr,
                                int mode, int ffn, int npairs,
                                hipStream_t stream) {
  const unsigned n = unsigned(npairs) * unsigned(ffn);
  moe_swiglu_rng<<<std::min((n + 255) / 256, 2048u), 256, 0, stream>>>(
      g, u, hdr, mode, ffn);
}

void launch_exl3_moe_f32_to_fp16_rng(const float *src, _Float16 *dst,
                                     const int32_t *hdr, int mode, int ffn,
                                     int npairs, hipStream_t stream) {
  const unsigned n = unsigned(npairs) * unsigned(ffn);
  moe_f2h_rng<<<std::min((n + 255) / 256, 2048u), 256, 0, stream>>>(
      src, reinterpret_cast<half *>(dst), hdr, mode, ffn);
}

// ============================================================================
// Grouped MoE prefill dispatch shares each projection launch across routed
// experts. Production task builders select the math by format and device
// so the prefill microbatch size does not change the projection precision.
// Device metadata per layer:
//   experts[g]  compacted Exl3Expert table (g = group id)
//   grp[p]      group id of pair slot p (hot region [pair0, pair0+ph))
//   path[p]     0=fp8 tiled, 1=gemm, 2=fused
//   ata[t*3]    {g, row0, m<=64} FP8 WMMA tasks
//   bta[t*3]    {g, row0, m<=64} FP16 WMMA tasks
//   cpa[i]      pair slot of each m<8 pair
// ============================================================================
__device__ inline Exl3Matrix gmoe_w(const Exl3Expert *ex, int g, int which) {
  const Exl3Expert &e = ex[g];
  return which == 0 ? e.gate : (which == 1 ? e.up : e.down);
}

// Rotated-input prep for every hot pair row: fp8-packed for tiled slices
// (prepare_fp8 semantics) and fp16-rotated for gemm slices (hadamard<true>).
template <bool indexed>
__global__ void gmoe_prep_x(const Exl3Expert *experts, const int32_t *grp,
                            const int32_t *path, const int32_t *hdr,
                            int chunk, int which, const half *x, half *xr,
                            int k, const int32_t *token_src) {
  int lo, hi;
  moe_slot_range(hdr, chunk, lo, hi);
  for (int p = lo + blockIdx.x; p < hi; p += gridDim.x) {
  const int mode = path[p];
  if (mode >= 2) // 2=fused (no prep), 3=handled per-slice (cold m==16/64)
    continue;
  const Exl3Matrix w = gmoe_w(experts, grp[p], which);
  const half *suh = static_cast<const half *>(w.suh);
  const size_t src_row = size_t(indexed ? token_src[p] : p) * k;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#if defined(__gfx1201__)
  if (mode == 0) {
    __shared__ float maxima[8];
    const size_t row = size_t(p) * k;
    auto packed = reinterpret_cast<uint8_t *>(xr + row);
    auto transform = [&](int col) {
      float4 v;
      for (int i = 0; i < 4; ++i)
        v[i] = float(x[src_row + col + i]) * float(suh[col + i]);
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
    continue;
  }
#endif
  for (int tile = wave; tile * 128 < k; tile += blockDim.x / 32) {
    const int col = tile * 128 + lane * 4;
    float4 v;
    for (int i = 0; i < 4; ++i)
      v[i] = float(x[src_row + col + i]) * float(suh[col + i]);
    v = rotate128(v, lane);
    for (int i = 0; i < 4; ++i)
      xr[size_t(p) * k + col + i] = v[i];
  }
  }
}


#if defined(__gfx1201__)
// For 2-bit experts each lane needs four pairs from consecutive
// 16-bit trellis columns. Read their two words plus the preceding
// history (wrapping at the tile edge) directly in WMMA order.
__device__ __forceinline__ int2_frag fp8_expert_2bit(const uint32_t *tile, int lane) {
  int col = (lane & 7) * 2;
  auto load = [&](int i) {
    if constexpr (UKA_EXL3_NT_STREAMING)
      return __builtin_nontemporal_load(tile + i);
    return tile[i];
  };
  unsigned prev = load((col + 15) & 15);
  unsigned lo = load(col);
  unsigned hi = load(col + 1);
  int shift = 12 - ((lane >> 4) * 4 + (lane & 8));
  int2_frag result{};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    unsigned a = i < 2 ? prev : lo;
    unsigned b = i < 2 ? lo : hi;
    unsigned x = i & 1 ? b >> shift
                       : __builtin_amdgcn_alignbit(a, b, 16 + shift);
    unsigned t = __builtin_amdgcn_sad_u8(uint16_t(x >> 2) * 0x83dcd12du,
                                         0, 0x64006400u);
    asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(t)
        : "v"(uint16_t(x) * 0x83dcd12du), "v"(t));
    // Both MUL1 half FMA constants have their exponents raised by
    // seven. Scaling by weight_scale = 128 is exact for all 1021 sums.
    static_assert(weight_scale == 128.f);
    half2 v = __builtin_elementwise_fma(__builtin_bit_cast(half2, t),
        __builtin_bit_cast(half2, 0x3aee3aeeu),
        __builtin_bit_cast(half2, 0xe531e531u));
    if (i & 1)
      result[i / 2] = __builtin_amdgcn_cvt_pk_fp8_f32(
          float(v[0]), float(v[1]), result[i / 2], true);
    else
      result[i / 2] = __builtin_amdgcn_cvt_pk_fp8_f32(
          float(v[0]), float(v[1]), 0, false);
  }
  return result;
}

// Most hot tasks have fewer than 16 rows. Keep all eight independent
// K slices in one wave, visiting the same k in each slice as the tiled
// kernels. Reducing in slice order avoids the inter-wave LDS round trip.
template <int Rate, int K = 0, int Tiles = 1>
__device__ __forceinline__ void
fp8_expert_tile(const Exl3Matrix &w, const half *x, float *y, int first,
                int end, int nb, uint8_t (&tile)[16][24]) {
  int lane = threadIdx.x, col = lane % 16, base = lane / 16 * 8;
  const int cols = K ? K : w.cols;
  const int rows = K ? (K == 2560 ? 640 : 2560) : w.rows;
  // A weight fragment feeds one or two independent 16-row WMMA tiles.
  // Repeat a live input in unused lanes, but never store inactive rows.
  const uint8_t *arow[Tiles];
#pragma unroll
  for (int m = 0; m < Tiles; ++m) {
    int token = min(first + 16 * m + col, end - 1);
    arow[m] = reinterpret_cast<const uint8_t *>(x + size_t(token) * cols) + base;
  }
  auto tw = static_cast<const uint32_t *>(w.trellis) + nb * (Rate * 4);
  float8 acc[Tiles][8]{};
  // The projection contract requires cols to be a multiple of 128.
#pragma unroll 1
  for (int k = 0; k < cols; k += 128) {
#pragma unroll
    for (int s = 0; s < 8; s += 2) {
      int2_frag a[Tiles][2];
#pragma unroll
      for (int m = 0; m < Tiles; ++m)
#pragma unroll
        for (int j = 0; j < 2; j++)
          __builtin_memcpy(&a[m][j], arow[m] + k + (s + j) * 16,
                           sizeof(a[m][j]));
#pragma unroll
      for (int j = 0; j < 2; j++) {
        auto t = tw + size_t(k / 16 + s + j) * (rows / 16) * (Rate * 4);
        int2_frag b;
        if constexpr (Rate == 4) {
          b = fp8_expert_2bit(t, lane);
        } else {
          fp8_tile<Rate>(t, lane, tile);
          __syncwarp();
          __builtin_memcpy(&b, &tile[col][base], sizeof(b));
        }
#pragma unroll
        for (int m = 0; m < Tiles; ++m)
          acc[m][s + j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
              a[m][j], b, acc[m][s + j]);
        if constexpr (Rate != 4)
          __syncwarp();
      }
    }
  }
#pragma unroll
  for (int m = 0; m < Tiles; ++m) {
    float8 sum{};
#pragma unroll
    for (int s = 0; s < 8; s++)
      sum += acc[m][s];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int r = first + m * 16 + fragment_row(lane, i);
      if (r < end)
        y[size_t(r) * rows + nb * 16 + col] =
            sum[i] *
            *reinterpret_cast<const float *>(x + size_t(r) * cols + cols / 2);
    }
  }
}

template <int Rate, bool GateUp>
__device__ __forceinline__ void
fp8_hot_task(const Exl3Matrix &w, const half *x, float *y, int first,
             int end, int nb, uint8_t (&tile)[16][24]) {
  constexpr int K = GateUp ? 2560 : 640;
  for (; first + 16 < end; first += 32)
    fp8_expert_tile<Rate, K, 2>(w, x, y, first, end, nb, tile);
  if (first < end)
    fp8_expert_tile<Rate, K>(w, x, y, first, end, nb, tile);
}
#endif

// Gate and up can have different bitrates or share the input rotation.
// Give adjacent waves the two projections and select the rate per task.
template <bool GateUp, int Rate = 0>
__global__ void gmoe_wave_fp8(const Exl3Expert *experts, const int32_t *tasks,
                              const int32_t *hdr, int which, const half *x,
                              const half *xu, float *y, float *yu) {
#if defined(__gfx1201__)
  __shared__ uint8_t tile[16][24];
  int nb = GateUp ? blockIdx.x / 2 : blockIdx.x;
  bool up = GateUp && (blockIdx.x & 1);
  for (int ti = blockIdx.y; ti < hdr[kMoeNa]; ti += gridDim.y) {
    const int32_t *t = tasks + ti * 3;
    const Exl3Expert &e = experts[t[0]];
    Exl3Matrix w = GateUp ? (up ? e.up : e.gate) : gmoe_w(experts, t[0], which);
    auto src = up && e.up.suh != e.gate.suh ? xu : x;
    auto dst = up ? yu : y;
    int end = t[1] + t[2];
    if constexpr (Rate) {
      fp8_hot_task<Rate, GateUp>(w, src, dst, t[1], end, nb, tile);
    } else {
      for (int i = t[1]; i < end; i += 16) {
        if (w.bits_x2() == 4)
          fp8_expert_tile<4>(w, src, dst, i, end, nb, tile);
        else if (w.bits_x2() == 5)
          fp8_expert_tile<5>(w, src, dst, i, end, nb, tile);
      }
    }
  }
#endif
}

// fp8 tiled_gemm (m>=16): identical math to tiled_gemm<1,BitsX2,MUL1> with the
// task's (row0,m) replacing (blockIdx.y*16, m). Rate-mismatched tasks exit so
// one launch per bits_x2 covers all experts.
// fp8 tiled_gemm (m>=16): identical math to tiled_gemm<4,BitsX2,MUL1> — one
// LaneCodes decode per k-step feeds up to 4 stacked 16-row tiles of a task
// {g,row0,m<=64}. Per-wave K accumulation is unchanged.
template <int BitsX2, bool WaveLocal>
__global__ void gmoe_tiled_fp8(const Exl3Expert *experts, const int32_t *tasks,
                               const int32_t *hdr, int which, const half *x,
                               float *y) {
#if defined(__gfx1201__)
  for (int ti = blockIdx.y; ti < hdr[kMoeNa]; ti += gridDim.y) {
  const int32_t *t = tasks + ti * 3;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() != BitsX2)
    continue;
  const int first_row = t[1], m_end = t[1] + t[2];
  constexpr int waves = 8;
  // Keep FP8 fragments aligned while distributing rows across more LDS banks.
  constexpr int stride = WaveLocal ? 24 : 16;
  __shared__ union {
    uint8_t tile[waves][16][stride];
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
    if constexpr (WaveLocal)
      __syncwarp();
    else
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
    if constexpr (WaveLocal)
      __syncwarp();
    else
      __syncthreads();
  }
  // Partial sums alias the tiles of all waves.
  if constexpr (WaveLocal)
    __syncthreads();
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
  }
#endif
}

// fp16 tiled_gemm (cold m==16/64 on gfx1151): identical math to the non-fp8
// branch of tiled_gemm<4,BitsX2,MUL1> — one decoded tile per k-step feeds up
// to 4 stacked 16-row tiles of a task {g,row0,m<=64}.
template <int BitsX2, bool WaveLocal = false>
__global__ void gmoe_tiled_h16(const Exl3Expert *experts, const int32_t *tasks,
                               const int32_t *hdr, int chunk, int which,
                               const half *x, float *y,
                               int count_index = kMoeNct) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  for (int ti = blockIdx.y; ti < hdr[count_index]; ti += gridDim.y) {
  const int32_t *t = tasks + ti * 3;
  if (!moe_slot_active(hdr, chunk, t[1]))
    continue;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() != BitsX2 || w.cb != Exl3Codebook::MUL1)
    continue;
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
    if constexpr (WaveLocal)
      __syncwarp();
    else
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
    if constexpr (WaveLocal)
      __syncwarp();
    else
      __syncthreads();
  }
  if constexpr (WaveLocal)
    __syncthreads();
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
  }
#endif
}

// Stages one 16x16 weight tile into shared[n'][k'] via LaneCodes — the same
// states weight() would produce for MUL1 codebooks, read lane-structured
// instead of per-element gathers.
template <int BitsX2, int Stride>
__device__ inline void gmoe_stage_mul1(const Exl3Matrix &w, int k, int nblk,
                                       int lane, half (&tile)[16][Stride]) {
  auto tp = static_cast<const uint32_t *>(w.trellis) +
            (size_t(k / 16) * (w.rows / 16) + nblk) * (BitsX2 * 4);
  LaneCodes<BitsX2> codes(tp, lane);
  for (int j = 0; j < 8; ++j)
    tile[lane / 4 + (j / 4) * 8][lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8] =
        mul1(codes.state(j));
}

template <int BitsX2, int Stride>
__device__ __attribute__((noinline)) void gmoe_stage_mul1_low(
    const Exl3Matrix &w, int k, int nblk, int lane, half (&tile)[16][Stride]) {
  gmoe_stage_mul1<BitsX2>(w, k, nblk, lane, tile);
}

// gemm path: one task per <=64-row chunk {g,row0,m}; each block computes 16
// n-columns x up to 4 stacked 16-row tiles, sharing one decoded weight tile
// per k-step. Per-row math is identical to emitting one 16-row task per tile.
template <bool TuneGfx1151 = false, bool TuneGfx1201 = false>
__global__ void gmoe_gemm(const Exl3Expert *experts, const int32_t *tasks,
                          const int32_t *hdr, int chunk, int which,
                          const half *x, float *y, int skip_min = 0,
                          int skip_max = -1) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  for (int ti = blockIdx.y; ti < hdr[chunk < 0 ? kMoeNb : kMoeNbc];
       ti += gridDim.y) {
  const int32_t *t = tasks + ti * 3;
  if (!moe_slot_active(hdr, chunk, t[1]))
    continue;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() >= skip_min && w.bits_x2() <= skip_max &&
      w.cb == Exl3Codebook::MUL1)
    continue;
  const int r0 = t[1], m_end = t[1] + t[2];
#if defined(__gfx1151__)
  constexpr bool tuned = TuneGfx1151;
#else
  constexpr bool tuned = TuneGfx1201;
#endif
  // A nine-dword stride distributes the decoded columns across LDS banks.
  __shared__ half tile[16][tuned ? 18 : 16];
  int lane = threadIdx.x, col = lane % 16,
      halfbase = lane / 16 * (16 - fragment_size);
  int n = blockIdx.x * 16 + col;
  const bool mul1 = w.cb == Exl3Codebook::MUL1;
  const int rate = w.bits_x2();
  float8 acc[4]{};
  for (int k = 0; k < w.cols; k += 16) {
    auto stage = [&] {
      if (mul1) {
        switch (rate) {
#if defined(__gfx1151__)
          case 2: gmoe_stage_mul1_low<2>(w, k, blockIdx.x, lane, tile); return;
          case 3: gmoe_stage_mul1_low<3>(w, k, blockIdx.x, lane, tile); return;
          case 4: gmoe_stage_mul1_low<4>(w, k, blockIdx.x, lane, tile); return;
          case 5: gmoe_stage_mul1_low<5>(w, k, blockIdx.x, lane, tile); return;
#else
          case 2: gmoe_stage_mul1<2>(w, k, blockIdx.x, lane, tile); return;
          case 3: gmoe_stage_mul1<3>(w, k, blockIdx.x, lane, tile); return;
          case 4: gmoe_stage_mul1<4>(w, k, blockIdx.x, lane, tile); return;
          case 5: gmoe_stage_mul1<5>(w, k, blockIdx.x, lane, tile); return;
#endif
          case 6: gmoe_stage_mul1<6>(w, k, blockIdx.x, lane, tile); return;
          case 7: gmoe_stage_mul1<7>(w, k, blockIdx.x, lane, tile); return;
          case 8: gmoe_stage_mul1<8>(w, k, blockIdx.x, lane, tile); return;
          case 10: gmoe_stage_mul1<10>(w, k, blockIdx.x, lane, tile); return;
          case 14: gmoe_stage_mul1<14>(w, k, blockIdx.x, lane, tile); return;
          case 16: gmoe_stage_mul1<16>(w, k, blockIdx.x, lane, tile); return;
        }
      }
      for (int i = lane; i < 256; i += 32)
        tile[i % 16][i / 16] = weight(w, k + i / 16, blockIdx.x * 16 + i % 16);
    };
    stage();
    // This block consists of one wave. Its wavefront fence orders LDS
    // accesses without the workgroup barrier in the original path.
    if constexpr (tuned)
      __syncwarp();
    else
      __syncthreads();
    fragment b;
    for (int i = 0; i < fragment_size; ++i)
      b[i] = tile[col][halfbase + i];
    for (int rt = 0; rt < 4 && r0 + 16 * rt < m_end; ++rt) {
      const int token = r0 + 16 * rt + col;
      fragment a;
      if constexpr (tuned) {
        a = {};
        if (token < m_end)
          __builtin_memcpy(&a, x + size_t(token) * w.cols + k + halfbase, sizeof(a));
      } else {
        for (int i = 0; i < fragment_size; ++i)
          a[i] = token < m_end ? x[size_t(token) * w.cols + k + halfbase + i]
                               : half(0);
      }
      acc[rt] = wmma(a, b, acc[rt]);
    }
    if constexpr (tuned)
      __syncwarp();
    else
      __syncthreads();
  }
  for (int rt = 0; rt < 4; ++rt)
    for (int i = 0; i < 8; ++i) {
      int row = r0 + 16 * rt + fragment_row(lane, i);
      if (row < m_end)
        y[size_t(row) * w.rows + n] = acc[rt][i];
    }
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
                                const int32_t *hdr, int chunk, int which,
                                int npairs, int kslice,
                                const half *x, float *part) {
  for (int ti = blockIdx.y; ti < hdr[chunk < 0 ? kMoeNf : kMoeNfc];
       ti += gridDim.y) {
  const int32_t *t = tasks + ti * 4;
  if (!moe_slot_active(hdr, chunk, t[1]))
    continue;
  const Exl3Matrix w = gmoe_w(experts, t[0], which);
  if (w.bits_x2() != BitsX2 || w.cb != Exl3Codebook::MUL1)
    continue;
  const int p0 = t[1], m = t[2], c0 = t[3];
  const int k0 = blockIdx.z * kslice, k1 = min(w.cols, k0 + kslice);
  const half *xrows[8];
  for (int p = 0; p < m; ++p)
    xrows[p] = x + size_t(p0 + p) * w.cols;
  const int col0 = blockIdx.x * 128;
  project_rows<BitsX2, Exl3Codebook::MUL1, 8, false, UKA_EXL3_NT_STREAMING>(
      w, xrows, m, k0, k1, [&](int p, float4 v) {
        v = rotate128(v, threadIdx.x);
        const int col = col0 + threadIdx.x * 4;
        float *dst = part + (size_t(blockIdx.z) * npairs + c0 + p) * w.rows + col;
        for (int i = 0; i < 4; ++i)
          dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
      });
  }
}

__global__ void gmoe_fused_reduce(const float *part, const int32_t *cp,
                                  float *y, int splits,
                                  int pstride, int rows,
                                  const int32_t *hdr, int chunk) {
  const int count = hdr[chunk < 0 ? kMoeNc : kMoeNcc];
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count * rows;
       idx += gridDim.x * blockDim.x) {
    const int i = idx / rows, col = idx % rows;
    const int p = cp[i];
    if (!moe_slot_active(hdr, chunk, p))
      continue;
    float acc = 0.f;
    for (int s = 0; s < splits; ++s)
      acc += part[(size_t(s) * pstride + i) * rows + col];
    y[size_t(p) * rows + col] = acc;
  }
}

// Output Hadamard + svh for every non-fused pair (hadamard<false> semantics).
__global__ void gmoe_epilogue(const Exl3Expert *experts, const int32_t *grp,
                              const int32_t *path, const int32_t *hdr,
                              int chunk, int which, float *y, int width) {
  int lo, hi;
  moe_slot_range(hdr, chunk, lo, hi);
  const int lane = threadIdx.x;
  const int col = blockIdx.x * 128 + lane * 4;
  for (int p = lo + blockIdx.y; p < hi; p += gridDim.y) {
    if (path[p] >= 2)
      continue;
    const Exl3Matrix w = gmoe_w(experts, grp[p], which);
    const size_t idx = size_t(p) * width + col;
    float4 v;
    for (int i = 0; i < 4; ++i)
      v[i] = y[idx + i];
    v = rotate128(v, lane);
    auto svh = static_cast<const half *>(w.svh);
    for (int i = 0; i < 4; ++i)
      y[idx + i] = v[i] * float(svh[col + i]);
  }
}

hipError_t launch_exl3_pf_moe_stage(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *hdr, int mode,
    const int32_t *ata, const int32_t *bta, const int32_t *cpa,
    const int32_t *cta, const int32_t *fta,
    int npairs, int n_exp, int which, int rows, int cols,
    const _Float16 *x, _Float16 *xr, float *y, hipStream_t stream,
    int part_id, unsigned gcap, const int32_t *token_src, int rate_x2) {
  // Fused split-K reads pair rows directly, bypassing the indexed prep.
  if (!experts || !grp || !path || !hdr || !x || !xr || !y || rows <= 0 ||
      cols <= 0 || rows % 128 || cols % 128 || (token_src && fta))
    return hipErrorInvalidValue;
  const half *xh = reinterpret_cast<const half *>(x);
  half *xrh = reinterpret_cast<half *>(xr);
  const unsigned capA = unsigned(npairs) / 16 + unsigned(n_exp);
  const unsigned capB = unsigned(n_exp) + unsigned(npairs) / 64 + 8;
  // Task/pair counts live in hdr (device-built or host-written), so grids are
  // bounded caps and kernels grid-stride over the live range — dead slots
  // never spawn blocks.
  const unsigned gt = std::min(capB, gcap);
  const unsigned prep_grid = std::min(unsigned(npairs), 1024u);
  if (token_src)
    gmoe_prep_x<true><<<prep_grid, 256, 0, stream>>>(
        experts, grp, path, hdr, mode, which, xh, xrh, cols, token_src);
  else
    gmoe_prep_x<false><<<prep_grid, 256, 0, stream>>>(
        experts, grp, path, hdr, mode, which, xh, xrh, cols, nullptr);
  if (ata) {
    const unsigned ga = std::min(capA, gcap);
    const dim3 grid(rows / 16, ga);
    if (mode < 0 && moe_prefill_reuse_enabled()) {
      gmoe_wave_fp8<false><<<grid, 32, 0, stream>>>(
          experts, ata, hdr, which, xrh, nullptr, y, nullptr);
    } else {
      gmoe_tiled_fp8<4, false><<<grid, 256, 0, stream>>>(
          experts, ata, hdr, which, xrh, y);
      gmoe_tiled_fp8<5, false><<<grid, 256, 0, stream>>>(
          experts, ata, hdr, which, xrh, y);
    }
  }
  if (cta) {
    const unsigned ga = std::min(capA, gcap);
    gmoe_tiled_h16<4><<<dim3(rows / 16, ga), 256, 0, stream>>>(experts, cta,
                                                              hdr, mode,
                                                              which, xrh, y);
    gmoe_tiled_h16<5><<<dim3(rows / 16, ga), 256, 0, stream>>>(experts, cta,
                                                              hdr, mode,
                                                              which, xrh, y);
  }
  if (bta) {
    static const bool tune_cold_gemm = [] {
      const char *value = getenv("UKA_EXL3_GFX1151_COLD_GEMM");
      return !value || atoi(value) != 0;
    }();
    bool tuned = false;
    if (mode >= 0 && tune_cold_gemm) {
      int device;
      hipDeviceProp_t props;
      auto err = hipGetDevice(&device);
      if (err != hipSuccess)
        return err;
      err = hipGetDeviceProperties(&props, device);
      if (err != hipSuccess)
        return err;
      tuned = !strncmp(props.gcnArchName, "gfx1151", 7);
    }
    const dim3 grid(rows / 16, gt);
    auto launch_fallback = [&](int skip_min, int skip_max) {
      if (tuned)
        gmoe_gemm<true><<<grid, 32, 0, stream>>>(experts, bta, hdr, mode,
                                                 which, xrh, y, skip_min,
                                                 skip_max);
      else if (mode < 0 && moe_prefill_reuse_enabled())
        gmoe_gemm<false, true><<<grid, 32, 0, stream>>>(
            experts, bta, hdr, mode, which, xrh, y, skip_min, skip_max);
      else
        gmoe_gemm<><<<grid, 32, 0, stream>>>(experts, bta, hdr, mode, which,
                                             xrh, y, skip_min, skip_max);
    };
    const bool tiled_any = pf_wmma_enabled() && mode < 0 && cols >= 2048;
    const bool tiled_rate = tiled_any && rate_x2 >= 6 && rate_x2 <= 10;
    if (tiled_any) {
      const dim3 tiled_grid(rows / 16, gt);
      const int bta_count = kMoeNb;
      auto launch_one = [&](auto rate_c) {
        if (moe_prefill_reuse_enabled())
          gmoe_tiled_h16<rate_c.value, true><<<tiled_grid, 256, 0, stream>>>(
              experts, bta, hdr, mode, which, xrh, y, bta_count);
        else
          gmoe_tiled_h16<rate_c.value><<<tiled_grid, 256, 0, stream>>>(
              experts, bta, hdr, mode, which, xrh, y, bta_count);
      };
      if (tiled_rate) {
        if (rate_x2 == 6) launch_one(std::integral_constant<int, 6>{});
        else if (rate_x2 == 7) launch_one(std::integral_constant<int, 7>{});
        else if (rate_x2 == 8) launch_one(std::integral_constant<int, 8>{});
        else if (rate_x2 == 9) launch_one(std::integral_constant<int, 9>{});
        else launch_one(std::integral_constant<int, 10>{});
        launch_fallback(rate_x2, rate_x2);
      } else {
        launch_one(std::integral_constant<int, 6>{});
        launch_one(std::integral_constant<int, 7>{});
        launch_one(std::integral_constant<int, 8>{});
        launch_one(std::integral_constant<int, 9>{});
        launch_one(std::integral_constant<int, 10>{});
        launch_fallback(6, 10);
      }
    } else {
      launch_fallback(0, -1);
    }
  }
  auto err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (fta && cpa) {
    int splits = pick_splits(rows / 128, cols);
    if (const char *e = getenv("UKA_SPLITS"))
      splits = atoi(e) < 1 ? 1 : atoi(e);
    const int kslice = ((cols + splits - 1) / splits + 127) / 128 * 128;
    const unsigned z = (cols + kslice - 1) / kslice;
    // cpa ordinals only ever reach 8*n_exp (each fused slice holds <=8
    // pairs), so partial slabs need not span the whole pair space.
    const int pstride = std::min(npairs, 8 * n_exp);
    float *part = part_id ? moe_buffer2(size_t(z) * pstride * rows)
                          : moe_buffer(size_t(z) * pstride * rows);
    if (!part)
      return hipErrorMemoryAllocation;
    gmoe_fused_rows<4><<<dim3(rows / 128, gt, z), 1024, 0, stream>>>(
        experts, fta, hdr, mode, which, pstride, kslice, xh, part);
    gmoe_fused_rows<5><<<dim3(rows / 128, gt, z), 1024, 0, stream>>>(
        experts, fta, hdr, mode, which, pstride, kslice, xh, part);
    gmoe_fused_reduce<<<std::min((unsigned(npairs) * rows + 255) / 256, 8192u),
                        256, 0, stream>>>(part, cpa, y, z, pstride, rows, hdr,
                                          mode);
  }
  err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  gmoe_epilogue<<<dim3(rows / 128, std::min(unsigned(npairs), 256u)), 32, 0,
                  stream>>>(experts, grp, path, hdr, mode, which, y, rows);
  return hipGetLastError();
}

// ============================================================================
// Fused gate+up prefill MoE stage: same per-pair math as two
// launch_exl3_pf_moe_stage calls (which=0 gate -> y_g, which=1 up -> y_u) but
// the input row is read once in the prep pass and every gemm kernel carries
// dual accumulators so gate and up tiles decode+mma in one launch. When an
// expert's gate.suh == up.suh the rotated inputs are identical: prep skips
// the xr_u row and the gemm kernels reuse the gate fragment.
// ============================================================================

// Per-row rotated-input write shared by gmoe_prep_x2: mode 0 packs fp8 with a
// per-row peak scale (gfx1201), mode 1 writes fp16-rotated halves.
__device__ inline void gmoe_prep_row(int mode, const Exl3Matrix &w, int p,
                                     const half *x, half *xr, int k, int lane,
                                     int wave, int waves) {
  const half *suh = static_cast<const half *>(w.suh);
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
    __syncthreads();
    return;
  }
#endif
  for (int tile = wave; tile * 128 < k; tile += waves) {
    const int col = tile * 128 + lane * 4;
    float4 v;
    for (int i = 0; i < 4; ++i)
      v[i] = float(x[size_t(p) * k + col + i]) * float(suh[col + i]);
    v = rotate128(v, lane);
    for (int i = 0; i < 4; ++i)
      xr[size_t(p) * k + col + i] = v[i];
  }
}

// Fused prep: x read once, both rotations emitted. xr_u[p] is left unwritten
// when gate.suh == up.suh — the fused gemm kernels check the same predicate
// and source the up fragment from xr_g, so stale xr_u bytes are never read.
__global__ void gmoe_prep_x2(const Exl3Expert *experts, const int32_t *grp,
                             const int32_t *path, const int32_t *hdr,
                             int chunk, const half *x, half *xr_g, half *xr_u,
                             int k) {
  int lo, hi;
  moe_slot_range(hdr, chunk, lo, hi);
  for (int p = lo + blockIdx.x; p < hi; p += gridDim.x) {
  const int mode = path[p];
  if (mode >= 2) // 2=fused (no prep), 3=handled per-slice (cold m==16/64)
    continue;
  const Exl3Expert &e = experts[grp[p]];
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int waves = blockDim.x / 32;
  gmoe_prep_row(mode, e.gate, p, x, xr_g, k, lane, wave, waves);
  if (e.up.suh != e.gate.suh)
    gmoe_prep_row(mode, e.up, p, x, xr_u, k, lane, wave, waves);
  }
}

// Fused fp8 tiled_gemm (m>=16): dual accumulators — each decoded weight tile
// feeds up to 4 stacked 16-row tiles of BOTH projections. Per-row acc order
// matches gmoe_tiled_fp8 bitwise; tasks where only one matrix matches BitsX2
// run that side alone, so rate-mismatched (gate,up) pairs stay covered.
template <int BitsX2, bool WaveLocal>
__global__ void gmoe_tiled_fp8_gu(const Exl3Expert *experts,
                                  const int32_t *tasks, const int32_t *hdr,
                                  const half *xg, const half *xu, float *yg,
                                  float *yu) {
#if defined(__gfx1201__)
  for (int ti = blockIdx.y; ti < hdr[kMoeNa]; ti += gridDim.y) {
  const int32_t *t = tasks + ti * 3;
  const Exl3Expert &e = experts[t[0]];
  const bool en_g = e.gate.bits_x2() == BitsX2,
             en_u = e.up.bits_x2() == BitsX2;
  if (!en_g && !en_u)
    continue;
  const int first_row = t[1], m_end = t[1] + t[2];
  constexpr int waves = 8;
  // Keep FP8 fragments aligned while distributing rows across more LDS banks.
  constexpr int stride = WaveLocal ? 24 : 16;
  __shared__ union {
    uint8_t tile[2][waves][16][stride];
    float partial[2][waves][256];
  } lds;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int col = lane % 16, base = lane / 16 * (16 - fragment_size);
  // Named per-matrix state: wq-indexed local arrays (acc[2][4], w[2], xs[2])
  // landed in per-lane scratch; static names keep them in registers.
  float8 accg[4]{}, accu[4]{};
  const half *xg_sel = xg, *xu_sel = e.up.suh == e.gate.suh ? xg : xu;
  auto stage = [&](const Exl3Matrix &wv, uint8_t (*dt)[16][stride], int k) {
    auto tile = static_cast<const uint32_t *>(wv.trellis) +
                (size_t(k / 16) * (wv.rows / 16) + blockIdx.x) * (BitsX2 * 4);
    LaneCodes<BitsX2> codes(tile, lane);
    for (int j = 0; j < 8; ++j) {
      uint16_t state = codes.state(j);
      dt[wave][lane / 4 + (j / 4) * 8]
        [lane % 4 * 2 + j % 2 + (j % 4 / 2) * 8] =
          mul1_lut.code[__builtin_amdgcn_sad_u8(state * 0x83dcd12du, 0, 0)];
    }
  };
  for (int k = wave * 16; k < e.gate.cols; k += waves * 16) {
    if (en_g) stage(e.gate, lds.tile[0], k);
    if (en_u) stage(e.up, lds.tile[1], k);
    if constexpr (WaveLocal)
      __syncwarp();
    else
      __syncthreads();
    auto wmma_rows = [&](const Exl3Matrix &wv, const half *xs,
                         uint8_t (*dt)[16][stride], float8 (&accw)[4], int k) {
      int2_frag b;
      __builtin_memcpy(&b, &dt[wave][col][base], sizeof(b));
      for (int g = 0; g < 4 && first_row + g * 16 < m_end; ++g) {
        int row = first_row + g * 16 + col;
        int2_frag a{};
        if (row < m_end)
          __builtin_memcpy(
              &a,
              reinterpret_cast<const uint8_t *>(xs + size_t(row) * wv.cols) +
                  k + base,
              sizeof(a));
        accw[g] =
            __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, accw[g]);
      }
    };
    if (en_g) wmma_rows(e.gate, xg_sel, lds.tile[0], accg, k);
    if (en_u) wmma_rows(e.up, xu_sel, lds.tile[1], accu, k);
    if constexpr (WaveLocal)
      __syncwarp();
    else
      __syncthreads();
  }
  // Partial sums alias the tiles of all waves.
  if constexpr (WaveLocal)
    __syncthreads();
  auto emit_rows = [&](const Exl3Matrix &wv, const half *xs, float *y,
                       float8 (&accw)[4], float (*part)[256]) {
    for (int g = 0; g < 4 && first_row + g * 16 < m_end; ++g) {
      for (int i = 0; i < 8; ++i)
        part[wave][fragment_row(lane, i) * 16 + col] = accw[g][i];
      __syncthreads();
      float sum = 0;
      for (int j = 0; j < waves; ++j)
        sum += part[j][threadIdx.x];
      int row = first_row + g * 16 + threadIdx.x / 16;
      if (row < m_end) {
        sum *= *reinterpret_cast<const float *>(xs + size_t(row) * wv.cols +
                                                wv.cols / 2);
        y[size_t(row) * wv.rows + blockIdx.x * 16 + threadIdx.x % 16] = sum;
      }
      __syncthreads();
    }
  };
  if (en_g) emit_rows(e.gate, xg_sel, yg, accg, lds.partial[0]);
  if (en_u) emit_rows(e.up, xu_sel, yu, accu, lds.partial[1]);
  }
#endif
}

// Fused gemm path (8..15-row slices): same dual-accumulator scheme as
// gmoe_tiled_fp8_gu for the 32-thread gmoe_gemm shape.
template <bool Tuned>
__global__ void gmoe_gemm_gu(const Exl3Expert *experts, const int32_t *tasks,
                             const int32_t *hdr, int chunk, const half *xg,
                             const half *xu, float *yg, float *yu) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  for (int ti = blockIdx.y; ti < hdr[chunk < 0 ? kMoeNb : kMoeNbc];
       ti += gridDim.y) {
  const int32_t *t = tasks + ti * 3;
  if (!moe_slot_active(hdr, chunk, t[1]))
    continue;
  const Exl3Expert &e = experts[t[0]];
  const int r0 = t[1], m_end = t[1] + t[2];
  constexpr bool tuned = Tuned;
  constexpr int stride = tuned ? 18 : 16;
  __shared__ half tile[2][16][stride];
  int lane = threadIdx.x, col = lane % 16,
      halfbase = lane / 16 * (16 - fragment_size);
  int n = blockIdx.x * 16 + col;
  // Named per-matrix state (not wq-indexed arrays): dynamically indexed local
  // arrays land in per-lane scratch, which dominated this kernel's cost.
  const bool mul1_g = e.gate.cb == Exl3Codebook::MUL1;
  const bool mul1_u = e.up.cb == Exl3Codebook::MUL1;
  const half *xg_sel = xg, *xu_sel = e.up.suh == e.gate.suh ? xg : xu;
  float8 accg[4], accu[4];
  for (int rt = 0; rt < 4; ++rt)
    for (int i = 0; i < 8; ++i) { accg[rt][i] = 0.f; accu[rt][i] = 0.f; }
  auto stage_one = [&](const Exl3Matrix &wv, bool is_mul1, half (&dst)[16][stride], int k) {
    if (is_mul1) {
      switch (wv.bits_x2()) {
        case 2: gmoe_stage_mul1<2>(wv, k, blockIdx.x, lane, dst); break;
        case 3: gmoe_stage_mul1<3>(wv, k, blockIdx.x, lane, dst); break;
        case 4: gmoe_stage_mul1<4>(wv, k, blockIdx.x, lane, dst); break;
        case 5: gmoe_stage_mul1<5>(wv, k, blockIdx.x, lane, dst); break;
        case 6: gmoe_stage_mul1<6>(wv, k, blockIdx.x, lane, dst); break;
        case 7: gmoe_stage_mul1<7>(wv, k, blockIdx.x, lane, dst); break;
        case 8: gmoe_stage_mul1<8>(wv, k, blockIdx.x, lane, dst); break;
        default:
          for (int i = lane; i < 256; i += 32)
            dst[i % 16][i / 16] =
                weight(wv, k + i / 16, blockIdx.x * 16 + i % 16);
      }
      return;
    }
    for (int i = lane; i < 256; i += 32)
      dst[i % 16][i / 16] = weight(wv, k + i / 16, blockIdx.x * 16 + i % 16);
  };
  for (int k = 0; k < e.gate.cols; k += 16) {
    stage_one(e.gate, mul1_g, tile[0], k);
    stage_one(e.up, mul1_u, tile[1], k);
    if constexpr (tuned)
      __syncwarp();
    else
      __syncthreads();
    auto wmma_rows = [&](half (*t)[stride], const half *xs, const Exl3Matrix &wv,
                         float8 (&accw)[4], int k) {
      fragment b;
      for (int i = 0; i < fragment_size; ++i)
        b[i] = t[col][halfbase + i];
      for (int rt = 0; rt < 4 && r0 + 16 * rt < m_end; ++rt) {
        const int token = r0 + 16 * rt + col;
        fragment a;
        for (int i = 0; i < fragment_size; ++i)
          a[i] = token < m_end ? xs[size_t(token) * wv.cols + k + halfbase + i]
                               : half(0);
        accw[rt] = wmma(a, b, accw[rt]);
      }
    };
    wmma_rows(tile[0], xg_sel, e.gate, accg, k);
    wmma_rows(tile[1], xu_sel, e.up, accu, k);
    if constexpr (tuned)
      __syncwarp();
    else
      __syncthreads();
  }
  auto emit_rows = [&](const Exl3Matrix &wv, float *y, float8 (&accw)[4]) {
    for (int rt = 0; rt < 4; ++rt)
      for (int i = 0; i < 8; ++i) {
        int row = r0 + 16 * rt + fragment_row(lane, i);
        if (row < m_end)
          y[size_t(row) * wv.rows + n] = accw[rt][i];
      }
  };
  emit_rows(e.gate, yg, accg);
  emit_rows(e.up, yu, accu);
  }
#endif
}

// Fused small-slice path (m<8): both projections' split partials in one
// launch; each part slab keeps gmoe_fused_rows' layout so the paired reduce
// below is bitwise identical.
template <int BitsX2>
__global__ void gmoe_fused_rows_gu(const Exl3Expert *experts,
                                   const int32_t *tasks, const int32_t *hdr,
                                   int chunk, int npairs, int kslice,
                                   const half *x, float *part_g,
                                   float *part_u) {
  for (int ti = blockIdx.y; ti < hdr[chunk < 0 ? kMoeNf : kMoeNfc];
       ti += gridDim.y) {
  const int32_t *t = tasks + ti * 4;
  if (!moe_slot_active(hdr, chunk, t[1]))
    continue;
  const Exl3Expert &e = experts[t[0]];
  const int p0 = t[1], m = t[2], c0 = t[3];
  const int k0 = blockIdx.z * kslice;
  for (int wq = 0; wq < 2; ++wq) {
    const Exl3Matrix w = wq ? e.up : e.gate;
    if (w.bits_x2() != BitsX2 || w.cb != Exl3Codebook::MUL1)
      continue;
    const int k1 = min(w.cols, k0 + kslice);
    const half *xrows[8];
    for (int p = 0; p < m; ++p)
      xrows[p] = x + size_t(p0 + p) * w.cols;
    const int col0 = blockIdx.x * 128;
    float *part = wq ? part_u : part_g;
    project_rows<BitsX2, Exl3Codebook::MUL1, 8, false, UKA_EXL3_NT_STREAMING>(
        w, xrows, m, k0, k1, [&](int p, float4 v) {
          v = rotate128(v, threadIdx.x);
          const int col = col0 + threadIdx.x * 4;
          float *dst = part + (size_t(blockIdx.z) * npairs + c0 + p) * w.rows + col;
          for (int i = 0; i < 4; ++i)
            dst[i] = v[i] * float(static_cast<const half *>(w.svh)[col + i]);
        });
  }
  }
}

// Paired counterpart of gmoe_fused_reduce: sums both slabs in one pass.
__global__ void gmoe_fused_reduce_gu(const float *part_g, const float *part_u,
                                     const int32_t *cp, float *yg, float *yu,
                                     int splits, int pstride, int rows,
                                     const int32_t *hdr, int chunk) {
  const int count = hdr[chunk < 0 ? kMoeNc : kMoeNcc];
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count * rows;
       idx += gridDim.x * blockDim.x) {
    const int i = idx / rows, col = idx % rows;
    const int p = cp[i];
    if (!moe_slot_active(hdr, chunk, p))
      continue;
    float acc_g = 0.f, acc_u = 0.f;
    for (int s = 0; s < splits; ++s) {
      acc_g += part_g[(size_t(s) * pstride + i) * rows + col];
      acc_u += part_u[(size_t(s) * pstride + i) * rows + col];
    }
    yg[size_t(p) * rows + col] = acc_g;
    yu[size_t(p) * rows + col] = acc_u;
  }
}

hipError_t launch_exl3_pf_moe_stage_gu(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *hdr, int mode,
    const int32_t *ata, const int32_t *bta, const int32_t *cpa,
    const int32_t *fta,
    int npairs, int n_exp, int rows, int cols,
    const _Float16 *x, _Float16 *xr_g, _Float16 *xr_u,
    float *y_g, float *y_u, hipStream_t stream,
    int part_id, unsigned gcap) {
  if (!experts || !grp || !path || !hdr || !x || !xr_g || !xr_u || !y_g ||
      !y_u || rows <= 0 || cols <= 0 || rows % 128 || cols % 128)
    return hipErrorInvalidValue;
  const half *xh = reinterpret_cast<const half *>(x);
  half *xrg = reinterpret_cast<half *>(xr_g);
  half *xru = reinterpret_cast<half *>(xr_u);
  const unsigned capA = unsigned(npairs) / 16 + unsigned(n_exp);
  const unsigned capB = unsigned(n_exp) + unsigned(npairs) / 64 + 8;
  const unsigned gt = std::min(capB, gcap);
  gmoe_prep_x2<<<std::min(unsigned(npairs), 1024u), 256, 0, stream>>>(
      experts, grp, path, hdr, mode, xh, xrg, xru, cols);
  if (ata) {
    const unsigned ga = std::min(capA, gcap);
    const dim3 grid(rows / 16, ga);
    if (mode < 0 && moe_prefill_reuse_enabled()) {
      gmoe_wave_fp8<true><<<dim3(rows / 8, ga), 32, 0, stream>>>(
          experts, ata, hdr, 0, xrg, xru, y_g, y_u);
    } else {
      gmoe_tiled_fp8_gu<4, false><<<grid, 256, 0, stream>>>(
          experts, ata, hdr, xrg, xru, y_g, y_u);
      gmoe_tiled_fp8_gu<5, false><<<grid, 256, 0, stream>>>(
          experts, ata, hdr, xrg, xru, y_g, y_u);
    }
  }
  if (bta) {
    const dim3 grid(rows / 16, gt);
    if (mode < 0 && moe_prefill_reuse_enabled())
      gmoe_gemm_gu<true><<<grid, 32, 0, stream>>>(
          experts, bta, hdr, mode, xrg, xru, y_g, y_u);
    else
      gmoe_gemm_gu<false><<<grid, 32, 0, stream>>>(
          experts, bta, hdr, mode, xrg, xru, y_g, y_u);
  }
  auto err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  if (fta && cpa) {
    int splits = pick_splits(rows / 128, cols);
    if (const char *e = getenv("UKA_SPLITS"))
      splits = atoi(e) < 1 ? 1 : atoi(e);
    const int kslice = ((cols + splits - 1) / splits + 127) / 128 * 128;
    const unsigned z = (cols + kslice - 1) / kslice;
    const int pstride = std::min(npairs, 8 * n_exp);
    float *part = part_id ? moe_buffer2(size_t(z) * 2 * pstride * rows)
                          : moe_buffer(size_t(z) * 2 * pstride * rows);
    if (!part)
      return hipErrorMemoryAllocation;
    float *part_u = part + size_t(z) * pstride * rows;
    gmoe_fused_rows_gu<4><<<dim3(rows / 128, gt, z), 1024, 0, stream>>>(
        experts, fta, hdr, mode, pstride, kslice, xh, part, part_u);
    gmoe_fused_rows_gu<5><<<dim3(rows / 128, gt, z), 1024, 0, stream>>>(
        experts, fta, hdr, mode, pstride, kslice, xh, part, part_u);
    gmoe_fused_reduce_gu<<<std::min((unsigned(npairs) * rows + 255) / 256,
                                    8192u), 256, 0, stream>>>(
        part, part_u, cpa, y_g, y_u, z, pstride, rows, hdr, mode);
  }
  err = hipGetLastError();
  if (err != hipSuccess)
    return err;
  gmoe_epilogue<<<dim3(rows / 128, std::min(unsigned(npairs), 256u)), 32, 0,
                  stream>>>(experts, grp, path, hdr, mode, 0, y_g, rows);
  gmoe_epilogue<<<dim3(rows / 128, std::min(unsigned(npairs), 256u)), 32, 0,
                  stream>>>(experts, grp, path, hdr, mode, 1, y_u, rows);
  return hipGetLastError();
}

// One block per hot pair, one wave per 128-channel Hadamard. Apply both
// output rotations here. Keep the FP16 rounding between SwiGLU
// and the down rotation, including its position before multiplication.
__global__ void gmoe_activate_down_fp8(const Exl3Expert *experts,
                                       const int32_t *grp, const int32_t *hdr,
                                       const float *gate, const float *up,
                                       half *packed) {
#if defined(__gfx1201__)
  const int p = hdr[kMoePc] + blockIdx.x;
  if (p >= hdr[kMoeP])
    return;
  constexpr int width = 640;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int col = threadIdx.x * 4;
  const size_t row = size_t(p) * width;
  const auto &e = experts[grp[p]];
  auto rotate = [&](const float *x, const void *scale) {
    float4 v;
    __builtin_memcpy(&v, x + row + col, sizeof(v));
    v = rotate128(v, lane);
    for (int i = 0; i < 4; i++)
      v[i] *= float(static_cast<const half *>(scale)[col + i]);
    return v;
  };
  auto g = rotate(gate, e.gate.svh);
  auto u = rotate(up, e.up.svh);
  float4 v;
  for (int i = 0; i < 4; i++) {
    float activation = moe_silu_f(g[i]) * u[i];
    // Force the same binary32 rounding as the unfused activation store
    // before conversion to binary16, including exact halfway cases.
    asm("" : "+v"(activation));
    half h = half(activation);
    v[i] = float(h) * float(static_cast<const half *>(e.down.suh)[col + i]);
  }
  v = rotate128(v, lane);
  __shared__ float maxima[width / 128];
  float peak = 0;
  for (int i = 0; i < 4; i++)
    peak = fmaxf(peak, fabsf(v[i]));
  for (int bit = 16; bit; bit /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, bit, 32));
  if (!lane)
    maxima[wave] = peak;
  __syncthreads();
  peak = 0;
  for (float m : maxima)
    peak = fmaxf(peak, m);
  float scale = peak ? peak / 448.f : 1.f;
  auto *dst = reinterpret_cast<uint8_t *>(packed + row);
  if (!threadIdx.x)
    *reinterpret_cast<float *>(dst + width) = scale / weight_scale;
  v /= scale;
  int pair = __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0, false);
  int quad = __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], pair, true);
  __builtin_memcpy(dst + col, &quad, sizeof(quad));
#endif
}


// Consume both raw projections and reuse the gate scratch for down.
hipError_t launch_exl3_pf_moe_fp8_hot(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *hdr, const int32_t *ata, int pairs, const _Float16 *x,
    _Float16 *xr, _Float16 *xr_up, float *gate, float *up, float *y,
    hipStream_t stream, int uniform_rate_x2) {
  if (!experts || !grp || !path || !hdr || !ata || pairs <= 0 || !x ||
      !xr || !xr_up || !gate || !up || !y)
    return hipErrorInvalidValue;
  const unsigned cap = 128;
  constexpr int hidden = 2560, width = 640;
  gmoe_prep_x2<<<std::min(unsigned(pairs), 1024u), 256, 0, stream>>>(
      experts, grp, path, hdr, -1, x, xr, xr_up, hidden);
  auto project = [&]<int Rate>() {
    gmoe_wave_fp8<true, Rate><<<dim3(width / 8, cap), 32, 0, stream>>>(
        experts, ata, hdr, 0, xr, xr_up, gate, up);
    gmoe_activate_down_fp8<<<pairs, width / 4, 0, stream>>>(
        experts, grp, hdr, gate, up, xr);
    gmoe_wave_fp8<false, Rate><<<dim3(hidden / 16, cap), 32, 0, stream>>>(
        experts, ata, hdr, 2, xr, nullptr, y, nullptr);
  };
  if (uniform_rate_x2 == 4)
    project.template operator()<4>();
  else if (uniform_rate_x2 == 5)
    project.template operator()<5>();
  else
    project.template operator()<0>();
  gmoe_epilogue<<<dim3(hidden / 128, 256), 32, 0, stream>>>(
      experts, grp, path, hdr, -1, 2, y, hidden);
  return hipGetLastError();
}


// ============================================================================
// Device-side routing-table build for prefill MoE. Replaces the host bucket
// loop + task emission + hipEventSynchronize/H2D: kernels read the router
// top-k rows and emit the same meta layout the host would write, so every
// downstream stage stays bitwise identical. Two ordering invariants carry
// the bit-exactness: intra-bucket slot order = the host's (token, j) scan
// order, and each token's m_list = expert-ascending slot append order.
// scratch ints: ecnt[n_exp] | vc[mt] | srec[16*n_exp] | slot[mp]
// srec fields per expert: 0 p0, 1 m, 2 g (-1 = per-slice path3), 3 mpath,
// 4 hot, 5 ata, 6 bta, 7 cpa, 8 fta, 9 cbta, 10 ccpa, 11 cta, 12 cfta bases.

// Each component packs two inclusive prefixes. Even the row counters fit
// in 16 bits (1024 tokens, at most 16 experts per token).
struct RouteTotals {
  unsigned rows, hot, cold, cost;
  __device__ void add(RouteTotals rhs) {
    rows += rhs.rows;
    hot += rhs.hot;
    cold += rhs.cold;
    cost += rhs.cost;
  }
  __device__ RouteTotals scan(int lane) const {
    RouteTotals v = *this;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      RouteTotals a{__shfl_up(v.rows, d, 32), __shfl_up(v.hot, d, 32),
                    __shfl_up(v.cold, d, 32), __shfl_up(v.cost, d, 32)};
      if (lane >= d) v.add(a);
    }
    return v;
  }
};

// Build both expert-major ranges and token offsets in a single workgroup.
// Cold rows precede hot rows. Compact expert indices use the reverse order.
__global__ void moe_rt_prefix(const int32_t *rids, int k, int fT, int n_exp,
                               const int32_t *hot_slot, const Exl3Expert *exp_src,
                               int32_t *srec, int32_t *off, int32_t *hdr_d,
                               int32_t *hdr_p, bool mixed_wmma) {
  __shared__ int counts[1024], split;
  __shared__ RouteTotals sums[32];
  int i = threadIdx.x, lane = i % 32, wave = i / 32;
  int waves = blockDim.x / 32;
  counts[i] = 0;
  if (!i) split = 0;
  __syncthreads();
  unsigned valid = 0;
  if (i < fT) {
    for (int j = 0; j < k; ++j) {
      unsigned e = rids[i * k + j];
      if (e < unsigned(n_exp)) {
        atomicAdd(&counts[e], 1);
        ++valid;
      }
    }
  }
  __syncthreads();
  unsigned m = counts[i], tasks = (m + 63) / 64;
  bool hot = m && hot_slot[i] >= 0;
  bool cold = m && !hot;
  bool grouped = cold;
  if (cold && !mixed_wmma) {
    auto supported = [](const Exl3Matrix &w) {
      return w.cb == Exl3Codebook::MUL1 &&
             (w.bits_x2() == 4 || w.bits_x2() == 5);
    };
    const auto &e = exp_src[i];
    grouped = supported(e.gate) && supported(e.up) && supported(e.down);
  }
  unsigned cost = cold ? 1 + unsigned(m >= 8) : 0;
  // Rows: cold | hot. Hot/cold: groups | tasks. Cost: cold work | pairs.
  RouteTotals local{hot ? m << 16 : m, hot ? 1 + (tasks << 16) : 0,
                    grouped ? 1 + (tasks << 16) : 0, cost + (valid << 16)};
  RouteTotals p = local.scan(lane);
  if (lane == 31) sums[wave] = p;
  __syncthreads();
  if (wave == 0) {
    RouteTotals a = lane < waves ? sums[lane] : RouteTotals{};
    a = a.scan(lane);
    if (lane < waves) sums[lane] = a;
  }
  __syncthreads();
  RouteTotals total = sums[waves - 1];
  if (wave) p.add(sums[wave - 1]);
  int pc = total.rows & 65535, ph = total.rows >> 16;
  int gh = total.hot & 65535;
  if (i < fT) off[i] = (p.cost >> 16) - valid;
  if (i < n_exp) {
    int32_t *r = srec + i * 16;
    r[1] = m;
    if (hot) {
      r[0] = pc + (p.rows >> 16) - m;
      r[2] = (p.hot & 65535) - 1;
      r[3] = mixed_wmma ? 1 : 0;
      r[4] = 1;
      r[mixed_wmma ? 6 : 5] = (p.hot >> 16) - tasks;
    } else if (cold) {
      r[0] = (p.rows & 65535) - m;
      r[2] = grouped ? gh + int(p.cold & 65535) - 1 : -1;
      r[3] = grouped ? 1 : 3;
      r[4] = 0;
      if (grouped) r[9] = (p.cold >> 16) - tasks;
      // First boundary crossing half the cold work, strictly inside [0,pc).
      unsigned work = total.cost & 65535, done = p.cost & 65535;
      unsigned target = max(1u, work / 2);
      if (done - cost < target && done >= target && done < work)
        split = p.rows & 65535;
    }
  }
  __syncthreads();
  if (!i) {
    int n = total.hot >> 16;
    int hdr[13] = {pc, ph, mixed_wmma ? 0 : n, mixed_wmma ? n : 0, 0, 0,
                   int(total.cold >> 16), 0, 0, 0, split, pc + ph,
                   gh + int(total.cold & 65535)};
    off[fT] = pc + ph;
#pragma unroll
    for (int j = 0; j < 13; j++) {
      hdr_d[j] = hdr[j];
      if (hdr_p) hdr_p[j] = hdr[j];
    }
  }
}


__global__ void moe_rt_count(const int32_t *__restrict__ rids, int k,
                             int n_exp, int32_t *__restrict__ ecnt,
                             int32_t *__restrict__ vc) {
  const int t = blockIdx.x, j = threadIdx.x;
  int c = 0;
  if (j < k) {
    const int e = rids[t * k + j];
    if (e >= 0 && e < n_exp) {
      atomicAdd(&ecnt[e], 1);
      c = 1;
    }
  }
  c = __syncthreads_count(c);
  if (j == 0)
    vc[t] = c;
}

// Single-thread scan: assigns slice p0s (cold in eid order into [0,pc), hot
// into [pc,P)), per-slice mpath (hot grouped always; cold falls back to
// path3 per-slice dispatch when mixed WMMA is disabled), task-list
// ordinal bases, the compact g numbering (hot slices first, then cold —
// same as the host), the two-chunk split boundary, and the hdr.
__global__ void moe_rt_scan(const int32_t *__restrict__ ecnt,
                            const int32_t *__restrict__ hot_slot,
                            const Exl3Expert *__restrict__ exp_src, int n_exp,
                            int32_t *__restrict__ srec,
                            int32_t *__restrict__ hdr_d,
                            int32_t *__restrict__ hdr_p, bool mixed_wmma) {
  int pc = 0, ph = 0;
  for (int e = 0; e < n_exp; ++e) {
    const int m = ecnt[e];
    if (!m)
      continue;
    if (hot_slot[e] >= 0)
      ph += m;
    else
      pc += m;
  }
  int coff = 0;
  for (int e = 0; e < n_exp; ++e) {
    const int m = ecnt[e];
    int32_t *r = srec + e * 16;
    r[1] = m;
    if (!m || hot_slot[e] >= 0)
      continue;
    r[0] = coff;
    coff += m;
  }
  int hoff = pc, nA = 0, nB = 0, nC = 0, nF = 0, g = 0;
  for (int e = 0; e < n_exp; ++e) {
    const int m = ecnt[e];
    if (!m || hot_slot[e] < 0)
      continue;
    int32_t *r = srec + e * 16;
    r[0] = hoff;
    hoff += m;
    // mpath must not depend on m: the ASAP micro-batch split halves slice
    // sizes and the paths carry different input precision (fp8 pack vs fp16
    // vs fp32 fused) — any size-based choice breaks bitwise parity.
    r[2] = g++;
    r[3] = mixed_wmma ? 1 : 0;
    r[4] = 1;
    int& count = mixed_wmma ? nB : nA;
    r[mixed_wmma ? 6 : 5] = count;
    count += (m + 63) / 64;
  }
  // Cold grouped slices use 64-row GEMM tasks. The legacy mixed-rate
  // fallback is path 3. Both builders keep grouped precision split-invariant.
  int nBc = 0, nCc = 0, nCt = 0, nFc = 0, ccost = 0, cacc = 0, sp = 0;
  for (int e = 0; e < n_exp; ++e) {
    const int m = ecnt[e];
    if (!m || hot_slot[e] >= 0)
      continue;
    ccost += m >= 8 ? 2 : 1;
  }
  for (int e = 0; e < n_exp; ++e) {
    const int m = ecnt[e];
    if (!m || hot_slot[e] >= 0)
      continue;
    int32_t *r = srec + e * 16;
    const Exl3Expert &x = exp_src[e];
    const bool mul1 = x.gate.cb == Exl3Codebook::MUL1 &&
                      x.up.cb == Exl3Codebook::MUL1 &&
                      x.down.cb == Exl3Codebook::MUL1;
    const bool r45 = (x.gate.bits_x2() == 4 || x.gate.bits_x2() == 5) &&
                     (x.up.bits_x2() == 4 || x.up.bits_x2() == 5) &&
                     (x.down.bits_x2() == 4 || x.down.bits_x2() == 5);
    const int wgt = m >= 8 ? 2 : 1;
    if (!sp && ccost > 0 && cacc >= ccost / 2 && cacc > 0)
      sp = r[0];
    cacc += wgt;
    const int mpath = (mixed_wmma || (mul1 && r45)) ? 1 : 3;
    if (mpath == 3) {
      r[2] = -1;
      r[3] = 3;
      continue;
    }
    r[2] = g++;
    r[3] = mpath;
    r[4] = 0;
    r[9] = nBc;
    nBc += (m + 63) / 64;
  }
  const int hdr[13] = {pc, ph, nA, nB, nC, nF, nBc, nCc, nCt, nFc,
                       sp, pc + ph, g};
  for (int i = 0; i < 13; ++i) {
    hdr_d[i] = hdr[i];
    if (hdr_p)
      hdr_p[i] = hdr[i];
  }
}

// Per-expert fill: bucket pairs into the slice's slots preserving (token, j)
// scan order, write grp/path, emit the slice's task records, and copy the
// expert table entry into the device's compact table.
template <bool DirectList>
__global__ void moe_rt_fill(const int32_t *__restrict__ rids,
                            const float *__restrict__ rw, int k, int fT,
                            const Exl3Expert *__restrict__ exp_src,
                            const int32_t *__restrict__ srec,
                            int32_t *__restrict__ meta_d,
                            int32_t *__restrict__ meta_p,
                            Exl3Expert *__restrict__ exp_d,
                            Exl3Expert *__restrict__ exp_p, Exl3MoeMeta lay,
                            int32_t *__restrict__ slot) {
  const int e = blockIdx.x;
  const int32_t *b = srec + e * 16;
  const int m = b[1];
  if (!m)
    return;
  const int p0 = b[0], g = b[2], mpath = b[3];
  const bool hot = b[4] != 0;
  __shared__ int32_t s_pre[256];
  int32_t acc = 0;
  for (int t0 = 0; t0 < fT; t0 += 256) {
    const int t = t0 + threadIdx.x;
    int cnt = 0;
    if (t < fT)
      for (int j = 0; j < k; ++j)
        cnt += rids[t * k + j] == e;
    s_pre[threadIdx.x] = cnt;
    __syncthreads();
    for (int d = 1; d < 256; d <<= 1) {
      const int v = threadIdx.x >= unsigned(d) ? s_pre[threadIdx.x - d] : 0;
      __syncthreads();
      s_pre[threadIdx.x] += v;
      __syncthreads();
    }
    if (t < fT) {
      int pos = acc + s_pre[threadIdx.x] - cnt;
      for (int j = 0; j < k; ++j)
        if (rids[t * k + j] == e) {
          meta_d[lay.o_src() + p0 + pos] = t;
          reinterpret_cast<float *>(meta_d)[lay.o_w() + p0 + pos] = rw[t * k + j];
          if constexpr (DirectList) {
            // Stable expert rank within this token, including duplicate IDs.
            int rank = 0;
            for (int u = 0; u < k; ++u) {
              const int other = rids[t * k + u];
              rank += (unsigned(other) < unsigned(e)) || (other == e && u < j);
            }
            meta_d[lay.o_list() + meta_d[lay.o_off() + t] + rank] = p0 + pos;
          } else {
            slot[t * k + j] = p0 + pos;
          }
          ++pos;
        }
    }
    acc += s_pre[255];
    __syncthreads();
  }
  int32_t *md = hot ? meta_d : meta_p;
  for (int i = threadIdx.x; i < m; i += blockDim.x) {
    md[lay.o_grp() + p0 + i] = g;
    md[lay.o_path() + p0 + i] = mpath;
  }
  if (threadIdx.x == 0) {
    if (hot) {
      if (mpath == 0) {
        for (int r = 0, i = 0; r < m; r += 64, ++i) {
          int32_t *t = md + lay.o_ata() + (b[5] + i) * 3;
          t[0] = g; t[1] = p0 + r; t[2] = min(64, m - r);
        }
      } else if (mpath == 1) {
        for (int r = 0, i = 0; r < m; r += 64, ++i) {
          int32_t *t = md + lay.o_bta() + (b[6] + i) * 3;
          t[0] = g; t[1] = p0 + r; t[2] = min(64, m - r);
        }
      } else {
        int32_t *t = md + lay.o_fta() + b[8] * 4;
        t[0] = g; t[1] = p0; t[2] = m; t[3] = b[7];
        for (int p = 0; p < m; ++p)
          md[lay.o_cpa() + b[7] + p] = p0 + p;
      }
    } else if (mpath == 1) {
      for (int r = 0, i = 0; r < m; r += 64, ++i) {
        int32_t *t = md + lay.o_cbta() + (b[9] + i) * 3;
        t[0] = g; t[1] = p0 + r; t[2] = min(64, m - r);
      }
    }
  }
  if (g >= 0) {
    const int32_t *s = reinterpret_cast<const int32_t *>(exp_src + e);
    int32_t *d = reinterpret_cast<int32_t *>((hot ? exp_d : exp_p) + g);
    for (int i = threadIdx.x; i < int(sizeof(Exl3Expert) / sizeof(int32_t));
         i += blockDim.x)
      d[i] = s[i];
  }
}

// Per-token pair lists: m_off = exclusive prefix of per-token counts, then
// each token's slots appended in expert-ascending order — the same sequence
// the host loop produces, so scatter accumulation stays bitwise identical.
__global__ void moe_rt_toklist(const int32_t *__restrict__ rids,
                               const int32_t *__restrict__ vc,
                               const int32_t *__restrict__ slot, int k,
                               int fT, int n_exp, int32_t *__restrict__ meta_d,
                               Exl3MoeMeta lay) {
  __shared__ int32_t s_off[1025];
  if (threadIdx.x == 0) {
    int a = 0;
    for (int t = 0; t < fT; ++t) {
      s_off[t] = a;
      a += vc[t];
    }
    s_off[fT] = a;
    meta_d[lay.o_off() + fT] = a;
  }
  __syncthreads();
  for (int t = threadIdx.x; t < fT; t += blockDim.x) {
    meta_d[lay.o_off() + t] = s_off[t];
    int ev[16], sv[16], n = 0;
    for (int j = 0; j < k; ++j) {
      const int e = rids[t * k + j];
      if (e >= 0 && e < n_exp) {
        ev[n] = e;
        sv[n] = slot[t * k + j];
        ++n;
      }
    }
    for (int a = 1; a < n; ++a) {
      const int e_ = ev[a], s_ = sv[a];
      int b = a - 1;
      for (; b >= 0 && ev[b] > e_; --b) {
        ev[b + 1] = ev[b];
        sv[b + 1] = sv[b];
      }
      ev[b + 1] = e_;
      sv[b + 1] = s_;
    }
    for (int a = 0; a < n; ++a)
      meta_d[lay.o_list() + s_off[t] + a] = sv[a];
  }
}

hipError_t launch_exl3_moe_meta_build(
    const int32_t *rids, const float *rw, int fT, int k_used, int n_exp,
    const int32_t *hot_slot, const Exl3Expert *exp_src,
    int32_t *meta_d, int32_t *meta_p,
    Exl3Expert *exp_d, Exl3Expert *exp_p,
    int32_t *scratch, Exl3MoeMeta lay, hipStream_t stream,
    bool mixed_wmma) {
  if (fT <= 0 || k_used <= 0 || fT > 1024 || k_used > 16)
    return hipErrorInvalidValue;
  int32_t *ecnt = scratch;
  int32_t *vc = ecnt + n_exp;
  int32_t *srec = vc + lay.mt;
  int32_t *slot = srec + 16 * n_exp;
  if (n_exp > 0 && n_exp <= 1024) {
    const unsigned threads = (std::max(n_exp, fT) + 31) / 32 * 32;
    moe_rt_prefix<<<1, threads, 0, stream>>>(
        rids, k_used, fT, n_exp, hot_slot, exp_src, srec, meta_d + lay.o_off(),
        meta_d + lay.o_hdr(), meta_p ? meta_p + lay.o_hdr() : nullptr, mixed_wmma);
    moe_rt_fill<true><<<n_exp, 256, 0, stream>>>(rids, rw, k_used, fT, exp_src, srec,
                                                meta_d, meta_p, exp_d, exp_p, lay, nullptr);
    return hipGetLastError();
  }
  auto cleared = hipMemsetAsync(ecnt, 0, size_t(n_exp) * sizeof(int32_t), stream);
  if (cleared != hipSuccess) return cleared;
  moe_rt_count<<<fT, 32, 0, stream>>>(rids, k_used, n_exp, ecnt, vc);
  moe_rt_scan<<<1, 1, 0, stream>>>(ecnt, hot_slot, exp_src, n_exp, srec,
                                   meta_d + lay.o_hdr(),
                                   meta_p ? meta_p + lay.o_hdr() : nullptr, mixed_wmma);
  moe_rt_fill<false><<<n_exp, 256, 0, stream>>>(rids, rw, k_used, fT, exp_src, srec,
                                         meta_d, meta_p, exp_d, exp_p, lay,
                                         slot);
  moe_rt_toklist<<<1, 256, 0, stream>>>(rids, vc, slot, k_used, fT, n_exp,
                                        meta_d, lay);
  return hipGetLastError();
}

// Pre-grow the per-device scratch before HIP graph capture: any realloc
// inside capture (or after pointers were baked into captured kernels) would
// leave graphs replaying into a stale/moved allocation.
void exl3_moe_reserve(size_t floats) { (void)moe_buffer(floats); }
hipError_t exl3_moe_reserve2(size_t floats) {
  if (!moe_buffer2(floats)) return hipErrorMemoryAllocation;
  // A native helper can first enter the persistent path during tree capture.
  // Its queue needs a synchronous, one-time zero before recording begins.
  if (grouped_moe_persistent_enabled(true) && !moe_persistent_queue())
    return hipErrorMemoryAllocation;
  return hipSuccess;
}

hipError_t launch_exl3_verify_argmax(Exl3Matrix w, const _Float16 *x,
                                     _Float16 *rotated, int m,
                                     const uint8_t *ban_mask, float ban_penalty,
                                     const uint32_t *tok_hist,
                                     float repeat_penalty, int32_t *out_ids,
                                     hipStream_t s) {
  if (!valid_projection(w) || !x || !rotated || x == rotated || !out_ids)
    return hipErrorInvalidValue;
  if (m < 2 || m > 16 || w.cb != Exl3Codebook::MUL1 || w.bits_x2() != 12 ||
      w.cols != 2560 || pick_splits(w.rows / 128, w.cols) != 1 ||
      getenv("UKA_SPLITS"))
    return hipErrorNotSupported;
  if (const auto status = verify_device(); status != hipSuccess) return status;
  const int tiles = w.rows / 128;
  auto *part = kernels::lmhead_partials(size_t(m) * tiles);
  if (!part)
    return hipErrorMemoryAllocation;
  hadamard<true><<<dim3(w.cols / 128, m), 32, 0, s>>>(
      x, static_cast<const half *>(w.suh), rotated, nullptr, w.cols);
  auto launch = [&]<int Rows>() {
    constexpr int waves = verify_head_waves<Rows>;
    verify_head<Rows><<<tiles, 32 * waves, 0, s>>>(
        w, rotated, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, m);
  };
  if (m <= 4)
    launch.template operator()<4>();
  else if (m <= 8)
    launch.template operator()<8>();
  else
    launch.template operator()<16>();
  kernels::launch_lmhead_argmax_reduce(part, tiles, m, out_ids, s);
  return hipGetLastError();
}

// Fused LM-head + exact argmax (greedy): the logits are never materialized.
// Emits per-(128-col tile, token) (value, index) partials from the fused<>
// epilogue, then reduces them. Requires the unsplit GEMV path (z == 1);
// returns hipErrorNotSupported when a K split would be used so the caller can
// fall back to launch_exl3_gemv_f16 + a separate argmax.
hipError_t launch_exl3_lmhead_argmax(Exl3Matrix w, const _Float16 *x, int m,
                                     const uint8_t *ban_mask, float ban_penalty,
                                     const uint32_t *tok_hist,
                                     float repeat_penalty, int32_t *out_ids,
                                     hipStream_t s) {
  if (!valid_projection(w) || !x || !out_ids || m < 1 || m > 8)
    return hipErrorInvalidValue;
  int splits = pick_splits(w.rows / 128, w.cols);
  if (const char *e = getenv("UKA_SPLITS"))
    splits = atoi(e) < 1 ? 1 : atoi(e);
  int kslice = ((w.cols + splits - 1) / splits + 127) / 128 * 128;
  unsigned z = (w.cols + kslice - 1) / kslice;
  if (z != 1)
    return hipErrorNotSupported;
  const int nbx = w.rows / 128;
  kernels::LmhPart *part = kernels::lmhead_partials(size_t(m) * nbx);
  if (!part)
    return hipErrorMemoryAllocation;
  auto go = [&]<Exl3Codebook CB>() {
    dispatch_rate(w.bits_x2(), [&]<int Rate>() {
      auto launch_rows = [&]<int Rows>() {
        fused_argmax<Rate, CB, Rows><<<dim3(nbx, (m + Rows - 1) / Rows), Rows == 1 ? kProjectThreads : 1024, 0, s>>>(
            w, x, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, m);
      };
      if constexpr (CB == Exl3Codebook::MUL1) {
        if (m >= 2) return launch_rows.template operator()<4>();
      }
      launch_rows.template operator()<1>();
    });
  };
  if (w.cb == Exl3Codebook::MUL1)
    go.template operator()<Exl3Codebook::MUL1>();
  else if (w.cb == Exl3Codebook::MCG)
    go.template operator()<Exl3Codebook::MCG>();
  else
    go.template operator()<Exl3Codebook::ThreeInst>();
  kernels::launch_lmhead_argmax_reduce(part, nbx, m, out_ids, s);
  return hipGetLastError();
}
} // namespace uka

#undef UKA_EXL3_NT_STREAMING
