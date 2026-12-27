#pragma once
#include "dsa_dosa.hpp"
#include "dsa_exec.hpp"
#include "dsa_stream.hpp"
#include "uka/rdna_wave.hpp"

namespace nano::dsa::dosa {
struct Expanded {
  float4 head[ih][32];
};
inline size_t scratch(int rows, Config cfg) {
  if (cfg.selector == Selector::Plus)
    return rows * sizeof(Expanded);
  return cfg.selector == Selector::Dosa ? rows * sizeof(unsigned) : 0;
}

__device__ inline float exact(const Query8 &q, const Block8 &k) {
  float s = 0;
  for (int h = 0; h < ih; ++h)
    s += q.mix[h] * fmaxf(0.f, wave_dot<idim>(q.heads[h].codes, k.codes) *
                                   q.heads[h].scale * k.scale);
  return s;
}

__global__ void seed_floor(const float *scores, int stride, unsigned *cut) {
  int m = blockIdx.x;
  radix_row<top>(scores + m * stride, pool, nullptr, cut + m);
}

// One workgroup builds the box once for all queries. Each wave evaluates
// its own causal row. Including future keys in the box can only widen it.
template <class Key>
__global__ void prune(const Query8 *queries, const Key *cache, float *scores,
                      int stride, int n, int rows, const unsigned *cut) {
  __shared__ Range box[idim], scales;
  int base = pool + blockIdx.x * block, t = threadIdx.x;
  int end = min(base + block, n + rows - 1);
  Range r{INFINITY, -INFINITY}, ks = r;
  for (int j = base; j < end; ++j) {
    r.add(e4(cache[j].key.codes[t]));
    if (!t)
      ks.add(cache[j].key.scale);
  }
  box[t] = r;
  if (!t)
    scales = ks;
  __syncthreads();
  int lane = t % 32;
  for (int m = t / 32; m < rows; m += idim / 32) {
    const auto &q = queries[m];
    float upper = 0;
    for (int h = 0; h < ih; ++h) {
      float a = 0;
      for (int i = lane; i < idim; i += 32)
        a += bound_term(e4(q.heads[h].codes[i]), box[i], q.mix[h]);
      upper += contribution(sum32(a), q.heads[h].scale, q.mix[h], scales);
    }
    bool skip = __shfl(key(upper), 0, 32) <= cut[m];
    for (int j = base; j < min(end, n + m); ++j) {
      float s = skip ? -INFINITY : exact(q, cache[j].key);
      if (!lane)
        scores[m * stride + j] = s;
    }
  }
}

// Decode once per query. Each vector holds the four products' query
// operands in the original wave_dot accumulation order.
__global__ void unpack_queries(const Query8 *queries, Expanded *out) {
  int m = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto &q = queries[m].heads[h];
  out[m].head[h][lane] =
      make_float4(e4(q.codes[lane]), e4(q.codes[lane + 32]),
                  e4(q.codes[lane + 64]), e4(q.codes[lane + 96]));
}

// Block8 uses the last two E4M3 codes as finite +/-480, including
// checkpoints or tests with values beyond the encoder's saturation.
__device__ __forceinline__ float4 decode_four(const byte *src) {
#if defined(__gfx1201__)
  unsigned bits;
  __builtin_memcpy(&bits, src, sizeof(bits));
  auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(bits << 16, true);
  auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(bits, true);
  float4 v{lo[0], lo[1], hi[0], hi[1]};
  if (__builtin_expect(((bits & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u, 0)) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned c = byte(bits >> (8 * i));
      if ((c & 127) == 127)
        v[i] = c & 128 ? -480.f : 480.f;
    }
  }
  return v;
#else
  return make_float4(e4(src[0]), e4(src[1]), e4(src[2]), e4(src[3]));
#endif
}

// Eight physical lanes emulate a wave per key. Reuse the decoded key
// across queries, but never share scores, head activations or cutoffs.
template <int Keys = 1, bool ExactFma = false, int Packed = 0, class Key>
__global__ void rank_tile(const Query8 *queries, const Expanded *expanded,
                          const Key *cache, float *scores, int stride, int n,
                          int rows) {
  int j = blockIdx.x * (16 * Keys) + threadIdx.x / 8, lane = threadIdx.x % 8;
  static_assert(!Packed || (ExactFma && (Packed == 1 || Packed == 2)));
  int first = Packed ? 0 : blockIdx.y * 16;
  int end = Packed ? Packed : min(first + 16, rows), len = n + end - 1;
  if (j >= len)
    return;
  float4 v[Keys][4];
  float scale[Keys];
#pragma unroll
  for (int r = 0; r < Keys; r++) {
    const auto &k = cache[min(j + 16 * r, len - 1)].key;
    scale[r] = k.scale;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if constexpr (Packed) {
        float4 f = decode_four(k.codes + 32 * t + 4 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v[r][i][t] = f[i];
      } else {
        auto b = k.codes + lane + 8 * t;
        v[r][t] = make_float4(e4(b[0]), e4(b[32]), e4(b[64]), e4(b[96]));
      }
    }
  }
#pragma unroll 1
  for (int m = first; m < end; m++) {
    float s[Keys]{};
#pragma unroll
    for (int h = 0; h < ih; h++) {
      float a[Keys][4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        auto x = expanded[m].head[h][Packed ? lane * 4 + t : lane + 8 * t];
#pragma unroll
        for (int r = 0; r < Keys; r++) {
          auto y = v[r][t];
          if constexpr (ExactFma) {
            // Before scaling, an E4M3 product needs at most eight
            // significand bits. Each product is exact in FP32, so this
            // only removes redundant rounding of the multiplication.
            float p = x.x * y.x;
            p = fmaf(x.y, y.y, p);
            p = fmaf(x.z, y.z, p);
            a[r][t] = fmaf(x.w, y.w, p);
          } else
            a[r][t] = x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
        }
      }
#pragma unroll
      for (int r = 0; r < Keys; r++) {
        // With adjacent components each lane owns four consecutive
        // original lanes. Finish strides 16, 8 and 4 across the group
        // before folding strides 2 and 1 inside its first lane.
        if constexpr (Packed) {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            a[r][i] = uka::rdna::sum8_lane0(a[r][i]);
        }
        float d = fold(a[r]);
        if constexpr (ExactFma && !Packed)
          d = uka::rdna::sum8_lane0(d);
        else if constexpr (!ExactFma) {
#pragma unroll
          for (int step = 4; step; step /= 2)
            d += __shfl_down(d, step, 8);
        }
        const auto &q = queries[m];
        s[r] += q.mix[h] * fmaxf(0.f, d * q.heads[h].scale * scale[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < Keys; r++)
      if (!lane && j + 16 * r < n + m)
        scores[m * stride + j + 16 * r] = s[r];
  }
}

// Long rows have enough keys to fill the device even in a single-row
// decode. Full query batches also share the query loads between two keys.
template <class Key>
inline void rank_long(const Query8 *q, const Key *cache, float *scores,
                      int stride, int n, int rows, void *work,
                      hipStream_t st = nullptr) {
  int len = n + rows - 1;
  auto *expanded = static_cast<Expanded *>(work);
  unpack_queries<<<rows, idim, 0, st>>>(q, expanded);
  if (rows == 1 && n >= 8192)
    rank_tile<2, true, 1><<<(len + 31) / 32, 128, 0, st>>>(
        q, expanded, cache, scores, stride, n, rows);
  else if (rows == 2 && n >= 8192)
    rank_tile<2, true, 2><<<(len + 31) / 32, 128, 0, st>>>(
        q, expanded, cache, scores, stride, n, rows);
  else if (rows >= 16)
    rank_tile<2, true><<<dim3((len + 31) / 32, (rows + 15) / 16), 128, 0, st>>>(
        q, expanded, cache, scores, stride, n, rows);
  else
    rank_tile<1, true><<<(len + 15) / 16, 128, 0, st>>>(
        q, expanded, cache, scores, stride, n, rows);
}

template <class Key>
inline void rank(Selector mode, const Query8 *q, const Key *cache,
                 float *scores, int stride, int n, int rows, void *work,
                 hipStream_t st = nullptr) {
  int len = n + rows - 1;
  if (mode == Selector::Plus && use_tile(rows, len)) {
    auto expanded = static_cast<Expanded *>(work);
    unpack_queries<<<rows, idim, 0, st>>>(q, expanded);
    rank_tile<<<dim3((len + 15) / 16, (rows + 15) / 16), 128, 0, st>>>(
        q, expanded, cache, scores, stride, n, rows);
  } else if (mode == Selector::Dosa && n >= pool && len > pool) {
    auto cut = static_cast<unsigned *>(work);
    rank_keys<<<dim3(pool / 4, rows), 128, 0, st>>>(q, cache, scores, stride,
                                                    n);
    seed_floor<<<rows, 256, 0, st>>>(scores, stride, cut);
    prune<<<(len - pool + block - 1) / block, idim, 0, st>>>(
        q, cache, scores, stride, n, rows, cut);
  } else {
    rank_keys<<<dim3((len + 3) / 4, rows), 128, 0, st>>>(q, cache, scores,
                                                         stride, n);
  }
}
} // namespace nano::dsa::dosa
