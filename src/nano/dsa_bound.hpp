#pragma once
#include "long_mqa.hpp"

namespace nano::dsa::dosa {
// Bound the indexer's FP32 score without using a rounded score to rank
// positions. The input bytes and scales in the cache stay unchanged.
// For unscaled E4M3, x is rounded to a multiple of 1/32. All |x| >= 1/4
// are already on that grid, including +/-480. A smaller |x| changes by
// at most 1/64. Thus a product changes by at most 480/64 (when both
// magnitudes are small, at most 1/128 + 1/4096). In 128 dimensions the
// dot changes by at most 960.
//
// The signed integers round(32*x) = 128*hi + lo use two signed bytes.
// Each WMMA term sums at most 128*2*127^2, far below INT32_MAX.
// Even for |x|=480 the sum of absolute products is at most 29,491,200.
// A 32-step FP32 rounding budget (32u/(1-32u), u=2^-24) on this sum
// costs <57 per path. This covers integer conversion and recombination
// on one path, the four-product lanes and ordered tree on the other,
// and all scale, mix and four-head additions. Hence 1152 covers the
// unscaled dot error, and 1280 leaves margin for rounding the radius.
// Positive scales keep ReLU nonexpansive after factoring them out.
// Cap scales and |mix|, and add 2^-50 to cover tiny terms. Otherwise
// give the position the entire interval and take the exact fallback.
//
// Count lower and upper bins separately. Drop an upper bin below the
// kth lower bin. A lower bin above the kth upper bin is a certain winner.
// Bin 256 as an upper endpoint is reserved for certified zeros, so
// chronological ties beyond the first 'top' such zeros can be dropped.
// Re-score all ambiguous positions in the same order as rank_long.
// If compaction would overflow, re-score the complete causal row.

using SignedBytes = int __attribute__((ext_vector_type(2)));
using IntScores = int __attribute__((ext_vector_type(8)));
struct alignas(16) Planes {
  SignedBytes hi, lo;
};
struct alignas(16) PlaneQueries {
  Planes q[8][4][32];
  float factor[4][16], mix[4][16], radius[16];
};
static_assert(sizeof(PlaneQueries) <= 16 * sizeof(Expanded));

__device__ __forceinline__ Planes planes(const byte *p) {
  SignedBytes words;
  __builtin_memcpy(&words, p, sizeof(words));
  Planes out;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    unsigned v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      unsigned c = byte(unsigned(words[j]) >> (8 * i));
      unsigned mag = ((8 + (c & 7)) << ((c >> 3) & 15));
      unsigned u = (mag + 16) >> 5;
      unsigned pair = ((u >> 7) << 16) | 256u | (u & 127);
      v[i] = c & 128 ? 512 - pair : pair;
    }
    unsigned a = __builtin_amdgcn_perm(v[1], v[0], 0x06020400u);
    unsigned b = __builtin_amdgcn_perm(v[3], v[2], 0x06020400u);
    out.hi[j] = __builtin_amdgcn_perm(b, a, 0x07060302u);
    out.lo[j] = __builtin_amdgcn_perm(b, a, 0x05040100u);
  }
  return out;
}
__device__ __forceinline__ bool normal_scale(float v) {
  return v >= 0x1p-20f && v <= 0x1p20f;
}
__global__ void plane_queries(const Query8 *src, PlaneQueries *dst) {
  int t = threadIdx.x, m = t % 16, group = t / 16;
  for (int i = t; i < 8 * 4 * 32; i += 256) {
    int k = i / 128, h = (i / 32) % 4, l = i % 32;
    dst->q[k][h][l] = planes(src[m].heads[h].codes + k * 16 + l / 16 * 8);
  }
  if (!group) {
    float norm = 0;
    bool good = true;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      auto a = src[m].heads[h].scale, b = src[m].mix[h];
      good &= normal_scale(a) && fabsf(b) <= 0x1p20f;
      norm += a * fabsf(b);
      dst->factor[h][m] = a;
      dst->mix[h][m] = b;
    }
    dst->radius[m] = good ? norm * 1280.f : -1.f;
  }
}
__device__ __forceinline__ IntScores mac8(SignedBytes x, SignedBytes y,
                                          IntScores a) {
#if defined(__gfx1201__)
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y, a,
                                                          false);
#else
  // interval_rank widens every interval here, forcing exact refinement.
  (void)x;
  (void)y;
  return a;
#endif
}
template <class K>
__global__ __launch_bounds__(128) void interval_rank(const PlaneQueries *q,
                                                     const K *keys, float *out,
                                                     int n, int stride) {
  int lane = threadIdx.x % 32;
  int j = blockIdx.x * 64 + threadIdx.x / 32 * 16 + lane % 16;
  auto &keyrow = keys[min(j, n + 14)].key;
  IntScores hi[4]{}, mid[4]{}, lo[4]{};
#pragma unroll 2
  for (int k = 0; k < 8; k++) {
    Planes y = planes(keyrow.codes + k * 16 + lane / 16 * 8);
#pragma unroll
    for (int h = 0; h < 4; h++) {
      Planes x = q->q[k][h][lane];
      hi[h] = mac8(x.hi, y.hi, hi[h]);
      mid[h] = mac8(x.hi, y.lo, mid[h]);
      mid[h] = mac8(x.lo, y.hi, mid[h]);
      lo[h] = mac8(x.lo, y.lo, lo[h]);
    }
  }
  auto z = keyrow.scale;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int m = lane / 16 * 8 + i;
    float score = 0;
    bool blank = true;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      float d = float(hi[h][i]) * 16.f + float(mid[h][i]) * .125f +
                float(lo[h][i]) * 0x1p-10f;
      blank &= d <= -1152.f || q->mix[h][m] == 0;
      score += q->mix[h][m] * fmaxf(0.f, d * q->factor[h][m] * z);
    }
    float rad = q->radius[m];
    float e = rad * z + 0x1p-50f;
    unsigned a = bin_for(key(score - e)), b = bin_for(key(score + e));
    unsigned w = blank ? 0x01000100u : (a | ((b + (b == 256)) << 16));
    if (!(rad >= 0 && normal_scale(z)))
      w = 511u << 16;
#if !defined(__gfx1201__)
    w = 511u << 16;
#endif
    if (j < n + m)
      out[m * stride + j] = __uint_as_float(w);
  }
}
template <class Key>
void interval(const Query8 *q, const Key *k, float *s, int n, int stride,
              void *scratch, hipStream_t stream) {
  auto w = static_cast<PlaneQueries *>(scratch);
  plane_queries<<<1, 256, 0, stream>>>(q, w);
  interval_rank<<<(n + 15 + 63) / 64, 128, 0, stream>>>(w, k, s, n, stride);
}
__global__ void bound_count(const float *__restrict__ scores, int n, int stride,
                            Sieve *__restrict__ work) {
  constexpr int copies = 4;
  __shared__ unsigned hist[Sieve::bins][copies];
  int t = threadIdx.x, tile = blockIdx.x;
  n += blockIdx.y;
  scores += blockIdx.y * stride;
#pragma unroll
  for (int i = 0; i < copies; i++)
    hist[t][i] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Sieve::tile; i += 512) {
    int j = tile * Sieve::tile + i + t;
    if (j < n) {
      unsigned u = __float_as_uint(scores[j]);
      atomicAdd(&hist[u & 65535][t % copies], 1u);
      atomicAdd(&hist[u >> 16][t % copies], 65536u);
    }
  }
  __syncthreads();
  unsigned count = 0;
#pragma unroll
  for (int i = 0; i < copies; i++)
    count += hist[t][i];
  work[blockIdx.y].hist[tile][t] = count;
}

__global__ __launch_bounds__(1024) void bound_choose(Sieve *work, int tiles) {
  __shared__ unsigned zeros[512], partial[512], totals[32], selected[2];
  int t = threadIdx.x, lane = t % 32, wave = t / 32, side = t / 512;
  auto &row = work[blockIdx.x];
  unsigned sum = 0;
#pragma unroll 8
  for (int k = 0; k < tiles; k++)
    sum += (row.hist[k][511 - t % 512] >> (16 * side)) & 65535;
  unsigned end = inclusive_count(sum);
  if (lane == 31)
    totals[wave] = end;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 16; i++)
    if (wave % 16 > i)
      end += totals[side * 16 + i];
  if (end - sum < top && top <= end)
    selected[side] = 511 - t % 512;
  __syncthreads();
  if (!t)
    row.cut = selected[0] | (selected[1] << 16);
  for (int tile = wave; tile < tiles; tile += 32) {
    unsigned count = 0;
    for (int k = selected[0] + lane; k < Sieve::bins; k += 32)
      count += row.hist[tile][k] >> 16;
    count = inclusive_count(count);
    if (lane == 31)
      partial[tile] = count;
    if (!lane)
      zeros[tile] = row.hist[tile][256] >> 16;
  }
  __syncthreads();
  if (!wave) {
    unsigned offset = 0, seen = 0;
    for (int i = 0; i < tiles; i += 32) {
      int ti = i + lane;
      unsigned v = ti < tiles ? partial[ti] : 0;
      unsigned z = ti < tiles ? zeros[ti] : 0;
      auto b = inclusive_count(z);
      bool trim = selected[0] == 256 && seen + b - z >= top;
      seen += __shfl(b, 31, 32);
      if (trim)
        v -= z;
      auto a = inclusive_count(v);
      if (ti < tiles)
        row.base[ti] = (offset + a - v) | (unsigned(trim) << 31);
      offset += __shfl(a, 31, 32);
    }
    if (!lane)
      row.count = offset;
  }
}

__global__ void bound_gather(const float *__restrict__ scores, int n,
                             int stride, Sieve *__restrict__ work) {
  constexpr int items = Sieve::tile / 256;
  static_assert(items % 4 == 0);
  auto &row = work[blockIdx.y];
  if (row.count > Sieve::capacity)
    return;
  int t = threadIdx.x, lane = t % 32, tile = blockIdx.x;
  n += blockIdx.y;
  scores += blockIdx.y * stride;
  unsigned start = row.base[tile];
  unsigned cut = row.cut + (start >> 31);
  start &= 0x7fffffffu;
  __shared__ unsigned offsets[8 * items];
  int first = tile * Sieve::tile + t;
  unsigned v[items], mask[items];
#pragma unroll
  for (int i = 0; i < items; i++) {
    int j = first + i * 256;
    v[i] = j < n ? __float_as_uint(scores[j]) : 0;
    mask[i] = __ballot(j < n && (v[i] >> 16) >= (cut & 65535));
    if (!lane)
      offsets[i * 8 + t / 32] = __popc(mask[i]);
  }
  __syncthreads();
  if (t < 32) {
    unsigned a = start;
#pragma unroll
    for (int i = 0; i < 8 * items; i += 32) {
      unsigned x = offsets[t + i];
      unsigned y = inclusive_count(x);
      offsets[t + i] = a + y - x;
      a += __shfl(y, 31, 32);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < items; i++) {
    if (mask[i] & (1u << lane)) {
      unsigned k =
          offsets[i * 8 + t / 32] + __popc(mask[i] & ((1u << lane) - 1));
      row.keys[k] = (v[i] & 65535) > (cut >> 16) ? ~0u : 0u;
      row.pos[k] = first + i * 256;
    }
  }
}

template <class K>
__global__ void refine(const Query8 *q, const Expanded *expanded,
                       const K *cache, float *scores, int n, int stride,
                       Sieve *work) {
  int m = blockIdx.y, lane = threadIdx.x % 8;
  auto &row = work[m];
  bool local = row.count <= Sieve::capacity;
  int length = local ? int(row.count) : n + m;
  for (int r = blockIdx.x * 16 + threadIdx.x / 8; r < length;
       r += gridDim.x * 16) {
    if (local && __shfl(!lane ? row.keys[r] : 0u, 0, 8))
      continue;
    int j = local ? row.pos[r] : r;
    auto &k = cache[j].key;
    float4 v[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      auto b = k.codes + lane + 8 * t;
      v[t] = make_float4(e4(b[0]), e4(b[32]), e4(b[64]), e4(b[96]));
    }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < ih; h++) {
      float a[4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        auto x = expanded[m].head[h][lane + 8 * t], y = v[t];
        float p = x.x * y.x;
        p = fmaf(x.y, y.y, p);
        p = fmaf(x.z, y.z, p);
        a[t] = fmaf(x.w, y.w, p);
      }
      float d = uka::rdna::sum8_lane0(fold(a));
      s += q[m].mix[h] * fmaxf(0.f, d * q[m].heads[h].scale * k.scale);
    }
    if (!lane) {
      if (local)
        row.keys[r] = key(s);
      else
        scores[m * stride + j] = s;
    }
  }
}

template <class K>
void select16(const Query8 *q, const K *k, float *s, int n, int stride,
              void *scratch, int *ids, Sieve *work, hipStream_t stream) {
  constexpr int rows = 16;
  int tiles = (n + 15 + Sieve::tile - 1) / Sieve::tile;
  dim3 grid(tiles, rows);
  interval(q, k, s, n, stride, scratch, stream);
  bound_count<<<grid, 512, 0, stream>>>(s, n, stride, work);
  bound_choose<<<rows, 1024, 0, stream>>>(work, tiles);
  bound_gather<<<grid, 256, 0, stream>>>(s, n, stride, work);
  auto xp = static_cast<Expanded *>(scratch);
  unpack_queries<<<rows, 128, 0, stream>>>(q, xp);
  refine<<<dim3(512, 16), 128, 0, stream>>>(q, xp, k, s, n, stride, work);
  choose_local<8, false, true>
      <<<rows, 1024, 0, stream>>>(s, n, ids, stride, work);
  choose_local<16, true, true>
      <<<rows, 1024, 0, stream>>>(s, n, ids, stride, work);
}
} // namespace nano::dsa::dosa
