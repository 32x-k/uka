#pragma once
#include "dsa_block.hpp"
#include "dsa_gpu.hpp"

namespace gvr = nano::dsa::gvr;

// Exact streaming candidate selection. The indexer scores a tile, filters it
// against a self-sampled cutoff, and appends only the survivors to a bounded
// window; the full score array is never materialized on the fast path. If the
// window is not usable the finalizer recomputes the scores and runs the exact
// radix over the full range, so the selected set is always the exact top-k.
// The packed row types (Block8 / Row8 / Query8) and the E4M3 encoder are the
// shared ones in dsa_block.hpp, so this header and the CPU fixtures agree.
// Original full-range scorer. Kept as the reference for the fused streaming
// path: both use the same per-lane accumulation order, so their scores are
// bit-identical.
template <class Key>
__global__ void rank_keys(const Query8 *queries, const Key *cache,
                          float *scores, int stride, int n,
                          const unsigned *counts = nullptr, unsigned cap = 0) {
  int m = blockIdx.y, j = blockIdx.x * 4 + threadIdx.x / 32;
  if (counts && (n + m <= nano::dsa::top ||
                 (counts[m] >= nano::dsa::top && counts[m] <= cap)))
    return;
  if (j >= n + m)
    return;
  auto &q = queries[m];
  auto &k = cache[j].key;
  float s = 0;
  for (int h = 0; h < 4; h++)
    s += q.mix[h] * fmaxf(0.f, dsa::wave_dot<128>(q.heads[h].codes, k.codes) *
                                   q.heads[h].scale * k.scale);
  if (threadIdx.x % 32 == 0)
    scores[m * stride + j] = s;
}
// Same score as rank_keys(), evaluated only for the sampled positions. The
// sample is deterministic (stride n/s) so the cutoff is reproducible.
template <class Key>
__global__ void rank_keys_sample(const Query8 *queries, const Key *cache,
                                 float *sample, int sample_stride, int n,
                                 int sample_limit) {
  int m = blockIdx.y;
  int len = n + m;
  int count = len < sample_limit ? len : sample_limit;
  if (count > nano::dsa::gvr_sample_max)
    count = nano::dsa::gvr_sample_max;
  int j = blockIdx.x * 4 + threadIdx.x / 32;
  if (j >= count)
    return;
  int idx = int((static_cast<long long>(j) * len) / count);
  auto &q = queries[m];
  auto &k = cache[idx].key;
  float s = 0;
  for (int h = 0; h < 4; h++)
    s += q.mix[h] * fmaxf(0.f, dsa::wave_dot<128>(q.heads[h].codes, k.codes) *
                                   q.heads[h].scale * k.scale);
  if (threadIdx.x % 32 == 0)
    sample[m * sample_stride + j] = s;
}

// Threshold from the sampled scores. Same rank mapping and margin as
// gvr::estimate() on the host, using the packed-query sample buffer.
__global__ void gvr_estimate_sample(const float *sample, int sample_stride,
                                    int n, int k, int sample_limit,
                                    unsigned *threshold) {
  int m = blockIdx.x;
  int len = n + m;
  int count = len < sample_limit ? len : sample_limit;
  if (count > nano::dsa::gvr_sample_max)
    count = nano::dsa::gvr_sample_max;
  const float *src = sample + size_t(m) * sample_stride;
  __shared__ unsigned sk[nano::dsa::gvr_sample_max];
  __shared__ int hist[256], needed;
  __shared__ unsigned prefix, lo;
  int t = threadIdx.x;
  for (int j = t; j < count; j += blockDim.x)
    sk[j] = nano::dsa::key(src[j]);
  __syncthreads();
  if (!t) {
    lo = ~0u;
    for (int j = 0; j < count; j++)
      if (sk[j] < lo)
        lo = sk[j];
    needed = int((static_cast<long long>(k) * count + len - 1) / len);
    needed = needed < 1 ? 1 : (needed > count ? count : needed);
    prefix = 0;
  }
  __syncthreads();
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = t; b < 256; b += blockDim.x)
      hist[b] = 0;
    __syncthreads();
    for (int j = t; j < count; j += blockDim.x) {
      unsigned u = sk[j];
      if ((u & mask) == prefix)
        atomicAdd(hist + ((u >> shift) & 255), 1);
    }
    __syncthreads();
    if (!t) {
      int b = 255;
      while (b > 0 && needed > hist[b])
        needed -= hist[b--];
      prefix |= static_cast<unsigned>(b) << shift;
    }
    mask |= 255u << shift;
    __syncthreads();
  }
  if (!t) {
    unsigned span = prefix > lo ? prefix - lo : 0;
    unsigned margin = span / 128;
    if (margin < 256)
      margin = 256;
    threshold[m] = prefix > margin ? prefix - margin : 0;
  }
}

// Fused rank_keys + threshold filter. The score for each position is computed
// in the same lane order as rank_keys(), but only the key and position of a
// survivor are written. count keeps counting past cap so the finalizer can
// detect an overflow.
template <class Key>
__global__ void rank_keys_stream(const Query8 *queries, const Key *cache,
                                 unsigned *cand_keys, int *cand_ids,
                                 unsigned *count, const unsigned *threshold,
                                 int stride, int n, int cap) {
  int m = blockIdx.y;
  int len = n + m;
  int j = blockIdx.x * 4 + threadIdx.x / 32;
  if (j >= len)
    return;
  auto &q = queries[m];
  auto &k = cache[j].key;
  float s = 0;
  for (int h = 0; h < 4; h++)
    s += q.mix[h] * fmaxf(0.f, dsa::wave_dot<128>(q.heads[h].codes, k.codes) *
                                   q.heads[h].scale * k.scale);
  if (threadIdx.x % 32)
    return;
  unsigned u = nano::dsa::key(s);
  if (u < threshold[m])
    return;
  unsigned slot = atomicAdd(count + m, 1);
  if (slot < static_cast<unsigned>(cap)) {
    cand_keys[size_t(m) * cap + slot] = u;
    cand_ids[size_t(m) * cap + slot] = j;
  }
  (void)stride;
}

// Re-score only failed windows with the parallel reference grid before
// finalization. Atomic insertion order never decides overflow membership.
__global__ void stream_finish(const float *scores, const unsigned *cand_keys,
                              const int *cand_ids, const unsigned *count,
                              int *ids, int stride, int n, int cap) {
  int m = blockIdx.x, t = threadIdx.x;
  int len = n + m;
  int *out = ids + size_t(m) * nano::dsa::top;
  if (len <= nano::dsa::top) {
    for (int i = t; i < len; i += blockDim.x)
      out[i] = i;
    return;
  }
  __shared__ int hist[256], needed, sel[nano::dsa::top], sel_count;
  __shared__ unsigned long long prefix;
  const unsigned *ck = cand_keys + size_t(m) * cap;
  const int *ci = cand_ids + size_t(m) * cap;
  unsigned c = count[m];
  if (c < nano::dsa::top || c > unsigned(cap)) {
    nano::dsa::choose_row(scores, n, ids, stride);
    return;
  }
  int cn = int(c);
  unsigned long long cutoff;
  cutoff = nano::dsa::gvr_radix_cand(ck, ci, cn, nano::dsa::top, hist, &prefix,
                                     &needed, t, blockDim.x);
  if (!t)
    sel_count = 0;
  __syncthreads();
  for (int i = t; i < cn; i += blockDim.x)
    if (nano::dsa::gvr_composite(ck[i], ci[i]) >= cutoff) {
      int slot = atomicAdd(&sel_count, 1);
      if (slot < nano::dsa::top)
        sel[slot] = ci[i];
    }
  __syncthreads();
  if (!t)
    for (int i = sel_count; i < nano::dsa::top; i++)
      sel[i] = 0x7fffffff;
  __syncthreads();
  nano::dsa::gvr_bitonic(sel, nano::dsa::top, t, blockDim.x);
  for (int i = t; i < nano::dsa::top; i += blockDim.x)
    out[i] = sel[i];
}

template <class Key>
inline void stream_finalize(const Query8 *queries, const Key *cache,
                            float *scores, const unsigned *keys,
                            const int *positions, const unsigned *count,
                            int *ids, int stride, int n, int cap, int rows,
                            hipStream_t st = nullptr) {
  if (n + rows - 1 > nano::dsa::top)
    rank_keys<<<dim3((n + rows + 2) / 4, rows), 128, 0, st>>>(
        queries, cache, scores, stride, n, count, cap);
  stream_finish<<<rows, 256, 0, st>>>(scores, keys, positions, count, ids,
                                      stride, n, cap);
}
