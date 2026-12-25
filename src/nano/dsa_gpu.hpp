#pragma once
#include "dsa.hpp"
#include "dsa_gvr.hpp"
#include <hip/hip_runtime.h>

// Included after the shared E4M3 decoder and wave reduction in bench.cpp.
namespace nano::dsa {
template <int N> __device__ float wave_dot(const byte *a, const byte *b) {
  float acc = 0;
  for (int i = threadIdx.x % 32; i < N; i += 32)
    acc += e4(a[i]) * e4(b[i]);
  return sum32(acc);
}
__global__ void indexer(const byte *iq, const byte *ik, const float *mix,
                        float *scores, int n) {
  int j = blockIdx.x * 4 + threadIdx.x / 32;
  if (j >= n)
    return;
  float s = 0;
  for (int h = 0; h < ih; h++)
    s += mix[h] * fmaxf(0.f, wave_dot<idim>(iq + h * idim, ik + j * idim));
  if (threadIdx.x % 32 == 0)
    scores[j] = s;
}
__device__ unsigned key(float x) {
  unsigned u = __float_as_uint(x == 0.f ? 0.f : x);
  return u >> 31 ? ~u : u ^ 0x80000000u;
}
// Four radix passes find the exact cutoff. Compact in token order,
// breaking cutoff ties by the original position, including across tiles.
__global__ void choose(const float *scores, int n, int *ids, int stride = 0) {
  scores += blockIdx.x * stride;
  ids += blockIdx.x * top;
  n += blockIdx.x;
  __shared__ int hist[256], needed;
  __shared__ unsigned prefix;
  int t = threadIdx.x;
  if (n <= top) {
    for (int i = t; i < n; i += 256)
      ids[i] = i;
    return;
  }
  if (!t) {
    needed = top;
    prefix = 0;
  }
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[t] = 0;
    __syncthreads();
    for (int j = t; j < n; j += 256) {
      unsigned u = key(scores[j]);
      if ((u & mask) == prefix)
        atomicAdd(hist + ((u >> shift) & 255), 1);
    }
    __syncthreads();
    if (!t) {
      int b = 255;
      while (b > 0 && needed > hist[b])
        needed -= hist[b--];
      prefix |= unsigned(b) << shift;
    }
    mask |= 255u << shift;
    __syncthreads();
  }
  __shared__ int greater[8], equal[8];
  int ng = 0, ne = 0;
  int wave = t / 32, lane = t % 32;
  unsigned lower = (1u << lane) - 1;
  for (int base = 0; base < n; base += 256) {
    int j = base + t;
    unsigned u = j < n ? key(scores[j]) : 0;
    unsigned g = __ballot(u > prefix), e = __ballot(u == prefix);
    if (!lane) {
      greater[wave] = __popc(g);
      equal[wave] = __popc(e);
    }
    __syncthreads();
    int before_g = ng + __popc(g & lower), before_e = ne + __popc(e & lower);
#pragma unroll
    for (int w = 0; w < 8; w++) {
      if (w < wave) {
        before_g += greater[w];
        before_e += equal[w];
      }
      ng += greater[w];
      ne += equal[w];
    }
    if (j < n && (u > prefix || (u == prefix && before_e < needed)))
      ids[before_g + min(before_e, needed)] = j;
    __syncthreads();
  }
}
// ---------------------------------------------------------------------------
// Self-sampling GVR. The existing choose() above stays the default and the
// exact fallback; these kernels are the opt-in (UKA_NANO_DSA_GVR) route.
//
// One deterministic sample per query estimates a conservative cutoff, several
// workgroups filter the score array into a bounded candidate window, and one
// finalizer selects the exact top-k from that window. If the sample is poor
// (too few or too many candidates) the finalizer runs the same composite radix
// over the full range, so the selected set is always the exact one.
// ---------------------------------------------------------------------------
constexpr int gvr_sample_max = 4096;

__device__ inline unsigned long long gvr_composite(unsigned k, int i) {
  return (static_cast<unsigned long long>(k) << 32) |
         static_cast<unsigned>(~static_cast<unsigned>(i));
}

// Shared-memory radix cutoff over a candidate window. Candidate order is
// irrelevant: the position lives in the low word of the composite.
__device__ unsigned long long gvr_radix_cand(const unsigned *keys,
                                             const int *ids, int count, int k,
                                             int *hist,
                                             unsigned long long *prefix,
                                             int *needed, int t, int width) {
  if (!t) {
    *needed = k;
    *prefix = 0;
  }
  __syncthreads();
  unsigned long long mask = 0;
  for (int shift = 56; shift >= 0; shift -= 8) {
    for (int b = t; b < 256; b += width)
      hist[b] = 0;
    __syncthreads();
    for (int i = t; i < count; i += width) {
      unsigned long long c = gvr_composite(keys[i], ids[i]);
      if ((c & mask) == *prefix)
        atomicAdd(hist + ((c >> shift) & 255), 1);
    }
    __syncthreads();
    if (!t) {
      int b = 255;
      while (b > 0 && *needed > hist[b])
        *needed -= hist[b--];
      *prefix |= static_cast<unsigned long long>(b) << shift;
    }
    mask |= static_cast<unsigned long long>(255) << shift;
    __syncthreads();
  }
  return *prefix;
}

// Same cutoff over the full score array, used when the sampled window is not
// usable. This is the exact fallback and mirrors choose()'s key order.
__device__ unsigned long long gvr_radix_scores(const float *s, int n, int k,
                                               int *hist,
                                               unsigned long long *prefix,
                                               int *needed, int t, int width) {
  if (!t) {
    *needed = k;
    *prefix = 0;
  }
  __syncthreads();
  unsigned long long mask = 0;
  for (int shift = 56; shift >= 0; shift -= 8) {
    for (int b = t; b < 256; b += width)
      hist[b] = 0;
    __syncthreads();
    for (int i = t; i < n; i += width) {
      unsigned long long c = gvr_composite(key(s[i]), i);
      if ((c & mask) == *prefix)
        atomicAdd(hist + ((c >> shift) & 255), 1);
    }
    __syncthreads();
    if (!t) {
      int b = 255;
      while (b > 0 && *needed > hist[b])
        *needed -= hist[b--];
      *prefix |= static_cast<unsigned long long>(b) << shift;
    }
    mask |= static_cast<unsigned long long>(255) << shift;
    __syncthreads();
  }
  return *prefix;
}

// Ascending bitonic sort of the selected positions. top is a power of two.
__device__ void gvr_bitonic(int *v, int size, int t, int width) {
  for (int k = 2; k <= size; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = t; i < size; i += width) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool asc = (i & k) == 0;
          bool swap = asc ? v[i] > v[ixj] : v[i] < v[ixj];
          if (swap) {
            int tmp = v[i];
            v[i] = v[ixj];
            v[ixj] = tmp;
          }
        }
      }
      __syncthreads();
    }
}

// Sample the score range and publish a conservative cutoff. The sample rank is
// the one that maps to k in the full range; the margin widens the window by a
// slice of the sampled value range so the filter is usually generous.
__global__ void gvr_estimate(const float *scores, int stride, int n, int k,
                             unsigned *threshold, int sample_limit) {
  int m = blockIdx.x;
  const float *s = scores + size_t(m) * stride;
  int len = n + m;
  int count = len < sample_limit ? len : sample_limit;
  if (count > gvr_sample_max)
    count = gvr_sample_max;
  __shared__ unsigned sk[gvr_sample_max];
  __shared__ int hist[256], needed;
  __shared__ unsigned prefix, lo;
  int t = threadIdx.x;
  for (int j = t; j < count; j += blockDim.x) {
    int idx = int((static_cast<long long>(j) * len) / count);
    sk[j] = key(s[idx]);
  }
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

// Multi-workgroup filter + append. count keeps counting past cap so the
// finalizer can detect an overflow and take the exact fallback.
__global__ void gvr_gather(const float *scores, int stride, int n,
                           const unsigned *threshold, unsigned *cand_keys,
                           int *cand_ids, unsigned *count, int cap) {
  int m = blockIdx.y;
  const float *s = scores + size_t(m) * stride;
  int len = n + m;
  unsigned *ck = cand_keys + size_t(m) * cap;
  int *ci = cand_ids + size_t(m) * cap;
  unsigned cutoff = threshold[m];
  int lane = threadIdx.x & 31;
  unsigned lower = (1u << lane) - 1;
  for (int base = blockIdx.x * blockDim.x; base < len;
       base += blockDim.x * gridDim.x) {
    int j = base + threadIdx.x;
    unsigned u = j < len ? key(s[j]) : 0;
    bool hit = j < len && u >= cutoff;
    unsigned ballot = __ballot(hit);
    if (hit) {
      int leader = __ffs(ballot) - 1;
      unsigned b = 0;
      if (lane == leader)
        b = atomicAdd(count + m, __popc(ballot));
      b = __shfl(b, leader);
      unsigned slot = b + __popc(ballot & lower);
      if (slot < static_cast<unsigned>(cap)) {
        ck[slot] = u;
        ci[slot] = j;
      }
    }
  }
}

// Exact finalizer. count in [top, cap] selects from the window; anything else
// runs the full composite radix over scores. Both paths emit positions in
// ascending order, identical to choose().
__global__ void gvr_finalize(const float *scores, int stride, int n,
                             const unsigned *cand_keys, const int *cand_ids,
                             const unsigned *count, int *ids, int cap) {
  int m = blockIdx.x, t = threadIdx.x;
  const float *s = scores + size_t(m) * stride;
  int *out = ids + size_t(m) * top;
  int len = n + m;
  if (len <= top) {
    for (int i = t; i < len; i += blockDim.x)
      out[i] = i;
    return;
  }
  __shared__ int hist[256], needed, sel[top], sel_count;
  __shared__ unsigned long long prefix;
  unsigned c = count[m];
  bool full = c < static_cast<unsigned>(top) ||
              c > static_cast<unsigned>(cap);
  unsigned long long cutoff;
  const unsigned *ck = cand_keys + size_t(m) * cap;
  const int *ci = cand_ids + size_t(m) * cap;
  if (full)
    cutoff = gvr_radix_scores(s, len, top, hist, &prefix, &needed, t,
                              blockDim.x);
  else
    cutoff = gvr_radix_cand(ck, ci, int(c), top, hist, &prefix, &needed, t,
                            blockDim.x);
  if (!t)
    sel_count = 0;
  __syncthreads();
  if (full) {
    for (int i = t; i < len; i += blockDim.x)
      if (gvr_composite(key(s[i]), i) >= cutoff) {
        int slot = atomicAdd(&sel_count, 1);
        if (slot < top)
          sel[slot] = i;
      }
  } else {
    for (int i = t; i < int(c); i += blockDim.x)
      if (gvr_composite(ck[i], ci[i]) >= cutoff) {
        int slot = atomicAdd(&sel_count, 1);
        if (slot < top)
          sel[slot] = ci[i];
      }
  }
  __syncthreads();
  if (!t)
    for (int i = sel_count; i < top; i++)
      sel[i] = 0x7fffffff;
  __syncthreads();
  gvr_bitonic(sel, top, t, blockDim.x);
  for (int i = t; i < top; i += blockDim.x)
    out[i] = sel[i];
}

__global__ void attention_scores(const byte *q, const byte *k, const int *ids,
                                 int count, float *logits) {
  int i = blockIdx.x * 4 + threadIdx.x / 32, h = blockIdx.y;
  if (i >= count)
    return;
  float score = wave_dot<dim>(q + h * dim, k + ids[i] * dim) / 16;
  if (threadIdx.x % 32 == 0)
    logits[h * count + i] = score;
}
__global__ void normalize(float *logits, int count, float *inverse) {
  logits += blockIdx.x * count;
  float peak = -INFINITY;
  for (int i = threadIdx.x; i < count; i += 32)
    peak = fmaxf(peak, logits[i]);
  for (int d = 16; d; d /= 2)
    peak = fmaxf(peak, __shfl_down(peak, d, 32));
  peak = __shfl(peak, 0, 32);
  float mass = 0;
  for (int i = threadIdx.x; i < count; i += 32) {
    float p = float(exp(double(logits[i] - peak)));
    logits[i] = p;
    mass += p;
  }
  float z = sum32(mass);
  if (!threadIdx.x)
    inverse[blockIdx.x] = float(1. / double(z));
}
__global__ void weighted(const float *logits, const int *ids, const byte *v,
                         int count, float *partial) {
  int h = blockIdx.y, part = blockIdx.x, d = threadIdx.x;
  float acc = 0;
  for (int i = part; i < count; i += 32)
    acc += logits[h * count + i] * e4(v[ids[i] * dim + d]);
  partial[(h * 32 + part) * dim + d] = acc;
}
__global__ void finish_mqa(const float *partial, const float *inverse,
                           float *out) {
  int h = blockIdx.x, d = threadIdx.x;
  float a[32];
#pragma unroll
  for (int i = 0; i < 32; i++)
    a[i] = partial[(h * 32 + i) * dim + d];
#pragma unroll
  for (int step = 16; step; step /= 2)
#pragma unroll
    for (int i = 0; i < step; i++)
      a[i] += a[i + step];
  out[h * dim + d] = a[0] * inverse[h];
}
} // namespace nano::dsa
