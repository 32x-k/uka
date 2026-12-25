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
__device__ inline void compact_ordered(const float *scores, int n, int *ids,
                                       unsigned prefix, int needed) {
  int t = threadIdx.x;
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
// Four radix passes find the exact cutoff. Compact in token order,
// breaking cutoff ties by the original position, including across tiles.
template <int K>
__device__ inline void radix_row(const float *scores, int n, int *ids,
                                 unsigned *floor = nullptr) {
  __shared__ int hist[256], needed;
  __shared__ unsigned prefix;
  int t = threadIdx.x;
  if (n <= K) {
    for (int i = t; i < n; i += 256)
      ids[i] = i;
    return;
  }
  if (!t) {
    needed = K;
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
  if (floor) {
    if (!t)
      *floor = prefix;
  } else {
    compact_ordered(scores, n, ids, prefix, needed);
  }
}

__device__ inline void choose_row(const float *scores, int n, int *ids,
                                  int stride = 0) {
  radix_row<top>(scores + blockIdx.x * stride, n + blockIdx.x,
                 ids + blockIdx.x * top);
}

__global__ void choose(const float *scores, int n, int *ids, int stride = 0) {
  choose_row(scores, n, ids, stride);
}

// Multi-WG first pass. Keep the workspace stride independent of the digit
// width. The two refinements consume all remaining bits, including ties.
constexpr int bins = 4096;
static_assert(bins * 2 <= gvr::cap_default);
template <int Bits = 10>
__global__ void gvr_histogram(const float *scores, int stride, int n,
                              unsigned *bins_out) {
  int m = blockIdx.y, t = threadIdx.x;
  if (n + m <= top)
    return;
  static_assert(Bits == 10 || Bits == 11);
  constexpr int coarse_bins = 1 << (32 - 2 * Bits);
  __shared__ unsigned local[coarse_bins];
  for (int i = t; i < coarse_bins; i += 256)
    local[i] = 0;
  __syncthreads();
  scores += size_t(m) * stride;
  for (int j = blockIdx.x * 256 + t; j < n + m; j += gridDim.x * 256)
    atomicAdd(local + (key(scores[j]) >> (2 * Bits)), 1u);
  __syncthreads();
  for (int i = t; i < coarse_bins; i += 256)
    if (local[i])
      atomicAdd(bins_out + m * bins + i, local[i]);
}

// Only the bucket containing rank K requires refinement. Stage it in LDS
// when it fits. Dense ties use the identical prefix filter on global scores.
template <int Bits = 10>
__global__ void gvr_refine(const float *scores, int stride, int n,
                           const unsigned *coarse, unsigned *threshold,
                           unsigned *ties) {
  int m = blockIdx.x, t = threadIdx.x;
  n += m;
  if (n <= top)
    return;
  scores += size_t(m) * stride;
  coarse += m * bins;
  constexpr int width = 1 << Bits;
  constexpr int group_size = (1 << (32 - 2 * Bits)) / 256;
  __shared__ unsigned prefix, need, size, used, local[bins], hist[width],
      sums[256];
  unsigned total = 0;
  for (int i = 0; i < group_size; i++)
    total += coarse[t * group_size + i];
  sums[t] = total;
  __syncthreads();
  if (!t) {
    unsigned k = top;
    int group = 255;
    while (group > 0 && k > sums[group])
      k -= sums[group--];
    int b = group * group_size + group_size - 1;
    while (b > group * group_size && k > coarse[b])
      k -= coarse[b--];
    prefix = unsigned(b) << (2 * Bits);
    need = k;
    size = coarse[b];
    used = 0;
  }
  __syncthreads();
  if (size <= bins) {
    for (int i = t; i < n; i += 256) {
      unsigned u = key(scores[i]);
      if ((u >> (2 * Bits)) == (prefix >> (2 * Bits)))
        local[atomicAdd(&used, 1u)] = u;
    }
    __syncthreads();
  }
  for (int shift = Bits; shift >= 0; shift -= Bits) {
    for (int i = t; i < width; i += 256)
      hist[i] = 0;
    __syncthreads();
    int length = size <= bins ? int(size) : n;
    for (int i = t; i < length; i += 256) {
      unsigned u = size <= bins ? local[i] : key(scores[i]);
      if ((u >> (shift + Bits)) == (prefix >> (shift + Bits)))
        atomicAdd(hist + ((u >> shift) & (width - 1)), 1u);
    }
    __syncthreads();
    if (!t) {
      int b = width - 1;
      while (b > 0 && need > hist[b])
        need -= hist[b--];
      prefix |= unsigned(b) << shift;
    }
    __syncthreads();
  }
  if (!t) {
    threshold[m] = prefix;
    ties[m] = need;
  }
}

__global__ void gvr_emit(const float *scores, int stride, int n, int *ids,
                         const unsigned *threshold, const unsigned *ties) {
  int m = blockIdx.x;
  if (n + m <= top) {
    for (int i = threadIdx.x; i < n + m; i += 256)
      ids[m * top + i] = i;
    return;
  }
  compact_ordered(scores + size_t(m) * stride, n + m, ids + m * top,
                  threshold[m], ties[m]);
}

template <int Bits = 10>
inline void launch_gvr(const float *scores, int stride, int n, int rows,
                       int *ids, unsigned *hist, unsigned *threshold,
                       unsigned *ties, hipStream_t st = nullptr) {
  HIP(hipMemsetAsync(hist, 0, rows * bins * sizeof(unsigned), st));
  int blocks = std::min(64, (n + rows - 2 + 256) / 256);
  gvr_histogram<Bits><<<dim3(blocks, rows), 256, 0, st>>>(scores, stride, n, hist);
  gvr_refine<Bits><<<rows, 256, 0, st>>>(scores, stride, n, hist, threshold, ties);
  gvr_emit<<<rows, 256, 0, st>>>(scores, stride, n, ids, threshold, ties);
}

inline auto radix_launcher(int bits) {
  return bits == 11 ? launch_gvr<11> : launch_gvr<10>;
}

// Streaming alone needs an unordered candidate finalizer.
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
