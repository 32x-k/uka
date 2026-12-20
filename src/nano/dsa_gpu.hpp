#pragma once
#include "dsa.hpp"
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
