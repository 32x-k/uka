#pragma once
#include "device.hpp"
#include "dsa.hpp"

// In the short context path the causal prefix fits inside DSA top-k.
// Every key is selected, independently of indexer scores.
__global__ void short_mqa(const float *q, const float *kv, int count,
                          float *out, int stride = 0) {
  kv += blockIdx.y * stride;
  q += blockIdx.y * 4096;
  out += blockIdx.y * 4096;
  count = min(count + int(blockIdx.y), dsa::top);
  __shared__ float scores[dsa::top];
  int t = threadIdx.x, base = blockIdx.x * 256;
  for (int j = t / 32; j < count; j += 8) {
    float a = 0;
    for (int k = t % 32; k < 256; k += 32)
      a += q[base + k] * kv[j * 512 + k];
    a = sum32(a);
    if (t % 32 == 0)
      scores[j] = a / 16;
  }
  __syncthreads();
  if (!t) {
    float peak = scores[0];
    for (int j = 1; j < count; j++)
      peak = fmaxf(scores[j], peak);
    float mass = 0;
    for (int j = 0; j < count; j++) {
      scores[j] = expf(scores[j] - peak);
      mass += scores[j];
    }
    for (int j = 0; j < count; j++)
      scores[j] /= mass;
  }
  __syncthreads();
  float a = 0;
  for (int j = 0; j < count; j++)
    a += scores[j] * kv[j * 512 + 256 + t];
  out[base + t] = a;
}
