#pragma once
#include "device.hpp"
#include "dsa.hpp"
#include "short_mqa_math.hpp"
#include <cstdlib>
#include <cstring>

// In the short context path the causal prefix fits inside DSA top-k.
// Every key is selected, independently of indexer scores.
//
// This kernel is the strict, lossless path: the softmax scan and the weighted
// sum run in one thread / one accumulator order, so a change here changes the
// bits of every decode token. Keep it as is; the split-K pair below is the
// opt-in fast path and must not replace it.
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

// Split-K MQA: the same per-key dot, a block-wide softmax and one partial
// output per key slice, then a merge pass. It trades the strict kernel's
// rounding order for occupancy (16 heads x slices blocks instead of 16), so it
// is opt-in. "1" uses float, "f64" keeps mass and weighted sums in double
// through the merge. Dots and slice-local exponentials remain float.
__device__ inline float short_mqa_max32(float a) {
  for (int i = 16; i; i /= 2)
    a = fmaxf(a, __shfl_down(a, i, 32));
  return a;
}

// The maximum and the elementwise operations can be parallelized.
// Both sums follow the scalar kernel in key order, including the division
// before multiplication. One block handles one or two adjacent heads.
template <int Pitch, int Unroll = 8, int Heads>
__device__ __forceinline__ void prefill_weighted(float (&scores)[Heads][dsa::top],
                                                  const float *values, int count,
                                                  float *out) {
  int t = threadIdx.x;
  __shared__ float peaks[Heads][8], peak[Heads], mass[Heads];
  __syncthreads();
#pragma unroll
  for (int h = 0; h < Heads; h++) {
    float mx = -INFINITY;
    for (int j = t; j < count; j += 256)
      mx = fmaxf(mx, scores[h][j]);
    mx = short_mqa_max32(mx);
    if (!(t % 32))
      peaks[h][t / 32] = mx;
  }
  __syncthreads();
  if (t < Heads) {
    float p = peaks[t][0];
    for (int w = 1; w < 8; w++)
      p = fmaxf(p, peaks[t][w]);
    peak[t] = p;
  }
  __syncthreads();
  for (int j = t; j < count; j += 256)
    for (int h = 0; h < Heads; h++)
      scores[h][j] = expf(scores[h][j] - peak[h]);
  __syncthreads();
  if (t < Heads) {
    float z = 0;
    constexpr int mass_unroll = Unroll == 8 ? 8 : 64;
#pragma unroll mass_unroll
    for (int j = 0; j < count; j++)
      z += scores[t][j];
    mass[t] = z;
  }
  __syncthreads();
  for (int j = t; j < count; j += 256)
    for (int h = 0; h < Heads; h++)
      scores[h][j] /= mass[h];
  __syncthreads();
  float a[Heads]{};
#pragma unroll Unroll
  for (int j = 0; j < count; j++) {
    float v = values[j * Pitch + t];
#pragma unroll
    for (int h = 0; h < Heads; h++)
      a[h] += scores[h][j] * v;
  }
  for (int h = 0; h < Heads; h++)
    out[256 * h + t] = a[h];
}

__global__ void short_mqa_prefill(const float *q, const float *kv, int count,
                                  float *out, int stride = 0) {
  kv += blockIdx.y * stride;
  q += blockIdx.y * 4096;
  out += blockIdx.y * 4096;
  count = min(count + int(blockIdx.y), dsa::top);
  __shared__ float scores[1][dsa::top];
  int t = threadIdx.x, base = blockIdx.x * 256;
  for (int j = t / 32; j < count; j += 8) {
    float a = 0;
    for (int k = t % 32; k < 256; k += 32)
      a += q[base + k] * kv[j * 512 + k];
    a = sum32(a);
    if (t % 32 == 0)
      scores[0][j] = a / 16;
  }
  prefill_weighted<512>(scores, kv + 256, count, out + base);
}

template <class Acc>
__global__ void short_mqa_split(const float *q, const float *kv, int count,
                                float *peaks, Acc *masses, Acc *partial,
                                int stride, int splits) {
  int h = blockIdx.x, m = blockIdx.y, s = blockIdx.z;
  int t = threadIdx.x, w = t / 32, lane = t % 32;
  q += m * 4096 + h * 256;
  kv += m * stride;
  int n = min(count + m, dsa::top);
  int lo = int((long long)n * s / splits);
  int hi = int((long long)n * (s + 1) / splits);
  int len = hi - lo;
  __shared__ float scores[dsa::top];
  __shared__ float reduced[8];
  __shared__ float peak;
  // Keys congruent to the wave id mod 8, as the strict kernel assigns them.
  for (int j = w; j < len; j += 8) {
    float a = 0;
    for (int k = lane; k < 256; k += 32)
      a += q[k] * kv[(lo + j) * 512 + k];
    a = sum32(a);
    if (!lane)
      scores[j] = a / 16;
  }
  __syncthreads();
  // Block-wide max: thread strided, wave32 tree, then the eight waves in
  // order. Max is order independent, so this matches the serial scan.
  float mx = -INFINITY;
  for (int i = t; i < len; i += 256)
    mx = fmaxf(mx, scores[i]);
  mx = short_mqa_max32(mx);
  if (!lane)
    reduced[w] = mx;
  __syncthreads();
  if (!t) {
    float p = reduced[0];
    for (int i = 1; i < 8; i++)
      p = fmaxf(p, reduced[i]);
    peak = p;
  }
  __syncthreads();
  // Parallel exp and mass. Each element is touched once and the partial sums
  // are combined in a fixed order, so two runs agree bit for bit.
  Acc mass = 0;
  for (int i = t; i < len; i += 256) {
    float e = expf(scores[i] - peak);
    scores[i] = e;
    mass += e;
  }
  for (int step = 16; step; step /= 2)
    mass += __shfl_down(mass, step, 32);
  __shared__ Acc wave_mass[8];
  __syncthreads();
  if (!lane)
    wave_mass[w] = mass;
  __syncthreads();
  int base = (m * 16 + h) * splits + s;
  if (!t) {
    Acc total = 0;
    for (int i = 0; i < 8; i++)
      total += wave_mass[i];
    peaks[base] = peak;
    masses[base] = total;
  }
  // Unnormalised weighted sum over the slice, one thread per output channel,
  // keys in ascending order.
  Acc acc = 0;
  for (int i = 0; i < len; i++)
    acc += Acc(scores[i]) * kv[(lo + i) * 512 + 256 + t];
  partial[size_t(base) * 256 + t] = acc;
}

// Merge the splits: renormalise each split's max against the global max, add
// the masses and the partial outputs in split order, divide once. The order is
// fixed, so this is deterministic like the strict kernel (no atomicAdd).
template <class Acc>
__global__ void short_mqa_merge(const float *peaks, const Acc *masses,
                                const Acc *partial, int splits, float *out) {
  int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  int base = (m * 16 + h) * splits;
  float peak = peaks[base];
  for (int s = 1; s < splits; s++)
    peak = fmaxf(peak, peaks[base + s]);
  Acc mass = 0, acc = 0;
  for (int s = 0; s < splits; s++) {
    float p = peaks[base + s];
    float weight = p == -INFINITY ? 0.f : expf(p - peak);
    mass += masses[base + s] * weight;
    acc += partial[size_t(base + s) * 256 + d] * weight;
  }
  out[m * 4096 + h * 256 + d] = acc / mass;
}

// Split-K workspace. Kept by the caller so a stream capture never sees a
// hipMalloc; `short_mqa_launch` caches one per device for the model paths. It
// lives for the process on purpose (no destructor): freeing device memory from
// a static destructor can run after the HIP runtime has torn down.
template <class Acc = float> struct ShortMqaWorkspace {
  float *peaks = nullptr;
  Acc *masses = nullptr, *partial = nullptr;
  int tokens = 0, splits = 0;
  void reserve(int t, int s) {
    require(t > 0 && s > 0);
    if (peaks && t <= tokens && s <= splits)
      return;
    release();
    tokens = t;
    splits = s;
    size_t slots = size_t(t) * dsa::heads * s;
    HIP(hipMalloc(&peaks, slots * sizeof(float)));
    HIP(hipMalloc(&masses, slots * sizeof(Acc)));
    HIP(hipMalloc(&partial, slots * dsa::dim * sizeof(Acc)));
  }
  void release() {
    if (peaks)
      HIP(hipFree(peaks));
    if (masses)
      HIP(hipFree(masses));
    if (partial)
      HIP(hipFree(partial));
    peaks = nullptr;
    masses = partial = nullptr;
    tokens = splits = 0;
  }
};

// One key slice per block. `count` is the causal length of the first token;
// token m sees count + m keys, as in the strict kernel.
template <class Acc>
inline void short_mqa_launch_split(const float *q, const float *kv, int count,
                                   float *out, int stride, int tokens,
                                   int splits, ShortMqaWorkspace<Acc> &workspace,
                                   hipStream_t stream = 0) {
  require(tokens > 0 && splits > 0 && count > 0);
  workspace.reserve(tokens, splits);
  short_mqa_split<Acc><<<dim3(dsa::heads, tokens, splits), 256, 0, stream>>>(
      q, kv, count, workspace.peaks, workspace.masses, workspace.partial,
      stride, splits);
  HIP(hipGetLastError());
  short_mqa_merge<Acc><<<dim3(dsa::heads, tokens), 256, 0, stream>>>(
      workspace.peaks, workspace.masses, workspace.partial, splits, out);
  HIP(hipGetLastError());
}

inline bool short_mqa_f64() {
  static const bool enabled = [] {
    const char *e = std::getenv("UKA_NANO_SHORT_MQA_PARALLEL");
    return e && !std::strcmp(e, "f64");
  }();
  return enabled;
}

inline bool short_mqa_parallel_enabled() {
  static const bool on = [] {
    const char *e = std::getenv("UKA_NANO_SHORT_MQA_PARALLEL");
    return !short_mqa_f64() && e && *e && std::strcmp(e, "0") != 0;
  }();
  return on;
}

inline int short_mqa_splits(int count) {
  return short_mqa_math::splits_for(std::min(count, dsa::top));
}

// Entry point for the model paths. Without `UKA_NANO_SHORT_MQA_PARALLEL`
// this is the strict kernel, bit for bit. With it, a prefix long enough to be
// worth more than one key slice takes the split-K pair; a shorter one keeps the
// strict kernel, because a single split only re-orders the same work and adds a
// merge launch.
inline void short_mqa_launch(const float *q, const float *kv, int count,
                             float *out, int stride = 0, int tokens = 1) {
  int splits = short_mqa_splits(std::min(count + tokens - 1, dsa::top));
  if (splits > 1 && (short_mqa_parallel_enabled() || short_mqa_f64())) {
    static ShortMqaWorkspace<float> cached[8];
    static ShortMqaWorkspace<double> wide[8];
    int device = 0;
    HIP(hipGetDevice(&device));
    if (short_mqa_f64())
      short_mqa_launch_split(q, kv, count, out, stride, tokens, splits,
                             wide[device & 7]);
    else
      short_mqa_launch_split(q, kv, count, out, stride, tokens, splits,
                             cached[device & 7]);
    return;
  }
  if (tokens >= 16 || count >= 256)
    short_mqa_prefill<<<dim3(dsa::heads, tokens), 256>>>(q, kv, count, out, stride);
  else
    short_mqa<<<dim3(dsa::heads, tokens), 256>>>(q, kv, count, out, stride);
  HIP(hipGetLastError());
}
