#pragma once
#include "dsa.hpp"
#include <algorithm>
#include <cmath>

// Host mirror of the short-context MQA kernels in short_mqa.hpp.
//
// `short_mqa` keeps the decode path's serial rounding order: one thread scans
// the selected keys for the softmax and every output channel accumulates them
// in ascending key order. The split-K pair trades that order for occupancy
// (parallel max/exp/sum inside the block, one block per key slice, a second
// kernel to merge). Both paths agree on everything that is order independent -
// the per-key dot, the maximum, every exp - so the only differences are the
// order the mass is summed in and where the normalisation divides.
//
// This header is host-only and HIP-free, so the CPU test can pin the formulas,
// the split merge and the edge cases without a GPU. The kernels in
// short_mqa.hpp mirror it line by line; the GPU-side check is
// `uka-nano-bench --dsa-mqa`, which compares the real kernels.
namespace nano::short_mqa_math {
inline constexpr int dim = dsa::dim, heads = dsa::heads, top = dsa::top;
inline constexpr int lanes = 32, waves = 8, block = lanes * waves;
// Keys one split should cover and the widest split-K the launch uses. A full
// 2048-key prefix then becomes 16 heads x 8 slices = 128 blocks on the 64-CU
// primary GPU, while each ordered accumulation chain stays near 256 keys.
inline constexpr int split_target = 256, split_cap = 8;

// Lane-to-K order and the sum32 tree: lane l owns k = l, l + 32, ... and the
// wave reduces with steps 16, 8, 4, 2, 1.
inline float wave_dot(const float *q, const float *row) {
  float lane[lanes] = {};
  for (int k = 0; k < dim; k++)
    lane[k % lanes] += q[k] * row[k];
  for (int step = lanes / 2; step; step /= 2)
    for (int i = 0; i < step; i++)
      lane[i] += lane[i + step];
  return lane[0];
}

template <class Acc>
inline Acc wave_sum(const Acc (&value)[lanes]) {
  Acc lane[lanes];
  std::copy(value, value + lanes, lane);
  for (int step = lanes / 2; step; step /= 2)
    for (int i = 0; i < step; i++)
      lane[i] += lane[i + step];
  return lane[0];
}

inline float wave_max(const float (&value)[lanes]) {
  float lane[lanes];
  std::copy(value, value + lanes, lane);
  for (int step = lanes / 2; step; step /= 2)
    for (int i = 0; i < step; i++)
      lane[i] = std::max(lane[i], lane[i + step]);
  return lane[0];
}

// Keys of one split, as the launch divides them. `splits > count` leaves empty
// slices at the tail; every stage has to survive that.
inline void split_range(int count, int splits, int part, int &lo, int &hi) {
  lo = int((long long)count * part / splits);
  hi = int((long long)count * (part + 1) / splits);
}

// Scores of the keys [lo, lo + len): wave w owns the keys congruent to w mod 8,
// exactly as the strict kernel assigns them, so a score is bit-identical
// whether the slice is the whole prefix or one part of it.
inline void key_scores(const float *q, const float *kv, int lo, int len,
                       float *out) {
  for (int w = 0; w < waves; w++)
    for (int j = w; j < len; j += waves)
      out[j] = wave_dot(q, kv + size_t(lo + j) * 512) / 16;
}

// exp(x - peak) for every key with the serial mass, in the strict kernel's
// order. `in` may alias `p`.
inline float exp_serial(const float *in, int len, float *p, float &peak) {
  peak = in[0];
  for (int j = 1; j < len; j++)
    peak = std::max(in[j], peak);
  float mass = 0;
  for (int j = 0; j < len; j++) {
    p[j] = std::exp(in[j] - peak);
    mass += p[j];
  }
  return mass;
}

// The same values with the parallel reduction: thread t owns the keys
// t, t + 256, ..., the 32 lanes reduce in the sum32 tree and the eight wave
// sums are added in order. No atomics, so the result is deterministic. The
// maximum is order independent, so it is the same value `exp_serial` finds.
template <class Acc = float>
inline Acc exp_parallel(const float *in, int len, float *p, float &peak) {
  float wmax[waves];
  for (int w = 0; w < waves; w++) {
    float value[lanes];
    for (int lane = 0; lane < lanes; lane++) {
      float m = -INFINITY;
      for (int i = w * lanes + lane; i < len; i += block)
        m = std::max(m, in[i]);
      value[lane] = m;
    }
    wmax[w] = wave_max(value);
  }
  peak = wmax[0];
  for (int w = 1; w < waves; w++)
    peak = std::max(peak, wmax[w]);
  Acc wsum[waves];
  for (int w = 0; w < waves; w++) {
    Acc value[lanes];
    for (int lane = 0; lane < lanes; lane++) {
      Acc s = 0;
      for (int i = w * lanes + lane; i < len; i += block) {
        float e = std::exp(in[i] - peak);
        p[i] = e;
        s += e;
      }
      value[lane] = s;
    }
    wsum[w] = wave_sum(value);
  }
  Acc mass = 0;
  for (int w = 0; w < waves; w++)
    mass += wsum[w];
  return mass;
}

// One thread per output channel, keys in ascending order. The strict kernel
// normalises first and multiplies by 1/mass here; the split path accumulates
// the unnormalised products and divides once in the merge.
template <class Acc>
inline void weighted_sum(const float *kv, int lo, int len, const float *p,
                         Acc *out) {
  for (int d = 0; d < dim; d++) {
    Acc a = 0;
    for (int j = 0; j < len; j++)
      a += Acc(p[j]) * kv[size_t(lo + j) * 512 + 256 + d];
    out[d] = a;
  }
}

// The strict kernel for one (head, token). `kv` points at the token's first
// key row and `scratch` holds `top` floats.
inline void strict_attention(const float *q, const float *kv, int count,
                             float *out, float *scratch) {
  int n = std::min(count, top);
  require(n > 0);
  key_scores(q, kv, 0, n, scratch);
  float peak, mass = exp_serial(scratch, n, scratch, peak);
  for (int j = 0; j < n; j++)
    scratch[j] /= mass;
  weighted_sum(kv, 0, n, scratch, out);
}

// The strict kernel with the single normalisation the split path uses. With
// one split the merge reduces to exactly this normalisation, so the two must
// agree bit for bit; that is the reference the CPU test checks the merge order
// against.
inline void serial_attention(const float *q, const float *kv, int count,
                             float *out, float *scratch) {
  int n = std::min(count, top);
  require(n > 0);
  key_scores(q, kv, 0, n, scratch);
  float peak, mass = exp_serial(scratch, n, scratch, peak);
  weighted_sum(kv, 0, n, scratch, out);
  for (int d = 0; d < dim; d++)
    out[d] /= mass;
}

// One split of the split-K path: keys [lo, hi) with their own max, mass and
// partial output. An empty slice reports peak = -inf and mass = 0, which the
// merge turns into a zero weight.
template <class Acc>
inline void split_attention(const float *q, const float *kv, int lo, int hi,
                            float *scratch, Acc *partial, float &peak,
                            Acc &mass) {
  int len = hi - lo;
  key_scores(q, kv, lo, len, scratch);
  mass = exp_parallel<Acc>(scratch, len, scratch, peak);
  weighted_sum(kv, lo, len, scratch, partial);
}

// Merge the splits: renormalise each split's max against the global max, add
// the masses and the partial outputs in split order, normalise once.
template <class Acc>
inline void merge_splits(const float *peaks, const Acc *masses,
                         const Acc *partial, int splits, float *out) {
  float peak = peaks[0];
  for (int s = 1; s < splits; s++)
    peak = std::max(peak, peaks[s]);
  Acc mass = 0, acc[dim] = {};
  for (int s = 0; s < splits; s++) {
    float weight = peaks[s] == -INFINITY ? 0.f : std::exp(peaks[s] - peak);
    mass += masses[s] * weight;
    for (int d = 0; d < dim; d++)
      acc[d] += partial[s * dim + d] * weight;
  }
  for (int d = 0; d < dim; d++)
    out[d] = acc[d] / mass;
}

// The whole split-K path for one (head, token). `peaks` and `masses` hold
// `splits` entries each, `partial` holds `splits * dim` and `scratch` `top`.
template <class Acc>
inline void parallel_attention(const float *q, const float *kv, int count,
                               int splits, float *out, float *scratch,
                               float *peaks, Acc *masses, Acc *partial) {
  int n = std::min(count, top);
  require(n > 0 && splits > 0);
  for (int s = 0; s < splits; s++) {
    int lo, hi;
    split_range(n, splits, s, lo, hi);
    split_attention(q, kv, lo, hi, scratch, partial + s * dim, peaks[s],
                    masses[s]);
  }
  merge_splits(peaks, masses, partial, splits, out);
}

// Split count the launch picks for a causal prefix of `count` keys.
inline int splits_for(int count) {
  return std::clamp((count + split_target - 1) / split_target, 1, split_cap);
}
} // namespace nano::short_mqa_math
