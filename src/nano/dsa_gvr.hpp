#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <vector>

// Host mirrors of the coarse value-range selector and sampled stream.
namespace nano::dsa::gvr {
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Bound on the candidate window. The device paths allocate this per query;
// when the sampled threshold admits more, the exact radix fallback runs.
constexpr int cap_default = 8192;
constexpr int sample_default = 4096;

// Order-preserving float transform. -0 is folded into +0 so the cutoff agrees
// with the reference's `scores[a] == scores[b]` tie handling.
inline u32 key(float x) {
  u32 u = std::bit_cast<u32>(x == 0.f ? 0.f : x);
  return (u >> 31) ? ~u : (u ^ 0x80000000u);
}

// Descending composite order: score first, then the smaller position wins.
inline u64 composite(u32 k, int i) { return (u64(k) << 32) | u64(~u32(i)); }
inline int position(u64 c) { return int(~u32(c & 0xffffffffu)); }

// k-th largest composite value (1-based). Values are unique because the
// position occupies the low word, so exactly k composites are >= the result.
inline u64 kth_composite(const std::vector<u64> &v, int k) {
  if (v.empty() || k <= 0)
    return ~u64(0);
  k = std::min<int>(k, static_cast<int>(v.size()));
  u64 prefix = 0, mask = 0;
  int needed = k;
  for (int shift = 56; shift >= 0; shift -= 8) {
    int hist[256] = {};
    for (u64 c : v)
      if ((c & mask) == prefix)
        hist[int((c >> shift) & 255)]++;
    int b = 255;
    while (b > 0 && needed > hist[b])
      needed -= hist[b--];
    prefix |= u64(b) << shift;
    mask |= u64(255) << shift;
  }
  return prefix;
}

// The scalar reference: sort by (score desc, position asc), take k, then
// report the positions in ascending order, matching dsa::select().
inline std::vector<int> select_reference(const std::vector<float> &scores,
                                         int k) {
  int n = int(scores.size());
  k = std::min(k, n);
  std::vector<u64> c(static_cast<size_t>(n));
  for (int i = 0; i < n; i++)
    c[size_t(i)] = composite(key(scores[i]), i);
  std::sort(c.begin(), c.end(), std::greater<u64>());
  std::vector<int> ids;
  ids.reserve(size_t(k));
  for (int i = 0; i < k; i++)
    ids.push_back(position(c[size_t(i)]));
  std::sort(ids.begin(), ids.end());
  return ids;
}

// Exact cutoff + compaction over the full score array. This is the fallback
// the device finalizers use when the sampled window is not usable.
inline std::vector<int> select_full(const std::vector<float> &scores, int k) {
  int n = int(scores.size());
  k = std::min(k, n);
  if (k <= 0)
    return {};
  std::vector<u64> c(static_cast<size_t>(n));
  for (int i = 0; i < n; i++)
    c[size_t(i)] = composite(key(scores[i]), i);
  u64 cutoff = kth_composite(c, k);
  std::vector<int> ids;
  ids.reserve(size_t(k));
  for (u64 x : c)
    if (x >= cutoff)
      ids.push_back(position(x));
  std::sort(ids.begin(), ids.end());
  return ids;
}

// Exact selection over a candidate window (already filtered by the sampled
// threshold). The window order does not matter: the composite key carries the
// position and the output is sorted, so the result is deterministic even when
// the device appended candidates from several workgroups in any order.
inline std::vector<int> select_candidates(const std::vector<u64> &cands,
                                          int k) {
  k = std::min<int>(k, static_cast<int>(cands.size()));
  if (k <= 0)
    return {};
  u64 cutoff = kth_composite(cands, k);
  std::vector<int> ids;
  ids.reserve(size_t(k));
  for (u64 c : cands)
    if (c >= cutoff)
      ids.push_back(position(c));
  std::sort(ids.begin(), ids.end());
  return ids;
}

struct Estimate {
  int samples = 0, rank = 0;
  u32 threshold = 0;
  bool valid = false;
};

// Self-sampling threshold: take the sample order statistic that corresponds to
// rank k of the full range, then lower it by a slice of the sampled value
// range. The estimate is only a filter hint; the exact finalizer decides
// whether the resulting window is usable and otherwise runs the full radix
// pass.
inline Estimate estimate(const std::vector<float> &scores, int k,
                         int sample_limit = sample_default) {
  Estimate e;
  int n = int(scores.size());
  if (n <= 0 || k <= 0)
    return e;
  int s = std::min(n, std::max(1, sample_limit));
  e.samples = s;
  e.rank = std::min(
      s, std::max(
             1, static_cast<int>((static_cast<long long>(k) * s + n - 1) / n)));
  std::vector<u32> keys(static_cast<size_t>(s));
  u32 lo = ~u32(0);
  for (int j = 0; j < s; j++) {
    int idx = static_cast<int>((static_cast<long long>(j) * n) / s);
    keys[size_t(j)] = key(scores[size_t(idx)]);
    lo = std::min(lo, keys[size_t(j)]);
  }
  std::sort(keys.begin(), keys.end(), std::greater<u32>());
  u32 hi = keys[size_t(e.rank - 1)];
  u32 span = hi > lo ? hi - lo : 0;
  u32 margin = std::max<u32>(256, span / 128);
  e.threshold = hi > margin ? hi - margin : 0;
  e.valid = true;
  return e;
}

struct Stats {
  Estimate estimate;
  int candidates = 0;
  bool fallback = false;
};

// Match the GPU's 12 + 10 + 10 bit refinement, then resolve ties in
// position order. The capacity only affects local staging on the device.
inline std::vector<int> select_gvr(const std::vector<float> &scores, int k,
                                   int cap = cap_default, Stats *st = nullptr) {
  int n = int(scores.size());
  if (st)
    *st = {};
  if (k <= 0)
    return {};
  unsigned prefix = 0, mask = 0;
  int need = std::min(n, k);
  if (!need)
    return {};
  for (int shift : {20, 10, 0}) {
    int hist[4096] = {};
    int last = shift == 20 ? 4095 : 1023;
    for (float v : scores) {
      unsigned u = key(v);
      if ((u & mask) == prefix)
        ++hist[(u >> shift) & last];
    }
    int b = last;
    while (b > 0 && need > hist[b])
      need -= hist[b--];
    prefix |= unsigned(b) << shift;
    mask |= unsigned(last) << shift;
    if (st && shift == 20) {
      st->candidates = hist[b];
      st->fallback = hist[b] > std::min(4096, cap);
    }
  }
  std::vector<int> ids;
  for (int i = 0; i < n; i++) {
    auto u = key(scores[i]);
    if (u > prefix || (u == prefix && need-- > 0))
      ids.push_back(i);
  }
  return ids;
}

using StreamStats = Stats;
inline std::vector<int> select_stream(const std::vector<float> &scores, int k,
                                      int block = 2048, int cap = cap_default,
                                      Stats *st = nullptr) {
  if (st)
    *st = {};
  int n = int(scores.size());
  k = std::min(k, n);
  if (k <= 0)
    return {};
  if (n <= k) {
    std::vector<int> ids(static_cast<size_t>(n));
    std::iota(ids.begin(), ids.end(), 0);
    return ids;
  }
  Estimate e = estimate(scores, k);
  std::vector<u64> cands;
  cands.reserve(size_t(std::min(n, std::max(cap, k))));
  int count = 0;
  block = std::max(1, block);
  for (int base = 0; base < n; base += block)
    for (int i = base; i < std::min(n, base + block); i++) {
      u32 u = key(scores[size_t(i)]);
      if (u < e.threshold)
        continue;
      count++;
      if (count <= cap)
        cands.push_back(composite(u, i));
    }
  if (st) {
    st->estimate = e;
    st->candidates = count;
    st->fallback = count < k || count > cap;
  }
  if (count < k || count > cap)
    return select_full(scores, k);
  return select_candidates(cands, k);
}

} // namespace nano::dsa::gvr
