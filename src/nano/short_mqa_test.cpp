// CPU oracle for the short-context MQA split-K path (src/nano/short_mqa.hpp).
//
// The device kernels cannot run in the cpu-fast lane, so this test pins the
// arithmetic they mirror: the per-key dot and its wave reduction, the parallel
// max/exp/mass reduction, the split boundaries, the split merge and the
// normalisation. It also pins the two properties the split path is allowed to
// rely on:
//
//   * the maximum and every exp value are bit-identical to the strict kernel,
//     because both are order independent;
//   * with one split the merge reduces to a single normalisation, so it is
//     bit-identical to the serial accumulation of the same keys, and with
//     uniform scores each split's mass is its exact key count.
//
// Edge cases: len = 1, 31, 32, 64, 512, 2048, empty slices (splits > count),
// extreme logits, and no NaN/Inf for any finite input.
#include "short_mqa_math.hpp"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace nano;
using namespace nano::short_mqa_math;

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    printf("FAIL %s\n", what);
    ++failures;
  }
}

// ULP distance between two floats, sign-ordered.
long long ulp(float a, float b) {
  auto order = [](float v) {
    long long u = std::bit_cast<int>(v);
    return u < 0 ? 0x80000000LL - u : u;
  };
  return std::llabs(order(a) - order(b));
}

struct Diff {
  double max_abs = 0, max_rel = 0;
  long long max_ulp = 0;
};

Diff compare(const std::vector<float> &a, const std::vector<float> &b) {
  Diff d;
  double scale = 0;
  for (float v : a)
    scale = std::max(scale, double(std::abs(v)));
  for (size_t i = 0; i < a.size(); i++) {
    d.max_abs = std::max(d.max_abs, double(std::abs(double(a[i]) - b[i])));
    d.max_ulp = std::max(d.max_ulp, ulp(a[i], b[i]));
  }
  d.max_rel = d.max_abs / std::max(scale, 1e-30);
  return d;
}

// Split boundaries have to tile [0, count) without gaps or overlap, including
// when there are more splits than keys.
void check_ranges() {
  for (int count : {1, 31, 32, 64, 512, 2048})
    for (int splits : {1, 2, 3, 8, 16}) {
      int next = 0;
      for (int s = 0; s < splits; s++) {
        int lo, hi;
        split_range(count, splits, s, lo, hi);
        check(lo == next && hi >= lo, "split range tiles");
        next = hi;
      }
      check(next == count, "split range covers count");
    }
}

// Launch policy: one split per 256 keys, capped at 8.
void check_policy() {
  check(splits_for(1) == 1, "policy len=1");
  check(splits_for(31) == 1, "policy len=31");
  check(splits_for(32) == 1, "policy len=32");
  check(splits_for(64) == 1, "policy len=64");
  check(splits_for(256) == 1, "policy len=256");
  check(splits_for(257) == 2, "policy len=257");
  check(splits_for(512) == 2, "policy len=512");
  check(splits_for(513) == 3, "policy len=513");
  check(splits_for(2048) == 8, "policy len=2048");
  check(splits_for(4096) == split_cap, "policy cap");
}

// pattern 0: random logits, 1: every score exactly zero, 2: one key dominates.
void run_case(int count, int pattern, float scale, double tol) {
  std::vector<float> q(dim), kv(size_t(count) * 512);
  std::mt19937 gen(0x5eedu + unsigned(count) * 31u + unsigned(pattern));
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  for (auto &v : q)
    v = unit(gen) * scale;
  for (auto &v : kv)
    v = unit(gen) * scale;
  if (pattern == 1)
    std::fill(q.begin(), q.end(), 0.f);
  if (pattern == 2) {
    std::fill(q.begin(), q.end(), 0.f);
    q[0] = 1e30f;
  }
  const int n = std::min(count, top);
  const char *name = pattern == 0   ? "random"
                     : pattern == 1 ? "uniform"
                                    : "extreme";

  std::vector<float> strict(dim), serial(dim), got(dim), again(dim);
  std::vector<float> scratch(top), raw(n), ps(n), pp(n);
  strict_attention(q.data(), kv.data(), n, strict.data(), scratch.data());
  serial_attention(q.data(), kv.data(), n, serial.data(), scratch.data());

  // The maximum and every exp must match the strict scan bit for bit.
  key_scores(q.data(), kv.data(), 0, n, scratch.data());
  std::copy(scratch.begin(), scratch.begin() + n, raw.begin());
  float peak_s = 0, peak_p = 0;
  float mass_s = exp_serial(raw.data(), n, ps.data(), peak_s);
  float mass_p = exp_parallel(raw.data(), n, pp.data(), peak_p);
  check(peak_s == peak_p, "peak bit-exact");
  check(std::memcmp(ps.data(), pp.data(), size_t(n) * sizeof(float)) == 0,
        "exp bit-exact");
  check(std::abs(mass_s - mass_p) <= 1e-6f * mass_s, "mass order");
  for (int i = 0; i < n; i++) {
    check(std::isfinite(ps[i]) && ps[i] >= 0 && ps[i] <= 1, "exp finite");
    check(pp[i] == ps[i], "exp element");
  }

  Diff worst_strict, worst_serial;
  long long worst_ulp = 0;
  for (int splits : {1, 2, 3, 8, 16}) {
    std::vector<float> peaks(splits), masses(splits), partial(size_t(splits) * dim);
    parallel_attention(q.data(), kv.data(), n, splits, got.data(),
                       scratch.data(), peaks.data(), masses.data(),
                       partial.data());
    parallel_attention(q.data(), kv.data(), n, splits, again.data(),
                       scratch.data(), peaks.data(), masses.data(),
                       partial.data());
    check(std::memcmp(got.data(), again.data(), dim * sizeof(float)) == 0,
          "deterministic");
    for (float v : got)
      check(std::isfinite(v), "output finite");

    std::vector<double> mass64(splits), partial64(size_t(splits) * dim);
    parallel_attention(q.data(), kv.data(), n, splits, again.data(),
                       scratch.data(), peaks.data(), mass64.data(),
                       partial64.data());
    for (float v : again)
      check(std::isfinite(v), "FP64 output finite");
    check(compare(strict, again).max_rel <= tol, "FP64 vs strict");

    auto ds = compare(strict, got);
    auto dq = compare(serial, got);
    worst_strict.max_rel = std::max(worst_strict.max_rel, ds.max_rel);
    worst_strict.max_abs = std::max(worst_strict.max_abs, ds.max_abs);
    worst_serial.max_rel = std::max(worst_serial.max_rel, dq.max_rel);
    worst_serial.max_abs = std::max(worst_serial.max_abs, dq.max_abs);
    worst_ulp = std::max(worst_ulp, ds.max_ulp);

    check(ds.max_rel <= tol, "split-K within tolerance of strict");
    check(dq.max_rel <= tol, "split-K within tolerance of serial order");

    // Every weight is exp(peak - peak) = 1, so each split's mass is its exact
    // key count and the merge adds those integers exactly. With one split the
    // merge reduces to the single normalisation of `serial_attention`, so it
    // has to land on the serial bits.
    if (pattern == 1) {
      if (splits == 1)
        check(std::memcmp(serial.data(), got.data(), dim * sizeof(float)) == 0,
              "uniform scores single split bit-exact");
      for (int s = 0; s < splits; s++) {
        int lo, hi;
        split_range(n, splits, s, lo, hi);
        check(masses[s] == float(hi - lo), "uniform split mass exact");
      }
    }
  }
  printf("%-8s n=%4d max_abs=%.3g rel=%.3g ulp=%lld (vs serial rel=%.3g)\n",
         name, n, worst_strict.max_abs, worst_strict.max_rel, worst_ulp,
         worst_serial.max_rel);
}

// The strict kernel's first-key case: one key means p = 1 and the output is
// exactly that key's value row.
void check_single_key() {
  std::vector<float> q(dim), kv(512), out(dim), scratch(top);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> unit(-2.f, 2.f);
  for (auto &v : q)
    v = unit(gen);
  for (auto &v : kv)
    v = unit(gen);
  strict_attention(q.data(), kv.data(), 1, out.data(), scratch.data());
  check(std::memcmp(out.data(), kv.data() + 256, dim * sizeof(float)) == 0,
        "single key is the value row");
  for (int splits : {1, 8, 16}) {
    std::vector<float> peaks(splits), masses(splits), partial(size_t(splits) * dim);
    parallel_attention(q.data(), kv.data(), 1, splits, out.data(),
                       scratch.data(), peaks.data(), masses.data(),
                       partial.data());
    check(std::memcmp(out.data(), kv.data() + 256, dim * sizeof(float)) == 0,
          "single key split-K is the value row");
  }
}

// A prefix beyond the DSA top-k keeps the strict kernel's clamp.
void check_wide_accumulation() {
  // A float partial loses the unit between the two large values.
  float q[dim] = {}, kv[6 * 512] = {}, out[dim], scratch[top], peaks[2];
  double masses[2], partial[2 * dim];
  kv[256] = 0x1p30f;
  kv[512 + 256] = 1;
  kv[1024 + 256] = -0x1p30f;
  parallel_attention(q, kv, 6, 2, out, scratch, peaks, masses, partial);
  check(partial[0] == 1 && out[0] == 1.f / 6, "FP64 cancellation");
  float logits[2] = {0, -20}, peak;
  double mass = exp_parallel<double>(logits, 2, scratch, peak);
  check(mass == 1.0 + double(scratch[1]) && mass > 1, "FP64 mass");
}

void check_top_clamp() {
  std::vector<float> q(dim), kv(size_t(top + 3) * 512), out(dim), scratch(top),
      peaks(8), masses(8), partial(size_t(8) * dim);
  std::mt19937 gen(11);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  for (auto &v : q)
    v = unit(gen);
  for (auto &v : kv)
    v = unit(gen);
  parallel_attention(q.data(), kv.data(), top + 3, 8, out.data(),
                     scratch.data(), peaks.data(), masses.data(),
                     partial.data());
  std::vector<float> ref(dim), scratch2(top);
  strict_attention(q.data(), kv.data(), top + 3, ref.data(), scratch2.data());
  check(compare(ref, out).max_rel <= 1e-5, "top-k clamp");
}
} // namespace

int main() {
  check_ranges();
  check_policy();
  check_single_key();
  for (int count : {1, 31, 32, 64, 512, 2048}) {
    run_case(count, 0, 1.f, 1e-5);
    run_case(count, 1, 1.f, 1e-5);
    run_case(count, 2, 1.f, 1e-5);
  }
  // Wide logits: the products stay finite, the exponentials underflow.
  run_case(512, 0, 1e17f, 1e-5);
  check_wide_accumulation();
  check_top_clamp();
  if (failures) {
    printf("%d check(s) failed\n", failures);
    return 1;
  }
  puts("short_mqa split-K CPU oracle: PASS");
  return 0;
}
