#include "dsa_gvr.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace nano::dsa::gvr;

static int failures = 0;
static void check(bool ok, const std::string &what) {
  if (!ok) {
    fprintf(stderr, "FAIL %s\n", what.c_str());
    failures++;
  }
}

enum Dist {
  Uniform,
  Normal,
  Spike,
  AllTies,
  BoundaryTies,
  Negative,
  Increasing,
  Decreasing,
  Extreme,
  DistCount
};

static const char *name(Dist d) {
  switch (d) {
  case Uniform:
    return "uniform";
  case Normal:
    return "normal";
  case Spike:
    return "spike";
  case AllTies:
    return "all-ties";
  case BoundaryTies:
    return "boundary-ties";
  case Negative:
    return "negative";
  case Increasing:
    return "increasing";
  case Decreasing:
    return "decreasing";
  default:
    return "extreme";
  }
}

static std::vector<float> make(int n, Dist d, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> s(static_cast<size_t>(n));
  for (int i = 0; i < n; i++) {
    float v = 0;
    switch (d) {
    case Uniform:
      v = unit(rng);
      break;
    case Normal:
      v = normal(rng);
      break;
    case Spike:
      v = (rng() % 1000 == 0) ? unit(rng) * 1000.f : 0.f;
      break;
    case AllTies:
      v = 1.25f;
      break;
    case BoundaryTies:
      // A dense run of equal scores straddles the top-k boundary.
      v = i < 2048 ? 2.f + float(i) * 1e-3f
                   : (i < 4096 ? 1.f : float((i * 37) % 1000) / 1000.f);
      break;
    case Negative:
      v = -1.f - std::abs(unit(rng)) * 9.f;
      break;
    case Increasing:
      v = float(i) * 1e-3f;
      break;
    case Decreasing:
      v = -float(i) * 1e-3f;
      break;
    case Extreme:
      switch (i % 8) {
      case 0:
        v = 0.f;
        break;
      case 1:
        v = -0.f;
        break;
      case 2:
        v = 1e-40f;
        break;
      case 3:
        v = -1e-40f;
        break;
      case 4:
        v = 3.4e38f;
        break;
      case 5:
        v = -3.4e38f;
        break;
      case 6:
        v = 1e-30f;
        break;
      default:
        v = -1e-30f;
        break;
      }
      break;
    default:
      break;
    }
    s[size_t(i)] = v;
  }
  return s;
}

static void run(int n, Dist d) {
  std::vector<float> scores = make(n, d, unsigned(n) * 131u + unsigned(d));
  int k = std::min<int>(2048, n);
  std::vector<int> ref = select_reference(scores, k);
  check(int(ref.size()) == k, "reference size");
  for (int i = 1; i < int(ref.size()); i++)
    check(ref[size_t(i - 1)] < ref[size_t(i)], "reference ascending");

  std::vector<int> full = select_full(scores, k);
  check(full == ref, std::string("full radix ") + name(d) + " n=" +
                         std::to_string(n));

  for (int cap : {2048, 4096, 8192}) {
    Stats st;
    std::vector<int> a = select_gvr(scores, k, cap, &st);
    check(a == ref, std::string("gvr cap=") + std::to_string(cap) + " " +
                        name(d) + " n=" + std::to_string(n));
    Stats st2;
    std::vector<int> b = select_gvr(scores, k, cap, &st2);
    check(a == b, std::string("gvr deterministic cap=") +
                      std::to_string(cap) + " " + name(d) + " n=" +
                      std::to_string(n));
    check(st.candidates == st2.candidates && st.fallback == st2.fallback,
          "gvr stable stats");
  }

  // Streaming: the window is fed one tile at a time, never a full score array.
  for (int block : {257, 1024, 4096, 8192})
    for (int cap : {2048, 4096, 8192, 16384}) {
      StreamStats st;
      std::vector<int> a = select_stream(scores, k, block, cap, &st);
      check(a == ref, std::string("stream block=") + std::to_string(block) +
                          " cap=" + std::to_string(cap) + " " + name(d) +
                          " n=" + std::to_string(n));
      StreamStats st2;
      std::vector<int> b = select_stream(scores, k, block, cap, &st2);
      check(a == b, "stream deterministic");
      check(st.compactions == st2.compactions, "stream stable stats");
    }
  printf("ok %-14s n=%6d k=%d\n", name(d), n, k);
}

static void short_ranges() {
  for (int n : {1, 2, 17, 2047, 2048}) {
    for (Dist d : {Uniform, AllTies, Extreme}) {
      std::vector<float> scores = make(n, d, unsigned(n) * 7u + unsigned(d));
      int k = std::min<int>(2048, n);
      std::vector<int> ref = select_reference(scores, k);
      check(select_full(scores, k) == ref, "short full");
      check(select_gvr(scores, k) == ref, "short gvr");
      check(select_stream(scores, k, 257, 4096) == ref, "short stream");
    }
  }
  printf("ok short ranges\n");
}

int main() {
  for (int n : {2049, 4096, 8192, 32768, 131072})
    for (int d = 0; d < DistCount; d++)
      run(n, Dist(d));
  short_ranges();
  if (failures) {
    fprintf(stderr, "dsa_gvr: %d failure(s)\n", failures);
    return 1;
  }
  puts("dsa_gvr: exact top-k parity across all lengths and distributions");
  return 0;
}
