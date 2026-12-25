#include "dsa_block.hpp"
#include "dsa_exec.hpp"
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
  check(full == ref,
        std::string("full radix ") + name(d) + " n=" + std::to_string(n));

  for (int cap : {2048, 4096, 8192}) {
    Stats st;
    std::vector<int> a = select_gvr(scores, k, cap, &st);
    check(a == ref, std::string("gvr cap=") + std::to_string(cap) + " " +
                        name(d) + " n=" + std::to_string(n));
    Stats st2;
    std::vector<int> b = select_gvr(scores, k, cap, &st2);
    check(a == b, std::string("gvr deterministic cap=") + std::to_string(cap) +
                      " " + name(d) + " n=" + std::to_string(n));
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
      check(st.candidates == st2.candidates && st.fallback == st2.fallback,
            "stream stable stats");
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

static void execution_tests() {
  using namespace nano::dsa;
  const char *mode = "UKA_NANO_DSA_MODE", *g = "UKA_NANO_DSA_GVR",
             *s = "UKA_NANO_DSA_STREAM_TOPK", *f = "UKA_NANO_DSA_FP8";
  for (auto v : {mode, g, s, f})
    unsetenv(v);
  unsetenv("UKA_NANO_DSA_RADIX");
  check(!window_size(16, execution_config()), "default");
  for (const char *bits : {"10", "11", "11x"}) {
    setenv("UKA_NANO_DSA_RADIX", bits, 1);
    auto plan = execution_config(131072);
    check(plan.radix == (bits[2] ? 0 : std::atoi(bits)), "radix override");
    check(!window_size(16, plan) && !plan.use_gvr(top), "radix short");
    check(plan.use_gvr(top + 1) == !bits[2], "radix long");
  }
  unsetenv("UKA_NANO_DSA_RADIX");
  setenv(mode, "auto", 1);
  check(!window_size(16, execution_config(gvr_start - 1)), "short allocation");
  auto automatic = execution_config(131072);
  check(!window_size(16, automatic) && automatic.reuse_attention() &&
            !automatic.use_gvr(gvr_start - 1) &&
            automatic.use_gvr(gvr_start), "GVR crossover");
  setenv(g, "0", 1);
  check(!execution_config(131072).use_gvr(131072), "force choose");
  setenv(g, "1", 1);
  check(execution_config(131072).use_gvr(4096), "force GVR");
  auto cfg = execution_config();
  check(cfg.gvr && !cfg.stream && !cfg.fp8_fusion, "gvr alone");
  check(window_size(16, cfg) == 1311232, "two padded counters");
  check(attention_bytes(16, 2048, cfg) == 64ul << 20, "single gather");
  unsetenv(g);
  setenv(s, "1", 1);
  check(execution_config().stream, "stream alone");
  setenv(g, "1", 1);
  setenv(f, "1", 1);
  cfg = execution_config();
  check(!cfg.gvr && cfg.stream && cfg.fp8_fusion &&
            attention_bytes(16, 2048, cfg) == 2ul << 20,
        "stream + fp8");
  setenv(mode, "legacy", 1);
  check(!window_size(16, execution_config()) && !fusion_requested(),
        "legacy override");
  for (int rows = 1; rows <= 16; rows++)
    for (int pos : {0, 2032, 2047, 2048, 2049, 4080, 4095, 4096}) {
      int waves = ((batch_samples(pos, rows) + 3) / 4) * 4;
      for (int m = 0; m < rows; m++)
        check(waves >= std::min(pos + m + 1, 4096), "last sample covered");
      check(needs_selection(pos, rows, 2048) == (pos > 2048 - rows),
            "causal boundary");
    }
  std::mt19937 gen(35031);
  std::normal_distribution<float> normal;
  auto first = benchmark_row(gen, normal);
  for (int i = 0; i < 256; i++) {
    auto row = benchmark_row(gen, normal);
    check(std::memcmp(first.key.codes, row.key.codes, 128) != 0,
          "distinct packed keys");
  }
  StreamStats st;
  auto ties = std::vector<float>(8193, 1.f);
  auto ids = select_stream(ties, 2048, 257, 8192, &st);
  check(st.fallback && st.candidates == 8193 &&
            ids == select_reference(ties, 2048),
        "overflow requires full selection");
  auto biased = std::vector<float>(16384, 0.f);
  for (int i = 0; i < 16384; i += 4)
    biased[i] = float(i + 1);
  ids = select_stream(biased, 2048, 257, 8192, &st);
  check(st.fallback && st.candidates < 2048 &&
            ids == select_reference(biased, 2048),
        "underfill");
}

int main() {
  execution_tests();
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
