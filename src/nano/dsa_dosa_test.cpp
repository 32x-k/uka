#include "dsa_dosa.hpp"
#include "dsa_exec.hpp"
#include <cstdio>
#include <cstring>
#include <random>

using namespace nano;
using namespace nano::dsa;
using namespace nano::dsa::dosa;
using Ids = std::vector<int>;
using Keys = std::vector<Block8>;

#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "line %d: %s\n", __LINE__, #x);                          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (false)

static bool valid(const Ids &ids, int n) {
  return int(ids.size()) == top && ids.front() >= 0 && ids.back() < n &&
         std::adjacent_find(ids.begin(), ids.end(),
                            std::greater_equal<int>()) == ids.end();
}

static float score(const Query8 &q, const Block8 &k) {
  float s = 0;
  for (int h = 0; h < ih; ++h) {
    auto &a = q.heads[h];
    s += q.mix[h] *
         std::max(0.f, dot(a.codes, k.codes, idim) * a.scale * k.scale);
  }
  return s;
}

static float bound(const Query8 &q, std::span<const Block8> keys) {
  Range box[idim], scales{INFINITY, -INFINITY};
  std::fill_n(box, idim, scales);
  for (auto &k : keys) {
    scales.add(k.scale);
    for (int i = 0; i < idim; i++)
      box[i].add(fp8(k.codes[i]));
  }
  float upper = 0;
  for (int h = 0; h < ih; h++) {
    float lane[32] = {};
    for (int i = 0; i < idim; i++)
      lane[i % 32] += bound_term(fp8(q.heads[h].codes[i]), box[i], q.mix[h]);
    upper += contribution(sum(lane), q.heads[h].scale, q.mix[h], scales);
  }
  return upper;
}

static int check_exact(const Query8 &q, const Keys &keys, const Vec &full,
                       const Ids &ref) {
  int n = full.size(), skipped = 0;
  Vec s(full.begin(), full.begin() + pool);
  auto seed = gvr::select_full(s, top);
  float floor = INFINITY;
  for (int i : seed)
    floor = std::min(floor, s[i]);
  s.resize(n, -INFINITY);
  for (int j = pool; j < n; j += block) {
    float upper = bound(q, std::span(keys).subspan(
                               j, std::min<size_t>(block, keys.size() - j)));
    bool skip = upper <= floor;
    skipped += skip;
    for (int i = j; i < std::min(j + block, n); i++) {
      CHECK(full[i] <= upper);
      if (!skip)
        s[i] = score(q, keys[i]);
    }
  }
  CHECK(gvr::select_full(s, top) == ref);
  return skipped;
}

// Emulate the tiled wave, including the lane mapping and reduction order.
static float tile_score(const Query8 &q, const Block8 &k) {
  float s = 0;
  for (int h = 0; h < ih; ++h) {
    auto &b = q.heads[h];
    float d[8];
    for (int lane = 0; lane < 8; ++lane) {
      float a[4] = {};
      for (int t = 0; t < 4; ++t)
        for (int i = lane + 8 * t; i < idim; i += 32)
          a[t] += fp8(b.codes[i]) * fp8(k.codes[i]);
      d[lane] = fold(a);
    }
    for (int step = 4; step; step /= 2)
      for (int i = 0; i < step; ++i)
        d[i] += d[i + step];
    s += q.mix[h] * std::max(0.f, d[0] * b.scale * k.scale);
  }
  return s;
}

enum Fixture { Uniform, Normal, Spike, Tie, Negative, Dense };
static void run(std::mt19937 &gen, int length, Fixture f) {
  const char *names[] = {"uniform", "normal",   "spike",
                         "tie",     "negative", "dense"};
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> uniform(-2, 2);
  Keys keys(length);
  for (auto &k : keys) {
    float x[idim];
    for (float &v : x) {
      v = f == Normal || f == Dense ? normal(gen) : uniform(gen);
      if (f == Negative)
        v = std::abs(v) + .125f;
      if (f == Tie)
        v = 1;
      if (f == Spike)
        v = gen() % 100 == 0 ? 16 : 0;
    }
    if (f == Dense)
      k.pack(x);
    else {
      k.scale = 1;
      for (int i = 0; i < idim; i++)
        k.codes[i] = encode8(x[i]);
    }
  }
  Query8 q[2]{};
  for (int h = 0; h < ih; h++) {
    float x[idim] = {};
    x[h] = 1;
    if (f == Dense)
      for (float &v : x)
        v = normal(gen);
    q[0].heads[h].pack(x);
    constexpr float weights[] = {1, .375f, -.125f, -.25f};
    q[0].mix[h] = f == Negative ? -std::abs(weights[h]) : weights[h];
  }
  q[1] = q[0];
  q[1].mix[1] *= 1.25f;
  if (f == Dense)
    for (int h = 0; h < ih; ++h) {
      float x[idim];
      for (float &v : x)
        v = normal(gen);
      q[1].heads[h].pack(x);
      q[1].mix[h] = normal(gen);
    }
  for (int m = 0; m < 2; m++) {
    int n = length - 1 + m;
    Vec full(n);
    for (int j = 0; j < n; j++)
      full[j] = score(q[m], keys[j]);
    auto ref = nano::dsa::select(full);
    CHECK(valid(ref, n));
    int skipped = check_exact(q[m], keys, full, ref);
    CHECK(f == Dense || skipped > 0);
    Vec tiled(n);
    for (int j = 0; j < n; ++j)
      tiled[j] = tile_score(q[m], keys[j]);
    CHECK(!std::memcmp(full.data(), tiled.data(), n * sizeof(float)));
    auto ids = gvr::select_full(tiled, top);
    CHECK(valid(ids, n));
    int hits = 0;
    for (int i : ids)
      hits += std::binary_search(ref.begin(), ref.end(), i);
    printf("%s n=%d skip=%d/%d recall=%d/%d\n", names[f], n, skipped,
           (n + block - 1) / block, hits, top);
    CHECK(hits == top);
  }
}
int main() {
  Ids ids(top);
  std::iota(ids.begin(), ids.end(), 0);
  CHECK(valid(ids, top));
  CHECK(!valid(ids, top - 1));
  ids[1] = 0;
  CHECK(!valid(ids, top));
  CHECK(!valid({}, top));
  const char *mode = "UKA_NANO_DSA_MODE";
  unsetenv(mode);
  unsetenv("UKA_NANO_DSA_GVR");
  unsetenv("UKA_NANO_DSA_STREAM_TOPK");
  CHECK(execution_config(top).for_pass(true) == Selector::Standard);
  CHECK(execution_config(top + 1).for_pass(true) == Selector::Plus);
  CHECK(execution_config(131072).for_pass(false) == Selector::Standard);
  CHECK(!use_tile(16, top) && use_tile(16, top + 1) && !use_tile(1, 131072));
  setenv(mode, "legacy", 1);
  CHECK(execution_config(131072).for_pass(true) == Selector::Standard);
  setenv(mode, "dosa", 1);
  CHECK(execution_config().for_pass(false) == Selector::Dosa);
  setenv(mode, "dosa++", 1);
  auto cfg = execution_config();
  CHECK(!cfg.stream && !cfg.gvr && cfg.for_pass(true) == Selector::Plus &&
        cfg.for_pass(false) == Selector::Standard);
  setenv(mode, "dosa++x", 1);
  CHECK(execution_config(131072).selector == Selector::Standard);
  std::mt19937 gen(18437);
  for (int n : {4096, 32768, 131072})
    for (auto f : {Uniform, Normal, Spike, Tie, Negative, Dense})
      run(gen, n, f);
  run(gen, 4103, Dense);
}
