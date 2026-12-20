#pragma once
#include "reference.hpp"

namespace nano::dsa {
constexpr int heads = 16, dim = 256, ih = 4, idim = 128, top = 2048;
using Codes = std::vector<byte>;
struct Cache {
  int n;
  Codes iq, ik, q, k, v;
  std::array<float, ih> mix{};
  explicit Cache(int count) : n(count) {
    require(n > 0 && n <= 1048576);
    iq.resize(ih * idim);
    ik.resize(n * idim);
    q.resize(heads * dim);
    k.resize(n * dim);
    v.resize(n * dim);
  }
};
inline std::vector<int> select(Input scores) {
  require(!scores.empty() && scores.size() <= 1048576);
  for (float x : scores)
    require(std::isfinite(x));
  std::vector<int> ids(scores.size());
  std::iota(ids.begin(), ids.end(), 0);
  int take = std::min(top, int(scores.size()));
  std::partial_sort(
      ids.begin(), ids.begin() + take, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
      });
  ids.resize(take);
  std::sort(ids.begin(), ids.end());
  return ids;
}
inline float sum(float *lane) {
  for (int step = 16; step; step /= 2)
    for (int i = 0; i < step; i++)
      lane[i] += lane[i + step];
  return lane[0];
}
inline float dot(const byte *a, const byte *b, int n) {
  float lane[32] = {};
  for (int i = 0; i < n; i++)
    lane[i % 32] += fp8(a[i]) * fp8(b[i]);
  return sum(lane);
}
struct Result {
  Vec scores;
  std::vector<int> ids;
  Vec output;
};
inline Result reference(const Cache &c) {
  require(c.n > 0 && c.n <= 1048576 && c.iq.size() == ih * idim &&
          c.ik.size() == size_t(c.n) * idim && c.q.size() == heads * dim &&
          c.k.size() == size_t(c.n) * dim && c.v.size() == c.k.size());
  Result r;
  for (int j = 0; j < c.n; j++) {
    float s = 0;
    for (int h = 0; h < ih; h++)
      s += c.mix[h] * std::max(0.f, dot(c.iq.data() + h * idim,
                                        c.ik.data() + j * idim, idim));
    r.scores.push_back(s);
  }
  r.ids = select(r.scores);
  int count = r.ids.size();
  for (int h = 0; h < heads; h++) {
    Vec logits;
    for (int j : r.ids)
      logits.push_back(dot(c.q.data() + h * dim, c.k.data() + j * dim, dim) /
                       16);
    float peak = *std::max_element(logits.begin(), logits.end());
    float mass[32] = {};
    for (int i = 0; i < count; i++) {
      logits[i] = float(std::exp(double(logits[i] - peak)));
      mass[i % 32] += logits[i];
    }
    float inv = float(1. / sum(mass));
    for (int d = 0; d < dim; d++) {
      float lane[32] = {};
      for (int i = 0; i < count; i++)
        lane[i % 32] += logits[i] * fp8(c.v[r.ids[i] * dim + d]);
      r.output.push_back(sum(lane) * inv);
    }
  }
  return r;
}
} // namespace nano::dsa
