#include "uka/qwen4_kernels.hpp"
#include "uka/treewy_gdn.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace uka;
using namespace uka::kernels;
namespace {
using Vec = std::vector<float>;
constexpr int D = 128, HK = 16;
template <int HV> constexpr int tree_c() { return (2 * HK + HV) * D; }
template <int HV> constexpr int tree_v() { return HV * D; }
constexpr float eps = 1e-6f;
void check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(e));
    std::exit(2);
  }
}
struct Device {
  float *p;
  size_t n;
  explicit Device(size_t size) : n(size) {
    check(hipMalloc(&p, n * sizeof(float)));
  }
  explicit Device(const Vec &v) : Device(v.size()) { put(v); }
  Device(const Device &) = delete;
  void put(const Vec &v) {
    check(hipMemcpy(p, v.data(), n * sizeof(float), hipMemcpyHostToDevice));
  }
  Vec get() {
    Vec v(n);
    check(hipMemcpy(v.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
    return v;
  }
  ~Device() { check(hipFree(p)); }
};
void compare(const char *name, const Vec &a, const Vec &b, float tol) {
  for (size_t i = 0; i < a.size(); ++i)
    if (!(std::abs(a[i] - b[i]) <= tol * (1 + std::abs(b[i])))) {
      std::fprintf(stderr, "%s [%zu] got %.9g expected %.9g\n", name, i, a[i],
                   b[i]);
      std::exit(1);
    }
}
TreeSpec tree(int n, int shape, std::mt19937 &rng) {
  TreeSpec t{};
  t.n_nodes = n;
  for (int i = 0; i < n; ++i) {
    int p = i == 0       ? -1
            : shape == 0 ? i - 1
            : shape == 1 ? (i - 1) / 2
                         : int(rng() % i);
    t.parent[i] = p;
    t.ancestor_mask[i] = (1u << i) | (p < 0 ? 0 : t.ancestor_mask[p]);
    int s = i;
    for (int j = 3; j >= 0; --j) {
      t.conv_src[i][j] = s;
      s = s >= 0 ? t.parent[s] : s - 1;
    }
  }
  return t;
}
std::vector<int> path(const TreeSpec &t, int n) {
  std::vector<int> p;
  for (; n >= 0; n = t.parent[n])
    p.push_back(n);
  std::reverse(p.begin(), p.end());
  return p;
}
struct Input {
  Vec raw, w, hist, s0, loga, beta, z, gamma;
};
template <int HV>
Input make(int n, std::mt19937 &rng) {
  constexpr int C = tree_c<HV>(), V = tree_v<HV>();
  auto gen = [&](int count, float lo, float hi) {
    Vec v(count);
    std::uniform_real_distribution<float> d(lo, hi);
    for (float &x : v)
      x = d(rng);
    return v;
  };
  return {gen(n * C, -1, 1),     gen(4 * C, -1, 1),  gen(3 * C, -1, 1),
          gen(V * D, -.25, .25), gen(n * HV, -1, 0), gen(n * HV, 0, 1),
          gen(n * V, -2, 2),     gen(D, .3, 1.7)};
}
float dot(const float *x, const float *y) {
  double s = 0;
  for (int i = 0; i < D; ++i)
    s += double(x[i]) * y[i];
  return s;
}
void normalize(float *y, const float *z, const Vec &gamma) {
  float inv = 1 / std::sqrt(dot(y, y) / D + eps);
  for (int j = 0; j < D; ++j)
    y[j] = y[j] * inv * gamma[j] / (1 + std::exp(-z[j]));
}
// Serial convolution at the end of a freshly replayed raw prefix.
template <int HV>
Vec conv_ref(const Input &a, const TreeSpec &t, int end, float *packed) {
  constexpr int C = tree_c<HV>();
  Vec hist = a.hist;
  for (int i : path(t, end))
    for (int c = 0; c < C; ++c) {
      float *v = &hist[3 * c];
      const float *w = &a.w[4 * c];
      float x = a.raw[i * C + c];
      if (i == end) {
        float s = v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + x * w[3];
        packed[c] = s / (1 + std::exp(-s));
      }
      v[0] = v[1];
      v[1] = v[2];
      v[2] = x;
    }
  for (int r = 0; r < 2 * HK; ++r) {
    float *q = packed + r * D;
    float inv = 1 / std::sqrt(dot(q, q) + eps);
    for (int d = 0; d < D; ++d)
      q[d] *= inv;
  }
  return hist;
}
template <int HV>
Vec serial(const Input &a, const TreeSpec &t, int end, const Vec &packed,
           float *y, float *u) {
  constexpr int C = tree_c<HV>();
  Vec s = a.s0;
  for (int i : path(t, end))
    for (int h = 0; h < HV; ++h) {
      int row = i * HV + h;
      const float *q = &packed[i * C + (h / (HV / HK)) * D];
      const float *k = q + HK * D;
      float decay = std::exp(a.loga[row]);
      for (int c = 0; c < D; ++c) {
        float *col = &s[(h * D + c) * D];
        float delta = a.beta[row] * (packed[i * C + (2 * HK + h) * D + c] -
                                     decay * dot(col, k));
        for (int d = 0; d < D; ++d)
          col[d] = decay * col[d] + k[d] * delta;
        if (i == end) {
          u[h * D + c] = delta;
          y[h * D + c] = dot(col, q) / std::sqrt(float(D));
        }
      }
      if (i == end)
        normalize(y + h * D, &a.z[row * D], a.gamma);
    }
  return s;
}
// One row of the host triangular solve against the immutable prefix state.
template <int HV>
void solve_row(const Input &a, const TreeSpec &t, int n, const Vec &p, Vec &ell,
               Vec &innovations) {
  constexpr int C = tree_c<HV>();
  for (int h = 0; h < HV; ++h) {
    int row = n * HV + h;
    ell[row] = a.loga[row] + (n ? ell[t.parent[n] * HV + h] : 0);
    const float *k = &p[n * C + (HK + h / (HV / HK)) * D];
    float *delta = &innovations[row * D];
    for (int c = 0; c < D; ++c)
      delta[c] =
          a.beta[row] * (p[n * C + (2 * HK + h) * D + c] -
                         std::exp(ell[row]) * dot(k, &a.s0[(h * D + c) * D]));
    for (int i = 0; i < n; ++i) {
      if (!(t.ancestor_mask[n] & (1u << i)))
        continue;
      float g = a.beta[row] * std::exp(ell[row] - ell[i * HV + h]) *
                dot(k, &p[i * C + (HK + h / (HV / HK)) * D]);
      for (int c = 0; c < D; ++c)
        delta[c] -= g * innovations[(i * HV + h) * D + c];
    }
  }
}
// Independently accumulate the suffix decay for each accepted innovation.
template <int HV>
Vec closed(const Input &a, const TreeSpec &t, int end, const Vec &p,
           const Vec &u, Vec &y) {
  constexpr int C = tree_c<HV>();
  Vec s = a.s0;
  auto nodes = path(t, end);
  for (int h = 0; h < HV; ++h) {
    double suffix = 0;
    Vec weights(nodes.size());
    for (int j = int(nodes.size()) - 1; j >= 0; --j) {
      weights[j] = std::exp(suffix);
      suffix += a.loga[nodes[j] * HV + h];
    }
    for (int c = 0; c < D; ++c) {
      float *col = &s[(h * D + c) * D];
      float scale = std::exp(suffix);
      for (int d = 0; d < D; ++d)
        col[d] *= scale;
      for (size_t j = 0; j < nodes.size(); ++j) {
        int i = nodes[j];
        float delta = weights[j] * u[(i * HV + h) * D + c];
        const float *k = &p[i * C + (HK + h / (HV / HK)) * D];
        for (int d = 0; d < D; ++d)
          col[d] += delta * k[d];
      }
      y[h * D + c] = dot(col, &p[end * C + (h / (HV / HK)) * D]) / std::sqrt(float(D));
    }
    normalize(&y[h * D], &a.z[(end * HV + h) * D], a.gamma);
  }
  return s;
}
template <int HV>
void run(int n, int shape, bool gpu, std::mt19937 &rng) {
  constexpr int C = tree_c<HV>(), V = tree_v<HV>();
  auto t = tree(n, shape, rng);
  auto a = make<HV>(n, rng);
  Vec p(n * C), y(n * V), u(n * V), innovations(n * V), ell(n * HV);
  // Keep expected commit states only for the selected acceptance cuts.
  std::vector<int> cuts = {-1, 0, n / 2, n - 1};
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  std::vector<Vec> states = {a.s0}, histories = {a.hist};
  for (int i = 0; i < n; ++i) {
    Vec hist = conv_ref<HV>(a, t, i, &p[i * C]);
    Vec state = serial<HV>(a, t, i, p, &y[i * V], &u[i * V]);
    solve_row<HV>(a, t, i, p, ell, innovations);
    Vec out(V);
    Vec recovered = closed<HV>(a, t, i, p, innovations, out);
    compare("CPU recovered state", recovered, state, 2e-6f);
    compare("CPU gated output", out,
            Vec(y.begin() + i * V, y.begin() + (i + 1) * V), 3e-6f);
    // Independently check gather/commit addressing against the rolling history.
    for (int c = 0; c < C; ++c)
      for (int j = 0; j < 3; ++j) {
        int s = t.conv_src[i][j + 1];
        float x = s < 0 ? a.hist[3 * c + 3 + s] : a.raw[s * C + c];
        if (hist[3 * c + j] != x)
          std::exit(1);
      }
    if (std::binary_search(cuts.begin(), cuts.end(), i)) {
      states.push_back(std::move(state));
      histories.push_back(std::move(hist));
    }
  }
  compare("CPU triangular solve", innovations, u, 2e-6f);
  if (!gpu)
    return;
  Device raw(a.raw), w(a.w), hist(a.hist), packed(p.size()), state(a.s0),
      loga(a.loga), beta(a.beta), z(a.z), gamma(a.gamma),
      scratch(treewy_scratch_floats(n, HV)), du(u.size()), dy(y.size());
  launch_treewy_conv(t, hist.p, raw.p, w.p, packed.p, eps, nullptr, HV);
  Vec got = packed.get();
  compare("GPU packed", got, p, 2e-6f);
  Device rolling(a.hist), single(C);
  for (int i = 0; i < n; ++i) {
    rolling.put(a.hist);
    for (int j : path(t, i))
      launch_gdn_conv_silu_l2(rolling.p, rolling.p, raw.p + j * C, w.p, single.p, C, HK, D,
                              eps, nullptr);
    Vec ref = single.get();
    if (std::memcmp(ref.data(), got.data() + i * C, C * sizeof(float))) {
      std::fprintf(stderr, "GPU conv bit mismatch node %d\n", i);
      std::exit(1);
    }
  }
  launch_treewy_gdn_verify(t, packed.p, loga.p, beta.p, state.p, z.p, gamma.p,
                           scratch.p, du.p, dy.p, eps, nullptr, HV);
  compare("GPU innovations", du.get(), u, 4e-6f);
  compare("GPU gated output", dy.get(), y, 2e-5f);
  compare("immutable S0", state.get(), a.s0, 0);
  compare("immutable history", hist.get(), a.hist, 0);
  for (size_t j = 0; j < cuts.size(); ++j) {
    state.put(a.s0);
    hist.put(a.hist);
    launch_treewy_gdn_commit_state(t, cuts[j], packed.p, scratch.p, du.p,
                                   state.p, nullptr, HV);
    launch_treewy_commit_conv(t, cuts[j], hist.p, raw.p, nullptr, HV);
    compare("committed state", state.get(), states[j], 4e-6f);
    compare("committed history", hist.get(), histories[j], 0);
  }
}
} // namespace
int main(int argc, char **argv) {
  bool cpu = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
  if (!cpu && argc != 1 && !(argc == 2 && std::strcmp(argv[1], "--gpu") == 0)) {
    std::fprintf(stderr, "usage: %s [--cpu-only|--gpu]\n", argv[0]);
    return 2;
  }
  std::mt19937 rng(173);
  for (int n : {1, 2, 4, 6, 8, 10, 12, 16, 32})
    for (int shape = 0; shape < (n == 1 ? 1 : 3); ++shape)
      run<48>(n, shape, !cpu, rng);
  for (int n : {1, 2, 4, 6, 8, 10, 12, 16, 32})
    for (int shape = 0; shape < (n == 1 ? 1 : 3); ++shape)
      run<32>(n, shape, !cpu, rng);
  std::puts("ALL PASS");
}
