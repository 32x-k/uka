// TreeSpec ancestor-path PLE + QSA tree-verify kernels vs a serial CPU oracle.
//
//   --cpu-only : oracle self-verification (ancestor-path PLE == serial replay,
//                ancestor-only attention == serial gather, sibling-leak zero,
//                compact commit == serial commit) for linear/binary/random
//                trees, N in {1,4,8,16,32}, FP16 and INT8 KV.
//   --gpu      : additionally run the HIP kernels and compare vs the oracle.
#include "uka/tree_qsa_ple.hpp"
#include "uka/qwen4_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

using namespace uka;
using namespace uka::kernels;

namespace {

using Vec = std::vector<float>;
constexpr int H = 256, HC = 4, HCDIM = H * HC;
constexpr int NHEAD = 8, NKV = 2, HD = 256, NROT = 64, GQA = NHEAD / NKV;
constexpr int MAXSEQ = 384, POS0 = 40;
constexpr float EPS = 1e-6f, FREQ = 10000.0f, SCALE = 1.0f / 16.0f; // rsqrt(HD)
constexpr int32_t EOS = 248044;

void check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(e));
    std::exit(2);
  }
}

template <typename T>
struct Device {
  T *p;
  size_t n;
  explicit Device(size_t size) : n(size) { check(hipMalloc(&p, n * sizeof(T))); }
  explicit Device(const std::vector<T> &v) : Device(v.size()) { put(v); }
  Device(const Device &) = delete;
  void put(const std::vector<T> &v) {
    check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> get() {
    std::vector<T> v(n);
    check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
  ~Device() { check(hipFree(p)); }
};

__half h_from_bits(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return h;
}
uint16_t h_bits(__half h) {
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

int fails = 0;
void compare(const char *name, const Vec &a, const Vec &b, float tol) {
  for (size_t i = 0; i < a.size(); ++i)
    if (!(std::abs(a[i] - b[i]) <= tol * (1 + std::abs(b[i])))) {
      std::fprintf(stderr, "FAIL %s [%zu] got %.9g expected %.9g\n", name, i,
                   a[i], b[i]);
      ++fails;
      return;
    }
}
void compare_bits(const char *name, const std::vector<uint16_t> &a,
                  const std::vector<uint16_t> &b) {
  if (a != b) {
    size_t i = 0;
    while (i < a.size() && a[i] == b[i]) ++i;
    std::fprintf(stderr, "FAIL %s first diff at %zu (0x%04x != 0x%04x)\n", name,
                 i, a[i], b[i]);
    ++fails;
  }
}
void compare_bits8(const char *name, const std::vector<int8_t> &a,
                   const std::vector<int8_t> &b) {
  if (a != b) {
    size_t i = 0;
    while (i < a.size() && a[i] == b[i]) ++i;
    std::fprintf(stderr, "FAIL %s first diff at %zu (%d != %d)\n", name, i,
                 int(a[i]), int(b[i]));
    ++fails;
  }
}

// ---- host scalar helpers (mirror the device math) ----
float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu, f;
  if (exp == 0) {
    if (mant != 0) {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03FFu;
      f = sign | (exp << 23) | (mant << 13);
    } else {
      f = sign;
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}
uint16_t f32_to_f16(float v) {
  uint32_t f;
  std::memcpy(&f, &v, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const int exp = int((f >> 23) & 0xFF) - 127 + 15;
  const uint32_t mant = f & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - exp;
    uint32_t hm = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (hm & 1u))) ++hm;
    return uint16_t(sign | hm);
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t half = sign | (uint32_t(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
  return uint16_t(half);
}
int8_t q8_rne(float x) {
  return int8_t(std::max(-127, std::min(127, int(std::nearbyintf(x)))));
}
float sigmoid_h(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu_h(float x) { return x / (1.0f + std::exp(-x)); }
float rms_scale(const float *x, int n) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) s += x[i] * x[i];
  return 1.0f / std::sqrt(s / float(n) + EPS);
}
// RMSNorm + NeoX RoPE pairs (c, c+32) for c < n_rot/2 -> f32.
void host_norm_rope(const float *in, const float *gamma, int pos, float *out) {
  float tmp[HD];
  for (int d = 0; d < HD; ++d) tmp[d] = in[d];
  const float inv = rms_scale(tmp, HD);
  for (int d = 0; d < HD; ++d) tmp[d] = tmp[d] * inv * gamma[d];
  for (int c = 0; c < NROT / 2; ++c) {
    const float inv_freq = std::pow(FREQ, -2.0f * float(c) / float(NROT));
    const float theta = float(pos) * inv_freq;
    const float s = std::sin(theta), co = std::cos(theta);
    const float x0 = tmp[c], x1 = tmp[c + 32];
    tmp[c] = x0 * co - x1 * s;
    tmp[c + 32] = x1 * co + x0 * s;
  }
  for (int d = 0; d < HD; ++d) out[d] = tmp[d];
}
// Per-32-block symmetric INT8 + FP16 scale (device-identical rules).
void q8_row_host(const float *in, int8_t *q, uint16_t *sc) {
  for (int b = 0; b < HD / 32; ++b) {
    float amax = 0.0f;
    for (int d = 0; d < 32; ++d) amax = std::max(amax, std::abs(in[b * 32 + d]));
    const uint16_t dh = f32_to_f16(amax / 127.0f);
    const float df = f16_to_f32(dh);
    const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
    for (int d = 0; d < 32; ++d) q[b * 32 + d] = q8_rne(in[b * 32 + d] * inv);
    sc[b] = dh;
  }
}

// ---- TreeSpec construction (linear / binary / random, DFS path_indices) ----
TreeSpec make_tree(int n, int shape, std::mt19937 &rng,
                   std::vector<std::vector<int>> &children) {
  TreeSpec t{};
  t.n_nodes = n;
  t.base_pos = POS0;
  std::uniform_int_distribution<int> tokd(1000, 200000);
  children.assign(n, {});
  for (int i = 0; i < n; ++i) {
    const int p = i == 0       ? -1
                  : shape == 0 ? i - 1
                  : shape == 1 ? (i - 1) / 2
                               : int(rng() % i);
    t.parent[i] = p;
    t.depth[i] = (p < 0) ? 0 : t.depth[p] + 1;
    t.ancestor_mask[i] = (1u << i) | (p < 0 ? 0u : t.ancestor_mask[p]);
    t.position_ids[i] = POS0 + t.depth[i];
    t.tokens[i] = tokd(rng);
    t.score[i] = (p < 0) ? 0.0f : t.score[p] - 0.05f;
    t.max_depth = std::max(t.max_depth, t.depth[i]);
    int s = i;
    for (int j = 3; j >= 0; --j) {
      t.conv_src[i][j] = s;
      s = s >= 0 ? t.parent[s] : s - 1;
    }
    if (p >= 0) children[p].push_back(i);
  }
  t.valid_mask = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
  uint32_t leaf = t.valid_mask;
  for (int i = 1; i < n; ++i) leaf &= ~(1u << t.parent[i]);
  t.leaf_mask = leaf;
  t.spine_mask = t.valid_mask;
  int r = 0;
  auto dfs = [&](auto &&self, int node) -> void {
    t.path_indices[r++] = node;
    for (int c : children[node]) self(self, c);
  };
  dfs(dfs, 0);
  return t;
}
std::vector<int> path_to(const TreeSpec &t, int node) {
  std::vector<int> p;
  for (int x = node; x >= 0; x = t.parent[x]) p.push_back(x);
  std::reverse(p.begin(), p.end());
  return p;
}

struct In {
  Vec R, key, val, gk, gq, gc, cw, hist; // PLE
  int32_t prev[2];
  Vec qfull, kraw, vraw, qnorm, knorm;   // QSA projections
  std::vector<uint16_t> kch, vch;        // FP16 cache [n_kv][MAXSEQ][HD]
  std::vector<int8_t> kq8, vq8;          // INT8 cache
  std::vector<uint16_t> ksc, vsc;        // INT8 scales [n_kv][MAXSEQ][8]
};
In make_in(int n, bool q8, std::mt19937 &rng) {
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  std::uniform_int_distribution<int> td(1000, 200000);
  auto gen = [&](int cnt, float lo, float hi) {
    Vec v(cnt);
    std::uniform_real_distribution<float> u(lo, hi);
    for (float &x : v) x = u(rng);
    return v;
  };
  In a;
  a.R = gen(n * HCDIM, -1, 1);
  a.key = gen(n * HCDIM, -1, 1);
  a.val = gen(n * H, -1, 1);
  a.gk = gen(HCDIM, 0.3, 1.7);
  a.gq = gen(HCDIM, 0.3, 1.7);
  a.gc = gen(HCDIM, 0.3, 1.7);
  a.cw = gen(4 * HCDIM, -1, 1);
  a.hist = gen(9 * HCDIM, -1, 1);
  a.prev[0] = td(rng);
  a.prev[1] = td(rng);
  a.qfull = gen(n * NHEAD * 2 * HD, -1, 1);
  a.kraw = gen(n * NKV * HD, -1, 1);
  a.vraw = gen(n * NKV * HD, -1, 1);
  a.qnorm = gen(HD, 0.3, 1.7);
  a.knorm = gen(HD, 0.3, 1.7);
  a.kch.assign(NKV * MAXSEQ * HD, 0xBEEF);
  a.vch.assign(NKV * MAXSEQ * HD, 0xBEEF);
  a.kq8.assign(NKV * MAXSEQ * HD, 0x5A);
  a.vq8.assign(NKV * MAXSEQ * HD, 0x5A);
  a.ksc.assign(NKV * MAXSEQ * 8, 0xBEEF);
  a.vsc.assign(NKV * MAXSEQ * 8, 0xBEEF);
  for (int kvh = 0; kvh < NKV; ++kvh) {
    for (int pos = 0; pos < POS0; ++pos) {
      const size_t row = (size_t(kvh) * MAXSEQ + pos) * HD;
      if (q8) {
        Vec kf(HD), vf(HD);
        for (int c = 0; c < HD; ++c) {
          kf[c] = d(rng);
          vf[c] = d(rng);
        }
        q8_row_host(kf.data(), a.kq8.data() + row,
                    a.ksc.data() + (size_t(kvh) * MAXSEQ + pos) * 8);
        q8_row_host(vf.data(), a.vq8.data() + row,
                    a.vsc.data() + (size_t(kvh) * MAXSEQ + pos) * 8);
      } else {
        for (int c = 0; c < HD; ++c) {
          a.kch[row + c] = f32_to_f16(d(rng));
          a.vch[row + c] = f32_to_f16(d(rng));
        }
      }
    }
  }
  return a;
}

// ---- PLE: per-node front (device-identical math, serial loops) ----
void ple_front(const In &a, int node, float *gated, float *norm) {
  const float inv_sqrt_H = 1.0f / std::sqrt(float(H));
  float g[HC];
  for (int r = 0; r < HC; ++r) {
    const float *krow = a.key.data() + size_t(node) * HCDIM + r * H;
    const float *rrow = a.R.data() + size_t(node) * HCDIM + r * H;
    const float sk = rms_scale(krow, H), sq = rms_scale(rrow, H);
    float acc = 0.0f;
    for (int c = 0; c < H; ++c) {
      const float kn = krow[c] * sk * a.gk[r * H + c];
      const float qy = rrow[c] * sq * a.gq[r * H + c];
      acc += kn * qy;
    }
    const float s = acc * inv_sqrt_H;
    const float mag = std::sqrt(std::max(std::abs(s), 1e-6f));
    const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    g[r] = sigmoid_h(sign * mag);
  }
  for (int c = 0; c < HCDIM; ++c)
    gated[c] = a.val[size_t(node) * H + c % H] * g[c / H];
  for (int r = 0; r < HC; ++r) {
    const float sc = rms_scale(gated + r * H, H);
    for (int c = 0; c < H; ++c)
      norm[r * H + c] = gated[r * H + c] * sc * a.gc[r * H + c];
  }
}
Vec ple_norm_all(const In &a, int n, Vec &gated_all) {
  gated_all.assign(size_t(n) * HCDIM, 0.0f);
  Vec norm(size_t(n) * HCDIM, 0.0f);
  for (int i = 0; i < n; ++i)
    ple_front(a, i, gated_all.data() + size_t(i) * HCDIM,
              norm.data() + size_t(i) * HCDIM);
  return norm;
}
// Batched-formulation conv tap (kernel addressing): ancestor or committed col.
float batched_tap(const In &a, const TreeSpec &t, int node, int k, int c,
                  const Vec &norm) {
  const int d = t.depth[node], m = 9 - 3 * k;
  if (d >= m) {
    int src = node;
    for (int s = 0; s < m; ++s) src = t.parent[src];
    return norm[size_t(src) * HCDIM + c];
  }
  return a.hist[size_t(c) * 9 + d + 3 * k];
}
// Serial oracle: replay ancestors through the rolling 9-column history.
void serial_hist_upto(const In &a, const TreeSpec &t, int node_excl,
                      const Vec &norm, Vec &hist) {
  hist = a.hist;
  for (int j : path_to(t, node_excl)) {
    if (j == node_excl) break;
    for (int c = 0; c < HCDIM; ++c) {
      float *col = &hist[size_t(c) * 9];
      for (int x = 0; x < 8; ++x) col[x] = col[x + 1];
      col[8] = norm[size_t(j) * HCDIM + c];
    }
  }
}
float ple_conv_sum(const float *w4, float t0, float t1, float t2, float xn) {
  float sum = 0.0f;
  sum += t0 * w4[0];
  sum += t1 * w4[1];
  sum += t2 * w4[2];
  sum += xn * w4[3];
  return sum;
}

// ---- QSA oracles ----
void host_q_row(const In &a, const TreeSpec &t, int node, int qh, float *qf) {
  Vec tmp(HD);
  host_norm_rope(a.qfull.data() + (size_t(node) * NHEAD + qh) * 2 * HD,
                 a.qnorm.data(), t.position_ids[node], tmp.data());
  for (int d = 0; d < HD; ++d) qf[d] = f16_to_f32(f32_to_f16(tmp[d])) * SCALE;
}
void host_tent_k_fp16(const In &a, const TreeSpec &t, int node, int kvh,
                      float *out) {
  Vec tmp(HD);
  host_norm_rope(a.kraw.data() + (size_t(node) * NKV + kvh) * HD,
                 a.knorm.data(), t.position_ids[node], tmp.data());
  for (int d = 0; d < HD; ++d) out[d] = f16_to_f32(f32_to_f16(tmp[d]));
}
void host_tent_v_fp16(const In &a, int node, int kvh, float *out) {
  const float *v = a.vraw.data() + (size_t(node) * NKV + kvh) * HD;
  for (int d = 0; d < HD; ++d) out[d] = f16_to_f32(f32_to_f16(v[d]));
}
void host_tent_kv_q8(const In &a, const TreeSpec &t, int node, int kvh,
                     int8_t *kq, uint16_t *ks, int8_t *vq, uint16_t *vs) {
  Vec tmp(HD);
  host_norm_rope(a.kraw.data() + (size_t(node) * NKV + kvh) * HD,
                 a.knorm.data(), t.position_ids[node], tmp.data());
  q8_row_host(tmp.data(), kq, ks);
  const float *v = a.vraw.data() + (size_t(node) * NKV + kvh) * HD;
  q8_row_host(v, vq, vs);
}

// Prefix-ascending then ancestor-ascending online-softmax attention. `load`
// fills the score and the dequantized V row for position s.
template <typename Load>
float attn_run(int nhits, Load load, float *out) {
  float m = -1e30f, l = 0.0f, vr[HD];
  for (int d = 0; d < HD; ++d) out[d] = 0.0f;
  for (int s = 0; s < nhits; ++s) {
    float sc;
    load(s, &sc, vr);
    const float m_new = std::max(m, sc);
    const float alpha = std::exp(m - m_new);
    const float p = std::exp(sc - m_new);
    l = l * alpha + p;
    m = m_new;
    for (int d = 0; d < HD; ++d) out[d] = out[d] * alpha + p * vr[d];
  }
  return (l > 0.0f) ? 1.0f / l : 0.0f;
}
std::vector<int> anc_list(const TreeSpec &t, int node) {
  std::vector<int> v;
  for (int j = 0; j < t.n_nodes; ++j)
    if ((t.ancestor_mask[node] >> j) & 1u) v.push_back(j);
  return v;
}
void attn_node_fp16(const In &a, const TreeSpec &t, int node, int qh,
                    float *out) {
  const int kvh = qh / GQA;
  const auto anc = anc_list(t, node);
  float qf[HD], kr[HD];
  host_q_row(a, t, node, qh, qf);
  auto load = [&](int s, float *sc, float *vr) {
    if (s < POS0) {
      const uint16_t *krow = a.kch.data() + (size_t(kvh) * MAXSEQ + s) * HD;
      const uint16_t *vrow = a.vch.data() + (size_t(kvh) * MAXSEQ + s) * HD;
      for (int d = 0; d < HD; ++d) {
        kr[d] = f16_to_f32(krow[d]);
        vr[d] = f16_to_f32(vrow[d]);
      }
    } else {
      host_tent_k_fp16(a, t, anc[s - POS0], kvh, kr);
      host_tent_v_fp16(a, anc[s - POS0], kvh, vr);
    }
    float acc = 0.0f;
    for (int d = 0; d < HD; ++d) acc += qf[d] * kr[d];
    *sc = acc;
  };
  const float inv_l = attn_run(POS0 + int(anc.size()), load, out);
  const float *gate = a.qfull.data() + (size_t(node) * NHEAD + qh) * 2 * HD + HD;
  for (int d = 0; d < HD; ++d) out[d] = out[d] * inv_l * sigmoid_h(gate[d]);
}
void attn_node_q8(const In &a, const TreeSpec &t, int node, int qh, float *out) {
  const int kvh = qh / GQA;
  const auto anc = anc_list(t, node);
  float qf[HD];
  host_q_row(a, t, node, qh, qf); // already fp16-rounded * scale
  int8_t qi8[HD], kb[HD], vb[HD];
  float qd[8];
  uint16_t ksb[8], vsb[8];
  for (int b = 0; b < 8; ++b) {
    float amax = 0.0f;
    for (int d = 0; d < 32; ++d) amax = std::max(amax, std::abs(qf[b * 32 + d]));
    qd[b] = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int d = 0; d < 32; ++d) qi8[b * 32 + d] = q8_rne(qf[b * 32 + d] * inv);
  }
  auto load = [&](int s, float *sc, float *vr) {
    if (s < POS0) {
      const size_t row = size_t(kvh) * MAXSEQ + s;
      std::memcpy(kb, a.kq8.data() + row * HD, HD);
      std::memcpy(ksb, a.ksc.data() + row * 8, sizeof(ksb));
      std::memcpy(vb, a.vq8.data() + row * HD, HD);
      std::memcpy(vsb, a.vsc.data() + row * 8, sizeof(vsb));
    } else {
      host_tent_kv_q8(a, t, anc[s - POS0], kvh, kb, ksb, vb, vsb);
    }
    float acc = 0.0f;
    for (int b = 0; b < 8; ++b) {
      int32_t dot = 0;
      for (int d = 0; d < 32; ++d)
        dot += int(qi8[b * 32 + d]) * int(kb[b * 32 + d]);
      acc += qd[b] * f16_to_f32(ksb[b]) * float(dot);
    }
    for (int d = 0; d < HD; ++d) vr[d] = float(vb[d]) * f16_to_f32(vsb[d / 32]);
    *sc = acc;
  };
  const float inv_l = attn_run(POS0 + int(anc.size()), load, out);
  const float *gate = a.qfull.data() + (size_t(node) * NHEAD + qh) * 2 * HD + HD;
  for (int d = 0; d < HD; ++d) out[d] = out[d] * inv_l * sigmoid_h(gate[d]);
}
void attn_node(const In &a, const TreeSpec &t, bool q8, int node, int qh,
               float *out) {
  if (q8) attn_node_q8(a, t, node, qh, out);
  else attn_node_fp16(a, t, node, qh, out);
}

void run(int n, int shape, bool q8, bool gpu, std::mt19937 &rng) {
  std::vector<std::vector<int>> children;
  TreeSpec t = make_tree(n, shape, rng, children);
  if (!tree_spec_validate(t)) {
    std::fprintf(stderr, "FAIL tree_spec_validate n=%d shape=%d\n", n, shape);
    ++fails;
    return;
  }
  In a = make_in(n, q8, rng);
  const int n_nodes = t.n_nodes;
  Vec gated_all;
  const Vec norm = ple_norm_all(a, n_nodes, gated_all);

  // ---- PLE 3-gram ctx resolution along the ancestor path ----
  {
    std::vector<int32_t> ctx(size_t(n_nodes) * 3, -2);
    const int32_t committed[2] = {a.prev[1], a.prev[0]}; // newest first
    tree_ple_contexts(t, committed, EOS, ctx.data());
    for (int i = 0; i < n_nodes; ++i) {
      const auto path = path_to(t, i);
      int32_t want[3];
      want[0] = t.tokens[i];
      bool cut = false;
      for (int s = 1; s <= 2; ++s) {
        int32_t tok = -1;
        if (!cut) {
          const int di = int(path.size()) - 1 - s;
          tok = (di >= 0) ? t.tokens[path[di]] : committed[-di - 1];
          cut = (tok < 0) || (tok == EOS);
        }
        want[s] = cut ? EOS : tok;
      }
      for (int s = 0; s < 3; ++s)
        if (ctx[i * 3 + s] != want[s]) {
          std::fprintf(stderr, "FAIL ple ctx node %d s%d got %d want %d\n", i, s,
                       ctx[i * 3 + s], want[s]);
          ++fails;
        }
    }
  }

  // ---- PLE: batched ancestor-path conv vs serial replay oracle ----
  Vec R_batch = a.R, R_ser = a.R;
  for (int i = 0; i < n_nodes; ++i) {
    Vec hist_s;
    serial_hist_upto(a, t, i, norm, hist_s);
    for (int c = 0; c < HCDIM; ++c) {
      const float *w4 = a.cw.data() + size_t(c) * 4;
      const float xn = norm[size_t(i) * HCDIM + c];
      const float cb = ple_conv_sum(w4, batched_tap(a, t, i, 0, c, norm),
                                    batched_tap(a, t, i, 1, c, norm),
                                    batched_tap(a, t, i, 2, c, norm), xn);
      const float cs = ple_conv_sum(w4, hist_s[c * 9 + 0], hist_s[c * 9 + 3],
                                    hist_s[c * 9 + 6], xn);
      R_batch[size_t(i) * HCDIM + c] +=
          gated_all[size_t(i) * HCDIM + c] + silu_h(cb);
      R_ser[size_t(i) * HCDIM + c] +=
          gated_all[size_t(i) * HCDIM + c] + silu_h(cs);
    }
  }
  compare("PLE ancestor-path conv (batched vs serial)", R_batch, R_ser, 1e-6f);

  // ---- Sibling-leak zero: perturb every non-ancestor input of each node ----
  for (int i = 0; i < n_nodes; ++i) {
    In b = a; // fresh copy: float add/sub is not a reliable undo
    for (int j = 0; j < n_nodes; ++j) {
      if ((t.ancestor_mask[i] >> j) & 1u) continue;
      for (int c = 0; c < HCDIM; ++c) {
        b.R[size_t(j) * HCDIM + c] += 7.0f;
        b.key[size_t(j) * HCDIM + c] += 5.0f;
      }
      for (int c = 0; c < H; ++c) b.val[size_t(j) * H + c] += 3.0f;
      for (int c = 0; c < 2 * HD * NHEAD; ++c)
        b.qfull[size_t(j) * 2 * HD * NHEAD + c] += 1.0f;
      for (int c = 0; c < HD * NKV; ++c) {
        b.kraw[size_t(j) * HD * NKV + c] += 2.0f;
        b.vraw[size_t(j) * HD * NKV + c] += 4.0f;
      }
    }
    Vec g2;
    const Vec norm2 = ple_norm_all(b, n_nodes, g2);
    int leak = 0;
    for (int c = 0; c < HCDIM && !leak; ++c)
      if (norm2[size_t(i) * HCDIM + c] != norm[size_t(i) * HCDIM + c] ||
          g2[size_t(i) * HCDIM + c] != gated_all[size_t(i) * HCDIM + c])
        leak = 1;
    for (int k = 0; k < 3 && !leak; ++k)
      for (int c = 0; c < HCDIM && !leak; ++c)
        if (batched_tap(b, t, i, k, c, norm2) !=
            batched_tap(a, t, i, k, c, norm))
          leak = 2 + k;
    if (!leak) {
      float o1[HD], o2[HD];
      const int qh = i % NHEAD;
      attn_node(a, t, q8, i, qh, o1);
      attn_node(b, t, q8, i, qh, o2);
      for (int d = 0; d < HD && !leak; ++d)
        if (o1[d] != o2[d]) leak = 5;
    }
    if (leak) {
      std::fprintf(stderr, "FAIL sibling leak node %d kind %d\n", i, leak);
      ++fails;
    }
  }

  // ---- Accepted-path commit oracles (deepest leaf, exercises n_keep > 1) ----
  int term = 0;
  for (int i = 0; i < n_nodes; ++i)
    if ((t.leaf_mask >> i) & 1u) term = i; // last leaf in index order
  const auto acc = path_to(t, term);
  const int n_keep = int(acc.size());
  TreeSpec ct = t;
  for (int r = 0; r < n_keep; ++r) ct.path_indices[r] = acc[r];

  Vec hist_commit = a.hist;
  for (int r = 0; r < n_keep; ++r) {
    const int node = acc[r];
    for (int c = 0; c < HCDIM; ++c) {
      float *col = &hist_commit[size_t(c) * 9];
      for (int x = 0; x < 8; ++x) col[x] = col[x + 1];
      col[8] = norm[size_t(node) * HCDIM + c];
    }
  }
  int32_t prev_commit[2] = {a.prev[0], a.prev[1]};
  for (int r = 0; r < n_keep; ++r) {
    prev_commit[0] = prev_commit[1];
    prev_commit[1] = t.tokens[acc[r]];
  }

  // Tentative KV buffers (host) shared by oracle + GPU commit checks.
  std::vector<uint16_t> tk_h(size_t(NKV) * n_nodes * HD),
      tv_h(size_t(NKV) * n_nodes * HD);
  std::vector<int8_t> tk_q(size_t(NKV) * n_nodes * HD),
      tv_q(size_t(NKV) * n_nodes * HD);
  std::vector<uint16_t> tk_s(size_t(NKV) * n_nodes * 8),
      tv_s(size_t(NKV) * n_nodes * 8);
  for (int kvh = 0; kvh < NKV; ++kvh)
    for (int j = 0; j < n_nodes; ++j) {
      const size_t row = size_t(kvh) * n_nodes + j;
      if (q8) {
        host_tent_kv_q8(a, t, j, kvh, tk_q.data() + row * HD,
                        tk_s.data() + row * 8, tv_q.data() + row * HD,
                        tv_s.data() + row * 8);
      } else {
        float kt[HD], vt[HD];
        host_tent_k_fp16(a, t, j, kvh, kt);
        host_tent_v_fp16(a, j, kvh, vt);
        for (int d = 0; d < HD; ++d) {
          tk_h[row * HD + d] = f32_to_f16(kt[d]);
          tv_h[row * HD + d] = f32_to_f16(vt[d]);
        }
      }
    }
  if (!gpu) {
    // Batched-formulation commit replay must equal the serial oracle bitwise.
    Vec hist_batched = a.hist;
    for (int r = 0; r < n_keep; ++r)
      for (int c = 0; c < HCDIM; ++c) {
        float *col = &hist_batched[size_t(c) * 9];
        for (int x = 0; x < 8; ++x) col[x] = col[x + 1];
        col[8] = norm[size_t(ct.path_indices[r]) * HCDIM + c];
      }
    compare("PLE compact commit hist", hist_batched, hist_commit, 0.0f);
    // ple_prev after the commit: last two accepted tokens (carry when n_keep<2).
    const int32_t want0 =
        (n_keep >= 2) ? t.tokens[acc[n_keep - 2]] : a.prev[1];
    const int32_t want1 = t.tokens[acc[n_keep - 1]];
    if (prev_commit[0] != want0 || prev_commit[1] != want1) {
      std::fprintf(stderr, "FAIL ple_prev oracle got %d,%d want %d,%d\n",
                   prev_commit[0], prev_commit[1], want0, want1);
      ++fails;
    }
    return;
  }

  // ============================ GPU path ============================
  Vec attn_oracle(size_t(n_nodes) * NHEAD * HD);
  for (int i = 0; i < n_nodes; ++i)
    for (int qh = 0; qh < NHEAD; ++qh)
      attn_node(a, t, q8, i, qh,
                attn_oracle.data() + (size_t(i) * NHEAD + qh) * HD);

  Device<float> dR(a.R), dkey(a.key), dval(a.val), dgk(a.gk), dgq(a.gq),
      dgc(a.gc), dcw(a.cw), dh(a.hist), dgated(size_t(n_nodes) * HCDIM),
      dnorm(size_t(n_nodes) * HCDIM);
  launch_tree_ple_postops(t, dR.p, dkey.p, dval.p, dgk.p, dgq.p, dgc.p, dcw.p,
                          dh.p, dgated.p, dnorm.p, H, HC, EPS, nullptr);
  check(hipDeviceSynchronize());
  compare("GPU ple norm", dnorm.get(), norm, 2e-4f);
  compare("GPU ple R", dR.get(), R_ser, 2e-4f);

  std::vector<int32_t> positions(t.position_ids, t.position_ids + n_nodes);
  std::vector<int32_t> ancestors(size_t(n_nodes) * kMaxTreeNodes, -1);
  for (int node = 0; node < n_nodes; ++node) {
    int ancestor = node;
    for (int depth = t.depth[node]; depth >= 0; --depth) {
      ancestors[size_t(node) * kMaxTreeNodes + depth] = ancestor;
      ancestor = t.parent[ancestor];
    }
  }
  Device<int32_t> dpositions(positions), dancestors(ancestors);
  Device<float> dR_device_path(a.R);
  launch_tree_ple_conv(dpositions.p, dancestors.p, kMaxTreeNodes,
                      dR_device_path.p, dgated.p, dnorm.p, dh.p, dcw.p,
                      n_nodes, HCDIM, nullptr);
  check(hipDeviceSynchronize());
  compare("GPU PLE device path", dR_device_path.get(), dR.get(), 0.0f);

  if (n_nodes == 8 && shape == 0 && q8) {
    // Keep every tensor fixed and replace a chain with a binary tree. A
    // captured TreeSpec would replay the chain's convolution taps twice.
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
    launch_tree_ple_conv(dpositions.p, dancestors.p, kMaxTreeNodes,
                         dR_device_path.p, dgated.p, dnorm.p, dh.p, dcw.p,
                         n_nodes, HCDIM, stream);
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    auto replay = [&]() {
      dR_device_path.put(a.R);
      check(hipGraphLaunch(exec, stream));
      check(hipStreamSynchronize(stream));
      return dR_device_path.get();
    };
    const Vec chain = replay();
    auto local_rng = rng;
    std::vector<std::vector<int>> branches;
    const TreeSpec binary = make_tree(n_nodes, 1, local_rng, branches);
    for (int i = 0; i < n_nodes; ++i) {
      positions[i] = binary.position_ids[i];
      const auto path = path_to(binary, i);
      std::copy(path.begin(), path.end(), ancestors.begin() + i * kMaxTreeNodes);
    }
    dpositions.put(positions);
    dancestors.put(ancestors);
    const Vec branched = replay();
    Device<float> direct(a.R);
    launch_tree_ple_conv(binary, direct.p, dgated.p, dnorm.p, dh.p, dcw.p,
                         HCDIM, stream);
    check(hipStreamSynchronize(stream));
    const Vec expected = direct.get();
    const size_t bytes = expected.size() * sizeof(float);
    if (!std::memcmp(chain.data(), expected.data(), bytes) ||
        std::memcmp(branched.data(), expected.data(), bytes) ||
        std::memcmp(chain.data(), dR.get().data(), bytes)) {
      std::fprintf(stderr, "FAIL same-width PLE graph replay\n");
      ++fails;
    }
    check(hipGraphExecDestroy(exec));
    check(hipGraphDestroy(graph));
    check(hipStreamDestroy(stream));
  }

  Device<int32_t> dprev(2);
  dprev.put(std::vector<int32_t>{a.prev[0], a.prev[1]});
  Device<float> dhist(a.hist);
  launch_tree_ple_commit(ct, n_keep, dnorm.p, dhist.p, dprev.p, HCDIM, nullptr);
  check(hipDeviceSynchronize());
  compare("GPU ple commit hist", dhist.get(), hist_commit, 2e-4f);
  const auto prev_gpu = dprev.get();
  if (prev_gpu[0] != prev_commit[0] || prev_gpu[1] != prev_commit[1]) {
    std::fprintf(stderr, "FAIL ple_prev commit got %d,%d want %d,%d\n",
                 prev_gpu[0], prev_gpu[1], prev_commit[0], prev_commit[1]);
    ++fails;
  }

  Device<float> dqfull(a.qfull), dkraw(a.kraw), dvraw(a.vraw), dqnorm(a.qnorm),
      dknorm(a.knorm);
  Device<__half> dq16(size_t(n_nodes) * NHEAD * HD);
  launch_tree_qsa_q_norm_rope(t, dqfull.p, dqnorm.p, dq16.p, NHEAD, HD, NROT,
                              FREQ, EPS, nullptr);
  Device<float> dout(size_t(n_nodes) * NHEAD * HD);
  if (q8) {
    Device<int8_t> dkc(a.kq8), dvc(a.vq8);
    std::vector<__half> ksc_h(a.ksc.size()), vsc_h(a.vsc.size());
    for (size_t i = 0; i < ksc_h.size(); ++i) {
      ksc_h[i] = h_from_bits(a.ksc[i]);
      vsc_h[i] = h_from_bits(a.vsc[i]);
    }
    Device<__half> dks(ksc_h), dvs(vsc_h);
    Device<int8_t> dkt(size_t(NKV) * n_nodes * HD),
        dvt(size_t(NKV) * n_nodes * HD);
    Device<__half> dkts(size_t(NKV) * n_nodes * 8),
        dvts(size_t(NKV) * n_nodes * 8);
    launch_tree_qsa_k_norm_rope_append_q8(t, dkraw.p, dvraw.p, dknorm.p, dkt.p,
                                          dkts.p, dvt.p, dvts.p, NKV, HD, NROT,
                                          FREQ, EPS, nullptr);
    launch_tree_qsa_attn_gated_q8(t, dq16.p, dqfull.p, dkc.p, dks.p, dvc.p,
                                  dvs.p, dkt.p, dkts.p, dvt.p, dvts.p, dout.p,
                                  NHEAD, NKV, HD, POS0, MAXSEQ, SCALE, nullptr);
    check(hipDeviceSynchronize());
    compare("GPU q8 attn", dout.get(), attn_oracle, 5e-3f);
    const auto kt_gpu = dkt.get(), vt_gpu = dvt.get();
    int md = 0;
    for (size_t i = 0; i < kt_gpu.size(); ++i)
      md = std::max(md, std::abs(int(kt_gpu[i]) - int(tk_q[i])));
    if (md > 1) {
      std::fprintf(stderr, "FAIL q8 tent k maxdiff %d\n", md);
      ++fails;
    }
    md = 0;
    for (size_t i = 0; i < vt_gpu.size(); ++i)
      md = std::max(md, std::abs(int(vt_gpu[i]) - int(tv_q[i])));
    if (md > 1) {
      std::fprintf(stderr, "FAIL q8 tent v maxdiff %d\n", md);
      ++fails;
    }
    const auto kts_gpu_h = dkts.get(), vts_gpu_h = dvts.get();
    launch_tree_qsa_commit_kv_q8(ct, n_keep, dkt.p, dkts.p, dvt.p, dvts.p,
                                 dkc.p, dks.p, dvc.p, dvs.p, NKV, HD, POS0,
                                 MAXSEQ, nullptr);
    check(hipDeviceSynchronize());
    const auto ck_gpu = dkc.get(), cv_gpu = dvc.get();
    const auto cks_gpu_h = dks.get(), cvs_gpu_h = dvs.get();
    std::vector<uint16_t> cks_gpu(cks_gpu_h.size()), cvs_gpu(cvs_gpu_h.size());
    for (size_t i = 0; i < cks_gpu.size(); ++i) {
      cks_gpu[i] = h_bits(cks_gpu_h[i]);
      cvs_gpu[i] = h_bits(cvs_gpu_h[i]);
    }
    // Commit is a byte copy: the *device* tentative rows must land at POS0+r.
    // (The host norm+rope oracle can differ by 1 ulp, which the maxdiff check
    // above already covers.)
    std::vector<int8_t> ckq_exp = a.kq8, cvq_exp = a.vq8;
    std::vector<uint16_t> cks_exp = a.ksc, cvs_exp = a.vsc;
    for (int kvh = 0; kvh < NKV; ++kvh)
      for (int r = 0; r < n_keep; ++r) {
        const size_t srow = size_t(kvh) * n_nodes + acc[r];
        const size_t drow = size_t(kvh) * MAXSEQ + POS0 + r;
        std::memcpy(ckq_exp.data() + drow * HD, kt_gpu.data() + srow * HD, HD);
        std::memcpy(cvq_exp.data() + drow * HD, vt_gpu.data() + srow * HD, HD);
        for (int b = 0; b < 8; ++b) {
          cks_exp[drow * 8 + b] = h_bits(kts_gpu_h[srow * 8 + b]);
          cvs_exp[drow * 8 + b] = h_bits(vts_gpu_h[srow * 8 + b]);
        }
      }
    compare_bits8("GPU q8 commit k", ck_gpu, ckq_exp);
    compare_bits8("GPU q8 commit v", cv_gpu, cvq_exp);
    compare_bits("GPU q8 commit ks", cks_gpu, cks_exp);
    compare_bits("GPU q8 commit vs", cvs_gpu, cvs_exp);
  } else {
    std::vector<__half> kh(a.kch.size()), vh(a.vch.size());
    for (size_t i = 0; i < kh.size(); ++i) {
      kh[i] = h_from_bits(a.kch[i]);
      vh[i] = h_from_bits(a.vch[i]);
    }
    Device<__half> dkc(kh), dvc(vh);
    Device<__half> dkt(size_t(NKV) * n_nodes * HD),
        dvt(size_t(NKV) * n_nodes * HD);
    launch_tree_qsa_k_norm_rope_append(t, dkraw.p, dvraw.p, dknorm.p, dkt.p,
                                       dvt.p, NKV, HD, NROT, FREQ, EPS,
                                       nullptr);
    launch_tree_qsa_attn_gated(t, dq16.p, dqfull.p, dkc.p, dvc.p, dkt.p, dvt.p,
                               dout.p, NHEAD, NKV, HD, POS0, MAXSEQ, SCALE,
                               nullptr);
    check(hipDeviceSynchronize());
    compare("GPU fp16 attn", dout.get(), attn_oracle, 5e-3f);
    const auto kt_gpu_h = dkt.get(), vt_gpu_h = dvt.get();
    Vec kt_f(kt_gpu_h.size()), vt_f(vt_gpu_h.size()), kt_hf(tk_h.size()),
        vt_hf(tv_h.size());
    for (size_t i = 0; i < kt_f.size(); ++i) {
      kt_f[i] = f16_to_f32(h_bits(kt_gpu_h[i]));
      vt_f[i] = f16_to_f32(h_bits(vt_gpu_h[i]));
      kt_hf[i] = f16_to_f32(tk_h[i]);
      vt_hf[i] = f16_to_f32(tv_h[i]);
    }
    compare("GPU tent k fp16", kt_f, kt_hf, 4e-3f);
    compare("GPU tent v fp16", vt_f, vt_hf, 4e-3f);
    launch_tree_qsa_commit_kv(ct, n_keep, dkt.p, dvt.p, dkc.p, dvc.p, NKV, HD,
                              POS0, MAXSEQ, nullptr);
    check(hipDeviceSynchronize());
    const auto ck_gpu_h = dkc.get(), cv_gpu_h = dvc.get();
    std::vector<uint16_t> ck_gpu(ck_gpu_h.size()), cv_gpu(cv_gpu_h.size());
    for (size_t i = 0; i < ck_gpu.size(); ++i) {
      ck_gpu[i] = h_bits(ck_gpu_h[i]);
      cv_gpu[i] = h_bits(cv_gpu_h[i]);
    }
    // Commit is a byte copy: the *device* tentative rows must land at POS0+r.
    std::vector<uint16_t> ck_exp = a.kch, cv_exp = a.vch;
    for (int kvh = 0; kvh < NKV; ++kvh)
      for (int r = 0; r < n_keep; ++r) {
        const size_t srow = size_t(kvh) * n_nodes + acc[r];
        const size_t drow = size_t(kvh) * MAXSEQ + POS0 + r;
        for (int d = 0; d < HD; ++d) {
          ck_exp[drow * HD + d] = h_bits(kt_gpu_h[srow * HD + d]);
          cv_exp[drow * HD + d] = h_bits(vt_gpu_h[srow * HD + d]);
        }
      }
    compare_bits("GPU fp16 commit k", ck_gpu, ck_exp);
    compare_bits("GPU fp16 commit v", cv_gpu, cv_exp);
  }
}

// Linear verification publishes all rows together. Each query must see
// only its own prefix, with every decode split reduced in its original order.
void check_linear_q8(int n, std::mt19937 &rng) {
  const auto a = make_in(n, true, rng);
  std::vector<int32_t> positions(n);
  std::iota(positions.begin(), positions.end(), POS0);
  Device<int32_t> pos(positions);
  Device<float> q(a.qfull), k(a.kraw), v(a.vraw), qn(a.qnorm), kn(a.knorm);
  constexpr int Q = NHEAD * HD, KV = NKV * HD, S = kQsaDecodeSplits;
  const RopeParams rope(FREQ);
  auto run = [&](bool batch) {
    Device<int8_t> kc(a.kq8), vc(a.vq8);
    Device<uint16_t> ks(a.ksc), vs(a.vsc);
    auto *k_scale = reinterpret_cast<__half *>(ks.p);
    auto *v_scale = reinterpret_cast<__half *>(vs.p);
    Device<__half> qh(n * Q);
    Device<float> out(n * Q), po(n * Q * S), pm(n * NHEAD * S), pl(n * NHEAD * S);
    // Empty splits can leave partial outputs untouched.
    for (auto *buf : {&po, &pm, &pl})
      check(hipMemset(buf->p, 0xa5, buf->n * sizeof(float)));
    if (batch) {
      launch_qsa_decode_batch_q8(
          k.p, v.p, q.p, kn.p, qn.p, qh.p, kc.p, k_scale, vc.p, v_scale, po.p,
          pm.p, pl.p, out.p, n, NHEAD, NKV, HD, NROT, pos.p, MAXSEQ, rope, EPS,
          SCALE, nullptr);
    } else {
      for (int t = 0; t < n; ++t) {
        launch_qsa_k_norm_rope_append_q8(
            k.p + t * KV, v.p + t * KV, kn.p, kc.p, k_scale, vc.p, v_scale,
            NKV, HD, NROT, pos.p + t, MAXSEQ, rope, EPS, nullptr);
        launch_qsa_q_norm_rope(q.p + 2 * t * Q, qn.p, qh.p + t * Q, NHEAD, HD,
                               NROT, pos.p + t, rope, EPS, nullptr);
        launch_qsa_decode_attn_gated_q8(
            qh.p + t * Q, q.p + 2 * t * Q, kc.p, k_scale, vc.p, v_scale,
            po.p + t * Q * S, pm.p + t * NHEAD * S, pl.p + t * NHEAD * S,
            out.p + t * Q, NHEAD, NKV, HD, pos.p + t, MAXSEQ, SCALE, nullptr);
      }
    }
    check(hipGetLastError());
    check(hipStreamSynchronize(nullptr));
    std::vector<uint8_t> data;
    auto append = [&](auto &buf) {
      const size_t offset = data.size(), bytes = buf.n * sizeof(*buf.p);
      data.resize(offset + bytes);
      check(hipMemcpy(data.data() + offset, buf.p, bytes, hipMemcpyDeviceToHost));
    };
    append(qh);
    append(kc);
    append(vc);
    append(ks);
    append(vs);
    append(po);
    append(pm);
    append(pl);
    append(out);
    return data;
  };
  const auto serial = run(false);
  const auto batch = run(true);
  if (serial != batch) {
    std::fprintf(stderr, "FAIL linear Q8 verify n=%d byte=%zu\n", n,
                 size_t(std::mismatch(serial.begin(), serial.end(), batch.begin()).first -
                        serial.begin()));
    ++fails;
  }
}

} // namespace

int main(int argc, char **argv) {
  bool cpu = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
  if (!cpu && argc != 1 && !(argc == 2 && std::strcmp(argv[1], "--gpu") == 0)) {
    std::fprintf(stderr, "usage: %s [--cpu-only|--gpu]\n", argv[0]);
    return 2;
  }
  std::mt19937 rng(271);
  for (int n : {1, 2, 4, 6, 8, 10, 12, 16, 32})
    for (int shape = 0; shape < (n == 1 ? 1 : 3); ++shape)
      for (int q8 = 0; q8 < 2; ++q8) run(n, shape, q8 != 0, !cpu, rng);
  if (!cpu)
    for (int n : {1, 2, 3, 4, 7, 8, 16}) check_linear_q8(n, rng);
  if (fails) {
    std::fprintf(stderr, "%d FAILURES\n", fails);
    return 1;
  }
  std::puts("ALL PASS");
  return 0;
}
