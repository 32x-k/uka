#include "uka/exl3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace uka;

namespace {

void check(hipError_t status, const char *what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

void require(bool condition, const std::string &message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

template <class T> struct Device {
  T *p = nullptr;
  explicit Device(size_t count) { check(hipMalloc(&p, count * sizeof(T)), "hipMalloc"); }
  Device(const void *host, size_t count) : Device(count) {
    check(hipMemcpy(p, host, count * sizeof(T), hipMemcpyHostToDevice), "upload");
  }
  template <class U> explicit Device(const std::vector<U> &v) : Device(v.data(), v.size()) {}
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
  ~Device() { hipFree(p); }
};

struct HostMatrix {
  std::vector<uint16_t> packed;
  std::vector<_Float16> suh, svh;
  Exl3Matrix desc;
  std::vector<float> dense;

  HostMatrix(int rows, int cols, int rate_x2, Exl3Codebook cb, std::mt19937 &rng) {
    packed.resize(size_t(rows) * cols * rate_x2 / 32);
    suh.resize(cols);
    svh.resize(rows);
    for (auto &x : packed) x = uint16_t(rng());
    for (auto &x : suh)
      x = (rng() & 1 ? -1.f : 1.f) * (0.75f + (rng() % 5) * 0.125f);
    for (auto &x : svh)
      x = ((rng() & 1) ? -1.f : 1.f) * (0.75f + (rng() % 5) * 0.125f) /
          std::sqrt(float(cols));
    desc = {packed.data(), suh.data(), svh.data(), rows, cols,
            uint8_t(rate_x2 / 2), bool(rate_x2 & 1), cb, packed.size() * 2};
    dense = exl3_dequantize(desc);
    require(dense.size() == size_t(rows) * cols, "host dequantization size");
  }
};

struct DeviceMatrix {
  Device<uint16_t> trellis;
  Device<_Float16> suh, svh;
  Exl3Matrix desc;

  explicit DeviceMatrix(const HostMatrix &host)
      : trellis(host.packed.data(), host.packed.size()),
        suh(host.suh.data(), host.suh.size()),
        svh(host.svh.data(), host.svh.size()), desc(host.desc) {
    desc.trellis = trellis.p;
    desc.suh = suh.p;
    desc.svh = svh.p;
  }
};

struct ExpertSet {
  std::vector<std::unique_ptr<HostMatrix>> host_gate, host_up, host_down;
  std::vector<std::unique_ptr<DeviceMatrix>> dev_gate, dev_up, dev_down;
  std::vector<Exl3Expert> device;
  int count = 0;
};

ExpertSet make_experts(int count, int hidden, int ffn, std::mt19937 &rng) {
  static constexpr int gate_rates[] = {4, 6, 8, 10, 12, 4, 8, 12};
  static constexpr int up_rates[] = {12, 10, 8, 6, 4, 10, 6, 4};
  static constexpr int down_rates[] = {4, 10, 6, 12, 8, 12, 4, 6};
  static constexpr Exl3Codebook cbs[] = {
      Exl3Codebook::MUL1, Exl3Codebook::MCG, Exl3Codebook::ThreeInst};
  require(count <= 8, "test expert-count fixture bound");
  ExpertSet out;
  out.count = count;
  for (int e = 0; e < count; ++e) {
    auto hg = std::make_unique<HostMatrix>(ffn, hidden, gate_rates[e], cbs[e % 3], rng);
    auto hu = std::make_unique<HostMatrix>(ffn, hidden, up_rates[e], cbs[(e + 1) % 3], rng);
    auto hd = std::make_unique<HostMatrix>(hidden, ffn, down_rates[e], cbs[(e + 2) % 3], rng);
    auto dg = std::make_unique<DeviceMatrix>(*hg);
    auto du = std::make_unique<DeviceMatrix>(*hu);
    auto dd = std::make_unique<DeviceMatrix>(*hd);
    out.device.push_back({dg->desc, du->desc, dd->desc});
    out.host_gate.push_back(std::move(hg));
    out.host_up.push_back(std::move(hu));
    out.host_down.push_back(std::move(hd));
    out.dev_gate.push_back(std::move(dg));
    out.dev_up.push_back(std::move(du));
    out.dev_down.push_back(std::move(dd));
  }
  return out;
}

std::vector<float> project_cpu(const HostMatrix &w, const std::vector<float> &x) {
  std::vector<float> out(w.desc.rows);
  for (int n = 0; n < w.desc.rows; ++n) {
    float sum = 0.f;
    for (int k = 0; k < w.desc.cols; ++k)
      sum += w.dense[size_t(n) * w.desc.cols + k] * x[k];
    out[n] = sum;
  }
  return out;
}

float silu(float x) { return x / (1.f + expf(-x)); }

std::vector<float> expert_cpu(const ExpertSet &experts, int eid,
                              const std::vector<float> &x) {
  const auto gate = project_cpu(*experts.host_gate[eid], x);
  const auto up = project_cpu(*experts.host_up[eid], x);
  std::vector<float> h(gate.size());
  for (size_t i = 0; i < h.size(); ++i)
    h[i] = float(_Float16(silu(gate[i]) * up[i]));
  return project_cpu(*experts.host_down[eid], h);
}

struct Metrics {
  double cosine = 0;
  float max_abs = 0;
  int finite = 0;
};

Metrics compare_close(const std::vector<float> &actual,
                      const std::vector<float> &expected) {
  require(actual.size() == expected.size(), "comparison size mismatch");
  double xy = 0, xx = 0, yy = 0;
  Metrics m;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isfinite(actual[i])) ++m.finite;
    xy += double(actual[i]) * expected[i];
    xx += double(actual[i]) * actual[i];
    yy += double(expected[i]) * expected[i];
    m.max_abs = std::max(m.max_abs, std::abs(actual[i] - expected[i]));
  }
  m.cosine = xy / std::sqrt(xx * yy);
  return m;
}

bool bitwise_same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
bool bitwise_same_half(_Float16 a, _Float16 b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0;
}

int pick_splits(int blocks, int cols, int target) {
  if (blocks >= target || cols < 256) return 1;
  int splits = (target + blocks - 1) / blocks;
  const int bound = cols / 256;
  if (splits > bound) splits = bound;
  return splits > 32 ? 32 : splits;
}

struct Fixture {
  static constexpr int hidden = 256;
  static constexpr int ffn = 128;
  static constexpr int n_exp = 8;
  static constexpr int k_used = 5;
  static constexpr int tree_tokens = 8;
  ExpertSet experts;
  std::vector<int32_t> rids;
  std::vector<float> rw;
  std::vector<_Float16> xhalf;
  std::vector<std::vector<float>> xfloat;

  Fixture() {
    std::mt19937 expert_rng(9017);
    experts = make_experts(n_exp, hidden, ffn, expert_rng);
    std::mt19937 rng(1241);
    xhalf.resize(tree_tokens * hidden);
    xfloat.resize(tree_tokens);
    for (int t = 0; t < tree_tokens; ++t) {
      xfloat[t].resize(hidden);
      for (int i = 0; i < hidden; ++i) {
        const float v = (int(rng() % 2049) - 1024) / (1024.f * std::sqrt(float(hidden)));
        xhalf[size_t(t) * hidden + i] = v;
        xfloat[t][i] = float(xhalf[size_t(t) * hidden + i]);
      }
    }
    rids.resize(tree_tokens * k_used);
    rw.resize(tree_tokens * k_used);
    for (int t = 0; t < tree_tokens; ++t)
      for (int j = 0; j < k_used; ++j) {
        rids[t * k_used + j] = (t + 3 * j) % n_exp;
        rw[t * k_used + j] = 0.17f + 0.031f * ((t + 5 * j) % 7);
      }
  }
  ~Fixture() = default;
  Fixture(const Fixture &) = delete;
};

// Run the production M=1 launches for every tree token and return their fp32 outputs.
std::vector<float> run_m1(const Fixture &f, Device<_Float16> &dx,
                          Device<_Float16> &scratch) {
  Device<float> out(size_t(f.tree_tokens) * f.hidden);
  for (int t = 0; t < f.tree_tokens; ++t) {
    std::vector<Exl3Expert> selected;
    std::vector<float> weights;
    for (int j = 0; j < f.k_used; ++j) {
      selected.push_back(f.experts.device[f.rids[t * f.k_used + j]]);
      weights.push_back(f.rw[t * f.k_used + j]);
    }
    Device<Exl3Expert> de(selected);
    Device<float> dw(weights);
    check(launch_exl3_moe_gate_up_swiglu(de.p, f.k_used, f.ffn,
                                         dx.p + size_t(t) * f.hidden, scratch.p, nullptr, false, true),
          "mixed M=1 gate/up");
    check(launch_exl3_moe_down_weighted(de.p, f.k_used, f.hidden, scratch.p, dw.p,
                                        out.p + size_t(t) * f.hidden, nullptr, false, true),
          "mixed M=1 down");
  }
  check(hipDeviceSynchronize(), "mixed M=1 sync");
  std::vector<float> host(size_t(f.tree_tokens) * f.hidden);
  check(hipMemcpy(host.data(), out.p, host.size() * sizeof(float), hipMemcpyDeviceToHost),
        "mixed M=1 download");
  return host;
}

void check_m1_cpu_and_fixed_grid(const Fixture &f, const std::vector<float> &m1,
                                 Device<_Float16> &dx, Device<_Float16> &scratch) {
  std::vector<float> expected_rows(size_t(f.tree_tokens) * f.hidden);
  for (int t = 0; t < f.tree_tokens; ++t) {
    std::vector<float> acc(f.hidden, 0.f);
    for (int j = 0; j < f.k_used; ++j) {
      const int eid = f.rids[t * f.k_used + j];
      const auto one = expert_cpu(f.experts, eid, f.xfloat[t]);
      for (int i = 0; i < f.hidden; ++i)
        acc[i] += f.rw[t * f.k_used + j] * one[i];
    }
    std::copy(acc.begin(), acc.end(), expected_rows.begin() + size_t(t) * f.hidden);
  }
  const Metrics m = compare_close(m1, expected_rows);
  std::printf("mixed M=1 CPU reference: cosine=%.10f max_abs=%.8g\n", m.cosine, m.max_abs);
  require(m.finite == int(m1.size()) && m.cosine > 0.9999 && m.max_abs < 5e-4f,
          "M=1 decode does not match the CPU reference");

  // The HCQ/HIP-graph decode path consumes the fixed-grid device-count variant.
  Device<int> active(1);
  Device<_Float16> fixed(size_t(f.tree_tokens) * f.hidden);
  check(hipMemcpy(active.p, &f.k_used, sizeof(f.k_used), hipMemcpyHostToDevice), "active count");
  for (int t = 0; t < f.tree_tokens; ++t) {
    std::vector<Exl3Expert> selected;
    std::vector<float> weights;
    for (int j = 0; j < f.k_used; ++j) {
      selected.push_back(f.experts.device[f.rids[t * f.k_used + j]]);
      weights.push_back(f.rw[t * f.k_used + j]);
    }
    Device<Exl3Expert> de(selected);
    Device<float> dw(weights);
    check(launch_exl3_m1_experts(de.p, dw.p, active.p, f.k_used, f.hidden, f.ffn,
                                 dx.p + size_t(t) * f.hidden, scratch.p,
                                 fixed.p + size_t(t) * f.hidden, nullptr, false, true),
          "mixed fixed-grid M=1");
  }
  check(hipDeviceSynchronize(), "fixed-grid sync");
  std::vector<_Float16> actual(size_t(f.tree_tokens) * f.hidden);
  check(hipMemcpy(actual.data(), fixed.p, actual.size() * sizeof(_Float16), hipMemcpyDeviceToHost),
        "fixed-grid download");
  int diffs = 0;
  for (size_t i = 0; i < actual.size(); ++i)
    diffs += !bitwise_same_half(actual[i], _Float16(m1[i]));
  std::printf("mixed M=1 fixed-grid bitwise_diffs=%d\n", diffs);
  require(diffs == 0, "fixed-grid M=1 differs from the production M=1 launches");
}

void check_grouped_tree(const Fixture &f, const std::vector<float> &m1,
                        Device<_Float16> &dx, Device<_Float16> &scratch, int T) {
  const size_t max_pairs = size_t(T) * f.k_used;
  std::vector<int32_t> b_head(size_t(f.n_exp) * 32, -1), active, next, btok, bj;
  int np = 0;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < f.k_used; ++j) {
      const int eid = f.rids[t * f.k_used + j];
      const int key = (eid << 5) | 16 | f.k_used;
      if (b_head[key] < 0) active.push_back(key);
      btok.push_back(t);
      bj.push_back(j);
      next.push_back(b_head[key]);
      b_head[key] = np++;
    }

  std::vector<Exl3Expert> ge(max_pairs);
  std::vector<int32_t> goff(1, 0), gtok(max_pairs), ggrp(max_pairs), gsgu(max_pairs),
      gsdn(max_pairs), tpair(max_pairs, -1);
  int groups = 0, pairs = 0, smax_gu = 0, smax_dn = 0;
  const int sgu = pick_splits((f.ffn / 128) * f.k_used * 2, 4096, 640);
  const int sdn = pick_splits((f.hidden / 128) * f.k_used, 4096, 160);
  for (int key : active) {
    int idx = b_head[key];
    const int eid = key >> 5;
    while (idx >= 0) {
      const int g = groups++;
      ge[g] = f.experts.device[eid];
      gsgu[g] = sgu;
      gsdn[g] = sdn;
      for (int r = 0; r < 32 && idx >= 0; ++r) {
        gtok[pairs] = btok[idx];
        ggrp[pairs] = g;
        tpair[btok[idx] * f.k_used + bj[idx]] = pairs++;
        idx = next[idx];
      }
      goff.push_back(pairs);
    }
    smax_gu = std::max(smax_gu, sgu);
    smax_dn = std::max(smax_dn, sdn);
  }

  Device<Exl3Expert> dge(ge);
  Device<int32_t> dgoff(goff), dgtok(gtok), dggrp(ggrp), dgsgu(gsgu), dgsdn(gsdn), dtpair(tpair);
  Device<float> drw(f.rw);
  Device<float> out(size_t(T) * f.hidden);
  check(hipMemset(out.p, 0x5a, size_t(T) * f.hidden * sizeof(float)), "clear grouped output");
  check(launch_exl3_moe_grouped_gate_up_swiglu(
            dge.p, dgoff.p, dgtok.p, dggrp.p, dgsgu.p, groups, pairs, smax_gu,
            f.ffn, dx.p, scratch.p, nullptr, T, false, nullptr, nullptr, 0, true),
        "mixed grouped gate/up");
  check(launch_exl3_moe_grouped_down_weighted(
            dge.p, dgoff.p, dggrp.p, dgsdn.p, groups, pairs, smax_dn, f.hidden,
            scratch.p, dtpair.p, drw.p, T, f.k_used, out.p, nullptr, false, nullptr, 0, true),
        "mixed grouped down");
  check(hipDeviceSynchronize(), "grouped sync");
  std::vector<float> actual(size_t(T) * f.hidden);
  check(hipMemcpy(actual.data(), out.p, actual.size() * sizeof(float), hipMemcpyDeviceToHost),
        "grouped download");
  int diffs = 0;
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < f.hidden; ++i)
      diffs += !bitwise_same(actual[size_t(t) * f.hidden + i], m1[size_t(t) * f.hidden + i]);
  std::printf("mixed Tree Verify M=%d: groups=%d pairs=%d 0-ULP diffs=%d\n",
              T, groups, pairs, diffs);
  require(diffs == 0, "Tree Verify grouped MoE is not 0-ULP identical to M=1");
}

void check_prefill(const Fixture &fin) {
  constexpr int T = 32;
  constexpr int hidden = Fixture::hidden, ffn = Fixture::ffn;
  constexpr int k = Fixture::k_used, n_exp = Fixture::n_exp;
  const int P = T * k;
  std::mt19937 rng(733);
  std::vector<_Float16> x_tokens(size_t(T) * hidden);
  std::vector<std::vector<float>> x_cpu(T, std::vector<float>(hidden));
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < hidden; ++i) {
      const float v = (int(rng() % 2049) - 1024) / (1024.f * std::sqrt(float(hidden)));
      x_tokens[size_t(t) * hidden + i] = v;
      x_cpu[t][i] = float(x_tokens[size_t(t) * hidden + i]);
    }

  std::vector<int32_t> rids(size_t(T) * k);
  std::vector<float> weights(size_t(T) * k);
  std::vector<std::vector<int>> by_expert(n_exp);
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < k; ++j) {
      const int eid = (t + 3 * j) % n_exp;
      rids[t * k + j] = eid;
      weights[t * k + j] = 0.13f + 0.027f * ((t + 3 * j) % 7);
      by_expert[eid].push_back(t);
    }

  // Production slot order is expert-major. Duplicate each token row into its
  // pair slot so token_src remains null, as in the gathered hot path.
  std::vector<_Float16> x_pairs(size_t(P) * hidden);
  std::vector<float> pair_w(P);
  std::vector<int32_t> grp(P), path(P, 1), tasks;
  std::vector<std::vector<int32_t>> tok_pairs(T);
  std::vector<Exl3Expert> compact;
  std::vector<int32_t> compact_id(n_exp, -1);
  int slot = 0;
  for (int e = 0; e < n_exp; ++e) {
    if (by_expert[e].empty()) continue;
    const int g = int(compact.size());
    compact_id[e] = g;
    compact.push_back(fin.experts.device[e]);
    const int p0 = slot;
    for (int t : by_expert[e]) {
      std::copy_n(x_tokens.begin() + size_t(t) * hidden, hidden,
                  x_pairs.begin() + size_t(slot) * hidden);
      int j = 0;
      while (rids[t * k + j] != e) ++j;
      pair_w[slot] = weights[t * k + j];
      grp[slot] = g;
      tok_pairs[t].push_back(slot);
      ++slot;
    }
    for (int r = 0; r < slot - p0; r += 64)
      tasks.insert(tasks.end(), {g, p0 + r, std::min(64, slot - p0 - r)});
  }
  require(slot == P, "prefill pair-slot count");
  std::vector<int32_t> tok_off(T + 1, 0), tok_list;
  for (int t = 0; t < T; ++t) {
    std::sort(tok_pairs[t].begin(), tok_pairs[t].end());
    tok_off[t + 1] = tok_off[t] + int(tok_pairs[t].size());
    tok_list.insert(tok_list.end(), tok_pairs[t].begin(), tok_pairs[t].end());
  }
  std::vector<int32_t> hdr(32, 0);
  hdr[kMoePc] = 0;
  hdr[kMoePh] = P;
  hdr[kMoeNb] = int(tasks.size() / 3);
  hdr[kMoeP] = P;
  hdr[kMoeNg] = int(compact.size());

  Device<Exl3Expert> dexp(compact);
  Device<int32_t> dgrp(grp), dpath(path), dtasks(tasks), dhdr(hdr), doff(tok_off), dlist(tok_list);
  Device<float> dpw(pair_w);
  Device<_Float16> dx(x_pairs), xr(size_t(P) * std::max(hidden, ffn)), hh(size_t(P) * ffn);
  Device<float> yg(size_t(P) * ffn), yu(size_t(P) * ffn), yo(size_t(P) * hidden),
      out(size_t(T) * hidden);

  check(launch_exl3_pf_moe_stage(dexp.p, dgrp.p, dpath.p, dhdr.p, -1, nullptr,
                                 dtasks.p, nullptr, nullptr, nullptr, P, n_exp, 0,
                                 ffn, hidden, dx.p, xr.p, yg.p, nullptr),
        "mixed prefill gate");
  check(launch_exl3_pf_moe_stage(dexp.p, dgrp.p, dpath.p, dhdr.p, -1, nullptr,
                                 dtasks.p, nullptr, nullptr, nullptr, P, n_exp, 1,
                                 ffn, hidden, dx.p, xr.p, yu.p, nullptr),
        "mixed prefill up");
  launch_exl3_moe_swiglu_rng(yg.p, yu.p, dhdr.p, -1, ffn, P, nullptr);
  launch_exl3_moe_f32_to_fp16_rng(yg.p, hh.p, dhdr.p, -1, ffn, P, nullptr);
  check(launch_exl3_pf_moe_stage(dexp.p, dgrp.p, dpath.p, dhdr.p, -1, nullptr,
                                 dtasks.p, nullptr, nullptr, nullptr, P, n_exp, 2,
                                 hidden, ffn, hh.p, xr.p, yo.p, nullptr),
        "mixed prefill down");
  launch_exl3_moe_scatter(yo.p, yo.p, dhdr.p, doff.p, dlist.p, dpw.p, T, hidden,
                          out.p, nullptr, false, true);
  check(hipDeviceSynchronize(), "mixed prefill sync");

  std::vector<float> actual(size_t(T) * hidden), expected(size_t(T) * hidden, 0.f);
  check(hipMemcpy(actual.data(), out.p, actual.size() * sizeof(float), hipMemcpyDeviceToHost),
        "mixed prefill download");
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < k; ++j) {
      const int eid = rids[t * k + j];
      const auto one = expert_cpu(fin.experts, eid, x_cpu[t]);
      for (int i = 0; i < hidden; ++i)
        expected[size_t(t) * hidden + i] += weights[t * k + j] * one[i];
    }
  const Metrics m = compare_close(actual, expected);
  std::printf("mixed Prefill M=%d CPU reference: cosine=%.10f max_abs=%.8g\n",
              T, m.cosine, m.max_abs);
  require(m.finite == int(actual.size()) && m.cosine > 0.9999 && m.max_abs < 5e-4f,
          "prefill grouped MoE does not match the CPU reference");
}

void run_device(int device) {
  check(hipSetDevice(device), "set test device");
  hipDeviceProp_t props;
  check(hipGetDeviceProperties(&props, device), "device properties");
  if (strncmp(props.gcnArchName, "gfx1201", 7) && strncmp(props.gcnArchName, "gfx1151", 7))
    return;
  std::printf("device %d %s (%s)\n", device, props.name, props.gcnArchName);
  Fixture f;
  Device<_Float16> dx(f.xhalf);
  Device<_Float16> scratch(size_t(f.tree_tokens) * f.k_used * f.ffn);
  const auto m1 = run_m1(f, dx, scratch);
  check_m1_cpu_and_fixed_grid(f, m1, dx, scratch);
  check_grouped_tree(f, m1, dx, scratch, 4);
  check_grouped_tree(f, m1, dx, scratch, 8);
  check_prefill(f);
  check(hipDeviceSynchronize(), "final device sync");
}

} // namespace

int main() {
  int count = 0;
  check(hipGetDeviceCount(&count), "device count");
  int tested = 0;
  for (int d = 0; d < count; ++d) {
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, d) != hipSuccess) continue;
    if (!strncmp(props.gcnArchName, "gfx1201", 7) || !strncmp(props.gcnArchName, "gfx1151", 7)) {
      run_device(d);
      ++tested;
    }
  }
  require(tested > 0, "no gfx1201/gfx1151 device available");
  std::puts("uka-exl3-mixed-moe-test: PASS");
  return 0;
}
