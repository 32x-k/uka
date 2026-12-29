#include "uka/exl3.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <numeric>
#include <random>
#include <unistd.h>

using namespace uka;
namespace {
void check(hipError_t status) {
  if (status != hipSuccess) {
    fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
    exit(1);
  }
}
template <class T> struct Device {
  T *p{};
  explicit Device(size_t count) { check(hipMalloc(&p, count * sizeof(T))); }
  Device(const void *host, size_t count) : Device(count) {
    check(hipMemcpy(p, host, count * sizeof(T), hipMemcpyHostToDevice));
  }
  explicit Device(const std::vector<T> &v) : Device(v.data(), v.size()) {}
  Device(const Device &) = delete;
  ~Device() { hipFree(p); }
};

// The skinny down projection uses separate 16- and 32-column waves.
// Cover both sides of the crossover and the final incomplete tile.
bool flash_prefill_exact() {
  constexpr int rank = 320, width = 10240, rows = 256;
  std::mt19937 gen(635);
  std::uniform_real_distribution<float> rnd(-0.1f, 0.1f);
  std::vector<uint16_t> bf(width * rank);
  std::vector<float> x(rows * width);
  for (auto& v : bf) v = std::bit_cast<uint32_t>(rnd(gen)) >> 16;
  for (auto& v : x) v = rnd(gen) * 20.0f;
  Device<uint16_t> w(bf);
  constexpr int H = width / 4;
  Device<float> xn(x), a(rows * H), b(rows * H + 32), lo(rows * rank), gate(rows * width);
  auto exact = [&](size_t count) {
    check(hipGetLastError());
    std::vector<float> u(count), v(count + 32);
    check(hipMemcpy(u.data(), a.p, u.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(v.data(), b.p, v.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(u.data(), v.data(), count * sizeof(float))) return false;
    for (float value : u) if (!std::isfinite(value)) return false;
    for (size_t i = count; i < v.size(); ++i)
      if (std::bit_cast<uint32_t>(v[i]) != 0xfefefefe) return false;
    return true;
  };
  auto reset = [&](size_t count) {
    check(hipMemset(a.p, 0xff, count * sizeof(float)));
    check(hipMemset(b.p, 0xfe, (count + 32) * sizeof(float)));
  };
  check(hipMemcpy(lo.p, x.data(), rows * rank * sizeof(float), hipMemcpyHostToDevice));
  for (int t : {16, 71, 177, 192, 193, rows}) {
    reset(t * rank);
    kernels::launch_gemm(TensorType::BF16, w.p, xn.p, a.p, t, rank, width, nullptr);
    kernels::launch_flash_hc_down(w.p, xn.p, b.p, t, nullptr);
    if (!exact(t * rank)) return false;

    reset(t * H);
    kernels::launch_gemm(TensorType::BF16, w.p, lo.p, gate.p, t, width, rank, nullptr);
    kernels::launch_gr_pre_gated_batch(xn.p, gate.p, a.p, t, H, 4, nullptr);
    kernels::launch_flash_hc_up_gr(w.p, lo.p, xn.p, b.p, t, nullptr);
    if (!exact(t * H)) return false;
  }
  return true;
}

// Compare the Flash-Next M=1 path against the independent projection,
// gating and partition calls. Check all live intermediates and the helper
// copy as well as the winning expert order.
bool flash_decode_exact() {
  constexpr int h = 2560, width = 4 * h, rank = 320, experts = 512, k = 10;
  struct Outputs {
    float lo[rank], gate[width], inject[4], mixed[h], logits[experts];
    __half input[h], published[h];
    int32_t ids[k], history[k];
    float weights[k], hot_w[k], cold_w[k];
    int hot_count[2], cold_count;
    Exl3Expert hot[k], cold[k];
  };
  std::mt19937 gen(627);
  std::uniform_real_distribution<float> rnd(-0.1f, 0.1f);
  std::vector<uint16_t> bf(2 * width * rank);
  for (auto& v : bf) v = std::bit_cast<uint32_t>(rnd(gen)) >> 16;
  std::vector<float> x(width), inject(4 * width), router(h * experts);
  for (auto& v : x) v = rnd(gen) * 20.0f;
  for (auto& v : inject) v = rnd(gen);
  for (auto& v : router) v = rnd(gen);
  std::vector<Exl3Expert> desc(experts);
  for (int i = 0; i < experts; ++i) desc[i].up.trellis_bytes = i + 1;
  Device<uint16_t> w(bf);
  Device<float> xn(x), iw(inject), rw(router);
  Device<Exl3Expert> meta(desc);
  Device<Outputs> out(2);
  Outputs cpu[2];
  for (int test = 0; test < 5; ++test) {
    // Identical scores stress rank ties on each side of the split.
    if (test == 2) check(hipMemset(rw.p, 0, router.size() * sizeof(float)));
    std::vector<int32_t> slots(experts);
    for (int i = 0; i < experts; ++i)
      slots[i] = test == 1 || test == 2 || ((test == 0 || test == 4) && (i & 1)) ? i : -1;
    Device<int32_t> map(slots);
    check(hipMemset(out.p, 0xa5, sizeof(cpu)));
    auto* a = out.p;
    auto* b = out.p + 1;
    auto* up = w.p + width * rank;
    using namespace uka::kernels;
    launch_gemv(TensorType::BF16, w.p, xn.p, a->lo, rank, width, nullptr);
    launch_gr_down_silu(a->lo, rank, 4, nullptr);
    launch_gemv(TensorType::BF16, up, a->lo, a->gate, width, rank, nullptr);
    launch_gr_pre_gated(xn.p, a->gate, a->mixed, h, 4, nullptr, a->input, a->published);
    launch_gemv(TensorType::F32, iw.p, xn.p, a->inject, 4, width, nullptr);
    launch_gemv(TensorType::F32, rw.p, a->mixed, a->logits, experts, h, nullptr);
    launch_router_top10(a->logits, a->ids, a->weights, experts, k, nullptr);
    check(launch_exl3_m1_route(a->ids, a->weights, k, experts, map.p, meta.p,
                               a->hot, a->hot_w, a->hot_count, a->cold,
                               a->cold_w, &a->cold_count, a->history, nullptr));
    launch_flash_hc_decode(w.p, up, iw.p, xn.p, b->lo, b->gate, b->inject,
                           b->mixed, b->input, nullptr);
    launch_flash_router(rw.p, b->mixed, b->logits, b->input, b->published, nullptr);
    launch_router_top10_m1(b->logits, b->ids, b->weights, experts, k,
                           {map.p, meta.p, b->hot, b->hot_w, b->hot_count,
                            b->cold, b->cold_w, &b->cold_count, b->history}, nullptr);
    check(hipGetLastError());
    check(hipMemcpy(cpu, out.p, sizeof(cpu), hipMemcpyDeviceToHost));
    if (std::memcmp(cpu, cpu + 1, sizeof(Outputs)) ||
        cpu[1].hot_count[0] + cpu[1].cold_count != k) return false;
    if (test >= 2)
      for (int i = 0; i < k; ++i)
        if (cpu[1].ids[i] != i) return false;
  }
  return true;
}

// Reconstruct the slot order independently. Cold rows come first, but hot
// experts get the first compact IDs. Include duplicate routes, invalid IDs,
// a run crossing 64 rows and a partial wave of experts.
bool prefill_routes_exact(bool mixed) {
  constexpr int tokens = 137, k = 10, experts = 67, pairs = tokens * k;
  const Exl3MoeMeta lay{pairs, tokens, experts + pairs / 16, experts + pairs / 64 + 8};
  std::vector<Exl3Expert> table(experts);
  std::vector<int32_t> hot(experts), ids(pairs), pos(pairs, -1);
  std::vector<float> weights(pairs);
  std::vector<std::vector<int>> runs(experts);
  for (int i = 0; i < experts; i++) {
    hot[i] = i % 3 ? i : -1;
    for (auto* w : {&table[i].gate, &table[i].up, &table[i].down}) {
      w->rows = 128 * (i + 1);
      w->bits = mixed ? 4 : 2;
    }
  }
  for (int q = 0; q < pairs; q++) {
    int e = q % k < 2 ? 6 : (13 * q) % experts;
    ids[q] = q % 19 ? e : -1;
    weights[q] = float(q + 1) / pairs;
    if (ids[q] >= 0) runs[e].push_back(q);
  }
  Device<int32_t> rid(ids), slots(hot), primary(lay.total()), peer(lay.total());
  Device<int32_t> scratch(experts * 17 + tokens + pairs);
  Device<float> rw(weights);
  Device<Exl3Expert> source(table), de(experts), pe(experts);
  check(launch_exl3_moe_meta_build(rid.p, rw.p, tokens, k, experts, slots.p,
        source.p, primary.p, peer.p, de.p, pe.p, scratch.p, lay, nullptr, mixed));
  std::vector<int32_t> d(lay.total()), p(lay.total());
  check(hipMemcpy(d.data(), primary.p, d.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  check(hipMemcpy(p.data(), peer.p, p.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  int rows = 0, pc = 0, work = 0, before = 0, sp = 0;
  for (bool resident : {false, true}) {
    for (int e = 0; e < experts; ++e) {
      if (runs[e].empty() || resident != (hot[e] >= 0)) continue;
      if (!resident) work += runs[e].size() >= 8 ? 2 : 1;
      for (int q : runs[e]) {
        if (d[lay.o_src() + rows] != q / k ||
            std::memcmp(&weights[q], &d[lay.o_w() + rows], sizeof(float)))
          return false;
        pos[q] = rows++;
      }
    }
    if (!resident) pc = rows;
  }
  int ng = 0, na = 0, nb = 0;
  for (bool resident : {true, false}) {
    const auto& md = resident ? d : p;
    for (int e = 0; e < experts; ++e) {
      if (runs[e].empty() || resident != (hot[e] >= 0)) continue;
      int first = pos[runs[e][0]], m = int(runs[e].size());
      if (!resident) {
        if (!sp && before && before >= work / 2) sp = first;
        before += m >= 8 ? 2 : 1;
      }
      for (int i = first; i < first + m; ++i)
        if (md[lay.o_grp() + i] != ng || md[lay.o_path() + i] != int(!resident || mixed))
          return false;
      int base = !resident ? lay.o_cbta() : mixed ? lay.o_bta() : lay.o_ata();
      int& count = resident ? na : nb;
      for (int j = 0; j < m; j += 64) {
        int start = base + 3 * count++;
        if (md[start] != ng || md[start + 1] != first + j ||
            md[start + 2] != std::min(64, m - j)) return false;
      }
      ++ng;
    }
  }
  int offset = 0;
  for (int t = 0; t < tokens; t++) {
    if (d[lay.o_off() + t] != offset) return false;
    for (int e = 0; e < experts; ++e)
      for (int q : runs[e])
        if (q / k == t && d[lay.o_list() + offset++] != pos[q]) return false;
  }
  const int expected[] = {pc, rows - pc, mixed ? 0 : na, mixed ? na : 0,
                          0, 0, nb, 0, 0, 0, sp, rows, ng};
  return offset == rows && d[lay.o_off() + tokens] == rows &&
         !std::memcmp(expected, d.data() + lay.o_hdr(), sizeof(expected)) &&
         !std::memcmp(expected, p.data() + lay.o_hdr(), sizeof(expected));
}


bool ordered_moe_combine_exact() {
  constexpr int width = 2560, pairs = 10, tokens = 4;
  // Empty, odd and even lists. The slot numbers are deliberately not sorted:
  // cold slots precede hot slots in memory, while the inverse map interleaves them.
  Device<int32_t> off(std::vector<int32_t>{0, 0, 3, 9, 10});
  Device<int32_t> list(std::vector<int32_t>{6, 1, 7, 0, 8, 5, 2, 9, 3, 4});
  Device<float> weights(std::vector<float>{
      0.18731f, 0.2917f, 0.126f, 0.073f, 0.191f,
      0.08f, 0.355f, 0.12f, 0.011f, 0.28f});
  std::mt19937 gen(171);
  std::uniform_real_distribution<float> random(-20.f, 20.f);
  std::vector<float> rows(pairs * width);
  for (float& x : rows)
    x = random(gen);
  Device<float> hot(rows), staged(rows);
  float *host_cold = nullptr, *cold = nullptr;
  check(hipHostMalloc(&host_cold, rows.size() * sizeof(float), hipHostMallocMapped));
  check(hipHostGetDevicePointer(reinterpret_cast<void **>(&cold), host_cold, 0));
  for (size_t i = 0; i < rows.size(); ++i)
    host_cold[i] = -rows[i];

  Device<float> reference(tokens * width), tiled(tokens * width);
  std::vector<float> a(tokens * width), b(tokens * width);
  bool ok = true;
  for (int pc : {0, 5, pairs}) {
    std::vector<int32_t> header(32);
    header[kMoePc] = pc;
    header[kMoeSp] = pc / 2;
    Device<int32_t> hdr(header);
    launch_exl3_moe_scatter(cold, hot.p, hdr.p, off.p, list.p, weights.p,
                            tokens, width, reference.p, nullptr, false, false);
    launch_exl3_moe_scatter(cold, hot.p, hdr.p, off.p, list.p, weights.p,
                            tokens, width, tiled.p, nullptr, false, true);
    check(hipGetLastError());
    check(hipMemcpy(a.data(), reference.p, a.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), tiled.p, b.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
      fprintf(stderr, "Ordered MoE combine differs bitwise (cold slots=%d)\n", pc);
      ok = false;
    }

    launch_exl3_moe_stage_cold_rows(cold, hdr.p, width, 0, staged.p, nullptr);
    launch_exl3_moe_stage_cold_rows(cold, hdr.p, width, 1, staged.p, nullptr);
    launch_exl3_moe_scatter(staged.p, staged.p, hdr.p, off.p, list.p, weights.p,
                            tokens, width, tiled.p, nullptr, false, true);
    check(hipGetLastError());
    check(hipMemcpy(b.data(), tiled.p, b.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
      fprintf(stderr, "Staged MoE combine differs bitwise (cold slots=%d)\n", pc);
      ok = false;
    }
  }
  check(hipHostFree(host_cold));
  if (ok)
    puts("Ordered MoE combine bitwise PASS");
  return ok;
}

bool prefill_moe_exact(Exl3Matrix w, const _Float16 *x, _Float16 *scratch,
                       float *y, const std::vector<float> &dense, int m) {
  const int n = w.rows, k = w.cols;
  std::vector<float> out(dense.size());
  auto matches = [&](const std::vector<float> &expected, const float *device,
                     const char *projection) {
    check(hipMemcpy(out.data(), device, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (!std::memcmp(out.data(), expected.data(), out.size() * sizeof(float)))
      return true;
    fprintf(stderr, "%s differs bitwise: bits_x2=%d M=%d\n", projection, w.bits_x2(), m);
    return false;
  };
  check(launch_exl3_shared_prefill(w, x, y, scratch, m, nullptr));
  bool ok = matches(dense, y, "Shared prefill");
  if (w.bits_x2() != 4 && w.bits_x2() != 5)
    return ok;

  Device<Exl3Expert> experts(std::vector<Exl3Expert>{{w, w, w}});
  Device<int32_t> grp(std::vector<int32_t>(m, 0)), path(m);
  std::vector<int32_t> tasks, header(32);
  // Short expert runs and tile boundaries, including non-aligned starts.
  int row = 0;
  for (int count : {1, 5, 15, 16, 17, 33}) {
    if (row + count > m)
      break;
    tasks.insert(tasks.end(), {0, row, count});
    row += count;
  }
  for (; row < m; row += 64)
    tasks.insert(tasks.end(), {0, row, std::min(64, m - row)});
  Device<int32_t> task(tasks), hdr(32);
  Device<_Float16> scratch_up(size_t(m) * k);
  Device<float> up(size_t(m) * n);
  for (bool fp8 : {true, false}) {
    std::vector<float> fp16_ref(dense.size());
    const int32_t *ata = fp8 ? task.p : nullptr;
    const int32_t *bta = fp8 ? nullptr : task.p;
    std::vector<int32_t> paths(m, fp8 ? 0 : 1);
    check(hipMemcpy(path.p, paths.data(), m * sizeof(int32_t), hipMemcpyHostToDevice));
    auto set_header = [&](bool hot) {
      header[kMoeP] = m;
      header[kMoePc] = hot ? 0 : m;
      header[kMoeNa] = fp8 ? tasks.size() / 3 : 0;
      header[kMoeNb] = header[kMoeNbc] = fp8 ? 0 : tasks.size() / 3;
      check(hipMemcpy(hdr.p, header.data(), header.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    };
    auto stage = [&](int mode) {
      check(launch_exl3_pf_moe_stage(experts.p, grp.p, path.p, hdr.p, mode,
          ata, bta, nullptr, nullptr, nullptr, m, 1, 0, n, k, x, scratch, y, nullptr));
    };
    if (!fp8) {
      // Cold mode selects the original FP16 kernel on gfx1201.
      set_header(false);
      stage(0);
      check(hipMemcpy(fp16_ref.data(), y, dense.size() * sizeof(float), hipMemcpyDeviceToHost));
    }
    const auto &expected = fp8 ? dense : fp16_ref;
    set_header(true);
    stage(-1);
    ok &= matches(expected, y, fp8 ? "Hot FP8" : "Hot FP16");
    check(launch_exl3_pf_moe_stage_gu(experts.p, grp.p, path.p, hdr.p, -1,
        ata, bta, nullptr, nullptr, m, 1, n, k, x, scratch, scratch_up.p,
        y, up.p, nullptr));
    ok &= matches(expected, y, fp8 ? "Hot FP8 fused gate" : "Hot FP16 fused gate");
    ok &= matches(expected, up.p, fp8 ? "Hot FP8 fused up" : "Hot FP16 fused up");
    if (fp8) {
      // The up projection may need a different rotation from the gate.
      Device<_Float16> signs(std::vector<_Float16>(k, 1));
      auto other = w;
      other.suh = signs.p;
      check(launch_exl3_gemm_wmma(other, x, y, scratch, m, nullptr));
      std::vector<float> rotated(dense.size());
      check(hipMemcpy(rotated.data(), y, rotated.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
      Exl3Expert pair{w, other, w};
      Device<Exl3Expert> distinct(&pair, 1);
      check(launch_exl3_pf_moe_stage_gu(distinct.p, grp.p, path.p, hdr.p, -1,
          ata, bta, nullptr, nullptr, m, 1, n, k, x, scratch, scratch_up.p,
          y, up.p, nullptr, 0, 2));
      ok &= matches(dense, y, "Hot FP8 distinct gate");
      ok &= matches(rotated, up.p, "Hot FP8 distinct up");
    }
  }
  return ok;
}

bool run_matrix(Exl3Matrix w, std::mt19937 &rng, bool bench,
                std::initializer_list<int> batches, bool wmma8,
                bool checkpoint, bool fp16_only = false) {
  int k = w.cols, n = w.rows;
  const int max_m = *std::max_element(batches.begin(), batches.end());
  const int capacity = std::max(64, max_m);
  std::vector<_Float16> x(capacity * k);
  for (auto &v : x)
    v = (int(rng() % 2049) - 1024) / (1024.f * std::sqrt(float(k)));
  auto dense = exl3_dequantize(w);
  if (dense.size() != size_t(n) * k)
    return false;
  std::vector<float> ref(max_m * n);
  std::vector<float> xf(x.begin(), x.end());
  for (int m = 0; m < max_m; ++m)
    for (int i = 0; i < n; ++i) {
      double dot = 0;
      for (int j = 0; j < k; ++j)
        dot += double(xf[m * k + j]) * dense[i * k + j];
      ref[m * n + i] = dot;
    }
  Device<uint16_t> dw(w.trellis, w.trellis_bytes / 2);
  Device<_Float16> du(w.suh, k), dv(w.svh, n), dx(x), scratch(capacity * k);
  Device<float> dy(capacity * n);
  w.trellis = dw.p;
  w.suh = du.p;
  w.svh = dv.p;
  hipEvent_t start, stop;
  check(hipEventCreate(&start));
  check(hipEventCreate(&stop));
  int device;
  hipDeviceProp_t props;
  check(hipGetDevice(&device));
  check(hipGetDeviceProperties(&props, device));
  bool rdna4 = !strncmp(props.gcnArchName, "gfx1201", 7);
  bool ok = true;
  // A shared decode must retain the single-row dot order. Cache independent
  // GEMV rows for exact comparison in addition to the CPU accuracy check.
  const int exact_rows = std::min(8, max_m);
  std::vector<float> single(size_t(exact_rows) * n);
  for (int row = 0; row < exact_rows; ++row)
    check(launch_exl3_gemv_f16(w, dx.p + size_t(row) * k, dy.p + size_t(row) * n,
                               scratch.p, 1, nullptr));
  check(hipMemcpy(single.data(), dy.p, single.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (int m : batches) {
    const bool gemv = m < 8 || (m == 8 && !wmma8);
    auto launch = [&] {
      if (gemv) check(launch_exl3_gemv_f16(w, dx.p, dy.p, scratch.p, m));
      else check(launch_exl3_gemm_wmma(w, dx.p, dy.p, scratch.p, m, nullptr, fp16_only));
    };
    launch();
    std::vector<float> out(m * n);
    check(hipMemcpy(out.data(), dy.p, out.size() * 4, hipMemcpyDeviceToHost));
    if (gemv && std::memcmp(out.data(), single.data(), out.size() * sizeof(float))) {
      std::fprintf(stderr, "Shared GEMV differs from single rows: bits_x2=%d M=%d\n", w.bits_x2(), m);
      ok = false;
    }
    if (m == 32 || (m > 64 && rdna4 && w.cb == Exl3Codebook::MUL1)) {
      // Overlap the final tile if needed so every reference launch uses M16.
      for (int offset = 0; offset < m; offset += 16) {
        const int row = std::min(offset, m - 16);
        check(launch_exl3_gemm_wmma(w, dx.p + size_t(row) * k,
                                   dy.p + size_t(row) * n, scratch.p, 16, nullptr, fp16_only));
      }
      std::vector<float> tiled(out.size());
      check(hipMemcpy(tiled.data(), dy.p, out.size() * sizeof(float), hipMemcpyDeviceToHost));
      if (std::memcmp(out.data(), tiled.data(), out.size() * sizeof(float))) {
        std::fprintf(stderr, "M%d differs from M16 tiles: bits_x2=%d\n", m, w.bits_x2());
        ok = false;
      }
    }
    if (m >= 128 && rdna4 && w.cb == Exl3Codebook::MUL1)
      ok &= prefill_moe_exact(w, dx.p, scratch.p, dy.p, out, m);
    double xx = 0, yy = 0, xy = 0, err = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      double a = ref[i], b = out[i];
      xx += a * a;
      yy += b * b;
      xy += a * b;
      err = std::max(err, std::abs(a - b));
    }
    double cosine = xy / std::sqrt(xx * yy);
    if (rdna4 && w.cb == Exl3Codebook::MUL1 && m >= 16 && !fp16_only)
      ok &= cosine > 0.999 && std::abs(std::sqrt(yy / xx) - 1) < 0.02;
    else if (checkpoint)
      ok &= cosine > 0.9999;
    else
      ok &= cosine > 0.999999 && err < 0.005;
    printf("N=%d K=%d bpw=%.1f cb=%d M=%d max_abs=%.8g cosine=%.10f", n, k,
           w.bits_x2() / 2., int(w.cb), m, err, cosine);
    if (bench) {
      constexpr int repeats = 25;
      check(hipEventRecord(start));
      for (int i = 0; i < repeats; ++i)
        launch();
      check(hipEventRecord(stop));
      check(hipEventSynchronize(stop));
      float ms;
      check(hipEventElapsedTime(&ms, start, stop));
      double us = 1000. * ms / repeats;
      printf(" us=%.2f packed_GB/s=%.3f", us, w.trellis_bytes / (us * 1000));
      ok &= std::isfinite(us) && us > 0;
    }
    puts("");
  }
  check(hipEventDestroy(start));
  check(hipEventDestroy(stop));
  return ok;
}
bool run(int n, int k, int bits_x2, Exl3Codebook cb, bool bench,
         std::initializer_list<int> batches = {1, 2, 4, 8, 16, 32, 64},
         bool wmma8 = false, bool fp16_only = false) {
  std::mt19937 rng(137 + n + bits_x2 / 2);
  std::vector<uint16_t> packed(size_t(n) * k / 32 * bits_x2);
  for (auto &p : packed)
    p = rng();
  std::vector<_Float16> suh(k), svh(n);
  for (auto &s : suh)
    s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f);
  for (auto &s : svh)
    s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f);
  Exl3Matrix w{packed.data(),
               suh.data(),
               svh.data(),
               n,
               k,
               uint8_t(bits_x2 / 2),
               bool(bits_x2 % 2),
               cb,
               packed.size() * 2};
  return run_matrix(w, rng, bench, batches, wmma8, false, fp16_only);
}

struct Projection {
  Device<uint16_t> trellis;
  Device<_Float16> suh, svh;
  Exl3Matrix matrix;

  explicit Projection(Exl3Matrix host)
      : trellis(host.trellis, host.trellis_bytes / 2), suh(host.suh, host.cols),
        svh(host.svh, host.rows), matrix(host) {
    matrix.trellis = trellis.p;
    matrix.suh = suh.p;
    matrix.svh = svh.p;
  }
};

// Compare every output column to independent eight-row GEMV slices, including
// GDN's unequal split counts and a partial tile at each verification width.
bool dense_verify_exact(bool primary) {
  std::mt19937 rng(945912);
  auto fill = [&](std::vector<_Float16>& v) {
    for (auto& t : v) t = (int(rng() % 16385) - 8192) / 8192.f;
  };
  auto projection = [&](int n, int k) {
    std::vector<uint16_t> words(size_t(n) * k * 12 / 32);
    for (auto& u : words) u = rng();
    std::vector<_Float16> a(k), b(n);
    fill(a);
    fill(b);
    return std::make_unique<Projection>(Exl3Matrix{
        words.data(), a.data(), b.data(), n, k, 6, false,
        Exl3Codebook::MUL1, words.size() * 2});
  };
  const char *tuning = std::getenv("UKA_EXL3_TUNED_ROWS");
  const bool enabled = primary && !std::getenv("UKA_SPLITS") && (!tuning || std::atoi(tuning));
  for (auto [n, k, other] : {std::array{640, 2560, 640}, {512, 2560, 512}, {2560, 640, 0},
                          {10240, 2560, 0}, {6144, 2560, 0}, {2560, 6144, 0}, {12288, 2560, 0},
                          {6144, 2560, 10240}, {4096, 2560, 0}, {512, 2560, 0}, {128, 2560, 0}}) {
    auto w = projection(n, k);
    auto second = other ? projection(other, k) : nullptr;
    const auto w1 = second ? second->matrix : Exl3Matrix{};
    std::vector<_Float16> input(16 * k);
    fill(input);
    Device<_Float16> x(input), scratch(16 * k);
    Device<float> ref(16 * (n + other)), result(16 * (n + other) + 16);
    for (int m = 1; m <= 16; ++m) {
      const size_t count = m * (n + other);
      check(hipMemset(result.p, 0xfe, (count + 16) * sizeof(float)));
      auto st = launch_exl3_verify_dense(w->matrix, x.p, result.p, m, nullptr,
                                         w1, other ? result.p + m * n : nullptr);
      if (!enabled || m == 1 || m == 9) {
        if (st != hipErrorNotSupported) return false;
        continue;
      }
      check(st);
      for (int off = 0; off < m; off += 8) {
        int rows = std::min(8, m - off);
        check(launch_exl3_gemv_f16(w->matrix, x.p + off * k, ref.p + off * n,
                                    scratch.p, rows, nullptr));
        if (other)
          check(launch_exl3_gemv_f16(w1, x.p + off * k, ref.p + m * n + off * other,
                                      scratch.p, rows, nullptr));
      }
      std::vector<float> a(count), b(count + 16);
      check(hipMemcpy(a.data(), ref.p, a.size() * sizeof(float), hipMemcpyDeviceToHost));
      check(hipMemcpy(b.data(), result.p, b.size() * sizeof(float), hipMemcpyDeviceToHost));
      if (std::memcmp(a.data(), b.data(), count * sizeof(float))) {
        std::fprintf(stderr, "Verify projection mismatch rows=%d K=%d N=%d+%d\n", m, k, n, other);
        return false;
      }
      for (float v : a) if (!std::isfinite(v)) return false;
      for (size_t j = count; j < b.size(); ++j)
        if (std::bit_cast<uint32_t>(b[j]) != 0xfefefefe) return false;
    }
    if (!enabled) break;
  }
  return true;
}

// The fused chain must retain the intermediate half rounding. Include
// unaligned hot starts, a full 64-row run and untouched cold slots.
bool hot_fp8_chain_exact(int uniform_rate) {
  constexpr int hidden = 2560, width = 640, cold = 3, pairs = cold + 64 + 11;
  std::mt19937 rng(770);
  std::vector<std::unique_ptr<Projection>> weights;
  auto matrix = [&](int n, int k, int rate) {
    std::vector<uint16_t> words(size_t(n) * k * rate / 32);
    for (auto &w : words)
      w = rng();
    std::vector<_Float16> u(k), v(n);
    for (auto *vec : {&u, &v})
      for (auto &s : *vec)
        s = (int(rng() % 2049) - 1024) / 1024.f;
    Exl3Matrix m{words.data(), u.data(), v.data(), n, k, uint8_t(rate / 2),
                 bool(rate & 1), Exl3Codebook::MUL1, words.size() * 2};
    return weights.emplace_back(std::make_unique<Projection>(m))->matrix;
  };
  std::vector<Exl3Expert> entries;
  for (int r : {4, 5}) {
    const int rate = uniform_rate ? uniform_rate : r;
    const int up_rate = uniform_rate ? uniform_rate : 9 - r;
    entries.push_back({matrix(width, hidden, rate), matrix(width, hidden, up_rate),
                       matrix(hidden, width, rate)});
  }
  entries[0].up.suh = entries[0].gate.suh;
  Device<Exl3Expert> experts(entries);
  std::vector<int32_t> header(32), group(pairs);
  header[kMoePc] = cold;
  header[kMoePh] = pairs - cold;
  header[kMoeP] = pairs;
  header[kMoeNa] = 2;
  std::fill(group.begin() + cold + 64, group.end(), 1);
  Device<int32_t> hdr(header), grp(group), path(std::vector<int32_t>(pairs, 0));
  Device<int32_t> tasks(std::vector<int32_t>{0, cold, 64, 1, cold + 64, 11});
  std::vector<_Float16> data(pairs * hidden);
  for (auto &v : data)
    v = (int(rng() % 2049) - 1024) / 1024.f;
  std::fill_n(data.begin() + cold * hidden, hidden, 0);
  Device<_Float16> x(data), xr(data.size()), xu(data.size()), h(pairs * width);
  Device<float> gate(pairs * width), up(pairs * width);
  Device<float> ref(data.size()), out(data.size());
  check(hipMemset(ref.p, 0x67, data.size() * sizeof(float)));
  check(hipMemset(out.p, 0x67, data.size() * sizeof(float)));
  check(launch_exl3_pf_moe_stage_gu(experts.p, grp.p, path.p, hdr.p, -1,
      tasks.p, nullptr, nullptr, nullptr, pairs, 2, width, hidden,
      x.p, xr.p, xu.p, gate.p, up.p, nullptr));
  launch_exl3_moe_swiglu_rng(gate.p, up.p, hdr.p, -1, width, pairs, nullptr);
  launch_exl3_moe_f32_to_fp16_rng(gate.p, h.p, hdr.p, -1, width, pairs, nullptr);
  check(launch_exl3_pf_moe_stage(experts.p, grp.p, path.p, hdr.p, -1,
      tasks.p, nullptr, nullptr, nullptr, nullptr, pairs, 2, 2, hidden, width,
      h.p, xr.p, ref.p, nullptr));
  check(hipMemset(xr.p, 0xff, data.size() * sizeof(_Float16)));
  check(launch_exl3_pf_moe_fp8_hot(experts.p, grp.p, path.p, hdr.p, tasks.p,
      pairs, x.p, xr.p, xu.p, gate.p, up.p, out.p, nullptr, uniform_rate));
  std::vector<float> a(data.size()), b(data.size());
  check(hipMemcpy(a.data(), ref.p, a.size() * sizeof(float), hipMemcpyDeviceToHost));
  check(hipMemcpy(b.data(), out.p, b.size() * sizeof(float), hipMemcpyDeviceToHost));
  return !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) &&
         std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); });
}


// Exercise consecutive 1024-column chunks, a short last chunk, and both
// the two-lane and runtime-rate decoders. The unsplit multi-row projection
// retains the original four groups of eight waves.
bool single_projection_exact() {
  constexpr int n = 256, k = 2304, m = 3;
  std::mt19937 rng(724);
  std::vector<_Float16> x(m * k), u(k), v(n);
  for (auto *vec : {&x, &u, &v})
    for (auto &f : *vec)
      f = (int(rng() % 2049) - 1024) / 1024.f;
  Device<_Float16> dx(x);
  Device<float> ref(m * n), out(m * n);
  for (int rate : {4, 5, 10, 12}) {
    std::vector<uint16_t> words(size_t(n) * k / 32 * rate), repacked;
    for (auto &w : words)
      w = rng();
    Exl3Matrix host{words.data(), u.data(), v.data(), n, k, uint8_t(rate / 2),
                    bool(rate % 2), Exl3Codebook::MUL1, words.size() * 2};
    std::string error;
    if (!exl3_wave32_repack(host, Exl3RepackLayout::Gfx1201Gemv, repacked, error))
      return false;
    Projection source(host);
    Device<uint16_t> packed(repacked);
    auto permuted = source.matrix;
    permuted.trellis = packed.p;
    check(launch_exl3_gemv_f16_rows(source.matrix, dx.p, ref.p, m, nullptr));
    check(launch_exl3_wave32_repack_probe(permuted, dx.p, out.p, m, nullptr));
    std::vector<float> a(m * n), b(m * n);
    check(hipMemcpy(a.data(), ref.p, a.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), out.p, b.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
      std::fprintf(stderr, "Unsplit single-row mismatch at bits_x2=%d\n", rate);
      return false;
    }
  }
  return true;
}

std::vector<float> reference(Exl3Matrix matrix, const std::vector<float> &x) {
  int n = matrix.rows, k = matrix.cols;
  auto dense = exl3_dequantize(matrix);
  std::vector<float> result(n);
  for (int i = 0; i < n; ++i) {
    double dot = 0;
    for (int j = 0; j < k; ++j)
      dot += double(dense[size_t(i) * k + j]) * x[j];
    result[i] = dot;
  }
  return result;
}

bool run_moe(const Exl3Expert *real = nullptr, bool mixed = false) {
  int hidden = real ? real->gate.cols : 2560;
  int ffn = real ? real->gate.rows : 640;
  int count = real ? 1 : 10;
  std::mt19937 rng(314);
  std::vector<_Float16> x(hidden);
  for (auto &v : x)
    v = (int(rng() % 2049) - 1024) / 1024.f;
  std::vector<float> xf(x.begin(), x.end()), ref(hidden), router(count);
  std::vector<std::unique_ptr<Projection>> weights;
  std::vector<Exl3Expert> experts;
  for (int e = 0; e < count; ++e) {
    auto add = [&](int n, const std::vector<float> &input, Exl3Matrix &matrix, int rate) {
      auto upload = [&](Exl3Matrix host) {
        auto &w = weights.emplace_back(std::make_unique<Projection>(host));
        matrix = w->matrix;
        return reference(host, input);
      };
      if (real)
        return upload(matrix);
      int k = input.size();
      std::vector<uint16_t> packed(size_t(n) * k * rate / 32);
      std::vector<_Float16> u(k), v(n);
      for (auto &a : packed)
        a = rng();
      for (auto &a : u)
        a = (rng() % 2 ? 1 : -1) * (0.75f + (rng() % 5) * 0.125f);
      for (auto &a : v)
        a = (rng() % 2 ? 1 : -1) * (0.75f + (rng() % 5) * 0.125f) /
            std::sqrt(float(k));
      Exl3Matrix host = {
          packed.data(), u.data(),           v.data(), n, k, uint8_t(rate / 2),
          bool(rate % 2),         Exl3Codebook::MUL1, packed.size() * 2};
      return upload(host);
    };
    auto &expert = experts.emplace_back();
    if (real)
      expert = *real;
    constexpr int mixed_rates[] = {6, 7, 8, 10, 12, 14, 16};
    auto g = add(ffn, xf, expert.gate, mixed ? mixed_rates[e % 7] : 4);
    auto u = add(ffn, xf, expert.up, mixed ? 8 : 4);
    for (int i = 0; i < ffn; ++i)
      g[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
    auto down = add(hidden, g, expert.down, mixed ? 10 : 4);
    router[e] = (e + 1) / 55.f;
    for (int i = 0; i < hidden; ++i)
      ref[i] += router[e] * down[i];
  }
  Device<Exl3Expert> de(experts);
  Device<_Float16> dx(x), scratch(count * ffn);
  Device<float> dy(hidden), dr(router);
  auto launch = [&] {
    check(launch_exl3_moe_gate_up_swiglu(de.p, count, ffn, dx.p, scratch.p));
    check(launch_exl3_moe_down_weighted(de.p, count, hidden, scratch.p, dr.p,
                                        dy.p));
  };
  auto launch1 = [&] {
    check(launch_exl3_moe_gate_up_swiglu(de.p, count, ffn, dx.p, scratch.p));
  };
  auto launch2 = [&] {
    check(launch_exl3_moe_down_weighted(de.p, count, hidden, scratch.p, dr.p,
                                        dy.p));
  };
  launch();
  std::vector<float> out(hidden);
  check(hipMemcpy(out.data(), dy.p, hidden * sizeof(float),
                  hipMemcpyDeviceToHost));
  // Exercise empty, single and multiple expert dispatches with the same grid capacity.
  Device<int> active(1);
  Device<_Float16> device_out(hidden);
  std::vector<float> legacy(hidden);
  std::vector<_Float16> dynamic(hidden);
  for (int live : {0, 1, 2, 7, count}) {
    if (live > count) continue;
    check(hipMemcpy(active.p, &live, sizeof(live), hipMemcpyHostToDevice));
    check(launch_exl3_m1_experts(de.p, dr.p, active.p, count, hidden, ffn,
                                dx.p, scratch.p, device_out.p, nullptr));
    check(hipMemcpy(dynamic.data(), device_out.p, hidden * sizeof(_Float16),
                    hipMemcpyDeviceToHost));
    if (live) {
      check(launch_exl3_moe_gate_up_swiglu(de.p, live, ffn, dx.p, scratch.p));
      check(launch_exl3_moe_down_weighted(de.p, live, hidden, scratch.p, dr.p, dy.p));
      check(hipMemcpy(legacy.data(), dy.p, hidden * sizeof(float), hipMemcpyDeviceToHost));
    }
    for (int i = 0; i < hidden; ++i) {
      const _Float16 expected = live ? legacy[i] : 0.f;
      if (std::memcmp(&dynamic[i], &expected, sizeof(expected)) != 0) {
        fprintf(stderr, "M=1 fixed-grid MoE differs at count %d, element %d\n", live, i);
        return false;
      }
    }
  }
  double dot = 0, xx = 0, yy = 0;
  float error = 0;
  for (int i = 0; i < hidden; ++i) {
    if (!std::isfinite(out[i]))
      return false;
    dot += double(out[i]) * ref[i];
    xx += double(out[i]) * out[i];
    yy += double(ref[i]) * ref[i];
    error = std::max(error, std::abs(out[i] - ref[i]));
  }
  hipEvent_t start, stop;
  check(hipEventCreate(&start));
  check(hipEventCreate(&stop));
  check(hipEventRecord(start));
  for (int i = 0; i < 25; ++i)
    launch();
  check(hipEventRecord(stop));
  check(hipEventSynchronize(stop));
  float ms;
  check(hipEventElapsedTime(&ms, start, stop));
  auto time_stage = [&](auto fn) {
    hipEventRecord(start);
    for (int i = 0; i < 25; ++i)
      fn();
    hipEventRecord(stop);
    check(hipEventSynchronize(stop));
    float s;
    check(hipEventElapsedTime(&s, start, stop));
    return s * 1000 / 25;
  };
  double cosine = dot / std::sqrt(xx * yy);
  printf("MoE experts=%d H=%d FFN=%d bpw=%.1f M=1 us=%.2f max_abs=%.8g "
         "cosine=%.10f stage1=%.2f stage2=%.2f\n",
         count, hidden, ffn, experts.front().gate.bits_x2() / 2.,
         ms * 1000 / 25, error, cosine, time_stage(launch1),
         time_stage(launch2));
  check(hipEventDestroy(start));
  check(hipEventDestroy(stop));
  return cosine > 0.9999 && (real || error < 0.0005f) && ms > 0;
}
// Grouped MoE (Expert Union Grouping): T tokens x k_used picks bucketed by
// (expert, token's expert count), each <=8-row group sharing one trellis
// decode. Must reproduce the per-token launches BITWISE — verified here by
// exact float comparison against per-token calls.
bool run_moe_grouped(int forced_rows = 0, bool mixed = false,
                     int uniform_gu_rate = 0, int uniform_down_rate = 0,
                     bool device_counts = false) {
  const int hidden = 2560, ffn = 640, n_exp = 24, k_used = 10, random_rows = 12;
  // One dedicated expert per size/rate, in addition to the mixed routes.
  const int sizes[] = {1, 2, 4, 8, 16, 32};
  const int T = forced_rows ? forced_rows : random_rows + 2 * (1 + 2 + 4 + 8 + 16 + 32);
  std::mt19937 rng(4242);
  std::vector<std::unique_ptr<Projection>> weights;
  std::vector<Exl3Expert> experts(n_exp);
  for (int e = 0; e < n_exp; ++e) {
    auto build = [&](int n, int k, Exl3Matrix &m, int rate) {
      std::vector<uint16_t> packed(size_t(n) * k * rate / 32);
      std::vector<_Float16> u(k), v(n);
      for (auto &a : packed)
        a = rng();
      for (auto &a : u)
        a = (rng() % 2 ? 1 : -1) * (0.75f + (rng() % 5) * 0.125f);
      for (auto &a : v)
        a = (rng() % 2 ? 1 : -1) * (0.75f + (rng() % 5) * 0.125f) /
            std::sqrt(float(k));
      Exl3Matrix host = {packed.data(), u.data(),           v.data(), n, k, uint8_t(rate / 2),
                         bool(rate % 2),   Exl3Codebook::MUL1, packed.size() * 2};
      auto &w = weights.emplace_back(std::make_unique<Projection>(host));
      m = w->matrix;
    };
    const int rate = 4 + (e & 1);
    const int gu_rate = uniform_gu_rate ? uniform_gu_rate : (mixed ? 6 + e % 3 : rate);
    build(ffn, hidden, experts[e].gate, gu_rate);
    build(ffn, hidden, experts[e].up, uniform_gu_rate ? uniform_gu_rate : (mixed ? 8 : rate));
    build(hidden, ffn, experts[e].down, uniform_down_rate ? uniform_down_rate : (mixed ? 10 : rate));
  }
  // Random hot/cold split so tokens get varying expert counts (split classes).
  std::vector<int> hot_slot(n_exp, -1);
  int nh = 0;
  for (int e = 0; e < n_exp; ++e)
    if (rng() % 5 < 3)
      hot_slot[e] = nh++;
  if (!nh)
    hot_slot[0] = nh++;
  for (int e = 12; e < n_exp; ++e) hot_slot[e] = nh++;
  // Routing: each token picks k_used distinct experts in router order.
  std::vector<int32_t> rids(T * k_used);
  std::vector<float> rw(T * k_used);
  for (int t = 0; t < T; ++t) {
    std::vector<int> perm(12);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < k_used; ++j) {
      rids[t * k_used + j] = perm[j];
      rw[t * k_used + j] = 1.f / (j + 2);
    }
  }
  if (forced_rows == 2 && device_counts) {
    // The device grid spans all slots. One pair needs zero-padded down
    // splits, the other row has ten picks and uses the same first expert.
    std::fill_n(rids.begin(), k_used, -1);
    rids[0] = 12;
    std::iota(rids.begin() + k_used, rids.end(), 12);
  } else if (forced_rows && !device_counts) {
    std::fill(rids.begin(), rids.end(), -1);
    for (int t = 0; t < T; ++t) {
      rids[t * k_used] = 12;
      rids[t * k_used + 1] = 13;
    }
  } else if (!forced_rows) {
    // Force coverage of extreme split classes: token 0 has no hot picks
    // (khot=0), token 1 exactly one (splits=16/8 with zero-filled slots).
    for (int j = 0; j < k_used; ++j)
      rids[j] = -1;
    for (int j = 1; j < k_used; ++j)
      rids[k_used + j] = -1;
    rids[k_used] = -1;
    for (int e = 0; e < n_exp; ++e)
      if (hot_slot[e] >= 0) {
        rids[k_used] = e;
        break;
      }
    int row = random_rows, eid = 12;
    for (int m : sizes) {
      for (int rate = 0; rate < 2; ++rate, ++eid) {
        for (int i = 0; i < m; ++i, ++row) {
          auto first = rids.begin() + row * k_used;
          std::fill_n(first, k_used, -1);
          *first = eid;
        }
      }
    }
  }
  std::vector<_Float16> x(T * hidden);
  for (auto &v : x)
    v = (int(rng() % 2049) - 1024) / 1024.f;
  // Per-token reference: same launches decode/verify use per token.
  std::vector<int> khot(T);
  std::vector<std::vector<Exl3Expert>> tok_exp(T);
  std::vector<std::vector<float>> tok_w(T);
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < k_used; ++j) {
      int e = rids[t * k_used + j];
      if (e >= 0 && hot_slot[e] >= 0) {
        tok_exp[t].push_back(experts[e]);
        tok_w[t].push_back(rw[t * k_used + j]);
        ++khot[t];
      }
    }
  const size_t max_pairs = size_t(T) * k_used;
  Device<Exl3Expert> dte(max_pairs);
  Device<float> dtw(max_pairs);
  Device<_Float16> dx(x), dscr(max_pairs * ffn);
  Device<float> dy_ref(size_t(T) * hidden), dy_out(size_t(T) * hidden);
  check(hipMemset(dy_ref.p, 0xCC, size_t(T) * hidden * sizeof(float)));
  check(hipMemset(dy_out.p, 0x33, size_t(T) * hidden * sizeof(float)));
  for (int t = 0; t < T; ++t) {
    if (!khot[t])
      continue;
    check(hipMemcpy(dte.p, tok_exp[t].data(), khot[t] * sizeof(Exl3Expert),
                    hipMemcpyHostToDevice));
    check(hipMemcpy(dtw.p, tok_w[t].data(), khot[t] * sizeof(float),
                    hipMemcpyHostToDevice));
    check(launch_exl3_moe_gate_up_swiglu(dte.p, khot[t], ffn, dx.p + size_t(t) * hidden, dscr.p));
    check(launch_exl3_moe_down_weighted(dte.p, khot[t], hidden, dscr.p, dtw.p,
                                        dy_ref.p + size_t(t) * hidden));
  }
  // Grouped emit — identical bucketing to verify_tokens_batch_exl3.
  auto moe_pick = [](int blocks, int cols, int target) {
    if (blocks >= target || cols < 256)
      return 1;
    int splits = (target + blocks - 1) / blocks;
    int bound = cols / 256;
    if (splits > bound)
      splits = bound;
    return splits > 32 ? 32 : splits;
  };
  std::vector<int32_t> b_head(size_t(n_exp) * 32, -1), b_active, b_next, b_tok,
      b_jdx;
  int n_p = 0;
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < k_used; ++j) {
      const int eid = rids[t * k_used + j];
      if (eid < 0 || hot_slot[eid] < 0)
        continue;
      const int key = (eid << 5) | 16 | khot[t];
      if (b_head[key] < 0)
        b_active.push_back(key);
      b_tok.push_back(t);
      b_jdx.push_back(j);
      b_next.push_back(b_head[key]);
      b_head[key] = n_p++;
    }
  std::vector<Exl3Expert> ge(max_pairs);
  std::vector<int32_t> goff(1, 0), gtok(max_pairs), ggrp(max_pairs),
      gsgu(max_pairs), gsdn(max_pairs), tpair(T * k_used, -1);
  int G = 0, P = 0, smax_gu = 0, smax_dn = 0;
  for (int key : b_active) {
    int idx = b_head[key];
    const int eid = key >> 5;
    const int cnt = key & 15;
    const int sgu = moe_pick((ffn / 128) * cnt * 2, 4096, 640);
    const int sdn = moe_pick((hidden / 128) * cnt, 4096, 160);
    while (idx >= 0) {
      const int g = G++;
      ge[g] = experts[eid];
      gsgu[g] = sgu;
      gsdn[g] = sdn;
      for (int r = 0; r < 32 && idx >= 0; ++r) {
        gtok[P] = b_tok[idx];
        ggrp[P] = g;
        tpair[b_tok[idx] * k_used + b_jdx[idx]] = P++;
        idx = b_next[idx];
      }
      goff.push_back(P);
    }
    smax_gu = std::max(smax_gu, sgu);
    smax_dn = std::max(smax_dn, sdn);
  }
  Device<Exl3Expert> dge(ge);
  Device<int32_t> dgoff(goff), dgtok(gtok), dggrp(ggrp), dgsgu(gsgu),
      dgsdn(gsdn), dtpair(tpair);
  Device<float> drw(rw);
  // Verify dispatch uses the full launch capacity and counts produced
  // on device. In particular the split stride is not the live pair count.
  Device<int32_t> counts(std::vector<int32_t>{G, P});
  const int32_t *live = device_counts ? counts.p : nullptr;
  const int groups = device_counts ? int(max_pairs) : G;
  const int pairs = device_counts ? int(max_pairs) : P;
  check(launch_exl3_moe_grouped_gate_up_swiglu(
      dge.p, dgoff.p, dgtok.p, dggrp.p, dgsgu.p, groups, pairs, smax_gu, ffn, dx.p,
      dscr.p, nullptr, T, false, live, live ? live + 1 : nullptr, uniform_gu_rate));
  check(launch_exl3_moe_grouped_down_weighted(
      dge.p, dgoff.p, dggrp.p, dgsdn.p, groups, pairs, smax_dn, hidden, dscr.p, dtpair.p,
      drw.p, T, k_used, dy_out.p, nullptr, false, live, uniform_down_rate));
  check(hipDeviceSynchronize());
  std::vector<float> ref(T * hidden), out(T * hidden);
  check(hipMemcpy(ref.data(), dy_ref.p, ref.size() * 4, hipMemcpyDeviceToHost));
  check(hipMemcpy(out.data(), dy_out.p, out.size() * 4, hipMemcpyDeviceToHost));
  if (device_counts) {
    Device<_Float16> dst(out.size());
    auto rounded = [&](float *fp32, _Float16 *fp16) {
      return launch_exl3_moe_grouped_down_weighted(
          dge.p, dgoff.p, dggrp.p, dgsdn.p, groups, pairs, smax_dn, hidden,
          dscr.p, dtpair.p, drw.p, T, k_used, fp32, nullptr, false, live,
          uniform_down_rate, false, fp16);
    };
    if (rounded(nullptr, nullptr) != hipErrorInvalidValue ||
        rounded(dy_out.p, dst.p) != hipErrorInvalidValue)
      return false;
    check(rounded(nullptr, dst.p));
    check(hipDeviceSynchronize());
    std::vector<_Float16> halves(out.size());
    check(hipMemcpy(halves.data(), dst.p, halves.size() * sizeof(_Float16),
                    hipMemcpyDeviceToHost));
    for (size_t i = 0; i < out.size(); ++i) {
      _Float16 expected = _Float16(out[i]);
      if (std::memcmp(&expected, &halves[i], sizeof(expected)))
        return false;
    }
  }
  int mismatches = 0, checked_rows = 0;
  float max_abs = 0;
  for (int t = 0; t < T; ++t) {
    if (!khot[t])
      continue;
    ++checked_rows;
    for (int i = 0; i < hidden; ++i) {
      float a = ref[size_t(t) * hidden + i], b = out[size_t(t) * hidden + i];
      if (!std::isfinite(b))
        return false;
      max_abs = std::max(max_abs, std::abs(a - b));
      if (std::memcmp(&a, &b, 4))
        ++mismatches;
    }
  }
  printf("Grouped MoE: groups=%d pairs=%d rows=%d max_abs=%.8g bitwise_diffs=%d "
         "(%s)\n",
         G, P, checked_rows, max_abs, mismatches,
         mismatches ? "FAIL" : "bitwise-identical");
  return mismatches == 0;
}
// Parse real safetensors headers when the quantized checkpoint is present.
bool run_checkpoint(const char *directory) {
  Exl3Checkpoint ckpt;
  std::string error;
  if (!ckpt.open(directory, error)) {
    fprintf(stderr, "open %s: %s\n", directory, error.c_str());
    return false;
  }
  bool ok = true;
  for (auto prefix : {"model.language_model.layers.0.linear_attn.in_proj_qkv",
                      "model.language_model.layers.0.linear_attn.in_proj_z",
                      "model.language_model.layers.0.linear_attn.out_proj",
                      "model.language_model.layers.0.mlp.experts.0.gate_proj",
                      "model.language_model.layers.0.mlp.experts.0.up_proj",
                      "model.language_model.layers.0.mlp.experts.0.down_proj",
                      "model.language_model.layers.4.mlp.experts.0.gate_proj",
                      "model.language_model.layers.3.self_attn.q_proj",
                      "model.language_model.layers.3.self_attn.indexer."
                      "index_qk_proj",
                      "model.language_model.layers.0.mlp.shared_expert."
                      "gate_proj",
                      "lm_head", "mtp.fc_embedding", "mtp.fc_hidden"}) {
    Exl3Matrix w;
    if (!ckpt.matrix(prefix, w, error)) {
      fprintf(stderr, "matrix %s: %s\n", prefix, error.c_str());
      ok = false;
      continue;
    }
    printf("ckpt %-72s N=%d K=%d bits_x2=%d cb=%d bytes=%zu\n", prefix, w.rows,
           w.cols, w.bits_x2(), int(w.cb), w.trellis_bytes);
    ok &= w.valid() && w.cb == Exl3Codebook::MUL1;
  }
  auto load = [&](const std::string &name, int rate, Exl3Matrix &w) {
    if (!ckpt.matrix(name, w, error) || w.bits_x2() != rate ||
        w.cb != Exl3Codebook::MUL1) {
      fprintf(stderr, "unexpected checkpoint matrix %s: %s\n", name.c_str(),
              error.c_str());
      return false;
    }
    return true;
  };
  Exl3Matrix shared;
  if (!load("model.language_model.layers.0.mlp.shared_expert.gate_proj", 12,
            shared))
    return false;
  std::mt19937 rng(366);
  printf("Checkpoint shared_expert.gate_proj\n");
  ok &= run_matrix(shared, rng, true, {1, 16}, false, true);
  for (int layer : {0, 4}) {
    Exl3Expert expert;
    auto prefix = "model.language_model.layers." + std::to_string(layer) +
                  ".mlp.experts.0.";
    int rate = layer ? 4 : 5;
    if (!load(prefix + "gate_proj", rate, expert.gate) ||
        !load(prefix + "up_proj", rate, expert.up) ||
        !load(prefix + "down_proj", rate, expert.down) ||
        expert.gate.rows != expert.up.rows ||
        expert.gate.cols != expert.up.cols ||
        expert.down.rows != expert.gate.cols ||
        expert.down.cols != expert.gate.rows)
      return false;
    printf("Checkpoint layer %d expert 0\n", layer);
    ok &= run_moe(&expert);
  }
  return ok;
}

bool same_matrix(const Exl3Matrix &a, const Exl3Matrix &b) {
  return a.trellis == b.trellis && a.suh == b.suh && a.svh == b.svh &&
         a.rows == b.rows && a.cols == b.cols && a.bits == b.bits &&
         a.half_k == b.half_k && a.cb == b.cb &&
         a.trellis_bytes == b.trellis_bytes;
}

bool same_expert(const Exl3Expert &a, const Exl3Expert &b) {
  return same_matrix(a.gate, b.gate) && same_matrix(a.up, b.up) &&
         same_matrix(a.down, b.down);
}

bool tree_group_build_exact() {
  constexpr int n_exp = 512, max_rows = 16, max_pairs_cap = max_rows * 10;
  std::vector<Exl3Expert> host_experts(n_exp);
  for (int e = 0; e < n_exp; ++e) {
    for (Exl3Matrix *m : {&host_experts[e].gate, &host_experts[e].up,
                          &host_experts[e].down}) {
      m->trellis = reinterpret_cast<const void *>(uintptr_t(0x10000 + e * 256));
      m->suh = reinterpret_cast<const void *>(uintptr_t(0x20000 + e * 256));
      m->svh = reinterpret_cast<const void *>(uintptr_t(0x30000 + e * 256));
      m->rows = 64 + e;
      m->cols = 128 + e;
      m->bits = uint8_t(2 + e % 6);
      m->half_k = (e & 1) != 0;
      m->cb = Exl3Codebook::MUL1;
      m->trellis_bytes = size_t(1024 + e);
    }
    host_experts[e].up.rows += 1;
    host_experts[e].down.rows += 2;
  }
  Device<Exl3Expert> experts(host_experts);
  std::vector<int32_t> hot_host(n_exp, -1);
  for (int e = 0; e < n_exp; ++e)
    if ((e * 7) % 5 < 2) hot_host[e] = e % 17;
  Device<int32_t> hot_slot(hot_host);
  Exl3TreeMoeSplits splits{};
  for (int c = 0; c < kExl3TreeMoeMaxK; ++c) {
    splits.split_class[c] = (c * 3 + 1) & 15;
    splits.gu[c] = 100 + c * 7;
    splits.down[c] = 300 + c * 11;
  }

  Device<int32_t> ref_hot_off(max_pairs_cap + 1), ref_cold_off(max_pairs_cap + 1),
      fus_hot_off(max_pairs_cap + 1), fus_cold_off(max_pairs_cap + 1);
  Device<int32_t> ref_hot_tok(max_pairs_cap), ref_cold_tok(max_pairs_cap),
      fus_hot_tok(max_pairs_cap), fus_cold_tok(max_pairs_cap);
  Device<int32_t> ref_hot_grp(max_pairs_cap), ref_cold_grp(max_pairs_cap),
      fus_hot_grp(max_pairs_cap), fus_cold_grp(max_pairs_cap);
  Device<int32_t> ref_hot_sgu(max_pairs_cap), ref_cold_sgu(max_pairs_cap),
      fus_hot_sgu(max_pairs_cap), fus_cold_sgu(max_pairs_cap);
  Device<int32_t> ref_hot_sdn(max_pairs_cap), ref_cold_sdn(max_pairs_cap),
      fus_hot_sdn(max_pairs_cap), fus_cold_sdn(max_pairs_cap);
  Device<int32_t> ref_hot_tpair(max_pairs_cap), ref_cold_tpair(max_pairs_cap),
      fus_hot_tpair(max_pairs_cap), fus_cold_tpair(max_pairs_cap);
  Device<int32_t> ref_flags(max_rows), fus_flags(max_rows), ref_counts_d(8), fus_counts_d(8);
  Device<Exl3Expert> ref_hot_e(max_pairs_cap), ref_cold_e(max_pairs_cap),
      fus_hot_e(max_pairs_cap), fus_cold_e(max_pairs_cap);
  Device<int32_t> scratch(n_exp * 32 + 7 * max_pairs_cap);
  int32_t *ref_counts_h = nullptr, *fus_counts_h = nullptr;
  int32_t *ref_counts_p = nullptr, *fus_counts_p = nullptr;
  check(hipHostMalloc(&ref_counts_h, 8 * sizeof(int32_t), hipHostMallocMapped));
  check(hipHostMalloc(&fus_counts_h, 8 * sizeof(int32_t), hipHostMallocMapped));
  check(hipHostGetDevicePointer(reinterpret_cast<void **>(&ref_counts_p), ref_counts_h, 0));
  check(hipHostGetDevicePointer(reinterpret_cast<void **>(&fus_counts_p), fus_counts_h, 0));

  auto clear_outputs = [&] {
    const int32_t byte = 0xa5;
    for (int32_t *p : {ref_hot_off.p, ref_cold_off.p, fus_hot_off.p, fus_cold_off.p})
      check(hipMemset(p, byte, (max_pairs_cap + 1) * sizeof(int32_t)));
    for (int32_t *p : {ref_hot_tok.p, ref_cold_tok.p, fus_hot_tok.p, fus_cold_tok.p,
                       ref_hot_grp.p, ref_cold_grp.p, fus_hot_grp.p, fus_cold_grp.p,
                       ref_hot_sgu.p, ref_cold_sgu.p, fus_hot_sgu.p, fus_cold_sgu.p,
                       ref_hot_sdn.p, ref_cold_sdn.p, fus_hot_sdn.p, fus_cold_sdn.p,
                       ref_hot_tpair.p, ref_cold_tpair.p, fus_hot_tpair.p, fus_cold_tpair.p})
      check(hipMemset(p, byte, max_pairs_cap * sizeof(int32_t)));
    for (int32_t *p : {ref_flags.p, fus_flags.p})
      check(hipMemset(p, byte, max_rows * sizeof(int32_t)));
    for (int32_t *p : {ref_counts_d.p, fus_counts_d.p})
      check(hipMemset(p, byte, 8 * sizeof(int32_t)));
    for (Exl3Expert *p : {ref_hot_e.p, ref_cold_e.p, fus_hot_e.p, fus_cold_e.p})
      check(hipMemset(p, byte, max_pairs_cap * sizeof(Exl3Expert)));
    std::memset(ref_counts_h, byte, 8 * sizeof(int32_t));
    std::memset(fus_counts_h, byte, 8 * sizeof(int32_t));
  };

  auto ints_equal = [&](const int32_t *a, const int32_t *b, int n,
                        const char *name, const char *label) {
    std::vector<int32_t> ha(n), hb(n);
    check(hipMemcpy(ha.data(), a, n * sizeof(int32_t), hipMemcpyDeviceToHost));
    check(hipMemcpy(hb.data(), b, n * sizeof(int32_t), hipMemcpyDeviceToHost));
    if (!std::memcmp(ha.data(), hb.data(), n * sizeof(int32_t))) return true;
    int at = 0;
    while (at < n && ha[at] == hb[at]) ++at;
    fprintf(stderr, "tree group build mismatch %s[%d]: ref=%d fused=%d (%s)\n",
            name, at, ha[at], hb[at], label);
    return false;
  };
  auto experts_equal = [&](const Exl3Expert *a, const Exl3Expert *b, int n,
                           const char *name, const char *label) {
    std::vector<Exl3Expert> ha(n), hb(n);
    check(hipMemcpy(ha.data(), a, n * sizeof(Exl3Expert), hipMemcpyDeviceToHost));
    check(hipMemcpy(hb.data(), b, n * sizeof(Exl3Expert), hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
      if (!same_expert(ha[i], hb[i])) {
        fprintf(stderr, "tree group build mismatch %s[%d] (%s)\n", name, i, label);
        return false;
      }
    return true;
  };

  bool ok = true;
  auto run_case = [&](int T, int k, const std::vector<int32_t> &rids,
                      const char *label) {
    const int np = T * k;
    int32_t *drids = nullptr;
    check(hipMalloc(&drids, np * sizeof(int32_t)));
    check(hipMemcpy(drids, rids.data(), np * sizeof(int32_t), hipMemcpyHostToDevice));
    clear_outputs();
    check(launch_exl3_tree_moe_group_build(
        drids, T, k, n_exp, hot_slot.p, experts.p, splits, np,
        ref_hot_e.p, ref_hot_off.p, ref_hot_tok.p, ref_hot_grp.p,
        ref_hot_sgu.p, ref_hot_sdn.p, ref_hot_tpair.p,
        ref_cold_e.p, ref_cold_off.p, ref_cold_tok.p, ref_cold_grp.p,
        ref_cold_sgu.p, ref_cold_sdn.p, ref_cold_tpair.p,
        ref_flags.p, ref_counts_d.p, ref_counts_p, scratch.p,
        n_exp * 32 + 7 * np, nullptr));
    check(launch_exl3_tree_moe_group_build_fused(
        drids, T, k, n_exp, hot_slot.p, experts.p, splits, np,
        fus_hot_e.p, fus_hot_off.p, fus_hot_tok.p, fus_hot_grp.p,
        fus_hot_sgu.p, fus_hot_sdn.p, fus_hot_tpair.p,
        fus_cold_e.p, fus_cold_off.p, fus_cold_tok.p, fus_cold_grp.p,
        fus_cold_sgu.p, fus_cold_sdn.p, fus_cold_tpair.p,
        fus_flags.p, fus_counts_d.p, fus_counts_p, nullptr));
    check(hipDeviceSynchronize());
    check(hipFree(drids));

    bool same = true;
    same &= ints_equal(ref_hot_off.p, fus_hot_off.p, np + 1, "hot_off", label);
    same &= ints_equal(ref_cold_off.p, fus_cold_off.p, np + 1, "cold_off", label);
    same &= ints_equal(ref_hot_tok.p, fus_hot_tok.p, np, "hot_tok", label);
    same &= ints_equal(ref_cold_tok.p, fus_cold_tok.p, np, "cold_tok", label);
    same &= ints_equal(ref_hot_grp.p, fus_hot_grp.p, np, "hot_grp", label);
    same &= ints_equal(ref_cold_grp.p, fus_cold_grp.p, np, "cold_grp", label);
    same &= ints_equal(ref_hot_sgu.p, fus_hot_sgu.p, np, "hot_sgu", label);
    same &= ints_equal(ref_cold_sgu.p, fus_cold_sgu.p, np, "cold_sgu", label);
    same &= ints_equal(ref_hot_sdn.p, fus_hot_sdn.p, np, "hot_sdn", label);
    same &= ints_equal(ref_cold_sdn.p, fus_cold_sdn.p, np, "cold_sdn", label);
    same &= ints_equal(ref_hot_tpair.p, fus_hot_tpair.p, np, "hot_tpair", label);
    same &= ints_equal(ref_cold_tpair.p, fus_cold_tpair.p, np, "cold_tpair", label);
    same &= ints_equal(ref_flags.p, fus_flags.p, T, "flags", label);
    same &= ints_equal(ref_counts_d.p, fus_counts_d.p, 8, "counts_device", label);
    same &= experts_equal(ref_hot_e.p, fus_hot_e.p, np, "hot_e", label);
    same &= experts_equal(ref_cold_e.p, fus_cold_e.p, np, "cold_e", label);
    if (std::memcmp(ref_counts_h, fus_counts_h, 8 * sizeof(int32_t))) {
      fprintf(stderr, "tree group build mismatch counts_pinned (%s)\n", label);
      same = false;
    }
    if (!same)
      fprintf(stderr, "case T=%d k=%d\n", T, k);
    ok &= same;
  };

  std::vector<int32_t> all_invalid(80, -1), all_same(80, 3), mixed(80);
  for (int i = 0; i < 80; ++i)
    mixed[i] = i % 11 == 0 ? -1 : (i * 17 + i / 3) % n_exp;
  run_case(8, 10, all_invalid, "all invalid");
  run_case(8, 10, all_same, "all same expert");
  run_case(8, 10, mixed, "deterministic mixed");
  // More than 32 hits of one key span multiple groups. The two cold
  // experts below also share the low eight bits used for candidate lookup.
  std::vector<int32_t> collisions(max_pairs_cap);
  for (int i = 0; i < max_pairs_cap; ++i) collisions[i] = (i & 1) ? 1 : 257;
  run_case(max_rows, 10, collisions, "bucket collisions");
  run_case(max_rows, 10, std::vector<int32_t>(max_pairs_cap, 3), "full hot group");
  run_case(max_rows, 10, std::vector<int32_t>(max_pairs_cap, -1), "no active pairs");


  std::mt19937 gen(913);
  std::uniform_int_distribution<int> random_id(-2, n_exp + 2);
  for (int T : {1, 2, 3, 8, 9, 12, 15, 16})
    for (int k : {1, 2, 5, 10}) {
      std::vector<int32_t> rids(T * k);
      for (int &x : rids) x = random_id(gen);
      run_case(T, k, rids, "randomized");
    }

  check(hipHostFree(ref_counts_h));
  check(hipHostFree(fus_counts_h));
  if (ok) puts("Tree group build fused/reference exact PASS");
  return ok;
}
} // namespace

int main() {
  int count;
  check(hipGetDeviceCount(&count));
  bool found_primary = false, ok = true;
  const char *ckpt_env = std::getenv("UKA_EXL3_DIR");
  const char *home_env = std::getenv("HOME");
  const std::string ckpt_fallback = ckpt_env && ckpt_env[0]
      ? ckpt_env
      : home_env && home_env[0]
            ? std::string(home_env) + "/models/Qwen3.8-Flash-Next-exl3"
            : "models/Qwen3.8-Flash-Next-exl3";
  const char *ckpt_dir = ckpt_fallback.c_str();

  for (int d = 0; d < count; ++d) {
    hipDeviceProp_t props;
    check(hipGetDeviceProperties(&props, d));
    bool primary = !strncmp(props.gcnArchName, "gfx1201", 7);
    if (!primary && strncmp(props.gcnArchName, "gfx1151", 7))
      continue;
    check(hipSetDevice(d));
    printf("Device %d: %s (%s)\n", d, props.name, props.gcnArchName);
    if (!dense_verify_exact(primary)) {
      std::fprintf(stderr, "Dense verification projection failed\n");
      ok = false;
    }
    ok &= single_projection_exact();
    if (!std::getenv("UKA_EXL3_SYNTHETIC_ONLY") && !access(ckpt_dir, R_OK))
      ok &= run_checkpoint(ckpt_dir);
    for (int rate : {8, 12})
      ok &= run(256, 256, rate, Exl3Codebook::MUL1, true, {1, 2, 4, 8, 16, 17, 32, 64},
                true);
    for (int rate : {6, 7, 8, 10, 12, 14, 16})
      ok &= run(256, 256, rate, Exl3Codebook::MUL1, false, {1, 2, 4, 8, 16, 17, 32}, true, true);
    if (primary) {
      found_primary = true;
      if (!hot_fp8_chain_exact(0) || !hot_fp8_chain_exact(4) || !hot_fp8_chain_exact(5)) {
        std::fprintf(stderr, "FP8 expert activation mismatch\n");
        ok = false;
      }
      ok &= ordered_moe_combine_exact();
      if (!flash_prefill_exact()) {
        std::fprintf(stderr, "Flash-Next HC prefill mismatch\n");
        ok = false;
      }
      if (!flash_decode_exact()) {
        std::fprintf(stderr, "Flash-Next HC, router or expert partition mismatch\n");
        ok = false;
      }
      for (bool mixed : {false, true}) {
        if (!prefill_routes_exact(mixed)) {
          std::fprintf(stderr, "Prefill route mismatch (mixed=%d)\n", int(mixed));
          ok = false;
        }
      }
      ok &= tree_group_build_exact();
      for (int rate : {3, 4, 5, 6, 7, 8, 12})
        ok &= run(256, 384, rate, Exl3Codebook::MUL1, false, {65, 128, 129});
      // Enough full tiles to select 128-row shared prefill, with a tail row.
      for (int rate : {4, 5})
        ok &= run(2048, 128, rate, Exl3Codebook::MUL1, false, {129});
      for (auto cb : {Exl3Codebook::MCG, Exl3Codebook::ThreeInst})
        ok &= run(128, 128, 6, cb, false);
      for (int n : {2560, 640})
        for (int rate : {4, 6})
          ok &= run(n, 2560, rate, Exl3Codebook::MUL1, true);
      for (int rate : {3, 5, 7})
        ok &= run(640, 2560, rate, Exl3Codebook::MUL1, true, {1, 2, 4, 8, 16, 32});
    }
    // Exercise the partial WMMA tile as well as the 16-token tiled kernel.
    ok &= run(128, 256, 5, Exl3Codebook::MUL1, true, {1, 2, 4, 8, 16, 17, 32, 64}, true);
    ok &= run_moe();
    ok &= run_moe(nullptr, true);
    ok &= run_moe_grouped(0, true);
    for (int m : {1, 2, 4, 8, 0})
      ok &= run_moe_grouped(m);
    for (int rate : {4, 5})
      for (int m : {2, 3, 8, 16})
        ok &= run_moe_grouped(m, false, rate, rate, true);
    ok &= run_moe_grouped(0, false, 8, 8);
    ok &= run_moe_grouped(0, false, 6, 10);
  }
  if (!found_primary)
    fprintf(stderr, "gfx1201 device unavailable\n");
  puts(ok && found_primary ? "PASS" : "FAIL");
  return !(ok && found_primary);
}
