#include "gdp_prefill.hpp"
#include "hcp_kernels.hpp"
#include "kv_store.hpp"
#include "long_mqa.hpp"
#include "prefill.hpp"
#include <cstring>
// Exercise a batch straddling top-k. Ties must prefer earlier positions and
// the last key must never affect an earlier query.
void check_sparse() {
  constexpr int n = dsa::top + 2, M = 3;
  std::vector<Row8> rows(n);
  std::array<Query8, M> queries{};
  Vec x(128);
  for (int i = 0; i < n; i++) {
    x[0] = float(i % 19 - 9);
    rows[i].key.pack(x.data());
    for (int j = 0; j < 4; j++) {
      x[1] = float((i + j) % 127 - 63);
      rows[i].kv[j].pack(x.data());
    }
    x[1] = 0;
  }
  for (int m = 0; m < M; m++) {
    for (int h = 0; h < 4; h++) {
      x[0] = float(h + 1);
      queries[m].heads[h].pack(x.data());
      queries[m].mix[h] = (m == 2 ? -1.f : 1.f) * (h + 1);
    }
  }
  Buffer<Row8> cache(n);
  Buffer<Query8> q(M);
  Buffer<float> scores(n * M), kv(M * dsa::top * 512);
  Buffer<int> ids(M * dsa::top);
  cache.put(rows.data());
  q.put(queries.data());
  rank_keys<<<dim3((n + 3) / 4, M), 128>>>(q.p, cache.p, scores.p, n, dsa::top);
  HIP(hipGetLastError());
  dsa::choose<<<M, 256>>>(scores.p, dsa::top, ids.p, n);
  HIP(hipGetLastError());
  gather_kv<<<dim3(dsa::top, M), 512>>>(cache.p, ids.p, kv.p, dsa::top);
  HIP(hipGetLastError());
  auto values = scores.get(), blocks = kv.get();
  auto chosen = ids.get();
  Buffer<float> input(4096 * M), result(4096 * M), scalar(4096 * M);
  input.put(Vec(M * 4096, .125f).data());
  short_mqa<<<dim3(16, M), 256>>>(input.p, kv.p, dsa::top, result.p,
                                  dsa::top * 512);
  HIP(hipGetLastError());
  for (int m = 0; m < M; m++) {
    short_mqa<<<16, 256>>>(input.p + m * 4096, kv.p + m * dsa::top * 512,
                           dsa::top, scalar.p + m * 4096);
    HIP(hipGetLastError());
  }
  auto actual = result.get(), reference = scalar.get();
  for (int i = 0; i < 4096 * M; i++)
    require(std::bit_cast<unsigned>(actual[i]) ==
            std::bit_cast<unsigned>(reference[i]));
  for (int m = 0; m < M; m++) {
    Vec expected(dsa::top + m);
    for (int i = 0; i < dsa::top + m; i++) {
      expected[i] = float(std::max(0, i % 19 - 9) * (m == 2 ? -30 : 30));
      require(values[m * n + i] == expected[i]);
    }
    auto ref = dsa::select(expected);
    for (int i = 0; i < dsa::top; i++) {
      int at = m * dsa::top + i;
      require(chosen[at] == ref[i]);
      for (int j = 0; j < 512; j++) {
        auto &b = rows[ref[i]].kv[j / 128];
        float v = fp8(b.codes[j % 128]) * b.scale;
        require(std::bit_cast<unsigned>(v) ==
                std::bit_cast<unsigned>(blocks[at * 512 + j]));
      }
    }
  }
}

template <int M> void check_expert(ExpertBatch::Entry e) {
  e.slot = 0;
  Buffer<ExpertBatch::Entry> entries(1);
  entries.put(&e);
  Buffer<BF> x(M * L), mid(M * F), y(M * L);
  Buffer<float> tmp(M * F);
  std::vector<BF> data(M * L);
  for (int i = 0; i < M * L; i++)
    data[i] = bf(float(i % 31 - 15) / 32);
  x.put(data.data());
  for (int m = 0; m < M; m++) {
    routed<L, true><<<F / 16, 256>>>(e.w1, e.s1, x.p + m * L, tmp.p + m * F);
    activate<<<F / 256, 256>>>(tmp.p + m * F, mid.p + m * F);
    routed<F, false><<<L / 8, 256>>>(e.w2, e.s2, mid.p + m * F, y.p + m * L);
    HIP(hipGetLastError());
  }
  auto ref = tmp.get();
  auto expected = y.get();
  HIP(hipMemset(tmp.p, 0, M * F * sizeof(float)));
  HIP(hipMemset(y.p, 0, M * L * sizeof(BF)));
  expert_tiles<true, M><<<F / 16, 256>>>(entries.p, x.p, tmp.p);
  activate<<<M * F / 256, 256>>>(tmp.p, mid.p);
  expert_tiles<false, M><<<L / 8, 256>>>(entries.p, mid.p, y.p);
  HIP(hipGetLastError());
  auto actual = tmp.get();
  require(!std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)));
  require(y.get() == expected);
}

void check_gdp_chunk() {
  constexpr int M = 16, width = Conv4::width, stride = H * V * K;
  Buffer<float> projected(M * (width + H * (R + 1 + V))), history(3 * width);
  Buffer<Token> tokens(M);
  Buffer<GdpParams> params(1);
  GdpParams weights{};
  for (int i = 0; i < 4 * width; i++)
    weights.taps[i] = float(i % 11 - 5) / 16;
  for (int i = 0; i < H * V; i++)
    weights.gain[i] = float(1 + i % 5) / 8;
  params.put(&weights);
  Vec p(projected.n);
  for (size_t i = 0; i < p.size(); i++)
    p[i] = float(int(i % 103) - 51) / 64;
  projected.put(p.data());
  Conv4 conv;
  std::fill(conv.history.begin(), conv.history.end(), .25f);
  history.put(conv.history.data());
  prepare_gdp<M><<<dim3(H * (1 + 2 * R), M), K>>>(projected.p, history.p,
                                                  params.p, tokens.p);
  save_gdp_history<M><<<dim3(width / 256, 3), 256>>>(projected.p, history.p);
  HIP(hipGetLastError());
  auto ts = tokens.get();
  for (int m = 0; m < M; m++) {
    Vec row;
    for (int n : {D, R * D, R * H * V}) {
      auto src = p.data() + M * row.size() + m * n;
      row.insert(row.end(), src, src + n);
    }
    auto mixed = conv.step(row, weights.taps);
    Token t{};
    std::copy_n(mixed.data(), D, t.q);
    for (int h = 0; h < H; h++)
      for (int r = 0; r < R; r++) {
        int src = h * R + r, dst = r * H + h;
        std::copy_n(mixed.data() + D + src * K, K, t.k + dst * K);
        std::copy_n(mixed.data() + D * (1 + R) + src * V, V, t.v + dst * V);
        t.beta[dst] = p[M * width + m * H * R + src];
      }
    std::copy_n(p.data() + M * (width + H * R) + m * H, H, t.decay);
    std::copy_n(p.data() + M * (width + H * R + H) + m * H * V, H * V, t.gate);
    t.prepare(weights.log_a, weights.bias);
    auto close = [](auto &x, auto &y) {
      for (size_t i = 0; i < std::size(x); i++)
        require(std::abs(x[i] - y[i]) < 2e-6f);
    };
    auto &got = ts[m];
    close(t.q, got.q);
    close(t.k, got.k);
    close(t.v, got.v);
    close(t.beta, got.beta);
    close(t.decay, got.decay);
    close(t.gate, got.gate);
    std::copy_n(weights.gain, H * V, got.gain);
  }
  require(history.get() == conv.history);
  tokens.put(ts.data());
  Buffer<float> state(stride), out(M * H * V);
  Vec initial(stride, .125f);
  state.put(initial.data());
  for (int i = 0; i < M; i++)
    recurrent<<<H, 1024>>>(tokens.p + i, state.p, state.p, out.p + i * H * V);
  HIP(hipGetLastError());
  auto expected = state.get(), reference = out.get();
  state.put(initial.data());
  HIP(hipMemset(out.p, 0, M * H * V * sizeof(float)));
  gdp_chunk<M><<<H * V / 8, 128>>>(tokens.p, state.p, out.p);
  gdp_norm<M><<<M * H, V>>>(out.p, params.p);
  HIP(hipGetLastError());
  require(!std::memcmp(expected.data(), state.get().data(),
                       stride * sizeof(float)));
  require(!std::memcmp(reference.data(), out.get().data(),
                       M * H * V * sizeof(float)));
}

// Small dyadic inputs keep every partial sum exact, so lane or stride
// mistakes cannot hide behind the model-level approximation tolerance.
void check_wmma() {
  constexpr int n = 32, k = 384;
  Buffer<BF> w(n * k);
  Buffer<byte> mx(n * k);
  Buffer<float> scale(n * k / 32), x(16 * k), y(16 * n);
  Vec a(x.n), s(scale.n);
  std::vector<BF> b(w.n);
  for (size_t i = 0; i < a.size(); i++)
    a[i] = float(int(i % 17) - 8) / 8;
  for (size_t i = 0; i < b.size(); i++)
    b[i] = bf(float(int(i % 13) - 6) / 8);
  for (size_t i = 0; i < s.size(); i++)
    s[i] = i % 3 ? .25f : .5f;
  w.put(b.data());
  x.put(a.data());
  scale.put(s.data());
  pack8<<<n * k / 256, 256>>>(w.p, scale.p, mx.p);
  HIP(hipGetLastError());
  for (bool quantized : {true, false}) {
    HIP(hipMemset(y.p, 0, y.n * sizeof(float)));
    if (quantized)
      prefill_wmma<true><<<n / 16, 256>>>(mx.p, scale.p, x.p, y.p, k);
    else
      prefill_wmma<false><<<n / 16, 256>>>((byte *)w.p, nullptr, x.p, y.p, k);
    HIP(hipGetLastError());
    auto result = y.get();
    for (int m = 0; m < 16; ++m)
      for (int j = 0; j < n; ++j) {
        float sum = 0;
        for (int i = 0; i < k; ++i)
          sum += a[m * k + i] * expand(b[j * k + i]);
        require(result[m * n + j] == sum);
      }
  }
}

void check_bulk() {
  constexpr int m = Device::large, k = 384, n = 64;
  Buffer<BF> w(n * k);
  Buffer<byte> mx(n * k);
  Buffer<float> scales(n * k / 32), x(m * k), y(m * n), ref(m * n);
  std::mt19937 rng(97);
  std::vector<BF> weights(w.n);
  Vec a(x.n), s(scales.n);
  for (auto &v : weights)
    v = bf(float(int(rng() % 201) - 100) / 64);
  for (auto &v : s)
    v = std::ldexp(1.f, -int(rng() % 9));
  for (auto &v : a)
    v = float(int(rng() % 65536) - 32768) / 2048;
  w.put(weights.data());
  scales.put(s.data());
  x.put(a.data());
  pack8<<<n * k / 256, 256>>>(w.p, scales.p, mx.p);
  HIP(hipGetLastError());
  for (int mode = 0; mode < 3; ++mode) {
    if (mode == 0)
      bulk_projection<false>
          <<<dim3(n / 32, m / 8), 256>>>((byte *)w.p, nullptr, x.p, y.p, k);
    else if (mode == 1)
      bulk_projection<true>
          <<<dim3(n / 32, m / 8), 256>>>(mx.p, scales.p, x.p, y.p, k);
    else
      bulk_mx<<<dim3(n / 32, m / 32), 256>>>(mx.p, scales.p, x.p, y.p, k);
    HIP(hipGetLastError());
    for (int j = 0; j < m; j += mode == 2 ? 16 : 8) {
      if (mode == 0)
        matvec<false, 8><<<n / 8, 256>>>((byte *)w.p, nullptr, x.p + j * k,
                                         ref.p + j * n, k);
      else if (mode == 1)
        matvec<true, 8>
            <<<n / 8, 256>>>(mx.p, scales.p, x.p + j * k, ref.p + j * n, k);
      else
        prefill_wmma<true>
            <<<n / 16, 256>>>(mx.p, scales.p, x.p + j * k, ref.p + j * n, k);
      HIP(hipGetLastError());
    }
    require(
        !std::memcmp(y.get().data(), ref.get().data(), y.n * sizeof(float)));
  }
  auto cuts = ActivationCuts::make();
  Buffer<ActivationCuts> table(1);
  table.put(&cuts);
  Buffer<float> hidden(a.size());
  quantize_hidden<<<a.size() / 256, 256>>>(x.p, hidden.p, table.p);
  HIP(hipGetLastError());
  for (auto &v : a)
    v = activation(v);
  quantize(a);
  require(
      !std::memcmp(hidden.get().data(), a.data(), a.size() * sizeof(float)));
}

// The screen is only allowed to be an acceleration: stage 2 has to reproduce
// the full head bit for bit, and the reported index has to match the plain
// GEMV's, including the first-maximum tie rule.
constexpr int headRows = 2048, headCols = 512, headCap = 64;
template <int M>
void check_head_m(const std::vector<BF> &weights, const Vec &xs, HeadNorm norm) {
  Buffer<BF> w(weights.size());
  Buffer<byte> packed(weights.size());
  Buffer<BF> scale(size_t(headRows) * (headCols / 32));
  Buffer<HeadRow> rowInfo(headRows);
  Buffer<float> xb(xs.size()), full(size_t(M) * headRows);
  Buffer<float> scores(size_t(M) * headRows + size_t(M) * headCap);
  Buffer<int> lower(M), list(headCap), count(1), best(M);
  w.put(weights.data());
  xb.put(xs.data());
  head_quantize<<<headRows / 8, 256>>>(w.p, packed.p, scale.p, rowInfo.p,
                                       headCols);
  HIP(hipGetLastError());
  head_screen<M><<<headRows / 8, 256>>>(packed.p, scale.p, xb.p, scores.p,
                                        headCols);
  HIP(hipGetLastError());
  head_reset<M><<<1, 32>>>(lower.p);
  head_lower<M><<<64, 256>>>(scores.p, rowInfo.p, headRows, norm, lower.p);
  HIP(hipMemset(count.p, 0, sizeof(int)));
  head_select<M><<<64, 256>>>(scores.p, rowInfo.p, headRows, norm, lower.p,
                              list.p, count.p, headCap);
  float *exact = scores.p + size_t(M) * headRows;
  head_exact<M><<<headCap / 8, 256>>>(w.p, list.p, count.p, xb.p, exact,
                                      headCols, headCap);
  head_best<M><<<M, 256>>>(exact, list.p, count.p, best.p, headCap);
  HIP(hipGetLastError());
  // Eight rows per block, as project_device launches it for this shape.
  matvec<false, M><<<headRows / 8, 256>>>((const byte *)w.p, nullptr, xb.p,
                                          full.p, headCols);
  HIP(hipGetLastError());
  auto picked = list.get();
  auto chosen = best.get();
  auto reference = full.get();
  auto stage2 = scores.get();
  int selected = std::min(count.get()[0], headCap);
  require(selected > 0 && count.get()[0] <= headCap);
  for (int m = 0; m < M; m++) {
    auto first = reference.begin() + size_t(m) * headRows;
    require(chosen[m] == int(std::max_element(first, first + headRows) - first));
    for (int k = 0; k < selected; k++)
      require(std::bit_cast<unsigned>(
                  stage2[size_t(M) * headRows + size_t(m) * headCap + k]) ==
              std::bit_cast<unsigned>(
                  reference[size_t(m) * headRows + picked[k]]));
  }
}
void check_head() {
  std::vector<BF> weights(size_t(headRows) * headCols);
  unsigned seed = 12345;
  auto next = [&] {
    seed = seed * 1664525u + 1013904223u;
    return float(int(seed >> 9) % 2001 - 1000) / 250.f;
  };
  for (auto &v : weights)
    v = bf(next());
  // Duplicate rows so ties exercise the first-maximum rule.
  for (int i = 0; i < 8; i++)
    std::copy_n(weights.begin() + size_t(i) * headCols, headCols,
                weights.begin() + size_t(headRows - 1 - i) * headCols);
  Vec xs(size_t(4) * headCols);
  for (int m = 0; m < 4; m++)
    for (int j = 0; j < headCols; j++)
      xs[size_t(m) * headCols + j] = next() * float(m + 1);
  HeadNorm norm{};
  for (int m = 0; m < 4; m++) {
    double sum = 0;
    float peak = 0;
    for (int j = 0; j < headCols; j++) {
      float v = xs[size_t(m) * headCols + j];
      sum += double(v) * v;
      peak = fmaxf(peak, fabsf(v));
    }
    norm.l2[m] = float(std::sqrt(sum));
    norm.inf[m] = peak;
  }
  check_head_m<1>(weights, xs, norm);
  check_head_m<4>(weights, xs, norm);
  std::cout << "head screen rows=" << headRows << " cols=" << headCols << "\n";
}
// A KV position whose group peak is zero has to be written as zeros. The cache
// is append-only, so skipping the write would leave the previous request's key
// in place and the next request would attend over it.
static void check_kv_store() {
  // rows is the grid width: the kernel takes one block per row, and the k/v
  // projections of all rows are contiguous, k first and v after.
  constexpr int rows = 2, query = 4096, pos = 3, n = pos + 4;
  const size_t qkv_n = size_t(rows) * (query + 512);
  Vec qkv(qkv_n, 0.f);
  Vec kv(size_t(n) * 512, 7.5f);
  Buffer<float> q(qkv_n), k(size_t(n) * 512);
  q.put(qkv.data());
  k.put(kv.data());
  kv_store<<<rows, 128>>>(q.p, k.p, rows, pos, query, false);
  HIP(hipGetLastError());
  auto out = k.get();
  int bad = 0;
  for (int r = 0; r < n; r++)
    for (int i = 0; i < 512; i++) {
      const float v = out[size_t(r) * 512 + size_t(i)];
      const bool written = r == pos || r == pos + 1;
      const bool ok = v == (written ? 0.f : 7.5f);
      if (!ok && bad < 3)
        std::cout << "  kv mismatch r=" << r << " i=" << i << " v=" << v
                  << std::endl;
      bad += ok ? 0 : 1;
    }
  require(bad == 0);
  // The FP8 path has to write too, and has to quantise a non-zero row. Both
  // values land exactly on the codebook at the scale the peak picks, so the
  // round trip is bit exact: 1 / 2^-8 = 256 and -0.5 / 2^-9 = -256.
  qkv.assign(qkv_n, 0.f);
  for (int r = 0; r < rows; r++) {
    for (int i = 0; i < 256; i++)
      qkv[size_t(rows) * query + size_t(r) * 256 + size_t(i)] = 1.f;
    for (int i = 0; i < 256; i++)
      qkv[size_t(rows) * (query + 256) + size_t(r) * 256 + size_t(i)] = -0.5f;
  }
  kv.assign(size_t(n) * 512, 7.5f);
  q.put(qkv.data());
  k.put(kv.data());
  kv_store<<<rows, 128>>>(q.p, k.p, rows, pos, query, true);
  HIP(hipGetLastError());
  out = k.get();
  for (int i = 0; i < 512; i++) {
    const float want = i < 256 ? 1.f : -0.5f;
    const float got = out[size_t(pos) * 512 + size_t(i)];
    const float same = out[size_t(pos + 1) * 512 + size_t(i)];
    if (got != want || got != same)
      std::cout << "  fp8 i=" << i << " want=" << want << " got=" << got
                << " next=" << same << std::endl;
    require(got == want);
    require(got == same);
  }
  std::cout << "kv zero peak writes zeros, fp8 roundtrip exact\n";
}

// A row whose router input is not finite, and a plan the second card receives
// with a stale epoch, must both raise that row's fault and leave no weight
// behind. The host fails the request on these bits instead of emitting a token.
static void check_hcp_faults() {
  constexpr int E = 64, A = 2, rows = 4;
  std::vector<float> proj(static_cast<size_t>(E) * rows, 0.f), bias(static_cast<size_t>(E));
  for (int i = 0; i < E; i++)
    bias[size_t(i)] = float(i) / 1000.f;
  proj[size_t(E) + 3] = std::numeric_limits<float>::quiet_NaN();
  proj[size_t(2 * E) + 5] = std::numeric_limits<float>::infinity();
  std::vector<uint8_t> hot(static_cast<size_t>(E), 1);
  std::vector<int> ids(static_cast<size_t>(rows) * A);
  std::vector<float> weight(static_cast<size_t>(rows) * A, -1.f);
  std::vector<int8_t> dev(static_cast<size_t>(rows) * A, 9);
  std::vector<unsigned> fault(static_cast<size_t>(rows), 0);
  std::vector<Exl3Job> jobs(static_cast<size_t>(2) * rows * A);
  std::vector<HcpExpert> tab(static_cast<size_t>(E) * 2);
  Buffer<float> p(proj.size()), b(bias.size());
  Buffer<uint8_t> h(hot.size());
  Buffer<int> i(ids.size());
  Buffer<float> w(weight.size());
  Buffer<int8_t> d(dev.size());
  Buffer<unsigned> f(fault.size());
  Buffer<Exl3Job> j(jobs.size());
  Buffer<HcpExpert> t(tab.size());
  p.put(proj.data());
  b.put(bias.data());
  h.put(hot.data());
  w.put(weight.data());
  d.put(dev.data());
  f.put(fault.data());
  t.put(tab.data());
  HcpGroup g{t.p, b.p, h.p};
  // A reference parameter is passed as an address, not copied, so the group
  // has to live on the device.
  Buffer<HcpGroup> gd(1);
  gd.put(&g);
  HcpPlan plan{};
  plan.tab = t.p;
  plan.dev = d.p;
  plan.jobs = j.p;
  plan.per_row = 1;
  plan.m = 1;
  plan.dsel = -1;  // nothing is owned, so no descriptor is read
  plan.epoch = 7;
  plan.layer = 11;
  HcpMailbox *mbox = nullptr;
  hcp_route<E, A><<<rows, E>>>(*gd.p, p.p, plan, i.p, w.p, d.p, 0, rows, 1,
                              nullptr, 0, plan.epoch, plan.layer, f.p, mbox,
                              0, nullptr);
  HIP(hipGetLastError());
  const auto got = f.get();
  const auto wt = w.get();
  require(got[0] == 0 && got[3] == 0);
  // The NaN row also fails the weight-sum check, so the bit to require is the
  // one that says the input was rejected, not the exact word.
  require((got[1] & unsigned(hcp::fault_non_finite)) != 0);
  require((got[2] & unsigned(hcp::fault_non_finite)) != 0);

  for (int m = 0; m < rows; m++)
    for (int a = 0; a < A; a++) {
      const float v = wt[size_t(m) * A + a];
      require((m == 1 || m == 2) ? v == 0.f : v > 0.f);
    }
  // A mailbox record the consumer accepts, then the same record one epoch
  // later: the second card must run nothing and fault every row, because a
  // record from the previous layer is not this layer's plan.
  HcpMailbox rec{};
  rec.epoch = plan.epoch;
  rec.tag = hcp::tag_magic ^ plan.epoch;
  rec.layer = plan.layer;
  rec.rows = rows;
  rec.per_row = hcp::max_top;
  for (int i = 0; i < rows * hcp::max_top; i++) {
    rec.ids[i] = i % E;
    rec.mask[i] = int8_t(i & 1);
  }
  rec.valid = 1;
  require(hcp::mailbox_ok(rec, plan.epoch, plan.layer, rows, hcp::max_top, E));
  std::vector<unsigned> again(static_cast<size_t>(rows), 0);
  f.put(again.data());
  std::vector<Exl3Job> jobs2(static_cast<size_t>(2) * rows * hcp::max_top);
  Buffer<Exl3Job> j2(jobs2.size());
  HcpPlan same = plan;
  same.jobs = j2.p;
  same.per_row = hcp::max_top;
  Buffer<HcpMailbox> mbd(1);
  mbd.put(&rec);
  hcp_plan_from<hcp::max_top><<<1, 64>>>(*mbd.p, same, rows, -1, f.p, E,
                                          nullptr);
  HIP(hipGetLastError());
  for (unsigned v : f.get())
    require(v == 0);
  f.put(again.data());
  HcpPlan stale = same;
  stale.epoch = plan.epoch + 1;
  hcp_plan_from<hcp::max_top><<<1, 64>>>(*mbd.p, stale, rows, -1, f.p, E,
                                          nullptr);
  HIP(hipGetLastError());
  for (unsigned v : f.get())
    require(v == unsigned(hcp::fault_peer_plan));
  std::cout << "hcp row faults isolate a bad row, stale mailbox rejected\n";
}

// The HCP router's sigmoid is the host reference's sigmoid, evaluated on the
// device. The dispatched plan publishes this weight, so the two have to agree
// bit for bit or a top-A order can differ near a tie.
__global__ void hcp_sigmoid_probe(const float *x, float *y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = nano::hcp_sigmoid(x[i]);
}

static void check_hcp_sigmoid() {
  constexpr int n = 1 << 18;
  std::vector<float> xs(static_cast<size_t>(n));
  for (int i = 0; i < n; i++)
    xs[size_t(i)] = -20.f + 40.f * float(i) / float(n - 1);
  // The audit's counterexample, where the float exp and the double exp rounded
  // apart, and the values where a last bit decides a top-A tie.
  xs[0] = -0x1.697532p+1;
  xs[1] = 0.f;
  xs[2] = -0.f;
  xs[3] = 1.f;
  Buffer<float> x(static_cast<size_t>(n)), y(static_cast<size_t>(n));
  x.put(xs.data());
  hcp_sigmoid_probe<<<(n + 255) / 256, 256>>>(x.p, y.p, n);
  HIP(hipGetLastError());
  const auto ys = y.get();
  int bad = 0;
  for (int i = 0; i < n; i++)
    bad += std::bit_cast<unsigned>(nano::sigmoid(xs[size_t(i)])) ==
                   std::bit_cast<unsigned>(ys[size_t(i)])
               ? 0
               : 1;
  std::cout << "hcp sigmoid device vs host: " << bad << "/" << n << " differ\n";
  require(bad == 0);
}

int main() {
  int count;
  HIP(hipGetDeviceCount(&count));
  require(count > 0);
  for (int d = 0; d < count; d++) {
    HIP(hipSetDevice(d));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, d));
    if (std::string(prop.gcnArchName).starts_with("gfx1201")) {
      check_bulk();
      check_wmma();
      std::cout << "wmma exact=1024\n";
    }
    check_sparse();
    check_kv_store();
    check_hcp_faults();
    check_hcp_sigmoid();
    check_head();
    Buffer<BF> w(256);
    Buffer<byte> packed(256);
    Buffer<float> scales(8), x(4096), y(4096), kv(1024);
    std::vector<BF> a(256);
    Vec z(8), b(4096, 1.f), c(1024);
    for (int i = 0; i < 8; i++) {
      z[i] = .5f;
      for (int j = 0; j < 32; j++)
        a[32 * i + j] = bf((i - 4) * .5f);
    }
    w.put(a.data());
    scales.put(z.data());
    x.put(b.data());
    pack8<<<1, 256>>>(w.p, scales.p, packed.p);
    HIP(hipGetLastError());
    auto codes = packed.get();
    for (int i = 0; i < 256; i++)
      require(bf(fp8(codes[i]) * .5f) == a[i]);
    for (int mx : {0, 1}) {
      if (mx)
        matvec<true><<<1, 256>>>(packed.p, scales.p, x.p, y.p, 32);
      else
        matvec<false><<<1, 256>>>((byte *)w.p, nullptr, x.p, y.p, 32);
      HIP(hipGetLastError());
      auto values = y.get();
      for (int i = 0; i < 8; i++)
        require(std::bit_cast<unsigned>(values[i]) ==
                std::bit_cast<unsigned>((i - 4) * 16.f));
    }
    for (int i = 0; i < 128; i++)
      b[i] = float(i / 32 + 1);
    x.put(b.data());
    for (int mx : {0, 1}) {
      if (mx)
        matvec<true, 4><<<1, 256>>>(packed.p, scales.p, x.p, y.p, 32);
      else
        matvec<false, 4><<<1, 256>>>((byte *)w.p, nullptr, x.p, y.p, 32);
      HIP(hipGetLastError());
      auto values = y.get();
      for (int i = 0; i < 32; i++)
        require(std::bit_cast<unsigned>(values[i]) ==
                std::bit_cast<unsigned>((i % 8 - 4) * 16.f * (i / 8 + 1)));
    }
    std::fill(b.begin(), b.end(), 1.f);
    x.put(b.data());
    for (int j = 0; j < 256; j++) {
      c[256 + j] = j;
      c[768 + j] = j + 1;
    }
    kv.put(c.data());
    short_mqa<<<16, 256>>>(x.p, kv.p, 2, y.p);
    HIP(hipGetLastError());
    auto values = y.get();
    for (int i = 0; i < 4096; i++)
      require(std::bit_cast<unsigned>(values[i]) ==
              std::bit_cast<unsigned>((i % 256) + .5f));
    unsigned table[256];
    for (unsigned i = 0; i < 256; i++)
      table[i] = bf(fp4(i)) | (unsigned(bf(fp4(i >> 4))) << 16);
    HIP(hipMemcpyToSymbol(HIP_SYMBOL(pairs), table, sizeof table));
    Buffer<byte> weights(F * L), scaleBytes(F * L / 16);
    std::vector<byte> bytes(F * L);
    for (size_t i = 0; i < bytes.size(); i++)
      bytes[i] = byte(i * 17 + i / 91);
    weights.put(bytes.data());
    scaleBytes.put(std::vector<byte>(F * L / 16, 124).data());
    Buffer<BF> in(L), middle(2 * F), res(2 * L);
    Buffer<float> tmp(2 * F);
    in.put(std::vector<BF>(L, bf(.125f)).data());
    ExpertBatch batch{};
    for (int i = 0; i < 2; i++) {
      auto &e = batch.entries[i];
      e = {weights.p + i * F * L / 2, scaleBytes.p,
           weights.p + (1 - i) * F * L / 2, scaleBytes.p, 1 - i, 0, 0};
      routed<L, true><<<F / 16, 256>>>(e.w1, e.s1, in.p, tmp.p + i * F);
      activate<<<F / 256, 256>>>(tmp.p + i * F, middle.p + i * F);
      routed<F, false>
          <<<L / 8, 256>>>(e.w2, e.s2, middle.p + i * F, res.p + e.slot * L);
      HIP(hipGetLastError());
    }
    auto ref = tmp.get();
    auto expected = res.get();
    HIP(hipMemset(tmp.p, 0, 2 * F * sizeof(float)));
    HIP(hipMemset(res.p, 0, 2 * L * sizeof(BF)));
    grouped<true><<<dim3(F / 16, 2), 256>>>(batch, in.p, tmp.p);
    activate<<<2 * F / 256, 256>>>(tmp.p, middle.p);
    grouped<false><<<dim3(L / 8, 2), 256>>>(batch, middle.p, res.p);
    HIP(hipGetLastError());
    auto actual = tmp.get();
    for (int i = 0; i < 2 * F; i++)
      require(std::bit_cast<unsigned>(ref[i]) ==
              std::bit_cast<unsigned>(actual[i]));
    require(expected == res.get());
    check_expert<2>(batch.entries[0]);
    check_expert<4>(batch.entries[0]);
    check_expert<8>(batch.entries[0]);
    check_expert<16>(batch.entries[0]);
    check_gdp_chunk();
    for (int i = 0; i < 256; i++)
      b[i] = float(i % 13 - 6) / 8;
    x.put(b.data());
    for (int mx : {0, 1}) {
      for (int m = 0; m < 8; m++) {
        if (mx)
          matvec<true>
              <<<1, 256>>>(packed.p, scales.p, x.p + 32 * m, y.p + 8 * m, 32);
        else
          matvec<false>
              <<<1, 256>>>((byte *)w.p, nullptr, x.p + 32 * m, y.p + 8 * m, 32);
      }
      ref = y.get();
      HIP(hipMemset(y.p, 0, 64 * sizeof(float)));
      if (mx)
        matvec<true, 8><<<1, 256>>>(packed.p, scales.p, x.p, y.p, 32);
      else
        matvec<false, 8><<<1, 256>>>((byte *)w.p, nullptr, x.p, y.p, 32);
      HIP(hipGetLastError());
      actual = y.get();
      for (int i = 0; i < 64; i++)
        require(std::bit_cast<unsigned>(ref[i]) ==
                std::bit_cast<unsigned>(actual[i]));
    }
    Buffer<float> queries(8192), answers(8192);
    queries.put(Vec(8192, 1.f).data());
    short_mqa<<<dim3(16, 2), 256>>>(queries.p, kv.p, 1, answers.p);
    HIP(hipGetLastError());
    actual = answers.get();
    for (int i = 0; i < 8192; i++)
      require(std::bit_cast<unsigned>(actual[i]) ==
              std::bit_cast<unsigned>(float(i % 256) + (i / 4096) * .5f));
    std::cout << "device " << d
              << " exact pack=256 gemv=16 verify=64 grouped=9728 mqa=4096 "
                 "expert_tiles=145920 gdp_state=196608 tile=128 causal=8192\n";
  }
}
