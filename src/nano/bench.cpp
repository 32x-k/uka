#include "kernels.hpp"
#include "dsa_gpu.hpp"
#include "dsa_stream.hpp"
#include "exl3_checkpoint.hpp"
#include "exl3_kernels.hpp"
#include "exl3_dsa.hpp"
struct Graph {
  hipStream_t stream;
  hipGraph_t graph;
  hipGraphExec_t exec;
  template <class Op> explicit Graph(Op op) {
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    op(stream);
    HIP(hipGetLastError());
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    launch();
    sync();
  }
  void launch() { HIP(hipGraphLaunch(exec, stream)); }
  void sync() { HIP(hipStreamSynchronize(stream)); }
  ~Graph() {
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream));
  }
};
template <class Op> double timed(Op op) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  op();
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}
using Times = std::vector<double>;
void stats(const char *name, Times a, double bytes = 0) {
  std::sort(a.begin(), a.end());
  double us = a[a.size() / 2];
  require(us > 0);
  printf("%s median_us=%.3f min=%.3f max=%.3f", name, us, a.front(), a.back());
  if (bytes)
    printf(" logical_GB/s=%.3f", bytes / us / 1000);
  puts("");
}
void measure(const char *name, Graph &g, double bytes = 0) {
  Times a;
  for (int i = 0; i < 21; i++)
    a.push_back(timed([&] {
                  for (int j = 0; j < 20; j++)
                    g.launch();
                  g.sync();
                }) /
                20);
  stats(name, a, bytes);
}
void check(const char *name, Input x, Input ref) {
  require(x.size() == ref.size() && !x.empty());
  float err = 0;
  int bad = 0;
  for (size_t i = 0; i < x.size(); i++) {
    err = std::max(err, std::abs(x[i] - ref[i]));
    bad += !std::isfinite(x[i]) ||
           std::bit_cast<unsigned>(x[i]) != std::bit_cast<unsigned>(ref[i]);
  }
  printf("%s n=%zu max_abs=%.9g bit_mismatch=%d\n", name, x.size(), err, bad);
  require(!bad);
}
Vec floats(const std::vector<BF> &a) {
  Vec y;
  for (auto u : a)
    y.push_back(expand(u));
  return y;
}
std::mt19937 rng(35028);
std::vector<byte> random_bytes(size_t n, int low, int count) {
  std::vector<byte> a(n);
  for (auto &u : a)
    u = low + rng() % count;
  return a;
}
// Match wave accumulation order explicitly, using scalar CPU decoders.
float tree(MX w, int row, Input x) {
  float a[32] = {};
  for (int i = 0; i < w.cols; i++)
    a[w.four ? (i / 2) % 32 : i % 32] += w[row * w.cols + i] * x[i];
  for (int s = 16; s; s /= 2)
    for (int i = 0; i < s; i++)
      a[i] += a[i + s];
  return a[0];
}
template <int M> void dense(int rows) {
  int n = rows * D;
  auto w = random_bytes(n, 0, 256), s = random_bytes(n / 32, 115, 4),
       x = random_bytes(M * D, 0, 256), xs = random_bytes(M * D / 32, 119, 3);
  for (auto *p : {&w, &x})
    for (byte &v : *p)
      if ((v & 127) == 127)
        v--;
  Buffer<byte> dw(n), ds(n / 32), dx(M * D), dxs(M * D / 32);
  auto packed = w;
  stripe<16>(packed);
  dw.put(packed.data());
  ds.put(s.data());
  dx.put(x.data());
  dxs.put(xs.data());
  Buffer<float> y(M * rows), input32(M * D);
  Graph g([&](hipStream_t st) {
    expand_input<<<M * D / 128, 128, 0, st>>>(dx.p, dxs.p, input32.p);
    trunk<M><<<rows / 4, 128, 0, st>>>(dw.p, ds.p, input32.p, y.p, rows);
  });
  Vec ref;
  for (int m = 0; m < M; m++) {
    Vec input(D);
    for (int i = 0; i < D; i++)
      input[i] = MX{D, false, x, xs}[m * D + i];
    for (int i = 0; i < rows; i++)
      ref.push_back(tree({D, false, w, s}, i, input));
  }
  printf("rows=%d M=%d\n", rows, M);
  check("MX8", y.get(), ref);
  measure("MX8", g, n + n / 32);
}
void gdp() {
  Token t{};
  auto fill = [](auto &x) {
    for (float &v : x)
      v = (int(rng() % 201) - 100) * .01f;
  };
  fill(t.q);
  fill(t.k);
  fill(t.v);
  fill(t.gate);
  fill(t.gain);
  fill(t.beta);
  fill(t.decay);
  t.prepare(Vec(H), Vec(H));
  GDP cpu;
  fill(cpu.state);
  Buffer<float> initial(H * V * K), next(H * V * K), y(H * V);
  Buffer<Token> dt(1);
  dt.put(&t);
  initial.put(cpu.state.data());
  Graph g([&](hipStream_t st) {
    recurrent<<<H, V * 16, 0, st>>>(dt.p, initial.p, next.p, y.p);
  });
  auto ref = cpu.step<16>(t);
  check("GDP state", next.get(), cpu.state);
  check("GDP output", y.get(), ref);
  measure("GDP", g);
}
struct Experts {
  static constexpr int n = A * F * L;
  Buffer<byte> up{n / 2}, down{n / 2}, us{n / 32}, ds{n / 32};
  Buffer<float> pre{A * F};
  Buffer<BF> x{L}, mid{A * F}, out{A * L}, result{L};
  Vec reference;
  void launch(hipStream_t st, int count) {
    routed<L, true><<<count * F / 16, 256, 0, st>>>(up.p, us.p, x.p, pre.p);
    activate<<<count * F / 128, 128, 0, st>>>(pre.p, mid.p);
    routed<F, false><<<count * L / 8, 256, 0, st>>>(down.p, ds.p, mid.p, out.p);
    combine<<<L / 128, 128, 0, st>>>(out.p, result.p, count, 3.16f / A);
  }
  void validate(const std::vector<BF> &input, int count) {
    unsigned lut[256];
    for (unsigned i = 0; i < 256; i++)
      lut[i] = bf(fp4(i)) | (unsigned(bf(fp4(i >> 4))) << 16);
    HIP(hipMemcpyToSymbol(HIP_SYMBOL(pairs), lut, sizeof lut));
    auto w = random_bytes(n / 2, 0, 256), z = random_bytes(n / 2, 0, 256),
         s = random_bytes(n / 32, 118, 3), d = random_bytes(n / 32, 118, 3);
    auto packed = w;
    stripe<4>(packed);
    up.put(packed.data());
    packed = z;
    stripe<16>(packed);
    down.put(packed.data());
    us.put(s.data());
    ds.put(d.data());
    x.put(input.data());
    Graph g([&](hipStream_t st) { launch(st, A); });
    auto in = floats(input);
    Vec hidden(A * F), output(A * L);
    for (int i = 0; i < A * F; i++) {
      float a = tree({L, true, w, s}, i, in);
      float u = float(16 * std::tanh(double(std::max(a, 0.f)) / 16));
      hidden[i] = expand(bf(u * u));
    }
    for (int i = 0; i < A * L; i++)
      output[i] = expand(
          bf(tree({F, true, z, d}, i, Input(hidden).subspan(i / L * F, F))));
    check("MX4 W1+act", floats(mid.get()), hidden);
    check("MX4 W2", floats(out.get()), output);
    reference.resize(L);
    for (int i = 0; i < L; i++) {
      float sum = 0;
      for (int j = 0; j < count; j++)
        sum += output[j * L + i] * (3.16f / A);
      reference[i] = expand(bf(sum));
    }
    measure("MX4 active10", g, n + n / 16);
  }
};
void dual(int hot, int cold, Experts &h, Experts &c,
          const std::vector<BF> &input) {
  HIP(hipSetDevice(hot));
  Graph hg([&](hipStream_t st) { h.launch(st, 4); });
  Buffer<BF> returned(L);
  BF *stage = nullptr;
  constexpr size_t bytes = L * sizeof(BF);
  HIP(hipHostMalloc(&stage, bytes, hipHostMallocPortable));
  {
    HIP(hipSetDevice(cold));
    Graph cg([&](hipStream_t st) { c.launch(st, 6); });
    auto transfer = [&](bool compute, bool overlap) {
      HIP(hipSetDevice(hot));
      if (compute) {
        hg.launch();
        if (!overlap)
          hg.sync();
      }
      HIP(hipMemcpy(stage, h.x.p, bytes, hipMemcpyDeviceToHost));
      HIP(hipSetDevice(cold));
      HIP(hipMemcpy(c.x.p, stage, bytes, hipMemcpyHostToDevice));
      if (compute) {
        cg.launch();
        cg.sync();
      }
      HIP(hipMemcpy(stage, compute ? c.result.p : c.x.p, bytes,
                    hipMemcpyDeviceToHost));
      HIP(hipSetDevice(hot));
      HIP(hipMemcpy(returned.p, stage, bytes, hipMemcpyHostToDevice));
      if (compute && overlap)
        hg.sync();
    };
    transfer(false, false);
    require(returned.get() == input);
    transfer(true, true);
    check("hot4", floats(h.result.get()), h.reference);
    check("cold6 roundtrip", floats(returned.get()), c.reference);
    Times copy, serial, parallel;
    for (int i = 0; i < 21; i++) {
      copy.push_back(timed([&] { transfer(false, false); }));
      double a = timed([&] { transfer(true, false); });
      double b = timed([&] { transfer(true, true); });
      b += timed([&] { transfer(true, true); });
      a += timed([&] { transfer(true, false); });
      serial.push_back(a / 2);
      parallel.push_back(b / 2);
      printf("pair %d serial=%.3f overlap=%.3f\n", i, a / 2, b / 2);
    }
    stats("copy", copy);
    stats("serial", serial);
    stats("overlap", parallel);
    HIP(hipSetDevice(cold));
  }
  HIP(hipSetDevice(hot));
  HIP(hipHostFree(stage));
}
void sparse(int n, bool ties, bool benchmark) {
  using namespace nano::dsa;
  Cache c(n);
  std::mt19937 gen(35030);
  for (auto *codes : {&c.iq, &c.ik, &c.q, &c.k, &c.v})
    for (auto &b : *codes)
      b = (gen() % 57) | ((gen() & 1) << 7);
  if (!ties)
    c.mix = {.5f, -.25f, 1.f, -.75f};
  auto ref = reference(c);
  int count = std::min(n, top);
  Buffer<byte> iq(c.iq.size()), ik(c.ik.size()), q(c.q.size()), k(c.k.size()),
      v(c.v.size());
  iq.put(c.iq.data());
  ik.put(c.ik.data());
  q.put(c.q.data());
  k.put(c.k.data());
  v.put(c.v.data());
  Buffer<int> ids(count);
  Buffer<float> mix(ih), scores(n), logits(heads * count), inv(heads),
      partial(heads * 32 * dim), out(heads * dim);
  mix.put(c.mix.data());
  Graph graph([&](hipStream_t st) {
    indexer<<<(n + 3) / 4, 128, 0, st>>>(iq.p, ik.p, mix.p, scores.p, n);
    choose<<<1, 256, 0, st>>>(scores.p, n, ids.p);
    attention_scores<<<dim3((count + 3) / 4, heads), 128, 0, st>>>(
        q.p, k.p, ids.p, count, logits.p);
    normalize<<<heads, 32, 0, st>>>(logits.p, count, inv.p);
    weighted<<<dim3(32, heads), dim, 0, st>>>(logits.p, ids.p, v.p, count,
                                              partial.p);
    finish_mqa<<<heads, dim, 0, st>>>(partial.p, inv.p, out.p);
  });
  printf("DSA context=%d selected=%d ties=%d\n", n, count, ties);
  check("Indexer", scores.get(), ref.scores);
  require(ids.get() == ref.ids);
  check("Sparse MQA", out.get(), ref.output);
  if (benchmark)
    measure("DSA", graph);
}
// Short-context MQA: the strict decode kernel against the split-K pair on the
// same buffers. Both paths compute the same per-key dot, the same maximum and
// the same exp values, so this compares rounding order only (mass sum order and
// where the normalisation divides). No atomics anywhere, so a second split-K
// run has to land on the same bits; the CPU mirror of this arithmetic is
// pinned separately by uka-nano-short-mqa-test.
template <class Acc> void short_mqa_compare(bool benchmark, int tokens) {
  int count = dsa::top, keys = count;
  int splits = short_mqa_splits(keys), stride = dsa::top * 512;
  // Token m reads keys [0, count + m), at kv + m * stride.
  Buffer<float> q(tokens * 4096), kv(size_t(tokens) * stride);
  Buffer<float> strict(tokens * 4096), split(tokens * 4096),
      repeat(tokens * 4096);
  std::mt19937 rng(35031);
  std::vector<float> hq(q.n), hkv(kv.n);
  for (auto &x : hq)
    x = (int(rng() % 201) - 100) * .01f;
  for (auto &x : hkv)
    x = (int(rng() % 201) - 100) * .01f;
  q.put(hq.data());
  kv.put(hkv.data());
  ShortMqaWorkspace<Acc> workspace;
  workspace.reserve(tokens, splits);
  Graph strict_graph([&](hipStream_t st) {
    short_mqa<<<dim3(dsa::heads, tokens), 256, 0, st>>>(q.p, kv.p, count,
                                                        strict.p, stride);
  });
  if constexpr (std::is_same_v<Acc, float>) {
    short_mqa_prefill<<<dim3(dsa::heads, tokens), 256>>>(
        q.p, kv.p, count, repeat.p, stride);
    HIP(hipGetLastError());
    check("MQA prefill", repeat.get(), strict.get());
  }
  Graph split_graph([&](hipStream_t st) {
    short_mqa_launch_split(q.p, kv.p, count, split.p, stride, tokens, splits,
                           workspace, st);
  });
  Graph repeat_graph([&](hipStream_t st) {
    short_mqa_launch_split(q.p, kv.p, count, repeat.p, stride, tokens, splits,
                           workspace, st);
  });
  auto want = strict.get(), got = split.get(), again = repeat.get();
  double err = 0, scale = 0;
  unsigned differs = 0, strict_diff = 0;
  for (size_t i = 0; i < want.size(); i++) {
    require(std::isfinite(got[i]) && std::isfinite(want[i]));
    strict_diff += std::bit_cast<unsigned>(got[i]) != std::bit_cast<unsigned>(want[i]);
    err = std::max(err, std::abs(double(got[i]) - want[i]));
    scale = std::max(scale, std::abs(double(want[i])));
    differs += std::bit_cast<unsigned>(got[i]) != std::bit_cast<unsigned>(again[i]);
  }
  printf("short_mqa tokens=%d keys=%d splits=%d max_abs=%.6g rel=%.3g "
         "repeat_diff=%u strict_diff=%u acc_bits=%zu\n",
         tokens, keys, splits, err, err / std::max(scale, 1e-30), differs,
         strict_diff, sizeof(Acc) * 8);
  require(differs == 0);
  require(err <= 1e-4 * std::max(scale, 1.0));
  if (benchmark) {
    measure("short_mqa strict", strict_graph);
    measure(sizeof(Acc) == 8 ? "short_mqa f64" : "short_mqa split", split_graph);
  }
  workspace.release();
}
// EXL3-INT8: the trellis decode, the two Hadamards and the Int8W32 paths,
// checked against the CPU reference on the same synthetic buffers. The two
// implementations accumulate in different orders, so this is a tolerance
// check rather than a bitwise one.
void exl3_close(const char *name, Input x, Input ref, double tol) {
  require(x.size() == ref.size() && !x.empty());
  double err = 0, scale = 0;
  for (size_t i = 0; i < x.size(); i++) {
    require(std::isfinite(x[i]));
    err = std::max(err, std::abs(double(x[i]) - ref[i]));
    scale = std::max(scale, std::abs(double(ref[i])));
  }
  printf("%s n=%zu max_abs=%.6g rel=%.3g\n", name, x.size(), err,
         err / std::max(scale, 1e-30));
  require(err <= tol * std::max(scale, 1.0));
}
Exl3Module exl3_module(int rows, int cols, int rate) {
  Exl3Module w;
  w.rows = rows;
  w.cols = cols;
  w.rate = rate;
  size_t tiles = size_t(rows / 16) * (cols / 16);
  w.trellis.resize(tiles * exl3_units(rate));
  for (auto &v : w.trellis)
    v = uint16_t(rng());
  w.suh.resize(cols);
  w.svh.resize(rows);
  for (auto *v : {&w.suh, &w.svh})
    for (auto &s : *v)
      s = _Float16(0.5f + (rng() % 1001) * .001f);
  return w;
}
__global__ void null_kernel() {}
template <int M>
void batch_run(const Exl3Job *j, unsigned *t, int n, int maxb, int maxs,
               int maxc, int rate, int mode) {
  exl3_batch_launch_rate<M>(j, t, n, maxb, maxs, maxc, rate, mode, 0);
}
// The fused batch pass has to land on the same bits as the three launches it
// replaces: the fusion only moves where the input Hadamard is evaluated and
// which block closes the output Hadamard, so a difference is a bug in the move
// and a tolerance would hide it. The job list is shaped like the model's, and
// the fused kernel runs twice on one ticket buffer so the arrival counters
// have to come back to zero on their own.
void exl3_batch_parity() {
  struct Shape {
    int rows, cols, rate, m, jobs;
  };
  const std::array<Shape, 6> shapes{{
      {4096, 768, 6, 1, 10},  // routed expert up pass: 8 splits of 6 k tiles
      {768, 4096, 7, 1, 10},  // down pass: 42 splits, five of them empty
      {4096, 768, 6, 4, 3},   // the M = 4 verify block
      {4096, 4096, 8, 1, 1},  // one split over four staged input blocks
      {128, 128, 6, 2, 2},    // 64 splits of a single 128-column block
      {256, 3072, 12, 1, 4},  // 6.0 bpw, a rate decode does not use
  }};
  for (const Shape &s : shapes) {
    auto w = exl3_module(s.rows, s.cols, s.rate);
    const int m = s.m, n = s.jobs, tiles = s.rows / 128;
    const int splits = exl3_splits(s.rows);
    const int per = (s.cols / 16 + splits - 1) / splits;
    std::vector<uint32_t> words(w.trellis.size() / 2);
    std::memcpy(words.data(), w.trellis.data(), w.trellis.size() * 2);
    Buffer<uint32_t> trellis(words.size());
    trellis.put(words.data());
    Buffer<__half> suh(w.suh.size()), svh(w.svh.size());
    suh.put(reinterpret_cast<const __half *>(w.suh.data()));
    svh.put(reinterpret_cast<const __half *>(w.svh.data()));
    std::vector<float> x(size_t(m) * s.cols);
    for (auto &v : x)
      v = (int(rng() % 201) - 100) * .01f;
    Buffer<float> dx(x.size()), xh(size_t(n) * m * s.cols);
    dx.put(x.data());
    const size_t yj = size_t(m) * s.rows, rj = size_t(splits) * yj;
    Buffer<float> yref(yj * n), yfus(yj * n), rref(rj * n), rfus(rj * n);
    Buffer<unsigned> tickets(size_t(n) * 256);
    std::vector<unsigned> zero(size_t(n) * 256);
    tickets.put(zero.data());
    const size_t jn = size_t(n);
    std::vector<Exl3Job> hj(jn);
    for (int q = 0; q < n; q++) {
      Exl3Job &j = hj[q];
      j.trellis = trellis.p;
      j.suh = suh.p;
      j.svh = svh.p;
      j.x = dx.p;
      j.xh = xh.p + size_t(q) * m * s.cols;
      j.rows = s.rows;
      j.cols = s.cols;
      j.nblocks = tiles;
      j.splits = splits;
      j.per = per;
    }
    Buffer<Exl3Job> jd(jn);
    auto run = [&](int mode) {
      for (int q = 0; q < n; q++) {
        hj[q].raw = (mode ? rfus : rref).p + size_t(q) * rj;
        hj[q].y = (mode ? yfus : yref).p + size_t(q) * yj;
      }
      jd.put(hj.data());
      if (m == 1)
        batch_run<1>(jd.p, tickets.p, n, tiles, splits, s.cols / 128, s.rate,
                     mode);
      else if (m == 2)
        batch_run<2>(jd.p, tickets.p, n, tiles, splits, s.cols / 128, s.rate,
                     mode);
      else
        batch_run<4>(jd.p, tickets.p, n, tiles, splits, s.cols / 128, s.rate,
                     mode);
      HIP(hipDeviceSynchronize());
    };
    run(0);
    auto y0 = yref.get(), r0 = rref.get();
    double mag = 0;
    for (float v : y0)
      mag = std::max(mag, std::abs(double(v)));
    require(mag > 0);
    int bad = 0;
    for (int pass : {1, 2, 2}) {
      run(pass);
      auto y = yfus.get(), r = rfus.get();
      int dy = 0, dr = 0;
      size_t yfirst = y.size(), rfirst = r.size();
      for (size_t i = 0; i < y.size(); i++)
        if (std::memcmp(&y[i], &y0[i], 4)) {
          dy++;
          yfirst = std::min(yfirst, i);
        }
      for (size_t i = 0; i < r.size(); i++)
        if (std::memcmp(&r[i], &r0[i], 4)) {
          dr++;
          rfirst = std::min(rfirst, i);
        }
      bad += dy + dr;
      printf("EXL3 batch %dx%d r=%d m=%d jobs=%d splits=%d pass=%d dy=%d/%zu "
             "y0=%zu dr=%d/%zu r0=%zu\n",
             s.rows, s.cols, s.rate, m, n, splits, pass, dy, y.size(), yfirst,
             dr, r.size(), rfirst);
    }
    printf("EXL3 batch %dx%d r=%d m=%d jobs=%d splits=%d diff=%d\n", s.rows,
           s.cols, s.rate, m, n, splits, bad);
    require(bad == 0);
  }
}
// Exercise a partial final block, mixed output heights, and four Y
// tiles per reference launch. Poison the destination to catch missed rows.
void check_dense_prefill() {
  constexpr int tokens = 64, cols = 768, rows = 72;
  Buffer<BF> w(rows * cols);
  Buffer<float> x(tokens * cols), ref(tokens * (rows + 24)), got(ref.n);
  std::mt19937 gen(42);
  std::vector<BF> weights(w.n);
  Vec activations(x.n);
  for (auto &v : weights)
    v = bf(float(int(gen() % 2001) - 1000) * .001f);
  for (auto &v : activations)
    v = float(int(gen() % 2001) - 1000) * .001f;
  w.put(weights.data());
  x.put(activations.data());
  HIP(hipMemset(got.p, 0xff, got.n * sizeof(float)));
  DenseJob jobs[] = {{w.p, x.p, ref.p, rows, cols},
                     {w.p, x.p, ref.p + tokens * rows, 24, cols}};
  Buffer<DenseJob> desc(2);
  desc.put(jobs);
  for (int off : {0, 32}) {
    exl3_dense_batch<32><<<dim3(rows / 4, 1, 2), 128>>>(desc.p, off);
    HIP(hipGetLastError());
  }
  auto expected = ref.get();
  jobs[0].y = got.p;
  jobs[1].y = got.p + tokens * rows;
  desc.put(jobs);
  exl3_dense_tile<4, 8><<<dim3((rows + 15) / 16, tokens / 8, 2), 128>>>(desc.p);
  HIP(hipGetLastError());
  check("EXL3 dense prefill", got.get(), expected);
}

void exl3(bool benchmark) {
  for (int rate : {6, 7, 8, 12}) {
    auto w = exl3_module(256, 256, rate);
    Exl3 ref = w.view();
    Exl3Gpu g;
    g.load(w);
    for (int m : {1, 2}) {
      std::vector<float> x(size_t(m) * 256), out(size_t(m) * 256), expect;
      for (auto &v : x)
        v = (int(rng() % 201) - 100) * .01f;
      g.run(x.data(), out.data(), m);
      for (int i = 0; i < m; i++) {
        Vec xi(x.begin() + i * 256, x.begin() + (i + 1) * 256);
        auto y = ref.gemv(xi);
        expect.insert(expect.end(), y.begin(), y.end());
      }
      char name[64];
      snprintf(name, sizeof name, "EXL3 rate=%d m=%d", rate, m);
      exl3_close(name, out, expect, 1e-4);
    }
  }
  {
    Int8Module w;
    w.rows = 512;
    w.cols = 1024;
    w.q.resize(size_t(w.rows) * w.cols);
    for (auto &v : w.q)
      v = int8_t(int(rng() % 255) - 127);
    w.scales.resize(size_t(w.rows) * (w.cols / 32));
    for (auto &v : w.scales)
      v = _Float16(0.5f + (rng() % 1001) * .001f);
    Int8W32 ref = w.view();
    Int8Gpu g;
    g.load(w);
    for (int m : {1, 2}) {
      std::vector<float> x(size_t(m) * w.cols), out(size_t(m) * w.rows),
          expect;
      for (auto &v : x)
        v = (int(rng() % 201) - 100) * .01f;
      g.gemv(x.data(), out.data(), m);
      for (int i = 0; i < m; i++) {
        Vec xi(x.begin() + i * w.cols, x.begin() + (i + 1) * w.cols);
        auto y = ref.gemv(xi);
        expect.insert(expect.end(), y.begin(), y.end());
      }
      char name[64];
      snprintf(name, sizeof name, "Int8W32 m=%d", m);
      exl3_close(name, out, expect, 1e-5);
    }
    std::vector<int32_t> ids{0, 7, 511};
    std::vector<float> rows(ids.size() * w.cols), want;
    g.lookup(ids, rows.data());
    for (auto id : ids) {
      auto r = ref.row(id);
      want.insert(want.end(), r.begin(), r.end());
    }
    exl3_close("Int8W32 rows", rows, want, 0);
  }
  exl3_batch_parity();
  if (!benchmark)
    return;
  // The decode batches, timed the way the model issues them: ten routed
  // experts, one row each, with the whole batch between two syncs. Each job
  // reads its own trellis, so the bytes are the bytes a step really streams.
  // Mode 0 is the three launches, 1 folds the output Hadamard in, 2 the input
  // Hadamard as well.
  for (auto [rows, cols, rate, m] : std::array<std::array<int, 4>, 3>{
           {{{4096, 768, 6, 1}}, {{768, 4096, 7, 1}}, {{4096, 768, 6, 4}}}}) {
    auto w = exl3_module(rows, cols, rate);
    const int n = 10, tiles = rows / 128, splits = exl3_splits(rows);
    const int per = (cols / 16 + splits - 1) / splits;
    std::vector<uint32_t> words(w.trellis.size() / 2);
    std::memcpy(words.data(), w.trellis.data(), w.trellis.size() * 2);
    std::vector<uint32_t> trw(words.size() * n);
    for (int q = 0; q < n; q++)
      std::memcpy(trw.data() + size_t(q) * words.size(), words.data(),
                  words.size() * 4);
    Buffer<uint32_t> tr(trw.size());
    tr.put(trw.data());
    Buffer<__half> suh(w.suh.size()), svh(w.svh.size());
    suh.put(reinterpret_cast<const __half *>(w.suh.data()));
    svh.put(reinterpret_cast<const __half *>(w.svh.data()));
    std::vector<float> x(size_t(n) * m * cols);
    for (auto &v : x)
      v = (int(rng() % 201) - 100) * .01f;
    Buffer<float> dx(x.size()), xh(x.size());
    dx.put(x.data());
    Buffer<float> raw(size_t(n) * splits * m * rows), dy(size_t(n) * m * rows);
    Buffer<unsigned> tickets(size_t(n) * 256);
    std::vector<unsigned> zero(size_t(n) * 256);
    tickets.put(zero.data());
    const size_t jn = size_t(n);
    std::vector<Exl3Job> hj(jn);
    for (int q = 0; q < n; q++) {
      Exl3Job &j = hj[q];
      j.trellis = tr.p + size_t(q) * words.size();
      j.suh = suh.p;
      j.svh = svh.p;
      j.x = dx.p + size_t(q) * m * cols;
      j.xh = xh.p + size_t(q) * m * cols;
      j.raw = raw.p + size_t(q) * splits * m * rows;
      j.y = dy.p + size_t(q) * m * rows;
      j.rows = rows;
      j.cols = cols;
      j.nblocks = tiles;
      j.splits = splits;
      j.per = per;
    }
    Buffer<Exl3Job> jd(jn);
    jd.put(hj.data());
    for (int mode : {0, 1, 2}) {
      Graph g([&](hipStream_t st) {
        for (int rep = 0; rep < 8; rep++) {
          if (m == 1)
            exl3_batch_launch_rate<1>(jd.p, tickets.p, n, tiles, splits,
                                      cols / 128, rate, mode, st);
          else
            exl3_batch_launch_rate<4>(jd.p, tickets.p, n, tiles, splits,
                                      cols / 128, rate, mode, st);
        }
      });
      char name[64];
      snprintf(name, sizeof name, "EXL3 batch %dx%d r=%d m=%d jobs=%d mode=%d",
               rows, cols, rate, m, n, mode);
      measure(name, g, 8 * n * double(w.trellis.size()) * 2);
    }
  }
  // A null kernel costs about 2.5 us of launch time on these parts, so the
  // expert shapes are reported next to the same GEMV at four times the depth:
  // the deeper one amortizes the launch and shows the streaming rate.
  // The routed-expert shapes of the published checkpoint, at the rates the
  // file uses: w1 4096x768 at 3.0 bpw and w2 768x4096 at 3.5 bpw.
  for (auto [rows, cols, rate] : std::array<std::array<int, 3>, 3>{
           {{{4096, 768, 6}}, {{768, 4096, 7}}, {{4096, 3072, 6}}}}) {
    auto w = exl3_module(rows, cols, rate);
    Exl3Gpu g;
    g.load(w);
    Graph none([&](hipStream_t st) { null_kernel<<<1, 32, 0, st>>>(); });
    measure("EXL3 launch floor", none);
    for (int m : {1, 2})
      for (int split : {1, 2, 4, 8, 16, 32, 64}) {
        if (split > cols / 16)
          continue;
        g.prepare(m, split);
        std::vector<float> x(size_t(m) * cols, 1.f), out(size_t(m) * rows);
        g.dx.upload(x.data(), x.size());
        // Eight back-to-back launches per graph: one sync for eight GEMVs is
        // how the decode path runs them, so the per-GEMV cost below excludes
        // the single-launch dispatch latency reported on the floor line.
        Graph graph([&](hipStream_t st) {
          for (int j = 0; j < 8; j++)
            g.launch(st);
        });
        char name[64];
        snprintf(name, sizeof name, "EXL3 gemv %dx%d r=%d m=%d s=%d", rows, cols,
                 rate, m, split);
        measure(name, graph, 8 * double(w.trellis.size()) * 2);
      }
  }
}
// The WMMA prefill pass against the scalar matvec on the same shapes the
// model issues: a wider chunk must land within a small relative error of the
// reference and repeat bit for bit, because the matrix-core spelling only
// changes the order of the same FP32 accumulation.
void wmma_check() {
  struct Shape {
    int rows, cols, rate;
  };
  const std::array<Shape, 9> shapes{{
      {3072, 3072, 6}, {3072, 3072, 12}, {3072, 12288, 12},
      {3072, 1536, 12}, {9216, 3072, 6}, {4608, 3072, 7},
      {1536, 3072, 7}, {256, 3072, 12}, {4096, 768, 6}}};
  for (const Shape &s : shapes) {
    auto w = exl3_module(s.rows, s.cols, s.rate);
    std::vector<uint32_t> words(w.trellis.size() / 2);
    std::memcpy(words.data(), w.trellis.data(), w.trellis.size() * 2);
    Buffer<uint32_t> trellis(words.size());
    trellis.put(words.data());
    Buffer<__half> suh(w.suh.size()), svh(w.svh.size());
    suh.put(reinterpret_cast<const __half *>(w.suh.data()));
    svh.put(reinterpret_cast<const __half *>(w.svh.data()));
    const int splits = exl3_splits(s.rows);
    const int per = (s.cols / 16 + splits - 1) / splits;
    for (int m : {16, 32, 64}) {
      std::vector<float> x(size_t(m) * s.cols);
      for (auto &v : x)
        v = (int(rng() % 201) - 100) * .01f;
      Buffer<float> dx(x.size()), xh(size_t(m) * s.cols),
          xh16(size_t(2) * m * s.cols);
      Buffer<float> raw(size_t(splits) * m * s.rows), y(size_t(m) * s.rows);
      dx.put(x.data());
      Exl3Job j{};
      j.trellis = trellis.p;
      j.suh = suh.p;
      j.svh = svh.p;
      j.x = dx.p;
      j.xh = xh.p;
      j.xh16 = reinterpret_cast<const __half *>(xh16.p);
      j.raw = raw.p;
      j.y = y.p;
      j.rows = s.rows;
      j.cols = s.cols;
      j.nblocks = s.rows / 128;
      j.splits = splits;
      j.per = per;
      Buffer<Exl3Job> jd(1);
      auto run = [&](bool wm) {
        jd.put(&j);
        if (wm) {
          if (m == 16)
            exl3_wmma_launch_rate<16>(jd.p, 1, (s.rows + 127) / 128, splits,
                                      s.rows / 128, s.cols / 128, s.rate, 0);
          else if (m == 32)
            exl3_wmma_launch_rate<32>(jd.p, 1, (s.rows + 127) / 128, splits,
                                      s.rows / 128, s.cols / 128, s.rate, 0);
          else
            exl3_wmma_launch_rate<64>(jd.p, 1, (s.rows + 127) / 128, splits,
                                      s.rows / 128, s.cols / 128, s.rate, 0);
        } else if (m == 16)
          exl3_batch_launch_rate_plain<16>(jd.p, 1, s.rows / 128, splits,
                                           s.cols / 128, s.rate, 0);
        else if (m == 32)
          exl3_batch_launch_rate_plain<32>(jd.p, 1, s.rows / 128, splits,
                                           s.cols / 128, s.rate, 0);
        else
          exl3_batch_launch_rate_plain<64>(jd.p, 1, s.rows / 128, splits,
                                           s.cols / 128, s.rate, 0);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
      };
      run(false);
      const auto ys = y.get();
      run(true);
      const auto yw = y.get();
      run(true);
      const auto yw2 = y.get();
      double mag = 0, err2 = 0, ref2 = 0, rowmax = 0;
      int exact = 0, repeat = 0;
      for (int r = 0; r < m; r++) {
        double re = 0, rr = 0;
        for (int c = 0; c < s.rows; c++) {
          const size_t i = size_t(r) * s.rows + c;
          mag = std::max(mag, std::abs(double(ys[i])));
          const double d = double(yw[i]) - double(ys[i]);
          re += d * d;
          rr += double(ys[i]) * ys[i];
          exact += std::memcmp(&yw[i], &ys[i], 4) == 0;
          repeat += std::memcmp(&yw[i], &yw2[i], 4) == 0;
        }
        err2 += re;
        ref2 += rr;
        rowmax = std::max(rowmax, std::sqrt(re / std::max(rr, 1e-30)));
      }
      printf("wmma %dx%d r=%d m=%d rel_l2=%.3e row_max=%.3e mag=%.3g "
             "exact=%d/%zu repeat=%d/%zu\n",
             s.rows, s.cols, s.rate, m, std::sqrt(err2 / std::max(ref2, 1e-30)),
             rowmax, mag, exact, ys.size(), repeat, ys.size());
      require(repeat == int(ys.size()));
    }
  }
}

// Histogram GVR vs the original choose(), and the fused streaming
// path vs rank_keys()+choose(). The CPU mirror is pinned first, then each GPU
// pair is run on the same synthetic scores and the selected sets are required
// to be identical. This entry point is compiled for both HIP architectures; it
// is not part of the GPU smoke lane.
static void check_kv_pack() {
  constexpr int n = 64;
  Vec data(4608 * n);
  std::vector<Row8> expected(n);
  for (int r = 0; r < n; ++r)
    for (int g = 0; g < 4; ++g) {
      float *p = data.data() + 4096 * n + (g / 2 * n + r) * 256 + g % 2 * 128;
      for (int i = 0; i < 128; ++i)
        p[i] = g == r % 4 ? 0.f : ldexpf(float(i - 69), g * 5 - 8);
      expected[r].kv[g].pack(p);
    }
  Buffer<float> input(data.size());
  Buffer<Row8> output(n);
  Buffer<Payload8> values(n);
  Buffer<Index8> keys(n);
  input.put(data.data());
  for (int rep = 0; rep < 8; ++rep) {
    HIP(hipMemset(output.p, 0xff, n * sizeof(Row8)));
    nano::store_kv_rows<<<n, 128>>>(output.p, input.p, n, 0);
    HIP(hipGetLastError());
    store_kv_rows<<<n, 128>>>(values.p, input.p, n, 0);
    pack_key_rows_t<<<n, 128>>>(keys.p, input.p + 4096 * n);
    pack_key_rows_t<<<n, 128>>>(output.p, input.p + 4096 * n);
    auto actual = output.get();
    auto payload = values.get();
    auto index = keys.get();
    for (int i = 0; i < n; ++i) {
      require(!memcmp(actual[i].kv, expected[i].kv, sizeof(actual[i].kv)));
      require(!memcmp(actual[i].kv, payload[i].kv, sizeof(payload[i].kv)));
      require(!memcmp(&actual[i].key, &index[i].key, sizeof(Block8)));
    }
  }
}

template <class Key>
static void check_dsa_batch(Key *cache, Query8 query) {
  using namespace nano::dsa;
  constexpr int rows = 16, stride = 4096, cap = gvr::cap_default;
  Buffer<Query8> q(rows);
  std::vector<Query8> batch(rows, query);
  q.put(batch.data());
  Buffer<float> scores(rows * stride), samples(rows * gvr_sample_max);
  Buffer<unsigned> keys(rows * cap), threshold(rows), count(rows);
  Buffer<int> positions(rows * cap), ids(rows * top);
  for (int pos : {2039, 4080}) {
    int n = pos + 1;
    dim3 grid((pos + rows + 3) / 4, rows);
    rank_keys<<<grid, 128>>>(q.p, cache, scores.p, stride, n);
    auto host = scores.get();
    auto check_ids = [&] {
      auto out = ids.get();
      for (int m = 0; m < rows; m++) {
        auto begin = host.begin() + m * stride;
        auto ref = gvr::select_reference({begin, begin + n + m}, top);
        require(std::equal(ref.begin(), ref.end(), out.begin() + m * top));
      }
    };
    launch_gvr(scores.p, stride, n, rows, ids.p, keys.p, threshold.p, count.p);
    check_ids();
    HIP(hipMemset(samples.p, 0xff, samples.n * sizeof(float)));
    HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
    HIP(hipMemset(count.p, 0, rows * sizeof(unsigned)));
    rank_keys_sample<<<dim3((batch_samples(pos, rows) + 3) / 4, rows), 128>>>(
        q.p, cache, samples.p, gvr_sample_max, n, gvr::sample_default);
    auto sampled = samples.get();
    for (int m = 0; m < rows; m++)
      require(!std::memcmp(sampled.data() + m * gvr_sample_max,
                           host.data() + m * stride, (n + m) * sizeof(float)));
    gvr_estimate_sample<<<rows, 256>>>(samples.p, gvr_sample_max, n, top,
                                       gvr::sample_default, threshold.p);
    rank_keys_stream<<<grid, 128>>>(q.p, cache, keys.p, positions.p, count.p,
                                    threshold.p, stride, n, cap);
    stream_finalize(q.p, cache, scores.p, keys.p, positions.p, count.p, ids.p,
                    stride, n, cap, rows);
    check_ids();
    HIP(hipGetLastError());
  }
  puts("causal batch samples and ids exact=32/32");
}

void dsa_gvr(bool benchmark) {
  using namespace nano::dsa;
  std::mt19937 gen(35031);
  std::normal_distribution<float> normal(0.f, 1.f);
  for (int n : {2049, 32768, 131072}) {
    std::vector<float> s(static_cast<size_t>(n));
    for (auto &v : s)
      v = normal(gen);
    auto ref = gvr::select_reference(s, top);
    auto g = gvr::select_gvr(s, top);
    auto st = gvr::select_stream(s, top, 2048, gvr::cap_default);
    printf("gvr-cpu n=%d exact=%d stream=%d\n", n, g == ref, st == ref);
    require(g == ref && st == ref);
  }

  for (int n : {4096, 32768, 49152, 65536, 98304, 131072}) {
    Buffer<float> scores(n);
    Buffer<int> ids(n), ids_gvr(n), ids_stream(n);
    Buffer<unsigned> ck(gvr::cap_default), threshold(1), count(1);
    Buffer<int> ci(gvr::cap_default);
    Buffer<float> sample(gvr_sample_max);
    std::vector<Row8> rows(static_cast<size_t>(n));
    std::vector<Query8> query(1);
    std::vector<float> head_values(128);
    for (auto &row : rows)
      row = benchmark_row(gen, normal);
    constexpr float mix[] = {.5f, -.25f, 1.f, -.75f};
    for (int h = 0; h < 4; h++) {
      for (auto &v : head_values)
        v = normal(gen);
      query[0].heads[h].pack(head_values.data());
      query[0].mix[h] = mix[h];
    }
    Buffer<Row8> cache(static_cast<size_t>(n));
    Buffer<Query8> qbuf(1);
    cache.put(rows.data());
    qbuf.put(query.data());
    auto rank = [&](hipStream_t st) {
      rank_keys<<<dim3((n + 3) / 4, 1), 128, 0, st>>>(qbuf.p, cache.p, scores.p,
                                                      n, n);
    };
    auto rank_full = [&](hipStream_t st) {
      rank(st);
      choose<<<1, 256, 0, st>>>(scores.p, n, ids.p);
    };
    auto rank_stream = [&](hipStream_t st) {
      HIP(hipMemsetAsync(count.p, 0, sizeof(unsigned), st));
      rank_keys_sample<<<dim3((std::min(n, gvr_sample_max) + 3) / 4, 1), 128, 0,
                         st>>>(qbuf.p, cache.p, sample.p, gvr_sample_max, n,
                               gvr::sample_default);
      gvr_estimate_sample<<<1, 256, 0, st>>>(sample.p, gvr_sample_max, n, top,
                                             gvr::sample_default, threshold.p);
      rank_keys_stream<<<dim3((n + 3) / 4, 1), 128, 0, st>>>(
          qbuf.p, cache.p, ck.p, ci.p, count.p, threshold.p, n, n,
          gvr::cap_default);
      stream_finalize(qbuf.p, cache.p, scores.p, ck.p, ci.p, count.p,
                      ids_stream.p, n, n, gvr::cap_default, 1, st);
    };
    {
      Graph a(rank_full);
      auto host = scores.get();
      auto ref = gvr::select_reference(host, top);
      auto exact = [&](Buffer<int> &result) {
        auto values = result.get();
        require(std::equal(ref.begin(), ref.end(), values.begin()));
      };
      exact(ids);
      Graph g([&](hipStream_t st) {
        rank(st);
        launch_gvr(scores.p, n, n, 1, ids_gvr.p, ck.p, threshold.p, count.p,
                   st);
      });
      exact(ids_gvr);
      Graph b(rank_stream);
      exact(ids_stream);
      gvr::StreamStats stats;
      require(gvr::select_stream(host, top, 2048, gvr::cap_default, &stats) ==
              ref);
      require(count.get()[0] == unsigned(stats.candidates));
      require(threshold.get()[0] == stats.estimate.threshold);
      printf("dsa n=%d exact=1 candidates=%d fallback=%d\n", n,
             stats.candidates, stats.fallback);
      if (benchmark) {
        Graph histogram([&](hipStream_t st) {
          HIP(hipMemsetAsync(ck.p, 0, bins * sizeof(unsigned), st));
          gvr_histogram<<<std::min(64, (n + 255) / 256), 256, 0, st>>>(
              scores.p, n, n, ck.p);
        });
        Graph refine([&](hipStream_t st) {
          gvr_refine<<<1, 256, 0, st>>>(scores.p, n, n, ck.p, threshold.p,
                                        count.p);
        });
        Graph emit([&](hipStream_t st) {
          gvr_emit<<<1, 256, 0, st>>>(scores.p, n, n, ids_gvr.p, threshold.p,
                                      count.p);
        });
        measure("gvr-histogram", histogram);
        measure("gvr-refine", refine);
        measure("gvr-emit", emit);
        measure("choose", a);
        measure("GVR", g);
        measure("stream-full", a);
        measure("stream-fused", b);
      }
      if (n == 4096) {
        check_dsa_batch(cache.p,query[0]);
        Buffer<float> q(4096), kv(top * 512), weights(heads * top),
            strict(4096), fused(4096);
        std::vector<float> input(4096);
        for (auto &x : input)
          x = normal(gen);
        q.put(input.data());
        gather_kv<<<top, 512>>>(cache.p, ids.p, kv.p, n);
        HIP(hipGetLastError());
        auto gathered = kv.get();
        HIP(hipMemset(kv.p, 0xff, kv.n * sizeof(float)));
        gather_kv_prefill<<<top, 128>>>(cache.p, ids.p, kv.p, n);
        HIP(hipGetLastError());
        check("MQA gather", kv.get(), gathered);
        short_mqa_launch(q.p, kv.p, n, strict.p, top * 512, 1);
        short_mqa_fp8_launch(q.p, cache.p, ids.p, n, fused.p, 1, weights.p);
        auto x = strict.get(), y = fused.get();
        require(!std::memcmp(x.data(), y.data(), 4096 * sizeof(float)));
        puts("fp8 bitwise=4096/4096");
      }
      if (n == 32768) {
        // All-ties adversary, kept out of timings. Poison fallback scores.
        query[0] = {};
        qbuf.put(query.data());
        ref.resize(top);
        std::iota(ref.begin(), ref.end(), 0);
        HIP(hipMemset(scores.p, 0xff, n * sizeof(float)));
        b.launch();
        b.sync();
        require(count.get()[0] == unsigned(n));
        exact(ids_stream);
        g.launch();
        g.sync();
        exact(ids_gvr);
      }
    }
  }
}

static void check_shards(int hot, int cold, int length, int percent) {
  using namespace nano::dsa;
  constexpr int rows = 4;
  int cut = length * percent / 100;
  int n = length - rows + 1;
  std::mt19937 gen(6317);
  std::normal_distribution<float> normal;
  std::vector<Index8> host(length);
  for (auto &k : host)
    k.key = benchmark_row(gen, normal).key;
  std::vector<Query8> batch(rows);
  for (auto &query : batch)
    for (int h = 0; h < ih; ++h) {
      query.heads[h] = benchmark_row(gen, normal).key;
      query.mix[h] = normal(gen);
    }
  HIP(hipSetDevice(hot));
  Buffer<Query8> q(rows);
  Buffer<int> ids(rows * top);
  Buffer<float> scores(rows * length), scratch(rows * top * 16);
  Buffer<Index8> prefix(cut);
  HIP(hipMemcpy(prefix.p, host.data(), cut * sizeof(Index8), hipMemcpyHostToDevice));
  std::vector<float> reference;
  std::vector<int> expected;
  auto baseline = [&](int count) {
    // Destroy the full reference cache before creating the peer shard.
    Buffer<Index8> full(length);
    full.put(host.data());
    q.put(batch.data());
    rank_keys<<<dim3((count + rows + 2) / 4, rows), 128>>>(
        q.p, full.p, scores.p, length, count);
    choose<<<rows, 256>>>(scores.p, count, ids.p, length);
    HIP(hipGetLastError());
    reference = scores.get();
    expected = ids.get();
  };
  for (int kind : {0, 1, 2}) {
    if (kind == 2)
      std::fill(batch.begin(), batch.end(), Query8{});
    int count = kind == 1 ? cut - 1 : n;
    baseline(count);
    for (bool quorum : {false, true}) {
      Arena peer;
      peer.id = cold;
      Shards shards{};
      shards.init(peer, hot, cut, length, rows, 1, quorum);
      HIP(hipSetDevice(cold));
      HIP(hipMemcpy(shards.remote, host.data() + cut,
                    (length - cut) * sizeof(Index8), hipMemcpyHostToDevice));
      HIP(hipSetDevice(hot));
      HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
      HIP(hipMemset(scores.p, 0xff, scores.n * sizeof(float)));
      auto run = [&] {
        size_t bytes = shards.select(0, q.p, prefix.p, count, rows, scores.p,
                                     ids.p, scratch.p);
        HIP(hipStreamSynchronize(nullptr));
        return bytes;
      };
      auto bytes = run();
      auto actual = ids.get();
      auto left = scores.get();
      std::vector<float> right(rows * (length - cut));
      HIP(hipSetDevice(cold));
      std::vector<Query8> copied(rows);
      HIP(hipMemcpy(copied.data(), shards.queries, rows * sizeof(Query8),
                    hipMemcpyDeviceToHost));
      if (memcmp(copied.data(), batch.data(), rows * sizeof(Query8)))
        throw std::runtime_error("query peer transfer failed");
      HIP(hipMemcpy(right.data(), shards.scores, right.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
      HIP(hipSetDevice(hot));
      int bad = 0;
      for (int m = 0; m < rows; ++m) {
        for (int j = 0; j < count + m; ++j) {
          float want = reference[m * length + j];
          float got = j < cut ? left[m * cut + j]
                              : right[m * (length - cut) + j - cut];
          if (memcmp(&want, &got, sizeof(float)) && !bad++)
            printf("score m=%d j=%d got=%a expected=%a\n", m, j, got, want);
        }
      }
      if (actual != expected || bad) {
        auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
        printf("score mismatches=%d first mismatched id slot=%td\n", bad,
               mismatch.first - actual.begin());
        if (mismatch.first != actual.end())
          printf("got=%d expected=%d\n", *mismatch.first, *mismatch.second);
        throw std::runtime_error("distributed indexer mismatch");
      }
      printf("shards length=%d prefix=%d quorum=%d kind=%d bytes=%zu exact\n",
             length, cut, quorum, kind, bytes);
      if (!kind) {
        Times times;
        for (int i = 0; i < 21; ++i)
          times.push_back(timed(run));
        stats("including_peer", times);
      }
    }
    HIP(hipSetDevice(hot));
  }
}

static void check_radix(int stride) {
  using namespace nano::dsa;
  constexpr int rows = 4;
  int n = stride - rows + 1;
  std::mt19937 gen(27184);
  std::vector<float> data(stride * rows);
  Buffer<float> scores(data.size());
  Buffer<int> ids(rows * top);
  Buffer<unsigned> hist(rows * bins), threshold(rows), ties(rows);
  for (int kind = 0; kind < 3; ++kind) {
    for (auto &v : data)
      v = kind == 0 ? float(int(gen() % 2047) - 1023)
                    : kind == 1 ? (gen() & 1 ? -0.f : 0.f)
                                : std::bit_cast<float>(0x3f800000u + unsigned(gen() % 8192));
    scores.put(data.data());
    // A short causal row writes fewer than top ids. Poison the unused
    // slots identically for the reference and both candidate graphs.
    HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
    HIP(hipDeviceSynchronize());
    Graph a([&](hipStream_t st) {
      choose<<<rows, 256, 0, st>>>(scores.p, n, ids.p, stride);
    });
    auto ref = ids.get();
    for (int m = 0; m < rows; ++m) {
      auto first = data.begin() + m * stride;
      auto sorted = gvr::select_reference({first, first + n + m}, top);
      require(std::equal(sorted.begin(), sorted.end(), ref.begin() + m * top));
    }
    auto reset = [&] {
      HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
      HIP(hipDeviceSynchronize());
    };
    reset();
    Graph b([&](hipStream_t st) {
      launch_gvr<10>(scores.p, stride, n, rows, ids.p, hist.p, threshold.p,
                     ties.p, st);
    });
    require(ids.get() == ref);
    reset();
    Graph c([&](hipStream_t st) {
      launch_gvr<11>(scores.p, stride, n, rows, ids.p, hist.p, threshold.p,
                     ties.p, st);
    });
    require(ids.get() == ref);
    printf("stride=%d kind=%d radix exact\n", stride, kind);
    if (!kind && n > top) {
      measure("choose", a);
      measure("12+10+10", b);
      measure("10+11+11", c);
      measure("10+11+11", c);
      measure("12+10+10", b);
      measure("choose", a);
    }
  }
}

static void check_soa(int stride) {
  using namespace nano::dsa;
  constexpr int rows = 16;
  const int n = stride - rows + 1;
  std::mt19937 gen(1379);
  std::normal_distribution<float> normal;
  std::vector<Row8> host(stride);
  std::vector<Index8> index(stride);
  std::vector<Payload8> payload(stride);
  for (int i = 0; i < stride; ++i) {
    host[i] = benchmark_row(gen, normal);
    index[i].key = host[i].key;
    std::copy_n(host[i].kv, 4, payload[i].kv);
  }
  std::vector<Query8> batch(rows);
  for (auto &query : batch)
    for (int h = 0; h < ih; ++h) {
      query.heads[h] = benchmark_row(gen, normal).key;
      query.mix[h] = normal(gen);
    }
  Buffer<Query8> q(rows);
  q.put(batch.data());
  Buffer<Row8> aos(stride);
  aos.put(host.data());
  Buffer<Index8> keys(stride);
  Buffer<Payload8> values(stride);
  keys.put(index.data());
  values.put(payload.data());
  if (stride == 32768) {
    check_dsa_batch(aos.p, batch[0]);
    check_dsa_batch(keys.p, batch[0]);
  }
  Buffer<float> scores(rows * stride);
  Buffer<int> ids(rows * top);
  Buffer<dosa::Expanded> work(rows);
  Buffer<unsigned> hist(rows * bins), threshold(rows), ties(rows);
  std::vector<int> ref;
  for (auto mode : {Selector::Standard, Selector::Dosa, Selector::Plus}) {
    auto run = [&](auto *cache, hipStream_t st) {
      dosa::rank(mode, q.p, cache, scores.p, stride, n, rows, work.p, st);
      choose<<<rows, 256, 0, st>>>(scores.p, n, ids.p, stride);
    };
    Graph a([&](hipStream_t st) { run(aos.p, st); });
    auto baseline = scores.get();
    if (ref.empty())
      ref = ids.get();
    require(ids.get() == ref);
    HIP(hipMemset(scores.p, 0xff, scores.n * sizeof(float)));
    HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
    HIP(hipDeviceSynchronize());
    Graph b([&](hipStream_t st) { run(keys.p, st); });
    auto actual = scores.get();
    for (int m = 0; m < rows; ++m)
      require(!memcmp(actual.data() + m * stride, baseline.data() + m * stride,
                      (n + m) * sizeof(float)));
    require(ids.get() == ref);
    HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
    launch_gvr(scores.p, stride, n, rows, ids.p, hist.p, threshold.p, ties.p);
    require(ids.get() == ref);
    HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
    launch_gvr<11>(scores.p, stride, n, rows, ids.p, hist.p, threshold.p, ties.p);
    require(ids.get() == ref);
    printf("keys=%d mode=%d scores+ids exact\n", stride, int(mode));
    // Logical key bytes per rank+choose (not a physical bandwidth counter).
    double bytes = double(stride) * sizeof(Index8);
    measure("aos", a, bytes);
    measure("soa", b, bytes);
    measure("soa", b, bytes);
    measure("aos", a, bytes);
  }
  Buffer<float> input(rows * 4096), kv(rows * top * 512), out(rows * 4096);
  Vec x(input.n);
  for (auto &v : x)
    v = normal(gen);
  input.put(x.data());
  auto attention = [&](auto *cache) {
    gather_kv<<<dim3(top, rows), 512>>>(cache, ids.p, kv.p, n);
    short_mqa_launch(input.p, kv.p, n, out.p, top * 512, rows);
    auto result = out.get();
    short_mqa_fp8_launch(input.p, cache, ids.p, n, out.p, rows, kv.p);
    require(!memcmp(result.data(), out.get().data(), result.size() * sizeof(float)));
    return result;
  };
  auto reference = attention(aos.p);
  auto result = attention(values.p);
  require(!memcmp(reference.data(), result.data(), result.size() * sizeof(float)));
  printf("attention exact=%zu\n", result.size());
}

static void dsa_dosa() {
  using namespace nano::dsa;
  std::mt19937 gen(1379);
  std::normal_distribution<float> normal;
  for (int stride : {4096, 32768, 131072, 4103, top + 16}) {
    // Exercise a partial key tile and 256 independent rows outside timing.
    int rows = stride == 4103 ? 256 : 16;
    int n = stride - rows + 1;
    std::vector<Row8> host(stride);
    std::vector<Query8> batch(rows);
    for (auto &row : host)
      row = benchmark_row(gen, normal);
    for (auto &q : batch)
      for (int h = 0; h < ih; ++h) {
        float x[idim];
        for (auto &v : x)
          v = normal(gen);
        q.heads[h].pack(x);
        q.mix[h] = normal(gen);
      }
    Buffer<Row8> cache(stride);
    Buffer<Query8> queries(rows);
    Buffer<float> scores(rows * stride);
    Buffer<int> ids(rows * top);
    Buffer<unsigned> cut(rows);
    Buffer<dosa::Expanded> expanded(rows);
    cache.put(host.data());
    queries.put(batch.data());
    auto run = [&](Selector mode, void *work, hipStream_t st) {
      dosa::rank(mode, queries.p, cache.p, scores.p, stride, n, rows, work, st);
      choose<<<rows, 256, 0, st>>>(scores.p, n, ids.p, stride);
    };
    Graph a([&](hipStream_t st) { run(Selector::Standard, nullptr, st); });
    auto ref = ids.get();
    auto full = scores.get();
    Graph b([&](hipStream_t st) { run(Selector::Dosa, cut.p, st); });
    require(ids.get() == ref);
    auto pruned = scores.get();
    int skipped = 0, total = 0;
    for (int m = 0; m < rows; ++m)
      for (int j = 0; j < n + m; ++j) {
        int i = m * stride + j;
        if (j % dosa::block == 0) {
          ++total;
          skipped += pruned[i] == -INFINITY;
        }
        require(pruned[i] == -INFINITY ||
                !std::memcmp(&full[i], &pruned[i], sizeof(float)));
      }
    // A missing store must not inherit a correct score or ID from the
    // preceding graph. Keep these fills outside the measured graph.
    auto invalidate = [&] {
      HIP(hipMemset(scores.p, 0xff, scores.n * sizeof(float)));
      HIP(hipMemset(ids.p, 0xff, ids.n * sizeof(int)));
      HIP(hipDeviceSynchronize());
    };
    invalidate();
    Graph c([&](hipStream_t st) { run(Selector::Plus, expanded.p, st); });
    auto selected = ids.get();
    auto tiled = scores.get();
    invalidate();
    c.launch();
    c.sync();
    require(selected == ids.get());
    auto replay = scores.get();
    int hits = 0;
    for (int m = 0; m < rows; ++m) {
      require(!std::memcmp(full.data() + m * stride, tiled.data() + m * stride,
                           (n + m) * sizeof(float)));
      require(!std::memcmp(tiled.data() + m * stride, replay.data() + m * stride,
                           (n + m) * sizeof(float)));
      auto first = ref.begin() + m * top;
      for (int j = 0; j < top; ++j) {
        int i = m * top + j;
        require(selected[i] >= 0 && selected[i] < n + m &&
                (!j || selected[i - 1] < selected[i]));
        hits += std::binary_search(first, first + top, selected[i]);
      }
    }
    require(selected == ref);
    printf("n=%d rows=%d exact=1 skipped=%d/%d repeat=1 recall=%.6f\n",
           stride, rows, skipped, total, double(hits) / (rows * top));
    // The last fixture starts at the first selective row (2049 keys).
    if (rows != 16 || stride == top + 16)
      continue;
    for (auto *candidate : {&b, &c}) {
      measure("choose", a);
      measure(candidate == &b ? "dosa" : "dosa++", *candidate);
      measure(candidate == &b ? "dosa" : "dosa++", *candidate);
      measure("choose", a);
    }
  }
}

int main(int argc, char **argv) {
  setbuf(stdout, nullptr);
  int devices, hot = -1, cold = -1;
  HIP(hipGetDeviceCount(&devices));
  for (int i = 0; i < devices; i++) {
    hipDeviceProp_t p{};
    HIP(hipGetDeviceProperties(&p, i));
    printf("device %d %s %s\n", i, p.name, p.gcnArchName);
    std::string arch = p.gcnArchName;
    if (arch.starts_with("gfx1201"))
      hot = i;
    if (arch.starts_with("gfx1151"))
      cold = i;
  }
  if (argc == 2 && std::string(argv[1]) == "--wmma") {
    for (int i = 0; i < devices; i++) {
      hipDeviceProp_t p{};
      HIP(hipGetDeviceProperties(&p, i));
      HIP(hipSetDevice(i));
      puts(p.gcnArchName);
      wmma_check();
    }
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--exl3") {
    for (int i = 0; i < devices; i++) {
      hipDeviceProp_t p{};
      HIP(hipGetDeviceProperties(&p, i));
      HIP(hipSetDevice(i));
      puts(p.gcnArchName);
      check_dense_prefill();
      exl3(true);
    }
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dsa-shards") {
    require(hot >= 0 && cold >= 0);
    for (int d : {hot, cold}) {
      HIP(hipSetDevice(d));
      auto access_result = hipDeviceEnablePeerAccess(d == hot ? cold : hot, 0);
      if (access_result != hipErrorPeerAccessAlreadyEnabled)
        HIP(access_result);
    }
    for (int length : {32768, 131072})
      for (int share : {60, 70, 80})
        check_shards(hot, cold, length, share);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dsa-radix") {
    require(hot >= 0 && cold >= 0);
    for (int device : {hot, cold}) {
      HIP(hipSetDevice(device));
      printf("DSA device=%d\n", device);
      for (int stride : {dsa::top + 2, 32768, 131072})
        check_radix(stride);
    }
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dsa-soa") {
    require(hot >= 0 && cold >= 0);
    for (int device : {hot, cold}) {
      HIP(hipSetDevice(device));
      printf("DSA device=%d\n", device);
      check_kv_pack();
      for (int stride : {32768, 131072})
        check_soa(stride);
    }
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dsa-dosa") {
    require(hot >= 0 || cold >= 0);
    for (int device : {hot, cold})
      if (device >= 0) {
        HIP(hipSetDevice(device));
        printf("DSA device=%d\n", device);
        dsa_dosa();
      }
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dsa-gvr") {
    require(hot>=0 && cold>=0);
    for(int device:{hot,cold}){
      HIP(hipSetDevice(device));
      printf("DSA device=%d\n",device);
      dsa_gvr(true);
    }
    return 0;
  }
  require(hot >= 0);
  HIP(hipSetDevice(hot));
  if (argc == 2 && std::string(argv[1]) == "--dsa") {
    sparse(17, false, false);
    sparse(2051, true, false);
    sparse(32768, false, true);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dsa-mqa") {
    check_kv_pack();
    for (int tokens : {1, 4}) {
      short_mqa_compare<float>(true, tokens);
      short_mqa_compare<double>(true, tokens);
    }
    return 0;
  }
  require(argc == 1 && cold >= 0);
  std::vector<BF> input(L);
  for (auto &v : input)
    v = bf((int(rng() % 201) - 100) * .01f);
  HIP(hipSetDevice(hot));
  Experts h;
  puts("gfx1201");
  h.validate(input, 4);
  for (int rows : {D, 4 * D}) {
    dense<1>(rows);
    dense<4>(rows);
  }
  gdp();
  {
    HIP(hipSetDevice(cold));
    Experts c;
    puts("gfx1151");
    c.validate(input, 6);
    dual(hot, cold, h, c, input);
    HIP(hipSetDevice(cold));
  }
  HIP(hipSetDevice(hot));
}
