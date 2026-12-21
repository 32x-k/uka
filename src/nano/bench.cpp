#include "kernels.hpp"
#include "dsa_gpu.hpp"
#include "exl3_checkpoint.hpp"
#include "exl3_kernels.hpp"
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
  if (!benchmark)
    return;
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
  if (argc == 2 && std::string(argv[1]) == "--exl3") {
    for (int i = 0; i < devices; i++) {
      hipDeviceProp_t p{};
      HIP(hipGetDeviceProperties(&p, i));
      HIP(hipSetDevice(i));
      puts(p.gcnArchName);
      exl3(true);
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
