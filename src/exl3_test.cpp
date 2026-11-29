#include "uka/exl3.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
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

bool run_matrix(Exl3Matrix w, std::mt19937 &rng, bool bench,
                std::initializer_list<int> batches, bool wmma8,
                bool checkpoint) {
  int k = w.cols, n = w.rows;
  std::vector<_Float16> x(64 * k);
  for (auto &v : x)
    v = (int(rng() % 2049) - 1024) / (1024.f * std::sqrt(float(k)));
  auto dense = exl3_dequantize(w);
  if (dense.size() != size_t(n) * k)
    return false;
  int max_m = *std::max_element(batches.begin(), batches.end());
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
  Device<_Float16> du(w.suh, k), dv(w.svh, n), dx(x), scratch(64 * k);
  Device<float> dy(64 * n);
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
  for (int m : batches) {
    auto kernel = m < 8 || (m == 8 && !wmma8) ? launch_exl3_gemv_f16
                                              : launch_exl3_gemm_wmma;
    auto launch = [&] { check(kernel(w, dx.p, dy.p, scratch.p, m, nullptr)); };
    launch();
    std::vector<float> out(m * n);
    check(hipMemcpy(out.data(), dy.p, out.size() * 4, hipMemcpyDeviceToHost));
    double xx = 0, yy = 0, xy = 0, err = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      double a = ref[i], b = out[i];
      xx += a * a;
      yy += b * b;
      xy += a * b;
      err = std::max(err, std::abs(a - b));
    }
    double cosine = xy / std::sqrt(xx * yy);
    if (rdna4 && w.cb == Exl3Codebook::MUL1 && m >= 16)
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
         std::initializer_list<int> batches = {1, 4, 8, 16, 64},
         bool wmma8 = false) {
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
  return run_matrix(w, rng, bench, batches, wmma8, false);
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

bool run_moe(const Exl3Expert *real = nullptr) {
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
    auto add = [&](int n, const std::vector<float> &input, Exl3Matrix &matrix) {
      auto upload = [&](Exl3Matrix host) {
        auto &w = weights.emplace_back(std::make_unique<Projection>(host));
        matrix = w->matrix;
        return reference(host, input);
      };
      if (real)
        return upload(matrix);
      int k = input.size();
      std::vector<uint16_t> packed(size_t(n) * k / 8);
      std::vector<_Float16> u(k), v(n);
      for (auto &a : packed)
        a = rng();
      for (auto &a : u)
        a = (rng() % 2 ? 1 : -1) * (0.75f + (rng() % 5) * 0.125f);
      for (auto &a : v)
        a = (rng() % 2 ? 1 : -1) * (0.75f + (rng() % 5) * 0.125f) /
            std::sqrt(float(k));
      Exl3Matrix host = {
          packed.data(), u.data(),           v.data(),         n, k, 2,
          false,         Exl3Codebook::MUL1, packed.size() * 2};
      return upload(host);
    };
    auto &expert = experts.emplace_back();
    if (real)
      expert = *real;
    auto g = add(ffn, xf, expert.gate), u = add(ffn, xf, expert.up);
    for (int i = 0; i < ffn; ++i)
      g[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
    auto down = add(hidden, g, expert.down);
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
} // namespace

int main() {
  int count;
  check(hipGetDeviceCount(&count));
  bool found_primary = false, ok = true;
  const char *ckpt_dir = "/path/to/models/Qwen3.8-Flash-Next-exl3";

  for (int d = 0; d < count; ++d) {
    hipDeviceProp_t props;
    check(hipGetDeviceProperties(&props, d));
    bool primary = !strncmp(props.gcnArchName, "gfx1201", 7);
    if (!primary && strncmp(props.gcnArchName, "gfx1151", 7))
      continue;
    check(hipSetDevice(d));
    printf("Device %d: %s (%s)\n", d, props.name, props.gcnArchName);
    if (!access(ckpt_dir, R_OK))
      ok &= run_checkpoint(ckpt_dir);
    for (int rate : {8, 12})
      ok &= run(256, 256, rate, Exl3Codebook::MUL1, true, {1, 8, 16, 17, 64},
                true);
    if (primary) {
      found_primary = true;
      for (auto cb : {Exl3Codebook::MCG, Exl3Codebook::ThreeInst})
        ok &= run(128, 128, 6, cb, false);
      for (int n : {2560, 640})
        for (int rate : {4, 6})
          ok &= run(n, 2560, rate, Exl3Codebook::MUL1, true);
      for (int rate : {3, 5, 7})
        ok &= run(640, 2560, rate, Exl3Codebook::MUL1, true, {1, 8, 16});
    }
    // Exercise the partial WMMA tile as well as the 16-token tiled kernel.
    ok &= run(128, 256, 5, Exl3Codebook::MUL1, true, {1, 8, 16, 17, 64}, true);
    ok &= run_moe();
  }
  if (!found_primary)
    fprintf(stderr, "gfx1201 device unavailable\n");
  puts(ok && found_primary ? "PASS" : "FAIL");
  return !(ok && found_primary);
}
