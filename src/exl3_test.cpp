#include "uka/exl3.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>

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
  explicit Device(const std::vector<T> &v) : Device(v.size()) {
    check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  Device(const Device &) = delete;
  ~Device() { hipFree(p); }
};

bool run(int n, int k, int bits, Exl3Codebook cb, bool bench) {
  std::mt19937 rng(137 + n + bits);
  std::vector<uint16_t> packed(size_t(n) * k / 16 * bits);
  for (auto &p : packed)
    p = rng();
  std::vector<_Float16> suh(k), svh(n), x(64 * k);
  for (auto &s : suh)
    s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f);
  for (auto &s : svh)
    s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f);
  for (auto &v : x)
    v = (int(rng() % 2049) - 1024) / (1024.f * std::sqrt(float(k)));
  Exl3Matrix w{packed.data(), suh.data(), svh.data(),       n, k, uint8_t(bits),
               false,         cb,         packed.size() * 2};
  auto dense = exl3_dequantize(w);
  if (dense.size() != size_t(n) * k)
    return false;
  std::vector<float> ref(64 * n);
  std::vector<float> xf(x.begin(), x.end());
  for (int m = 0; m < 64; ++m)
    for (int i = 0; i < n; ++i) {
      double dot = 0;
      for (int j = 0; j < k; ++j)
        dot += double(xf[m * k + j]) * dense[i * k + j];
      ref[m * n + i] = dot;
    }
  Device<uint16_t> dw(packed);
  Device<_Float16> du(suh), dv(svh), dx(x), scratch(64 * k);
  Device<float> dy(64 * n);
  w.trellis = dw.p;
  w.suh = du.p;
  w.svh = dv.p;
  hipEvent_t start, stop;
  check(hipEventCreate(&start));
  check(hipEventCreate(&stop));
  bool ok = true;
  for (int m : {1, 4, 8, 16, 64}) {
    auto kernel = m <= 8 ? launch_exl3_gemv_f16 : launch_exl3_gemm_wmma;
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
    ok &= cosine > 0.999999 && err < 0.005;
    printf("N=%d K=%d bits=%d cb=%d M=%d max_abs=%.8g cosine=%.10f", n, k, bits,
           int(cb), m, err, cosine);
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
} // namespace

int main() {
  int count;
  check(hipGetDeviceCount(&count));
  for (int d = 0; d < count; ++d) {
    hipDeviceProp_t props;
    check(hipGetDeviceProperties(&props, d));
    if (strncmp(props.gcnArchName, "gfx1201", 7))
      continue;
    check(hipSetDevice(d));
    printf("%s (%s)\n", props.name, props.gcnArchName);
    bool ok = true;
    for (auto cb : {Exl3Codebook::MCG, Exl3Codebook::ThreeInst})
      ok &= run(128, 128, 3, cb, false);
    for (int n : {2560, 640})
      for (int bits : {2, 3})
        ok &= run(n, 2560, bits, Exl3Codebook::MUL1, true);
    puts(ok ? "PASS" : "FAIL");
    return !ok;
  }
  fprintf(stderr, "gfx1201 device unavailable\n");
  return 1;
}
