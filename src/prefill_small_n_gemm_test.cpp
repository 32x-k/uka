#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void hip_check(hipError_t st, int line) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "HIP error line %d: %s\n", line, hipGetErrorString(st));
        std::exit(2);
    }
}
#define HIP_CHECK(x) hip_check((x), __LINE__)

template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { HIP_CHECK(hipMalloc(&p, n * sizeof(T))); }
    Dev(const T* h, size_t n) : Dev(n) { HIP_CHECK(hipMemcpy(p, h, n * sizeof(T), hipMemcpyHostToDevice)); }
    Dev(const std::vector<T>& v) : Dev(v.data(), v.size()) {}
    Dev(const Dev&) = delete;
    ~Dev() { hipFree(p); }
};

bool dev_same_bits(const Dev<float>& a, const Dev<float>& b, size_t n, int T, int N, int K) {
    std::vector<float> ha(n), hb(n);
    HIP_CHECK(hipMemcpy(ha.data(), a.p, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hb.data(), b.p, n * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(ha.data() + i, hb.data() + i, sizeof(float)) != 0) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, ha.data() + i, sizeof(float));
            std::memcpy(&ub, hb.data() + i, sizeof(float));
            std::fprintf(stderr,
                         "MISMATCH T=%d N=%d K=%d flat=%zu row=%zu col=%zu bits=%08x/%08x value=%g/%g\n",
                         T, N, K, i, i / size_t(N), i % size_t(N), ua, ub, ha[i], hb[i]);
            return false;
        }
    }
    return true;
}

// Consecutive tokens in a verify batch must reproduce the scalar
// decode projection, including every FP32 accumulation and reduction.
bool run_flash_hc(int N, int K, hipStream_t stream) {
    std::mt19937 rng(N);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    std::vector<uint16_t> weights(size_t(N) * K);
    for (auto& v : weights) {
        const float val = dist(rng);
        uint32_t bits;
        std::memcpy(&bits, &val, sizeof(bits));
        v = bits >> 16;
    }
    std::vector<float> input(size_t(K) * 8);
    for (auto& v : input) v = dist(rng);
    Dev<uint16_t> w(weights);
    Dev<float> x(input), ref(8 * N), got(8 * N);
    for (int t = 0; t < 8; ++t)
        uka::kernels::launch_gemv(uka::TensorType::BF16, w.p, x.p + t * K, ref.p + t * N, N, K, stream);
    for (int T = 2; T <= 8; ++T) {
        HIP_CHECK(hipMemsetAsync(got.p, 0xa5, 8 * N * sizeof(float), stream));
        uka::kernels::launch_gemv_batch(uka::TensorType::BF16, w.p, x.p, got.p, N, K, T, stream);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        if (!dev_same_bits(ref, got, T * N, T, N, K)) return false;
    }
    return true;
}

bool run_case(int T, int N, int K, int seed, hipStream_t stream) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hw(size_t(N) * K), hx(size_t(T) * K);
    for (auto& v : hw) v = dist(rng);
    for (auto& v : hx) v = dist(rng);

    Dev<float> W(hw), X(hx);
    Dev<float> ref(size_t(T) * N), got(size_t(T) * N);
    HIP_CHECK(hipMemset(ref.p, 0xa5, size_t(T) * N * sizeof(float)));
    HIP_CHECK(hipMemset(got.p, 0x5a, size_t(T) * N * sizeof(float)));

    for (int t = 0; t < T; ++t) {
        uka::kernels::launch_gemv(uka::TensorType::F32, W.p, X.p + size_t(t) * K,
                                  ref.p + size_t(t) * N, N, K, stream);
    }
    uka::kernels::launch_gemm(uka::TensorType::F32, W.p, X.p, got.p, T, N, K, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    return dev_same_bits(ref, got, size_t(T) * N, T, N, K);
}

bool run_mix_hc(int T, hipStream_t stream) {
    constexpr int H = 2048, N = H * 4, K = 256;
    std::mt19937 rng(42 + T);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto data = [&](size_t n) {
        std::vector<float> values(n);
        for (float& v : values) v = dist(rng);
        return values;
    };
    if (T == 1) {
        std::vector<uint16_t> weights(N * K);
        for (auto& w : weights) w = (rng() & 0x807f) | ((120 + rng() % 6) << 7);
        Dev<uint16_t> w(weights);
        Dev<float> lo(data(K)), xn(data(N)), gate(N), ref(H), fused(N), got(H);
        uka::kernels::launch_gemv_bf16_exact(w.p, lo.p, gate.p, N, K, stream);
        uka::kernels::launch_gr_pre_gated(xn.p, gate.p, ref.p, H, 4, stream);
        uka::kernels::launch_mix_hc_decode(w.p, lo.p, xn.p, fused.p, got.p, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        return dev_same_bits(gate, fused, N, T, N, K) && dev_same_bits(ref, got, H, T, H, K);
    }
    Dev<float> w(data(N * K)), lo(data(T * K)), xn(data(T * N));
    Dev<float> gate(T * N), ref(T * H), got(T * H);
    HIP_CHECK(hipMemset(got.p, 0xff, T * H * sizeof(float)));
    uka::kernels::launch_gemm(uka::TensorType::F32, w.p, lo.p, gate.p, T, N, K, stream);
    uka::kernels::launch_gr_pre_gated_batch(xn.p, gate.p, ref.p, T, H, 4, stream, true);
    uka::kernels::launch_mix_hc_up_gr(w.p, lo.p, xn.p, got.p, T, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    return dev_same_bits(ref, got, T * H, T, H, K);
}

bool run_expert_exchange(int T, hipStream_t stream) {
    constexpr int H = 2560, hc = 4;
    const int n = T * H;
    std::mt19937 rng(341 + T);
    std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
    std::vector<float> x(n * hc), g(n * hc);
    for (float& v : x) v = dist(rng);
    for (float& v : g) v = dist(rng);
    Dev<float> xn(x), ref_gate(g), gate(g), ref(n), mixed(n);
    Dev<__half> half_ref(n), local(n);
    __half* host = nullptr;
    void* shared = nullptr;
    HIP_CHECK(hipHostMalloc(&host, (n + 2) * sizeof(__half), hipHostMallocMapped));
    HIP_CHECK(hipHostGetDevicePointer(&shared, host, 0));
    std::memset(static_cast<void*>(host), 0x5a, (n + 2) * sizeof(__half));
    auto* remote = static_cast<__half*>(shared) + 1;
    uka::kernels::launch_gr_pre_gated_batch(xn.p, ref_gate.p, ref.p, T, H, hc, stream);
    uka::kernels::launch_f32_to_fp16_batch(ref.p, half_ref.p, n, stream);
    uka::kernels::launch_gr_pre_gated_batch_fp16(xn.p, gate.p, mixed.p, local.p, remote, T, H, hc, stream);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<uint16_t> a(n), b(n);
    HIP_CHECK(hipMemcpy(a.data(), half_ref.p, n * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(b.data(), local.p, n * sizeof(__half), hipMemcpyDeviceToHost));
    const uint16_t guard = 0x5a5a;
    bool ok = a == b && !std::memcmp(a.data(), host + 1, n * sizeof(__half)) &&
              !std::memcmp(&guard, host, sizeof(guard)) && !std::memcmp(&guard, host + n + 1, sizeof(guard)) &&
              dev_same_bits(ref_gate, gate, n * hc, T, H * hc, 1) && dev_same_bits(ref, mixed, n, T, H, 1);
    if (!ok) std::fprintf(stderr, "expert exchange mismatch T=%d\n", T);
    HIP_CHECK(hipHostFree(host));
    return ok;
}

} // namespace

int main() {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    bool ok = run_flash_hc(320, 10240, stream) && run_flash_hc(10240, 320, stream);
    for (int T : {2, 4, 8, 16}) ok &= run_expert_exchange(T, stream);
    for (int T : {1, 16, 63, 64, 65, 1024}) ok &= run_mix_hc(T, stream);
    for (int T : {4, 5, 6, 8}) {
        for (int seed = 1; seed <= 2; ++seed) {
            ok &= run_case(T, 256, 2048, seed * 1000 + T, stream);
            ok &= run_case(T, 384, 2048, seed * 1500 + T, stream);
            ok &= run_case(T, 512, 2560, seed * 2000 + T, stream);
        }
    }
    HIP_CHECK(hipStreamDestroy(stream));
    if (!ok) return 1;
    std::printf("prefill small-N F32 GEMM/GEMV bit-exactness PASS\n");
    return 0;
}
