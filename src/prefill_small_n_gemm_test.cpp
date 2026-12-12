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

} // namespace

int main() {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    bool ok = true;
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
