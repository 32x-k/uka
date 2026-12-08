// Fused router16 score+top-K bit-exactness test (T = 1..8):
// compares one fused launch against the production per-token
// gemv_f32_router_kernel sequence plus router_top10_batch_kernel.
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int H = 2560;
constexpr int NE = 512;
constexpr int TOPK = 10;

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

bool same_bits(const float* a, const float* b, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, sizeof(float)) != 0) {
            std::fprintf(stderr, "MISMATCH %s @%zu: bits=%08x/%08x value=%g/%g\n",
                         what, i, *reinterpret_cast<const uint32_t*>(a + i),
                         *reinterpret_cast<const uint32_t*>(b + i), a[i], b[i]);
            return false;
        }
    }
    return true;
}

bool same_bits(const int32_t* a, const int32_t* b, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "MISMATCH %s @%zu: %d vs %d\n", what, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

template <typename T>
bool dev_same(const Dev<T>& a, const Dev<T>& b, size_t n, const char* what) {
    std::vector<T> ha(n), hb(n);
    HIP_CHECK(hipMemcpy(ha.data(), a.p, n * sizeof(T), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hb.data(), b.p, n * sizeof(T), hipMemcpyDeviceToHost));
    return same_bits(ha.data(), hb.data(), n, what);
}

bool run_case(int T, int seed, bool zero, hipStream_t stream) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.035f, 0.035f);
    std::vector<float> hw(size_t(NE) * H), hx(size_t(T) * H);
    for (auto& v : hw) v = zero ? 0.0f : dist(rng);
    for (auto& v : hx) v = zero ? 0.0f : dist(rng);
    if (!zero && (seed & 1)) {
        for (int t = 0; t < T; ++t) {
            hx[size_t(t) * H + (seed * 37 + t * 11) % H] = 0.0f;
            hw[size_t((seed * 13 + t * 7) % NE) * H + (seed * 37 + t * 11) % H] = 0.0f;
        }
    }

    Dev<float> W(hw), x(hx);
    Dev<float> ref_logits(size_t(T) * NE), got_logits(size_t(T) * NE);
    Dev<int32_t> ref_ids(size_t(T) * TOPK), got_ids(size_t(T) * TOPK);
    Dev<float> ref_w(size_t(T) * TOPK), got_w(size_t(T) * TOPK);
    Dev<unsigned> ctr(1);
    HIP_CHECK(hipMemset(ctr.p, 0, sizeof(unsigned)));
    HIP_CHECK(hipMemset(ref_logits.p, 0xa5, size_t(T) * NE * sizeof(float)));
    HIP_CHECK(hipMemset(got_logits.p, 0x5a, size_t(T) * NE * sizeof(float)));

    for (int t = 0; t < T; ++t) {
        uka::kernels::launch_gemv(uka::TensorType::F32, W.p, x.p + size_t(t) * H,
                                  ref_logits.p + size_t(t) * NE, NE, H, stream);
    }
    uka::kernels::launch_router_top10_batch(ref_logits.p, ref_ids.p, ref_w.p, T, NE, TOPK, stream);
    uka::kernels::launch_router16_fused(W.p, x.p, got_logits.p, got_ids.p, got_w.p, ctr.p, T, TOPK, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    bool ok = true;
    ok &= dev_same(ref_logits, got_logits, size_t(T) * NE, "logits");
    ok &= dev_same(ref_ids, got_ids, size_t(T) * TOPK, "ids");
    ok &= dev_same(ref_w, got_w, size_t(T) * TOPK, "weights");

    // The ticket is self-clearing: replaying the same fused kernel in a HIP
    // Graph must reproduce the first launch without any host-side reset.
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    uka::kernels::launch_router16_fused(W.p, x.p, got_logits.p, got_ids.p, got_w.p, ctr.p, T, TOPK, stream);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 2; ++i) HIP_CHECK(hipGraphLaunch(exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));

    ok &= dev_same(ref_logits, got_logits, size_t(T) * NE, "graph logits");
    ok &= dev_same(ref_ids, got_ids, size_t(T) * TOPK, "graph ids");
    ok &= dev_same(ref_w, got_w, size_t(T) * TOPK, "graph weights");
    unsigned host_ctr = 1;
    HIP_CHECK(hipMemcpy(&host_ctr, ctr.p, sizeof(unsigned), hipMemcpyDeviceToHost));
    if (host_ctr != 0) {
        std::fprintf(stderr, "MISMATCH counter: %u (expected self-cleared 0)\n", host_ctr);
        ok = false;
    }
    if (!ok) std::fprintf(stderr, "case T=%d seed=%d zero=%d failed\n", T, seed, int(zero));
    return ok;
}

} // namespace

int main() {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    bool ok = true;
    for (int T = 1; T <= 8; ++T) {
        for (int seed = 1; seed <= 3; ++seed) ok &= run_case(T, seed * 101 + T, false, stream);
        ok &= run_case(T, 991 + T, true, stream);
    }
    HIP_CHECK(hipStreamDestroy(stream));
    if (!ok) return 1;
    std::printf("router16 fused bit-exactness PASS\n");
    return 0;
}
