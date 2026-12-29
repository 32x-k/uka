// Fused LM-head + exact argmax bit-exactness test:
//   launch_lmhead_argmax (UKA_Q8, T in {1,2,4,6,8,9,15,16}) must pick exactly the
//   same token as the unfused pipeline
//     launch_gemv/launch_gemm -> launch_apply_logit_bias -> launch_gpu_argmax_fast
//   for random weights, forced exact ties, ban_mask, and repeat_penalty > 1.
//   launch_exl3_lmhead_argmax is checked the same way (m in {1,2,4,8}, plus a
//   split-trellis case where it must return hipErrorNotSupported).
//   The 6-bit verification path covers 2..16 rows against eight-row slices.
//   Ends with a us benchmark of fused vs unfused pipelines.
#include "uka/exl3.hpp"
#include "uka/lmhead_fused.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);       \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

void check_hip(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template <class T> struct Device {
    T* p{};
    explicit Device(size_t count) { check_hip(hipMalloc(&p, count * sizeof(T))); }
    Device(const void* host, size_t count) : Device(count) {
        check_hip(hipMemcpy(p, host, count * sizeof(T), hipMemcpyHostToDevice));
    }
    explicit Device(const std::vector<T>& v) : Device(v.data(), v.size()) {}
    Device(const Device&) = delete;
    ~Device() { hipFree(p); }
};

uint16_t f32_to_f16_bits(float f) {
    _Float16 h = _Float16(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// UKA_Q8 host buffer: int8 qs[N*K] followed by fp16 scales[N*(K/32)].
std::vector<uint8_t> build_uka_q8(int N, int K, std::mt19937_64& rng) {
    std::vector<uint8_t> w(size_t(N) * K + size_t(N) * (K / 32) * 2);
    int8_t* qs = reinterpret_cast<int8_t*>(w.data());
    uint16_t* sc = reinterpret_cast<uint16_t*>(w.data() + size_t(N) * K);
    for (size_t i = 0; i < size_t(N) * K; ++i)
        qs[i] = int8_t(int(rng() % 256) - 128);
    for (size_t i = 0; i < size_t(N) * (K / 32); ++i)
        sc[i] = f32_to_f16_bits(0.004f + float(rng() % 1000) * 1e-5f);
    return w;
}

// Copy a whole quantized weight row (qs + scales) to another row — used to
// force exact ties.
void copy_uka_q8_row(std::vector<uint8_t>& w, int N, int K, int dst, int src) {
    std::memcpy(w.data() + size_t(dst) * K, w.data() + size_t(src) * K, K);
    uint16_t* sc = reinterpret_cast<uint16_t*>(w.data() + size_t(N) * K);
    std::memcpy(sc + size_t(dst) * (K / 32), sc + size_t(src) * (K / 32), (K / 32) * 2);
}

// One UKA_Q8 case: unfused pipeline vs fused kernel, all T rows compared.
// Returns false if this case had mismatches.
bool uka_case(int N, int K, int T, const std::vector<uint8_t>& w_h,
              const std::vector<float>& x_h, const uint8_t* ban_h, float bp,
              const uint32_t* hist_h, float rp, hipStream_t ps) {
    const int before = g_fail;
    Device<uint8_t> d_w(w_h.data(), w_h.size());
    Device<float> d_x(x_h);
    Device<float> d_logits(size_t(T) * N), d_pen(size_t(T) * N);
    Device<int32_t> d_ref(T), d_out(T);
    Device<uint8_t> d_ban(N);
    Device<uint32_t> d_hist(N);
    const uint8_t* ban = nullptr;
    const uint32_t* hist = nullptr;
    if (ban_h) {
        check_hip(hipMemcpy(d_ban.p, ban_h, N, hipMemcpyHostToDevice));
        ban = d_ban.p;
    }
    if (hist_h && rp > 1.0f) {
        check_hip(hipMemcpy(d_hist.p, hist_h, size_t(N) * 4, hipMemcpyHostToDevice));
        hist = d_hist.p;
    }
    // Unfused reference: same kernels the engine's graph/fallback path uses.
    if (T == 1)
        uka::kernels::launch_gemv(uka::TensorType::UKA_Q8, d_w.p, d_x.p, d_logits.p, N, K, ps);
    else
        uka::kernels::launch_gemm(uka::TensorType::UKA_Q8, d_w.p, d_x.p, d_logits.p, T, N, K, ps);
    for (int t = 0; t < T; ++t) {
        uka::kernels::launch_apply_logit_bias(d_logits.p + size_t(t) * N, d_pen.p + size_t(t) * N,
                                              N, ban, bp, hist, rp, ps);
        uka::kernels::launch_gpu_argmax_fast(d_pen.p + size_t(t) * N, d_ref.p + t, N, ps);
    }
    // Fused path: penalties live inside the projection epilogue.
    bool ok = uka::kernels::launch_lmhead_argmax(uka::TensorType::UKA_Q8, d_w.p, d_x.p,
                                               T, N, K, ban, bp, hist, rp, d_out.p, ps);
    CHECK(ok);
    std::vector<int32_t> ref(T), out(T);
    check_hip(hipMemcpyAsync(ref.data(), d_ref.p, T * 4, hipMemcpyDeviceToHost, ps));
    check_hip(hipMemcpyAsync(out.data(), d_out.p, T * 4, hipMemcpyDeviceToHost, ps));
    check_hip(hipStreamSynchronize(ps));
    for (int t = 0; t < T; ++t) {
        if (ref[t] != out[t])
            std::fprintf(stderr, "  row %d: ref=%d fused=%d\n", t, ref[t], out[t]);
        CHECK(ref[t] == out[t]);
    }
    return g_fail == before;
}

void run_uka_q8(std::mt19937_64& rng) {
    hipStream_t ps;
    check_hip(hipStreamCreate(&ps));
    std::normal_distribution<float> nd(0.0f, 0.05f);

    // 1. Random weights/activations, no penalties, all kernel families.
    {
        const int N = 248320, K = 2560;
        auto w = build_uka_q8(N, K, rng);
        for (int T : {1, 2, 4, 6, 8, 9, 15, 16}) {
            std::vector<float> x(size_t(T) * K);
            for (auto& v : x) v = nd(rng);
            const int before = g_fail;
            uka_case(N, K, T, w, x, nullptr, 0.0f, nullptr, 1.0f, ps);
            std::fprintf(stderr, "uka_q8 random N=%d T=%d: %s\n", N, T,
                         g_fail == before ? "OK" : "FAIL");
        }
    }

    // 2. Forced exact ties: duplicate the argmax winner's row into a lower and
    //    a higher row index — lowest index must win.
    {
        const int N = 4096, K = 256;
        auto w = build_uka_q8(N, K, rng);
        std::vector<float> x(K);
        for (auto& v : x) v = nd(rng);
        // Find the current winner via the unfused path.
        Device<uint8_t> d_w(w);
        Device<float> d_x(x);
        Device<float> d_logits(N), d_pen(N);
        Device<int32_t> d_am(1);
        uka::kernels::launch_gemv(uka::TensorType::UKA_Q8, d_w.p, d_x.p, d_logits.p, N, K, ps);
        uka::kernels::launch_gpu_argmax_fast(d_logits.p, d_am.p, N, ps);
        int32_t am = -1;
        check_hip(hipMemcpy(&am, d_am.p, 4, hipMemcpyDeviceToHost));
        check_hip(hipStreamSynchronize(ps));
        CHECK(am >= 0 && am < N);
        int lo = std::max(0, am - 1000), hi = std::min(N - 1, am + 1000);
        copy_uka_q8_row(w, N, K, hi, am);
        copy_uka_q8_row(w, N, K, lo, am);
        for (int T : {1, 4, 8}) {
            std::vector<float> xt(size_t(T) * K);
            for (int t = 0; t < T; ++t)
                std::copy(x.begin(), x.end(), xt.begin() + size_t(t) * K);
            const int before = g_fail;
            uka_case(N, K, T, w, xt, nullptr, 0.0f, nullptr, 1.0f, ps);
            std::fprintf(stderr, "uka_q8 tie N=%d T=%d (want %d): %s\n", N, T, lo,
                         g_fail == before ? "OK" : "FAIL");
        }
    }

    // 3. ban_mask + repeat_penalty > 1 with a real token histogram.
    {
        const int N = 248320, K = 2560;
        auto w = build_uka_q8(N, K, rng);
        std::vector<uint8_t> ban(N, 0);
        std::vector<uint32_t> hist(N, 0);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (int i = 0; i < N; ++i) {
            if (u(rng) < 0.02f) ban[i] = 1;                 // ~5k banned tokens
            if (u(rng) < 0.01f) hist[i] = 1 + rng() % 4;    // counts > 1 -> iterate
        }
        // Make the bias actually matter: seed a hot cluster of likely winners.
        for (int i = 0; i < 64; ++i) hist[i] = 3;
        for (int T : {1, 4, 8}) {
            std::vector<float> x(size_t(T) * K);
            for (auto& v : x) v = nd(rng);
            const int before = g_fail;
            uka_case(N, K, T, w, x, ban.data(), -8.0f, hist.data(), 1.15f, ps);
            std::fprintf(stderr, "uka_q8 ban+rp N=%d T=%d: %s\n", N, T,
                         g_fail == before ? "OK" : "FAIL");
        }
        // hist present but rp == 1 must be a no-op (engine may pass rp <= 1).
        std::vector<float> x(size_t(4) * K);
        for (auto& v : x) v = nd(rng);
        const int before = g_fail;
        uka_case(N, K, 4, w, x, nullptr, 0.0f, hist.data(), 1.0f, ps);
        std::fprintf(stderr, "uka_q8 hist-only-rp1 T=4: %s\n",
                     g_fail == before ? "OK" : "FAIL");
    }

    // 4. Unsupported tensor type must return false (engine falls back).
    {
        const int N = 256, K = 256;
        auto w = build_uka_q8(N, K, rng);
        std::vector<float> x(K, 0.1f);
        Device<uint8_t> d_w(w);
        Device<float> d_x(x);
        Device<int32_t> d_out(1);
        bool ok = uka::kernels::launch_lmhead_argmax(uka::TensorType::BF16, d_w.p, d_x.p,
                                                   1, N, K, nullptr, 0.0f, nullptr, 1.0f,
                                                   d_out.p, ps);
        CHECK(!ok);
        std::fprintf(stderr, "uka_q8 unsupported-type fallback: %s\n",
                     g_fail == 0 ? "OK" : "FAIL");
    }
    check_hip(hipStreamDestroy(ps));
}

// EXL3 fused argmax: reference = launch_exl3_gemv_f16 -> bias -> argmax.
bool exl3_case(uka::Exl3Matrix w, const std::vector<float>& x_h, int m,
               const uint8_t* ban_h, float bp, const uint32_t* hist_h, float rp,
               hipStream_t ps, bool verify = false) {
    const int before = g_fail;
    const int N = w.rows, K = w.cols;
    std::vector<_Float16> xh(x_h.begin(), x_h.end());
    Device<_Float16> dx(xh), d_scr(size_t(m) * K);
    Device<float> d_logits(size_t(m) * N), d_pen(size_t(m) * N);
    Device<int32_t> d_ref(m), d_out(m);
    Device<uint8_t> d_ban(N);
    Device<uint32_t> d_hist(N);
    const uint8_t* ban = nullptr;
    const uint32_t* hist = nullptr;
    if (ban_h) {
        check_hip(hipMemcpy(d_ban.p, ban_h, N, hipMemcpyHostToDevice));
        ban = d_ban.p;
    }
    if (hist_h && rp > 1.0f) {
        check_hip(hipMemcpy(d_hist.p, hist_h, size_t(N) * 4, hipMemcpyHostToDevice));
        hist = d_hist.p;
    }
    // The unfused verify projection is issued in slices of at most eight.
    for (int off = 0; off < m; off += 8)
        check_hip(uka::launch_exl3_gemv_f16(w, dx.p + off * K, d_logits.p + off * N,
                                            d_scr.p, std::min(8, m - off), ps));
    for (int t = 0; t < m; ++t) {
        uka::kernels::launch_apply_logit_bias(d_logits.p + size_t(t) * N, d_pen.p + size_t(t) * N,
                                              N, ban, bp, hist, rp, ps);
        uka::kernels::launch_gpu_argmax_fast(d_pen.p + size_t(t) * N, d_ref.p + t, N, ps);
    }
    hipError_t e = verify
        ? uka::launch_exl3_verify_argmax(w, dx.p, d_scr.p, m, ban, bp, hist, rp, d_out.p, ps)
        : uka::launch_exl3_lmhead_argmax(w, dx.p, m, ban, bp, hist, rp, d_out.p, ps);
    if (e != hipSuccess) {
        std::fprintf(stderr, "  exl3 fused returned %s (expected success)\n",
                     hipGetErrorString(e));
        CHECK(false);
        return false;
    }
    std::vector<int32_t> ref(m), out(m);
    check_hip(hipMemcpyAsync(ref.data(), d_ref.p, m * 4, hipMemcpyDeviceToHost, ps));
    check_hip(hipMemcpyAsync(out.data(), d_out.p, m * 4, hipMemcpyDeviceToHost, ps));
    check_hip(hipStreamSynchronize(ps));
    for (int t = 0; t < m; ++t) {
        if (ref[t] != out[t])
            std::fprintf(stderr, "  row %d: ref=%d fused=%d\n", t, ref[t], out[t]);
        CHECK(ref[t] == out[t]);
    }
    return g_fail == before;
}

void run_exl3(std::mt19937_64& rng) {
    hipStream_t ps;
    check_hip(hipStreamCreate(&ps));

    int device;
    hipDeviceProp_t prop{};
    check_hip(hipGetDevice(&device));
    check_hip(hipGetDeviceProperties(&prop, device));
    const bool verify_supported = !std::strncmp(prop.gcnArchName, "gfx1201", 7) &&
                                  !std::getenv("UKA_SPLITS");

    // rows/128 >= 160 -> pick_splits returns 1 (z == 1) so the fused kernel runs.
    for (int bits_x2 : {12, 16}) {
        const int N = 20480, K = 2560;
        std::vector<uint16_t> packed(size_t(N) * K / 32 * bits_x2);
        for (auto& v : packed) v = uint16_t(rng());
        std::vector<_Float16> suh(K), svh(N);
        for (auto& s : suh) s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f);
        for (auto& s : svh)
            s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f) / std::sqrt(float(K));
        uka::Exl3Matrix host{packed.data(), suh.data(), svh.data(), N, K,
                             uint8_t(bits_x2 / 2), bool(bits_x2 % 2),
                             uka::Exl3Codebook::MUL1, packed.size() * 2};
        Device<uint16_t> dt(packed);
        Device<_Float16> du(suh), dv(svh);
        uka::Exl3Matrix w = host;
        w.trellis = dt.p; w.suh = du.p; w.svh = dv.p;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::vector<uint8_t> ban(N, 0);
        std::vector<uint32_t> hist(N, 0);
        for (int i = 0; i < N; ++i) {
            if (u(rng) < 0.02f) ban[i] = 1;
            if (u(rng) < 0.01f) hist[i] = 1 + rng() % 4;
        }
        for (int m : {1, 2, 4, 8}) {
            std::vector<float> x(size_t(m) * K);
            for (auto& v : x) v = nd(rng);
            const int before = g_fail;
            exl3_case(w, x, m, nullptr, 0.0f, nullptr, 1.0f, ps);
            std::fprintf(stderr, "exl3 random N=%d m=%d: %s\n", N, m,
                         g_fail == before ? "OK" : "FAIL");
        }
        for (int m : {1, 4}) {
            std::vector<float> x(size_t(m) * K);
            for (auto& v : x) v = nd(rng);
            const int before = g_fail;
            exl3_case(w, x, m, ban.data(), -8.0f, hist.data(), 1.15f, ps);
            std::fprintf(stderr, "exl3 ban+rp N=%d m=%d: %s\n", N, m,
                         g_fail == before ? "OK" : "FAIL");
        }
        if (bits_x2 == 12 && verify_supported) {
            auto draw = rng;
            for (int m = 2; m <= 16; ++m) {
                std::vector<float> x(size_t(m) * K);
                for (auto& v : x) v = nd(draw);
                exl3_case(w, x, m, nullptr, 0.0f, nullptr, 1.0f, ps, true);
                exl3_case(w, x, m, ban.data(), -8.0f, hist.data(), 1.15f, ps, true);
                std::fill(x.begin(), x.end(), 0.f);
                exl3_case(w, x, m, nullptr, 0.0f, nullptr, 1.0f, ps, true);
            }
        }
    }

    // Small matrix -> pick_splits > 1 -> launch must return hipErrorNotSupported
    // and the caller falls back to the unfused path (checked on m=2 rows).
    {
        const int N = 1280, K = 2560, bits_x2 = 12;
        std::vector<uint16_t> packed(size_t(N) * K / 32 * bits_x2);
        for (auto& v : packed) v = uint16_t(rng());
        std::vector<_Float16> suh(K), svh(N);
        for (auto& s : suh) s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f);
        for (auto& s : svh)
            s = (rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f) / std::sqrt(float(K));
        uka::Exl3Matrix host{packed.data(), suh.data(), svh.data(), N, K,
                             uint8_t(bits_x2 / 2), bool(bits_x2 % 2),
                             uka::Exl3Codebook::MUL1, packed.size() * 2};
        Device<uint16_t> dt(packed);
        Device<_Float16> du(suh), dv(svh);
        uka::Exl3Matrix w = host;
        w.trellis = dt.p; w.suh = du.p; w.svh = dv.p;
        std::vector<_Float16> xh(2 * K, _Float16(0.5f));
        Device<_Float16> dx(xh);
        Device<int32_t> d_out(2);
        hipError_t e = uka::launch_exl3_lmhead_argmax(w, dx.p, 2, nullptr, 0.0f,
                                                    nullptr, 1.0f, d_out.p, ps);
        CHECK(e == hipErrorNotSupported);
        Device<_Float16> rotated(2 * K);
        CHECK(uka::launch_exl3_verify_argmax(w, dx.p, rotated.p, 2, nullptr, 0.0f,
                                             nullptr, 1.0f, d_out.p, ps) == hipErrorNotSupported);
        check_hip(hipGetLastError()); // clear sticky error
        std::fprintf(stderr, "exl3 split-trellis fallback: %s\n",
                     e == hipErrorNotSupported ? "OK" : "FAIL");
    }
    check_hip(hipStreamDestroy(ps));
}

// us benchmark: fused pipeline (projection+argmax, no logits traffic) vs the
// unfused pipeline (projection -> bias -> argmax) at the real vocab size.
void bench(std::mt19937_64& rng) {
    const int N = 248320, K = 2560;
    hipStream_t ps;
    check_hip(hipStreamCreate(&ps));
    auto w = build_uka_q8(N, K, rng);
    Device<uint8_t> d_w(w);
    Device<float> d_logits(size_t(16) * N), d_pen(size_t(16) * N);
    Device<int32_t> d_out(16);
    Device<uint8_t> d_ban(N);
    Device<uint32_t> d_hist(N);
    check_hip(hipMemset(d_ban.p, 0, N));
    check_hip(hipMemset(d_hist.p, 0, size_t(N) * 4));
    std::normal_distribution<float> nd(0.0f, 0.05f);

    auto time_us = [&](auto fn, int iters) {
        fn();
        check_hip(hipStreamSynchronize(ps));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        check_hip(hipStreamSynchronize(ps));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    };

    for (int T : {1, 2, 4, 8, 16}) {
        std::vector<float> x(size_t(T) * K);
        for (auto& v : x) v = nd(rng);
        Device<float> d_x(x);
        const double fused = time_us([&] {
            uka::kernels::launch_lmhead_argmax(uka::TensorType::UKA_Q8, d_w.p, d_x.p,
                                               T, N, K, d_ban.p, -8.0f, d_hist.p,
                                               1.15f, d_out.p, ps);
        }, 30);
        const double unfused = time_us([&] {
            if (T == 1)
                uka::kernels::launch_gemv(uka::TensorType::UKA_Q8, d_w.p, d_x.p,
                                          d_logits.p, N, K, ps);
            else
                uka::kernels::launch_gemm(uka::TensorType::UKA_Q8, d_w.p, d_x.p,
                                          d_logits.p, T, N, K, ps);
            for (int t = 0; t < T; ++t) {
                uka::kernels::launch_apply_logit_bias(d_logits.p + size_t(t) * N,
                                                      d_pen.p + size_t(t) * N, N,
                                                      d_ban.p, -8.0f, d_hist.p, 1.15f, ps);
                uka::kernels::launch_gpu_argmax_fast(d_pen.p + size_t(t) * N,
                                                     d_out.p + t, N, ps);
            }
        }, 30);
        std::fprintf(stderr,
                     "[bench UKA_Q8 N=%d T=%2d] fused=%.1f us  unfused=%.1f us  "
                     "logits write+read saved=%.1f MB\n",
                     N, T, fused, unfused, double(T) * N * 8 / 1048576.0);
    }
    check_hip(hipStreamDestroy(ps));
}

} // namespace

int main() {
    int count = 0;
    check_hip(hipGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "no HIP device\n");
        return 1;
    }
    std::mt19937_64 rng(0x4C6D48);
    CHECK(uka::kernels::reserve_lmhead_argmax_ws(248320, 16));
    run_uka_q8(rng);
    run_exl3(rng);
    bench(rng);
    std::fprintf(stderr, "%s\n", g_fail == 0 ? "ALL PASS" : "FAILURES");
    return g_fail == 0 ? 0 : 1;
}
