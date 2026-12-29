// GPU-resident token-histogram repeat-penalty sampling verification:
//  1. launch_hist_apply_ops reproduces the CPU sampler's last-128-token window counts
//     exactly (incl. sliding-window eviction and per-occurrence counts).
//  2. launch_apply_logit_bias produces bitwise-identical penalized logits to the CPU path.
//  3. Penalized launch_argmax_f32 returns the exact same token as the CPU argmax.
//  4. launch_gpu_sample_top_kp on penalized logits returns a token inside the exact
//     top-K/top-P support of the penalized distribution.
//  5. µs benchmark: GPU penalized pipeline vs the old 248K-logit D2H + CPU path.
#include "uka/qwen4_kernels.hpp"
#include "uka/lmhead_fused.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

namespace {

constexpr size_t kWindow = 128; // must match UkaEngine::kRepeatHistWindow

int g_fail = 0;
#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);       \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

// Exact copy of the host-side window-op generation in UkaEngine::hist_note_appended.
void host_note_appended(const std::vector<int32_t>& cached, size_t first, size_t count,
                        int vocab, std::vector<int32_t>& ops) {
    for (size_t j = first; j < first + count && j < cached.size(); ++j) {
        const int32_t add = cached[j];
        if (add >= 0 && add < vocab) { ops.push_back(add); ops.push_back(+1); }
        if (j >= kWindow) {
            const int32_t del = cached[j - kWindow];
            if (del >= 0 && del < vocab) { ops.push_back(del); ops.push_back(-1); }
        }
    }
}

// Exact copy of the CPU repeat-penalty application in sample_from_logits.
void cpu_penalty(std::vector<float>& logits, const std::vector<int32_t>& cached, int vocab,
                 float rp) {
    if (rp <= 1.0f || cached.empty()) return;
    const size_t n = cached.size();
    const size_t beg = (n > kWindow) ? (n - kWindow) : 0;
    for (size_t i = beg; i < n; ++i) {
        const int32_t tid = cached[i];
        if (tid >= 0 && tid < vocab) {
            logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
        }
    }
}

void cpu_ban(std::vector<float>& logits, const std::vector<uint8_t>& mask, float bp) {
    if (bp == 0.0f) return;
    const bool hard = std::isinf(bp);
    for (size_t i = 0; i < logits.size() && i < mask.size(); ++i) {
        if (mask[i]) logits[i] = hard ? -1e30f : (logits[i] + bp);
    }
}

int cpu_argmax(const std::vector<float>& logits) {
    int best = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = static_cast<int>(i); }
    }
    return best;
}

struct Gpu {
    uka::kernels::LmhPart* parts = nullptr;
    float*   logits = nullptr;
    float*   pen    = nullptr;
    uint32_t* hist  = nullptr;
    int32_t* ops    = nullptr;
    uint8_t* ban    = nullptr;
    int32_t* out    = nullptr;
    int vocab = 0;
};

bool gpu_alloc(Gpu& g, int vocab, int ops_cap) {
    g.vocab = vocab;
    return hipMalloc(&g.parts, uka::kernels::kArgmaxPartials * sizeof(*g.parts)) == hipSuccess &&
           hipMalloc(&g.logits, size_t(vocab) * 4) == hipSuccess &&
           hipMalloc(&g.pen, size_t(vocab) * 4) == hipSuccess &&
           hipMalloc(&g.hist, size_t(vocab) * 4) == hipSuccess &&
           hipMalloc(&g.ops, size_t(ops_cap) * 8) == hipSuccess &&
           hipMalloc(&g.ban, size_t(vocab)) == hipSuccess &&
           hipMalloc(&g.out, sizeof(int32_t)) == hipSuccess;
}

void gpu_free(Gpu& g) {
    hipFree(g.parts);
    hipFree(g.logits); hipFree(g.pen); hipFree(g.hist);
    hipFree(g.ops); hipFree(g.ban); hipFree(g.out);
}

// Replay with changing inputs. Winners span waves and the final partial tile.
bool check_argmax_graph() {
    using namespace uka::kernels;
    constexpr int n = 248077;
    Gpu g;
    if (!gpu_alloc(g, n, 1)) return false;
    hipStream_t stream;
    if (hipStreamCreate(&stream) != hipSuccess) return false;
    std::vector<float> x(n, -INFINITY);
    std::vector<uint8_t> mask(n);
    mask[37] = 1;
    if (hipMemcpy(g.ban, mask.data(), n, hipMemcpyHostToDevice) != hipSuccess) return false;
    for (float penalty : {-8.0f, -1e30f}) {
        hipGraph_t graph;
        hipGraphExec_t exec;
        if (hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) != hipSuccess) return false;
        launch_logits_argmax(g.logits, n, g.parts, g.out, stream, g.ban, penalty);
        if (hipStreamEndCapture(stream, &graph) != hipSuccess ||
            hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) return false;
        auto replay = [&](int expected) {
            int32_t got = -1;
            return hipMemcpy(g.logits, x.data(), n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                   hipGraphLaunch(exec, stream) == hipSuccess &&
                   hipStreamSynchronize(stream) == hipSuccess &&
                   hipMemcpy(&got, g.out, sizeof(got), hipMemcpyDeviceToHost) == hipSuccess &&
                   got == expected;
        };
        x[0] = NAN;
        x[7] = -1e30f;
        CHECK(replay(0));
        x[n - 1] = 0.0f;
        CHECK(replay(n - 1));
        x[333] = -0.0f;
        CHECK(replay(333));
        x[37] = 8.0f;
        CHECK(replay(penalty == -8.0f ? 37 : 333));
        x[2048] = x[50001] = INFINITY;
        CHECK(replay(2048));
        std::fill(x.begin(), x.end(), -INFINITY);
        CHECK(replay(0));
        CHECK(hipGraphExecDestroy(exec) == hipSuccess);
        CHECK(hipGraphDestroy(graph) == hipSuccess);
    }
    gpu_free(g);
    return hipStreamDestroy(stream) == hipSuccess;
}

// Drive the hist through the same op stream the engine produces, chunked like the engine.
void flush_ops(Gpu& g, const int32_t* ops, size_t n_pairs, hipStream_t ps) {
    if (n_pairs && n_pairs <= 2) {
        uka::kernels::launch_hist_apply_pair(g.hist, ops, int(n_pairs), ps);
        return;
    }
    constexpr int kCap = 8192;
    for (size_t off = 0; off < n_pairs; off += kCap) {
        const int n = static_cast<int>(std::min<size_t>(kCap, n_pairs - off));
        hipMemcpyAsync(g.ops, ops + 2 * off, size_t(n) * 8, hipMemcpyHostToDevice, ps);
        uka::kernels::launch_hist_apply_ops(g.hist, g.ops, n, ps);
    }
}

std::vector<uint32_t> expect_hist(const std::vector<int32_t>& cached, int vocab) {
    std::vector<uint32_t> h(vocab, 0);
    const size_t n = cached.size();
    const size_t beg = (n > kWindow) ? (n - kWindow) : 0;
    for (size_t i = beg; i < n; ++i) {
        const int32_t t = cached[i];
        if (t >= 0 && t < vocab) ++h[t];
    }
    return h;
}

bool run_case(int vocab, int n_hist, float rp, bool use_ban, std::mt19937_64& rng) {
    Gpu g;
    if (!gpu_alloc(g, vocab, 16384)) { std::fprintf(stderr, "hipMalloc failed\n"); return false; }
    hipStream_t ps;
    hipStreamCreate(&ps);

    // Token history: heavy duplicates so the window exercises counts > 1.
    std::vector<int32_t> cached;
    cached.reserve(n_hist);
    std::uniform_int_distribution<int32_t> small(0, 63);          // hot tokens -> repeats
    std::uniform_int_distribution<int32_t> any(0, vocab - 1);
    for (int i = 0; i < n_hist; ++i)
        cached.push_back((i % 3 == 0) ? small(rng) : any(rng));

    std::vector<float> h_logits(vocab);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (auto& v : h_logits) v = nd(rng);

    std::vector<uint8_t> h_ban(vocab, 0);
    float bp = 0.0f;
    if (use_ban) {
        bp = -8.0f;
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (int i = 0; i < vocab; ++i) h_ban[i] = (u(rng) < 0.02f) ? 1 : 0;
    }

    // Upload inputs; feed history through the op queue in app-style chunks.
    hipMemcpyAsync(g.logits, h_logits.data(), size_t(vocab) * 4, hipMemcpyHostToDevice, ps);
    if (use_ban) hipMemcpyAsync(g.ban, h_ban.data(), size_t(vocab), hipMemcpyHostToDevice, ps);
    hipMemsetAsync(g.hist, 0, size_t(vocab) * 4, ps);
    std::vector<int32_t> ops;
    for (size_t off = 0; off < cached.size();) {
        // Single-token append, then chunks, then a one-token window slide.
        const size_t n = off && off + 1 < cached.size() ? std::min<size_t>(37, cached.size() - off - 1) : 1;
        ops.clear();
        host_note_appended(cached, off, n, vocab, ops);
        flush_ops(g, ops.data(), ops.size() / 2, ps);
        off += n;
    }
    hipStreamSynchronize(ps);

    // 1. Histogram contents == last-128 window counts.
    std::vector<uint32_t> d_hist(vocab);
    hipMemcpy(d_hist.data(), g.hist, size_t(vocab) * 4, hipMemcpyDeviceToHost);
    const auto want_hist = expect_hist(cached, vocab);
    CHECK(d_hist == want_hist);

    // 2. Penalized logits bitwise equal to CPU.
    std::vector<float> want = h_logits;
    cpu_ban(want, h_ban, bp);
    cpu_penalty(want, cached, vocab, rp);
    uka::kernels::launch_apply_logit_bias(g.logits, g.pen, vocab,
                                          use_ban ? g.ban : nullptr, bp, g.hist, rp, ps);
    std::vector<float> got(vocab);
    hipMemcpyAsync(got.data(), g.pen, size_t(vocab) * 4, hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);
    int n_mismatch = 0;
    for (int i = 0; i < vocab; ++i) {
        if (std::memcmp(&got[i], &want[i], 4) != 0 && !(got[i] == want[i])) {
            if (++n_mismatch <= 5)
                std::fprintf(stderr, "  logits[%d]: gpu=%.9g cpu=%.9g (hist=%u)\n",
                             i, got[i], want[i], d_hist[i]);
        }
    }
    CHECK(n_mismatch == 0);

    // 3. Penalized argmax exact match — both the hist-aware kernel and the fast
    //    multi-block stats argmax over pre-penalized logits (the path the engine uses).
    const int want_am = cpu_argmax(want);
    uka::kernels::launch_argmax_f32(g.logits, vocab, g.out, ps,
                                    use_ban ? g.ban : nullptr, bp, g.hist, rp);
    int32_t gpu_am = -1;
    hipMemcpyAsync(&gpu_am, g.out, 4, hipMemcpyDeviceToHost, ps);
    uka::kernels::launch_gpu_argmax_fast(g.pen, g.out, vocab, ps);
    int32_t gpu_am_fast = -1;
    hipMemcpyAsync(&gpu_am_fast, g.out, 4, hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);
    CHECK(gpu_am == want_am);
    CHECK(gpu_am_fast == want_am);
    uka::kernels::launch_logits_argmax(g.logits, vocab, g.parts, g.out, ps,
                                       use_ban ? g.ban : nullptr, bp, g.hist, rp);
    int32_t multi = -1;
    CHECK(hipMemcpyAsync(&multi, g.out, 4, hipMemcpyDeviceToHost, ps) == hipSuccess);
    CHECK(hipStreamSynchronize(ps) == hipSuccess);
    CHECK(multi == want_am);

    // 4. Top-K/Top-P sample on penalized logits lands inside the exact kept set.
    const int K = std::min(40, vocab);
    const double top_p = 0.9, temp = 0.7;
    std::vector<std::pair<float, int>> top;
    top.reserve(vocab);
    for (int i = 0; i < vocab; ++i) top.push_back({want[i], i});
    std::partial_sort(top.begin(), top.begin() + K, top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    top.resize(K);
    const double inv_t = 1.0 / temp;
    const double max_l = top[0].first;
    double sum = 0.0;
    std::vector<double> probs(K);
    for (int i = 0; i < K; ++i) { probs[i] = std::exp(double(top[i].first - max_l) * inv_t); sum += probs[i]; }
    double cum = 0.0;
    size_t keep = K;
    for (int i = 0; i < K; ++i) {
        cum += probs[i] / sum;
        if (cum >= top_p) { keep = i + 1; break; }
    }
    uka::kernels::launch_gpu_sample_top_kp(g.pen, g.out, vocab, float(temp), K, float(top_p), 12345, ps);
    int32_t smp = -1;
    hipMemcpyAsync(&smp, g.out, 4, hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);
    bool in_set = false;
    for (size_t i = 0; i < keep; ++i) in_set |= (top[i].second == smp);
    CHECK(smp >= 0 && smp < vocab && in_set);

    // Same raw draws and history as the independent host sort. Include a
    // non-power-of-two vocabulary and both full and truncated support.
    uka::sampling::Candidate* scratch = nullptr;
    if (hipMalloc(&scratch, size_t(vocab) * 2 * sizeof(*scratch)) != hipSuccess) {
        hipStreamDestroy(ps);
        gpu_free(g);
        return false;
    }
    auto compare = [&](const uka::SamplingParams& params, uint64_t bits) {
        int32_t expected = uka::sampling::sample(h_logits, cached, params, bits);
        int32_t actual = -2;
        CHECK(uka::kernels::launch_gpu_sample(g.logits, g.out, vocab, params, bits, g.hist, scratch, ps));
        CHECK(hipMemcpyAsync(&actual, g.out, sizeof(actual), hipMemcpyDeviceToHost, ps) == hipSuccess);
        CHECK(hipStreamSynchronize(ps) == hipSuccess);
        CHECK(actual == expected);
    };
    uka::SamplingParams params{.temperature = .8f, .top_p = .9f, .top_k = 0,
        .min_p = .001f, .presence_penalty = -.5f, .frequency_penalty = .25f,
        .repetition_penalty = rp, .seed = 42};
    std::mt19937_64 draws(params.seed);
    compare(params, draws());
    for (int k : {1, 37, 128, 129}) {
        params.top_k = k;
        compare(params, draws());
    }
    params = {.temperature = 1, .top_p = 1, .top_k = 0};
    std::fill(h_logits.begin(), h_logits.end(), 0);
    CHECK(hipMemsetAsync(g.logits, 0, size_t(vocab) * sizeof(float), ps) == hipSuccess);
    compare(params, UINT64_MAX);
    params.top_k = 40;
    compare(params, UINT64_MAX);
    compare(params, 0);
    std::fill(h_logits.begin(), h_logits.end(), -INFINITY);
    h_logits[1] = NAN;
    CHECK(hipMemcpyAsync(g.logits, h_logits.data(), size_t(vocab) * sizeof(float),
                         hipMemcpyHostToDevice, ps) == hipSuccess);
    compare(params, draws());
    h_logits[0] = h_logits.back() = INFINITY;
    CHECK(hipMemcpyAsync(g.logits, h_logits.data(), size_t(vocab) * sizeof(float),
                         hipMemcpyHostToDevice, ps) == hipSuccess);
    compare(params, draws());
    hipFree(scratch);
    hipStreamDestroy(ps);
    gpu_free(g);
    return g_fail == 0;
}

void bench(int vocab) {
    Gpu g;
    if (!gpu_alloc(g, vocab, 8192)) return;
    hipStream_t ps;
    hipStreamCreate(&ps);
    std::vector<float> h(vocab, 0.5f);
    hipMemcpyAsync(g.logits, h.data(), size_t(vocab) * 4, hipMemcpyHostToDevice, ps);
    hipMemsetAsync(g.hist, 0, size_t(vocab) * 4, ps);
    const int32_t ops[4] = {1, +1, 2, +1};
    hipMemcpyAsync(g.ops, ops, sizeof(ops), hipMemcpyHostToDevice, ps);
    hipStreamSynchronize(ps);

    float* h_pin = nullptr;
    hipHostMalloc(&h_pin, size_t(vocab) * 4, hipHostMallocDefault);

    auto time_us = [&](auto fn, int iters) {
        fn(); hipStreamSynchronize(ps);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        hipStreamSynchronize(ps);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    };
    const double us_bias   = time_us([&] {
        uka::kernels::launch_hist_apply_ops(g.hist, g.ops, 2, ps);
        uka::kernels::launch_apply_logit_bias(g.logits, g.pen, vocab, nullptr, 0.0f, g.hist, 1.1f, ps);
    }, 200);
    const double us_sample = time_us([&] {
        uka::kernels::launch_gpu_sample_top_kp(g.pen, g.out, vocab, 0.7f, 40, 0.9f, 7, ps);
    }, 100);
    const double us_d2h    = time_us([&] {
        hipMemcpyAsync(h_pin, g.logits, size_t(vocab) * 4, hipMemcpyDeviceToHost, ps);
    }, 100);
    const double us_amax   = time_us([&] {
        uka::kernels::launch_argmax_f32(g.logits, vocab, g.out, ps, nullptr, 0.0f, g.hist, 1.1f);
    }, 200);
    const double us_amaxf  = time_us([&] {
        uka::kernels::launch_gpu_argmax_fast(g.pen, g.out, vocab, ps);
    }, 200);

    std::fprintf(stderr,
        "[bench V=%d] hist_ops+bias=%.1f us | top_kp=%.1f us | 1-blk argmax=%.1f us | fast argmax=%.1f us | old D2H=%.1f us\n",
        vocab, us_bias, us_sample, us_amax, us_amaxf, us_d2h);
    hipHostFree(h_pin);
    hipStreamDestroy(ps);
    gpu_free(g);
}

} // namespace

int main() {
    CHECK(check_argmax_graph());
    std::mt19937_64 rng(0x554B41);
    struct { int vocab, hist; float rp; bool ban; } cases[] = {
        { 517,   300, 1.1f, false}, // partial last tile
        {1024,   300, 1.1f, false},
        {1024,   300, 1.3f, true },
        {248320, 1000, 1.1f, false},
        {248320, 5000, 1.1f, true },
        {248320, 128,  2.0f, false}, // window exactly full
        {248320, 60,   1.5f, false}, // window not yet full
    };
    for (const auto& c : cases) {
        const int before = g_fail;
        CHECK(run_case(c.vocab, c.hist, c.rp, c.ban, rng));
        std::fprintf(stderr, "case V=%d hist=%d rp=%.2f ban=%d: %s\n",
                     c.vocab, c.hist, c.rp, int(c.ban), (g_fail == before) ? "OK" : "FAIL");
    }
    bench(248320);
    std::fprintf(stderr, "%s\n", g_fail == 0 ? "ALL PASS" : "FAILURES");
    return g_fail == 0 ? 0 : 1;
}
