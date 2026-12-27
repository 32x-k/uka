// GDN batch-Verify fusion unit test (T = 2..16):
//   Bit-exact A/B of the fused kernels vs the current multi-kernel sequences.
//   GGUF mode: gdn_verify_prep + gdn_verify_step_norm vs
//     launch_gdn_chunk_conv_silu_l2 + launch_gdn_chunk_alpha_beta_gate +
//     launch_gdn_chunk_step_out_norm (+ the snapshot D2D copies).
//   EXL3 mode: same fused kernels vs per-token launch_gdn_conv_silu_l2 +
//     launch_gdn_fused_ab_gate_batch + expand_qk + memcpy2d +
//     per-token launch_gdn_step_out_norm.
//   Compared outputs: conv_state, h (packed / expanded), gate, beta, qkv_save,
//   y_out, recurrent state — all must be bitwise identical.
#include "engine_mix.hpp"
#include "spec_rollback.hpp"
#include "uka/exl3.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace uka;

namespace {

constexpr int C    = 10240; // packed qkv width
constexpr int S    = 128;   // head dim
constexpr int HK   = 16;    // k/q head groups
constexpr int HV   = 48;    // v heads
constexpr int V    = 6144;  // h_v * S
constexpr int H    = 2560;  // hidden
constexpr int QK   = S * HK;          // 2048
constexpr int CEXP = 3 * V;           // 18432
constexpr float kEps = 1e-6f;

int g_fail = 0;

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
    void copy_from(const Dev<T>& o, size_t n, hipStream_t stream) {
        HIP_CHECK(hipMemcpyAsync(p, o.p, n * sizeof(T), hipMemcpyDeviceToDevice, stream));
    }
};

// Per-row (128-elem) mismatch histogram for a single token row of an expanded
// [q|k|v] buffer — for debugging only.
void row_hist(const char* name, const Dev<float>& a, const Dev<float>& b, size_t t, int hv, int S) {
    const size_t n = size_t(3) * hv * S;
    std::vector<float> ha(n), hb(n);
    HIP_CHECK(hipMemcpy(ha.data(), a.p + t * n, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hb.data(), b.p + t * n, n * sizeof(float), hipMemcpyDeviceToHost));
    std::fprintf(stderr, "  ROWHIST %s t=%zu:", name, t);
    for (int r = 0; r < 3 * hv; ++r) {
        int cnt = 0;
        float md = 0;
        for (int d = 0; d < S; ++d) {
            const size_t i = size_t(r) * S + d;
            if (std::memcmp(&ha[i], &hb[i], sizeof(float)) != 0) {
                ++cnt;
                md = std::max(md, std::fabs(ha[i] - hb[i]));
            }
        }
        if (cnt) std::fprintf(stderr, " r%d:%d(%.3g)", r, cnt, md);
    }
    std::fprintf(stderr, "\n");
}

// Bitwise compare device buffer vs device buffer; returns true if identical.
bool cmp_dev(const char* name, const Dev<float>& a, const Dev<float>& b, size_t n) {
    std::vector<float> ha(n), hb(n);
    HIP_CHECK(hipMemcpy(ha.data(), a.p, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hb.data(), b.p, n * sizeof(float), hipMemcpyDeviceToHost));
    size_t bad = 0, first = n, maxi = n;
    float maxd = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&ha[i], &hb[i], sizeof(float)) != 0) {
            if (first == n) first = i;
            ++bad;
            const float d = std::fabs(ha[i] - hb[i]);
            if (d > maxd) { maxd = d; maxi = i; }
        }
    }
    if (bad) {
        std::fprintf(stderr, "  MISMATCH %-10s: %zu/%zu elems differ (first @%zu: %g vs %g, max|d|=%g @%zu: %g vs %g)\n",
                     name, bad, n, first, ha[first], hb[first], maxd, maxi, ha[maxi], hb[maxi]);
        return false;
    }
    return true;
}

struct Inputs {
    std::vector<float> qkv, conv_w, conv0, state0, z, norm, dt, sa, wa, wb, xab, alpha, beta;
    Dev<float> *d_qkv, *d_cw, *d_z, *d_norm, *d_dt, *d_sa, *d_wa, *d_wb, *d_xab, *d_alpha, *d_beta;
};

Inputs gen_inputs(int T, std::mt19937& rng) {
    auto uni = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        std::uniform_real_distribution<float> d(lo, hi);
        for (auto& x : v) x = d(rng);
        return v;
    };
    Inputs in;
    in.qkv    = uni(size_t(T) * C, -2.0f, 2.0f);
    in.conv_w = uni(size_t(C) * 4, -0.5f, 0.5f);
    in.conv0  = uni(size_t(C) * 3, -1.0f, 1.0f);
    in.state0 = uni(size_t(HV) * S * S, -0.5f, 0.5f);
    in.z      = uni(size_t(T) * V, -2.0f, 2.0f);
    in.norm   = uni(S, 0.5f, 1.5f);
    in.dt     = uni(HV, -1.0f, 1.0f);
    in.sa     = uni(HV, -2.0f, -0.01f);
    const float is = 1.0f / std::sqrt(float(H));
    in.wa     = uni(size_t(HV) * H, -is, is);
    in.wb     = uni(size_t(HV) * H, -is, is);
    in.xab    = uni(size_t(T) * H, -1.0f, 1.0f);
    in.alpha  = uni(size_t(T) * HV, -2.0f, 2.0f);
    in.beta   = uni(size_t(T) * HV, -2.0f, 2.0f);
    in.d_qkv   = new Dev<float>(in.qkv);
    in.d_cw    = new Dev<float>(in.conv_w);
    in.d_z     = new Dev<float>(in.z);
    in.d_norm  = new Dev<float>(in.norm);
    in.d_dt    = new Dev<float>(in.dt);
    in.d_sa    = new Dev<float>(in.sa);
    in.d_wa    = new Dev<float>(in.wa);
    in.d_wb    = new Dev<float>(in.wb);
    in.d_xab   = new Dev<float>(in.xab);
    in.d_alpha = new Dev<float>(in.alpha);
    in.d_beta  = new Dev<float>(in.beta);
    return in;
}

void free_inputs(Inputs& in) {
    delete in.d_qkv; delete in.d_cw; delete in.d_z; delete in.d_norm; delete in.d_dt;
    delete in.d_sa; delete in.d_wa; delete in.d_wb; delete in.d_xab; delete in.d_alpha;
    delete in.d_beta;
}

bool test_gguf(int T, const Inputs& in, hipStream_t st) {
    const size_t tc = size_t(T) * C, thv = size_t(T) * HV, tv = size_t(T) * V;
    // Reference: existing multi-kernel sequence (in-place on slot 0).
    Dev<float> conv_r(in.conv0), h_r(tc), alpha_r(in.alpha), beta_r(in.beta), gate_r(thv);
    Dev<float> state_r(in.state0), y_r(tv);
    kernels::launch_gdn_chunk_conv_silu_l2(conv_r.p, conv_r.p, in.d_qkv->p, in.d_cw->p, h_r.p, T, C, HK, S, kEps, st);
    kernels::launch_gdn_chunk_alpha_beta_gate(alpha_r.p, in.d_dt->p, in.d_sa->p, beta_r.p, gate_r.p, T, HV, st);
    kernels::launch_gdn_chunk_step_out_norm(state_r.p, state_r.p, h_r.p, gate_r.p, beta_r.p, in.d_z->p,
                                            in.d_norm->p, y_r.p, T, C, HK, HV, S, kEps, st);
    // Fused + Parity-Pool out-of-place: prep/step_norm read the immutable base
    // (conv_i/state_i) and write the scratch slot (conv_f/state_f).
    Dev<float> conv_i(in.conv0), conv_f(size_t(C) * 3), conv0_ref(in.conv0), h_f(tc), gate_f(thv), beta_f(thv);
    Dev<float> state_i(in.state0), state_f(size_t(HV) * S * S), state0_ref(in.state0), y_f(tv), qkv_sav(tc);
    Dev<unsigned> ctr(HV);
    kernels::launch_gdn_verify_prep(conv_i.p, conv_f.p, in.d_qkv->p, in.d_cw->p, qkv_sav.p, h_f.p, nullptr,
                                    alpha_r.p /*same raw alpha (read-only)*/, in.d_beta->p,
                                    nullptr, nullptr, nullptr, 0,
                                    in.d_dt->p, in.d_sa->p, gate_f.p, beta_f.p, ctr.p,
                                    T, C, HK, HV, kEps, false, st);
    kernels::launch_gdn_verify_step_norm(state_i.p, state_f.p, h_f.p, h_f.p + QK, h_f.p + 2 * QK, C, HK,
                                         gate_f.p, beta_f.p, in.d_z->p, in.d_norm->p, y_f.p,
                                         ctr.p, T, HV, S, kEps, st);
    HIP_CHECK(hipStreamSynchronize(st));
    bool ok = true;
    ok &= cmp_dev("conv", conv_r, conv_f, size_t(C) * 3);
    ok &= cmp_dev("h", h_r, h_f, tc);
    ok &= cmp_dev("gate", gate_r, gate_f, thv);
    ok &= cmp_dev("beta", beta_r, beta_f, thv);
    ok &= cmp_dev("y", y_r, y_f, tv);
    ok &= cmp_dev("state", state_r, state_f, size_t(HV) * S * S);
    ok &= cmp_dev("qkv_sav", *in.d_qkv, qkv_sav, tc);
    // The base slots must stay bit-identical (immutable for the replay).
    ok &= cmp_dev("conv_base", conv_i, conv0_ref, size_t(C) * 3);
    ok &= cmp_dev("state_base", state_i, state0_ref, size_t(HV) * S * S);
    return ok;
}

bool test_exl3(int T, const Inputs& in, hipStream_t st) {
    const size_t tc = size_t(T) * C, thv = size_t(T) * HV, tv = size_t(T) * V;
    // Reference: per-token kernels exactly as verify_tokens_batch_exl3.
    Dev<float> conv_r(in.conv0), h_r(tc), beta_r(thv), gate_r(thv), exp_r(size_t(T) * CEXP);
    Dev<float> state_r(in.state0), y_r(tv);
    kernels::launch_gdn_fused_ab_gate_batch(in.d_wa->p, in.d_wb->p, in.d_dt->p, in.d_sa->p,
                                            in.d_xab->p, beta_r.p, gate_r.p, HV, H, T, st);
    for (int t = 0; t < T; ++t) {
        kernels::launch_gdn_conv_silu_l2(conv_r.p, conv_r.p, in.d_qkv->p + size_t(t) * C, in.d_cw->p,
                                         h_r.p + size_t(t) * C, C, HK, S, kEps, st);
    }
    launch_exl3_expand_qk_batch(h_r.p, exp_r.p, HK, HV, S, T, C, size_t(CEXP), st);
    HIP_CHECK(hipMemcpy2DAsync(exp_r.p + 2 * V, size_t(CEXP) * sizeof(float), h_r.p + 2 * QK,
                               size_t(C) * sizeof(float), size_t(V) * sizeof(float), T,
                               hipMemcpyDeviceToDevice, st));
    for (int t = 0; t < T; ++t) {
        kernels::launch_gdn_step_out_norm(state_r.p, state_r.p,
                                          exp_r.p + size_t(t) * CEXP,
                                          exp_r.p + size_t(t) * CEXP + V,
                                          h_r.p + size_t(t) * C + 2 * QK,
                                          gate_r.p + size_t(t) * HV,
                                          beta_r.p + size_t(t) * HV,
                                          in.d_z->p + size_t(t) * V,
                                          in.d_norm->p, y_r.p + size_t(t) * V,
                                          HV, HV, S, kEps, st);
    }
    // Fused + Parity-Pool out-of-place: prep/step_norm read the immutable base
    // (conv_i/state_i) and write the scratch slot (conv_f/state_f).
    Dev<float> conv_i(in.conv0), conv_f(size_t(C) * 3), conv0_ref(in.conv0), gate_f(thv), beta_f(thv), exp_f(size_t(T) * CEXP);
    Dev<float> state_i(in.state0), state_f(size_t(HV) * S * S), state0_ref(in.state0), y_f(tv), qkv_sav(tc);
    Dev<unsigned> ctr(HV);
    kernels::launch_gdn_verify_prep(conv_i.p, conv_f.p, in.d_qkv->p, in.d_cw->p, qkv_sav.p, nullptr, exp_f.p,
                                    nullptr, nullptr,
                                    in.d_wa->p, in.d_wb->p, in.d_xab->p, H,
                                    in.d_dt->p, in.d_sa->p, gate_f.p, beta_f.p, ctr.p,
                                    T, C, HK, HV, kEps, true, st);
    kernels::launch_gdn_verify_step_norm(state_i.p, state_f.p, exp_f.p, exp_f.p + V, exp_f.p + 2 * V,
                                         size_t(CEXP), HV,
                                         gate_f.p, beta_f.p, in.d_z->p, in.d_norm->p, y_f.p,
                                         ctr.p, T, HV, S, kEps, st);
    HIP_CHECK(hipStreamSynchronize(st));
    bool ok = true;
    ok &= cmp_dev("conv", conv_r, conv_f, size_t(C) * 3);
    if (!cmp_dev("exp", exp_r, exp_f, size_t(T) * CEXP)) {
        row_hist("exp", exp_r, exp_f, 0, HV, S);
        row_hist("exp", exp_r, exp_f, size_t(T - 1), HV, S);
        ok = false;
    }
    ok &= cmp_dev("gate", gate_r, gate_f, thv);
    ok &= cmp_dev("beta", beta_r, beta_f, thv);
    ok &= cmp_dev("y", y_r, y_f, tv);
    ok &= cmp_dev("state", state_r, state_f, size_t(HV) * S * S);
    ok &= cmp_dev("qkv_sav", *in.d_qkv, qkv_sav, tc);
    // The base slots must stay bit-identical (immutable for the replay).
    ok &= cmp_dev("conv_base", conv_i, conv0_ref, size_t(C) * 3);
    ok &= cmp_dev("state_base", state_i, state0_ref, size_t(HV) * S * S);
    return ok;
}

bool test_decode(const Inputs& in, bool exl3, hipStream_t st) {
    Dev<float> cr(in.conv0), cf(in.conv0), sr(in.state0), sf(in.state0);
    Dev<float> hr(C), hf(C), er(2 * V), br(HV), bf(HV), gr(HV), gf(HV), yr(V), yf(V);
    Dev<unsigned> ctr(HV);
    kernels::launch_gdn_conv_silu_l2(cr.p, cr.p, in.d_qkv->p, in.d_cw->p, hr.p, C, HK, S, kEps, st);
    kernels::launch_gdn_fused_ab_gate(in.d_wa->p, in.d_wb->p, in.d_dt->p, in.d_sa->p,
                                     in.d_xab->p, br.p, gr.p, HV, H, st);
    if (exl3) launch_exl3_expand_qk(hr.p, er.p, HK, HV, S, st);
    kernels::launch_gdn_step_out_norm(sr.p, sr.p, exl3 ? er.p : hr.p,
        exl3 ? er.p + V : hr.p + QK, hr.p + 2 * QK, gr.p, br.p,
        in.d_z->p, in.d_norm->p, yr.p, exl3 ? HV : HK, HV, S, kEps, st);
    kernels::launch_gdn_verify_prep(cf.p, cf.p, in.d_qkv->p, in.d_cw->p,
        nullptr, hf.p, nullptr, nullptr, nullptr, in.d_wa->p, in.d_wb->p, in.d_xab->p, H,
        in.d_dt->p, in.d_sa->p, gf.p, bf.p, ctr.p, 1, C, HK, HV, kEps, true, st);
    kernels::launch_gdn_verify_step_norm(sf.p, sf.p, hf.p, hf.p + QK, hf.p + 2 * QK, C, HK,
        gf.p, bf.p, in.d_z->p, in.d_norm->p, yf.p, ctr.p, 1, HV, S, kEps, st, exl3 ? HV / HK : 0);
    HIP_CHECK(hipStreamSynchronize(st));
    bool ok = true;
    ok &= cmp_dev("decode conv", cr, cf, size_t(C) * 3);
    ok &= cmp_dev("decode h", hr, hf, C);
    ok &= cmp_dev("decode gate", gr, gf, HV);
    ok &= cmp_dev("decode beta", br, bf, HV);
    ok &= cmp_dev("decode state", sr, sf, size_t(HV) * S * S);
    ok &= cmp_dev("decode y", yr, yf, V);
    return ok;
}

bool test_tree_fp16(const Inputs& in, hipStream_t st) {
    constexpr int N = 3;
    constexpr size_t state_size = size_t(HV) * S * S;
    constexpr int32_t parents[N] = {-1, 0, 0};
    constexpr int32_t invalid[N] = {-1, 2, 0};
    static_assert(engine_detail::replay_leaf_mask(invalid) == 0);
    constexpr int32_t mask = engine_detail::replay_leaf_mask(parents);
    static_assert(mask == 6);
    Dev<int32_t> leaves(&mask, 1);
    Dev<int32_t> parent(parents, N);
    Dev<float> conv(in.conv0), conv_stag(size_t(N) * C * 3), state(in.state0);
    Dev<float> staged_ref(N * state_size), staged_fused(N * state_size);
    Dev<float> expanded(N * CEXP), gate(N * HV), beta(N * HV), y_ref(N * V), scratch(N * V);
    Dev<unsigned> ctr(HV);
    Dev<__half> ref(N * V), fused(N * V);

    auto run = [&](float* staged, float* y, __half* y_fp16, const int32_t* skip = nullptr) {
        kernels::launch_gdn_tree_verify_prep(conv.p, conv_stag.p, in.d_qkv->p,
            in.d_cw->p, expanded.p, parent.p, in.d_wa->p, in.d_wb->p,
            in.d_xab->p, H, in.d_dt->p, in.d_sa->p, gate.p, beta.p, ctr.p,
            N, C, HK, HV, kEps, st);
        kernels::launch_gdn_tree_step_norm(state.p, staged, expanded.p,
            expanded.p + V, expanded.p + 2 * V, CEXP, CEXP, CEXP, HV,
            gate.p, beta.p, in.d_z->p, in.d_norm->p, y, ctr.p, parent.p,
            HK, HV, S, kEps, N, st, y_fp16, skip);
    };
    run(staged_ref.p, y_ref.p, nullptr);
    kernels::launch_f32_to_fp16_batch(y_ref.p, ref.p, N * V, st);
    run(staged_fused.p, scratch.p, fused.p);
    HIP_CHECK(hipStreamSynchronize(st));
    std::vector<uint16_t> ref_bits(N * V), fused_bits(N * V);
    HIP_CHECK(hipMemcpy(ref_bits.data(), ref.p, N * V * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(fused_bits.data(), fused.p, N * V * sizeof(__half), hipMemcpyDeviceToHost));
    const bool state_ok = cmp_dev("tree state", staged_ref, staged_fused, N * state_size);
    if (!state_ok || ref_bits != fused_bits) return false;

    // Poison both leaves. Compare all output bits and the root, and make
    // sure the optimization actually suppressed every leaf store.
    auto check = [&] {
        HIP_CHECK(hipStreamSynchronize(st));
        std::vector<unsigned char> bytes((N - 1) * state_size * sizeof(float));
        HIP_CHECK(hipMemcpy(bytes.data(), staged_fused.p + state_size, bytes.size(), hipMemcpyDeviceToHost));
        return cmp_dev("tree root", staged_ref, staged_fused, state_size) &&
               cmp_dev("tree leaf outputs", y_ref, scratch, N * V) &&
               std::all_of(bytes.begin(), bytes.end(), [](auto b) { return b == 0xa5; });
    };
    HIP_CHECK(hipMemsetAsync(staged_fused.p, 0xa5, N * state_size * sizeof(float), st));
    run(staged_fused.p, scratch.p, nullptr, leaves.p);
    if (!check()) return false;
    auto scan = [&](float* staged, float* y, const int32_t* skip) {
        kernels::launch_gdn_step_out_norm_tree(state.p, staged, expanded.p, expanded.p + V,
            expanded.p + 2 * V, CEXP, CEXP, CEXP, gate.p, beta.p, in.d_z->p,
            in.d_norm->p, y, parent.p, HV, HV, S, kEps, N, st, skip);
    };
    scan(staged_ref.p, y_ref.p, nullptr);
    HIP_CHECK(hipMemsetAsync(staged_fused.p, 0xa5, N * state_size * sizeof(float), st));
    scan(staged_fused.p, scratch.p, leaves.p);
    return check();
}

// Benchmark the same replay submissions used in the parity check. The separate
// output slot keeps every graph iteration anchored to the same inputs.
template <typename Replay>
float commit_graph_us(Replay replay, hipStream_t stream) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    replay();
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    for (int i = 0; i < 16; ++i) HIP_CHECK(hipGraphLaunch(exec, stream));
    float samples[5];
    constexpr int repeats = 128;
    for (float& sample : samples) {
        HIP_CHECK(hipEventRecord(start, stream));
        for (int i = 0; i < repeats; ++i) HIP_CHECK(hipGraphLaunch(exec, stream));
        HIP_CHECK(hipEventRecord(stop, stream));
        HIP_CHECK(hipEventSynchronize(stop));
        HIP_CHECK(hipEventElapsedTime(&sample, start, stop));
        sample *= 1000.0f / repeats;
    }
    std::sort(std::begin(samples), std::end(samples));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
    return samples[2];
}

// MIX1 packs Q/K/V, groups contiguous V heads and updates the history in
// place. Compare long launches with the original short-chunk path, including
// a second chunk that must consume the first one's final three samples.
// Two WY tiles with orthogonal keys and unit beta. Each token writes
// exactly one state coordinate per column. Disjoint key ranges distinguish
// contiguous MIX1 groups {0,0,1,1} from interleaved groups {0,1,0,1}.
bool test_mix_wy() {
    constexpr int T = 64, hk = 2, hv = 4, width = (2 * hk + hv) * S;
    std::vector<float> packed(T * width), expected(hv * S * S);
    for (int t = 0; t < T; ++t) {
        float* row = packed.data() + t * width;
        for (int k = 0; k < hk; ++k) {
            const int i = k * S + k * T + t;
            row[i] = row[hk * S + i] = 1;
        }
        for (int h = 0; h < hv; ++h)
            for (int col = 0; col < S; ++col) {
                const float value = 1 + h + (col % 8);
                row[(2 * hk + h) * S + col] = value;
                expected[(h * S + col) * S + (h / 2) * T + t] = value;
            }
    }
    Dev<float> input(packed), ref(expected), state(expected.size()), scratch(packed.size());
    Dev<float> zeros(std::vector<float>(T * hv * S, 0)), ones(std::vector<float>(T * hv, 1));
    Dev<float> y(T * hv * S);
    HIP_CHECK(hipMemset(state.p, 0, expected.size() * sizeof(float)));
    auto run = [&](int rows) {
        return kernels::launch_mix_gdn_wy(state.p, input.p, zeros.p, ones.p, zeros.p, ones.p,
                                          y.p, scratch.p, rows, width, hk, hv, kEps, nullptr);
    };
    if (run(T - 1) || !run(T)) return false;
    HIP_CHECK(hipDeviceSynchronize());
    return cmp_dev("MIX1 WY contiguous state", ref, state, expected.size());
}

// Compare both RDNA4 specializations to the original WMMA kernels. Include
// a nonzero recurrent state and a causal tail crossing a partial KV tile.
bool test_mix_prefill_tiles() {
    std::mt19937 rng(73);
    auto values = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    constexpr int T = 96, hk = 2, hv = 4, width = (2 * hk + hv) * S;
    constexpr int count = T * hv * S, size = hv * S * S;
    Dev<float> h(values(T * width, -.15f, .15f)), z(values(count, -1, 1));
    Dev<float> g(values(T * hv, -.1f, 0)), beta(values(T * hv, 0, 1)), norm(values(S, .5f, 1));
    const auto initial = values(size, -.1f, .1f);
    Dev<float> a(initial), b(initial), x(count), y(count), scratch(T * width), pack(count);
    auto run = [&](float* state, float* out, float* workspace) {
        return kernels::launch_mix_gdn_wy(state, h.p, g.p, beta.p, z.p, norm.p, out,
                                         scratch.p, T, width, hk, hv, kEps, nullptr, workspace);
    };
    if (!run(a.p, x.p, nullptr) || !run(b.p, y.p, pack.p) ||
        !cmp_dev("MIX1 packed state", a, b, size) || !cmp_dev("MIX1 packed output", x, y, count))
        return false;

    if (!std::getenv("UKA_NO_GDN_WY")) {
        // Flash-Next shares each Q/K head across three value heads.
        // Compare the packed sweep to the explicit expansion it replaces.
        constexpr int q = 2, v = 3 * q, cols = (2 * q + v) * S;
        constexpr int channels = v * S, n = T * channels, bank = channels * S;
        Dev<float> input(values(T * cols, -.15f, .15f)), expanded(3 * n);
        Dev<float> gate(values(T * v, -.1f, 0)), rates(values(T * v, 0, 1));
        Dev<float> act(values(n, -1, 1)), work(T * cols);
        auto seed = values(bank, -.1f, .1f);
        Dev<float> ref(seed), state(seed), baseline(n), result(n);
        launch_exl3_expand_qk_batch(input.p, expanded.p, q, v, S, T, cols, 3 * channels, nullptr);
        HIP_CHECK(hipMemcpy2DAsync(expanded.p + 2 * channels, 3 * channels * sizeof(float),
                                   input.p + 2 * q * S, cols * sizeof(float),
                                   channels * sizeof(float), T, hipMemcpyDeviceToDevice, nullptr));
        kernels::launch_gdn_chunk_step_out_norm(ref.p, ref.p, expanded.p, gate.p, rates.p, act.p,
                                                norm.p, baseline.p, T, 3 * channels, v, v, S, kEps, nullptr);
        if (!kernels::launch_mix_gdn_wy(state.p, input.p, gate.p, rates.p, act.p, norm.p, result.p,
                                        work.p, T, cols, q, v, kEps, nullptr, expanded.p) ||
            !cmp_dev("EXL3 packed state", ref, state, bank) ||
            !cmp_dev("EXL3 packed output", baseline, result, n))
            return false;
    }


    {
        constexpr int hidden = 2048, heads = 32, cols = 8192;
        const int n = T * heads;
        Dev<float> conv(values(3 * cols, -1, 1)), cw(values(4 * cols, -1, 1));
        Dev<float> qkv(values(T * cols, -1, 1)), input(values(T * hidden, -1, 1));
        Dev<float> wa(values(heads * hidden, -1, 1)), wb(values(heads * hidden, -1, 1));
        Dev<float> dt(values(heads, -1, 1)), decay(values(heads, -1, 0));
        Dev<unsigned> ctr(heads);
        const int total = (T + 3) * cols + 2 * n;
        Dev<float> ref(total), out(total);
        for (bool tiled : {false, true}) {
            float* dst = tiled ? out.p : ref.p;
            float* gate = dst + (T + 3) * cols;
            kernels::launch_gdn_verify_prep(conv.p, dst, qkv.p, cw.p, nullptr, dst + 3 * cols, nullptr,
                nullptr, nullptr, wa.p, wb.p, input.p, hidden, dt.p, decay.p, gate, gate + n, ctr.p,
                T, cols, 16, heads, kEps, true, nullptr, tiled);
        }
        if (!cmp_dev("MIX1 tiled gate and beta", ref, out, total)) return false;
    }
    {
        // Alternate two weight slots, then replay both on a new input.
        constexpr int rows = 1024, rank = 256, width = 8192, count = rows * width;
        mix::Runtime runtime;
        std::string err;
        std::vector<void*> allocations;
        if (!runtime.init({true, false, false}, width, 2048, 512, 8, 256, 1, false, allocations, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
        Dev<float> w(values(rank * width, -.1f, .1f)), u(values(rank * width, -.1f, .1f));
        Dev<float> input(values(count, -1, 1)), tmp(count), cache(count), lo(rows * rank);
        Dev<float> ref(count / 4), out(count / 4);
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            auto* down = i % 2 ? w.p : u.p;
            auto* up = i % 2 ? u.p : w.p;
            if (i == 2) HIP_CHECK(hipMemset(input.p, 0x3d, count * sizeof(float)));
            runtime.hc_down(down, input.p, lo.p, tmp.p, nullptr);
            kernels::launch_gr_down_silu_batch(lo.p, rows, rank, 4, nullptr);
            kernels::launch_mix_hc_up_gr(up, lo.p, input.p, ref.p, rows, nullptr);
            runtime.hc_prefill(down, up, input.p, lo.p, out.p, cache.p, i % 2, i < 2, nullptr);
            ok &= runtime.check(err) && cmp_dev("MIX1 HC fragments", ref, out, count / 4);
        }
        for (auto* p : allocations) HIP_CHECK(hipFree(p));
        if (!ok) return false;
    }
    constexpr int rows = 51, heads = 8, kv = 2, hd = 256, pos = 7, stride = 61;
    constexpr int n = rows * heads * hd;
    auto halves = [&](int elements) {
        const auto v = values(elements, -1, 1);
        return std::vector<__half>(v.begin(), v.end());
    };
    Dev<__half> q(halves(n)), k(halves(kv * stride * hd)), v(halves(kv * stride * hd));
    Dev<float> full(values(2 * n, -1, 1)), ref(n), out(n);
    for (bool mix : {false, true})
        kernels::launch_qsa_prefill_attn_gated(q.p, full.p, k.p, v.p, mix ? out.p : ref.p,
            rows, heads, kv, hd, pos, stride, .0625f, nullptr, mix);
    if (!cmp_dev("MIX1 cached Q", ref, out, n)) return false;
    constexpr int window = 32;
    Dev<__half> sk(kv * window * hd), sv(kv * window * hd);
    Dev<float> m(rows * heads), l(rows * heads);
    kernels::launch_qsa_prefill_windowed(q.p, full.p, k.p, v.p, out.p, sk.p, sv.p, m.p, l.p,
        rows, heads, kv, pos, stride, window, nullptr);
    return cmp_dev("MIX1 windowed QSA", ref, out, n);
}

bool test_mix(int T, const Inputs& in, hipStream_t st) {
    const size_t tc = size_t(T) * C, th = size_t(T) * HV, tv = size_t(T) * V;
    Dev<float> cr(in.conv0), cf(in.conv0), sr(in.state0), sf(in.state0);
    Dev<float> hr(tc), hf(tc), br(th), bf(th), gr(th), gf(th), yr(tv), yf(tv);
    Dev<unsigned> ctr(HV);
    auto scan = [&](float* conv, float* state, float* h, float* gate, float* beta, float* y, int step) {
        for (int t = 0; t < T; t += step) {
            const int n = std::min(step, T - t);
            auto* packed = h + size_t(t) * C;
            auto* g = gate + size_t(t) * HV;
            auto* b = beta + size_t(t) * HV;
            kernels::launch_gdn_verify_prep(conv, conv, in.d_qkv->p + size_t(t) * C, in.d_cw->p,
                nullptr, packed, nullptr, nullptr, nullptr, in.d_wa->p, in.d_wb->p,
                in.d_xab->p + size_t(t) * H, H, in.d_dt->p, in.d_sa->p, g, b, ctr.p,
                n, C, HK, HV, kEps, true, st);
            kernels::launch_gdn_verify_step_norm(state, state, packed, packed + QK, packed + 2 * QK,
                C, HK, g, b, in.d_z->p + size_t(t) * V, in.d_norm->p, y + size_t(t) * V,
                ctr.p, n, HV, S, kEps, st, HV / HK);
        }
    };
    scan(cr.p, sr.p, hr.p, gr.p, br.p, yr.p, 32);
    scan(cf.p, sf.p, hf.p, gf.p, bf.p, yf.p, 1024);
    HIP_CHECK(hipStreamSynchronize(st));
    bool ok = cmp_dev("mix conv", cr, cf, size_t(C) * 3);
    ok &= cmp_dev("mix packed", hr, hf, tc);
    ok &= cmp_dev("mix gate", gr, gf, th);
    ok &= cmp_dev("mix beta", br, bf, th);
    ok &= cmp_dev("mix state", sr, sf, size_t(HV) * S * S);
    ok &= cmp_dev("mix output", yr, yf, tv);
    return ok;
}

bool test_commit(bool expanded, bool pooled, const Inputs& in, hipStream_t stream) {
    const int hv = expanded ? HV : 32;
    const int channels = (2 * HK + hv) * S;
    const int key_heads = expanded ? hv : HK;
    const int key_width = key_heads * S;
    const int stride = (2 * key_heads + hv) * S;
    const size_t state_size = size_t(hv) * S * S;
    const size_t history_size = size_t(channels) * 3;
    constexpr int nodes = 16;
    TreeSpec tree;
    tree.n_nodes = nodes;
    // Accept every other node to make accidental contiguous reads observable.
    for (int j = 0; j < 8; ++j) tree.path_indices[j] = 2 * j;
    Dev<float> raw(in.qkv.data(), nodes * channels);
    Dev<float> rows(in.qkv.data(), nodes * stride);
    Dev<float> gate(in.alpha.data(), nodes * hv);
    Dev<float> beta(in.beta.data(), nodes * hv);
    Dev<float> state_base(in.state0.data(), state_size), history_base(in.conv0.data(), history_size);
    Dev<float> state_ref(state_size), state_new(state_size), history_ref(history_size), history_new(history_size);
    Dev<float> scratch(channels), y(hv * S);
    bool ok = true;
    for (int accepted : {1, 2, 3, 4, 5, 8}) {
        state_ref.copy_from(state_base, state_size, stream);
        state_new.copy_from(state_base, state_size, stream);
        history_ref.copy_from(history_base, history_size, stream);
        history_new.copy_from(history_base, history_size, stream);
        const auto reference = [&] {
            for (int step = 0; step < accepted; ++step) {
                const int node = tree.path_indices[step];
                const float* row = rows.p + size_t(node) * stride;
                kernels::launch_gdn_conv_silu_l2(pooled && step == 0 ? history_base.p : history_ref.p,
                    history_ref.p, raw.p + size_t(node) * channels, in.d_cw->p,
                    scratch.p, channels, HK, S, kEps, stream);
                kernels::launch_gdn_step_out_norm(pooled && step == 0 ? state_base.p : state_ref.p,
                    state_ref.p, row, row + key_width, row + 2 * key_width, gate.p + node * hv,
                    beta.p + node * hv, in.d_z->p, in.d_norm->p, y.p, key_heads, hv, S, kEps, stream);
            }
        };
        const auto candidate = [&] {
            kernels::launch_gdn_commit_replay(tree, accepted, pooled ? state_base.p : state_new.p,
                state_new.p, pooled ? history_base.p : history_new.p, history_new.p, raw.p,
                in.d_cw->p, rows.p, gate.p, beta.p, in.d_z->p, in.d_norm->p, scratch.p, y.p,
                channels, HK, hv, S, kEps, expanded, stream);
        };
        reference();
        candidate();
        HIP_CHECK(hipStreamSynchronize(stream));
        const bool state_ok = cmp_dev("commit state", state_ref, state_new, state_size);
        const bool history_ok = cmp_dev("commit history", history_ref, history_new, history_size);
        ok &= state_ok && history_ok;
        std::fprintf(stderr, "commit %s %s accepted=%d state=%s history=%s",
                     expanded ? "EXL3" : "GGUF", pooled ? "pooled" : "in-place", accepted,
                     state_ok ? "PASS" : "FAIL", history_ok ? "PASS" : "FAIL");
        if (pooled && std::getenv("UKA_GDN_COMMIT_BENCH")) {
            const float ref_us = commit_graph_us(reference, stream);
            const float new_us = commit_graph_us(candidate, stream);
            std::fprintf(stderr, " sequential_us=%.3f candidate_us=%.3f", ref_us, new_us);
        }
        std::fprintf(stderr, "\n");
    }
    return ok;
}

} // namespace

int main() {
    const char* dev_env = std::getenv("UKA_GDN_TEST_DEV");
    const int device = dev_env ? std::atoi(dev_env) : 0;
    HIP_CHECK(hipSetDevice(device));
    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, device));
    std::fprintf(stderr, "GPU %d %s (%s)\n", device, props.name, props.gcnArchName);
    std::mt19937 rng(0x6a09e667u);
    Inputs decode = gen_inputs(1, rng);
    for (bool exl3 : {false, true}) {
        const bool ok = test_decode(decode, exl3, nullptr);
        std::fprintf(stderr, "decode %s: %s\n", exl3 ? "EXL3" : "GGUF", ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
    free_inputs(decode);
    Inputs tree = gen_inputs(3, rng);
    const bool tree_ok = test_tree_fp16(tree, nullptr);
    std::fprintf(stderr, "tree FP16 output and FP32 state: %s\n", tree_ok ? "PASS" : "FAIL");
    if (!tree_ok) ++g_fail;
    free_inputs(tree);
    Inputs commit = gen_inputs(32, rng);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (bool expanded : {false, true})
        for (bool pooled : {false, true})
            if (!test_commit(expanded, pooled, commit, stream)) ++g_fail;
    HIP_CHECK(hipStreamDestroy(stream));
    free_inputs(commit);
    if (!test_mix_wy()) ++g_fail;
    if (std::strncmp(props.gcnArchName, "gfx1201", 7) == 0 && !test_mix_prefill_tiles()) ++g_fail;
    for (int T : {1, 63, 64, 65, 1024, 2048}) {
        Inputs in = gen_inputs(T, rng);
        if (!test_mix(T, in, nullptr)) ++g_fail;
        free_inputs(in);
    }
    int n_pass = 0, n_fail = 0;
    for (int T : {2, 3, 4, 5, 6, 8, 12, 16}) {
        Inputs in = gen_inputs(T, rng);
        const bool ok_g = test_gguf(T, in, nullptr);
        std::fprintf(stderr, "T=%2d  GGUF  : %s\n", T, ok_g ? "PASS (bit-identical)" : "FAIL");
        const bool ok_e = test_exl3(T, in, nullptr);
        std::fprintf(stderr, "T=%2d  EXL3  : %s\n", T, ok_e ? "PASS (bit-identical)" : "FAIL");
        free_inputs(in);
        if (ok_g && ok_e) ++n_pass; else { ++n_fail; ++g_fail; }
    }
    std::fprintf(stderr, "== %d/%d (T,mode) sets fully bit-identical ==\n", n_pass, n_pass + n_fail);
    return g_fail ? 1 : 0;
}
