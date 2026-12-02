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
#include "uka/exl3.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

#include <hip/hip_runtime.h>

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
    void copy_from(const Dev<T>& o, size_t n) {
        HIP_CHECK(hipMemcpy(p, o.p, n * sizeof(T), hipMemcpyDeviceToDevice));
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
    const int32_t parents[N] = {-1, 0, 0};
    Dev<int32_t> parent(parents, N);
    Dev<float> conv(in.conv0), conv_stag(size_t(N) * C * 3), state(in.state0);
    Dev<float> staged_ref(N * state_size), staged_fused(N * state_size);
    Dev<float> expanded(N * CEXP), gate(N * HV), beta(N * HV), y_ref(N * V), scratch(N * V);
    Dev<unsigned> ctr(HV);
    Dev<__half> ref(N * V), fused(N * V);

    auto run = [&](float* staged, float* y, __half* y_fp16) {
        kernels::launch_gdn_tree_verify_prep(conv.p, conv_stag.p, in.d_qkv->p,
            in.d_cw->p, expanded.p, parent.p, in.d_wa->p, in.d_wb->p,
            in.d_xab->p, H, in.d_dt->p, in.d_sa->p, gate.p, beta.p, ctr.p,
            N, C, HK, HV, kEps, st);
        kernels::launch_gdn_tree_step_norm(state.p, staged, expanded.p,
            expanded.p + V, expanded.p + 2 * V, CEXP, CEXP, CEXP, HV,
            gate.p, beta.p, in.d_z->p, in.d_norm->p, y, ctr.p, parent.p,
            HK, HV, S, kEps, N, st, y_fp16);
    };
    run(staged_ref.p, y_ref.p, nullptr);
    kernels::launch_f32_to_fp16_batch(y_ref.p, ref.p, N * V, st);
    run(staged_fused.p, scratch.p, fused.p);
    HIP_CHECK(hipStreamSynchronize(st));
    std::vector<uint16_t> ref_bits(N * V), fused_bits(N * V);
    HIP_CHECK(hipMemcpy(ref_bits.data(), ref.p, N * V * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(fused_bits.data(), fused.p, N * V * sizeof(__half), hipMemcpyDeviceToHost));
    const bool state_ok = cmp_dev("tree state", staged_ref, staged_fused, N * state_size);
    return state_ok && ref_bits == fused_bits;
}

} // namespace

int main() {
    const char* dev_env = std::getenv("UKA_GDN_TEST_DEV");
    HIP_CHECK(hipSetDevice(dev_env ? std::atoi(dev_env) : 0));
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
