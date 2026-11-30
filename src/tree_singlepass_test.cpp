// Differential test: single-pass tree-verify kernels vs the sequential
// per-node kernel sequence they replace (scratch-ring reference).
// Builds a synthetic branched TreeSpec, runs both paths on random inputs,
// and requires bitwise-identical outputs.

#include "uka/qwen4_kernels.hpp"
#include "uka/tree_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

using namespace uka;
using namespace uka::kernels;

namespace {

constexpr int NHEAD = 24, NKV = 2, HD = 256, NROT = 64;
constexpr int MAXSEQ = 384, BASE = 40, N = 8;
constexpr float EPS = 1e-6f, FREQ = 10000.0f, SCALE = 1.0f / 16.0f;

void chk(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e)); std::exit(2); }
}

template <typename T>
struct Dev {
    T* p; size_t n;
    explicit Dev(size_t cnt) : n(cnt) { chk(hipMalloc(&p, n * sizeof(T)), "malloc"); }
    void put(const T* h, size_t cnt) { chk(hipMemcpy(p, h, cnt * sizeof(T), hipMemcpyHostToDevice), "put"); }
    void get(T* h, size_t cnt) const { chk(hipMemcpy(h, p, cnt * sizeof(T), hipMemcpyDeviceToHost), "get"); }
    ~Dev() { hipFree(p); }
};

int fails = 0;
void cmp(const char* name, const void* a, const void* b, size_t bytes) {
    if (std::memcmp(a, b, bytes) != 0) {
        size_t i = 0;
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        while (i < bytes && pa[i] == pb[i]) ++i;
        std::printf("FAIL %s: first diff at byte %zu/%zu\n", name, i, bytes);
        ++fails;
    } else {
        std::printf("PASS %s\n", name);
    }
}

// Branched tree: root(0) -> {1, 2}; 1 -> {3, 4}; 2 -> {5}; 3 -> {6}; 5 -> {7}
// depths: 0,1,1,2,2,2,3,3 — exercises sibling paths + depth > 2.
// Case 1-4: real geometries captured from q8 N=8 production dumps.
TreeSpec make_spec(int which) {
    TreeSpec t{};
    t.n_nodes = N;
    static const int pars[5][N] = {
        {-1, 0, 0, 1, 1, 2, 3, 5},   // synthetic branching
        {-1, 0, 1, 2, 3, 3, 4, 5},   // dump pos=24: depth-5 + siblings
        {-1, 0, 0, 0, 0, 0, 1, 2},   // dump pos=22: shallow wide
        {-1, 0, 1, 2, 3, 4, 5, 6},   // dump pos=36/44: depth-7 chain
        {-1, 0, 0, 1, 3, 3, 3, 4},   // dump pos=51: mixed depth-4
    };
    static const int deps[5][N] = {
        { 0, 1, 1, 2, 2, 2, 3, 3},
        { 0, 1, 2, 3, 4, 4, 5, 5},
        { 0, 1, 1, 1, 1, 1, 2, 2},
        { 0, 1, 2, 3, 4, 5, 6, 7},
        { 0, 1, 1, 2, 3, 3, 3, 4},
    };
    static const int bases[5] = {40, 24, 22, 36, 51};
    t.base_pos = bases[which];
    for (int i = 0; i < N; ++i) {
        t.tokens[i] = 101 + i;
        t.parent[i] = pars[which][i];
        t.depth[i] = deps[which][i];
        t.position_ids[i] = t.base_pos + deps[which][i];
        t.path_indices[i] = i;
    }
    return t;
}

} // namespace

int run_case(int which) {
    std::mt19937 rng(1234 + which);
    auto rnd = [&]() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };

    TreeSpec spec = make_spec(which);
    const int BASE = spec.base_pos;

    // anc_map: node -> ancestor node index at each path depth
    std::vector<int32_t> anc(N * 32, 0), parent(N), pos(N);
    for (int i = 0; i < N; ++i) {
        parent[i] = spec.parent[i];
        pos[i] = spec.position_ids[i];
        int a = i;
        for (int d = spec.depth[i]; d >= 0; --d) { anc[i * 32 + d] = a; a = spec.parent[a]; }
    }

    // Random weights + inputs
    std::vector<float> knorm(HD), qnorm(HD), kraw(N * NKV * HD), vraw(N * NKV * HD),
        qfull(N * NHEAD * 2 * HD);
    for (auto& x : knorm) x = 1.f + 0.1f * rnd();
    for (auto& x : qnorm) x = 1.f + 0.1f * rnd();
    for (auto& x : kraw) x = rnd();
    for (auto& x : vraw) x = rnd();
    for (auto& x : qfull) x = rnd();

    // Committed ring [0, BASE): random q8 + scales (contents only need to be
    // identical between the two paths, not well-formed)
    const size_t ring_q = size_t(NKV) * MAXSEQ * HD, ring_s = size_t(NKV) * MAXSEQ * (HD / 32);
    std::vector<int8_t> ck(ring_q), cv(ring_q);
    std::vector<__half> cks(ring_s), cvs(ring_s);
    for (auto& x : ck) x = int8_t(rng() & 0x7f);
    for (auto& x : cv) x = int8_t(rng() & 0x7f);
    for (auto& x : cks) x = __float2half(0.01f + 0.05f * std::fabs(rnd()));
    for (auto& x : cvs) x = __float2half(0.01f + 0.05f * std::fabs(rnd()));

    Dev<float> dknorm(HD), dqnorm(HD), dkraw(kraw.size()), dvraw(vraw.size()), dqfull(qfull.size());
    dknorm.put(knorm.data(), HD); dqnorm.put(qnorm.data(), HD);
    dkraw.put(kraw.data(), kraw.size()); dvraw.put(vraw.data(), vraw.size());
    dqfull.put(qfull.data(), qfull.size());
    Dev<int8_t> dck(ring_q), dcv(ring_q);
    Dev<__half> dcks(ring_s), dcvs(ring_s);
    dck.put(ck.data(), ring_q); dcv.put(cv.data(), ring_q);
    dcks.put(cks.data(), ring_s); dcvs.put(cvs.data(), ring_s);
    Dev<int32_t> dpos(N), dparent(N), danc(anc.size());
    dpos.put(pos.data(), N); dparent.put(parent.data(), N); danc.put(anc.data(), anc.size());

    const int SPL = kQsaDecodeSplits;
    // ---------- reference: sequential per-node (scratch ring) ----------
    Dev<int8_t> ring_k(ring_q), ring_v(ring_q);
    Dev<__half> ring_ks(ring_s), ring_vs(ring_s);
    Dev<__half> q16_ref(size_t(N) * NHEAD * HD), q16_new(size_t(N) * NHEAD * HD);
    Dev<float> po_ref(size_t(N) * SPL * NHEAD * HD), pm_ref(size_t(N) * SPL * NHEAD), pl_ref(size_t(N) * SPL * NHEAD);
    Dev<float> po_new(size_t(N) * SPL * NHEAD * HD), pm_new(size_t(N) * SPL * NHEAD), pl_new(size_t(N) * SPL * NHEAD);
    Dev<float> out_ref(size_t(N) * NHEAD * HD), out_new(size_t(N) * NHEAD * HD);

    for (int i = 0; i < N; ++i) {
        chk(hipMemcpy(ring_k.p, dck.p, ring_q, hipMemcpyDeviceToDevice), "rc");
        chk(hipMemcpy(ring_v.p, dcv.p, ring_q, hipMemcpyDeviceToDevice), "rc");
        chk(hipMemcpy(ring_ks.p, dcks.p, ring_s * sizeof(__half), hipMemcpyDeviceToDevice), "rc");
        chk(hipMemcpy(ring_vs.p, dcvs.p, ring_s * sizeof(__half), hipMemcpyDeviceToDevice), "rc");
        int a = i;
        for (int d = spec.depth[i]; d >= 0; --d) {
            launch_qsa_k_norm_rope_append_q8(
                dkraw.p + size_t(a) * NKV * HD, dvraw.p + size_t(a) * NKV * HD, dknorm.p,
                ring_k.p, ring_ks.p, ring_v.p, ring_vs.p, NKV, HD, NROT,
                dpos.p + a, MAXSEQ, FREQ, EPS, nullptr);
            a = spec.parent[a];
        }
        launch_qsa_q_norm_rope(dqfull.p + size_t(i) * NHEAD * 2 * HD, dqnorm.p,
                               q16_ref.p + size_t(i) * NHEAD * HD, NHEAD, HD, NROT,
                               dpos.p + i, FREQ, EPS, nullptr);
        launch_qsa_decode_attn_gated_q8(
            q16_ref.p + size_t(i) * NHEAD * HD, dqfull.p + size_t(i) * NHEAD * 2 * HD,
            ring_k.p, ring_ks.p, ring_v.p, ring_vs.p,
            po_ref.p + size_t(i) * SPL * NHEAD * HD,
            pm_ref.p + size_t(i) * SPL * NHEAD,
            pl_ref.p + size_t(i) * SPL * NHEAD,
            out_ref.p + size_t(i) * NHEAD * HD,
            NHEAD, NKV, HD, dpos.p + i, MAXSEQ, SCALE, nullptr);
    }

    // ---------- new: single-pass tree kernels ----------
    Dev<int8_t> anc_k(size_t(N) * NKV * HD), anc_v(size_t(N) * NKV * HD);
    Dev<__half> anc_ks(size_t(N) * NKV * (HD / 32)), anc_vs(size_t(N) * NKV * (HD / 32));
    launch_qsa_k_norm_rope_append_tree_q8(dkraw.p, dvraw.p, dknorm.p,
                                            anc_k.p, anc_ks.p, anc_v.p, anc_vs.p,
                                            NKV, HD, NROT, dpos.p, FREQ, EPS, N, nullptr);
    launch_qsa_q_norm_rope_tree(dqfull.p, dqnorm.p, q16_new.p, NHEAD, HD, NROT,
                                  dpos.p, FREQ, EPS, N, nullptr);
    launch_qsa_tree_attn_q8(q16_new.p, dqfull.p, dck.p, dcks.p, dcv.p, dcvs.p,
                              anc_k.p, anc_ks.p, anc_v.p, anc_vs.p,
                              danc.p, 32, BASE,
                              po_new.p, pm_new.p, pl_new.p, out_new.p,
                              NHEAD, NKV, HD, dpos.p, MAXSEQ, SCALE, N, nullptr);
    chk(hipDeviceSynchronize(), "sync");

    std::vector<__half> hq_r(N * NHEAD * HD), hq_n(N * NHEAD * HD);
    q16_ref.get(hq_r.data(), hq_r.size()); q16_new.get(hq_n.data(), hq_n.size());
    cmp("q_norm_rope fp16", hq_r.data(), hq_n.data(), hq_r.size() * sizeof(__half));

    // anc table vs reference ring rows: node i slot should equal ring row
    // BASE+depth[i] after the last per-node append (i appended last in loop).
    std::vector<int8_t> h_anc_k(N * NKV * HD), h_ring_k(ring_q);
    anc_k.get(h_anc_k.data(), h_anc_k.size());
    ring_k.get(h_ring_k.data(), ring_q);
    // ring holds last node's (i=N-1) path: verify anc table row for a node
    // matches a direct single append — cheaper: re-append node 3 alone.
    Dev<int8_t> ring1_k(ring_q), ring1_v(ring_q);
    Dev<__half> ring1_ks(ring_s), ring1_vs(ring_s);
    const int tnode = 3;
    launch_qsa_k_norm_rope_append_q8(
        dkraw.p + size_t(tnode) * NKV * HD, dvraw.p + size_t(tnode) * NKV * HD, dknorm.p,
        ring1_k.p, ring1_ks.p, ring1_v.p, ring1_vs.p, NKV, HD, NROT,
        dpos.p + tnode, MAXSEQ, FREQ, EPS, nullptr);
    chk(hipDeviceSynchronize(), "sync2");
    std::vector<int8_t> h_r1k(ring_q);
    std::vector<__half> h_r1ks(ring_s);
    ring1_k.get(h_r1k.data(), ring_q); ring1_ks.get(h_r1ks.data(), ring_s);
    for (int kvh = 0; kvh < NKV; ++kvh) {
        cmp("anc_k row3", h_anc_k.data() + (size_t(tnode) * NKV + kvh) * HD,
            h_r1k.data() + (size_t(kvh) * MAXSEQ + BASE + spec.depth[tnode]) * HD, HD);
    }
    std::vector<__half> h_anc_ks(N * NKV * 8);
    anc_ks.get(h_anc_ks.data(), h_anc_ks.size());
    cmp("anc_ks row3", h_anc_ks.data() + (size_t(tnode) * NKV + 0) * 8,
        h_r1ks.data() + (size_t(0) * MAXSEQ + BASE + spec.depth[tnode]) * 8, 8 * sizeof(__half));

    std::vector<float> ho_r(N * NHEAD * HD), ho_n(N * NHEAD * HD);
    out_ref.get(ho_r.data(), ho_r.size()); out_new.get(ho_n.data(), ho_n.size());
    for (int i = 0; i < N; ++i)
        cmp("tree attn out node", ho_r.data() + size_t(i) * NHEAD * HD,
            ho_n.data() + size_t(i) * NHEAD * HD, size_t(NHEAD) * HD * sizeof(float));
    std::vector<float> hpm_r(N * SPL * NHEAD), hpm_n(N * SPL * NHEAD),
        hpl_r(N * SPL * NHEAD), hpl_n(N * SPL * NHEAD);
    pm_ref.get(hpm_r.data(), hpm_r.size()); pm_new.get(hpm_n.data(), hpm_n.size());
    pl_ref.get(hpl_r.data(), hpl_r.size()); pl_new.get(hpl_n.data(), hpl_n.size());
    for (int i = 0; i < N; ++i) {
        for (int s = 0; s < SPL; ++s) {
            for (int h = 0; h < NHEAD; ++h) {
                const size_t idx = (size_t(i) * SPL + s) * NHEAD + h;
                if (hpm_r[idx] != hpm_n[idx] || hpl_r[idx] != hpl_n[idx])
                    std::printf("  part diff node=%d split=%d head=%d m %g->%g l %g->%g\n",
                                i, s, h, hpm_r[idx], hpm_n[idx], hpl_r[idx], hpl_n[idx]);
            }
        }
    }
    std::vector<float> hpo_r(N * SPL * NHEAD * HD), hpo_n(N * SPL * NHEAD * HD);
    po_ref.get(hpo_r.data(), hpo_r.size()); po_new.get(hpo_n.data(), hpo_n.size());
    int pod = 0;
    for (size_t i = 0; i < hpo_r.size() && pod < 20; ++i)
        if (hpo_r[i] != hpo_n[i]) {
            const size_t node = i / (SPL * NHEAD * HD), rem = i % (SPL * NHEAD * HD);
            std::printf("  part_o diff node=%zu split=%zu head=%zu dim=%zu %g->%g\n",
                        node, rem / (NHEAD * HD), (rem / HD) % NHEAD, rem % HD, hpo_r[i], hpo_n[i]);
            ++pod;
        }
    if (!pod) std::printf("  part_o identical\n");

    std::printf("case %d: %s\n", which, fails ? "FAILED" : "ALL PASS");
    return fails;
}

int main() {
    int total = 0;
    for (int c = 0; c < 5; ++c) {
        fails = 0;
        total += run_case(c);
    }
    std::printf("%s\n", total ? "FAILED" : "ALL PASS");
    return total ? 1 : 0;
}
