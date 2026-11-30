#pragma once

#include "uka/expert_aware_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

// Host/device attribute for the shared decision path: the same function the
// device-side decide kernel calls is the CPU oracle used by the controller
// and the unit test, so both always agree bit-for-bit.
#if defined(__HIPCC__)
#define UKA_HS_HD __host__ __device__
#else
#define UKA_HS_HD
#endif

namespace uka {

// HybridSpec router-boundary adaptive verify (arXiv:2611.04055, CPU-first).
//
// Once the target model's layer-0 MoE router has emitted the top-k expert ids
// of every verify row, a single-pass cost model decides how many prefix rows
// are worth pushing through the remaining L-1 layers: rows past `valid_rows`
// are pruned tail candidates. The kept set is always the contiguous prefix
// 0..valid_rows-1 and valid_rows >= 1 keeps the anchor, so prefix closure is
// preserved by construction and exact-target semantics are untouched: dropped
// rows behave exactly like drafts that were never proposed — acceptance is
// bounded to the kept prefix, the bonus token comes from the last kept row,
// and tentative-state rollback replays only the committed prefix.
//
// The layer-0 ids are only a weak signal of a row's true verify cost (the
// unique experts it will pull across all MoE layers), so an online linear
// calibrator (EMA of measured all-layer marginal cost / measured layer-0
// marginal cost) corrects the prediction after every round.
//
// Default OFF (UKA_HYBRID_SPEC=1): the engine never calls into this header
// unless the flag is set, leaving the legacy path bit-identical.

inline constexpr int kHybridMaxRows = 16; // == kMaxVerifyT

// Fixed verify-round latency model; all times in milliseconds.
struct HybridSpecCost {
    float expert_bytes   = 1.5e6f;   // bytes per routed expert (gate+up+down)
    float hot_byte_ms    = 1.25e-9f; // ms/byte streamed from R9700 VRAM (~800 GB/s)
    float cold_byte_ms   = 2.2e-8f;  // ms/byte decoded on 8060S UMA (~45 GB/s)
    float ocu_byte_ms    = 1.39e-7f; // ms/byte crossing OCuLink (~7.2 GB/s)
    float trellis_ms     = 0.010f;   // per-unique-expert trellis decode overhead
    float row_fixed_ms   = 0.35f;    // per-row dense/attention/GDN share
    float round_fixed_ms = 2.0f;     // draft + embed + LM head + commit overhead

    UKA_HS_HD float hot_ms()  const { return trellis_ms + expert_bytes * hot_byte_ms; }
    UKA_HS_HD float cold_ms() const { return trellis_ms + expert_bytes * (cold_byte_ms + ocu_byte_ms); }
};

// Device-facing decision parameters (plain POD, passed to the kernel by value).
struct HybridSpecDecideParams {
    uint64_t hot[kExpertWords];       // 512-bit R9700-residency mask
    float    scale;                   // calibrator: all-layer / layer-0 marginal ratio
    float    hot_ms, cold_ms;         // per-unique-expert ms (HybridSpecCost)
    float    row_fixed_ms;
    float    round_fixed_ms;
    float    q_fallback;              // accept prob for rows with no estimate yet
    float    accept[kHybridMaxRows];  // accept[t] = P(row t kept | prefix), t >= 1
    int32_t  T;                       // candidate rows (row 0 = anchor)
    int32_t  k_used;                  // router top-k ids per row
};

// |set(row ids) & ~uni & hot| and |set(row ids) & ~uni & ~hot| — the layer-0
// marginal signal of one candidate row against the kept-prefix union. The row
// is folded into `uni` (caller-owned) before returning.
UKA_HS_HD inline void hs_marginal_counts(const int32_t* ids, int k_used,
                                         uint64_t* uni, const uint64_t* hot,
                                         int& new_hot, int& new_cold) {
    uint64_t w[kExpertWords];
    for (int i = 0; i < kExpertWords; ++i) w[i] = 0;
    for (int j = 0; j < k_used; ++j) {
        const int id = ids[j];
        if (unsigned(id) < unsigned(kExpertBits)) w[id >> 6] |= 1ull << (id & 63);
    }
    new_hot = 0;
    new_cold = 0;
    for (int i = 0; i < kExpertWords; ++i) {
        const uint64_t nw = w[i] & ~uni[i];
        new_hot  += __builtin_popcountll(nw & hot[i]);
        new_cold += __builtin_popcountll(nw & ~hot[i]);
        uni[i] |= w[i];
    }
}

// Single pass over candidate rows 0..T-1: running prefix union, cumulative
// round latency, expected committed tokens; returns argmax over kept-prefix
// length v of E[committed](v) / E[latency](v). If `l0_marginal_ms` is given it
// receives the unscaled layer-0 marginal cost (ms) summed over the kept rows —
// the quantity the online calibrator pairs with the measured all-layer cost.
UKA_HS_HD inline int hybridspec_decide_rows(const int32_t* l0_ids,
                                            const HybridSpecDecideParams& p,
                                            float* l0_marginal_ms = nullptr) {
    if (p.T <= 1) {
        if (l0_marginal_ms) *l0_marginal_ms = 0.0f;
        return 1;
    }
    uint64_t uni[kExpertWords] = {};
    double lat        = p.round_fixed_ms;
    double surv       = 1.0;  // survival product of the accept chain
    double comm_extra = 0.0;  // E[accepted drafts] beyond the bonus token
    double l0_ms      = 0.0, l0_at_best = 0.0;
    double best_eff   = -1.0;
    int    best       = 1;
    for (int t = 0; t < p.T; ++t) {
        int nh = 0, nc = 0;
        hs_marginal_counts(l0_ids + size_t(t) * p.k_used, p.k_used, uni, p.hot, nh, nc);
        const double row_l0 = double(nh) * p.hot_ms + double(nc) * p.cold_ms;
        l0_ms += row_l0;
        lat   += p.row_fixed_ms + p.scale * row_l0;
        if (t >= 1) {
            float q = p.accept[t];
            if (!(q > 0.0f)) q = p.q_fallback;
            q = q < 0.01f ? 0.01f : (q > 0.995f ? 0.995f : q);
            surv *= q;
            comm_extra += surv;
        }
        const double eff = (1.0 + comm_extra) / lat; // v = t + 1 kept rows
        if (eff > best_eff) {
            best_eff  = eff;
            best      = t + 1;
            l0_at_best = l0_ms;
        }
    }
    if (l0_marginal_ms) *l0_marginal_ms = float(l0_at_best);
    return best;
}

// Host-side controller: holds the tunable latency model, the hot/cold expert
// weighting (reused ExpertCostModel — no duplicate controller state), the EMA
// layer-0->all-layer scale calibrator, and per-position accept-rate EMAs.
// Implementations live in src/hybridspec.cpp.
class HybridSpecController {
public:
    HybridSpecCost  cost;        // fixed latency-model constants
    ExpertCostModel expert_cost; // hot residency mask (+ w_hot/w_cold weights)

    explicit HybridSpecController(double scale0 = 8.0, double q_prior = 0.5,
                                  double calib_decay = 0.9, double accept_decay = 0.85);

    void reset();
    void set_hot_mask(const ExpertSet& hot) { expert_cost.hot = hot; }

    double scale()   const { return scale_; }
    int64_t rounds() const { return rounds_; }
    double accept_prob(int t) const;

    // Kernel-parameter snapshot for one candidate set (row 0 = anchor,
    // rows 1..T-1 = drafts).
    HybridSpecDecideParams decide_params(int T, int k_used) const;

    // CPU oracle: the exact function the decide kernel runs on device.
    int decide(const int32_t* l0_ids, int T, int k_used, float* l0_marginal_ms = nullptr) const {
        return hybridspec_decide_rows(l0_ids, decide_params(T, k_used), l0_marginal_ms);
    }

    // Per-row marginal cost in ms — pairs the calibrator's layer-0 prediction
    // with the measured all-layer cost of the same kept prefix.
    double marginal_ms(const ExpertSet& cand, const ExpertSet& uni) const;

    // EMA calibrator update. `l0_ms` is the *unscaled* layer-0 marginal cost
    // of the kept rows (what the kernel reported); `actual_ms` is the measured
    // all-layer marginal cost of the same rows. The scale estimate converges
    // to actual/layer-0 in a stationary routing regime.
    void observe_cost(double l0_ms, double actual_ms);

    // Positional accept-rate EMAs after a round that could verify `n_eligible`
    // drafts and committed `n_acc` of them: hits at rows 1..n_acc, one miss at
    // row n_acc+1 (the rejected row), no observation for later rows.
    void observe_accept(int n_acc, int n_eligible);

private:
    double   scale0_;
    double   q_prior_;
    double   calib_decay_;
    double   accept_decay_;
    double   scale_ = 8.0;
    bool     scale_seen_ = false;
    double   accept_ema_[kHybridMaxRows] = {};
    bool     accept_seen_[kHybridMaxRows] = {};
    int64_t  rounds_ = 0;
};

} // namespace uka

#if defined(__HIPCC__) || defined(HIP_VERSION_MAJOR)
#include <hip/hip_runtime.h>
namespace uka::kernels {
// Device-side valid_rows decision: one tiny kernel, launched right after the
// layer-0 batched router on the primary stream, so the kept-prefix length is
// decided without any extra host synchronization. `out` must be a
// dev0-visible pinned slot: out[0] = valid_rows (>= 1), out[1] = the unscaled
// layer-0 marginal ms of the kept rows as raw float bits.
void launch_hybridspec_decide(const int32_t* l0_ids, const HybridSpecDecideParams& p,
                              int32_t* out, hipStream_t stream);
} // namespace uka::kernels
#endif
