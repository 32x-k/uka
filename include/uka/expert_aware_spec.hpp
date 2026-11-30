#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace uka {

// ---------------------- 512-bit expert-id set ------------------------------
//
// One bit per expert id in the model's shared MoE id space (512 experts,
// top-10 routing). A candidate token's *predicted footprint* is the union of
// the expert ids it is expected to activate across the MoE stack (same id in
// different layers dedupes — the set measures distinct expert ids needed, not
// (layer, id) pairs). Verify-time unique-expert load is the union of the
// footprints of every node in the draft tree.

inline constexpr int kExpertBits  = 512;
inline constexpr int kExpertWords = kExpertBits / 64; // 8

struct ExpertSet {
    uint64_t w[kExpertWords] = {};

    void clear() { std::memset(w, 0, sizeof(w)); }

    void set(int id) {
        if (unsigned(id) < unsigned(kExpertBits)) w[id >> 6] |= 1ull << (id & 63);
    }
    bool test(int id) const {
        return unsigned(id) < unsigned(kExpertBits) && (w[id >> 6] >> (id & 63) & 1ull);
    }
    bool any() const {
        uint64_t a = 0;
        for (int i = 0; i < kExpertWords; ++i) a |= w[i];
        return a != 0;
    }
    int popcount() const {
        int n = 0;
        for (int i = 0; i < kExpertWords; ++i) n += __builtin_popcountll(w[i]);
        return n;
    }
    // |this & o|
    int popcount_and(const ExpertSet& o) const {
        int n = 0;
        for (int i = 0; i < kExpertWords; ++i) n += __builtin_popcountll(w[i] & o.w[i]);
        return n;
    }
    // |this & ~o| — experts this set contributes beyond `o`. O(8) popcounts.
    int popcount_andnot(const ExpertSet& o) const {
        int n = 0;
        for (int i = 0; i < kExpertWords; ++i) n += __builtin_popcountll(w[i] & ~o.w[i]);
        return n;
    }
    void or_inplace(const ExpertSet& o) {
        for (int i = 0; i < kExpertWords; ++i) w[i] |= o.w[i];
    }
    bool operator==(const ExpertSet& o) const {
        return std::memcmp(w, o.w, sizeof(w)) == 0;
    }
    bool operator!=(const ExpertSet& o) const { return !(*this == o); }
};

// Marginal union cost with hot/cold residency weighting: experts resident in
// R9700 VRAM are cheap to re-activate (`w_hot`), non-resident ones live on the
// 8060S UMA and pay the OCuLink transfer (`w_cold`). The marginal cost of a
// candidate footprint `cand` against a running union `e_union` is
//   w_hot * |cand & ~e_union & hot| + w_cold * |cand & ~e_union & ~hot|
// — i.e. only *newly needed* experts are charged, in O(1) popcounts.
struct ExpertCostModel {
    float    w_hot  = 1.0f;
    float    w_cold = 4.0f;
    ExpertSet hot; // bit set => the expert id is priced as R9700-resident

    int new_hot_count(const ExpertSet& cand, const ExpertSet& e_union) const {
        int n = 0;
        for (int i = 0; i < kExpertWords; ++i)
            n += __builtin_popcountll(cand.w[i] & ~e_union.w[i] & hot.w[i]);
        return n;
    }
    int new_cold_count(const ExpertSet& cand, const ExpertSet& e_union) const {
        int n = 0;
        for (int i = 0; i < kExpertWords; ++i)
            n += __builtin_popcountll(cand.w[i] & ~e_union.w[i] & ~hot.w[i]);
        return n;
    }
    double marginal_cost(const ExpertSet& cand, const ExpertSet& e_union) const {
        return double(w_hot) * new_hot_count(cand, e_union) +
               double(w_cold) * new_cold_count(cand, e_union);
    }
};

// ------------- Temporal routing-overlap tracker ----------------------------
//
// Lightweight running statistics over the expert footprints of recently
// committed tokens (the routing "temporal locality" signal):
//   * recent_union(): OR of the last kWindow footprints — the experts most
//     likely still fetched/resident.
//   * lag_overlap(l): EMA of the overlap coefficient |A∩B| / min(|A|,|B|)
//     between committed tokens `l` steps apart (adjacent = lag 1).
//   * mean_new_per_token(): EMA of the experts each new token actually added
//     to the union — the expected marginal union growth per token.
//   * new_hot_fraction(): EMA fraction of newly-needed experts that were hot.
//
// estimate_step_cost() folds the last three into a scalar predicted weighted
// marginal cost of verifying `n` additional tokens — the knob an
// AdaptiveVerifyBudget / BanditSpec reward model can consume when trading
// draft length against unique-expert load.
class TemporalRoutingTracker {
public:
    static constexpr int kWindow = 32;
    static constexpr int kMaxLag = 8;

    // decay: per-commit EMA discount (horizon ~1/(1-decay) committed tokens).
    explicit TemporalRoutingTracker(double decay = 0.9) : decay_(decay) {}

    void reset() {
        head_ = count_ = 0;
        union_.clear();
        for (int i = 0; i < kMaxLag; ++i) { lag_ema_[i] = 0.0; lag_seen_[i] = 0; }
        new_ema_ = frac_ema_ = 0.0;
        new_seen_ = frac_seen_ = false;
    }

    // Experts priced as hot when splitting new-expert counts for the
    // hot/cold fraction estimate.
    void set_hot_mask(const ExpertSet& hot) { hot_mask_ = hot; }

    int  size()  const { return count_; }
    bool empty() const { return count_ == 0; }

    // Record one committed token's observed expert footprint.
    void commit(const ExpertSet& e) {
        // Per-lag overlap vs the footprint `lag` commits back.
        const int lags = std::min(kMaxLag, count_);
        const int sz = e.popcount();
        for (int lag = 1; lag <= lags; ++lag) {
            const ExpertSet& o = ring_[(head_ - lag + kWindow) % kWindow];
            const int denom = std::min(sz, o.popcount());
            const double ov = denom > 0 ? double(e.popcount_and(o)) / denom : 0.0;
            const int i = lag - 1;
            lag_ema_[i] = lag_seen_[i] ? decay_ * lag_ema_[i] + (1.0 - decay_) * ov : ov;
            lag_seen_[i] = 1;
        }
        // Experts this token adds beyond the window union (before insertion).
        const int nw = e.popcount_andnot(union_);
        new_ema_ = new_seen_ ? decay_ * new_ema_ + (1.0 - decay_) * nw : double(nw);
        new_seen_ = true;
        if (nw > 0) {
            int nh = 0;
            for (int i = 0; i < kExpertWords; ++i)
                nh += __builtin_popcountll(e.w[i] & ~union_.w[i] & hot_mask_.w[i]);
            const double fh = double(nh) / nw;
            frac_ema_ = frac_seen_ ? decay_ * frac_ema_ + (1.0 - decay_) * fh : fh;
            frac_seen_ = true;
        }
        // Push into the ring (evicting the oldest) and rebuild the union.
        ring_[head_] = e;
        head_ = (head_ + 1) % kWindow;
        if (count_ < kWindow) ++count_;
        union_.clear();
        for (int i = 0; i < count_; ++i) union_.or_inplace(ring_[i]);
    }

    // OR of the last min(count, kWindow) committed footprints.
    const ExpertSet& recent_union() const { return union_; }

    // Overlap-coefficient EMA at distance `lag` (1..kMaxLag); 0 when no pair
    // at that distance has been observed yet.
    double lag_overlap(int lag) const {
        if (lag < 1 || lag > kMaxLag || !lag_seen_[lag - 1]) return 0.0;
        return lag_ema_[lag - 1];
    }
    double adjacent_overlap() const { return lag_overlap(1); }

    // Predicted distinct-expert load a candidate adds beyond the recent
    // window — per-candidate marginal-cost input for budget controllers.
    int uncovered_count(const ExpertSet& cand) const { return cand.popcount_andnot(union_); }

    // EMA of newly-union'd experts per committed token.
    double mean_new_per_token() const { return new_seen_ ? new_ema_ : 0.0; }

    // EMA fraction of newly-needed experts that were hot; 0 without data.
    double new_hot_fraction() const { return frac_seen_ ? frac_ema_ : 0.0; }

    // Predicted weighted marginal-expert cost of verifying `n` more tokens:
    // n * E[new experts/token] * (hot-frac*w_hot + (1-hot-frac)*w_cold).
    double estimate_step_cost(const ExpertCostModel& cm, int n) const {
        const double fh = new_hot_fraction();
        const double w  = fh * cm.w_hot + (1.0 - fh) * cm.w_cold;
        return double(n) * mean_new_per_token() * w;
    }

private:
    ExpertSet ring_[kWindow];
    int       head_ = 0, count_ = 0;
    ExpertSet union_;
    ExpertSet hot_mask_;
    double    decay_ = 0.9;
    double    lag_ema_[kMaxLag] = {};
    uint8_t   lag_seen_[kMaxLag] = {};
    double    new_ema_ = 0.0;
    double    frac_ema_ = 0.0;
    bool      new_seen_ = false;
    bool      frac_seen_ = false;
};

} // namespace uka
