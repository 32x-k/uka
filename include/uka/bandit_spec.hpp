#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace uka {

// Online multi-armed bandit that picks the (drafter, draft_len) pair for each
// speculative decode round.
//
// Reward is effective throughput `accepted_tokens / step_wall_ms`, so the cost
// of verifying long drafts and slow drafter passes (e.g. a cold-expert DFlash2
// run) is priced in automatically: an arm only wins if it actually commits
// tokens faster than the alternatives.
//
// Statistics are exponentially discounted (per-step decay of play counts plus
// an EMA reward estimate), so the controller tracks regime shifts such as
// code <-> prose instead of averaging over the whole session history.
class BanditSpecController {
public:
    enum class Drafter : uint8_t { None = 0, Suffix, DFlash2 };

    struct Arm {
        Drafter mode = Drafter::None;
        int draft_len = 0;
        constexpr bool operator==(const Arm&) const = default;
    };

    // Deepest DFlash2 arm in kArms; callers clamp it to the loaded drafter's
    // max_draft_tokens() so selection never proposes an unservable depth.
    static constexpr int kMaxDraftLen = 8;

    static constexpr std::array<Arm, 9> kArms{{
        {Drafter::None,    0},
        {Drafter::Suffix,  2}, {Drafter::Suffix,  4},
        {Drafter::Suffix,  6}, {Drafter::Suffix,  8},
        {Drafter::DFlash2, 2}, {Drafter::DFlash2, 4},
        {Drafter::DFlash2, 6}, {Drafter::DFlash2, 8},
    }};

    // discount: per-step decay of discounted play counts and reward sums
    //           (effective horizon ~1/(1-discount) steps; controls regime-shift
    //           adaptation).
    // explore:  UCB1 bonus scale `explore * sqrt(ln N / n_arm)`.
    explicit BanditSpecController(double discount = 0.95, double explore = 0.04)
        : discount_(discount), explore_(explore) {}

    void reset() {
        for (auto& s : stats_) s = ArmStats{};
        played_ = 0;
        total_plays_ = 0.0;
        steps_ = 0;
    }

    // Pick the UCB-optimal feasible arm. A Suffix arm is only feasible when a
    // suffix match exists and its draft_len fits the match; DFlash2 arms
    // require a loaded drafter and must not exceed its `max_draft_tokens()`
    // (a checkpoint with block_size 8 tops out at 7, so the len-8 arm is
    // dropped rather than failing later in draft_block()). Feasible-but-never-
    // played arms are swept once (table order, so the None baseline is measured
    // first), then discounted UCB1 takes over.
    Arm select(bool has_suffix_match, int max_suffix_len, bool has_dflash2,
               int max_dflash2_len = kMaxDraftLen) const {
        Arm best = kArms[0];
        double best_score = -1e300;
        const double log_t = std::log(total_plays_ > 2.0 ? total_plays_ : 2.0);
        for (int i = 0; i < int(kArms.size()); ++i) {
            const Arm& a = kArms[i];
            if (!feasible(a, has_suffix_match, max_suffix_len, has_dflash2,
                          max_dflash2_len)) continue;
            double score;
            if (!(played_ & (1u << i))) {
                score = 1e18 - i; // cold arm: force one trial, deterministic order
            } else {
                score = stats_[i].mean() + explore_ * std::sqrt(log_t / stats_[i].n);
            }
            if (score > best_score) {
                best_score = score;
                best = a;
            }
        }
        return best;
    }

    // Greedy arm by current mean reward (no exploration bonus, unplayed arms
    // skipped). Useful for logging and tests.
    Arm best_arm(bool has_suffix_match, int max_suffix_len, bool has_dflash2,
                 int max_dflash2_len = kMaxDraftLen) const {
        Arm best = kArms[0];
        double best_score = -1e300;
        for (int i = 0; i < int(kArms.size()); ++i) {
            const Arm& a = kArms[i];
            if (!feasible(a, has_suffix_match, max_suffix_len, has_dflash2,
                          max_dflash2_len)) continue;
            if (!(played_ & (1u << i))) continue;
            if (stats_[i].mean() > best_score) {
                best_score = stats_[i].mean();
                best = a;
            }
        }
        return best;
    }

    // Record one decode round. `accepted_tokens` counts committed tokens
    // (including the bonus token), `step_ms` is the whole round's wall time
    // (draft generation + parallel verify). Unknown arms snap to the nearest
    // arm with the same drafter mode.
    void update(Arm arm, int accepted_tokens, double step_ms) {
        const double r = step_ms > 1e-9 ? double(accepted_tokens) / step_ms : 0.0;
        total_plays_ = total_plays_ * discount_ + 1.0;
        for (auto& s : stats_) {
            s.n *= discount_;
            s.sum *= discount_;
        }
        const int idx = resolve(arm);
        if (idx < 0) return;
        auto& s = stats_[idx];
        s.n += 1.0;
        s.sum += r;
        played_ |= 1u << idx;
        ++steps_;
    }

    // Discounted-EMA reward estimate (tok/ms) for an arm; 0 if never played
    // or unknown.
    double mean_reward(Arm arm) const {
        const int idx = resolve(arm);
        if (idx < 0 || !(played_ & (1u << idx))) return 0.0;
        return stats_[idx].mean();
    }

    int64_t steps() const { return steps_; }

private:
    struct ArmStats {
        double n = 0.0;   // discounted play count
        double sum = 0.0; // discounted reward sum; sum/n is an EMA-style estimate
        double mean() const { return n > 1e-9 ? sum / n : 0.0; }
    };

    static bool feasible(Arm a, bool has_suffix, int max_suffix, bool has_dflash2,
                         int max_dflash2_len) {
        switch (a.mode) {
            case Drafter::None:    return true;
            case Drafter::Suffix:  return has_suffix && a.draft_len <= max_suffix;
            case Drafter::DFlash2: return has_dflash2 && a.draft_len <= max_dflash2_len;
        }
        return false;
    }

    int resolve(Arm arm) const {
        int best = -1, best_dist = 1 << 30;
        for (int i = 0; i < int(kArms.size()); ++i) {
            if (kArms[i].mode != arm.mode) continue;
            const int d = std::abs(kArms[i].draft_len - arm.draft_len);
            if (d < best_dist) {
                best_dist = d;
                best = i;
            }
        }
        return best;
    }

    double discount_;
    double explore_;
    std::array<ArmStats, kArms.size()> stats_{};
    uint32_t played_ = 0;
    double total_plays_ = 0.0;
    int64_t steps_ = 0;
};

} // namespace uka
