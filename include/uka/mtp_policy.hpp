#pragma once

#include <algorithm>
#include <cstdint>

namespace uka {

// Confidence-gated draft depth for the MTP speculative path.
//
// Every round first runs the draft step for the current token (it is also the
// MTP KV write of that position, so plain rounds need no separate sync step)
// and reads the softmax mass p of its argmax. The head is well calibrated:
// drafts with p >= 0.9 land ~95% of the time, lower ones well under half. A
// MIX1 verify of T rows costs ~2x (T=2) to ~3.4x (T=5) a plain step, so a
// round pays off only while the drafts keep landing:
//
//   * p(d0) < threshold          -> plain M=1 decode for this round
//   * otherwise draft d1, d2, ... while prod_{j<=i} p(d_j) >= threshold,
//     up to max_k drafts, then verify the chain in one batched pass.
//
// The choice only affects speed: every round is still verified against the
// full target, so the committed token stream is unchanged.
class MtpConfidenceGate {
public:
    static constexpr double kDefaultThreshold = 0.9;

    struct Stats {
        int64_t plain_rounds = 0;
        int64_t spec_rounds = 0;
        int64_t drafts = 0;
        int64_t accepted = 0;
    };

    explicit MtpConfidenceGate(int max_k = 3, double threshold = kDefaultThreshold) { configure(max_k, threshold); }

    void configure(int max_k, double threshold = kDefaultThreshold) {
        max_k_ = std::max(1, max_k);
        threshold_ = std::clamp(threshold, 0.0, 1.0);
    }

    int max_k() const { return max_k_; }
    double threshold() const { return threshold_; }
    const Stats& stats() const { return stats_; }

    // Speculate this round given the first draft's probability?
    bool speculate(double p0) const { return p0 >= threshold_; }

    // With `depth` drafts kept so far, keep the next draft whose cumulative
    // chain probability (including it) is `cum`?
    bool extend(int depth, double cum) const { return depth < max_k_ && cum >= threshold_; }

    // Record a speculative round: `k` drafts verified, the first `n_acc` accepted.
    void observe_spec(int k, int n_acc) {
        k = std::max(1, k);
        n_acc = std::clamp(n_acc, 0, k);
        ++stats_.spec_rounds;
        stats_.drafts += k;
        stats_.accepted += n_acc;
    }

    void observe_plain() { ++stats_.plain_rounds; }

private:
    int max_k_ = 3;
    double threshold_ = kDefaultThreshold;
    Stats stats_{};
};

} // namespace uka
