// HybridSpec router-boundary adaptive verify — host-side controller.
// The decision path itself lives in the header (shared verbatim with the
// device kernel); this file holds the stateful parts: the kernel-parameter
// snapshot, the online layer-0 -> all-layer scale calibrator, and the
// per-position accept-rate EMAs.
#include "uka/hybridspec.hpp"

namespace uka {

HybridSpecController::HybridSpecController(double scale0, double q_prior,
                                           double calib_decay, double accept_decay)
    : scale0_(scale0), q_prior_(q_prior),
      calib_decay_(calib_decay), accept_decay_(accept_decay) {
    reset();
}

void HybridSpecController::reset() {
    scale_ = scale0_;
    scale_seen_ = false;
    for (int i = 0; i < kHybridMaxRows; ++i) {
        accept_ema_[i] = q_prior_;
        accept_seen_[i] = false;
    }
    rounds_ = 0;
}

double HybridSpecController::accept_prob(int t) const {
    if (!(t >= 1 && t < kHybridMaxRows && accept_seen_[t])) return q_prior_;
    return std::clamp(accept_ema_[t], 0.01, 0.995); // keep >0: 0 marks "no data"
}

HybridSpecDecideParams HybridSpecController::decide_params(int T, int k_used) const {
    HybridSpecDecideParams p{};
    std::memcpy(p.hot, expert_cost.hot.w, sizeof(p.hot));
    p.scale          = float(scale_);
    p.hot_ms         = cost.hot_ms();
    p.cold_ms        = cost.cold_ms();
    p.row_fixed_ms   = cost.row_fixed_ms;
    p.round_fixed_ms = cost.round_fixed_ms;
    p.q_fallback     = float(q_prior_);
    for (int t = 0; t < kHybridMaxRows; ++t) p.accept[t] = float(accept_prob(t));
    p.T      = T;
    p.k_used = k_used;
    return p;
}

double HybridSpecController::marginal_ms(const ExpertSet& cand, const ExpertSet& uni) const {
    return cost.hot_ms()  * expert_cost.new_hot_count(cand, uni) +
           cost.cold_ms() * expert_cost.new_cold_count(cand, uni);
}

void HybridSpecController::observe_cost(double l0_ms, double actual_ms) {
    if (!(l0_ms > 1e-12) || !(actual_ms >= 0.0)) return;
    const double r = std::clamp(actual_ms / l0_ms, 0.05, 64.0);
    scale_ = scale_seen_ ? calib_decay_ * scale_ + (1.0 - calib_decay_) * r : r;
    scale_seen_ = true;
}

void HybridSpecController::observe_accept(int n_acc, int n_eligible) {
    for (int t = 1; t <= n_eligible && t < kHybridMaxRows; ++t) {
        double obs;
        if (t <= n_acc)          obs = 1.0;
        else if (t == n_acc + 1) obs = 0.0;
        else                     continue; // never reached
        accept_ema_[t] = accept_seen_[t]
            ? accept_decay_ * accept_ema_[t] + (1.0 - accept_decay_) * obs : obs;
        accept_seen_[t] = true;
    }
    ++rounds_;
}

} // namespace uka
