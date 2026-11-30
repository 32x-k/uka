#pragma once
// Exact (lossless) stochastic speculative-sampling primitives — pure host,
// header-only, no HIP dependency so the Monte Carlo harness can exercise the
// same code the engine uses:
//
//   * target_dist():   logits -> top-K -> softmax(logits/T) -> top-P nucleus
//                      -> renormalize. Replicates the engine sampler exactly.
//   * tempered_probs(): score list -> normalized softmax(scores/T) (T<=0 ->
//                      argmax one-hot). Used for --draft-temp scaling of the
//                      drafter's proposal q.
//   * verify_token():  accept draft x w.p. min(1, p(x)/q(x)); on rejection
//                      sample from the residual norm(max(0, p - q)). The
//                      emitted token is always distributed exactly ~ p.
//
// A "sparse" distribution is a pair of parallel arrays (toks[i], probs[i])
// covering its support; q_n == 0 denotes the deterministic drafter
// q = point-mass at draft_tok (the engine's original behavior).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace uka::spec {

struct Dist {
    std::vector<int32_t> toks;
    std::vector<double>  probs;
};

struct Verdict {
    bool    accepted    = false;
    int32_t token       = -1;
    double  accept_prob = 0.0; // min(1, p(draft)/q(draft)) actually applied
};

// min(1, p/q). q <= 0 is only reachable through malformed caller input (a
// real proposal assigns q(x) > 0 to every token it emits); a strictly
// positive p with q == 0 is accepted — the token never carries proposal mass
// anyway, so the residual norm(max(0, p - q)) = p already covers it.
inline double acceptance(double p, double q) {
    if (q <= 0.0) return (p > 0.0) ? 1.0 : 0.0;
    const double a = p / q;
    return (a < 1.0) ? a : 1.0;
}

// Total probability that a draft drawn from q is accepted by p:
//   alpha = sum_x min(p(x), q(x)) = 1 - D_TV(p, q).
inline double expected_accept(const Dist& p, const Dist& q) {
    double a = 0.0;
    for (size_t i = 0; i < p.toks.size(); ++i) {
        double qi = 0.0;
        for (size_t j = 0; j < q.toks.size(); ++j) {
            if (q.toks[j] == p.toks[i]) qi += q.probs[j];
        }
        a += std::min(p.probs[i], qi);
    }
    // q mass on tokens outside p's support contributes min(0, q) = 0 already.
    return a;
}

// i ~ w[i]/sum over [0, n). Returns 0 on a nonpositive/degenerate sum.
template <typename URBG>
inline int categorical(const double* w, int n, double sum, URBG& rng) {
    if (n <= 0) return -1;
    if (!(sum > 0.0)) return 0;
    const double r = std::uniform_real_distribution<double>(0.0, sum)(rng);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += w[i];
        if (r <= acc) return i;
    }
    return n - 1; // roundoff tail
}

// w_j ∝ exp((scores[j] - max) / T), normalized to sum 1 over [0, n).
// T <= 0 -> deterministic one-hot at the argmax (lowest index wins ties).
// Non-finite scores are treated as -inf (never selected).
inline void tempered_probs(const float* scores, int n, double temperature, double* out_probs) {
    if (n <= 0) return;
    float best = -std::numeric_limits<float>::infinity();
    int best_i = 0;
    for (int i = 0; i < n; ++i) {
        const float s = scores[i];
        if (std::isfinite(s) && s > best) {
            best = s;
            best_i = i;
        }
    }
    if (temperature <= 0.0 || !std::isfinite(best)) {
        for (int i = 0; i < n; ++i) out_probs[i] = 0.0;
        out_probs[best_i] = 1.0;
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const float s = scores[i];
        const double w = std::isfinite(s) ? std::exp((double(s) - double(best)) / temperature) : 0.0;
        out_probs[i] = w;
        sum += w;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int i = 0; i < n; ++i) out_probs[i] *= inv;
}

// Engine-compatible truncated target distribution: top-K logits ->
// softmax(logits/T) -> top-P nucleus -> renormalize over the kept set.
// temperature <= 0 -> one-hot at the argmax (greedy). Entries are returned in
// descending-logit order, matching the engine's per-position sampler.
inline void target_dist(const float* logits, int n, float temperature,
                        int top_k, float top_p, Dist& out) {
    out.toks.clear();
    out.probs.clear();
    if (n <= 0) return;

    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        out.toks.push_back(best);
        out.probs.push_back(1.0);
        return;
    }

    const int K = std::clamp(top_k > 0 ? top_k : 256, 1, n);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(K + 1);
    float kth_min = -1e30f;
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if (static_cast<int>(top.size()) < K) {
            top.push_back({v, i});
            if (static_cast<int>(top.size()) == K) {
                std::make_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                kth_min = top.front().first;
            }
        } else if (v > kth_min) {
            std::pop_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            kth_min = top.front().first;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const double inv_t = 1.0 / std::max(1e-4, double(temperature));
    const double max_l = top[0].first;
    double sum = 0.0;
    std::vector<double> probs(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((double(top[i].first) - max_l) * inv_t);
        sum += probs[i];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    double cum = 0.0;
    size_t keep = top.size();
    const double tp = std::clamp(double(top_p), 0.01, 1.0);
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] *= inv_sum;
        cum += probs[i];
        if (cum >= tp) { keep = i + 1; break; }
    }
    const double norm = (cum > 0.0) ? (1.0 / cum) : 1.0;
    out.toks.reserve(keep);
    out.probs.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        if (probs[i] * norm <= 0.0) continue; // underflow: zero-mass entries never select
        out.toks.push_back(top[i].second);
        out.probs.push_back(probs[i] * norm);
    }
}

// Sum of the sparse distribution's mass on `tok` (duplicates folded in).
inline double mass_of(const int32_t* toks, const double* probs, int n, int32_t tok) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        if (toks[i] == tok) m += probs[i];
    }
    return m;
}

// Residual distribution norm(max(0, p - q)) sampled over p's support.
// q_n == 0 -> q = point mass at draft_tok. Degenerate total mass (p == q, or
// malformed inputs) falls back to the head of p's support — a real rejection
// can never reach this case because p == q accepts with probability 1.
template <typename URBG>
inline int32_t residual_sample(const int32_t* p_toks, const double* p_probs, int p_n,
                               int32_t draft_tok,
                               const int32_t* q_toks, const double* q_probs, int q_n,
                               URBG& rng) {
    if (p_n <= 0) return draft_tok;
    std::vector<double> w(p_n);
    double sum = 0.0;
    for (int i = 0; i < p_n; ++i) {
        const double qi = (q_n > 0) ? mass_of(q_toks, q_probs, q_n, p_toks[i])
                                    : (p_toks[i] == draft_tok ? 1.0 : 0.0);
        const double r = p_probs[i] - qi;
        w[i] = (r > 0.0) ? r : 0.0;
        sum += w[i];
    }
    if (!(sum > 0.0)) return p_toks[0];
    const int i = categorical(w.data(), p_n, sum, rng);
    return p_toks[i];
}

// One speculative-verify step at a single draft position. Draws exactly one
// uniform for the accept decision and (on rejection) one for the residual —
// the same stream layout the engine has always used for the deterministic
// q = point-mass case.
template <typename URBG>
inline Verdict verify_token(const int32_t* p_toks, const double* p_probs, int p_n,
                            int32_t draft_tok,
                            const int32_t* q_toks, const double* q_probs, int q_n,
                            URBG& rng) {
    Verdict v;
    const double p_d = mass_of(p_toks, p_probs, p_n, draft_tok);
    const double q_d = (q_n > 0) ? mass_of(q_toks, q_probs, q_n, draft_tok) : 1.0;
    const double a = acceptance(p_d, q_d);
    v.accept_prob = a;
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    if (u < a) {
        v.accepted = true;
        v.token = draft_tok;
        return v;
    }
    v.accepted = false;
    v.token = residual_sample(p_toks, p_probs, p_n, draft_tok, q_toks, q_probs, q_n, rng);
    return v;
}

} // namespace uka::spec
