#include "uka/targetrows_unispec.hpp"

#include <algorithm>
#include <cmath>

namespace uka {

uint64_t tru_address_signature(const int32_t* ctx, int32_t n_ctx, int32_t last_tok) {
    uint64_t h = kTruSigSeed;
    for (int32_t i = 0; i < n_ctx; ++i) h = tru_sig_push(h, ctx[i]);
    h = tru_sig_push(h, last_tok);
    return tru_sig_finish(h, uint64_t(n_ctx) + 1);
}

// ------------------------------ TargetRows ---------------------------------

void TargetRowsCache::reset() {
    rows_.clear();
    applied_ = 0;
}

void TargetRowsCache::record(const int32_t* ctx, int32_t n_ctx, int32_t last_tok,
                             const int32_t* toks, const float* probs, int32_t n_topk) {
    if (!toks || !probs || n_topk <= 0 || n_ctx < 0) return;
    int32_t ord[kTargetRowTopK];
    int32_t m = 0;
    for (int32_t i = 0; i < n_topk && m < kTargetRowTopK; ++i) {
        if (probs[i] > 0.0f) ord[m++] = i;
    }
    // Canonical order: probability desc, then token id asc (deterministic).
    std::stable_sort(ord, ord + m, [&](int32_t x, int32_t y) {
        return probs[x] > probs[y] ||
               (probs[x] == probs[y] && toks[x] < toks[y]);
    });
    double sum = 0.0;
    for (int32_t k = 0; k < m; ++k) sum += double(probs[ord[k]]);
    if (sum <= 0.0) return;

    TargetRow r;
    r.sig = tru_address_signature(ctx, n_ctx, last_tok);
    r.last_token = last_tok;
    r.n = m;
    for (int32_t k = 0; k < m; ++k) {
        r.toks[k]  = toks[ord[k]];
        r.probs[k] = float(double(probs[ord[k]]) / sum);
    }
    const uint64_t sig = r.sig;
    auto it = rows_.find(sig);
    if (it != rows_.end()) {
        r.stamp = it->second.stamp; // keep eviction order of the replaced row
        it->second = r;
        return;
    }
    r.stamp = ++stamp_;
    if (rows_.size() >= kTargetRowsCap) {
        // Ring eviction: drop the oldest retained row.
        auto oldest = rows_.begin();
        for (auto e = rows_.begin(); e != rows_.end(); ++e)
            if (e->second.stamp < oldest->second.stamp) oldest = e;
        rows_.erase(oldest);
    }
    rows_.emplace(sig, r);
}

const TargetRow* TargetRowsCache::find(const int32_t* ctx, int32_t n_ctx,
                                       int32_t last_tok) const {
    const auto it = rows_.find(tru_address_signature(ctx, n_ctx, last_tok));
    if (it == rows_.end() || it->second.last_token != last_tok) return nullptr;
    return &it->second;
}

bool TargetRowsCache::rerank_depth1(const int32_t* ctx, int32_t n_ctx, int32_t anchor,
                                    int32_t* cand_toks, float* cand_probs, int32_t n_cand,
                                    float alpha, float p_floor) const {
    const TargetRow* r = find(ctx, n_ctx, anchor);
    if (!r || !cand_toks || !cand_probs || n_cand <= 0) return false;

    auto row_prob = [&](int32_t tok) -> double {
        for (int32_t k = 0; k < r->n; ++k)
            if (r->toks[k] == tok) return double(r->probs[k]);
        return 0.0;
    };
    double sum_q = 0.0, sum_s = 0.0;
    for (int32_t j = 0; j < n_cand; ++j) {
        const double q = cand_probs[j] > 0.0f ? double(cand_probs[j]) : 0.0;
        sum_q += q;
        sum_s += q * std::pow(row_prob(cand_toks[j]) + double(p_floor), double(alpha));
    }
    if (sum_q <= 0.0 || sum_s <= 0.0) return false;
    const double scale = sum_q / sum_s; // keep the original marginal mass
    for (int32_t j = 0; j < n_cand; ++j) {
        const double q = cand_probs[j] > 0.0f ? double(cand_probs[j]) : 0.0;
        const double s = q * std::pow(row_prob(cand_toks[j]) + double(p_floor),
                                      double(alpha));
        cand_probs[j] = float(s * scale);
    }
    ++applied_;
    return true;
}

// ------------------------------ UniSpec ------------------------------------

UniSpecScorer::UniSpecScorer(UniSpecParams params) : p_(params) {
    if (p_.vocab_hint == 0) p_.vocab_hint = 1;
}

void UniSpecScorer::reset() {
    uni_.clear();
    bi_.clear();
    tri_.clear();
    bi_order_.clear();
    tri_order_.clear();
    uni_total_ = 0.0;
    prev_ = prev2_ = -1;
    accept_ema_ = 0.5;
}

void UniSpecScorer::new_context() { prev_ = prev2_ = -1; }

void UniSpecScorer::add_next(WNext& w, int32_t c, double wt) {
    w.total += wt;
    for (auto& e : w.next) {
        if (e.first == c) { e.second += wt; return; }
    }
    w.next.emplace_back(c, wt);
    if (w.next.size() > p_.max_next) {
        // Cap per-context continuations: evict lowest weight, ties break on
        // the larger token id (deterministic).
        auto lo = w.next.begin();
        for (auto e = w.next.begin() + 1; e != w.next.end(); ++e)
            if (e->second < lo->second ||
                (e->second == lo->second && e->first > lo->first)) lo = e;
        w.next.erase(lo);
    }
}

void UniSpecScorer::evict_bounded() {
    while (bi_.size() > p_.max_bigram) {
        bi_.erase(bi_order_.front());
        bi_order_.pop_front();
    }
    while (tri_.size() > p_.max_trigram) {
        tri_.erase(tri_order_.front());
        tri_order_.pop_front();
    }
}

void UniSpecScorer::note_committed(const int32_t* toks, int32_t n, const float* conf) {
    if (!toks || n <= 0) return;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t tok = toks[i];
        if (!valid(tok)) { prev_ = prev2_ = -1; continue; }
        const double w = conf ? std::clamp(double(conf[i]), 0.0, 1.0) : 1.0;
        uni_[uint32_t(tok)] += w;
        uni_total_ += w;
        if (prev_ >= 0) {
            const uint64_t bk = uint64_t(uint32_t(prev_));
            auto it = bi_.find(bk);
            if (it == bi_.end()) { bi_order_.push_back(bk); it = bi_.emplace(bk, WNext{}).first; }
            add_next(it->second, tok, w);
            if (prev2_ >= 0) {
                const uint64_t tk = key_ctx(prev2_, prev_);
                auto jt = tri_.find(tk);
                if (jt == tri_.end()) { tri_order_.push_back(tk); jt = tri_.emplace(tk, WNext{}).first; }
                add_next(jt->second, tok, w);
            }
        }
        prev2_ = prev_;
        prev_ = tok;
    }
    evict_bounded();
}

void UniSpecScorer::note_round(int32_t n_acc, int32_t n_drafted) {
    const double ratio = n_drafted > 0
        ? std::clamp(double(n_acc) / double(n_drafted), 0.0, 1.0)
        : 0.0;
    accept_ema_ = p_.accept_decay * accept_ema_ + (1.0 - p_.accept_decay) * ratio;
}

double UniSpecScorer::uni_p(int32_t c) const {
    double u = 0.0;
    if (valid(c)) {
        const auto it = uni_.find(uint32_t(c));
        if (it != uni_.end()) u = it->second;
    }
    return (u + 1.0) / (uni_total_ + double(p_.vocab_hint));
}

double UniSpecScorer::bi_p(int32_t b, int32_t c) const {
    const double p1 = uni_p(c);
    if (!valid(b)) return p1;
    const auto it = bi_.find(uint64_t(uint32_t(b)));
    const double tb = it == bi_.end() ? 0.0 : it->second.total;
    double wbc = 0.0;
    if (it != bi_.end()) {
        for (const auto& e : it->second.next)
            if (e.first == c) { wbc = e.second; break; }
    }
    return (wbc + p_.beta_bigram * p1) / (tb + p_.beta_bigram);
}

double UniSpecScorer::score(int32_t a, int32_t b, int32_t c) const {
    const double p2 = bi_p(b, c);
    double p3 = p2; // unseen (a,b) context backs off to the bigram estimate
    if (valid(a) && valid(b)) {
        const auto it = tri_.find(key_ctx(a, b));
        if (it != tri_.end()) {
            double wabc = 0.0;
            for (const auto& e : it->second.next)
                if (e.first == c) { wabc = e.second; break; }
            p3 = (wabc + p_.beta_trigram * p2) / (it->second.total + p_.beta_trigram);
        }
    }
    return std::clamp(p_.lambda3 * p3 + p_.lambda2 * p2, 0.0, 1.0);
}

void UniSpecScorer::confidences(const int32_t* ctx, int32_t n_ctx,
                                const int32_t* drafts, int32_t n_drafts,
                                float* out) const {
    if (!drafts || !out || n_drafts <= 0) return;
    // Sequential chaining: draft i is conditioned on ctx ++ drafts[0..i-1].
    auto seq = [&](int32_t idx) -> int32_t {
        if (idx < 0) return -1;
        return idx < n_ctx ? ctx[idx] : drafts[idx - n_ctx];
    };
    for (int32_t i = 0; i < n_drafts; ++i) {
        const int32_t a = seq(n_ctx + i - 2);
        const int32_t b = seq(n_ctx + i - 1);
        const double s = score(a, b, drafts[i]);
        out[i] = float(std::clamp(s, double(p_.conf_floor), double(p_.conf_cap)));
    }
}

float UniSpecScorer::threshold() const {
    return p_.thresh_min + p_.thresh_gain * float(1.0 - accept_ema_);
}

int32_t UniSpecScorer::pruned_len(const float* confs, int32_t n) const {
    const float t = threshold();
    for (int32_t i = 0; i < n; ++i)
        if (confs[i] < t) return i;
    return n;
}

} // namespace uka
