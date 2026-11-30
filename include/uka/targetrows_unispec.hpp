#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uka {

// ------------------------------ shared bits --------------------------------
// 64-bit FNV-1a context signature. A "row address" is the full token context a
// target distribution was computed at (TargetRows, arXiv:2610.29210). The
// signature identifies that context exactly over the tokens the caller
// supplies; the engine passes the committed tail (kTargetCtxTail), so a row is
// reused only when both the anchor and the recent prefix match.
constexpr uint64_t kTruSigSeed = 14695981039346656037ull;

constexpr uint64_t tru_sig_push(uint64_t h, int32_t tok) {
    const uint32_t t = static_cast<uint32_t>(tok);
    for (int b = 0; b < 4; ++b) {
        h ^= (t >> (8 * b)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}

constexpr uint64_t tru_sig_finish(uint64_t h, uint64_t n) {
    h ^= n + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 1099511628211ull;
    return h;
}

// Signature of the address ctx ++ [last_tok].
uint64_t tru_address_signature(const int32_t* ctx, int32_t n_ctx, int32_t last_tok);

// ------------------------------ TargetRows ---------------------------------
// Retained top-K target rows. Each verify pass computes next-token
// distributions ("rows") at candidate prefixes; a stored row is reused to
// steer the *draft-side* first branch (tree depth 1) of a later round only
// when its address matches the new root context exactly — strict prefix
// alignment: identical context signature AND identical final anchor token.
// Reranking only reorders draft candidates; verification is untouched, so the
// emitted distribution stays exactly the target's.
inline constexpr int kTargetRowTopK = 8;  // top-K stored per retained row
inline constexpr int kTargetRowsCap = 64; // ring bound, oldest evicted first
inline constexpr int kTargetCtxTail = 64; // engine-side address tail window

struct TargetRow {
    uint64_t sig  = 0;                     // address signature (ctx ++ last_tok)
    int32_t  last_token = -1;              // final address token (next anchor)
    int32_t  n = 0;
    int32_t  toks[kTargetRowTopK] = {};
    float    probs[kTargetRowTopK] = {};   // normalized, prob-desc then tok-asc
    uint64_t stamp = 0;                    // insertion order for ring eviction
};

class TargetRowsCache {
public:
    void reset();

    // Retain the target's top-K next-token distribution computed at the
    // address ctx[0..n_ctx-1] ++ [last_tok]. Probs are renormalized and stored
    // in canonical (prob desc, token asc) order; non-positive probs dropped.
    // A later record at the same address replaces the earlier row.
    void record(const int32_t* ctx, int32_t n_ctx, int32_t last_tok,
                const int32_t* toks, const float* probs, int32_t n_topk);

    // Exact row at the address ctx ++ [last_tok], or nullptr.
    const TargetRow* find(const int32_t* ctx, int32_t n_ctx, int32_t last_tok) const;

    // Rerank/boost depth-1 draft candidates with the row retained for the
    // address (committed ctx ++ anchor). Applies only when a row exists at
    // exactly that address; otherwise the candidate list is left untouched
    // (bit-identical). Blend per candidate j:
    //   s_j = q_j * (p_j + p_floor)^alpha,  p_j = row prob of tok j (or 0)
    // then renormalized so sum(s) = sum(q): the marginal-mass/tail convention
    // of DForkCands is preserved. Returns true iff applied.
    bool rerank_depth1(const int32_t* ctx, int32_t n_ctx, int32_t anchor,
                       int32_t* cand_toks, float* cand_probs, int32_t n_cand,
                       float alpha = 1.0f, float p_floor = 1e-4f) const;

    std::size_t size()    const { return rows_.size(); }
    uint64_t    applied() const { return applied_; }

private:
    std::unordered_map<uint64_t, TargetRow> rows_; // key: address signature
    uint64_t stamp_ = 0;
    mutable uint64_t applied_ = 0;
};

// ------------------------------ UniSpec ------------------------------------
// Confidence-weighted N-gram draft scorer: committed tokens update
// bigram/trigram continuation tables with a per-token weight taken from the
// target's own confidence history (e.g. the top-1 prob the target assigned to
// the emitted token; 1.0 neutral when no target prob was recorded, which
// keeps counts as plain n-gram statistics). High-confidence target outputs
// strengthen their n-grams; entropic outputs add little weight, so the scorer
// favors continuations the target itself was sure of.
//
// All tables are hard-bounded (FIFO eviction) and every score/threshold is a
// deterministic function of the observed history. The dynamic prune
// threshold tracks the realized acceptance rate (EMA): relaxed after rounds
// that accept well, stricter after rejections. Lightweight API usable by the
// suffix-draft path or alongside BanditSpec arm scoring.
struct UniSpecParams {
    double   beta_bigram   = 8.0;
    double   beta_trigram  = 24.0;
    double   lambda3       = 0.7;   // trigram share of the blended score
    double   lambda2       = 0.3;   // bigram share
    float    conf_floor    = 0.02f; // emitted per-draft confidence bounds
    float    conf_cap      = 0.995f;
    float    thresh_min    = 0.05f; // dynamic prune threshold band
    float    thresh_gain   = 0.45f; // threshold = min + gain * (1 - accept_ema)
    double   accept_decay  = 0.9;
    uint32_t vocab_hint    = 262144;
    std::size_t max_bigram  = 8192;   // bounded context tables (FIFO evict)
    std::size_t max_trigram = 16384;
    std::size_t max_next    = 16;     // per-context continuation cap
};

class UniSpecScorer {
public:
    explicit UniSpecScorer(UniSpecParams params = {});

    void reset();
    void new_context(); // break the (a,b) n-gram chain at sequence boundaries

    // Feed committed tokens; optional conf[] = target confidence per token
    // (e.g. its top-1 prob when emitted; nullptr -> 1.0 neutral weights).
    void note_committed(const int32_t* toks, int32_t n, const float* conf = nullptr);

    // Feed one verify round outcome; drives the dynamic prune threshold.
    void note_round(int32_t n_acc, int32_t n_drafted);

    // Interpolated confidence-weighted score P(c | a,b) in [0,1]:
    //   lambda3 * P3(c|a,b) + lambda2 * P2(c|b)
    // with Dirichlet backoff P3 -> P2 -> P1 (unseen contexts back off).
    double score(int32_t a, int32_t b, int32_t c) const;

    // Per-draft-token estimated acceptance confidence: sequential chaining —
    // draft i is scored against (ctx ++ drafts[0..i-1]). Output clamped to
    // [conf_floor, conf_cap].
    void confidences(const int32_t* ctx, int32_t n_ctx,
                     const int32_t* drafts, int32_t n_drafts, float* out) const;

    // Dynamic prune threshold in [thresh_min, thresh_min + thresh_gain]:
    // rises when recent rounds accept little, falls after good rounds.
    float threshold() const;

    // Longest prefix of confs[] whose every entry is >= threshold().
    int32_t pruned_len(const float* confs, int32_t n) const;

    double      accept_ema()      const { return accept_ema_; }
    std::size_t unigram_entries() const { return uni_.size(); }
    std::size_t bigram_entries()  const { return bi_.size(); }
    std::size_t trigram_entries() const { return tri_.size(); }

private:
    struct WNext {
        double total = 0.0;
        std::vector<std::pair<int32_t, double>> next; // (token, weight)
    };
    static constexpr int kTokenBits = 21; // same token packing as SuffixPmi
    static constexpr uint32_t kTokenSpace = 1u << kTokenBits;
    static bool valid(int32_t t) { return t >= 0 && uint32_t(t) < kTokenSpace; }
    static uint64_t key_ctx(int32_t a, int32_t b) {
        return (uint64_t(uint32_t(a)) << kTokenBits) | uint32_t(b);
    }
    void add_next(WNext& w, int32_t c, double wt);
    void evict_bounded();
    double uni_p(int32_t c) const;
    double bi_p(int32_t b, int32_t c) const;

    UniSpecParams p_;
    std::unordered_map<uint32_t, double> uni_; // token -> weighted count
    std::unordered_map<uint64_t, WNext>  bi_;  // b    -> continuations
    std::unordered_map<uint64_t, WNext>  tri_; // (a,b)-> continuations
    std::deque<uint64_t> bi_order_, tri_order_; // FIFO eviction order
    double  uni_total_ = 0.0;
    int32_t prev_ = -1, prev2_ = -1;
    double  accept_ema_ = 0.5;
};

} // namespace uka
