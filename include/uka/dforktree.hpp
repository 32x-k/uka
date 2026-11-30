#pragma once

#include "uka/tree_spec.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uka {

// Smoothed unigram/bigram/trigram statistics counted over committed
// (target-generated) tokens; backs the fork-aware PMI correction
//   T(a,b,c) = clamp(log P(c|a,b) - log P(c), +-kClip)
// with interpolated Dirichlet smoothing:
//   P(c)     = (u(c)     + 1)               / (U + V)
//   P(c|b)   = (n(b,c)   + kBetaBigram  * P(c))   / (u(b)   + kBetaBigram)
//   P(c|a,b) = (n(a,b,c) + kBetaTrigram * P(c|b)) / (n(a,b) + kBetaTrigram)
// Unseen contexts back off smoothly (empty table -> T == 0 -> no correction).
class SuffixPmi {
public:
    static constexpr double kBetaBigram  = 20.0;
    static constexpr double kBetaTrigram = 60.0;
    static constexpr double kClip        = 10.0;
    static constexpr int    kTokenBits   = 21;
    static constexpr uint32_t kTokenSpace = 1u << kTokenBits; // covers 248K vocab

    explicit SuffixPmi(uint32_t vocab_hint = 262144);

    void reset();
    void new_context(); // break the (a,b) context chain at sequence boundaries
    void add_token(int32_t tok);
    void add_tokens(const int32_t* toks, std::size_t n);

    double unigram(int32_t c) const;
    double bigram(int32_t b, int32_t c) const;
    double trigram(int32_t a, int32_t b, int32_t c) const;
    double pmi(int32_t a, int32_t b, int32_t c) const; // clamped to +-kClip

    bool save(const char* path) const;
    bool load(const char* path);

    std::size_t unigram_entries() const { return uni_.size(); }
    std::size_t bigram_entries()  const { return bi_.size(); }
    std::size_t trigram_entries() const;
    uint64_t    tokens_seen()     const { return uni_total_; }
    uint32_t    vocab_hint()      const { return vocab_; }

private:
    struct TriCtx {
        uint64_t total = 0;                                  // n(a,b)
        std::vector<std::pair<int32_t, uint32_t>> next;      // (c, n(a,b,c))
    };

    static uint64_t key2(int32_t b, int32_t c) {
        return (uint64_t(uint32_t(b)) << kTokenBits) | uint32_t(c);
    }
    static uint64_t key_ctx(int32_t a, int32_t b) {
        return (uint64_t(uint32_t(a)) << kTokenBits) | uint32_t(b);
    }
    uint32_t uni_count(int32_t c) const;

    uint32_t vocab_;
    uint64_t uni_total_ = 0;
    std::unordered_map<uint32_t, uint32_t> uni_;
    std::unordered_map<uint64_t, uint32_t> bi_;  // (b,c) -> n(b,c)
    std::unordered_map<uint64_t, TriCtx>   tri_; // (a,b) -> {n(a,b), c -> n(a,b,c)}
    int32_t prev_  = -1;
    int32_t prev2_ = -1;
};

// Per-position top-M marginals from one drafter forward (M <= 16).
// probs hold the true marginal mass q(z); the tail rho = 1 - sum(probs) is
// retained implicitly as one neutral class in the normalizer (never dropped
// or renormalized into the candidates).
inline constexpr int kMaxBranch = 16;

struct DForkCands {
    int32_t n = 0;
    int32_t toks[kMaxBranch] = {};
    float   probs[kMaxBranch] = {}; // marginal q(z) in (0,1]; sum <= 1
};

struct DForkTreeParams {
    int32_t max_nodes    = kMaxTreeNodes - 1; // B draft nodes (excluding root)
    int32_t beam_width   = kMaxTreeNodes - 1; // W kept per depth; W >= B = exact
    int32_t max_forks    = kMaxTreeNodes - 1; // max off-argmax hops per path
    float   lambda_spine = 0.3f; // PMI weight while the prefix is all top-1
    float   lambda_fork  = 0.6f; // PMI weight once the path has left the spine
};

class DForkTreeBuilder {
public:
    explicit DForkTreeBuilder(DForkTreeParams params = {});

    SuffixPmi&       pmi()       { return pmi_; }
    const SuffixPmi& pmi() const { return pmi_; }

    DForkTreeParams&       params_mut()       { return params_; }
    const DForkTreeParams& params()     const { return params_; }

    // q'(c) = q(c) e^{lam T(a,b,c)} / (rho + sum_z q(z) e^{lam T(a,b,z)})
    double corrected_prob(const DForkCands& cl, int32_t idx,
                          int32_t a, int32_t b, double lambda) const;

    // Dynamic beam expansion + global top-B ancestor-closed selection.
    // cands[k] is the marginal candidate list for draft position k (tree
    // depth k+1); position 0's children of the root stay uncorrected.
    // Returns out.n_nodes.
    int32_t build(int32_t anchor_id, int32_t base_pos,
                  const DForkCands* cands, int32_t n_positions,
                  TreeSpec& out) const;

    // Generated (pre-selection) candidate pool of the last build().
    struct NodeInfo {
        int32_t token;
        int32_t parent; // index into nodes()
        int32_t depth;
        int32_t forks;  // off-argmax hops along this path
        float   score;  // path score = sum of log q'
        bool    spine;  // every token on the path is a rank-0 marginal
    };
    const std::vector<NodeInfo>& nodes() const { return nodes_; }

private:
    DForkTreeParams params_;
    SuffixPmi pmi_;
    mutable std::vector<NodeInfo> nodes_; // scratch kept for inspection
};

} // namespace uka
