#pragma once

#include "uka/expert_aware_spec.hpp"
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

    // Most frequent observed continuations c of the exact trigram context
    // (a,b), ordered by count desc then token id asc. Fixed-size insertion
    // selection: no allocation in the tree-build hot path. Returns the count
    // written (<= max_n); out_counts may be nullptr.
    int32_t top_trigram_continuations(int32_t a, int32_t b,
                                      int32_t* out_toks, uint32_t* out_counts,
                                      int32_t max_n, uint32_t min_count = 1) const;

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
    // Optional predicted expert footprint per candidate (experts[j] belongs
    // to toks[j]); only read when DForkTreeParams::lambda_expert > 0.
    // nullptr => this position carries no expert information (treated as an
    // empty footprint: zero marginal cost, union unchanged).
    const ExpertSet* experts = nullptr;
    // Selector deltas [previous candidate slot][current candidate slot].
    // At the root only predecessor slot 0 is used (the anchor).
    const float* selector_edges = nullptr;
};

// A4B missing-candidate trigram graft. This is strictly draft-side: novel
// continuations observed in the committed prompt/generation n-gram stream
// (plus an optional compact Japanese suffix table supplied by the engine) are
// appended as low-scored children below off-spine parents. Verification still
// decides acceptance, so enabling it cannot change the target distribution;
// disabled (the default) it is bit-identical to the legacy builder.
struct JpGraftParams {
    bool    enabled         = false; // master switch; all other fields inert when false
    bool    dynamic_trigram = true;  // exact observed (a,b,c) continuations
    bool    static_suffix   = true;  // fill unused width from suffix_tokens
    int32_t width           = 1;     // novel children per off-spine parent, clamped to [0,4]
    int32_t max_per_tree    = 4;     // total novel nodes per tree, clamped to [0,16]
    uint32_t min_count      = 1;     // minimum exact-trigram occurrence count
    float   qscale          = 1.0f;  // dynamic q = weakest listed marginal q * qscale
    float   static_qscale   = 0.5f;  // static-table q multiplier relative to dynamic q
    float   static_trigger  = 0.5f;  // static fallback only when top marginal q < this
    int32_t max_table       = 128;   // engine-side scan cap (0 disables the table)
    std::vector<int32_t> suffix_tokens; // compact Japanese particles/endings/punct IDs

    static JpGraftParams from_env();
    bool active() const {
        return enabled && width > 0 && max_per_tree > 0 && qscale > 0.0f &&
               (dynamic_trigram || (static_suffix && !suffix_tokens.empty()));
    }
};

struct JpGraftStats {
    uint64_t parents_considered = 0;
    uint64_t dynamic_hits       = 0;
    uint64_t static_hits        = 0;
    uint64_t deduped            = 0;
    uint64_t injected           = 0;
};

struct DForkTreeParams {
    int32_t max_nodes    = kMaxTreeNodes - 1; // B draft nodes (excluding root)
    int32_t beam_width   = kMaxTreeNodes - 1; // W kept per depth; W >= B = exact
    int32_t max_forks    = kMaxTreeNodes - 1; // max off-argmax hops per path
    float   lambda_spine = 0.3f; // PMI weight while the prefix is all top-1
    float   lambda_fork  = 0.6f; // PMI weight once the path has left the spine
    // Expert-aware score penalty weight (EcoSpec-style): path score gains
    //   -lambda_expert * marginal_expert_cost(cand_set, ancestor_union)
    // per node, where the union is seeded by expert_base_union() and extended
    // along each path. The penalty is a *separate additive term* on the path
    // score — it never enters the PMI q' normalizer (no double counting).
    // 0 disables the feature entirely: identical behavior and bit-identical
    // trees vs a builder that never heard of experts.
    float   lambda_expert = 0.0f;
    double  selector_gamma = 0.0;
    // A4B missing-candidate graft; enabled == false by default, in which case
    // the builder takes exactly the legacy code path.
    JpGraftParams jp_graft;
};

class DForkTreeBuilder {
public:
    explicit DForkTreeBuilder(DForkTreeParams params = {});

    SuffixPmi&       pmi()       { return pmi_; }
    const SuffixPmi& pmi() const { return pmi_; }

    DForkTreeParams&       params_mut()       { return params_; }
    const DForkTreeParams& params()     const { return params_; }

    // Hot/cold marginal-cost model used when params_.lambda_expert > 0.
    ExpertCostModel&       expert_cost()       { return expert_cost_; }
    const ExpertCostModel& expert_cost() const { return expert_cost_; }

    // Union seeded into the root node before each build(): experts already
    // fetched/resident (e.g. TemporalRoutingTracker::recent_union() plus the
    // union of the previous verify step's footprints). Re-using them is free.
    ExpertSet&       expert_base_union()       { return expert_base_; }
    const ExpertSet& expert_base_union() const { return expert_base_; }

    // q'(c) = q(c) e^{lam T(a,b,c)} / (rho + sum_z q(z) e^{lam T(a,b,z)})
    double corrected_prob(const DForkCands& cl, int32_t idx,
                          int32_t a, int32_t b, double lambda) const;

    // Dynamic beam expansion + global top-B ancestor-closed selection.
    // cands[k] is the marginal candidate list for draft position k (tree
    // depth k+1). With selector edges and positive gamma, expand best-first
    // and optionally return the sum of selected draft-node reaches.
    // Returns out.n_nodes.
    int32_t build(int32_t anchor_id, int32_t base_pos,
                  const DForkCands* cands, int32_t n_positions,
                  TreeSpec& out, double* selector_reach = nullptr) const;

    // Generated (pre-selection) candidate pool of the last build().
    struct NodeInfo {
        int32_t token;
        int32_t parent; // index into nodes()
        int32_t depth;
        int32_t forks;  // off-argmax hops along this path
        float   score;  // path score = sum of log q' - lambda_expert * ea_cost
        bool    spine;  // every token on the path is a rank-0 marginal
        // Weighted marginal expert cost charged to this node (0 when
        // expert-aware scoring is off); already included in `score`.
        float   ea_cost = 0.0f;
        int32_t slot = 0;
        double  log_reach = 0.0;
    };
    const std::vector<NodeInfo>& nodes() const { return nodes_; }

    // Counters for the most recent build (reset at every build call). These
    // are inspection-only and do not affect construction.
    const JpGraftStats& jp_graft_stats() const { return jp_stats_; }

private:
    DForkTreeParams params_;
    SuffixPmi pmi_;
    ExpertCostModel expert_cost_;
    ExpertSet       expert_base_;
    mutable std::vector<NodeInfo>  nodes_;    // scratch kept for inspection
    mutable std::vector<ExpertSet> ea_union_; // per-node ancestor+base union (expert-aware only)
    mutable JpGraftStats jp_stats_;
};

} // namespace uka
