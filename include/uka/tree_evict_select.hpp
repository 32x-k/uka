#pragma once

#include "uka/dforktree.hpp"
#include "uka/ngram_branch.hpp"
#include "uka/sequoia_tree.hpp"
#include "uka/tree_evict_lut.hpp"

#include <cmath>

namespace uka {

struct TreeEvictChoice {
    TreeSpec spec;
    int nodes = 0;
    double expected = 0.0;
    double cost = 0.0;
    double score = -1.0;
    TreeSpec pre_ngram_spec;
    bool ngram_injected = false;
    NgramBranchInjectionStats ngram_stats;
};

inline double tree_evict_ngram_v2_expected(const TreeSpec& candidate) {
    double expected = 1.0;
    for (int node = 1; node < candidate.n_nodes; ++node)
        expected += std::exp(static_cast<double>(candidate.score[node]));
    return expected;
}

inline TreeEvictChoice tree_evict_candidate_choice(int32_t cur_tok, int pos0, int nodes,
                                                   const DForkCands* cands, DForkTreeBuilder& dfork,
                                                   bool sequoia_on, TreeEvictSet set,
                                                   bool selector = false, int draft_depth = kMaxTreeNodes - 1,
                                                   const NgramBranchLookup* ngram_lookup = nullptr,
                                                   const NgramBranchParams* ngram_params = nullptr) {
    TreeEvictChoice choice;
    SequoiaTreeBuilder sequoia;
    auto& params = dfork.params_mut();
    const int original_budget = params.max_nodes;
    TreeSpec candidate;
    double expected = 1.0;
    if (nodes == 1) {
        candidate.n_nodes = 1;
        candidate.base_pos = pos0;
        candidate.tokens[0] = cur_tok;
        candidate.parent[0] = -1;
        candidate.valid_mask = 1;
        candidate.leaf_mask = 1;
        candidate.spine_mask = 1;
        candidate.ancestor_mask[0] = 1;
    } else {
        params.max_nodes = nodes - 1;
        const int depth = std::min(params.max_nodes, draft_depth);
        if (sequoia_on) {
            sequoia.params_mut().max_nodes = params.max_nodes;
            double seq_expected = 0.0;
            sequoia.build(cur_tok, pos0, cands, depth, candidate,
                          &seq_expected);
            expected += seq_expected;
        } else if (selector) {
            double reach = 0.0;
            dfork.build(cur_tok, pos0, cands, depth, candidate, &reach);
            expected += reach;
        } else {
            dfork.build(cur_tok, pos0, cands, depth, candidate);
            // The diffusion marginals model each child given its drafted
            // prefix. Sum the resulting node reach probabilities, plus the
            // target token returned at the terminal node.
            double reach[kMaxTreeNodes] = {1.0};
            for (int node = 1; node < candidate.n_nodes; ++node) {
                const auto& row = cands[candidate.depth[node] - 1];
                for (int j = 0; j < row.n; ++j) {
                    if (row.toks[j] == candidate.tokens[node]) {
                        reach[node] = reach[candidate.parent[node]] * row.probs[j];
                        break;
                    }
                }
                expected += reach[node];
            }
        }
    }
    params.max_nodes = original_budget;
    if (ngram_lookup && ngram_params && ngram_params->enabled && ngram_params->v2) {
        choice.pre_ngram_spec = candidate;
        NgramBranchInjectionStats injection_stats;
        if (ngram_branch_inject(candidate, *ngram_lookup, 0.0f, *ngram_params,
                                &injection_stats, nodes)) {
            choice.ngram_injected = true;
            choice.ngram_stats = injection_stats;
            expected = tree_evict_ngram_v2_expected(candidate);
        }
    }
    const double expect_scale = tree_evict_expect_scale();
    choice.expected = expect_scale == 1.0 ? expected : 1.0 + (expected - 1.0) * expect_scale;
    choice.cost = tree_evict_round_cost(set, nodes, pos0);
    choice.score = choice.cost > 0.0 ? choice.expected / choice.cost : -1.0;
    choice.nodes = nodes;
    choice.spec = candidate;
    return choice;
}

inline TreeEvictChoice tree_evict_select(int32_t cur_tok, int pos0, int draft_nodes,
                                         const DForkCands* cands, DForkTreeBuilder& dfork,
                                         bool sequoia_on, TreeEvictSet set,
                                         bool selector = false, int draft_depth = kMaxTreeNodes - 1,
                                         const NgramBranchLookup* ngram_lookup = nullptr,
                                         const NgramBranchParams* ngram_params = nullptr) {
    TreeEvictChoice best;
    const int min_nodes = tree_evict_min_nodes();
    for (int pass = 0; pass < 2 && best.nodes == 0; ++pass) {
        for (int nodes : tree_evict_nodes(set)) {
            if (nodes > draft_nodes) break;
            if (pass == 0 && nodes != 1 && nodes < min_nodes) continue;
            const auto choice = tree_evict_candidate_choice(cur_tok, pos0, nodes, cands, dfork,
                                                            sequoia_on, set, selector, draft_depth,
                                                            ngram_lookup, ngram_params);
            if (choice.score > best.score) {
                best = choice;
            }
        }
    }
    return best;
}

} // namespace uka
