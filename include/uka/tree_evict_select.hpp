#pragma once

#include "uka/dforktree.hpp"
#include "uka/sequoia_tree.hpp"
#include "uka/tree_evict_lut.hpp"

namespace uka {

struct TreeEvictChoice {
    TreeSpec spec;
    int nodes = 0;
    double expected = 0.0;
    double cost = 0.0;
    double score = -1.0;
};

inline TreeEvictChoice tree_evict_select(int32_t cur_tok, int pos0, int draft_nodes,
                                         const DForkCands* cands, DForkTreeBuilder& dfork,
                                         bool sequoia_on, TreeEvictSet set,
                                         bool selector = false, int draft_depth = kMaxTreeNodes - 1) {
    TreeEvictChoice best;
    SequoiaTreeBuilder sequoia;
    auto& params = dfork.params_mut();
    const int original_budget = params.max_nodes;
    for (int nodes : tree_evict_nodes(set)) {
        if (nodes > draft_nodes) break;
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
        const double cost = tree_evict_round_cost(set, nodes, pos0);
        const double score = expected / cost;
        if (score > best.score) {
            best.score = score;
            best.expected = expected;
            best.cost = cost;
            best.nodes = nodes;
            best.spec = candidate;
        }
    }
    params.max_nodes = original_budget;
    return best;
}

} // namespace uka
