#pragma once

#include "uka/dforktree.hpp"
#include "uka/tree_spec.hpp"

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace uka {

// Opt-in switch for the Sequoia-style asymmetric tree builder. Only the exact
// string "1" enables it; unset, "0", or any other value keeps the legacy path.
inline bool sequoia_tree_requested() {
    const char* value = std::getenv("UKA_TREE_SEQUOIA");
    return value && std::string_view(value) == "1";
}

struct SequoiaTreeParams {
    int32_t max_nodes = kMaxTreeNodes - 1; // draft nodes excluding the root
};

// Exact small-budget dynamic program over depth x width. The input rows are
// the drafter's parallel per-position top-k marginals. Treating each listed
// marginal as the acceptance proxy conditional on reaching its prefix, the DP
// maximizes sum_v reach(v) over all prefix-closed draft trees within the node
// budget. It changes only the proposed candidate tree shape; verification is
// unchanged and therefore remains lossless.
class SequoiaTreeBuilder {
public:
    explicit SequoiaTreeBuilder(SequoiaTreeParams params = {});

    SequoiaTreeParams&       params_mut()       { return params_; }
    const SequoiaTreeParams& params()     const { return params_; }

    // cands[k] is the candidate row for tree depth k+1. At most
    // params_.max_nodes draft nodes are emitted. When expected_draft_nodes is
    // non-null it receives the DP objective (expected accepted draft tokens,
    // excluding the always-present target bonus token).
    int32_t build(int32_t anchor_id, int32_t base_pos,
                  const DForkCands* cands, int32_t n_positions,
                  TreeSpec& out, double* expected_draft_nodes = nullptr) const;

private:
    SequoiaTreeParams params_;
};

} // namespace uka
