#pragma once

#include <cstdint>

namespace uka {

// Fixed-capacity flat POD describing one draft token tree produced by
// DForkTreeBuilder (fork-aware re-anchoring over a block-diffusion drafter's
// per-position marginals; cf. DForkTree, arXiv:2611.12356).
//
// Node 0 is always the root: the anchor token (the pending token at absolute
// sequence position base_pos). Every other node is a draft candidate; draft
// position k >= 1 corresponds to tree depth k. Nodes are stored sorted by
// (depth, path score desc), so parent[i] < i always holds.
inline constexpr int kMaxTreeNodes = 32; // node index fits in uint32_t masks
inline constexpr int kTreeConvTaps = 4;  // GDN causal conv: 3 history + current

struct TreeSpec {
    int32_t  n_nodes = 0; // N = B + 1 including the root
    int32_t  max_depth = 0;
    int32_t  base_pos = 0; // absolute position of the root (anchor) token

    int32_t  tokens[kMaxTreeNodes] = {};       // token id per node (root = anchor)
    int32_t  parent[kMaxTreeNodes] = {};       // parent index, -1 for the root
    int32_t  depth[kMaxTreeNodes] = {};        // root = 0
    uint32_t ancestor_mask[kMaxTreeNodes] = {};// self-inclusive ancestor bits (Attention)
    int32_t  conv_src[kMaxTreeNodes][kTreeConvTaps] = {}; // see below
    int32_t  position_ids[kMaxTreeNodes] = {}; // base_pos + depth
    int32_t  path_indices[kMaxTreeNodes] = {}; // DFS pre-order: rank -> node index
    float    score[kMaxTreeNodes] = {};        // path score = sum of log q' root->node
    uint32_t valid_mask = 0;                   // bits 0..n_nodes-1 set
    uint32_t leaf_mask  = 0;                   // nodes with no children
    uint32_t spine_mask = 0;                   // nodes whose whole path is rank-0 marginals
};

// conv_src[i][j] encodes the source of conv tap j (j = 0..3, tap 3 = current):
//   >= 0 : a tree node index; for j < 3 it is always a *strict* ancestor of i,
//          so sibling branches can never leak into each other's conv window.
//   <  0 : a committed token; absolute position = base_pos + conv_src[i][j]
//          (always in {-3,-2,-1}), i.e. committed conv_state column 3 + v.
inline constexpr bool tree_conv_is_prefix(int32_t v) { return v < 0; }
inline constexpr int32_t tree_conv_prefix_pos(int32_t v, int32_t base_pos) { return base_pos + v; }
inline constexpr int32_t tree_conv_prefix_col(int32_t v) { return v + kTreeConvTaps - 1; }

// Strict ancestor set for sequential state ops (GDN): ancestors excluding self.
inline constexpr uint32_t tree_strict_ancestors(const TreeSpec& t, int32_t i) {
    return t.ancestor_mask[i] & ~(1u << i);
}

// Structural sanity: ancestor closure, mask/depth/position consistency,
// conv_src resolution rules and DFS path ordering. Returns false on the first
// violated invariant.
bool tree_spec_validate(const TreeSpec& t);

} // namespace uka
