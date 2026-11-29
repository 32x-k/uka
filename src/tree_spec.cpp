#include "uka/tree_spec.hpp"

namespace uka {

bool tree_spec_validate(const TreeSpec& t) {
    if (t.n_nodes < 1 || t.n_nodes > kMaxTreeNodes) return false;
    const uint32_t want =
        t.n_nodes == kMaxTreeNodes ? 0xffffffffu : ((1u << t.n_nodes) - 1u);
    if (t.valid_mask != want) return false;
    if (t.parent[0] != -1 || t.depth[0] != 0 || t.ancestor_mask[0] != 1u) return false;
    if (t.position_ids[0] != t.base_pos || t.conv_src[0][kTreeConvTaps - 1] != 0) return false;

    // path_indices must be a permutation of [0, n_nodes); rank[] inverts it.
    int32_t rank[kMaxTreeNodes];
    for (int32_t i = 0; i < kMaxTreeNodes; ++i) rank[i] = -1;
    for (int32_t r = 0; r < t.n_nodes; ++r) {
        const int32_t n = t.path_indices[r];
        if (n < 0 || n >= t.n_nodes || rank[n] != -1) return false;
        rank[n] = r;
    }

    uint32_t leaf_expect = want;
    int32_t max_depth = 0;
    for (int32_t i = 1; i < t.n_nodes; ++i) {
        const int32_t p = t.parent[i];
        if (p < 0 || p >= i) return false;
        if (t.depth[i] < 1 || t.depth[p] != t.depth[i] - 1) return false;
        if (t.ancestor_mask[i] != (t.ancestor_mask[p] | (1u << i))) return false;
        if (t.position_ids[i] != t.base_pos + t.depth[i]) return false;
        if (rank[p] >= rank[i]) return false; // DFS pre-order: parents first
        if (t.score[i] > t.score[p] + 1e-4f) return false; // path scores only decay
        leaf_expect &= ~(1u << p);

        for (int32_t j = 0; j < kTreeConvTaps - 1; ++j) {
            const int32_t v = t.conv_src[i][j];
            const int32_t want_depth = t.depth[i] - (kTreeConvTaps - 1 - j);
            if (want_depth >= 0) {
                // In-tree tap: must be the unique ancestor at want_depth
                // (strictly, since want_depth < depth[i]). No sibling leak.
                if (v < 0 || v >= t.n_nodes || v == i) return false;
                if (!(t.ancestor_mask[i] & (1u << v))) return false;
                if (t.depth[v] != want_depth) return false;
            } else if (v != want_depth) { // committed prefix at base_pos + v
                return false;
            }
        }
        if (t.conv_src[i][kTreeConvTaps - 1] != i) return false;
        if (t.depth[i] > max_depth) max_depth = t.depth[i];
    }
    for (int32_t j = 0; j < kTreeConvTaps - 1; ++j) {
        if (t.conv_src[0][j] != j - (kTreeConvTaps - 1)) return false;
    }
    return t.leaf_mask == leaf_expect && t.max_depth == max_depth;
}

} // namespace uka
