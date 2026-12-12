#pragma once

#include <cstddef>
#include <cstdint>

namespace uka {

// Element offsets for the per-layer tree-verify indexer scratch. Fused EXL3
// rows are [q | k] per node; split GGUF projections store all q rows first and
// all k rows after the node capacity's q region. Both use the same total size.
struct TreeIndexerLayout {
    bool split_qk = false;
    size_t q_rows = 0;
    size_t k_rows = 0;
    size_t q_node_stride = 0;
    size_t k_node_stride = 0;
    size_t k_base_offset = 0;
    size_t total_elements = 0;
};

inline TreeIndexerLayout tree_indexer_layout(bool split_qk, uint32_t head_count,
                                             uint32_t key_length, size_t node_capacity) {
    TreeIndexerLayout layout;
    layout.split_qk = split_qk;
    layout.q_rows = size_t(head_count) * key_length;
    layout.k_rows = key_length;
    layout.q_node_stride = split_qk ? layout.q_rows : layout.q_rows + layout.k_rows;
    layout.k_node_stride = split_qk ? layout.k_rows : layout.q_rows + layout.k_rows;
    layout.k_base_offset = split_qk ? node_capacity * layout.q_rows : layout.q_rows;
    layout.total_elements = node_capacity * (layout.q_rows + layout.k_rows);
    return layout;
}

inline size_t tree_indexer_q_offset(const TreeIndexerLayout& layout, size_t node) {
    return node * layout.q_node_stride;
}

inline size_t tree_indexer_k_offset(const TreeIndexerLayout& layout, size_t node) {
    return layout.k_base_offset + node * layout.k_node_stride;
}

} // namespace uka
