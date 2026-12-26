#pragma once

#include <cstdint>
#include <span>

namespace uka::engine_detail {

// Commit replays the accepted path. Only a later child can read a staged
// recurrent matrix, including when the accepted terminal is itself a leaf.
constexpr uint32_t replay_leaf_mask(std::span<const int32_t> parents) {
    if (parents.empty() || parents.size() > 31 || parents[0] != -1) return 0;
    uint32_t leaves = (1u << parents.size()) - 1;
    for (int i = 1; i < int(parents.size()); ++i) {
        if (parents[i] < 0 || parents[i] >= i) return 0;
        leaves &= ~(1u << parents[i]);
    }
    return leaves;
}

// Restore the two-token PLE history and replay the committed verify rows.
// The uncommitted suffix and the next pending token stay out of the history.
inline void restore_ple_token_history(int32_t (&history)[2],
                                      const int32_t snapshot[2],
                                      std::span<const int32_t> verified,
                                      int n_keep) {
    history[0] = snapshot[0];
    history[1] = snapshot[1];
    for (int t = 0; t < n_keep; ++t) {
        history[0] = history[1];
        history[1] = verified[t];
    }
}

} // namespace uka::engine_detail
