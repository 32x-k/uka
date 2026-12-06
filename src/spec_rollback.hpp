#pragma once

#include <cstdint>
#include <span>

namespace uka::engine_detail {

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
