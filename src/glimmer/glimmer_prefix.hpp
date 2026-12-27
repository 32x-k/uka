#pragma once

#include "uka/glimmer_graph.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace uka::glimmer {

// One serial server, one model and a fixed prefill chunk size. All KV stays
// in the existing cache. Only a successful request can publish a new key.
class GlimmerPrefix {
    std::vector<int32_t> ids_;
    int64_t written_ = 0;

public:
    // Keep the unmodified prompt logits for exact repeats. Sampling, grammar
    // and penalties still start from scratch with the new request's settings.
    std::vector<float> logits;

    void clear() {
        ids_.clear();
        written_ = 0;
    }

    int64_t take(std::span<const int32_t> prompt, int64_t chunk, const GlimmerConfig& cfg) {
        int64_t start = 0;
        if (!prompt.empty() && !ids_.empty() && chunk > 0 && chunk <= cfg.slack_rows) {
            const auto match = std::mismatch(prompt.begin(), prompt.end(), ids_.begin(), ids_.end());
            const int64_t common = match.first - prompt.begin();
            const int64_t count = static_cast<int64_t>(prompt.size());
            if (common == count && prompt.size() == ids_.size() &&
                logits.size() == static_cast<size_t>(cfg.vocab)) {
                start = count;
            } else {
                // Preserve the original batch widths and recompute the last
                // chunk for fresh logits. Decode rows are never part of ids_.
                start = std::min(common, count - 1) / chunk * chunk;
            }
            // The query at start needs [start-window+1, start). A shorter
            // reply cannot restore any slot overwritten by an earlier one.
            const int64_t first = std::max<int64_t>(0, start - cfg.sliding_window + 1);
            if (written_ - cfg.ring_slots() > first) start = 0;
        }
        ids_.clear();
        if (!start) written_ = 0;
        return start;
    }

    void remember(std::span<const int32_t> prompt, int64_t position) {
        written_ = std::max(written_, position);
        ids_.assign(prompt.begin(), prompt.end());
    }
};

} // namespace uka::glimmer
