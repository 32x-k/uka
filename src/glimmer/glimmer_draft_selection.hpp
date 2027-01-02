#pragma once

#include "uka/glimmer_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace uka::glimmer::gpu::candidates {

struct Choice {
    float score;
    int32_t id;
};
constexpr int keep = 16;
static_assert(sizeof(Choice) == 2 * sizeof(float));

// A row contains the winners of disjoint vocabulary ranges. Gather only
// the global top 16 and give them consecutive IDs in vocabulary order.
// The scalar selector can then perform its usual FP64 transition walk,
// including both tie breaks. Its local predecessor 0 is the real anchor.
// Return false to use the entire vocabulary if a row is not compactable.
inline bool choose(std::span<Choice> choices, int columns, int vocab,
                   std::span<const float> gate, int rank,
                   std::span<const uint16_t> predecessor,
                   std::span<const uint16_t> successor, int32_t anchor,
                   std::span<int32_t> result) {
    if (columns < keep || vocab < keep || rank <= 0 || anchor < 0 || anchor >= vocab ||
        choices.size() != result.size() * columns || gate.size() != result.size() * rank ||
        predecessor.size() < size_t(vocab) * rank || successor.size() < size_t(vocab) * rank)
        return false;

    std::array<float, keep> logits;
    std::vector<uint16_t> codes(size_t(keep) * rank);
    for (size_t r = 0; r < result.size(); ++r) {
        auto row = choices.subspan(r * columns, columns);
        for (const auto& x : row) {
            if (x.id < 0 || x.id >= vocab || !std::isfinite(x.score)) return false;
        }
        std::partial_sort(row.begin(), row.begin() + keep, row.end(), [](Choice a, Choice b) {
            return a.score > b.score || (a.score == b.score && a.id < b.id);
        });
        std::sort(row.begin(), row.begin() + keep, [](Choice a, Choice b) { return a.id < b.id; });
        for (int i = 0; i < keep; ++i) {
            if (i && row[i].id == row[i - 1].id) return false;
            logits[i] = row[i].score;
            std::copy_n(successor.data() + size_t(row[i].id) * rank, rank,
                        codes.data() + size_t(i) * rank);
        }
        auto selected = result.subspan(r, 1);
        drafter_select(logits, 1, keep, gate.subspan(r * rank, rank), rank,
                       predecessor.subspan(size_t(anchor) * rank, rank), codes, 0, keep, selected);
        if (selected[0] >= 0) {
            anchor = row[selected[0]].id;
            selected[0] = anchor;
        }
    }
    return true;
}

} // namespace uka::glimmer::gpu::candidates
