#pragma once

#include <algorithm>
#include <span>

namespace uka {

// Deterministic prefill chunk planner for paths that snapshot recurrent state at
// deliberate chat boundaries (the fixed system prefix and the end of each
// `<|im_start|>assistant\n` header). Without boundaries this is the legacy
// fixed-size chunker. With any boundary, chunk ends depend only on the absolute
// position and the boundary set: every boundary ends a chunk exactly, and the
// chunk after it returns to the `grid` phase. A later chat turn renders the same
// boundaries for its shared prefix, so a cold prefill and a warm continuation
// restored at any of those boundaries execute the same chunk sequence.
inline int boundary_prefill_chunk_rows(int cur_pos, int remaining, int max_rows,
                                       std::span<const int> boundaries, int grid) {
    const int count = std::min(max_rows, remaining);
    if (boundaries.empty() || count <= 0) return count;
    int target = cur_pos + count;
    for (const int boundary : boundaries) {
        if (boundary > cur_pos && boundary < target) target = boundary;
    }
    if (grid > 0 && cur_pos % grid != 0) target = std::min(target, (cur_pos / grid + 1) * grid);
    return std::max(1, target - cur_pos);
}

// Pool whole MoE chunks only up to the next aligned checkpoint or chat
// boundary. The recurrent layers still execute the original grid one chunk
// at a time. Leave partial chunks (including realignment) to the base planner.
inline int layer_first_prefill_rows(int pos, int remaining, int grid, int alignment,
                                    std::span<const int> boundaries) {
    if (pos % grid == 0) {
        int limit = std::min(remaining, alignment - pos % alignment);
        for (int b : boundaries)
            if (b > pos) limit = std::min(limit, b - pos);
        if (limit >= grid) return limit / grid * grid;
    }
    return boundary_prefill_chunk_rows(pos, remaining, grid, boundaries, grid);
}

// The last branch point strictly inside (begin, end). For a chat prompt this is
// the final generation header when a suffix (for example the thinking-off
// `<think>\n\n</think>\n\n` block) follows it; the next turn re-renders the
// same tokens up to that header and diverges right after it. A branch point at
// `end` is the post-prefill state and is left to the caller's post-prefill save.
inline int last_interior_branch_point(std::span<const int> points, int begin, int end) {
    int best = 0;
    for (const int point : points) {
        if (point > begin && point < end) best = std::max(best, point);
    }
    return best;
}

} // namespace uka
