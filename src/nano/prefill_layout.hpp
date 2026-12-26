#pragma once
#include "reference.hpp"

namespace nano::prefill_layout {

// The two mixer layers and the two grouped passes all run on stream_of(0).
// Gather -> up -> activation -> down -> scatter. Up finishes reading x before
// down can write e. No peer transfer or HCP plan names any of these four views.
// The residual lives through the trunk, the draft temporary only after export.
// pre/eout are HCP targets, eout1c is an asynchronous peer destination and
// out holds shared FFN results through combine. Keep all four independent.
enum View { Mqa, Gdp, Gather, Down, Wide, Draft, Pre, Eout, Peer, Out, Count };
constexpr int out_row = D + R * D + R * H * V + H * R + H + H * V;
constexpr size_t jobs_cap = 64 * A;
constexpr int id_slots(int chunk) { return 2 * chunk; }
constexpr size_t hidden_floats(int chunk) { return size_t(chunk) * D; }
// remaining starts at the block's first token. A draft row embeds its
// successor, including the first token of the next block when it exists.
inline std::span<const int> draft_inputs(std::span<const int> remaining,
                                         size_t block) {
  require(block && block <= remaining.size());
  return remaining.subspan(1, std::min(block, remaining.size() - 1));
}

// Bound the high-water mark even on a 256-row tail of a 512 build.
constexpr size_t submit_limit(int chunk, int width) {
  return chunk > 256 ? jobs_cap / width : jobs_cap;
}

struct Layout {
  size_t rows;
  bool share;
  constexpr size_t bytes(View v) const {
    constexpr size_t widths[] = {4096,  H * V, A * L, A * L, 3 * D,
                                 2 * D, A * F, A * L, A * L, out_row};
    return rows * widths[v] * sizeof(float);
  }
  constexpr View owner(View v) const {
    if (!share)
      return v;
    if (v == Mqa || v == Gdp || v == Down)
      return Gather;
    return v == Draft ? Wide : v;
  }
  constexpr size_t saved() const {
    size_t n = 0;
    for (int i = 0; i < Count; ++i)
      if (owner(View(i)) != i)
        n += bytes(View(i));
    return n;
  }
  void bind(std::array<float **, Count> views) const {
    for (int i = 0; i < Count; ++i)
      *views[i] = *views[owner(View(i))];
  }
  // The caller allocates owners in arena order, then resolves the views.
  template <class Arena> float *allocate(Arena &arena, View v) const {
    if (owner(v) != v)
      return nullptr;
    return reinterpret_cast<float *>(arena.alloc(bytes(v)));
  }
};
static_assert(A * L >= 4096 && A * L >= H * V);
} // namespace nano::prefill_layout
