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

// Keep the projection pitch fixed for a short final block. Filling only
// the row-local transforms up to a tile boundary can save several complete
// passes over the model. No padding may enter causal state or MoE routing.
constexpr int tail_pitch(int n, int cap) {
  if (n < 5 || n >= cap)
    return n;
  int width = 8;
  while (width < n)
    width *= 2;
  if (width <= cap && 4 * n >= 3 * width)
    return width;
  return n;
}

// Bound the high-water mark even on a 256-row tail of a 512 build.
constexpr size_t submit_limit(int chunk, int width) {
  return chunk > 256 ? jobs_cap / width : jobs_cap;
}

// A run of 3, 5..7 or 11..15 rows costs at least two reads of the
// expert. Spend only otherwise unused slots on the same device to fold
// that tail into one 4-, 8- or 16-row job. Full tiles stay unchanged.
constexpr int expert_padding(int rows, int spare) {
  int r = rows % 16;
  int extra = r == 3 ? 1 : (r >= 5 && r < 8) ? 8 - r : r >= 11 ? 16 - r : 0;
  return extra <= spare ? extra : 0;
}

// Half microseconds for a 512-token chunk. The 8060S returns complete
// 32-row tiles while computing the tails. Only the longer interval and
// the final tail transfer are on the critical path.
constexpr int staged_padding(int n, int spare, bool peer) {
  int r = n % 32;
  if (r >= (peer ? 21 : 17) && 32 - r <= spare)
    return 32 - r;
  r %= 16;
  if (r >= (peer ? 9 : 10) && 16 - r <= spare)
    return 16 - r;
  return expert_padding(n, spare);
}

struct StagedCost {
  int primary, full, tail, back;

  constexpr int peer() const {
    // 'full' counts tiles at 50 us each with 15 us to return a tile.
    return full * 100 + std::max(30 * full, tail) + back;
  }
  constexpr void add(const StagedCost &v) {
    primary += v.primary;
    full += v.full;
    tail += v.tail;
    back += v.back;
  }
};

constexpr StagedCost staged_cost(int n) {
  constexpr int cost[2][5] = {{12, 14, 18, 26, 34}, {37, 39, 44, 58, 64}};
  int local = n + staged_padding(n, 16, false);
  int peer = n + staged_padding(n, 16, true);
  StagedCost c{41 * (local >> 5), peer >> 5, 0, peer % 32};
  for (int k = 0; k < 5; ++k) {
    c.primary += ((local >> k) & 1) * cost[0][k];
    c.tail += ((peer >> k) & 1) * cost[1][k];
  }
  return c;
}

inline std::array<bool, E> staged_runs(const std::array<int, E> &ends,
                                       const std::array<bool, E> &hot,
                                       bool attention) {
  struct Choice {
    int id;
    StagedCost cost;
  };
  std::array<Choice, E> choices;
  int count = 0;
  StagedCost load{};
  int budget = attention ? 13800 : 8800;
  for (int i = 0, first = 0; i < E; first = ends[i++]) {
    if (first == ends[i])
      continue;
    auto v = staged_cost(ends[i] - first);
    if (hot[i]) {
      choices[count++] = {i, v};
      budget += v.primary;
    } else {
      load.add(v);
    }
  }
  // Spend the peer's head start on the best exchange ratios first.
  std::sort(choices.begin(), choices.begin() + count, [](auto &a, auto &b) {
    auto weight = [](StagedCost c) { return 100 * c.full + c.tail + c.back; };
    int x = weight(a.cost) * b.cost.primary;
    int y = weight(b.cost) * a.cost.primary;
    return x == y ? a.id < b.id : x < y;
  });
  std::array<bool, E> move{};
  int left = count;
  for (int i = 0; i < count && left > 1 && budget > load.peer(); ++i) {
    const auto &item = choices[i];
    auto next = load;
    next.add(item.cost);
    // Moving the run must shorten the slower stream.
    if (next.peer() < budget) {
      move[item.id] = true;
      load = next;
      budget -= item.cost.primary;
      --left;
    }
  }
  return move;
}


// The mixer and shared expert run on the primary while the secondary
// executes whole expert runs. Estimate each tile in half microseconds
// on a large block, including a per-row charge for return traffic.
constexpr int run_cost(int n, bool peer, bool half = false) {
  // Columns correspond to 1, 2, 4, 8, 16 and 32 rows on R9700 and 8060S.
  constexpr int costs[2][6] = {{16, 18, 20, 28, 48, 64},
                               {30, 36, 42, 56, 90, 120}};
  constexpr int small[2][6] = {{12, 14, 18, 26, 34, 41},
                               {37, 39, 44, 58, 64, 100}};
  auto c = half ? small[peer] : costs[peer];
  n += expert_padding(n, 16);
  int t = (n >> 5) * c[5] + (peer ? n : 0);
  for (int i = 0; i < 5; ++i)
    t += ((n >> i) & 1) * c[i];
  return t;
}
inline std::array<bool, E> peer_runs(const std::array<int, E> &ends,
                                     const std::array<bool, E> &hot,
                                     bool attention = false) {
  auto rows = [&](int id) { return ends[id] - (id ? ends[id - 1] : 0); };
  std::array<bool, E> move{};
  // The 256-token block has 1.8 ms of overlap, or 3.1 ms once
  // attention selects a full top-k. The 512-token budget is 4 ms.
  // A move shortens the primary stream and lengthens the peer
  // stream, so debit both costs.
  const bool half = ends.back() == 256 * A;
  int slack = half ? (attention ? 6200 : 3600) : 8000;
  int left = 0;
  for (int i = 0; i < E; ++i) {
    int n = rows(i);
    left += hot[i] && n > 0;
    slack += hot[i] ? run_cost(n, false, half) : -run_cost(n, true, half);
  }
  for (int i = 0; i < E && slack > 0 && left > 1; ++i) {
    int n = rows(i);
    if (hot[i] && n >= 16) {
      int delta = run_cost(n, false, half) + run_cost(n, true, half);
      if (delta <= slack) {
        move[i] = true;
        slack -= delta;
        --left;
      }
    }
  }
  return move;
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
