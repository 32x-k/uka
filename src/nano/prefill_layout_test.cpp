#include "descriptor_slots.hpp"
#include "prefill_layout.hpp"
#include "prompt_prefix.hpp"
#include <bit>
#include <cstdio>

using nano::require;
namespace descriptor = nano::descriptor;
using namespace nano::prefill_layout;

namespace {
struct FakeArena {
  float slots[Count]{};
  size_t size[Count]{};
  int n = 0;
  float *alloc(size_t bytes) {
    size[n] = bytes;
    return &slots[n++];
  }
};

using Views = std::array<float *, Count>;

// Concurrent uses, including the old contents read by the last consumer.
// Treat HCP/peer targets and the shared FFN result as live for the whole pass.
bool valid(const Views &p) {
  enum Stage : unsigned {
    Attention = 1,
    Recurrence = 2,
    GatherRows = 4,
    Up = 8,
    ProjectDown = 16,
    Scatter = 32,
    DraftStep = 64
  };
  constexpr unsigned trunk =
      Attention | Recurrence | GatherRows | Up | ProjectDown | Scatter;
  constexpr unsigned all = trunk | DraftStep;
  constexpr unsigned live[] = {Attention,
                               Recurrence,
                               GatherRows | Up,
                               ProjectDown | Scatter,
                               trunk,
                               DraftStep,
                               all,
                               all,
                               all,
                               all};
  for (int i = 0; i < Count; ++i)
    for (int j = 0; j < i; ++j)
      if (p[i] == p[j] && (live[i] & live[j]))
        return false;
  return true;
}

void check(Layout l) {
  FakeArena arena;
  Views p{};
  std::array<float **, Count> refs{};
  size_t bytes = 0;
  for (int i = 0; i < Count; ++i) {
    p[i] = l.allocate(arena, View(i));
    refs[i] = &p[i];
    bytes += l.bytes(View(i));
  }
  l.bind(refs);
  require(valid(p));
  for (int i = 0; i < Count; ++i) {
    require(p[i] && arena.size[p[i] - arena.slots] >= l.bytes(View(i)));
    if (!l.share)
      require(p[i] == &arena.slots[i]);
  }
  for (int i = 0; i < arena.n; ++i)
    bytes -= arena.size[i];
  require(bytes == l.saved() && bytes == (l.share ? l.rows * 77824 : 0));
  require((p[Mqa] == p[Down]) == l.share);
  require((p[Wide] == p[Draft]) == l.share);
  for (auto v : {Wide, Pre, Eout, Peer, Out}) {
    auto bad = p;
    bad[v] = p[Gather];
    require(!valid(bad));
  }
}
} // namespace

void check_capacity(const char *path);

int main(int argc, char **argv) {
  require(argc <= 2);

  {
    nano::CommittedPrompt turn;
    std::vector<int> input{4, 5, 6, 7}, output{10, 11, 12};
    std::vector<int> follow{4, 5, 6, 7, 10, 11, 12, 13};
    require(!turn.matches(follow, 6));
    turn.remember(input, output, 6);
    require(turn.matches(follow, 6));
    for (int i = 0; i < 8; ++i) {
      ++follow[i];
      require(turn.matches(follow, 6) == (i >= 6));
      --follow[i];
      require(turn.matches(std::span(follow).first(i), 6) == (i > 6));
      require(turn.matches(follow, i) == (i == 6));
    }
    turn.clear();
    require(!turn.matches(follow, 6));
    turn.remember(input, std::span(output).first(1), 4);
    require(turn.matches(follow, 4));
    turn.remember(input, output, 4);
    require(!turn.matches(follow, 4));
    turn.remember(input, {}, 4);
    require(!turn.matches(follow, 4));
    turn.remember({}, output, 2);
    require(!turn.matches(output, 2));

    nano::PromptPrefix restore;
    std::vector<int> large(2048, 10);
    restore.remember_at(large, 1547, false);
    ++large[1547];
    const auto branch = restore.take(large, false);
    require(branch.block == 1547 && branch.end == 0);
    const auto expired = restore.take(large, false);
    require(expired.block == 0 && expired.end == 0);
    restore.remember_at(large, 1547, true);
    --large[1547];
    const auto stale = restore.take(large, true);
    require(stale.block == 0 && stale.end == 0);
  }

  {
    using Prefix = nano::PromptPrefix;
    Prefix prefix;
    std::vector<int> p(2048, 1001);
    p[1] = 3;
    require(Prefix::edit_point(p, 0, 1536) == 1984);
    require(Prefix::edit_point(p, 1984, 0) == 0);
    require(Prefix::edit_point(std::span(p).first(1541), 0, 1536) == 0);
    p[1031] = 3;
    require(Prefix::edit_point(p, 0, 1536) == 1024);
    require(Prefix::edit_point(p, 7, 1543) == 1031);
    require(Prefix::edit_point(p, 7, 1031) == 0);
    for (bool drafts : {false, true}) {
      for (int i : {1030, 1031, 1032, 1543, 1544}) {
        prefix.remember_at(p, 1543, drafts, 1031);
        ++p[i];
        auto hit = prefix.take(p, drafts);
        require(hit.cut == (i < 1031 + int(drafts) ? 0 : 1031));
        require(hit.block == (i < 1543 + int(drafts) ? 0 : 1543));
        require(hit.end == 0 && prefix.take(p, drafts).cut == 0);
        --p[i];
      }
      prefix.remember_at(p, 1543, drafts, 1031);
      require(prefix.take(std::span(p).first(1031), drafts).cut == 0);
      prefix.remember_at(p, 1543, drafts, 1031);
      require(prefix.take(p, !drafts).cut == 0);
    }
  }

  {
    nano::PromptPrefix prefix;
    std::vector<int> p(1026, 7);
    constexpr int width = 512;
    auto save = [&](int n, bool mtp) {
      prefix.remember(std::span(p).first(n), width, mtp);
    };
    for (bool mtp : {false, true}) {
      for (int n : {1, 511, 512, 513, 1023, 1024, 1025}) {
        int k = n <= 512 ? 0 : n <= 1024 ? 512 : 1024;
        require(nano::PromptPrefix::boundary(n, width) == k);
        save(n, mtp);
        auto longer = prefix.take(p, mtp);
        require(longer.block == k && longer.end == n);
        auto consumed = prefix.take(p, mtp);
        require(consumed.block == 0 && consumed.end == 0);
        save(n, mtp);
        auto exact = prefix.take(std::span(p).first(n), mtp);
        require(exact.block == k && exact.end == n);
      }
      save(1025, mtp);
      auto shorter = prefix.take(std::span(p).first(1024), mtp);
      require(shorter.block == 0 && shorter.end == 0);
      save(1025, mtp);
      auto changed = prefix.take(p, !mtp);
      require(changed.block == 0 && changed.end == 0);
      for (int i : {0, 511, 1023, 1024, 1025}) {
        save(1025, mtp);
        ++p[i];
        auto split = prefix.take(p, mtp);
        require(split.block == (i < 1024 + int(mtp) ? 0 : 1024));
        require(split.end == (i < 1025 ? 0 : 1025));
        --p[i];
      }
    }
  }

  for (int length : {1, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
                     1911, 2047, 2048, 2049, 4096, 8192, 16384}) {
    std::vector<int> prompt(length);
    std::iota(prompt.begin(), prompt.end(), 0);
    for (int width : {256, 512, 1024}) {
      int next = 1;
      for (int base = 0; base < length;) {
        auto rest = std::span(prompt).subspan(base);
        // Match greedy power-of-two chunks and the 1..3 single-row tail.
        size_t block = width;
        while (block > rest.size())
          block /= 2;
        if (block < 4)
          block = 1;
        base += int(block);
        auto inputs = draft_inputs(rest, block);
        require((inputs.size() < block) == (rest.size() == block));
        for (int id : inputs)
          require(id == next++);
      }
      require(next == length);
    }
  }
  static_assert(tail_pitch(119, 512) == 128);
  static_assert(tail_pitch(68, 512) == 68);
  for (int cap : {64, 128, 256, 512}) {
    for (int n = 1; n <= 2 * cap + 3; ++n) {
      int pos = 0, next = 1;
      std::vector<int> ids(n);
      std::iota(ids.begin(), ids.end(), 0);
      while (pos < n) {
        const auto rest = std::span(ids).subspan(pos);
        int width = tail_pitch(n - pos, cap);
        int pitch = int(std::bit_floor(unsigned(std::min(width, cap))));
        int live = std::min(pitch, n - pos);
        require(live > 0 && pitch <= cap);
        if (live != pitch)
          require(live >= 5 && live * 4 >= pitch * 3 && pos + live == n);
        auto input = draft_inputs(rest, live);
        for (int id : input)
          require(id == next++);
        pos += live;
      }
      require(pos == n && next == n);
    }
  }
  check_capacity(argc == 2 ? argv[1] : nullptr);
  for (size_t rows : {256, 512})
    for (bool share : {false, true})
      check({rows, share});
  constexpr Layout full{512, true};
  static_assert(full.bytes(Pre) == 80u << 20);
  static_assert(full.bytes(Peer) == 15u << 20);
  static_assert(full.bytes(Out) == 512u * 18528 * sizeof(float));
  static_assert(id_slots(512) == 1024);
  static_assert(hidden_floats(512) * sizeof(float) == 6u << 20);
  static_assert(jobs_cap == 640 && jobs_cap * 256 * sizeof(unsigned) == 655360);
  for (int w : {1, 2, 4, 8, 16, 32}) {
    require(submit_limit(256, w) == jobs_cap);
    size_t n = submit_limit(512, w);
    require(n > 0 && n <= jobs_cap && n * w == jobs_cap);
    require(n * w * 32768 * sizeof(float) == 80u << 20);
  }
  // A padded tail must remove at least one job without growing the
  // per-device allocation. The 16- and 32-row policies share the bound.
  for (int width : {16, 32}) {
    auto jobs = [=](int n) {
      return n / width + std::popcount(unsigned(n % width));
    };
    for (int n = 1; n <= 512; ++n)
      for (int spare = 0; spare <= 16; ++spare) {
        int extra = expert_padding(n, spare);
        require(extra >= 0 && extra <= spare);
        require(!extra || jobs(n + extra) < jobs(n));
        if (width == 32)
          for (bool peer : {false, true}) {
            int k = staged_padding(n, spare, peer);
            require(0 <= k && k <= spare);
            require(!k || jobs(n + k) < jobs(n));
          }
      }
  }
  require(expert_padding(29, 2) == 0 && expert_padding(29, 3) == 3);
  {
    // Charge the same widths as the padded, expert-major dispatch.
    for (bool peer : {false, true}) {
      require(run_cost(0, peer) == 0);
      require(run_cost(11, peer) == run_cost(16, peer));
      require(run_cost(29, peer) == run_cost(32, peer));
      require(run_cost(67, peer) == 2 * run_cost(32, peer) + run_cost(4, peer));
    }
    // Ten experts selected by all 512 tokens, with leading empty runs.
    // The peer can take four more runs with one cold expert and none
    // when it already has half the rows.
    std::array<int, nano::E> ends{};
    std::array<bool, nano::E> hot{};
    for (int i = 0; i < nano::E; ++i)
      ends[i] = 512 * std::clamp(i - 1, 0, nano::A);
    for (int cold = 1; cold < nano::A; ++cold) {
      for (int i = 0; i < nano::E; ++i)
        hot[i] = i < 2 || i >= 2 + cold;
      auto move = peer_runs(ends, hot);
      int moved = 0;
      for (int i = 0; i < nano::E; ++i)
        if (move[i]) {
          require(hot[i] && i >= 2 && i < 2 + nano::A);
          ++moved;
        }
      require(moved < nano::A - cold);
      for (bool att : {false, true}) {
        auto route = staged_runs(ends, hot, att);
        int count = 0;
        for (int i = 0; i < nano::E; ++i)
          if (route[i]) {
            require(hot[i] && i >= 2 && i < 2 + nano::A);
            ++count;
          }
        require(count < nano::A - cold);
      }
      if (cold == 1)
        require(moved == 4);
      if (cold >= 5)
        require(moved == 0);
    }
    for (int &end : ends)
      end /= 2;
    for (int cold = 1; cold < nano::A; ++cold) {
      for (int i = 0; i < nano::E; ++i)
        hot[i] = i < 2 || i >= 2 + cold;
      int before = 0;
      for (bool attention : {false, true}) {
        auto route = peer_runs(ends, hot, attention);
        int count = 0;
        for (int i = 0; i < nano::E; ++i)
          if (route[i]) {
            require(hot[i] && i >= 2 && i < 2 + nano::A);
            ++count;
          }
        require(count >= before && count < nano::A - cold);
        if (cold == 1)
          require(count > 0);
        before = count;
      }
    }
    // Even when the peer has plenty of time, leave short runs in place.
    for (int i = 0; i < nano::E; ++i)
      ends[i] = (i + 1) * nano::A;
    hot.fill(true);
    hot[0] = false;
    require(peer_runs(ends, hot) == std::array<bool, nano::E>{});
  }
  descriptor::Epoch epoch;
  epoch.note(512);
  const auto first = epoch.value;
  epoch.note(256);
  require(first != epoch.value);
  require(descriptor::bank(512, true) == descriptor::Bank::Prefill);
  std::printf("Nano prefill 512 saved=%zu bytes\n", full.saved());
}
