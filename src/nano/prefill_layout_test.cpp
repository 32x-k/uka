#include "descriptor_slots.hpp"
#include "prefill_layout.hpp"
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
  for (int length : {1, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
                     1911, 2047, 2048, 2049, 4096, 8192, 16384}) {
    std::vector<int> prompt(length);
    std::iota(prompt.begin(), prompt.end(), 0);
    for (int width : {256, 512, 1024}) {
      int next = 1;
      for (int base = 0; base < length; base += width) {
        auto rest = std::span(prompt).subspan(base);
        size_t block = std::min(rest.size(), size_t(width));
        auto inputs = draft_inputs(rest, block);
        require((inputs.size() < block) == (rest.size() == block));
        for (int id : inputs)
          require(id == next++);
      }
      require(next == length);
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
  descriptor::Epoch epoch;
  epoch.note(512);
  const auto first = epoch.value;
  epoch.note(256);
  require(first != epoch.value);
  require(descriptor::bank(512, true) == descriptor::Bank::Prefill);
  std::printf("Nano prefill 512 saved=%zu bytes\n", full.saved());
}
