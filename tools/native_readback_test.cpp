#include "nano/draft_readback.hpp"
#include "runtime/amd/readback_stats.hpp"

int main() {
  nano::DraftReadback slot;
  uka::amd::ReadbackStats stats;
  int32_t staging[4]{};
  slot.pinned = staging;
  unsigned waits = 0;
  size_t bytes = 0;
  auto copy = [&](int32_t *dst, size_t n) {
    if (dst != staging)
      throw std::logic_error("wrong destination");
    bytes = n;
    stats.submitted(true, false, true);
  };
  slot.finish(0, copy, [&] { ++waits; });
  if (waits != 1 || stats.pinned)
    return 1;
  slot.finish(4, copy, [&] {
    if (bytes != sizeof(staging) || slot.ids[0])
      throw std::logic_error("early publication");
    ++waits;
    staging[0] = 42;
    staging[3] = -1;
  });
  if (waits != 2 || slot.ids[0] != 42 || slot.ids[3] != -1)
    return 2;
  try {
    slot.finish(2, copy, [&] {
      staging[0] = 99;
      throw std::runtime_error("failed wait");
    });
    return 3;
  } catch (const std::runtime_error &) {}
  if (slot.ids[0] != 42 || bytes != 2 * sizeof(int32_t))
    return 4;
  for (size_t n : {5, 1}) {
    try {
      slot.finish(n, copy, [] {});
      return 5;
    } catch (const std::invalid_argument &) {}
    slot.pinned = nullptr;
  }
  stats.submitted(false, false, true);
  stats.submitted(true, true, true);
  stats.submitted(true, false, false);
  return stats.drafts == 2 && stats.pinned == 3 ? 0 : 6;
}
