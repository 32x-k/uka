#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace nano {
// The caller owns the pinned slot until the head wait succeeds. Never publish
// pending DMA data, even if enqueueing or waiting for the head throws.
struct DraftReadback {
  std::array<int32_t, 4> ids{};
  int32_t *pinned = nullptr;

  template <class Copy, class Wait>
  void finish(size_t rows, Copy copy, Wait head) {
    if (rows > ids.size() || (rows && !pinned))
      throw std::invalid_argument("invalid draft readback");
    if (rows)
      copy(pinned, rows * sizeof(int32_t));
    head();
    if (rows)
      std::copy_n(pinned, rows, ids.begin());
  }
};
} // namespace nano
