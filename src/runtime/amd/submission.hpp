#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
namespace uka::amd {
constexpr uint32_t ring_tail_padding(uint64_t write, uint32_t count,
                                     uint32_t capacity) {
  if (!std::has_single_bit(capacity) || !count || count >= capacity)
    return UINT32_MAX;
  const auto position = uint32_t(write & (capacity - 1));
  return uint64_t(position) + count > capacity ? capacity - position : 0;
}
constexpr bool has_ring_space(uint64_t write, uint64_t read, uint32_t count,
                              uint32_t capacity) {
  // WPTR is cumulative, while CP reports a modulo DWORD RPTR. Reserve one
  // empty dword and include tail padding when a packet may not cross the end.
  const auto tail = ring_tail_padding(write, count, capacity);
  if (tail == UINT32_MAX)
    return false;
  const auto w = uint32_t(write & (capacity - 1));
  const auto r = uint32_t(read & (capacity - 1));
  const auto available = (r + capacity - 1 - w) % capacity;
  return uint64_t(count) + tail <= available;
}
// One producer per queue. Each slot owns an IB and its kernarg storage.
// Reservation precedes publication; a failed publication discards the queue.
template <size_t Count> class FenceSlots {
  std::array<uint64_t, Count> retirement{};
  uint64_t last = 0;

public:
  std::optional<size_t> reserve(uint64_t fence, uint64_t completed) {
    if (fence <= last || completed > last)
      throw std::logic_error("invalid fence timeline");
    for (size_t i = 0; i < Count; ++i)
      if (retirement[i] <= completed) {
        retirement[i] = last = fence;
        return i;
      }
    return {};
  }
};
} // namespace uka::amd
