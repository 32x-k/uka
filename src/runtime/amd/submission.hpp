#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
namespace uka::amd {
constexpr bool has_ring_space(uint64_t write, uint64_t read, uint32_t count,
                              uint32_t capacity) {
  // CP reports a monotonically increasing dword index. Reserve one empty
  // dword to distinguish a full ring from an empty one after address wrap.
  if (!std::has_single_bit(capacity) || write < read || count >= capacity)
    return false;
  const auto used = write - read;
  return used < capacity && count < capacity - used;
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
