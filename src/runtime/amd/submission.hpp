#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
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

class GenerationSlots {
public:
  enum class State { retired, reserved, in_flight };
  struct SlotInfo {
    uint64_t retirement = 0, generation = 0;
    State state = State::retired;
  };

private:
  std::vector<SlotInfo> slots_;
  size_t next_ = 0;

public:
  explicit GenerationSlots(size_t count) : slots_(count) {
    if (!count || count > 64)
      throw std::invalid_argument("unsupported generation slot count");
  }
  size_t size() const { return slots_.size(); }
  SlotInfo slot(size_t index) const { return slots_.at(index); }

  void retire(uint64_t completed) {
    for (auto &slot : slots_)
      if (slot.state == State::in_flight && slot.retirement <= completed)
        slot.state = State::retired;
  }

  std::optional<std::pair<size_t, uint64_t>> acquire(uint64_t completed) {
    retire(completed);
    for (size_t n = 0; n < slots_.size(); ++n) {
      const size_t i = (next_ + n) % slots_.size();
      auto &slot = slots_[i];
      if (slot.state == State::retired && slot.retirement <= completed) {
        slot.state = State::reserved;
        ++slot.generation;
        next_ = (i + 1) % slots_.size();
        return std::pair{i, slot.generation};
      }
    }
    return {};
  }

  bool patch_allowed(size_t index, uint64_t generation,
                     uint64_t completed) const {
    if (index >= slots_.size())
      return false;
    const auto &slot = slots_[index];
    return slot.state == State::reserved && slot.generation == generation &&
           slot.retirement <= completed;
  }

  void publish(size_t index, uint64_t generation, uint64_t fence) {
    auto &slot = slots_.at(index);
    if (slot.state != State::reserved || slot.generation != generation || !fence)
      throw std::logic_error("invalid generation slot publication");
    slot.retirement = fence;
    slot.state = State::in_flight;
  }

  void abort(size_t index, uint64_t generation) {
    auto &slot = slots_.at(index);
    if (slot.state == State::reserved && slot.generation == generation)
      slot.state = State::retired;
  }

  uint64_t oldest_in_flight() const {
    uint64_t oldest = UINT64_MAX;
    for (const auto &slot : slots_)
      if (slot.state == State::in_flight)
        oldest = std::min(oldest, slot.retirement);
    return oldest;
  }

  size_t in_flight() const {
    size_t count = 0;
    for (const auto &slot : slots_)
      count += slot.state == State::in_flight;
    return count;
  }
};
} // namespace uka::amd
