// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp_layout.hpp"

namespace nano::hcp::foundation {

// Inclusive steps within one plan. Each bit denotes a required completion
// (queue, branch join, visibility or revocation of further issue rights).
struct Lifetime {
  uint64_t first_step, last_step, required;
};

// Static placement for two serial stages on the same ordered stream.
// The arena owns the physical block. Neither view may escape its stage.
struct SerialScratch {
  size_t first, second;
  size_t saved() const { return std::min(first, second); }
  template <class Arena, class T>
  void allocate(Arena &arena, T *&a, T *&b, bool share) const {
    a = reinterpret_cast<T *>(arena.alloc(share ? std::max(first, second) : first));
    b = share ? a : reinterpret_cast<T *>(arena.alloc(second));
  }
};

// Single-owner ledger for existing, disjoint scratch allocations only.
// IDs are canonical physical allocation IDs. No suballocation or eviction.
// Submit, timeout and cancellation never count as visible completion.
class ReusePool {
  struct Slot {
    Allocation allocation;
    Lifetime life{};
    uint64_t pending = 0;
    bool live = false;
  };
  std::vector<Slot> slots_;

  Slot *lookup(const Allocation &lease) {
    for (auto &s : slots_)
      if (s.live && s.allocation == lease)
        return &s;
    return nullptr;
  }

public:
  ReusePool() = default;
  ReusePool(const ReusePool &) = delete;
  ReusePool &operator=(const ReusePool &) = delete;

  bool insert(Allocation a) {
    if (!a.valid())
      return false;
    for (const auto &s : slots_)
      if (s.allocation.id == a.id)
        return false;
    slots_.push_back({a});
    return true;
  }

  std::optional<Allocation> acquire(Device device, uint64_t bytes,
                                    uint64_t alignment, Lifetime life) {
    if (!bytes || !std::has_single_bit(alignment) || !life.required ||
        life.first_step > life.last_step)
      return {};
    for (auto &s : slots_) {
      auto &a = s.allocation;
      if (s.live || a.device != device || a.bytes < bytes ||
          a.alignment < alignment)
        continue;
      if (s.life.required) {
        if (life.first_step <= s.life.last_step || a.epoch == UINT64_MAX)
          continue;
        ++a.epoch;
      }
      s.live = true;
      s.life = life;
      s.pending = life.required;
      return a;
    }
    return {};
  }

  bool complete(const Allocation &lease, uint64_t visible) {
    auto *s = lookup(lease);
    if (!s || !visible || (visible & s->pending) != visible)
      return false;
    s->pending &= ~visible;
    return true;
  }

  bool retire(const Allocation &lease, uint64_t completed_step) {
    auto *s = lookup(lease);
    if (!s || s->pending || completed_step < s->life.last_step)
      return false;
    s->live = false;
    return true;
  }
};

} // namespace nano::hcp::foundation
