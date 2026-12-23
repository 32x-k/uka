// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include <cstdint>
#include <optional>

namespace nano::hcp::foundation {

// Adapter-owned immutable bank handles. The adapter must write speculative
// data out of place and keep committed banks pinned until retirement.
struct Banks {
  uint64_t kv, conv, gdp, draft;
  bool operator==(const Banks &) const = default;
  bool complete() const { return kv && conv && gdp && draft; }
  bool independent(const Banks &old) const {
    return kv != old.kv && conv != old.conv && gdp != old.gdp &&
           draft != old.draft;
  }
};

struct State {
  Banks banks;
  uint64_t position, ring, rng, remaining;
  bool eos;
  bool operator==(const State &) const = default;
};

struct Ticket {
  uint64_t session, epoch;
  bool operator==(const Ticket &) const = default;
};

// One serialized host owner per session. State is published as a unit,
// never field by field. No token history or KV payload is copied here.
class StateTx {
  State committed_;
  const uint64_t context_, ring_size_;
  Ticket ticket_;
  bool active_ = false, aborted_ = false;
  uint64_t proposed_ = 0;

  bool current(Ticket t) const { return active_ && ticket_ == t; }

public:
  StateTx(uint64_t session, State initial, uint64_t context, uint64_t ring_size)
      : committed_(initial), context_(context), ring_size_(ring_size),
        ticket_{session, 0} {}
  StateTx(const StateTx &) = delete;
  StateTx &operator=(const StateTx &) = delete;

  State state() const { return committed_; }
  bool can_resume() const {
    return !active_ && ticket_.session && committed_.banks.complete() &&
           committed_.position < context_ && committed_.ring < ring_size_ &&
           committed_.remaining && !committed_.eos &&
           ticket_.epoch != UINT64_MAX;
  }

  std::optional<Ticket> begin(uint64_t proposed) {
    if (!can_resume() || !proposed || proposed > committed_.remaining ||
        proposed > context_ - committed_.position)
      return {};
    ++ticket_.epoch;
    proposed_ = proposed;
    active_ = true;
    aborted_ = false;
    return ticket_;
  }

  // Supply the complete snapshot at the verified prefix boundary, not
  // at the speculative tip. Zero accepted tokens use rollback instead.
  bool commit(Ticket t, uint64_t accepted, const State &prefix, bool verified,
              bool retired_visible) {
    if (!current(t) || aborted_)
      return false;
    if (!verified) {
      aborted_ = true; // a late success cannot override rejection
      return false;
    }
    if (!retired_visible || !accepted ||
        accepted > proposed_ || !prefix.banks.complete() ||
        !prefix.banks.independent(committed_.banks) ||
        prefix.position != committed_.position + accepted ||
        prefix.remaining != committed_.remaining - accepted)
      return false;
    const auto advance = accepted % ring_size_;
    const auto until_wrap = ring_size_ - committed_.ring;
    const auto expected = advance >= until_wrap ? advance - until_wrap
                                                : committed_.ring + advance;
    if (prefix.ring != expected)
      return false;
    committed_ = prefix;
    active_ = false;
    return true;
  }

  // Abort is sticky even when outstanding work prevents fallback.
  bool rollback(Ticket t, bool retired_visible) {
    if (!current(t))
      return false;
    aborted_ = true;
    if (!retired_visible)
      return false;
    active_ = false;
    return true;
  }
};

} // namespace nano::hcp::foundation
