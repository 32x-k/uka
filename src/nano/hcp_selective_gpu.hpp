// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp_plan.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace nano::hcp {

enum class ExecutionMode : uint8_t { HostDriven, Hybrid, GpuDriven };

namespace selective {

struct Policy {
  ExecutionMode requested = ExecutionMode::HostDriven;
  bool publish_verified = false;
  bool next_round_verified = false;
  size_t max_chain_steps = 0;
  // Totals over the same bounded interval, including every release packet.
  double exposed_saving_ns = 0;
  double dispatch_ns = std::numeric_limits<double>::quiet_NaN();
  double release_ns = std::numeric_limits<double>::quiet_NaN();
};

inline ExecutionMode choose(const Policy &p) {
  using enum ExecutionMode;
  if (!p.publish_verified || !p.max_chain_steps ||
      !std::isfinite(p.exposed_saving_ns) || !(p.dispatch_ns >= 0) ||
      !(p.release_ns >= 0) ||
      !(p.exposed_saving_ns > p.dispatch_ns + p.release_ns))
    return HostDriven;
  if (p.requested == Hybrid ||
      (p.requested == GpuDriven && p.next_round_verified))
    return p.requested;
  return HostDriven;
}

struct Commit {
  // Only the published prefix, never the speculative suffix.
  std::span<const int> tokens;
  int accepted;
  int depth;
};

inline bool valid(Commit c, size_t remaining, int eos, int vocab) {
  if (vocab <= 0 || vocab > no_match ||
      (eos != no_eos && (eos < 0 || eos >= vocab)) ||
      (c.depth != 1 && c.depth != 3) || c.accepted < 0 ||
      c.accepted > c.depth || c.tokens.size() != size_t(c.accepted + 1) ||
      c.tokens.size() > remaining)
    return false;
  for (size_t i = 0; i < c.tokens.size(); ++i) {
    const int id = c.tokens[i];
    if (id < 0 || id >= vocab || (id == eos && i + 1 != c.tokens.size()))
      return false;
  }
  return true;
}

enum class Action : uint8_t {
  AwaitCommit,
  Replay,
  Finalize,
  NextRound,
  Host,
  Eos,
  Budget,
  Stopped,
  Fault
};

// A CPU contract, with one outstanding worker at most. The mode is admitted
// once at a host boundary. Every exit is sticky and hands ownership back;
// Fault requires drain/restore before reuse, never an automatic resubmit.
// Hybrid returns after replay. GpuDriven may also issue a validated round.
// The bound counts publications, including each individual replay.
class Chain {
public:
  Chain(const Policy &p, size_t budget, int eos, int vocab)
      : mode_(choose(p)), limit_(p.max_chain_steps), left_(budget), eos_(eos),
        vocab_(vocab) {
    if (!budget)
      finish(Action::Budget);
    else if (mode_ == ExecutionMode::HostDriven)
      finish(Action::Host);
  }

  Chain(const Chain &) = delete;
  Chain &operator=(const Chain &) = delete;
  ExecutionMode mode() const { return mode_; }
  Action action() const { return action_; }
  size_t steps() const { return steps_; }
  size_t remaining() const { return left_; }
  int replayed() const { return replayed_; }
  int carry_row() const { return accepted_; }

  Action interrupt(bool fault) {
    return active() ? finish(fault ? Action::Fault : Action::Stopped) : action_;
  }

  Action commit(Commit c) {
    if (!active())
      return action_;
    if ((action_ != Action::AwaitCommit && action_ != Action::NextRound) ||
        !valid(c, left_, eos_, vocab_))
      return finish(Action::Fault);
    left_ -= c.tokens.size();
    accepted_ = c.accepted;
    replayed_ = 0;
    if (c.tokens.back() == eos_)
      return finish(Action::Eos);
    if (!left_)
      return finish(Action::Budget);
    return schedule();
  }

  // The replay worker consumes row replayed()+1. Only retirement advances it.
  Action retired(bool success) {
    if (!active())
      return action_;
    if (!success || action_ != Action::Replay)
      return finish(Action::Fault);
    ++replayed_;
    return schedule();
  }

  // Adapter confirms dcarry, position and bank updates, then checks the
  // existing DepthPolicy and feature/budget constraints for the next round.
  Action finalized(bool state_confirmed, bool next_allowed) {
    if (!active())
      return action_;
    if (!state_confirmed || action_ != Action::Finalize)
      return finish(Action::Fault);
    if (!next_allowed || mode_ == ExecutionMode::Hybrid)
      return finish(Action::Host);
    return issue(Action::NextRound);
  }

private:
  bool active() const { return mode_ != ExecutionMode::HostDriven; }
  Action finish(Action a) {
    mode_ = ExecutionMode::HostDriven;
    return action_ = a;
  }
  Action issue(Action a) {
    if (steps_ >= limit_)
      return finish(Action::Host);
    ++steps_;
    return action_ = a;
  }
  Action schedule() {
    if (replayed_ < accepted_)
      return issue(Action::Replay);
    return action_ = Action::Finalize;
  }

  ExecutionMode mode_;
  const size_t limit_;
  size_t left_;
  const int eos_, vocab_;
  size_t steps_ = 0;
  int accepted_ = 0, replayed_ = 0;
  Action action_ = Action::AwaitCommit;
};

} // namespace selective
} // namespace nano::hcp
