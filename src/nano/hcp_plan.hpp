// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp.hpp"
#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace nano::hcp {

// Predicted completion time for a four-row mailbox. All costs are in
// nanoseconds. Cold work is pinned, repeated ids stay on the same device.
struct VerifyCost {
  unsigned primary, peer, transfer, reuse;
};

template <class Hot>
HCP_HOST_DEVICE inline void balance_verify(const int *ids, const Hot *hot,
                                            int8_t *mask, VerifyCost cost) {
  constexpr int jobs = max_rows * max_top;
  unsigned ready[2] = {0, cost.transfer};
  for (int i = 0; i < jobs; ++i) {
    mask[i] = hot[ids[i]] ? -1 : 1;
    if (mask[i] == 1)
      ready[1] += cost.peer;
  }
  for (int i = 0; i < jobs; ++i) {
    if (mask[i] != -1)
      continue;
    unsigned repeats = 0;
    for (int j = i + 1; j < jobs; ++j)
      repeats += ids[i] == ids[j];
    unsigned shared = repeats * cost.reuse;
    unsigned a = ready[0] + cost.primary + shared;
    unsigned b = ready[1] + cost.peer + shared;
    int owner = b < a;
    ready[owner] = owner ? b : a;
    for (int j = i; j < jobs; ++j)
      if (ids[i] == ids[j])
        mask[j] = int8_t(owner);
  }
}

enum class Model { MXFP4, Exl3Int8, Glimmer };
enum class Layer { Qsa, Gdn, Hc, Ple, Gdp, Dsa, Shortcut, Moe, Dense, Head };
enum class Device { R9700, Igpu, Host };
enum class Recovery { RestoreHost, Stop };

// Adapters supply steps in submission order. A stream is local to its device.
// Each wait names an earlier step whose output must be visible before launch.
struct Step {
  Layer layer;
  Device device;
  int stream;
  std::vector<size_t> waits;
};

struct ExecutionPlan {
  Model model;
  int rows;
  std::vector<Step> steps;
  Recovery recovery = Recovery::Stop;

  bool valid() const {
    if (rows <= 0 || steps.empty() || model < Model::MXFP4 ||
        model > Model::Glimmer ||
        (recovery != Recovery::RestoreHost && recovery != Recovery::Stop))
      return false;
    for (size_t i = 0; i < steps.size(); ++i) {
      const auto &step = steps[i];
      if (step.stream < 0 || step.device < Device::R9700 ||
          step.device > Device::Host || step.layer < Layer::Qsa ||
          step.layer > Layer::Head)
        return false;
      for (auto dependency : step.waits)
        if (dependency >= i)
          return false;
    }
    return true;
  }
};

enum class Phase {
  Ready,
  Verifying,
  Pending,
  Eos,
  Limit,
  Cancelled,
  Draining,
  Host,
  Stopped,
  Poisoned
};
enum class Failure {
  None,
  InvalidPlan,
  NonFinite,
  BadExpert,
  RingFull,
  Timeout,
  InvalidTrace,
  RestoreFailed
};

// One request. The adapter checkpoints before begin(), then verifies K drafts
// against K+1 target rows. Row zero consumes the last committed input. A
// correction or bonus token is output but is not itself a consumed input.
class PlanRun {
public:
  PlanRun(const ExecutionPlan &plan, int eos, size_t budget)
      : rows_(plan.rows), recovery_(plan.recovery), eos_(eos), left_(budget) {
    if (!plan.valid() || eos < 0) {
      phase_ = Phase::Stopped;
      failure_ = Failure::InvalidPlan;
    } else if (!budget) {
      phase_ = Phase::Limit;
    }
  }

  // A pending checkpoint has one owner and can only be published once.
  PlanRun(const PlanRun &) = delete;
  PlanRun &operator=(const PlanRun &) = delete;

  Phase phase() const { return phase_; }
  Failure failure() const { return failure_; }
  size_t accepted() const { return accepted_; }
  size_t remaining() const { return left_; }
  size_t keep_rows() const { return pending_.size(); }

  bool begin() {
    if (phase_ != Phase::Ready)
      return false;
    phase_ = Phase::Verifying;
    return true;
  }

  bool check_route(float value, int id, int experts, uint32_t credit,
                   uint64_t elapsed, uint64_t deadline) {
    if (phase_ != Phase::Verifying)
      return false;
    if (elapsed >= deadline)
      return fail(Failure::Timeout);
    if (!credit)
      return fail(Failure::RingFull);
    if (!std::isfinite(value))
      return fail(Failure::NonFinite);
    if (id < 0 || id >= experts)
      return fail(Failure::BadExpert);
    return true;
  }

  bool verify(std::span<const int> draft, std::span<const int> target) {
    if (phase_ != Phase::Verifying)
      return false;
    if (target.size() != rows_ || draft.size() != rows_ - 1)
      return fail(Failure::InvalidTrace);
    for (size_t i = 0; i < rows_; ++i) {
      if (target[i] < 0 || (i < draft.size() && draft[i] < 0))
        return fail(Failure::InvalidTrace);
      pending_.push_back(target[i]);
      const bool match = i < draft.size() && draft[i] == target[i];
      if (match)
        ++matches_;
      if (target[i] == eos_ || pending_.size() == left_ || !match)
        break;
    }
    phase_ = Phase::Pending;
    return true;
  }

  // Publish once, only after the adapter promoted keep_rows() and rolled
  // back the speculative suffix in KV, recurrent state and prefix history.
  std::vector<int> commit(bool state_confirmed) {
    if (phase_ != Phase::Pending)
      return {};
    if (!state_confirmed) {
      fail(Failure::RestoreFailed);
      return {};
    }
    left_ -= pending_.size();
    accepted_ += matches_;
    phase_ = pending_.back() == eos_ ? Phase::Eos
             : left_ == 0            ? Phase::Limit
                                     : Phase::Ready;
    std::vector<int> output;
    output.swap(pending_);
    matches_ = 0;
    return output;
  }

  bool fail(Failure reason) {
    if (reason != Failure::None &&
        (phase_ == Phase::Ready || phase_ == Phase::Verifying ||
         phase_ == Phase::Pending)) {
      failure_ = reason;
      discard();
    }
    return false;
  }

  void cancel() {
    if (phase_ == Phase::Ready || phase_ == Phase::Verifying ||
        phase_ == Phase::Pending || phase_ == Phase::Draining) {
      cancelled_ = true;
      discard();
    }
  }

  // Called once at drain completion or expiry. Unretired resources must
  // remain quarantined. Host replay starts at the last published checkpoint.
  void finish_drain(bool retired, bool checkpoint_restored) {
    if (phase_ != Phase::Draining)
      return;
    if (!retired || !checkpoint_restored)
      phase_ = Phase::Poisoned;
    else if (cancelled_)
      phase_ = Phase::Cancelled;
    else
      phase_ =
          recovery_ == Recovery::RestoreHost ? Phase::Host : Phase::Stopped;
  }

private:
  void discard() {
    pending_.clear();
    matches_ = 0;
    phase_ = Phase::Draining;
  }

  size_t rows_;
  Recovery recovery_;
  int eos_;
  size_t left_, accepted_ = 0, matches_ = 0;
  std::vector<int> pending_;
  Phase phase_ = Phase::Ready;
  Failure failure_ = Failure::None;
  bool cancelled_ = false;
};

// A sentinel id above any vocabulary. PlanRun's trace is index aligned
// (draft[i] proposes target[i]) while the decode loop compares drafts[m] with
// target[m - 1], because drafts[0] is the token that was fed. This adapter is
// the one place the two conventions meet: row i + 1 is admitted exactly when
// the shifted draft matches, which is draft[i] == target[i] in PlanRun's
// alignment. plan_commit() must agree with commit_count() for every trace; the
// CPU test checks that exhaustively on a small vocabulary.
inline constexpr int no_eos = 0x3fffffff;
inline constexpr int no_match = 0x3fffffff;

inline std::vector<int> plan_commit(const ExecutionPlan &plan, const int *target,
                                    const int *drafts, int eos, bool repeat,
                                    size_t budget) {
  if (plan.rows != 4 || !plan.valid())
    return {};
  std::array<int, 3> draft{no_match, no_match, no_match};
  for (int i = 0; i < 3; i++)
    if (drafts[i + 1] >= 0 && drafts[i + 1] == target[i])
      draft[size_t(i)] = target[i];
  const std::array<int, 4> t{target[0], target[1], target[2], target[3]};
  PlanRun run(plan, repeat || eos < 0 ? no_eos : eos, budget);
  if (!run.begin() || !run.verify(draft, t))
    return {};
  return run.commit(true);
}

} // namespace nano::hcp
