// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

// U4: dynamic suspension, resume and occupancy shaping of the autonomous
// control loop.
//
// The host-side HCP supervisor is cheap but it is not free: a poller that wakes
// every token keeps a core busy and, on the device side, a resident control
// kernel would hold CUs that the model cannot use. This governor decides when
// the control loop may stop, how many CUs it may claim when it runs, and how
// fast it may change its mind. It is deliberately conservative:
//
//   * a fault stops the loop for good instead of spinning on it,
//   * a suspend needs a full idle dwell, a resume is immediate,
//   * occupancy moves at most one step per dwell window,
//   * transitions are rate limited, so a bursty workload cannot thrash,
//   * every state change advances an epoch so stale commands are detectable.
//
// The governor only decides; the caller owns the threads and the queues. On
// hardware where the control loop cannot live on the GPU (R2 unsupported) the
// caller quiesces by not submitting, and quiesced_ns is the accounting that
// proves no CU was held.

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace nano::hcp {
namespace control {

enum class State : uint8_t { Running, Quiesced, Suspended, Stopped };
enum class Action : uint8_t { None, Run, Quiesce, Suspend, Resume, Stop };

constexpr std::string_view describe(State state) {
  switch (state) {
  case State::Running: return "running";
  case State::Quiesced: return "quiesced";
  case State::Suspended: return "suspended";
  case State::Stopped: return "stopped";
  }
  return "unknown";
}

constexpr std::string_view describe(Action action) {
  switch (action) {
  case Action::None: return "none";
  case Action::Run: return "run";
  case Action::Quiesce: return "quiesce";
  case Action::Suspend: return "suspend";
  case Action::Resume: return "resume";
  case Action::Stop: return "stop";
  }
  return "unknown";
}

struct Limits {
  uint64_t idle_suspend_ns = 200'000; // idle dwell before a suspend
  uint64_t min_dwell_ns = 50'000;     // minimum spacing of occupancy steps
  uint64_t rate_window_ns = 1'000'000'000;
  uint32_t max_transitions = 32;      // per rate window
  uint32_t max_occupancy = 8;         // control CUs when fully busy
  uint32_t min_occupancy = 1;
  uint32_t backlog_per_cu = 2;        // queued items one control CU absorbs
};

struct Sample {
  uint64_t now_ns = 0;
  uint32_t backlog = 0;  // work items waiting for the control loop
  uint32_t inflight = 0; // control commands already in the ring
  bool fault = false;    // a device or ring reported an unrecoverable fault
};

struct Counters {
  uint64_t transitions = 0;
  uint64_t suspends = 0;
  uint64_t resumes = 0;
  uint64_t stops = 0;
  uint64_t throttled = 0;
  uint64_t active_ns = 0;
  uint64_t quiesced_ns = 0;
  uint64_t max_observed_backlog = 0;
};

class Governor {
public:
  explicit Governor(Limits limits = {}) : limits_(limits) {
    if (limits_.min_occupancy < 1)
      limits_.min_occupancy = 1;
    if (limits_.max_occupancy < limits_.min_occupancy)
      limits_.max_occupancy = limits_.min_occupancy;
    if (!limits_.backlog_per_cu)
      limits_.backlog_per_cu = 1;
    occupancy_ = limits_.min_occupancy;
  }

  State state() const { return state_; }
  uint32_t occupancy() const { return occupancy_; }
  uint64_t epoch() const { return epoch_; }
  bool stopped() const { return state_ == State::Stopped; }
  const Counters &counters() const { return counters_; }
  const Limits &limits() const { return limits_; }

  // One observation. Returns the action the caller must perform; repeated
  // observations in the same state return Action::None.
  Action observe(const Sample &sample) {
    if (state_ == State::Stopped)
      return Action::None;
    if (!started_) {
      started_ = true;
      last_transition_ns_ = sample.now_ns;
      last_work_ns_ = sample.now_ns;
      last_occupancy_ns_ = sample.now_ns;
      rate_window_ns_ = sample.now_ns;
    }
    if (sample.fault) {
      account(sample.now_ns);
      ++counters_.stops;
      transition(State::Stopped, sample.now_ns);
      return Action::Stop;
    }
    account(sample.now_ns);
    counters_.max_observed_backlog =
        std::max<uint64_t>(counters_.max_observed_backlog, sample.backlog);

    if (sample.backlog || sample.inflight) {
      last_work_ns_ = sample.now_ns;
      if (state_ == State::Suspended) {
        ++counters_.resumes;
        transition(State::Running, sample.now_ns);
        shape(sample);
        return Action::Resume;
      }
      if (state_ == State::Quiesced) {
        transition(State::Running, sample.now_ns);
        shape(sample);
        return Action::Run;
      }
      shape(sample);
      return Action::None;
    }

    if (state_ == State::Running || state_ == State::Quiesced) {
      if (sample.now_ns - last_work_ns_ >= limits_.idle_suspend_ns) {
        if (!allow_transition(sample.now_ns))
          return Action::None;
        ++counters_.suspends;
        transition(State::Suspended, sample.now_ns);
        return Action::Suspend;
      }
      if (state_ == State::Running &&
          sample.now_ns - last_work_ns_ >= limits_.min_dwell_ns &&
          occupancy_ > limits_.min_occupancy) {
        if (!allow_transition(sample.now_ns))
          return Action::None;
        --occupancy_;
        transition(State::Quiesced, sample.now_ns);
        return Action::Quiesce;
      }
    }
    return Action::None;
  }

  // A stale epoch must not be able to complete a control transition that has
  // already been superseded.
  bool complete(uint64_t epoch) const {
    return epoch == epoch_ && state_ != State::Stopped;
  }

private:
  uint64_t active_since(uint64_t now) const {
    if (state_ == State::Suspended || state_ == State::Stopped)
      return 0;
    return now > last_transition_ns_ ? now - last_transition_ns_ : 0;
  }

  void account(uint64_t now) {
    if (state_ == State::Suspended || state_ == State::Stopped)
      counters_.quiesced_ns +=
          now > last_transition_ns_ ? now - last_transition_ns_ : 0;
    else
      counters_.active_ns += active_since(now);
    last_transition_ns_ = now;
  }

  bool allow_transition(uint64_t now) {
    if (now - rate_window_ns_ >= limits_.rate_window_ns) {
      rate_window_ns_ = now;
      window_transitions_ = 0;
    }
    if (window_transitions_ >= limits_.max_transitions) {
      ++counters_.throttled;
      return false;
    }
    ++window_transitions_;
    return true;
  }

  void transition(State next, uint64_t now) {
    if (next == state_)
      return;
    state_ = next;
    last_transition_ns_ = now;
    ++epoch_;
    ++counters_.transitions;
  }

  // Occupancy follows the backlog, one step per dwell window.
  void shape(const Sample &sample) {
    const uint32_t wanted = std::clamp<uint32_t>(
        (sample.backlog + sample.inflight + limits_.backlog_per_cu - 1) /
            limits_.backlog_per_cu,
        limits_.min_occupancy, limits_.max_occupancy);
    if (wanted == occupancy_)
      return;
    if (sample.now_ns - last_occupancy_ns_ < limits_.min_dwell_ns)
      return;
    last_occupancy_ns_ = sample.now_ns;
    occupancy_ = wanted > occupancy_ ? occupancy_ + 1 : occupancy_ - 1;
  }

  Limits limits_;
  State state_ = State::Running;
  uint32_t occupancy_ = 1;
  uint64_t epoch_ = 0;
  uint64_t last_work_ns_ = 0;
  uint64_t last_transition_ns_ = 0;
  uint64_t last_occupancy_ns_ = 0;
  uint64_t rate_window_ns_ = 0;
  uint32_t window_transitions_ = 0;
  bool started_ = false;
  Counters counters_{};
};

} // namespace control
} // namespace nano::hcp
