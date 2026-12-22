#include "hcp_control.hpp"

#include <cstdio>
#include <cstdlib>

using namespace nano::hcp::control;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

namespace {

constexpr uint64_t us = 1'000;

Sample work(uint64_t now, uint32_t backlog = 4, uint32_t inflight = 0) {
  return {now, backlog, inflight, false};
}

Sample idle(uint64_t now) { return {now, 0, 0, false}; }

void idle_suspends_and_work_resumes() {
  Governor governor;
  CHECK(governor.state() == State::Running);
  CHECK(governor.occupancy() == 1);
  CHECK(governor.epoch() == 0);
  CHECK(governor.counters().active_ns == 0);

  CHECK(governor.observe(work(10 * us)) == Action::None);
  CHECK(governor.state() == State::Running);
  CHECK(governor.counters().active_ns == 0);

  // Below the idle dwell: still running.
  CHECK(governor.observe(idle(150 * us)) == Action::None);
  CHECK(governor.state() == State::Running);
  CHECK(governor.counters().suspends == 0);

  // A full idle dwell suspends and advances the epoch.
  CHECK(governor.observe(idle(260 * us)) == Action::Suspend);
  CHECK(governor.state() == State::Suspended);
  CHECK(governor.epoch() == 1);
  CHECK(governor.counters().suspends == 1);

  // Repeated idle samples do not re-suspend.
  CHECK(governor.observe(idle(400 * us)) == Action::None);
  CHECK(governor.epoch() == 1);

  // Any work resumes immediately, without waiting for a dwell.
  CHECK(governor.observe(work(410 * us)) == Action::Resume);
  CHECK(governor.state() == State::Running);
  CHECK(governor.epoch() == 2);
  CHECK(governor.counters().resumes == 1);
  CHECK(governor.observe(work(420 * us)) == Action::None);
}

void accounting_splits_active_and_quiesced() {
  Governor governor;
  governor.observe(work(100 * us));
  governor.observe(idle(300 * us)); // suspend at 300us
  CHECK(governor.state() == State::Suspended);
  governor.observe(idle(800 * us));
  CHECK(governor.counters().active_ns == 200 * us);
  CHECK(governor.counters().quiesced_ns == 500 * us);
}

void occupancy_ramps_one_step_per_dwell() {
  Governor governor;
  governor.observe(work(10 * us, 32));
  CHECK(governor.occupancy() == 1);
  uint32_t previous = governor.occupancy();
  for (uint64_t now = 100 * us; now <= 600 * us; now += 60 * us) {
    governor.observe(work(now, 32));
    const uint32_t current = governor.occupancy();
    CHECK(current >= previous);
    CHECK(current - previous <= 1);
    previous = current;
  }
  CHECK(previous > 1);

  // The same backlog inside one dwell window must not move it again.
  const uint32_t held = governor.occupancy();
  governor.observe(work(610 * us, 32));
  CHECK(governor.occupancy() == held);

  // Saturation.
  for (uint64_t now = 1'000 * us; now <= 20'000 * us; now += 100 * us)
    governor.observe(work(now, 4096));
  CHECK(governor.occupancy() == governor.limits().max_occupancy);

  // Dropping the backlog steps back down, again one step per dwell.
  for (uint64_t now = 21'000 * us; now <= 40'000 * us; now += 100 * us)
    governor.observe(work(now, 0, 1));
  CHECK(governor.occupancy() >= governor.limits().min_occupancy);
}

void bursty_workload_does_not_thrash() {
  Governor governor;
  uint64_t suspends = 0;
  uint64_t transitions = 0;
  for (uint64_t now = 0; now < 2'000 * us; now += 10 * us) {
    const auto action = (now / (10 * us)) % 2 ? governor.observe(work(now, 1))
                                      : governor.observe(idle(now));
    if (action == Action::Suspend)
      ++suspends;
    if (action != Action::None)
      ++transitions;
  }
  // The idle gaps are 10us and the dwell is 200us, so nothing may suspend.
  CHECK(suspends == 0);
  CHECK(transitions == 0);
  CHECK(governor.counters().suspends == 0);
  CHECK(governor.state() == State::Running);
}

void transitions_are_rate_limited() {
  Limits limits;
  limits.idle_suspend_ns = 0;
  limits.min_dwell_ns = 0;
  limits.max_transitions = 3;
  Governor governor(limits);
  uint64_t now = 0;
  for (int i = 0; i < 20; ++i) {
    now += 10 * us;
    governor.observe(i % 2 ? idle(now) : work(now));
  }
  CHECK(governor.counters().suspends <= limits.max_transitions);
  CHECK(governor.counters().throttled > 0);
}

void fault_stops_permanently() {
  Governor governor;
  governor.observe(work(10 * us));
  const uint64_t before = governor.epoch();
  CHECK(governor.observe({20 * us, 0, 0, true}) == Action::Stop);
  CHECK(governor.stopped());
  CHECK(governor.state() == State::Stopped);
  CHECK(governor.epoch() == before + 1);
  CHECK(governor.counters().stops == 1);
  // No further action, no further epoch movement, no spinning.
  for (uint64_t now = 30 * us; now < 1'000 * us; now += 10 * us)
    CHECK(governor.observe(work(now, 64)) == Action::None);
  CHECK(governor.epoch() == before + 1);
  CHECK(governor.counters().stops == 1);
}

void epochs_reject_stale_completions() {
  Governor governor;
  governor.observe(work(10 * us));
  const uint64_t stale = governor.epoch();
  governor.observe(idle(300 * us));
  CHECK(governor.epoch() == stale + 1);
  CHECK(!governor.complete(stale));
  CHECK(governor.complete(governor.epoch()));
  governor.observe({400 * us, 0, 0, true});
  CHECK(!governor.complete(governor.epoch()));
}

void degenerate_limits_are_clamped() {
  Limits limits;
  limits.min_occupancy = 0;
  limits.max_occupancy = 0;
  limits.backlog_per_cu = 0;
  Governor governor(limits);
  CHECK(governor.occupancy() == 1);
  CHECK(governor.limits().max_occupancy == 1);
  CHECK(governor.limits().backlog_per_cu == 1);
}

void names_are_stable() {
  CHECK(describe(State::Running) == "running");
  CHECK(describe(State::Suspended) == "suspended");
  CHECK(describe(Action::Resume) == "resume");
  CHECK(describe(Action::Stop) == "stop");
}

} // namespace

int main() {
  idle_suspends_and_work_resumes();
  accounting_splits_active_and_quiesced();
  occupancy_ramps_one_step_per_dwell();
  bursty_workload_does_not_thrash();
  transitions_are_rate_limited();
  fault_stops_permanently();
  epochs_reject_stale_completions();
  degenerate_limits_are_clamped();
  names_are_stable();
}
