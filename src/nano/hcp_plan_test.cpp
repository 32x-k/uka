#include "hcp_autotune.hpp"
#include "hcp_plan.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace nano::hcp;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

static ExecutionPlan plan(Model model = Model::Exl3Int8) {
  return {model,
          4,
          {{Layer::Qsa, Device::R9700, 0, {}},
           {Layer::Moe, Device::Igpu, 1, {0}},
           {Layer::Head, Device::R9700, 0, {0, 1}}},
          Recovery::RestoreHost};
}

static void plans() {
  for (auto model : {Model::MXFP4, Model::Exl3Int8, Model::Glimmer}) {
    auto p = plan(model);
    for (int rows : {1, 4, 8, 128}) {
      p.rows = rows;
      CHECK(p.valid());
    }
    p.steps[1].waits = {1};
    CHECK(!p.valid());
    p.steps[1].waits = {2};
    CHECK(!p.valid());
    p.steps[1].waits.clear();
    p.steps[1].stream = -1;
    CHECK(!p.valid());
    p.steps.clear();
    CHECK(!p.valid());
  }
  auto p = plan();
  p.rows = 0;
  PlanRun bad(p, 0, 4);
  CHECK(!bad.begin() && bad.failure() == Failure::InvalidPlan);
  p.rows = 1;
  PlanRun plain(p, 0, 1);
  CHECK(plain.begin() && plain.verify({}, std::array{9}));
  CHECK(plain.commit(true) == std::vector<int>{9});
  CHECK(plain.phase() == Phase::Limit);
}

// Cross the first mismatch, EOS and length boundaries independently.
// Index 3 means all drafts accepted. EOS index 4 means no EOS.
static void prefixes() {
  for (size_t reject = 0; reject <= 3; ++reject)
    for (size_t eos = 0; eos <= 4; ++eos)
      for (size_t budget = 0; budget <= 5; ++budget) {
        PlanRun run(plan(), 0, budget);
        if (!budget) {
          CHECK(run.phase() == Phase::Limit && !run.begin());
          continue;
        }
        std::array target{1, 2, 3, 4};
        if (eos < 4)
          target[eos] = 0;
        std::array draft{target[0], target[1], target[2]};
        if (reject < 3)
          draft[reject] = 99;
        const auto n = std::min({reject + 1, eos + 1, budget});
        CHECK(run.commit(true).empty() && !run.verify(draft, target));
        CHECK(run.begin() && !run.begin());
        CHECK(run.verify(draft, target) && !run.verify(draft, target));
        CHECK(run.phase() == Phase::Pending && run.keep_rows() == n);
        CHECK(run.remaining() == budget && run.accepted() == 0);
        CHECK(run.commit(true) ==
              std::vector<int>(target.begin(), target.begin() + n));
        CHECK(run.accepted() == std::min(n, reject));
        CHECK(run.remaining() == budget - n && run.commit(true).empty());
        const auto expected = eos < n       ? Phase::Eos
                              : n == budget ? Phase::Limit
                                            : Phase::Ready;
        CHECK(run.phase() == expected);
        CHECK(run.begin() == (expected == Phase::Ready));
        if (expected != Phase::Ready) {
          run.cancel();
          CHECK(!run.verify(draft, target) && run.phase() == expected);
        }
      }
  PlanRun run(plan(), 0, 8);
  CHECK(run.begin() && run.verify(std::array{0, 2, 3}, std::array{1, 2, 3, 4}));
  CHECK(run.commit(true) == std::vector<int>{1});
  CHECK(run.begin() &&
        run.verify(std::array{1, 0, -1}, std::array{1, 0, -1, -1}));
  CHECK(run.commit(true) == (std::vector<int>{1, 0}));
  CHECK(run.phase() == Phase::Eos && run.remaining() == 5);
}

static void faults() {
  static_assert(!std::is_copy_constructible_v<PlanRun>);
  static_assert(!std::is_move_constructible_v<PlanRun>);
  for (auto at : {Phase::Ready, Phase::Verifying, Phase::Pending}) {
    PlanRun run(plan(), 0, 8);
    CHECK(run.begin() &&
          run.verify(std::array{1, 2, 3}, std::array{1, 2, 3, 4}));
    CHECK(run.commit(true).size() == 4);
    if (at != Phase::Ready)
      CHECK(run.begin());
    if (at == Phase::Pending)
      CHECK(run.verify(std::array{1, 2, 3}, std::array{1, 0, 3, 4}));
    CHECK(run.phase() == at);
    run.fail(Failure::Timeout);
    CHECK(run.commit(true).empty() && run.keep_rows() == 0);
    run.finish_drain(true, true);
    CHECK(run.phase() == Phase::Host && run.remaining() == 4 &&
          run.accepted() == 3);
  }
  PlanRun malformed(plan(), 0, 4);
  CHECK(malformed.begin() &&
        !malformed.verify(std::array{1, 2, 3}, std::array{1, -1, 3, 4}));
  CHECK(malformed.keep_rows() == 0 &&
        malformed.failure() == Failure::InvalidTrace);

  struct Injection {
    float value;
    int id;
    unsigned credit, elapsed;
    Failure reason;
  };
  CommandRing ring(1);
  CHECK(ring.reserve(0, 4) && !ring.reserve(1, 4));
  for (auto f : std::array{Injection{NAN, 0, 1, 1, Failure::NonFinite},
                           Injection{INFINITY, 0, 1, 1, Failure::NonFinite},
                           Injection{-INFINITY, 0, 1, 1, Failure::NonFinite},
                           Injection{1, -1, 1, 1, Failure::BadExpert},
                           Injection{1, 8, 1, 1, Failure::BadExpert},
                           Injection{1, 0, ring.credit(), 1, Failure::RingFull},
                           Injection{1, 0, 1, 10, Failure::Timeout}}) {
    PlanRun run(plan(), 0, 5);
    CHECK(run.begin() && run.check_route(1, 7, 8, 1, 9, 10));
    CHECK(!run.check_route(f.value, f.id, 8, f.credit, f.elapsed, 10));
    CHECK(run.phase() == Phase::Draining && !run.begin());
    run.fail(Failure::InvalidTrace);
    CHECK(run.failure() == f.reason && run.commit(true).empty());
    run.finish_drain(true, true);
    CHECK(run.phase() == Phase::Host && !run.begin());
  }
  for (bool retired : {false, true})
    for (bool restored : {false, true}) {
      auto p = plan();
      p.recovery = Recovery::Stop;
      PlanRun run(p, 0, 5);
      CHECK(run.begin() && !run.verify({}, {}));
      CHECK(run.failure() == Failure::InvalidTrace);
      run.finish_drain(retired, restored);
      run.finish_drain(true, true);
      CHECK(run.phase() ==
            (retired && restored ? Phase::Stopped : Phase::Poisoned));
      CHECK(!run.begin());
    }
  for (int stage = 0; stage <= 3; ++stage) {
    PlanRun run(plan(), 0, 6);
    if (stage >= 1)
      CHECK(run.begin());
    if (stage >= 2)
      CHECK(run.verify(std::array{1, 2, 3}, std::array{1, 2, 3, 4}));
    if (stage == 3) {
      CHECK(run.commit(false).empty());
      CHECK(run.failure() == Failure::RestoreFailed);
    }
    run.cancel();
    CHECK(run.keep_rows() == 0 && run.commit(true).empty());
    CHECK(run.remaining() == 6 && run.accepted() == 0);
    run.finish_drain(true, true);
    CHECK(run.phase() == Phase::Cancelled && !run.begin());
  }
}

static void tuning() {
  using std::nullopt;
  CHECK(resolve_mode(nullopt, nullopt) == Mode::Off);
  CHECK(resolve_mode(nullopt, "auto") == Mode::Auto);
  CHECK(resolve_mode("off", "dispatch") == Mode::Off);
  CHECK(resolve_mode("0", "1") == Mode::Off);
  CHECK(resolve_mode("probe", "bad") == Mode::Probe);
  CHECK(resolve_mode("dispatch", "off") == Mode::Dispatch);
  CHECK(!resolve_mode("", "dispatch") && !resolve_mode(nullopt, "bad"));

  // A two-row block is a Verify block too: the depth policy settles on one
  // draft for English, so the shape it actually runs must have a profile.
  CHECK(workload(1) == Workload::Plain && workload(2) == Workload::Mtp);
  CHECK(workload(4) == Workload::Mtp && workload(3) == Workload::Unsupported);
  CHECK(workload(8) == Workload::Prefill && workload(512) == Workload::Prefill);
  std::array<Abba, 10> samples;
  samples.fill({104, 99, 101, 106});
  Profile profile{4, true, samples};
  auto choose = [&] {
    return select_mode(Mode::Auto, profile.rows, true, profile);
  };
  for (int rows : {-1, 0, 1, 2, 3, 4, 5, 7, 8, 16}) {
    profile.rows = rows;
    CHECK(choose().mode == (rows == 1 || rows == 2 || rows == 4 || rows >= 8
                                ? Mode::Dispatch
                                : Mode::Off));
  }
  // A profile recorded for a four-row block says nothing about a two-row one.
  profile.rows = 2;
  CHECK(select_mode(Mode::Auto, 4, true, profile).mode == Mode::Off);
  profile.rows = 4;
  CHECK(choose().p_value == 2.0 / 1024);
  CHECK(select_mode(Mode::Auto, 1, true, profile).mode == Mode::Off);
  CHECK(select_mode(Mode::Dispatch, 4, false, profile).mode == Mode::Off);
  profile.verified = false;
  CHECK(choose().mode == Mode::Off);
  CHECK(select_mode(Mode::Dispatch, 4, true, profile).mode == Mode::Off);
  profile.verified = true;
  profile.blocks = std::span(samples).first(9);
  CHECK(choose().mode == Mode::Probe);
  for (auto mode : {Mode::Off, Mode::Probe, Mode::Dispatch})
    CHECK(select_mode(mode, 4, true, profile).mode == mode);
  std::array<Abba, 11> excess{};
  profile.blocks = excess;
  CHECK(choose().reason == Reason::Invalid);
  profile.blocks = samples;
  samples.fill({102, 100, 100, 102});
  CHECK(choose().reason == Reason::BelowThreshold);
  profile.previous = Mode::Dispatch;
  CHECK(choose().mode == Mode::Dispatch);
  samples.fill({101, 100, 100, 101});
  CHECK(choose().mode == Mode::Off);
  samples.fill({100, 100, 100, 100});
  CHECK(choose().p_value == 1 && choose().mode == Mode::Off);
  samples.fill({110, 100, 100, 110});
  samples[0] = {90, 100, 100, 90};
  CHECK(choose().p_value == 22.0 / 1024 && choose().mode == Mode::Dispatch);
  samples[1] = samples[0];
  CHECK(choose().p_value == 112.0 / 1024 && choose().reason == Reason::Noise);
  samples[0] = {110, 111, 80, 110};
  CHECK(choose().reason == Reason::TailRegression);
  for (double bad : {0., -1., double(INFINITY), double(NAN)}) {
    samples[0].a2 = bad;
    CHECK(choose().reason == Reason::Invalid && choose().mode == Mode::Off);
  }
}

int main() {
  {
    constexpr int jobs = max_rows * max_top;
    int ids[jobs];
    bool hot[jobs];
    int8_t mask[jobs];
    for (int i = 0; i < jobs; ++i) {
      ids[i] = i;
      hot[i] = i > 1;
    }
    ids[17] = ids[3];
    balance_verify(ids, hot, mask, {10, 20, 10, 1});
    int moved = 0;
    for (int i = 0; i < jobs; ++i) {
      CHECK(mask[i] == 0 || mask[i] == 1);
      moved += mask[i];
    }
    CHECK(mask[0] && mask[1] && mask[17] == mask[3]);
    CHECK(moved > 2 && moved < jobs);
    balance_verify(ids, hot, mask, {10, 20, 1000, 1});
    for (int i = 0; i < jobs; ++i)
      CHECK(mask[i] == (i < 2));
  }
  plans();
  prefixes();
  faults();
  tuning();
}
