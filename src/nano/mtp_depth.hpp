#pragma once
// How deep one MTP round should draft, decided from rounds that were measured.
//
// A round at depth d proposes d drafts and verifies d + 1 rows in one block. The
// tokens a round commits do not depend on d - a greedy verify is lossless - so
// the depth only trades the cost of a round for the rows it returns. Both terms
// are workload specific: a round costs a fixed part (the Verify block, which
// streams the weights once for every row in it) plus a per-draft part (the MTP
// layer and one full vocabulary head pass), and the rows depend on how often the
// target reproduces a draft. Neither term is assumed here. A request measures
// every depth it runs and scores the measured round against the measured Plain
// step, so the decision is only ever made from evidence.
//
// The two measurements are not equally easy to trust. The block cost is a
// property of the shape and settles within a round or two. The acceptance is a
// property of the answer, and the rounds right after a prompt reproduce their own
// drafts far more often than the ones that follow - 0.91 against 0.66 per stage
// on the English prompt, four rows against one on the first three rounds. A
// probe therefore measures the shallow depth against Plain where the answer
// starts, because those two are what every answer is compared on, and it leaves
// the deeper depth to a round taken later, from the middle of the answer, where
// the block it buys has to pay for itself on the acceptance the answer really
// has. Probing the deepest depth first - which is what the fixed path runs -
// measured a four-row round at three and a half rows and chose it, and the middle
// of the answer then returned one.
//
// The schedule is deterministic. The shallow depth and Plain alternate so both
// are measured on the same stretch of the answer, then the request runs at the
// depth that won and inserts one deeper round every `probe_rounds` rounds until
// that depth has a sample. Every estimate is the average of every round measured
// so far, not of a window: a dozen rounds of a bursty acceptance is a different
// number every time, and a request that re-decided on one of them left a depth
// that was 25% ahead over the answer as a whole. A step up has to clear `margin`,
// a step down has to clear `down_margin`: leaving the depth that pays is the
// mistake that cannot be undone, because the rounds that would bring it back are
// the ones that made it stop paying. A request that cannot afford the probes, or
// a depth the schedule named but never timed, keeps the shallow depth - which is
// the shape a round can run and the cheapest one that drafts at all.
#include <cstddef>
#include <cstdio>
#include <string>

namespace nano::mtp_depth {

// One stage of the draft chain. Stage s is the draft that predicts row s + 1, so
// only a round deeper than s proposes it and only a round that committed s + 2
// rows reproduced it. The stage is what the acceptance is a property of: it does
// not depend on how many rows the Verify block had.
struct Stage {
  int tried = 0;
  int accepted = 0;
};

struct DepthCost {
  double ns = 0;
  int rounds = 0;
  int rows = 0;
};

class DepthPolicy {
public:
  static constexpr int max_depth = 3;
  // A Verify block is 2, 4 or 8 rows wide: the EXL3 batch kernels take those
  // shapes and nothing else, and a block of 3 rows would be launched as an
  // 8-row tile over buffers sized for 3. So the depths a round may run at are
  // the ones whose block is 2 or 4 rows, plus Plain.
  static constexpr unsigned depths = 0b1011u;
  // A round is stable to a few percent, so three rounds time a depth well enough
  // to separate the depths, which differ by a third. The shallow pair is three
  // rounds each and the deeper test is three rounds on top of a request that is
  // already running, so the calibration stays near 0.2 s.
  static constexpr int probe_rounds = 3;
  // Below this many tokens left the probes would cost more than they can win, so
  // the request keeps the shallow depth.
  static constexpr int min_budget = 96;
  // A deeper depth has to beat the one below it by this much. The rows it adds
  // are rows the shallower round was already returning when it got that far, and
  // the drafts it adds are work that is thrown away when they are wrong, so a
  // measurement that only ties it must not move the request onto a wider block.
  static constexpr double margin = 0.02;
  // Leaving the depth that pays is the one mistake that cannot be undone, so a
  // step down is taken only when the shallower round is ahead by this much.
  // Acceptance is bursty: without the wider margin a bad patch ends a request
  // that was ahead over the answer as a whole.
  static constexpr double down_margin = 0.10;

  DepthPolicy() = default;
  // `shapes` has bit d set for every depth the block kernels can run. A deepest
  // depth that is not one of them is clamped down to the nearest one that is,
  // because a round can only be scheduled at a shape it can run.
  DepthPolicy(int deepest, int remaining, unsigned shapes = depths);

  // The depth for the next round, 0 for a Plain step. A round needs d + 1 rows of
  // budget; when the request is too short for the scheduled depth this returns 0
  // and leaves the schedule where it is, so the tail of an answer is Plain
  // without polluting a probe.
  int next(int remaining);
  // Start from a depth an earlier run measured: the request runs that depth from
  // its first round and spends nothing on probes. A depth the block shapes do
  // not allow, or one deeper than this request may run, is ignored.
  void adopt(int d);
  // Record the round that just ran: the depth it ran at, its wall clock and the
  // rows it committed. A round that did not run at the scheduled depth is not
  // evidence and is ignored.
  void note(int depth, double ns, int rows);

  bool probing() const { return probing_; }
  bool decided() const { return decided_; }
  // Rounds measured as probes, for the run summary: a request that adopted a
  // cached depth reports 0.
  int probes() const { return probes_; }
  // No further depth will be tested, so the choice is what the request runs.
  bool frozen() const { return frozen_; }
  int deepest() const { return deepest_; }
  // The depth the next round should use once the pair is measured.
  int depth() const { return depth_; }
  // The deeper depth being tested, or -1 when none is.
  int testing() const { return test_; }
  // Committed rows a round is expected to return at `d`, from the stage
  // acceptance measured so far. A stage with no attempt counts as never accepted.
  double rows(int d) const;
  // Committed rows per nanosecond, or 0 when the depth has no measurement.
  double score(int d) const;
  const DepthCost &cost(int d) const { return cost_[size_t(d)]; }
  Stage stage(int s) const;
  // "mtp_depth=1/3 testing=3 round_ms=..." style, for the run summary.
  std::string status() const;

private:
  bool allowed(int d) const {
    return d >= 0 && d <= max_depth && (allowed_ >> d & 1u);
  }
  // The shallowest depth a round can run: the incumbent, and the depth the pair
  // is measured on.
  int shallow() const;
  void note_probe();
  void decide_pair();
  void conclude_test();
  void step_down();

  unsigned allowed_ = depths;
  int deepest_ = max_depth;
  int depth_ = 1;
  bool probing_ = false, decided_ = false, frozen_ = false;
  // The pair: the shallow depth and Plain, alternating.
  int plan_[2 * probe_rounds]{};
  int steps_ = 0;
  int probes_ = 0;
  int at_ = 0;
  int pending_ = -1;
  // The deeper depth being tested from the middle of the answer.
  int test_ = -1;
  int test_pending_ = -1;
  // Rounds run at the decided depth since the last test round, and since the
  // running depth was last re-checked against the shallower ones.
  int since_test_ = 0;
  int since_check_ = 0;
  DepthCost cost_[max_depth + 1];
  Stage stage_[max_depth];
};

inline DepthPolicy::DepthPolicy(int deepest, int remaining, unsigned shapes) {
  allowed_ = shapes & ((1u << (max_depth + 1)) - 1u);
  // Plain is always available, and the deepest depth has to be a shape a block
  // can run: a policy asked for depth 2 schedules depth 1 instead.
  allowed_ |= 1u;
  int d = deepest < 0 ? 0 : deepest > max_depth ? max_depth : deepest;
  while (d > 0 && !allowed(d))
    --d;
  deepest_ = d;
  depth_ = shallow();
  // Depth 0 is Plain, which is not a depth to choose: the request asked for it.
  decided_ = deepest_ < 1;
  frozen_ = decided_;
  probing_ = !decided_ && remaining >= min_budget;
  // The shallow depth and Plain, alternating, so the two rounds the request is
  // choosing between are measured on the same stretch of the answer.
  if (probing_)
    for (int i = 0; i < probe_rounds; ++i) {
      plan_[steps_++] = depth_;
      plan_[steps_++] = 0;
    }
}

inline int DepthPolicy::shallow() const {
  for (int d = 1; d <= deepest_; ++d)
    if (allowed(d))
      return d;
  return 0;
}

inline void DepthPolicy::adopt(int d) {
  if (!allowed(d) || d > deepest_)
    return;
  depth_ = d;
  probing_ = false;
  decided_ = frozen_ = true;
  test_ = -1;
}

inline int DepthPolicy::next(int remaining) {
  if (probing_) {
    if (at_ >= steps_) {
      decide_pair();
      return next(remaining);
    }
    const int d = plan_[at_];
    if (remaining < d + 1)
      return 0;
    pending_ = d;
    ++at_;
    return d;
  }
  // The deeper depth is tested from the middle of the answer, one round at a
  // time, so the request spends most of its rounds at the depth that already
  // pays. A round the budget cannot cover is skipped rather than measured on the
  // tail, where the answer is about to end.
  if (test_ >= 0 && since_test_ >= probe_rounds) {
    if (remaining < test_ + 1)
      return depth_;
    test_pending_ = test_;
    return test_;
  }
  return depth_;
}

inline void DepthPolicy::note(int depth, double ns, int rows) {
  if (!(ns > 0) || rows < 1 || rows > depth + 1)
    return;
  // A round is evidence of the depth it ran at only when it was the round the
  // schedule asked for: a scheduled probe, the deeper test, or a round at the
  // depth the request settled on. Anything else - the tail Plain steps - is not
  // a measurement of a choice.
  const bool probe = probing_ && depth == pending_;
  const bool test = !probing_ && depth == test_pending_;
  const bool run = !probing_ && decided_ && depth_ > 0 && depth == depth_;
  if (!probe && !test && !run)
    return;
  if (probe)
    pending_ = -1;
  if (test)
    test_pending_ = -1;
  DepthCost &c = cost_[size_t(depth)];
  c.ns += ns;
  ++c.rounds;
  c.rows += rows;
  // Stage s is tried by a round deeper than s that got as far as row s + 1, and
  // accepted when the round reproduced the draft that predicts row s + 2.
  for (int s = 0; s < depth && s < max_depth; ++s)
    if (rows >= s + 1) {
      ++stage_[s].tried;
      if (rows >= s + 2)
        ++stage_[s].accepted;
    }
  if (probe) {
    ++probes_;
    note_probe();
    return;
  }
  if (test) {
    since_test_ = 0;
    if (cost_[size_t(test_)].rounds >= probe_rounds)
      conclude_test();
    return;
  }
  ++since_test_;
  // Acceptance falls as an answer goes on, so the depth that pays at the start of
  // one does not have to be the depth that pays in its middle. Re-check the
  // running depth against the shallower ones as the rounds come in; the choice
  // can only step down, so it cannot oscillate.
  if (++since_check_ >= probe_rounds) {
    since_check_ = 0;
    step_down();
  }
}

// Stage s is only proposed by a round deeper than s, and only counted when the
// round committed row s + 1, so a stage is tried when the round got that far.
// Dividing by every round instead would report P(accept s) rather than
// P(accept s | accept s - 1), and the chain of stage rates would overcount the
// rows a deeper round returns.
inline Stage DepthPolicy::stage(int s) const {
  if (s < 0 || s >= max_depth)
    return Stage{};
  return stage_[s];
}

inline double DepthPolicy::rows(int d) const {
  double sum = 1, p = 1;
  for (int s = 0; s < d; ++s) {
    const Stage st = stage(s);
    p *= st.tried ? double(st.accepted) / st.tried : 0.0;
    sum += p;
  }
  return sum;
}

inline double DepthPolicy::score(int d) const {
  const DepthCost &c = cost_[size_t(d)];
  if (!c.rounds || !(c.ns > 0))
    return 0;
  return rows(d) / (c.ns / c.rounds);
}

// A pair that already shows Plain ahead stops probing: the remaining rounds
// would only confirm it, and the deeper depth is not worth testing when the
// shallow one does not pay. This is the one case where a measurement is not
// worth taking, because the answer it would give is already known.
//
// What the pair does not do is conclude from it that the draft is worthless. One
// shallow round that kept no draft is what a single miss looks like, and the
// first round of a request is the one most likely to miss - the prompt's own
// draft rows are the last thing the prefill wrote, so their low bits move with
// the block it wrote them in. The choice therefore stays at the shallow depth,
// and the rounds that follow demote it to Plain through step_down, which asks
// the shallower arm to be ahead by down_margin instead of margin and averages
// every round it has seen.
inline void DepthPolicy::note_probe() {
  if (!probing_ || !cost_[0].rounds)
    return;
  if (score(depth_) > score(0) * (1.0 + margin))
    return;
  probing_ = false;
  decided_ = frozen_ = true;
  test_ = -1;
}

inline void DepthPolicy::decide_pair() {
  probing_ = false;
  decided_ = true;
  // Every depth the pair named has to have a sample, or the comparison is not a
  // comparison and the shallow depth stays.
  for (int d = 0; d <= depth_; ++d)
    if (allowed(d) && !cost_[size_t(d)].rounds) {
      frozen_ = true;
      test_ = -1;
      return;
    }
  // The shallow depth replaces Plain only when it returns measurably more rows
  // per nanosecond. Plain is the incumbent: it is what a request without MTP
  // runs, and a round that only ties it is a round that spent drafts to return
  // the row it already had.
  if (!(score(depth_) > score(0) * (1.0 + margin))) {
    depth_ = 0;
    frozen_ = true;
    test_ = -1;
    return;
  }
  // The deeper depth has to earn its place on the acceptance the answer has in
  // its middle, so it is tested later, from a request that is already running at
  // the depth that pays. A deeper depth with no test is not taken: the block it
  // needs is wider than the one that was measured.
  test_ = -1;
  for (int d = depth_ + 1; d <= deepest_; ++d)
    if (allowed(d)) {
      test_ = d;
      break;
    }
  frozen_ = test_ < 0;
  since_test_ = 0;
}

inline void DepthPolicy::conclude_test() {
  const int t = test_;
  test_ = -1;
  frozen_ = true;
  if (t > 0 && score(t) > score(depth_) * (1.0 + margin))
    depth_ = t;
}

// Only ever down: acceptance falls as an answer goes on, so the rounds that would
// bring a depth back are the ones that made it stop paying.
inline void DepthPolicy::step_down() {
  int best = depth_;
  for (int d = 0; d < depth_; ++d)
    if (allowed(d) && cost_[size_t(d)].rounds &&
        score(d) > score(best) * (1.0 + down_margin))
      best = d;
  depth_ = best;
}

inline std::string DepthPolicy::status() const {
  std::string s = "mtp_depth=" + std::to_string(depth_) + "/" +
                  std::to_string(deepest_);
  if (probing_)
    s += " calibrating";
  else if (test_ >= 0)
    s += " testing=" + std::to_string(test_);
  else if (!decided_)
    s += " fixed";
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                " round_ms=%.2f/%.2f/%.2f/%.2f rows=%.2f/%.2f/%.2f/%.2f "
                "probes=%d",
                cost_[0].rounds ? cost_[0].ns / cost_[0].rounds / 1e6 : 0.0,
                cost_[1].rounds ? cost_[1].ns / cost_[1].rounds / 1e6 : 0.0,
                cost_[2].rounds ? cost_[2].ns / cost_[2].rounds / 1e6 : 0.0,
                cost_[3].rounds ? cost_[3].ns / cost_[3].rounds / 1e6 : 0.0,
                rows(0), rows(1), rows(2), rows(3), probes_);
  s += buf;
  return s;
}

} // namespace nano::mtp_depth
