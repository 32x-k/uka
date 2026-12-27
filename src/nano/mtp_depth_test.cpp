// The depth policy is the one host-side decision that changes how many rows an
// MTP round verifies, so it is pinned here without a GPU: the probe schedule, the
// fail-closed paths, and which depth each measured shape selects.
#include "mtp_depth.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace nano::mtp_depth;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

// A round time in milliseconds, and the rows it committed, for one depth. A depth
// that is measured more than once is measured the same way, which is what a
// stable shape and a steady acceptance look like.
struct Sample {
  int depth;
  double ms;
  int rows;
};

// Run the schedule to the end, reporting the depth of every round it asks for.
static std::vector<int> schedule(int deepest, int budget, int *depth_out = nullptr) {
  DepthPolicy p(deepest, budget);
  std::vector<int> asked;
  for (int i = 0; i < 64; ++i) {
    if (p.frozen()) {
      if (depth_out)
        *depth_out = p.depth();
      return asked;
    }
    const int d = p.next(budget);
    asked.push_back(d);
    p.note(d, 10.0, d + 1);
  }
  std::fprintf(stderr, "schedule did not decide\n");
  std::exit(EXIT_FAILURE);
}

// Feed one measurement per round the policy asks for and return the depth it
// settled on. A frozen choice is not final until the re-check has had its
// rounds: the pair can stop probing early and leave the demotion to step_down.
static int choose(int deepest, const std::vector<Sample> &samples,
                  unsigned allowed = DepthPolicy::depths) {
  DepthPolicy p(deepest, 256, allowed);
  int settled = 0;
  for (size_t i = 0; i < 512; ++i) {
    if (p.frozen() &&
        (p.depth() == 0 || ++settled > DepthPolicy::probe_rounds))
      return p.depth();
    const int d = p.next(256);
    bool fed = false;
    for (const auto &s : samples)
      if (s.depth == d) {
        p.note(d, s.ms * 1e6, s.rows);
        fed = true;
        break;
      }
    if (!fed) {
      std::fprintf(stderr, "no sample for depth %d\n", d);
      std::exit(EXIT_FAILURE);
    }
  }
  std::fprintf(stderr, "choose did not decide\n");
  std::exit(EXIT_FAILURE);
}

// A round's cost grows with the depth and a draft is only worth proposing when
// the target reproduces it, so the same cost curve picks a different depth for
// each acceptance profile. Times are the R9700 measurements, in milliseconds.
static const std::vector<Sample> cost{//
                                       {0, 17.3, 1},
                                       {1, 24.3, 2},
                                       {2, 31.3, 3},
                                       {3, 38.3, 4}};

static void profiles() {
  // Clouds, long answer: the shallow depth returns two rows in 24.3 ms against
  // one row in 17.3 ms, so it pays; the deeper round then returns four rows in
  // 38.3 ms and pays for itself again.
  CHECK(choose(3, cost) == 3);
  // The same shallow depth, but the deeper round returns no more rows than the
  // shallow one does. Two rows in 38.3 ms is not worth a wider block than two
  // rows in 24.3 ms, and the extra drafts are work that was thrown away.
  CHECK(choose(3, {{0, 17.3, 1}, {1, 24.3, 2}, {3, 38.3, 2}}) == 1);
  // Japanese: the target keeps one draft in three, so a two-row round costs a
  // third more than a Plain step and returns one row. The pair stops probing on
  // its second round - and the deeper depth is never tested, because it cannot
  // pay when the shallow one does not.
  CHECK(choose(3, {{0, 17.3, 1}, {1, 24.3, 1}, {3, 38.3, 1}}) == 0);
  {
    DepthPolicy jp(3, 256);
    std::vector<int> asked;
    for (int i = 0; i < 16; ++i) {
      const int d = jp.next(256);
      asked.push_back(d);
      jp.note(d, d ? 24.3e6 : 17.3e6, 1);
      if (jp.frozen())
        break;
    }
    // The shallow depth and Plain: enough to see that the pair is not worth
    // finishing, and the schedule stops there. The choice is not taken from it -
    // a single round that kept no draft is what a miss looks like - so the
    // request keeps the shallow depth and the rounds that follow demote it, once
    // Plain is ahead by the wider margin a step down asks for.
    CHECK(asked.size() == 2 && asked[0] == 1 && asked[1] == 0);
    CHECK(jp.depth() == 1 && jp.testing() < 0);
    for (int i = 0; i < 16 && jp.depth() > 0; ++i)
      jp.note(jp.next(256), 24.3e6, 1);
    CHECK(jp.depth() == 0 && jp.frozen());
  }
  // A single draft that the target keeps is worth more than the Plain step it
  // costs, and nothing deeper is.
  CHECK(choose(3, {{0, 17.3, 1}, {1, 19.0, 2}, {3, 24.3, 2}}) == 1);
  // Same measured rounds, shallower maximum: the schedule only names the depths
  // it can choose, so there is no deeper depth to test.
  CHECK(choose(1, {{0, 17.3, 1}, {1, 24.3, 2}}) == 1);
  // A block of three rows is not a shape the kernels run, so a request for depth
  // 2 is clamped to the nearest depth a round can actually take.
  CHECK(choose(2, {{0, 17.3, 1}, {1, 24.3, 2}, {2, 31.3, 3}}) == 1);
  // With the shape allowed, the same numbers do select it.
  CHECK(choose(2, {{0, 17.3, 1}, {1, 24.3, 2}, {2, 31.3, 3}}, 0b1111u) == 2);
}

static void schedules() {
  int chosen = -1;
  // The pair alternates the shallow depth and Plain so both are measured on the
  // same stretch of the answer, then the request runs at the depth that won and
  // inserts one deeper round after `probe_rounds` rounds. The block shapes are 2
  // and 4 rows, so depth 2 is not on the list.
  auto asked = schedule(3, 256, &chosen);
  const size_t pair = 2 * DepthPolicy::probe_rounds;
  // Every deeper sample costs the rounds the request would have run anyway plus
  // the one round that measures the wider block.
  CHECK(asked.size() == pair + DepthPolicy::probe_rounds *
                                  (1 + DepthPolicy::probe_rounds));
  for (int i = 0; i < DepthPolicy::probe_rounds; ++i) {
    CHECK(asked[size_t(2 * i)] == 1);
    CHECK(asked[size_t(2 * i + 1)] == 0);
  }
  for (int i = 0; i < DepthPolicy::probe_rounds; ++i) {
    const size_t at = pair + size_t(i) * (1 + DepthPolicy::probe_rounds);
    CHECK(asked[at] == 1);
    CHECK(asked[at + 1] == 1);
    CHECK(asked[at + 2] == 1);
    CHECK(asked[at + 3] == 3);
  }
  CHECK(chosen == 3);
  // Every shape allowed: the deeper test names depth 2, the next one up.
  DepthPolicy wide(3, 256, 0b1111u);
  CHECK(wide.next(256) == 1);
  wide.note(1, 20e6, 2);
  CHECK(wide.next(256) == 0);
  wide.note(0, 17e6, 1);
  // Depth 0 was asked for: no probe, no choice.
  DepthPolicy plain(0, 256);
  CHECK(plain.decided() && plain.frozen() && !plain.probing());
  CHECK(plain.next(256) == 0);
  // Too short to calibrate: the shallow depth stays and nothing is probed.
  DepthPolicy fixed(3, DepthPolicy::min_budget - 1);
  CHECK(!fixed.probing() && !fixed.decided() && fixed.next(256) == 1);
  fixed.note(1, 1e6, 2);
  CHECK(fixed.cost(1).rounds == 0 && fixed.depth() == 1);
  // A round the budget cut short is Plain and does not consume the schedule, so
  // the tail of an answer never counts as a probe of the depth it skipped.
  DepthPolicy tail(3, 256);
  CHECK(tail.next(4) == 1);
  tail.note(1, 24e6, 2);
  CHECK(tail.next(4) == 0);
  tail.note(0, 17e6, 1);
  CHECK(tail.next(1) == 0); // a depth-1 round needs two rows
  CHECK(tail.next(4) == 1); // the schedule is where it was
  // A Plain step that was not scheduled is not the Plain probe.
  DepthPolicy forced(3, 256);
  CHECK(forced.next(256) == 1);
  forced.note(0, 17e6, 1);
  CHECK(forced.cost(0).rounds == 0);
  // Nonsense measurements are dropped instead of scored.
  DepthPolicy junk(3, 256);
  CHECK(junk.next(256) == 1);
  junk.note(1, 0, 1);
  junk.note(1, -1, 1);
  junk.note(1, 1e6, 0);
  junk.note(1, 1e6, 3);
  CHECK(junk.cost(1).rounds == 0);
}

// The rounds right after a prompt reproduce their own drafts far more often than
// the ones that follow, so the deeper depth is tested from the middle of the
// answer and not from its head - and the choice the test settles on can still be
// taken back down, in the one direction the acceptance moves.
static void head_is_not_the_middle() {
  DepthPolicy p(3, 256);
  for (int i = 0; i < 2 * DepthPolicy::probe_rounds; ++i) {
    const int d = p.next(256);
    p.note(d, cost[size_t(d)].ms * 1e6, cost[size_t(d)].rows);
  }
  // The head keeps both drafts, so the shallow depth pays and the deeper one is
  // the next thing to measure.
  const int first = p.next(256); // ends the pair and takes the decision
  CHECK(p.decided() && !p.probing());
  CHECK(first == 1 && p.testing() == 3);
  // The answer then settles at one kept draft in two: the four-row round returns
  // two rows instead of four, so it does not earn the wider block.
  for (int i = 0; i < 4 * DepthPolicy::probe_rounds && p.testing() >= 0; ++i) {
    const int d = p.next(256);
    p.note(d, d == 3 ? 39.0e6 : 24.3e6, 2);
  }
  CHECK(p.depth() == 1 && p.testing() < 0 && p.frozen());
  // A two-row round that stops returning a second row no longer pays either, and
  // the choice steps down to Plain - the one direction it can move. It takes more
  // than a dozen rounds, because the estimate is the average of every round and a
  // dozen rounds is not yet a different answer.
  for (int i = 0; i < 4 * DepthPolicy::probe_rounds; ++i)
    p.note(p.next(256), 26.5e6, 1);
  CHECK(p.depth() == 1);
  for (int i = 0; i < 64; ++i)
    p.note(p.next(256), 26.5e6, 1);
  CHECK(p.depth() == 0);
}

static void missing() {
  // A depth the pair named but never timed leaves the shallow depth in place: a
  // comparison with a missing term is not a comparison.
  DepthPolicy skip(3, 256);
  for (int i = 0; i < 2 * DepthPolicy::probe_rounds; ++i) {
    const int d = skip.next(256);
    if (d > 0)
      skip.note(d, 24e6, 2);
  }
  skip.next(256); // the call that ends the pair and takes the decision
  CHECK(skip.decided() && skip.frozen());
  CHECK(skip.cost(0).rounds == 0 && skip.cost(1).rounds == 3);
  CHECK(skip.depth() == 1 && skip.testing() < 0);
  // The answer ends before the schedule does: a Plain step is still taken, but it
  // is not evidence and the schedule does not advance.
  DepthPolicy cut(3, 256);
  for (int i = 0; i < DepthPolicy::probe_rounds; ++i)
    CHECK(cut.next(0) == 0);
  CHECK(cut.cost(0).rounds == 0 && cut.cost(1).rounds == 0 && cut.depth() == 1);
}

// A depth an earlier run measured is adopted without probes: the request runs it
// from the first round, and the run summary says so (probes=0).
static void adopts_a_cached_depth() {
  DepthPolicy p(3, 256);
  p.adopt(1);
  CHECK(p.decided() && p.frozen() && !p.probing());
  CHECK(p.depth() == 1 && p.testing() < 0);
  for (int i = 0; i < 8; ++i)
    CHECK(p.next(256) == 1);
  CHECK(p.probes() == 0);
  CHECK(p.status().find("probes=0") != std::string::npos);
  // Plain is a decision too.
  DepthPolicy plain(3, 256);
  plain.adopt(0);
  CHECK(plain.decided() && plain.depth() == 0);
  CHECK(plain.next(256) == 0);
  // A depth the block shapes cannot run, or one deeper than this request may
  // run, is ignored and the request calibrates as usual.
  DepthPolicy bad(3, 256);
  bad.adopt(2); // no 3-row block shape
  CHECK(!bad.decided() && bad.probing() && bad.depth() == 1);
  DepthPolicy deep(1, 256);
  deep.adopt(3); // deeper than the request asked for
  CHECK(!deep.decided() && deep.probing() && deep.depth() == 1);
}

static void noisy_rounds() {
  for (bool sustained : {false, true}) {
    DepthPolicy p(3, 256);
    for (int i = 0; i < 6; ++i) {
      int d = p.next(256);
      CHECK(d == (i % 2 ? 0 : 1));
      p.note(d, d ? (sustained || !i ? 48.0e6 : 14.0e6) : 10.0e6, d + 1);
    }
    CHECK(p.next(256) == (sustained ? 0 : 1));
    CHECK(p.cost(1).ns == (sustained ? 144e6 : 76e6));
  }
  // Three very early wider rounds kept two extra tokens twice.
  // Their unadjusted mean alone would favour the wider shape.
  DepthPolicy p(3, 256);
  int deep = 0;
  for (int i = 0; i < 18; ++i) {
    int d = p.next(256);
    int rows = d == 3 ? (++deep == 3 ? 2 : 4) : d + 1;
    p.note(d, d == 3 ? 21e6 : d ? 14e6 : 10e6, rows);
  }
  CHECK(deep == 3 && p.score(3) > p.score(1));
  CHECK(p.depth() == 1 && p.frozen());

  // After steady acceptance earns a wider verifier, a brief 2-10%
  // advantage for the shallow verifier should not end the test early.
  DepthPolicy wide(3, 256);
  for (int i = 0; i < 18; ++i) {
    int d = wide.next(256);
    wide.note(d, d == 3 ? 21.5e6 : d ? 14e6 : 10e6, d + 1);
  }
  CHECK(wide.depth() == 3 && wide.frozen());
  for (int i = 0; i < 3; ++i) {
    CHECK(wide.next(256) == 3);
    wide.note(3, 21.5e6, 2);
  }
  CHECK(wide.score(1) > wide.score(3) * 1.02);
  CHECK(wide.score(1) < wide.score(3) * 1.10);
  CHECK(wide.depth() == 3);
  for (int i = 0; i < 3; ++i)
    wide.note(wide.next(256), 21.5e6, 2);
  CHECK(wide.depth() == 1);
}

int main() {
  noisy_rounds();
  profiles();
  schedules();
  head_is_not_the_middle();
  missing();
  adopts_a_cached_depth();
  // The report line has to say what was measured, not just what was chosen.
  DepthPolicy p(3, 256);
  for (int i = 0; i < 2 * DepthPolicy::probe_rounds; ++i) {
    const int d = p.next(256);
    p.note(d, cost[size_t(d)].ms * 1e6, cost[size_t(d)].rows);
  }
  for (int i = 0; i < 16 && !p.frozen(); ++i) {
    const int d = p.next(256);
    p.note(d, cost[size_t(d)].ms * 1e6, cost[size_t(d)].rows);
  }
  const std::string s = p.status();
  CHECK(s.find("mtp_depth=3/3") != std::string::npos);
  CHECK(s.find("round_ms=17.30/24.30/0.00/38.30") != std::string::npos);
  std::printf("Nano MTP depth policy passed (%s)\n", s.c_str());
}
