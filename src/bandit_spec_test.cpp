#include "uka/bandit_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Bandit = uka::BanditSpecController;
using Arm = Bandit::Arm;
using Drafter = Bandit::Drafter;

void check(bool ok, const char* description) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

// Per-step environment offered to select().
struct Env {
    bool has_suffix = false;
    int max_suffix_len = 0;
    bool has_dflash2 = true;
};

// Simulated decode round: returns (accepted_tokens incl. bonus, step wall ms).
//
// Code regime: the suffix tree is deterministic, so every drafted token is
// accepted; DFlash2 guesses ~55%/position and pays draft-gen overhead, so it
// roughly breaks even with plain decode.
// Prose regime: suffix matches are rare and shallow (~10% single-token
// acceptance); DFlash2 drafts well but its per-position quality decays with
// depth ({.85,.8,.75,.7,.4,.25,.15,.1} -> expected accept {1.53,2.40,2.58,2.58}
// for len {2,4,6,8}), so draft_len 4-6 is optimal once verify cost is priced
// in. Reward = accepted_tokens / step_ms in all cases.
std::pair<int, double> simulate_step(const Arm& arm, bool code, std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    auto chain = [&](const double* p, int n) {
        int acc = 0;
        for (int i = 0; i < n; ++i) {
            if (u(rng) >= p[i]) break;
            ++acc;
        }
        return acc;
    };
    const double verify_ms = 5.0 + 0.4 * arm.draft_len;
    switch (arm.mode) {
        case Drafter::None:
            return {1, 5.0};
        case Drafter::Suffix:
            if (code) return {arm.draft_len + 1, verify_ms};
            return {(u(rng) < 0.10 ? 1 : 0) + 1, verify_ms};
        case Drafter::DFlash2: {
            // Draft generation has fixed model overhead + per-token verify.
            const double ms = 7.5 + 0.5 * arm.draft_len;
            if (code) {
                static const double pc[] = {.55, .55, .55, .55, .55, .55, .55, .55};
                return {chain(pc, arm.draft_len) + 1, ms};
            }
            static const double expected[] = {0, 0, 1.53, 0, 2.397, 0, 2.576, 0, 2.582};
            const int acc = std::max(
                0, int(std::lround(expected[arm.draft_len] + (u(rng) - 0.5) * 0.8)));
            return {acc + 1, ms};
        }
    }
    return {1, 5.0};
}

Env code_env(std::mt19937&) {
    return Env{true, 8, true}; // repetitive source: deep suffix match every step
}

Env prose_env(std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uniform_int_distribution<int> len(2, 3);
    if (u(rng) < 0.30) return Env{true, len(rng), true};
    return Env{false, 0, true};
}

bool in_set(const Arm& a, Drafter mode, std::initializer_list<int> lens) {
    return a.mode == mode &&
           std::find(lens.begin(), lens.end(), a.draft_len) != lens.end();
}

std::vector<Arm> run(Bandit& b, bool code, int steps, std::mt19937& rng) {
    std::vector<Arm> picks;
    picks.reserve(steps);
    for (int i = 0; i < steps; ++i) {
        const Env e = code ? code_env(rng) : prose_env(rng);
        const Arm a = b.select(e.has_suffix, e.max_suffix_len, e.has_dflash2);
        const auto [acc, ms] = simulate_step(a, code, rng);
        b.update(a, acc, ms);
        picks.push_back(a);
    }
    return picks;
}

int count_tail(const std::vector<Arm>& picks, int tail, Drafter mode,
               std::initializer_list<int> lens) {
    int n = 0;
    for (std::size_t i = picks.size() - tail; i < picks.size(); ++i) {
        if (in_set(picks[i], mode, lens)) ++n;
    }
    return n;
}

int first_target(const std::vector<Arm>& picks, Drafter mode,
                 std::initializer_list<int> lens) {
    for (std::size_t i = 0; i < picks.size(); ++i) {
        if (in_set(picks[i], mode, lens)) return int(i);
    }
    return -1;
}

void converges_on_code() {
    std::mt19937 rng(1234);
    Bandit b;
    auto picks = run(b, /*code=*/true, 30, rng);
    check(in_set(b.best_arm(true, 8, true), Drafter::Suffix, {6, 8}),
          "code: greedy arm is Suffix(6|8) after 30 steps");
    check(count_tail(picks, 10, Drafter::Suffix, {6, 8}) >= 6,
          "code: Suffix(6|8) dominates last 10 steps (converged within 20)");
}

void converges_on_prose() {
    std::mt19937 rng(777);
    Bandit b;
    auto picks = run(b, /*code=*/false, 30, rng);
    check(in_set(b.best_arm(true, 3, true), Drafter::DFlash2, {4, 6}),
          "prose: greedy arm is DFlash2(4|6) after 30 steps");
    int df_any = 0;
    for (std::size_t i = picks.size() - 10; i < picks.size(); ++i) {
        df_any += picks[i].mode == Drafter::DFlash2;
    }
    check(df_any >= 8, "prose: DFlash2 dominates last 10 steps (converged within 20)");
    check(count_tail(picks, 10, Drafter::DFlash2, {4, 6}) >= 5,
          "prose: draft_len 4|6 leads within DFlash2 picks");
}

void adapts_to_regime_shift() {
    std::mt19937 rng(42);
    Bandit b;

    run(b, /*code=*/true, 40, rng);
    check(in_set(b.best_arm(true, 8, true), Drafter::Suffix, {6, 8}),
          "shift: phase 1 settles on Suffix");

    auto prose = run(b, /*code=*/false, 40, rng);
    check(in_set(b.best_arm(true, 3, true), Drafter::DFlash2, {4, 6}),
          "shift: phase 2 moves greedy arm to DFlash2(4|6)");
    check(first_target(prose, Drafter::DFlash2, {4, 6}) <= 10,
          "shift: DFlash2 picked within 10 steps of prose phase");
    int df_any = 0;
    for (std::size_t i = prose.size() - 10; i < prose.size(); ++i) {
        df_any += prose[i].mode == Drafter::DFlash2;
    }
    check(df_any >= 6, "shift: phase 2 tail dominated by DFlash2");

    auto code2 = run(b, /*code=*/true, 40, rng);
    check(in_set(b.best_arm(true, 8, true), Drafter::Suffix, {6, 8}),
          "shift: phase 3 returns greedy arm to Suffix(6|8)");
    check(first_target(code2, Drafter::Suffix, {6, 8}) <= 10,
          "shift: Suffix picked within 10 steps of second code phase");
    check(count_tail(code2, 10, Drafter::Suffix, {6, 8}) >= 6,
          "shift: phase 3 tail dominated by Suffix(6|8)");
}

// Engine wiring contract: speculative_step() passes the observed suffix match
// length as max_suffix_len, so a shallow match must never yield a Suffix arm
// that drafts beyond it.
void respects_match_feasibility() {
    Bandit b;
    std::mt19937 rng(7);
    for (int i = 0; i < 20; ++i) {
        const Arm a = b.select(true, 3, true); // 3-token match on offer
        check(!(a.mode == Drafter::Suffix && a.draft_len > 3),
              "feasibility: never drafts beyond the observed suffix match");
        const auto [acc, ms] = simulate_step(a, true, rng);
        b.update(a, acc, ms);
    }
    // With no match on offer, Suffix arms are infeasible entirely.
    for (int i = 0; i < 10; ++i) {
        const Arm a = b.select(false, 0, true);
        check(a.mode != Drafter::Suffix,
              "feasibility: no Suffix arm without a match");
        b.update(a, 1, 5.0);
    }
}

// Engine wiring contract: update() must tolerate draft lengths between
// tabulated arms (e.g. an avail-clamped or confidence-trimmed draft) by
// snapping to the nearest arm of the same drafter.
void update_snaps_to_nearest_arm() {
    Bandit b;
    b.update({Drafter::DFlash2, 7}, 6, 6.0); // kArms has no len-7 arm
    check(b.mean_reward({Drafter::DFlash2, 6}) > 0.0 &&
          b.mean_reward({Drafter::DFlash2, 8}) == 0.0,
          "update: len-7 play snaps to the nearest DFlash2 arm");
    check(std::abs(b.mean_reward({Drafter::DFlash2, 6}) - 1.0) < 1e-9,
          "update: reward is accepted_tokens / step_ms");
    // A played arm is marked played, so once the cold-sweep of the remaining
    // feasible arms finishes, UCB keeps it in the rotation.
    bool replayed = false;
    for (int i = 0; i < 10; ++i) {
        const Arm a = b.select(false, 0, true);
        if (a == Arm{Drafter::DFlash2, 6}) replayed = true;
        b.update(a, 6, 6.0); // report the arm actually played, like speculative_step
    }
    check(replayed, "update: snapped arm participates in selection");
}

// Engine wiring contract: speculative_step() passes the drafter's
// max_draft_tokens(), so a block_size-8 checkpoint (7 tokens) must never be
// offered the tabulated len-8 arm, and select() must still converge on the
// deepest servable depth.
void respects_dflash2_depth_feasibility() {
    Bandit b;
    std::mt19937 rng(11);
    for (int i = 0; i < 40; ++i) {
        const Arm a = b.select(false, 0, true, /*max_dflash2_len=*/7);
        check(!(a.mode == Drafter::DFlash2 && a.draft_len > 7),
              "depth: never drafts past the drafter max_draft_tokens()");
        const auto [acc, ms] = simulate_step(a, false, rng);
        b.update(a, acc, ms);
    }
    check(!(b.best_arm(false, 0, true, 7).mode == Drafter::DFlash2 &&
            b.best_arm(false, 0, true, 7).draft_len > 7),
          "depth: greedy arm respects the drafter depth");

    // A depth below the shallowest tabulated arm (2) leaves no DFlash2 arm.
    Bandit shallow;
    for (int i = 0; i < 10; ++i) {
        const Arm a = shallow.select(false, 0, true, /*max_dflash2_len=*/1);
        check(a.mode == Drafter::None,
              "depth: no DFlash2 arm fits a 1-token drafter");
        shallow.update(a, 1, 5.0);
    }
}

void falls_back_to_none() {
    Bandit b;
    for (int i = 0; i < 10; ++i) {
        const Arm a = b.select(false, 0, false);
        check(a.mode == Drafter::None && a.draft_len == 0,
              "no drafters: select() returns None arm");
        b.update(a, 1, 5.0);
    }
    b.reset();
    check(b.steps() == 0 && b.mean_reward({Drafter::None, 0}) == 0.0,
          "reset() clears statistics");
}

void latency() {
    Bandit b;
    std::mt19937 rng(9);
    run(b, /*code=*/true, 64, rng); // warm all arms

    constexpr int trials = 200000;
    const auto begin = Clock::now();
    long sink = 0;
    for (int i = 0; i < trials; ++i) {
        const Arm a = b.select(true, 8, true);
        b.update(a, a.draft_len + 1, 8.0);
        sink += a.draft_len;
    }
    const auto end = Clock::now();
    const double ns = std::chrono::duration<double, std::nano>(end - begin).count() / trials;
    std::printf("select+update: %.1f ns/op (%d trials, sink=%ld)\n", ns, trials, sink);
    check(ns < 1000.0, "select()+update() latency below 1 us");
}
} // namespace

int main() {
    converges_on_code();
    converges_on_prose();
    adapts_to_regime_shift();
    respects_match_feasibility();
    update_snaps_to_nearest_arm();
    respects_dflash2_depth_feasibility();
    falls_back_to_none();
    latency();
    std::puts("All bandit spec tests passed.");
}
