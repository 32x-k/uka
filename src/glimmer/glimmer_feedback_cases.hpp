#pragma once
#include "glimmer_feedback.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace uka::glimmer::gpu::feedback_test {
using namespace spec;
// A forced mismatch at each possible prefix length supplies a
// deterministic oracle, independent of the target and draft adapters.
struct Case {
    State input, output;
    int target[16]{};
    int score = 0;
    int n = 0;
    int end = -1;
    int tokens[16]{};
    int expected = 0;
};
#ifdef __HIP__
__host__ __device__
#endif
inline void run(Case& c) {
    c.output = c.input;
    c.output.advance(c.n, c.target, &c.end, 1, c.tokens);
}
inline void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline Case make_case(int n, int pos, int good, int left, int stop_at, bool prior) {
    Case c{};
    c.n = n;
    c.score = good;
    c.end = stop_at < 0 ? -1 : 10 + stop_at;
    State& s = c.input;
    s.current = n;
    s.anchor = 10;
    s.position = pos;
    s.capacity = pos + 24;
    s.vocab = 100;
    s.budget = left;
    s.remaining = n ? 0 : 3;
    s.full = n == 3 && prior && good == 3;
    s.misses = (n == 3 && prior && !good) ? 4 : 0;
    s.plan();
    check(s.route.next == slot(n), "initial dispatch");
    for (int j = 0; j <= n; j++) {
        s.tokens[j] = 10 + j;
        c.target[j] = j < good ? 11 + j : 90;
    }
    if (n == 15) {
        c.expected = good >= 5 ? 15 : (good == 4 ? 7 : 3);
    } else if (n == 7) {
        c.expected = good == 7 ? 15 : (good >= 4 ? 7 : 3);
    } else if (n == 3) {
        c.expected = prior && !good ? 0 : (prior && good == 3 ? 7 : 3);
    }
    std::fill_n(c.tokens, 16, -1);
    return c;
}
inline std::vector<Case> cases() {
    std::vector<Case> all;
    for (int n : {0, 3, 7, 15})
        for (int pos : {2051, 73438})
            for (int good = 0; good <= n; ++good)
                for (int left : {1, 2, 3, 7, 15, 16, 17})
                    for (int stop_at : {-1, 0, 1, 3, 5, 15})
                        for (bool prior : {false, true})
                            all.push_back(make_case(n, pos, good, left, stop_at, prior));
    return all;
}
inline void verify(const std::vector<Case>& all) {
    for (const auto& c : all) {
        const State& a = c.input;
        const State& z = c.output;
        int stop_at = c.end >= 0 ? c.end - 10 : 99;
        int count = std::min({a.budget, c.score + 1, stop_at + 1});
        bool eos = stop_at < count;
        check(z.position == a.position + c.score + 1 && z.start == a.position &&
                  z.committed == c.score + 1,
              "commit");
        check(z.rounds == 1 && z.steps[slot(c.n)] == 1 && z.drafted == c.n && z.accepted == c.score,
              "counters");
        check(!z.route.error && z.eos == eos && z.emitted == count && z.anchor == 90, "anchor");
        check(z.current == c.expected, "next width");
        const int room = a.capacity - a.position - c.score - 1;
        const int want = eos || count == a.budget        ? stop
                         : room > 15 && c.expected == 15 ? 3
                         : room > 7 && c.expected >= 7   ? 2
                         : room > 3 && c.expected >= 3   ? 1
                                                         : 0;
        check(z.route.next == want, "next graph");
        for (int i = 0; i < 16; i++)
            check(c.tokens[i] == (i < count ? 10 + i : -1), "emitted ids");
    }
}
// Check that a single corrupt output is detected by the same gate.
inline void negative(std::vector<Case>& all) {
    all.back().tokens[0] ^= 1;
    bool failed = false;
    try {
        verify(all);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed, "corrupt output accepted");
}
// Cover capacity boundaries separately and drive a full/miss/probe
// sequence through the real state machine, including its recovery.
inline void multi() {
    for (int free = 0; free <= 17; free++)
        for (int n : {0, 3, 7, 15}) {
            State x;
            x.position = 256;
            x.capacity = 256 + free;
            x.budget = 100;
            x.fixed = n;
            x.plan();
            int expect = free > 15 && n == 15 ? 15
                         : free > 7 && n >= 7 ? 7
                         : free > 3 && n >= 3 ? 3
                                              : 0;
            check(x.route.next == (free ? slot(expect) : stop), "room");
        }
    State x;
    x.position = 16;
    x.capacity = 8192;
    x.vocab = 48;
    x.budget = 2048;
    x.plan();
    int32_t buf[2048] = {}, t[16] = {};
    auto step = [&](int n, int good) {
        check(width(x.route.next) == n, "trace");
        for (int j = 0; j < n + 1; j++)
            t[j] = int(j >= good && j < n);
        x.tokens[0] = x.anchor;
        x.advance(n, t, nullptr, 0, buf);
        check(!x.route.error, "error");
    };
    step(3, 3);
    step(3, 3);
    step(7, 7);
    step(15, 15);
    step(15, 4);
    step(7, 2);
    for (int i = 0; i < 5; i++)
        step(3, 0);
    for (int p : {8, 16, 32, 64, 64}) {
        for (int i = 0; i < p; i++)
            step(0, 0);
        step(3, p == 64 && x.probes == 5 ? 2 : 0);
    }
    check(x.current == 3 && x.cooldown == 8 && x.probes == 5, "recovery");
    for (int err = 0; err < 5; err++) {
        auto y = x;
        y.tokens[0] = y.anchor;
        if (err == 0) y.tokens[0] = 3;
        if (err == 1) y.tokens[3] = -1;
        if (err == 2) t[3] = 48;
        if (err == 3) y.position = y.capacity - 1;
        if (err == 4) y.route.next = stop;
        y.advance(3, t, nullptr, 0, buf);
        check(y.route.error && y.route.next == stop && !y.committed && x.emitted == y.emitted,
              "must fail");
        t[3] = 0;
    }
}
} // namespace uka::glimmer::gpu::feedback_test
