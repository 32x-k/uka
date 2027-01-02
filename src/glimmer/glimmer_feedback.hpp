#pragma once

#include <cstdint>

#if defined(__HIP__)
#define UKA_FEEDBACK_HD __host__ __device__
#else
#define UKA_FEEDBACK_HD
#endif

namespace uka::glimmer::gpu::spec {

// Width slots 0..3 correspond to verified row counts 1, 4, 8, 16.
// Both the graph dispatcher and these checks run before another step.
constexpr int stop = 4;
UKA_FEEDBACK_HD constexpr int width(int slot) {
    return slot == 1 ? 3 : slot == 2 ? 7 : slot == 3 ? 15 : 0;
}
UKA_FEEDBACK_HD constexpr int slot(int n) {
    return n == 0 ? 0 : n == 3 ? 1 : n == 7 ? 2 : n == 15 ? 3 : stop;
}

// Only this index is needed by a host submitting a resident step graph.
struct Route {
    int next = 1;
    int error = 0;
};

static_assert(sizeof(Route) == 8);

struct State {
    Route route;
    int fixed = -1;
    int position = 0;
    int anchor = 0;
    int capacity = 0;
    int budget = 0;
    int vocab = 0;
    int emitted = 0;
    int eos = 0;
    int rounds = 0;
    int drafted = 0;
    int accepted = 0;
    int steps[4]{};
    int switches = 0;
    int probes = 0;
    int misses = 0;
    int full = 0;
    int cooldown = 8;
    int remaining = 0;
    int current = 3;
    int start = 0;
    int committed = 0;
    int tokens[16]{};

    UKA_FEEDBACK_HD void fail(int code) {
        route.next = stop;
        route.error = code;
        committed = 0;
    }

    UKA_FEEDBACK_HD void plan() {
        const int room = capacity - position;
        if (route.error || emitted >= budget || eos || room <= 0) {
            route.next = stop;
            return;
        }
        int want = fixed >= 0 ? fixed : current;
        if (fixed < 0 && current == 0 && remaining == 0) {
            want = 3;
            ++probes;
        }
        int s = slot(want);
        if (s >= stop) return fail(1);
        while (s > 0 && width(s) >= room)
            --s;
        route.next = s;
    }

    // Two full width-3 blocks promote a run to 7. Only full width-7
    // blocks promote to 15. After five misses, retain taps during plain
    // steps and back off unsuccessful probes to at most 64 steps.
    UKA_FEEDBACK_HD void observe(int n, int good) {
        if (fixed >= 0) return;
        int w = current;
        if (n == 0) {
            if (remaining > 0) --remaining;
            return;
        }
        if (n == 3) {
            full = good == n ? full + 1 : 0;
            misses = good == 0 ? misses + 1 : 0;
            if (good) cooldown = 8;
            if ((!current && !good) || misses >= 5) {
                if (!current && cooldown < 64) cooldown *= 2;
                misses = 0;
                remaining = cooldown;
                w = 0;
            } else if (full == 2) {
                full = 0;
                w = 7;
            } else {
                w = 3;
            }
        } else if (good < 4)
            w = 3;
        else if (n == 7)
            w = good == 7 ? 15 : 7;
        else
            w = good >= 5 ? 15 : 7;
        if (current != w) ++switches;
        current = w;
    }

    // tokens[0] is the pending anchor. The target verified every row,
    // including the last one, whose prediction may be the next anchor.
    UKA_FEEDBACK_HD void advance(int n, const int32_t* prediction, const int32_t* ends, int nends,
                                 int32_t* out) {
        if (route.error) return;
        if (n < 0 || n > 15 || slot(n) != route.next || route.next >= stop || position < 0 ||
            position >= capacity - n || emitted >= budget || eos || tokens[0] != anchor)
            return fail(2);
        for (int i = 0; i <= n; ++i)
            if (prediction[i] < 0 || prediction[i] >= vocab || tokens[i] < 0 || tokens[i] >= vocab)
                return fail(3);
        int good = 0;
        while (good < n && prediction[good] == tokens[good + 1])
            ++good;
        start = position;
        committed = good + 1;
        ++steps[route.next];
        ++rounds;
        drafted += n;
        accepted += good;
        for (int i = 0; i <= good && emitted < budget && !eos; ++i) {
            int token = tokens[i];
            out[emitted++] = token;
            for (int e = 0; e < nends; ++e)
                eos |= ends[e] == token;
        }
        anchor = prediction[good];
        position += committed;
        observe(n, good);
        plan();
    }
};

} // namespace uka::glimmer::gpu::spec
#undef UKA_FEEDBACK_HD
