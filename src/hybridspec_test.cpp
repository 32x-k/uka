// CPU unit tests for HybridSpec router-boundary adaptive verify: the shared
// word-level marginal path vs the ExpertCostModel oracle, prefix-closure of
// the kept candidate set, cold-expert tail pruning, hot-overlap keep-all,
// the online scale calibrator, positional accept EMAs, and the OFF-path
// contract (valid_rows == T => identical accept walk).
#include "uka/hybridspec.hpp"
#include "spec_rollback.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

namespace {

using uka::ExpertSet;
using uka::HybridSpecController;
using uka::HybridSpecDecideParams;
using uka::kExpertBits;
using uka::kHybridMaxRows;

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
void check(bool ok, const char* what) {
    if (!ok) fail(what);
    std::printf("ok: %s\n", what);
}
bool approx(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

// ids[row] = top-k expert ids for candidate row `row`.
struct Rows {
    std::vector<int32_t> ids;
    int T = 0, k = 0;
    const int32_t* data() const { return ids.data(); }
    void push(std::initializer_list<int> row) {
        for (const int id : row) ids.push_back(id);
        for (int j = int(row.size()); j < k; ++j) ids.push_back(-1);
        ++T;
    }
};
Rows make_rows(int k) { Rows r; r.k = k; return r; }

ExpertSet es(std::initializer_list<int> ids) {
    ExpertSet e;
    for (const int id : ids) e.set(id);
    return e;
}

void marginal_counts_oracle() {
    // The raw-word path the kernel shares must agree exactly with the
    // ExpertSet/ExpertCostModel oracle.
    std::mt19937 rng(123);
    ExpertSet hot_mask;
    {
        std::uniform_int_distribution<int> bit(0, kExpertBits - 1);
        for (int i = 0; i < 200; ++i) hot_mask.set(bit(rng));
    }
    uka::ExpertCostModel cm;
    cm.hot = hot_mask;

    uint64_t uni[uka::kExpertWords] = {};
    ExpertSet uni_oracle;
    std::uniform_int_distribution<int> pick(0, kExpertBits - 1);
    for (int row = 0; row < 64; ++row) {
        int32_t ids[10];
        ExpertSet rowset;
        for (int j = 0; j < 10; ++j) {
            ids[j] = pick(rng);
            rowset.set(ids[j]);
        }
        int nh = -1, nc = -1;
        uka::hs_marginal_counts(ids, 10, uni, hot_mask.w, nh, nc);
        check(nh == cm.new_hot_count(rowset, uni_oracle) &&
              nc == cm.new_cold_count(rowset, uni_oracle),
              "marginal counts match ExpertCostModel oracle");
        uni_oracle.or_inplace(rowset);
        check(std::memcmp(uni, uni_oracle.w, sizeof(uni)) == 0, "running union matches oracle");
    }
}

void prefix_closure() {
    // valid_rows is always a contiguous kept prefix: 1 <= v <= T for any input.
    std::mt19937 rng(42);
    HybridSpecController ctl;
    ExpertSet hot;
    for (int i = 0; i < 256; ++i) hot.set(i);
    ctl.set_hot_mask(hot);
    std::uniform_int_distribution<int> pick(0, kExpertBits - 1);
    for (int trial = 0; trial < 500; ++trial) {
        const int T = 1 + int(rng() % (kHybridMaxRows - 1));
        Rows r = make_rows(10);
        for (int t = 0; t < T; ++t) {
            int32_t ids[10];
            for (int j = 0; j < 10; ++j) ids[j] = pick(rng);
            r.push({ids[0], ids[1], ids[2], ids[3], ids[4],
                    ids[5], ids[6], ids[7], ids[8], ids[9]});
        }
        const int v = ctl.decide(r.data(), T, 10);
        if (v < 1 || v > T) fail("valid_rows outside [1,T]");
    }
    check(true, "valid_rows always in [1,T] (500 random trials)");
    check(ctl.decide(nullptr, 1, 10) == 1, "single row keeps the anchor");
}

void cold_surge_drops_tail() {
    // Rows 0..2 share the same hot experts; rows 3+ each pull 10 brand-new
    // cold experts — the latency jump must prune the tail.
    HybridSpecController ctl; // scale0 = 8
    ExpertSet hot;
    for (int i = 0; i < 64; ++i) hot.set(i);
    ctl.set_hot_mask(hot);
    ctl.observe_accept(3, 4); // seed moderate acceptance so cost dominates
    ctl.observe_accept(3, 4);

    Rows r = make_rows(10);
    for (int t = 0; t < 3; ++t) r.push({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}); // shared hot
    for (int t = 3; t < 9; ++t) {
        const int base = 200 + t * 10;
        r.push({base, base + 1, base + 2, base + 3, base + 4,
                base + 5, base + 6, base + 7, base + 8, base + 9}); // all-new cold
    }
    const int v = ctl.decide(r.data(), r.T, 10);
    check(v >= 1 && v <= 3, "cold-expert surge prunes the candidate tail");
    check(v == 3, "kept prefix stops right before the cold surge");
}

void hot_overlap_keeps_all() {
    // Every row reuses the same hot experts and drafts are confident:
    // marginal cost ~0 past the anchor, so all candidates are kept.
    HybridSpecController ctl;
    ExpertSet hot;
    for (int i = 0; i < 64; ++i) hot.set(i);
    ctl.set_hot_mask(hot);
    for (int i = 0; i < 5; ++i) ctl.observe_accept(12, 12); // high acceptance regime

    Rows r = make_rows(10);
    for (int t = 0; t < 12; ++t) r.push({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    check(ctl.decide(r.data(), r.T, 10) == r.T, "hot overlap keeps every candidate");

    // Even cold ids are kept when every row shares the same footprint:
    // only the anchor pays, and the expected-token gain of free rows wins.
    HybridSpecController ctl2;
    for (int i = 0; i < 5; ++i) ctl2.observe_accept(12, 12);
    Rows r2 = make_rows(10);
    for (int t = 0; t < 12; ++t) r2.push({300, 301, 302, 303, 304, 305, 306, 307, 308, 309});
    check(ctl2.decide(r2.data(), r2.T, 10) == r2.T, "shared cold footprint keeps every candidate");
}

void calibrator_converges() {
    // Feed rounds whose measured all-layer cost is 20x the layer-0 signal:
    // the EMA scale must converge to 20.
    HybridSpecController ctl(8.0);
    ctl.observe_cost(1.0, 20.0);
    check(approx(ctl.scale(), 20.0), "first observation snaps to the ratio");
    for (int i = 0; i < 60; ++i) ctl.observe_cost(2.0, 40.0);
    check(approx(ctl.scale(), 20.0, 1e-3), "scale converges to all-layer/layer-0 ratio");

    // A regime shift re-adapts within the EMA horizon.
    for (int i = 0; i < 200; ++i) ctl.observe_cost(2.0, 8.0);
    check(approx(ctl.scale(), 4.0, 5e-2), "scale re-adapts after regime shift");

    // Degenerate inputs are ignored rather than blowing up the estimate.
    const double s = ctl.scale();
    ctl.observe_cost(0.0, 10.0);
    ctl.observe_cost(1.0, -1.0);
    check(ctl.scale() == s, "degenerate observations ignored");
    check(ctl.scale() > 0.0, "scale stays positive");

    // The calibrated scale flows into decide_params.
    HybridSpecDecideParams p = ctl.decide_params(8, 10);
    check(approx(p.scale, ctl.scale()), "decide_params carries the calibrated scale");
}

void accept_ema_tracks_positions() {
    HybridSpecController ctl;
    check(ctl.accept_prob(3) == 0.5, "unseen position uses the prior");
    ctl.observe_accept(2, 4); // hits at 1,2 — miss at 3 — 4 never reached
    check(ctl.accept_prob(1) > 0.9 && ctl.accept_prob(2) > 0.9,
          "accepted positions near 1");
    check(ctl.accept_prob(3) <= 0.01, "rejected position floors out");
    check(ctl.accept_prob(4) == 0.5, "unreached position keeps the prior");
    ctl.observe_accept(4, 4);
    check(approx(ctl.accept_prob(3), 0.15), "re-accept blends via EMA");
    check(ctl.accept_prob(4) > 0.9, "reached tail position updates");
    check(ctl.rounds() == 2, "round counter");
}

// Replicates the engine's accept-walk bound to pin the OFF contract:
// when valid_rows == T the pruned scan must produce identical output to the
// legacy (unpruned) scan — and with v < K+1 it must stop at the kept prefix.
void off_path_bit_identical() {
    auto legacy_walk = [](const std::vector<int32_t>& toks,
                          const std::vector<int32_t>& preds, int K) {
        std::vector<int32_t> out;
        int n_acc = 0;
        while (n_acc < K && preds[n_acc] == toks[n_acc + 1]) {
            out.push_back(toks[n_acc + 1]);
            ++n_acc;
        }
        out.push_back(preds[n_acc]);
        return out;
    };
    auto pruned_walk = [](const std::vector<int32_t>& toks,
                          const std::vector<int32_t>& preds, int K, int vrows) {
        std::vector<int32_t> out;
        int n_acc = 0;
        while (n_acc < K && n_acc + 1 < vrows && preds[n_acc] == toks[n_acc + 1]) {
            out.push_back(toks[n_acc + 1]);
            ++n_acc;
        }
        out.push_back(preds[n_acc]);
        return out;
    };

    // all-accept, mid-reject, first-reject under vrows == K+1 (pruning OFF):
    const std::vector<int32_t> toks{100, 11, 22, 33, 44, 55};
    const int K = 5;
    for (const auto& preds : {std::vector<int32_t>{11, 22, 33, 44, 55, 66}, // all accept
                              std::vector<int32_t>{11, 22, 99, 77, 44, 66}, // reject at row 2
                              std::vector<int32_t>{42, 22, 33, 44, 55, 66}}){ // reject row 0
        const int v = int(preds.size());
        check(legacy_walk(toks, preds, K) == pruned_walk(toks, preds, K, v),
              "OFF: vrows == K+1 keeps the legacy accept walk");
    }

    // Pruned to v=3: drafts at rows 1,2 eligible; bonus = preds[n_acc] only,
    // never a dropped-row comparison (preds is never indexed past vrows-1).
    const std::vector<int32_t> preds3{11, 22, 33}; // would "accept" 33 then stop
    const auto out = pruned_walk(toks, preds3, K, 3);
    check(out.size() == 3 && out[0] == 11 && out[1] == 22 && out[2] == 33,
          "pruned walk emits kept drafts + terminal bonus");
    const auto out2 = pruned_walk(toks, std::vector<int32_t>{11, 42, 55}, K, 3);
    check(out2.size() == 2 && out2[1] == 42, "bonus comes from the last verified row");
}

void rollback_replays_only_committed_tokens() {
    const int32_t snapshot[] = {7, 9};
    const int32_t verified[] = {100, 11, 22, 33};
    const int32_t expected[][2] = {{7, 9}, {9, 100}, {100, 11},
                                  {11, 22}, {22, 33}};
    for (int kept = 0; kept <= 4; ++kept) {
        int32_t history[] = {22, 33};  // tentative state after full verify
        uka::engine_detail::restore_ple_token_history(history, snapshot, verified, kept);
        check(history[0] == expected[kept][0] && history[1] == expected[kept][1],
              "rollback restores PLE history for exactly the committed prefix");
    }
}

void params_snapshot_consistent() {
    HybridSpecController ctl;
    ExpertSet hot = es({1, 2, 3, 400});
    ctl.set_hot_mask(hot);
    HybridSpecDecideParams p = ctl.decide_params(9, 10);
    check(p.T == 9 && p.k_used == 10, "params carry T and k_used");
    check(std::memcmp(p.hot, hot.w, sizeof(p.hot)) == 0, "params carry the hot mask");
    check(p.hot_ms == ctl.cost.hot_ms() && p.cold_ms == ctl.cost.cold_ms(),
          "params carry derived per-expert costs");
    // decide() must equal calling the shared row function directly.
    Rows r = make_rows(10);
    for (int t = 0; t < 6; ++t) r.push({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    float l0a = -1, l0b = -1;
    const int va = ctl.decide(r.data(), r.T, 10, &l0a);
    const int vb = uka::hybridspec_decide_rows(r.data(), ctl.decide_params(r.T, 10), &l0b);
    check(va == vb && l0a == l0b, "controller decide == shared device-path function");
}

void scale_shifts_decision() {
    // Same router output, wildly different calibrated scales: the decision
    // must move from keep-all to prune as the calibrated cost grows.
    ExpertSet hot; // nothing hot -> all cold
    Rows r = make_rows(10);
    for (int t = 0; t < 8; ++t) {
        const int base = t * 10;
        r.push({base, base + 1, base + 2, base + 3, base + 4,
                base + 5, base + 6, base + 7, base + 8, base + 9});
    }
    HybridSpecController cheap(0.5);
    cheap.set_hot_mask(hot);
    for (int i = 0; i < 5; ++i) cheap.observe_accept(8, 8);
    const int v_cheap = cheap.decide(r.data(), r.T, 10);

    HybridSpecController pricey(64.0);
    pricey.set_hot_mask(hot);
    for (int i = 0; i < 5; ++i) pricey.observe_accept(8, 8);
    const int v_pricey = pricey.decide(r.data(), r.T, 10);

    check(v_pricey < v_cheap, "higher calibrated scale prunes harder");
    check(v_pricey >= 1, "still keeps at least the anchor");
}

} // namespace

int main() {
    marginal_counts_oracle();
    prefix_closure();
    cold_surge_drops_tail();
    hot_overlap_keeps_all();
    calibrator_converges();
    accept_ema_tracks_positions();
    off_path_bit_identical();
    rollback_replays_only_committed_tokens();
    params_snapshot_consistent();
    scale_shifts_decision();
    std::puts("All hybridspec tests passed.");
}
