// CPU unit tests for expert-aware speculation: 512-bit ExpertSet, hot/cold
// marginal union cost, temporal routing-overlap tracker, and the
// DForkTreeBuilder expert-penalty integration (incl. OFF-bit-compat).
#include "uka/dforktree.hpp"
#include "uka/expert_aware_spec.hpp"
#include "uka/tree_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace {

using uka::DForkCands;
using uka::DForkTreeBuilder;
using uka::DForkTreeParams;
using uka::ExpertCostModel;
using uka::ExpertSet;
using uka::TemporalRoutingTracker;
using uka::TreeSpec;

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
void check(bool ok, const char* what) {
    if (!ok) fail(what);
    std::printf("ok: %s\n", what);
}
bool approx(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}

ExpertSet es(std::initializer_list<int> ids) {
    ExpertSet e;
    for (const int id : ids) e.set(id);
    return e;
}

DForkCands cl(std::initializer_list<std::pair<int32_t, float>> l) {
    DForkCands c;
    for (const auto& e : l) {
        c.toks[c.n] = e.first;
        c.probs[c.n] = e.second;
        ++c.n;
    }
    return c;
}

void expert_set_basics() {
    ExpertSet e;
    check(e.popcount() == 0 && !e.any(), "empty set");
    e.set(0); e.set(300); e.set(511);
    check(e.popcount() == 3 && e.any(), "set bits at extremes");
    check(e.test(0) && e.test(300) && e.test(511) && !e.test(1), "test bits");
    e.set(-1); e.set(512); e.set(4096);
    check(e.popcount() == 3, "out-of-range ids ignored");

    const ExpertSet a = es({1, 2, 3});
    const ExpertSet b = es({2, 3, 4});
    check(a.popcount_and(b) == 2, "intersection count");
    check(a.popcount_andnot(b) == 1, "difference count");
    check(b.popcount_andnot(a) == 1, "difference count symmetric");
    ExpertSet u = a;
    u.or_inplace(b);
    check(u.popcount() == 4 && u.test(4), "union");
    check(a != b && u != a && a == es({1, 2, 3}), "equality");
    u.clear();
    check(u.popcount() == 0 && !u.any(), "clear");
}

void marginal_union_cost() {
    ExpertCostModel cm;
    cm.w_hot = 1.0f;
    cm.w_cold = 4.0f;
    for (int i = 0; i < 10; ++i) cm.hot.set(i); // ids 0..9 hot

    const ExpertSet cand = es({0, 1, 2, 100, 101});
    const ExpertSet empty;
    check(cm.new_hot_count(cand, empty) == 3 && cm.new_cold_count(cand, empty) == 2,
          "hot/cold split vs empty union");
    check(approx(cm.marginal_cost(cand, empty), 3 * 1.0 + 2 * 4.0),
          "marginal vs empty union");
    const ExpertSet uni = es({0, 100});
    check(cm.new_hot_count(cand, uni) == 2 && cm.new_cold_count(cand, uni) == 1,
          "hot/cold split vs partial union");
    check(approx(cm.marginal_cost(cand, uni), 2 * 1.0 + 1 * 4.0),
          "marginal vs partial union");
    check(approx(cm.marginal_cost(cand, cand), 0.0), "full coverage is free");
    // Cold-dominated footprints cost more than hot ones of the same size.
    check(cm.marginal_cost(es({200, 201, 202}), empty) >
          cm.marginal_cost(es({0, 1, 2}), empty), "cold footprint pricier than hot");
}

void tracker_window_union() {
    TemporalRoutingTracker tr;
    check(tr.empty() && tr.recent_union().popcount() == 0, "tracker starts empty");
    tr.commit(es({1, 2}));
    tr.commit(es({2, 3}));
    check(tr.size() == 2, "window size");
    check(tr.recent_union() == es({1, 2, 3}), "recent union");
    check(tr.uncovered_count(es({3, 4})) == 1, "uncovered count");
    check(tr.uncovered_count(es({1, 2, 3})) == 0, "covered count");

    // Fill past kWindow: the first footprint's unique bit must age out.
    TemporalRoutingTracker tr2;
    tr2.commit(es({7})); // unique to the first commit
    for (int i = 0; i < TemporalRoutingTracker::kWindow; ++i) tr2.commit(es({100 + i}));
    check(tr2.size() == TemporalRoutingTracker::kWindow, "window saturates");
    check(!tr2.recent_union().test(7), "oldest footprint evicted");
    check(tr2.recent_union().test(100) && tr2.recent_union().test(131),
          "window holds last kWindow footprints");
}

void tracker_lag_overlap() {
    // Disjoint alternating footprints: lag-1 pairs never overlap, lag-2 always.
    TemporalRoutingTracker tr;
    const ExpertSet A = es({1, 2, 3}), B = es({4, 5, 6});
    for (int i = 0; i < 6; ++i) tr.commit(i % 2 == 0 ? A : B);
    check(tr.adjacent_overlap() == 0.0, "disjoint neighbors have zero overlap");
    check(approx(tr.lag_overlap(2), 1.0), "lag-2 identical footprints");
    check(tr.lag_overlap(9) == 0.0, "out-of-range lag is zero");

    // Half-overlapping neighbors: |A∩B| / min(|A|,|B|) = 2/4 = 0.5.
    TemporalRoutingTracker tr2;
    tr2.commit(es({1, 2, 3, 4}));
    tr2.commit(es({3, 4, 5, 6}));
    check(approx(tr2.adjacent_overlap(), 0.5), "overlap coefficient = |cap|/min");
}

void tracker_step_cost() {
    TemporalRoutingTracker tr; // decay = 0.9
    ExpertSet hot;
    for (int i = 0; i < 256; ++i) hot.set(i);
    tr.set_hot_mask(hot);
    ExpertCostModel cm;
    cm.w_hot = 1.0f;
    cm.w_cold = 4.0f;
    cm.hot = hot;

    check(tr.mean_new_per_token() == 0.0 && tr.new_hot_fraction() == 0.0,
          "no data => zero estimates");
    tr.commit(es({0, 1, 2, 3}));       // 4 new, all hot
    check(approx(tr.mean_new_per_token(), 4.0), "first token: all new");
    check(approx(tr.new_hot_fraction(), 1.0), "all-hot new experts");
    tr.commit(es({3, 4, 5, 6}));       // 3 new ({4,5,6}), all hot
    check(approx(tr.mean_new_per_token(), 0.9 * 4.0 + 0.1 * 3.0), "EMA of new experts");
    tr.commit(es({300}));              // 1 new, cold
    check(approx(tr.mean_new_per_token(), 0.9 * 3.9 + 0.1 * 1.0), "EMA keeps tracking");
    check(approx(tr.new_hot_fraction(), 0.9), "hot fraction decays on cold add");
    // cost(n) = n * mean_new * (fh*w_hot + (1-fh)*w_cold)
    const double want = 4 * (0.9 * 3.9 + 0.1 * 1.0) * (0.9 * 1.0 + 0.1 * 4.0);
    check(approx(tr.estimate_step_cost(cm, 4), want), "estimate_step_cost formula");
    check(tr.estimate_step_cost(cm, 0) == 0.0, "zero tokens cost zero");
}

bool same_tree(const TreeSpec& a, const TreeSpec& b) {
    if (a.n_nodes != b.n_nodes || a.max_depth != b.max_depth ||
        a.base_pos != b.base_pos || a.valid_mask != b.valid_mask ||
        a.leaf_mask != b.leaf_mask || a.spine_mask != b.spine_mask) return false;
    for (int i = 0; i < a.n_nodes; ++i) {
        if (a.tokens[i] != b.tokens[i] || a.parent[i] != b.parent[i] ||
            a.depth[i] != b.depth[i] || a.score[i] != b.score[i] ||
            a.ancestor_mask[i] != b.ancestor_mask[i] ||
            a.position_ids[i] != b.position_ids[i] ||
            a.path_indices[i] != b.path_indices[i]) return false;
        for (int j = 0; j < uka::kTreeConvTaps; ++j)
            if (a.conv_src[i][j] != b.conv_src[i][j]) return false;
    }
    return true;
}

void dforktree_off_compat() {
    std::vector<DForkCands> cs{
        cl({{22, 0.5f}, {99, 0.3f}, {77, 0.15f}}),
        cl({{33, 0.4f}, {44, 0.25f}, {55, 0.15f}, {66, 0.1f}}),
        cl({{33, 0.3f}, {44, 0.3f}, {55, 0.2f}, {66, 0.1f}}),
    };
    TreeSpec ref;
    DForkTreeBuilder().build(11, 10, cs.data(), 3, ref);

    {   // Explicitly-off lambda must not change anything.
        DForkTreeParams p;
        p.lambda_expert = 0.0f;
        DForkTreeBuilder b(p);
        b.expert_base_union() = es({1, 2, 3}); // seed must be inert while off
        TreeSpec t;
        b.build(11, 10, cs.data(), 3, t);
        check(same_tree(ref, t), "lambda_expert=0 is bit-identical");
    }
    {   // lambda>0 but no expert data anywhere => still identical.
        DForkTreeParams p;
        p.lambda_expert = 2.0f;
        DForkTreeBuilder b(p);
        b.expert_cost().w_cold = 8.0f;
        b.expert_base_union() = es({1, 2, 3});
        TreeSpec t;
        b.build(11, 10, cs.data(), 3, t);
        check(same_tree(ref, t), "lambda>0 with no footprints is bit-identical");
    }
}

void dforktree_penalty_oracle() {
    // Two candidates at position 0: cheap (fully covered by the base union)
    // and pricey (disjoint cold experts). One child position below each.
    DForkTreeParams p;
    p.lambda_expert = 1.0f;
    DForkTreeBuilder b(p);
    b.expert_cost().w_hot = 1.0f;
    b.expert_cost().w_cold = 4.0f;
    b.expert_cost().hot.clear();            // everything is cold
    b.expert_base_union() = es({1, 2, 3});  // "already resident"

    ExpertSet pos0[uka::kMaxBranch];
    pos0[0] = es({1, 2, 3});       // covered => marginal 0
    pos0[1] = es({10, 11, 12, 13, 14}); // 5 new cold => marginal 20
    ExpertSet pos1[uka::kMaxBranch];
    pos1[0] = es({20});            // 1 new cold => marginal 4
    pos1[1] = pos0[1];             // reuses parent's footprint contextually

    DForkCands c0 = cl({{50, 0.45f}, {51, 0.5f}});
    c0.experts = pos0;
    DForkCands c1 = cl({{60, 0.6f}, {61, 0.35f}});
    c1.experts = pos1;
    const DForkCands cs[2] = {c0, c1};
    TreeSpec t;
    check(b.build(11, 10, cs, 2, t) > 1, "expert build");
    check(uka::tree_spec_validate(t), "expert tree validates");

    // Independently recompute every generated node's score:
    //   depth-1: log q - 1.0 * marg(E_cand, base)
    //   depth-2: parent.score + log q' - 1.0 * marg(E_cand, base ∪ E_parent)
    // (PMI table is empty => q' = q).
    const auto& pool = b.nodes();
    for (size_t i = 1; i < pool.size(); ++i) {
        const auto& nd = pool[i];
        const DForkCands& cl_d = cs[nd.depth - 1];
        const ExpertSet* es_d = cl_d.experts;
        double q = 0.0;
        const ExpertSet* e = nullptr;
        for (int32_t j = 0; j < cl_d.n; ++j)
            if (cl_d.toks[j] == nd.token) { q = cl_d.probs[j]; e = &es_d[j]; }
        check(q > 0.0 && e, "pool token has footprint");
        ExpertSet uni;
        for (int32_t v = nd.parent; v > 0; v = pool[v].parent)
            for (int32_t j = 0; j < cs[pool[v].depth - 1].n; ++j)
                if (cs[pool[v].depth - 1].toks[j] == pool[v].token)
                    uni.or_inplace(cs[pool[v].depth - 1].experts[j]);
        uni.or_inplace(b.expert_base_union());
        const double marg = b.expert_cost().marginal_cost(*e, uni);
        check(approx(nd.ea_cost, marg), "node marginal cost vs oracle");
        const double want = pool[nd.parent].score + std::log(q) - marg;
        check(approx(nd.score, want, 1e-6), "node score vs oracle");
    }
}

void dforktree_pruning() {
    // Under the node budget, a slightly-more-probable cold branch must lose
    // to a marginally-cheaper fully-covered branch once lambda is high.
    ExpertSet pos0[uka::kMaxBranch];
    pos0[0] = es({});                      // free
    pos0[1] = es({400, 401, 402, 403, 404, 405, 406, 407, 408, 409}); // 10 new cold
    ExpertSet pos1[uka::kMaxBranch];
    pos1[0] = es({});
    pos1[1] = pos0[1];

    DForkCands c0 = cl({{50, 0.40f}, {51, 0.45f}}); // 51 slightly better
    c0.experts = pos0;
    DForkCands c1 = cl({{60, 0.9f}});
    c1.experts = pos1;
    const DForkCands cs[2] = {c0, c1};

    DForkTreeParams p;
    p.max_nodes = 2; // root + 2 draft nodes total
    DForkTreeBuilder off(p);
    TreeSpec t_off;
    check(off.build(11, 10, cs, 2, t_off) == 3, "off budget");
    // OFF: prob ranking wins -> the 0.45 fork plus its child.
    check(t_off.tokens[1] == 51, "off selects higher-prob fork");

    DForkTreeParams p2 = p;
    p2.lambda_expert = 0.5f; // lambda*w_cold*10 = 20 nats >> log-gap
    DForkTreeBuilder on(p2);
    on.expert_cost().w_cold = 4.0f;
    TreeSpec t_on;
    check(on.build(11, 10, cs, 2, t_on) == 3, "on budget");
    check(uka::tree_spec_validate(t_on), "pruned tree validates");
    check(t_on.tokens[1] == 50, "expert penalty flips the fork choice");
    check(t_on.tokens[2] == 60 && t_on.parent[2] == 1, "cheap branch kept whole");

    // The pruned (cold) node still lives in the pool with its penalty charged.
    bool found = false;
    for (const auto& nd : on.nodes())
        if (nd.token == 51 && nd.depth == 1) {
            found = true;
            check(approx(nd.ea_cost, 10 * 4.0), "cold fork charged 10 cold experts");
        }
    check(found, "cold fork present in pool");
}

void dforktree_base_union_and_dedup() {
    // Footprint fully covered by the base union: zero marginal.
    DForkTreeParams p;
    p.lambda_expert = 1.0f;
    DForkTreeBuilder b(p);
    b.expert_base_union() = es({1, 2, 3, 4, 5});
    ExpertSet pos0[uka::kMaxBranch];
    pos0[0] = es({1, 2, 3});
    DForkCands c0 = cl({{50, 0.9f}});
    c0.experts = pos0;
    TreeSpec t;
    check(b.build(11, 10, &c0, 1, t) == 2, "covered build");
    for (const auto& nd : b.nodes())
        if (nd.depth == 1) check(nd.ea_cost == 0.0f, "base-covered fork is free");
}

} // namespace

int main() {
    expert_set_basics();
    marginal_union_cost();
    tracker_window_union();
    tracker_lag_overlap();
    tracker_step_cost();
    dforktree_off_compat();
    dforktree_penalty_oracle();
    dforktree_pruning();
    dforktree_base_union_and_dedup();
    std::puts("All expert-aware speculation tests passed.");
}
