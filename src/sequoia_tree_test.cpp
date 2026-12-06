// CPU unit tests for the Sequoia-style asymmetric tree DP. The oracle is an
// exhaustive (non-memoized) enumeration over child-subtree allocations.
#include "uka/dforktree.hpp"
#include "uka/sequoia_tree.hpp"
#include "uka/tree_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

namespace {

using uka::DForkCands;
using uka::DForkTreeBuilder;
using uka::SequoiaTreeBuilder;
using uka::SequoiaTreeParams;
using uka::TreeSpec;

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

DForkCands cl(std::initializer_list<std::pair<int32_t, float>> l) {
    DForkCands c;
    for (const auto& e : l) {
        c.toks[c.n] = e.first;
        c.probs[c.n] = e.second;
        ++c.n;
    }
    return c;
}

SequoiaTreeBuilder builder_for_budget(int total_nodes) {
    SequoiaTreeParams p;
    p.max_nodes = total_nodes - 1; // total_nodes includes the root
    return SequoiaTreeBuilder(p);
}

int root_children(const TreeSpec& t) {
    int n = 0;
    for (int i = 1; i < t.n_nodes; ++i)
        if (t.parent[i] == 0) ++n;
    return n;
}

void env_switch_is_strict() {
    unsetenv("UKA_TREE_SEQUOIA");
    check(!uka::sequoia_tree_requested(), "unset UKA_TREE_SEQUOIA is off");
    setenv("UKA_TREE_SEQUOIA", "0", 1);
    check(!uka::sequoia_tree_requested(), "UKA_TREE_SEQUOIA=0 is off");
    setenv("UKA_TREE_SEQUOIA", "yes", 1);
    check(!uka::sequoia_tree_requested(), "non-1 UKA_TREE_SEQUOIA is off");
    setenv("UKA_TREE_SEQUOIA", "1", 1);
    check(uka::sequoia_tree_requested(), "UKA_TREE_SEQUOIA=1 is on");
    unsetenv("UKA_TREE_SEQUOIA");
}

void high_confidence_prefers_depth() {
    std::vector<DForkCands> cs{
        cl({{10, 0.92f}, {20, 0.03f}}),
        cl({{11, 0.90f}, {21, 0.03f}}),
        cl({{12, 0.88f}, {22, 0.03f}}),
    };
    TreeSpec t;
    double expected = 0.0;
    auto b = builder_for_budget(4);
    check(b.build(99, 20, cs.data(), 3, t, &expected) == 4, "high-confidence node count");
    check(uka::tree_spec_validate(t), "high-confidence tree validates");
    check(t.max_depth == 3, "high-confidence DP chooses depth");
    for (int i = 0; i < 4; ++i)
        check(t.parent[i] == i - 1 && t.depth[i] == i, "high-confidence chain shape");
    check(approx(expected, 0.92 + 0.92 * 0.90 + 0.92 * 0.90 * 0.88, 1e-5),
          "high-confidence expected length");
}

void low_confidence_prefers_width() {
    std::vector<DForkCands> cs{
        cl({{10, 0.40f}, {20, 0.39f}, {30, 0.01f}}),
        cl({{11, 0.35f}, {21, 0.34f}}),
        cl({{12, 0.30f}}),
    };
    TreeSpec t;
    auto b = builder_for_budget(4);
    check(b.build(99, 20, cs.data(), 3, t) == 4, "low-confidence node count");
    check(uka::tree_spec_validate(t), "low-confidence tree validates");
    check(t.max_depth == 2 && root_children(t) == 2,
          "low-confidence DP chooses branching");
    check(t.depth[1] == 1 && t.depth[2] == 1 &&
          t.position_ids[1] == 21 && t.position_ids[2] == 21 &&
          t.position_ids[3] == 22, "RoPE position follows depth, including siblings");

    TreeSpec bad = t;
    bad.parent[3] = 3;
    check(!uka::tree_spec_validate(bad), "reject a cyclic parent");
    bad = t;
    bad.ancestor_mask[1] |= 1u << 2;
    check(!uka::tree_spec_validate(bad), "reject a sibling in the attention mask");
    bad = t;
    bad.position_ids[2] = t.base_pos + 2;
    check(!uka::tree_spec_validate(bad), "reject RoPE positions based on node index");
    bad = t;
    bad.path_indices[1] = bad.path_indices[0];
    check(!uka::tree_spec_validate(bad), "reject a repeated node in the commit traversal");
}

using Row = std::vector<std::pair<int32_t, double>>;
using Rows = std::vector<Row>;

// Exhaustive allocation enumeration (no memoization and no reuse of the DP's
// indexing/storage logic). brute_node returns V: reach mass of this node times
// the best normalized subtree sum beneath it.
double brute_node(const Rows& rows, int depth, int cand, int budget) {
    const double p = rows[size_t(depth) - 1][size_t(cand)].second;
    if (budget <= 1 || depth >= int(rows.size())) return p;
    const Row& children = rows[size_t(depth)]; // depth+1 candidates
    const int cm = int(children.size());
    double best_child_sum = 0.0;

    const auto enumerate = [&](auto&& self, int i, int remaining, double acc) -> void {
        if (i == cm) {
            best_child_sum = std::max(best_child_sum, acc);
            return;
        }
        for (int x = 0; x <= remaining; ++x) {
            const double add = x == 0 ? 0.0 : brute_node(rows, depth + 1, i, x);
            self(self, i + 1, remaining - x, acc + add);
        }
    };
    enumerate(enumerate, 0, budget - 1, 0.0);
    return p * (1.0 + best_child_sum);
}

double brute_root(const Rows& rows, int budget) {
    if (budget <= 0 || rows.empty() || rows[0].empty()) return 0.0;
    const int cm = int(rows[0].size());
    double best = 0.0;
    const auto enumerate = [&](auto&& self, int i, int remaining, double acc) -> void {
        if (i == cm) {
            best = std::max(best, acc);
            return;
        }
        for (int x = 0; x <= remaining; ++x) {
            const double add = x == 0 ? 0.0 : brute_node(rows, 1, i, x);
            self(self, i + 1, remaining - x, acc + add);
        }
    };
    enumerate(enumerate, 0, budget, 0.0);
    return best;
}

double tree_expected(const TreeSpec& t, const std::vector<DForkCands>& cs) {
    double expected = 0.0;
    double reach[uka::kMaxTreeNodes] = {1.0};
    for (int node = 1; node < t.n_nodes; ++node) {
        const DForkCands& row = cs[size_t(t.depth[node]) - 1];
        double p = 0.0;
        for (int j = 0; j < row.n; ++j) {
            if (row.toks[j] == t.tokens[node]) {
                p = std::max(p, double(row.probs[j]));
            }
        }
        reach[node] = reach[t.parent[node]] * p;
        expected += reach[node];
    }
    return expected;
}

Rows oracle_rows(const std::vector<DForkCands>& cs) {
    Rows rows;
    for (const DForkCands& c : cs) {
        Row row;
        for (int j = 0; j < c.n; ++j) row.push_back({c.toks[j], c.probs[j]});
        std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        Row uniq;
        for (const auto& e : row) {
            bool seen = false;
            for (const auto& u : uniq) seen = seen || u.first == e.first;
            if (!seen) uniq.push_back(e);
        }
        rows.push_back(uniq);
    }
    return rows;
}

void exact_dp_matches_exhaustive_oracle() {
    std::vector<DForkCands> cs{
        cl({{10, 0.45f}, {20, 0.35f}}),
        cl({{11, 0.55f}, {21, 0.25f}}),
        cl({{12, 0.50f}, {22, 0.30f}}),
    };
    TreeSpec t;
    double expected = 0.0;
    auto b = builder_for_budget(5); // four draft nodes, depth/width asymmetry possible
    check(b.build(99, 20, cs.data(), 3, t, &expected) > 1, "oracle build");
    check(uka::tree_spec_validate(t), "oracle tree validates");
    const double want = brute_root(oracle_rows(cs), 4);
    check(approx(expected, want, 1e-5), "DP objective matches exhaustive oracle");
    check(approx(tree_expected(t, cs), want, 1e-5),
          "reconstructed tree reaches oracle objective");
}

void randomized_exact_dp_matches_oracle() {
    uint64_t state = 0x9e3779b97f4a7c15ull;
    const auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<DForkCands> cs;
        for (int pos = 0; pos < 3; ++pos) {
            DForkCands c;
            c.n = 2;
            const double a = 0.05 + double(next() % 800) / 1000.0; // 0.05..0.849
            const double b = 0.01 + double(next() % 700) / 1000.0; // 0.01..0.709
            c.toks[0] = 1000 + trial * 32 + pos * 4;
            c.toks[1] = 1000 + trial * 32 + pos * 4 + 1;
            c.probs[0] = float(std::min(a, 0.90 - b));
            c.probs[1] = float(b);
            if ((next() & 1u) && c.probs[0] < c.probs[1]) {
                std::swap(c.probs[0], c.probs[1]);
                std::swap(c.toks[0], c.toks[1]);
            }
            cs.push_back(c);
        }
        TreeSpec t;
        double expected = 0.0;
        auto bld = builder_for_budget(5);
        check(bld.build(99, 20, cs.data(), 3, t, &expected) > 1,
              "randomized oracle build");
        check(uka::tree_spec_validate(t), "randomized oracle tree validates");
        const double want = brute_root(oracle_rows(cs), 4);
        if (!approx(expected, want, 1e-5) || !approx(tree_expected(t, cs), want, 1e-5))
            fail("randomized DP objective mismatch");
    }
    check(true, "randomized DP objectives match exhaustive oracle");
}

void budgets_are_strict_and_prefix_closed() {
    std::vector<DForkCands> cs;
    for (int pos = 0; pos < 7; ++pos) {
        cs.push_back(cl({{100 + pos, 0.42f}, {200 + pos, 0.28f},
                         {300 + pos, 0.16f}, {400 + pos, 0.07f}}));
    }
    for (const int total_nodes : {2, 4, 6, 8}) {
        TreeSpec t;
        auto b = builder_for_budget(total_nodes);
        const int positions = total_nodes - 1;
        check(b.build(99, 20, cs.data(), positions, t) <= total_nodes,
              "strict total-node budget");
        check(uka::tree_spec_validate(t), "prefix-closed tree validates");
        check(t.n_nodes <= total_nodes, "budget invariant");
        for (int i = 1; i < t.n_nodes; ++i)
            check(t.parent[i] >= 0 && t.parent[i] < i &&
                  (t.ancestor_mask[i] & (1u << t.parent[i])),
                  "parent closure");
    }
}

void duplicate_tokens_are_excluded() {
    std::vector<DForkCands> cs{
        cl({{10, 0.40f}, {10, 0.39f}, {20, 0.20f}, {20, 0.10f}}),
        cl({{11, 0.50f}, {11, 0.40f}, {12, 0.30f}}),
        cl({{13, 0.60f}, {13, 0.20f}}),
    };
    TreeSpec t;
    auto b = builder_for_budget(8);
    check(b.build(99, 20, cs.data(), 3, t) > 1, "duplicate-input build");
    check(uka::tree_spec_validate(t), "duplicate-input tree validates");
    for (int parent = 0; parent < t.n_nodes; ++parent) {
        for (int a = 1; a < t.n_nodes; ++a) {
            if (t.parent[a] != parent) continue;
            for (int c = a + 1; c < t.n_nodes; ++c) {
                if (t.parent[c] == parent)
                    check(t.tokens[a] != t.tokens[c], "siblings have unique tokens");
            }
        }
    }
}

void off_env_keeps_legacy_builder_bit_identical() {
    std::vector<DForkCands> cs{
        cl({{10, 0.45f}, {20, 0.35f}}),
        cl({{11, 0.55f}, {21, 0.25f}}),
        cl({{12, 0.50f}, {22, 0.30f}}),
    };
    DForkTreeBuilder legacy;
    TreeSpec before, after;
    unsetenv("UKA_TREE_SEQUOIA");
    legacy.build(99, 20, cs.data(), 3, before);
    setenv("UKA_TREE_SEQUOIA", "0", 1);
    legacy.build(99, 20, cs.data(), 3, after);
    unsetenv("UKA_TREE_SEQUOIA");
    check(!uka::sequoia_tree_requested(), "sequoia switch remains off");
    check(std::memcmp(&before, &after, sizeof(TreeSpec)) == 0,
          "UKA_TREE_SEQUOIA=0 legacy tree bit-identical");
}

} // namespace

int main() {
    env_switch_is_strict();
    high_confidence_prefers_depth();
    low_confidence_prefers_width();
    exact_dp_matches_exhaustive_oracle();
    randomized_exact_dp_matches_oracle();
    budgets_are_strict_and_prefix_closed();
    duplicate_tokens_are_excluded();
    off_env_keeps_legacy_builder_bit_identical();
    std::puts("All Sequoia tree tests passed.");
}
