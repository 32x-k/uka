#include "uka/sequoia_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace uka {

namespace {

struct SeqCand {
    int32_t token = 0;
    float   prob  = 0.0f;
};

struct SeqNode {
    int32_t token  = 0;
    int32_t parent = -1; // index in the unsorted emission list
    int32_t depth  = 0;
    float   score  = 0.0f;
    bool    spine  = true;
};

void init_root(int32_t anchor_id, int32_t base_pos, TreeSpec& out) {
    out = TreeSpec{};
    out.n_nodes = 1;
    out.base_pos = base_pos;
    out.tokens[0] = anchor_id;
    out.parent[0] = -1;
    out.ancestor_mask[0] = 1u;
    out.position_ids[0] = base_pos;
    out.path_indices[0] = 0;
    for (int32_t j = 0; j < kTreeConvTaps - 1; ++j)
        out.conv_src[0][j] = j - (kTreeConvTaps - 1); // -3, -2, -1
    out.conv_src[0][kTreeConvTaps - 1] = 0;
    out.valid_mask = out.leaf_mask = out.spine_mask = 1u;
}

} // namespace

SequoiaTreeBuilder::SequoiaTreeBuilder(SequoiaTreeParams params) : params_(params) {
    params_.max_nodes = std::clamp(params_.max_nodes, 0, kMaxTreeNodes - 1);
}

int32_t SequoiaTreeBuilder::build(int32_t anchor_id, int32_t base_pos,
                                  const DForkCands* cands, int32_t n_positions,
                                  TreeSpec& out, double* expected_draft_nodes) const {
    init_root(anchor_id, base_pos, out);
    if (expected_draft_nodes) *expected_draft_nodes = 0.0;

    const int32_t B = params_.max_nodes;
    if (!cands || n_positions <= 0 || B <= 0) return 1;
    const int32_t L = std::min(n_positions, B); // a chain cannot be deeper than B draft nodes

    // Canonicalize each parallel marginal row: probability descending, finite
    // positive mass only, and duplicate token ids collapsed to their highest-
    // probability occurrence. Per-row deduplication is sufficient to make every
    // sibling set unique because all siblings at one depth draw from that row.
    auto rows = std::vector<std::vector<SeqCand>>(size_t(L));
    for (int32_t pos = 0; pos < L; ++pos) {
        std::vector<SeqCand> row;
        row.reserve(kMaxBranch);
        const DForkCands& cl = cands[pos];
        for (int32_t j = 0; j < cl.n && j < kMaxBranch; ++j) {
            const float p = cl.probs[j];
            if (!std::isfinite(p) || p <= 0.0f) continue;
            row.push_back({cl.toks[j], std::min(p, 1.0f)});
        }
        std::stable_sort(row.begin(), row.end(), [](const SeqCand& a, const SeqCand& b) {
            return a.prob > b.prob || (a.prob == b.prob && a.token < b.token);
        });
        std::vector<SeqCand> uniq;
        uniq.reserve(row.size());
        for (const SeqCand& c : row) {
            bool seen = false;
            for (const SeqCand& u : uniq) {
                if (u.token == c.token) { seen = true; break; }
            }
            if (!seen) uniq.push_back(c);
        }
        rows[size_t(pos)] = std::move(uniq);
    }

    // Maximum usable subtree size at each depth (capped by the global budget).
    // This prevents the allocation DP from spending phantom budget beneath a
    // depth-L leaf, while keeping exact use of the budget wherever it is useful.
    std::vector<int32_t> cap(size_t(L) + 2, 1);
    for (int32_t d = L - 1; d >= 1; --d) {
        const int32_t child_width = int32_t(rows[size_t(d)].size()); // depth d+1 uses row d
        const int64_t unlimited = 1 + int64_t(child_width) * cap[size_t(d) + 1];
        cap[size_t(d)] = int32_t(std::min<int64_t>(B, unlimited));
    }

    const auto id3 = [&](int32_t depth, int32_t cand, int32_t budget) {
        return (size_t(depth) * kMaxBranch + size_t(cand)) * size_t(B + 1) + size_t(budget);
    };
    const size_t nstates = size_t(L + 1) * kMaxBranch * size_t(B + 1);
    // V: reach mass times the normalized subtree sum.
    std::vector<double> subtree_val(nstates, 0.0);
    std::vector<uint8_t> child_alloc(nstates * kMaxBranch, 0);

    // Multiple-choice knapsack over the children of one node. Budgets are
    // at-most budgets; the returned allocation is the highest-value feasible
    // allocation not exceeding child_budget.
    const auto solve_children = [&](int32_t child_depth, int32_t child_budget,
                                    double& best_value, uint8_t* allocs) {
        best_value = 0.0;
        for (int32_t j = 0; j < kMaxBranch; ++j) allocs[j] = 0;
        if (child_budget <= 0 || child_depth > L) return;
        const auto& chrow = rows[size_t(child_depth) - 1];
        const int32_t cm = int32_t(chrow.size());
        if (cm == 0) return;

        constexpr double kNegInf = -std::numeric_limits<double>::infinity();
        double dp[kMaxBranch + 1][kMaxTreeNodes];
        uint8_t pick[kMaxBranch + 1][kMaxTreeNodes];
        for (auto& row : dp)
            for (double& v : row) v = kNegInf;
        for (auto& row : pick)
            for (uint8_t& v : row) v = 0;
        dp[0][0] = 0.0;

        for (int32_t i = 1; i <= cm; ++i) {
            const int32_t c = i - 1;
            const int32_t ccap = std::min(child_budget, cap[size_t(child_depth)]);
            for (int32_t s = 0; s <= child_budget; ++s) {
                double best = kNegInf;
                int32_t best_x = 0;
                const int32_t xmax = std::min(s, ccap);
                for (int32_t x = 0; x <= xmax; ++x) {
                    const double prev = dp[i - 1][s - x];
                    if (prev == kNegInf) continue;
                    const double val = prev +
                        (x == 0 ? 0.0 : subtree_val[id3(child_depth, c, x)]);
                    if (val > best) {
                        best = val;
                        best_x = x;
                    }
                }
                dp[i][s] = best;
                pick[i][s] = uint8_t(best_x);
            }
        }

        // Child states use at-most budgets, so exact-cardinality entries can be
        // infeasible near the depth limit. Pick the maximum-value feasible
        // cardinality; ties prefer the larger subtree for deterministic,
        // budget-filling behavior.
        int32_t used = 0;
        double best_total = dp[cm][0] == kNegInf ? 0.0 : dp[cm][0];
        for (int32_t s = 1; s <= child_budget; ++s) {
            if (dp[cm][s] == kNegInf) continue;
            if (dp[cm][s] > best_total || (dp[cm][s] == best_total && s > used)) {
                best_total = dp[cm][s];
                used = s;
            }
        }
        best_value = best_total;
        for (int32_t i = cm; i >= 1; --i) {
            const int32_t x = pick[i][used];
            allocs[i - 1] = uint8_t(x);
            used -= x;
        }
    };

    // Bottom-up exact DP. For a node v at depth d using candidate j:
    //   W(d,j,b) = 1 + max sum_c V(d+1,c,b_c)
    //   V(d,j,b) = q(d,j) * W(d,j,b)
    // where W is normalized by reach(v). The root then combines depth-1 V values.
    for (int32_t d = L; d >= 1; --d) {
        const auto& row = rows[size_t(d) - 1];
        const int32_t m = int32_t(row.size());
        for (int32_t j = 0; j < m; ++j) {
            for (int32_t b = 1; b <= B; ++b) {
                double best_child = 0.0;
                uint8_t* allocs = child_alloc.data() + id3(d, j, b) * kMaxBranch;
                if (b > 1 && d < L)
                    solve_children(d + 1, b - 1, best_child, allocs);
                const double w = 1.0 + best_child;
                subtree_val[id3(d, j, b)] = double(row[size_t(j)].prob) * w;
            }
        }
    }

    double expected = 0.0;
    uint8_t root_alloc[kMaxBranch] = {};
    solve_children(1, B, expected, root_alloc);
    if (expected_draft_nodes) *expected_draft_nodes = expected;

    std::vector<SeqNode> sel;
    sel.reserve(size_t(B) + 1);
    sel.push_back({anchor_id, -1, 0, 0.0f, true});

    const auto emit = [&](auto&& self, int32_t depth, int32_t cand, int32_t budget,
                          int32_t parent) -> void {
        const SeqCand& c = rows[size_t(depth) - 1][size_t(cand)];
        const int32_t idx = int32_t(sel.size());
        const SeqNode& p = sel[size_t(parent)];
        sel.push_back({c.token, parent, depth,
                       p.score + float(std::log(double(c.prob))),
                       p.spine && cand == 0});
        const uint8_t* allocs = child_alloc.data() + id3(depth, cand, budget) * kMaxBranch;
        for (int32_t child = 0; child < kMaxBranch; ++child) {
            const int32_t x = allocs[child];
            if (x > 0) self(self, depth + 1, child, x, idx);
        }
    };
    for (int32_t child = 0; child < kMaxBranch; ++child) {
        const int32_t x = root_alloc[child];
        if (x > 0) emit(emit, 1, child, x, 0);
    }

    // Emit depth-major (parents strictly before children), matching TreeSpec's
    // storage contract while preserving candidate-rank order within each depth.
    std::vector<int32_t> order(sel.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) {
        return sel[size_t(x)].depth < sel[size_t(y)].depth;
    });
    std::vector<int32_t> remap(sel.size(), -1);
    const int32_t n = int32_t(order.size());
    out.n_nodes = n;
    out.valid_mask = n == kMaxTreeNodes ? 0xffffffffu : ((1u << n) - 1u);
    out.leaf_mask = out.valid_mask;
    out.spine_mask = 1u;
    out.max_depth = 0;
    for (int32_t i = 0; i < n; ++i) {
        const SeqNode& nd = sel[size_t(order[size_t(i)])];
        remap[size_t(order[size_t(i)])] = i;
        out.tokens[i] = nd.token;
        out.depth[i] = nd.depth;
        out.score[i] = nd.score;
        if (nd.spine) out.spine_mask |= 1u << i;
        if (nd.depth > out.max_depth) out.max_depth = nd.depth;
    }
    for (int32_t i = 0; i < n; ++i) {
        const SeqNode& nd = sel[size_t(order[size_t(i)])];
        out.parent[i] = nd.parent < 0 ? -1 : remap[size_t(nd.parent)];
        out.position_ids[i] = base_pos + nd.depth;
        if (i > 0) {
            out.ancestor_mask[i] = out.ancestor_mask[out.parent[i]] | (1u << i);
            out.leaf_mask &= ~(1u << out.parent[i]);
        }
        for (int32_t j = 0; j < kTreeConvTaps - 1; ++j) {
            const int32_t want_depth = nd.depth - (kTreeConvTaps - 1 - j);
            if (want_depth >= 0) {
                int32_t anc = i;
                for (int32_t h = nd.depth; h > want_depth; --h) anc = out.parent[anc];
                out.conv_src[i][j] = anc;
            } else {
                out.conv_src[i][j] = want_depth;
            }
        }
        out.conv_src[i][kTreeConvTaps - 1] = i;
    }

    // DFS pre-order serialization for sequential state replay.
    std::vector<int32_t> children[kMaxTreeNodes];
    for (int32_t i = 1; i < n; ++i) children[out.parent[i]].push_back(i);
    std::vector<int32_t> stack{0};
    int32_t r = 0;
    while (!stack.empty()) {
        const int32_t u = stack.back();
        stack.pop_back();
        out.path_indices[r++] = u;
        for (int32_t k = int32_t(children[u].size()) - 1; k >= 0; --k)
            stack.push_back(children[u][k]);
    }
    return n;
}

} // namespace uka
