// CPU oracle + unit tests for the DForkTree core (TreeSpec + DForkTreeBuilder
// + SuffixPmi). Independent reimplementation of the counting/scoring math is
// used as the oracle wherever practical.
#include "uka/dforktree.hpp"
#include "uka/tree_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using uka::DForkCands;
using uka::DForkTreeBuilder;
using uka::DForkTreeParams;
using uka::SuffixPmi;
using uka::TreeSpec;
using Clock = std::chrono::steady_clock;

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

// ---- Independent oracle: counts + interpolated Dirichlet smoothing --------
struct OracleNG {
    static int64_t key(int64_t a, int64_t b) { return (a << 21) | b; }
    static int64_t key(int64_t a, int64_t b, int64_t c) { return ((a << 21) | b) << 21 | c; }

    std::map<int64_t, int64_t> uni, bi, tri, tri_ctx;
    int64_t N = 0;
    int64_t V = 262144;

    void add(const int32_t* toks, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            ++uni[toks[i]];
            ++N;
            if (i > 0) ++bi[key(toks[i - 1], toks[i])];
            if (i > 1) {
                ++tri[key(toks[i - 2], toks[i - 1], toks[i])];
                ++tri_ctx[key(toks[i - 2], toks[i - 1])];
            }
        }
    }
    int64_t u(int32_t c) const {
        auto it = uni.find(c);
        return it == uni.end() ? 0 : it->second;
    }
    int64_t n_bc(int32_t b, int32_t c) const {
        auto it = bi.find(key(b, c));
        return it == bi.end() ? 0 : it->second;
    }
    int64_t n_ab(int32_t a, int32_t b) const {
        auto it = tri_ctx.find(key(a, b));
        return it == tri_ctx.end() ? 0 : it->second;
    }
    int64_t n_abc(int32_t a, int32_t b, int32_t c) const {
        auto it = tri.find(key(a, b, c));
        return it == tri.end() ? 0 : it->second;
    }
    double p1(int32_t c) const { return (u(c) + 1.0) / double(N + V); }
    double p2(int32_t b, int32_t c) const {
        return (n_bc(b, c) + 20.0 * p1(c)) / (u(b) + 20.0);
    }
    double p3(int32_t a, int32_t b, int32_t c) const {
        return (n_abc(a, b, c) + 60.0 * p2(b, c)) / (n_ab(a, b) + 60.0);
    }
    double T(int32_t a, int32_t b, int32_t c) const {
        return std::clamp(std::log(p3(a, b, c)) - std::log(p1(c)), -10.0, 10.0);
    }
    // Oracle q'(c): tail mass rho retained as one neutral class.
    double qp(const DForkCands& cl, int32_t c, int32_t a, int32_t b, double lam) const {
        double sum = 0.0;
        for (int32_t j = 0; j < cl.n; ++j) sum += std::max(0.0f, cl.probs[j]);
        double den = std::max(0.0, 1.0 - sum), num = 0.0;
        for (int32_t j = 0; j < cl.n; ++j) {
            if (cl.probs[j] <= 0.0f) continue;
            const double w = std::exp(lam * T(a, b, cl.toks[j]));
            den += cl.probs[j] * w;
            if (cl.toks[j] == c) num = cl.probs[j] * w;
        }
        return num / den;
    }
};

DForkCands cl(std::initializer_list<std::pair<int32_t, float>> l) {
    DForkCands c;
    for (const auto& e : l) {
        c.toks[c.n] = e.first;
        c.probs[c.n] = e.second;
        ++c.n;
    }
    return c;
}

// Streams fed to both SuffixPmi and OracleNG (with context breaks between).
void feed(SuffixPmi& pmi, OracleNG& og) {
    std::vector<int32_t> s1, s2;
    for (int i = 0; i < 50; ++i) { s1.insert(s1.end(), {11, 22, 33}); }
    for (int i = 0; i < 30; ++i) { s2.insert(s2.end(), {11, 99, 44}); }
    pmi.add_tokens(s1.data(), s1.size());
    og.add(s1.data(), s1.size());
    pmi.new_context();
    pmi.add_tokens(s2.data(), s2.size());
    og.add(s2.data(), s2.size());
}
// Counts produced by feed(): uni 11:80, 22:50, 33:50, 99:30, 44:30 (N=240);
// bi (11,22)=50 (22,33)=50 (33,11)=49 (11,99)=30 (99,44)=30 (44,11)=29;
// tri ctx (11,22):{33:50} (22,33):{11:50} (33,11):{22:49}
//         (11,99):{44:30} (99,44):{11:30} (44,11):{99:29}

void smoothing_and_pmi() {
    SuffixPmi pmi(262144);
    OracleNG og;
    feed(pmi, og);
    check(pmi.tokens_seen() == 240, "token total");
    check(approx(pmi.unigram(33), og.p1(33), 1e-12), "unigram estimate");
    check(approx(pmi.unigram(77), og.p1(77), 1e-12), "unseen unigram");
    check(approx(pmi.bigram(22, 33), og.p2(22, 33), 1e-12), "bigram smoothing");
    check(approx(pmi.trigram(11, 22, 33), og.p3(11, 22, 33), 1e-12), "trigram smoothing");
    check(approx(pmi.trigram(11, 22, 44), og.p3(11, 22, 44), 1e-12), "trigram backoff");
    check(approx(pmi.trigram(7, 8, 33), og.p3(7, 8, 33), 1e-12), "unseen ctx backoff");
    check(approx(pmi.pmi(11, 22, 33), og.T(11, 22, 33), 1e-12), "trigram PMI");
    check(pmi.pmi(11, 22, 33) > 0.0 && pmi.pmi(11, 22, 33) > pmi.pmi(11, 22, 44),
          "PMI direction");
    check(std::abs(pmi.pmi(9, 10, 12)) < 1e-12, "unseen context PMI is zero");
}

void pmi_persist_roundtrip() {
    SuffixPmi pmi(262144);
    OracleNG og;
    feed(pmi, og);
    const char* path = "dforktree_test_pmi.bin";
    check(pmi.save(path), "pmi save");
    SuffixPmi back;
    check(back.load(path), "pmi load");
    check(approx(back.trigram(11, 22, 33), pmi.trigram(11, 22, 33), 1e-12),
          "round-trip trigram");
    check(approx(back.pmi(11, 99, 44), pmi.pmi(11, 99, 44), 1e-12),
          "round-trip PMI");
    check(back.unigram_entries() == pmi.unigram_entries() &&
              back.bigram_entries() == pmi.bigram_entries() &&
              back.trigram_entries() == pmi.trigram_entries(),
          "round-trip entry counts");
    check(!back.load("dforktree_test_pmi.bin.missing"), "missing file rejected");
    check(std::remove(path) == 0, "cleanup");
}

void tail_mass_kept() {
    // Sum of marginals = 0.7 -> rho = 0.3 must stay in the normalizer.
    DForkCands cl1 = cl({{33, 0.4f}, {44, 0.2f}, {55, 0.1f}});
    {
        DForkTreeBuilder b; // empty table -> T == 0
        double tot = 0.0;
        for (int32_t j = 0; j < cl1.n; ++j)
            tot += b.corrected_prob(cl1, j, 11, 22, 0.6);
        check(approx(tot, 0.7, 1e-6), "no-candidate-list renormalization");
        check(approx(b.corrected_prob(cl1, 0, 11, 22, 0.6), 0.4, 1e-6),
              "identity with empty table");
    }
    {
        DForkTreeBuilder b;
        OracleNG og;
        feed(b.pmi(), og);
        for (int32_t j = 0; j < cl1.n; ++j) {
            const double want = og.qp(cl1, cl1.toks[j], 11, 22, 0.3);
            check(approx(b.corrected_prob(cl1, j, 11, 22, 0.3), want, 1e-6),
                  "corrected prob with retained tail");
        }
        double tot = 0.0;
        for (int32_t j = 0; j < cl1.n; ++j)
            tot += b.corrected_prob(cl1, j, 11, 22, 0.3);
        check(tot < 0.999, "tail mass retained (sum < 1)");
    }
}

void selector_prefix_reach() {
    DForkCands rows[] = {
        cl({{10, 0.6f}, {11, 0.2f}}),
        cl({{20, 0.45f}, {21, 0.05f}}),
    };
    float edges[2][uka::kMaxBranch * uka::kMaxBranch] = {};
    edges[0][1] = std::log(4.0f);
    edges[1][uka::kMaxBranch + 1] = std::log(18.0f);
    rows[0].selector_edges = edges[0];
    rows[1].selector_edges = edges[1];

    DForkTreeBuilder b;
    TreeSpec tree;
    b.params_mut().max_nodes = 1;
    b.build(1, 0, rows, 2, tree);
    check(tree.tokens[1] == 10, "gamma zero uses unary root ranking");

    b.params_mut().selector_gamma = 1.0;
    double reach = 0.0;
    b.build(1, 0, rows, 2, tree, &reach);
    check(tree.tokens[1] == 11 && approx(reach, 0.5, 1e-6),
          "anchor odds use selector and retain the neutral tail");

    b.params_mut().max_nodes = 2;
    b.build(1, 0, rows, 2, tree, &reach);
    check(tree.tokens[2] == 10 && tree.parent[2] == 0 && approx(reach, 0.875, 1e-6),
          "root sibling wins over a less reachable continuation");

    b.params_mut().max_nodes = 3;
    b.build(1, 0, rows, 2, tree, &reach);
    check(uka::tree_spec_validate(tree), "selector tree validates");
    check(tree.tokens[3] == 21 && tree.parent[3] == 1,
          "child uses the predecessor's original candidate slot");
    check(approx(reach, 0.875 + 0.5 * 0.9 / 1.85, 1e-6),
          "EVICT reach is the sum of conditional prefix probabilities");
}

void linear_chain() {
    DForkTreeBuilder b;
    std::vector<DForkCands> cs;
    for (int32_t i = 0; i < 6; ++i)
        cs.push_back(cl({{100 + i, 0.9f}}));
    TreeSpec t;
    check(b.build(500, 40, cs.data(), 6, t) == 7, "linear chain length");
    check(uka::tree_spec_validate(t), "linear chain validates");
    check(t.max_depth == 6 && t.n_nodes == 7, "linear chain shape");
    for (int32_t i = 0; i < 7; ++i) {
        check(t.depth[i] == i && t.parent[i] == i - 1 && t.tokens[i] == (i ? 99 + i : 500),
              "linear chain order");
        check(t.position_ids[i] == 40 + i, "linear position ids");
        check(approx(t.score[i], i * std::log(0.9), 1e-5), "linear chain score");
    }
    const int32_t want_conv[4][4] = {
        {-3, -2, -1, 0},
        {-2, -1, 0, 1},
        {-1, 0, 1, 2},
        {0, 1, 2, 3},
    };
    for (int32_t i = 0; i < 4; ++i)
        for (int32_t j = 0; j < 4; ++j)
            check(t.conv_src[i][j] == want_conv[i][j], "linear conv chain");
    check(t.leaf_mask == (1u << 6) && t.spine_mask == 0x7f, "linear leaf/spine mask");
    for (int32_t r = 0; r < 7; ++r) check(t.path_indices[r] == r, "chain DFS order");
}

void first_position_uncorrected() {
    DForkTreeBuilder b;
    OracleNG og;
    feed(b.pmi(), og);
    // The table knows (11,22) well; if position 0 were PMI-corrected or
    // renormalized, the depth-1 score would differ from plain log q.
    std::vector<DForkCands> cs{cl({{22, 0.6f}, {99, 0.35f}}), cl({{33, 0.9f}})};
    TreeSpec t;
    b.build(11, 10, cs.data(), 2, t);
    for (int32_t i = 1; i < t.n_nodes; ++i) {
        if (t.depth[i] == 1 && t.tokens[i] == 22)
            check(approx(t.score[i], std::log(0.6), 1e-5), "first pos uncorrected");
        if (t.depth[i] == 1 && t.tokens[i] == 99)
            check(approx(t.score[i], std::log(0.35), 1e-5), "first pos fork uncorrected");
    }
}

void end_to_end_oracle() {
    DForkTreeBuilder b;
    OracleNG og;
    feed(b.pmi(), og);
    std::vector<DForkCands> cs{
        cl({{22, 0.6f}, {99, 0.35f}}),                 // rho = 0.05
        cl({{33, 0.4f}, {44, 0.2f}, {55, 0.1f}}),      // rho = 0.3
        cl({{33, 0.3f}, {44, 0.3f}, {77, 0.2f}}),      // rho = 0.2
    };
    TreeSpec t;
    check(b.build(11, 10, cs.data(), 3, t) > 1, "build");
    check(uka::tree_spec_validate(t), "oracle tree validates");

    // Every emitted node: depth-1 score = log q; depth>=2 score =
    // parent.score + log q'(context = grandparent,parent token; lambda from
    // the parent's spine flag).
    for (int32_t i = 1; i < t.n_nodes; ++i) {
        const int32_t p = t.parent[i];
        const DForkCands& pos = cs[size_t(t.depth[i]) - 1];
        double q = 0.0;
        for (int32_t j = 0; j < pos.n; ++j)
            if (pos.toks[j] == t.tokens[i]) q = pos.probs[j];
        check(q > 0.0, "emitted token is a listed candidate");
        if (t.depth[i] == 1) {
            check(approx(t.score[i], std::log(q), 1e-5), "depth-1 score");
            continue;
        }
        const int32_t g = t.parent[p];
        const double lam = (t.spine_mask & (1u << p)) ? 0.3 : 0.6;
        const double want =
            t.score[p] + std::log(og.qp(pos, t.tokens[i], t.tokens[g], t.tokens[p], lam));
        check(approx(t.score[i], want, 1e-4), "node score vs oracle");
    }
    // spine path = rank-0 chain: root -> 22 -> 33 -> 33 (top marginals).
    uint32_t want_spine = 0;
    for (int32_t i = 0; i < t.n_nodes; ++i) {
        bool spine = t.depth[i] == 0 ||
                     (t.tokens[i] == (t.depth[i] == 1 ? 22 : 33) &&
                      (t.spine_mask & (1u << t.parent[i])));
        if (spine) want_spine |= 1u << i;
    }
    check(t.spine_mask == want_spine, "spine mask bits");
}

void closure_under_budget() {
    OracleNG og;
    DForkTreeParams p;
    p.max_nodes = 8;
    DForkTreeBuilder bb(p);
    feed(bb.pmi(), og);
    std::vector<DForkCands> cs{
        cl({{22, 0.5f}, {99, 0.3f}, {77, 0.15f}}),
        cl({{33, 0.4f}, {44, 0.25f}, {55, 0.15f}, {66, 0.1f}}),
        cl({{33, 0.3f}, {44, 0.3f}, {55, 0.2f}, {66, 0.1f}}),
    };
    TreeSpec t;
    check(bb.build(11, 10, cs.data(), 3, t) == 9, "budgeted node count");
    check(uka::tree_spec_validate(t), "budgeted tree validates");

    // Recompute the selection independently from the generated pool:
    // greedy (score desc, index asc) pick-if-parent-picked, then depth-major.
    const auto& pool = bb.nodes();
    std::vector<int32_t> ord(pool.size() - 1);
    std::iota(ord.begin(), ord.end(), 1);
    std::stable_sort(ord.begin(), ord.end(), [&](int32_t x, int32_t y) {
        return pool[x].score > pool[y].score ||
               (pool[x].score == pool[y].score && x < y);
    });
    std::vector<char> picked(pool.size(), 0);
    picked[0] = 1;
    std::vector<int32_t> sel{0};
    for (int32_t idx : ord) {
        if (int32_t(sel.size()) > 8) break;
        if (picked[pool[idx].parent]) {
            picked[idx] = 1;
            sel.push_back(idx);
        }
    }
    std::stable_sort(sel.begin(), sel.end(), [&](int32_t x, int32_t y) {
        return pool[x].depth < pool[y].depth;
    });
    check(int32_t(sel.size()) == t.n_nodes, "oracle selection size");
    std::map<int32_t, int32_t> remap;
    for (int32_t i = 0; i < t.n_nodes; ++i) {
        remap[sel[i]] = i;
        check(t.tokens[i] == pool[sel[i]].token && t.depth[i] == pool[sel[i]].depth &&
                  approx(t.score[i], pool[sel[i]].score, 1e-6),
              "oracle selection content");
        const int32_t pp = pool[sel[i]].parent;
        check(t.parent[i] == (pp < 0 ? -1 : remap[pp]), "oracle parent remap");
    }
}

void conv_src_sibling_isolation() {
    DForkTreeBuilder b;
    std::vector<DForkCands> cs{
        cl({{22, 0.5f}, {99, 0.3f}, {77, 0.15f}}),
        cl({{33, 0.4f}, {44, 0.25f}, {55, 0.15f}, {66, 0.1f}}),
        cl({{33, 0.3f}, {44, 0.3f}, {55, 0.2f}, {66, 0.1f}}),
        cl({{7, 0.7f}, {8, 0.2f}}),
    };
    TreeSpec t;
    b.build(11, 10, cs.data(), 4, t);
    check(uka::tree_spec_validate(t), "bushy tree validates");

    // Explicit zero-leak check: every history tap of every node resolves to a
    // committed slot or to a strict ancestor -- never a sibling/side branch.
    for (int32_t i = 1; i < t.n_nodes; ++i) {
        const uint32_t strict = uka::tree_strict_ancestors(t, i);
        for (int32_t j = 0; j < uka::kTreeConvTaps - 1; ++j) {
            const int32_t v = t.conv_src[i][j];
            if (v < 0) {
                check(v >= -3, "committed conv tap in range");
                check(uka::tree_conv_prefix_pos(v, t.base_pos) < t.base_pos,
                      "committed conv tap precedes anchor");
            } else {
                check(v >= 0 && v < t.n_nodes && (strict >> v & 1u),
                      "conv tap is a strict ancestor");
            }
        }
    }
    // Pairwise sibling scan (redundant but explicit).
    for (int32_t u = 1; u < t.n_nodes; ++u)
        for (int32_t v = u + 1; v < t.n_nodes; ++v) {
            if (t.parent[u] != t.parent[v]) continue;
            for (int32_t j = 0; j < uka::kTreeConvTaps - 1; ++j)
                check(t.conv_src[u][j] != v && t.conv_src[v][j] != u,
                      "siblings never appear in each other's conv window");
            check(!(t.ancestor_mask[u] & (1u << v)) && !(t.ancestor_mask[v] & (1u << u)),
                  "siblings are not ancestors of each other");
        }
}

void validate_catches_corruption() {
    DForkTreeBuilder b;
    std::vector<DForkCands> cs{cl({{22, 0.6f}, {99, 0.35f}}), cl({{33, 0.9f}})};
    TreeSpec t;
    b.build(11, 10, cs.data(), 2, t);
    check(uka::tree_spec_validate(t), "baseline validates");
    {
        TreeSpec bad = t;
        bad.parent[2] = 2; // self-loop
        check(!uka::tree_spec_validate(bad), "self-parent rejected");
    }
    {
        TreeSpec bad = t;
        bad.ancestor_mask[1] |= 1u << (t.n_nodes - 1); // wrong ancestor bit
        check(!uka::tree_spec_validate(bad), "mask corruption rejected");
    }
    {
        TreeSpec bad = t;
        bad.conv_src[t.n_nodes - 1][0] = t.n_nodes - 1; // sibling/self leak
        check(!uka::tree_spec_validate(bad), "conv leak rejected");
    }
}

void beam_fork_limit() {
    DForkTreeParams p;
    p.max_forks = 0; // only the corrected-argmax path may grow
    DForkTreeBuilder b(p);
    std::vector<DForkCands> cs{
        cl({{22, 0.6f}, {99, 0.35f}}),
        cl({{33, 0.7f}, {44, 0.2f}}),
        cl({{33, 0.5f}, {44, 0.4f}}),
    };
    TreeSpec t;
    check(b.build(11, 10, cs.data(), 3, t) == 4, "fork limit keeps spine only");
    for (int32_t i = 0; i < t.n_nodes; ++i)
        check(t.parent[i] == i - 1 && (t.spine_mask >> i & 1u), "fork limit chain");
}

void benchmark() {
    DForkTreeBuilder b;
    OracleNG og;
    feed(b.pmi(), og);
    std::vector<DForkCands> cs(24);
    uint64_t s = 88172645463325252ull;
    auto lcg = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (auto& c : cs) {
        c.n = 16;
        float sum = 0.0f;
        for (int32_t j = 0; j < 16; ++j) {
            c.toks[j] = int32_t(lcg() % 200000);
            c.probs[j] = float((lcg() % 1000) / 1000.0 + 0.02);
            sum += c.probs[j];
        }
        for (int32_t j = 0; j < 16; ++j) c.probs[j] = c.probs[j] / sum * 0.92f;
    }
    TreeSpec t;
    b.build(11, 10, cs.data(), 24, t);
    check(uka::tree_spec_validate(t), "benchmark tree validates");
    constexpr int trials = 200;
    const auto t0 = Clock::now();
    for (int i = 0; i < trials; ++i) b.build(11, 10, cs.data(), 24, t);
    const double us =
        std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / trials;
    std::printf("build 24-pos x M=16, N=%d: %.1f us/tree (%d trials)\n", t.n_nodes, us,
                trials);
    check(us < 20000.0, "tree build latency bound");
    check(t.n_nodes == uka::kMaxTreeNodes, "benchmark fills node budget");
}

} // namespace

int main() {
    smoothing_and_pmi();
    pmi_persist_roundtrip();
    tail_mass_kept();
    selector_prefix_reach();
    linear_chain();
    first_position_uncorrected();
    end_to_end_oracle();
    closure_under_budget();
    conv_src_sibling_isolation();
    validate_catches_corruption();
    beam_fork_limit();
    benchmark();
    std::puts("All DForkTree tests passed.");
}
