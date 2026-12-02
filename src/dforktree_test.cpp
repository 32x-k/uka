// CPU oracle + unit tests for the DForkTree core (TreeSpec + DForkTreeBuilder
// + SuffixPmi). Independent reimplementation of the counting/scoring math is
// used as the oracle wherever practical.
#include "uka/dforktree.hpp"
#include "uka/jp_suffix.hpp"
#include "uka/tree_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void clear_jp_env() {
    const char* names[] = {
        "UKA_TREE_JP_GRAFT", "UKA_TREE_JP_GRAFT_DYNAMIC", "UKA_TREE_JP_GRAFT_STATIC",
        "UKA_TREE_JP_GRAFT_WIDTH", "UKA_TREE_JP_GRAFT_MAX_NODES",
        "UKA_TREE_JP_GRAFT_MIN_COUNT",
        "UKA_TREE_JP_GRAFT_QSCALE", "UKA_TREE_JP_GRAFT_STATIC_QSCALE",
        "UKA_TREE_JP_GRAFT_STATIC_TRIGGER", "UKA_TREE_JP_GRAFT_TABLE_SIZE",
        "UKA_TREE_JP_GRAFT_SUFFIX_IDS",
    };
    for (const char* n : names) unsetenv(n);
}

void jp_env_parse() {
    clear_jp_env();
    uka::JpGraftParams off = uka::JpGraftParams::from_env();
    check(!off.enabled && !off.active(), "JP graft env default off");

    setenv("UKA_TREE_JP_GRAFT", "1", 1);
    setenv("UKA_TREE_JP_GRAFT_WIDTH", "99", 1);
    setenv("UKA_TREE_JP_GRAFT_MAX_NODES", "99", 1);
    setenv("UKA_TREE_JP_GRAFT_MIN_COUNT", "2", 1);
    setenv("UKA_TREE_JP_GRAFT_QSCALE", "2.5", 1);
    setenv("UKA_TREE_JP_GRAFT_STATIC_QSCALE", "0.25", 1);
    setenv("UKA_TREE_JP_GRAFT_STATIC_TRIGGER", "0.4", 1);
    setenv("UKA_TREE_JP_GRAFT_TABLE_SIZE", "3", 1);
    setenv("UKA_TREE_JP_GRAFT_SUFFIX_IDS", "11,22:33,444444", 1);
    const uka::JpGraftParams p = uka::JpGraftParams::from_env();
    check(p.enabled && p.width == 4 && p.max_per_tree == 16 && p.min_count == 2,
          "JP graft env parse/clamp");
    check(approx(p.qscale, 1.0) && approx(p.static_qscale, 0.25) &&
          approx(p.static_trigger, 0.4), "JP graft float env parse/clamp");
    check(p.suffix_tokens.size() == 3 && p.suffix_tokens[0] == 11 &&
          p.suffix_tokens[1] == 22 && p.suffix_tokens[2] == 33,
          "JP graft explicit suffix id parse");
    setenv("UKA_TREE_JP_GRAFT", "0", 1);
    check(!uka::JpGraftParams::from_env().enabled, "JP graft env zero disables");
    clear_jp_env();
}

std::vector<DForkCands> jp_candidate_fixture() {
    return {
        cl({{20, 0.60f}, {40, 0.35f}}),
        cl({{60, 0.45f}, {70, 0.25f}}),
    };
}

DForkTreeParams jp_params(int32_t width = 1) {
    DForkTreeParams p;
    p.max_nodes = 12;
    p.beam_width = 31;
    p.max_forks = 31;
    p.jp_graft.enabled = true;
    p.jp_graft.width = width;
    p.jp_graft.qscale = 1.0f;
    p.jp_graft.static_suffix = false;
    return p;
}

int32_t pool_node(const DForkTreeBuilder& b, int32_t tok, int32_t depth) {
    for (int32_t i = 0; i < int32_t(b.nodes().size()); ++i)
        if (b.nodes()[i].token == tok && b.nodes()[i].depth == depth) return i;
    return -1;
}

int32_t tree_node(const TreeSpec& t, int32_t tok, int32_t depth) {
    for (int32_t i = 0; i < t.n_nodes; ++i)
        if (t.tokens[i] == tok && t.depth[i] == depth) return i;
    return -1;
}

void jp_trigram_topk_order() {
    SuffixPmi pmi;
    const int32_t seq[] = {
        10, 40, 50,
        10, 40, 70, 10, 40, 70,
        10, 40, 60, 10, 40, 60, 10, 40, 60,
    };
    pmi.add_tokens(seq, std::size(seq));
    int32_t toks[4] = {};
    uint32_t counts[4] = {};
    const int32_t n = pmi.top_trigram_continuations(10, 40, toks, counts, 4, 1);
    check(n >= 3 && toks[0] == 60 && counts[0] == 3 && toks[1] == 70 &&
          counts[1] == 2 && toks[2] == 50 && counts[2] == 1,
          "trigram continuation ordering");
    const int32_t n2 = pmi.top_trigram_continuations(10, 40, toks, counts, 4, 3);
    check(n2 == 1 && toks[0] == 60, "trigram continuation min_count");
}

void jp_dynamic_graft_injects_on_offspine() {
    DForkTreeBuilder b(jp_params(1));
    const int32_t train[] = {10, 40, 50, 10, 40, 50};
    b.pmi().add_tokens(train, std::size(train));
    auto cs = jp_candidate_fixture();
    TreeSpec t;
    b.build(10, 100, cs.data(), int32_t(cs.size()), t);
    check(uka::tree_spec_validate(t), "JP dynamic graft tree validates");
    const int32_t p40 = tree_node(t, 40, 1);
    const int32_t g50 = tree_node(t, 50, 2);
    check(p40 >= 0 && g50 >= 0 && t.parent[g50] == p40,
          "JP dynamic trigram grafted under off-spine parent");
    check(!(t.spine_mask & (1u << g50)), "JP graft node is never spine");
    check(b.jp_graft_stats().parents_considered > 0 &&
          b.jp_graft_stats().dynamic_hits == 1 && b.jp_graft_stats().injected == 1,
          "JP dynamic graft stats");
}

void jp_graft_deduplicates_existing_candidates() {
    DForkTreeBuilder b(jp_params(1));
    for (int i = 0; i < 3; ++i) {
        const int32_t train[] = {10, 40, 70};
        b.pmi().add_tokens(train, std::size(train));
        b.pmi().new_context();
    }
    for (int i = 0; i < 2; ++i) {
        const int32_t train[] = {10, 40, 50};
        b.pmi().add_tokens(train, std::size(train));
        b.pmi().new_context();
    }
    auto cs = jp_candidate_fixture();
    TreeSpec t;
    b.build(10, 100, cs.data(), int32_t(cs.size()), t);
    const int32_t p40 = pool_node(b, 40, 1);
    check(p40 >= 0, "JP dedupe parent exists in pool");
    int count70 = 0;
    int count50 = 0;
    for (const auto& nd : b.nodes()) {
        if (nd.parent == p40 && nd.token == 70) ++count70;
        if (nd.parent == p40 && nd.token == 50) ++count50;
    }
    check(count70 == 1 && count50 == 1 && b.jp_graft_stats().deduped >= 1,
          "JP graft deduplicates then uses next novel continuation");
}

void jp_graft_retains_budget() {
    DForkTreeParams p = jp_params(2);
    p.max_nodes = 3; // root + three draft nodes
    DForkTreeBuilder b(p);
    const int32_t train[] = {10, 40, 50, 10, 40, 50};
    b.pmi().add_tokens(train, std::size(train));
    auto cs = jp_candidate_fixture();
    TreeSpec t;
    b.build(10, 100, cs.data(), int32_t(cs.size()), t);
    check(t.n_nodes <= 4 && uka::tree_spec_validate(t),
          "JP graft retains fixed node budget");
    for (int32_t i = 1; i < t.n_nodes; ++i)
        check(t.score[i] <= t.score[t.parent[i]] + 1e-5f,
              "JP graft path scores remain monotone");
}

void jp_static_suffix_fallback_and_trigger() {
    DForkTreeParams p = jp_params(2);
    p.jp_graft.dynamic_trigram = false;
    p.jp_graft.static_suffix = true;
    p.jp_graft.static_trigger = 0.5f;
    p.jp_graft.static_qscale = 0.5f;
    p.jp_graft.suffix_tokens = {80, 81};
    DForkTreeBuilder b(p);
    auto cs = jp_candidate_fixture();
    TreeSpec t;
    b.build(10, 100, cs.data(), int32_t(cs.size()), t);
    const int32_t p40 = tree_node(t, 40, 1);
    const int32_t g80 = tree_node(t, 80, 2);
    const int32_t g81 = tree_node(t, 81, 2);
    check(p40 >= 0 && g80 >= 0 && g81 >= 0 &&
          t.parent[g80] == p40 && t.parent[g81] == p40,
          "JP static suffix fallback grafts low-confidence tail");
    check(b.jp_graft_stats().static_hits == 2, "JP static graft stats");

    DForkTreeParams off = p;
    off.jp_graft.static_trigger = 0.4f; // top marginal is 0.45: no fallback
    DForkTreeBuilder b2(off);
    TreeSpec t2;
    b2.build(10, 100, cs.data(), int32_t(cs.size()), t2);
    check(tree_node(t2, 80, 2) < 0 && tree_node(t2, 81, 2) < 0,
          "JP static suffix confidence trigger");
}

void jp_graft_off_bit_invariant() {
    auto cs = jp_candidate_fixture();
    DForkTreeBuilder legacy;
    const int32_t train[] = {10, 40, 50, 10, 40, 50};
    legacy.pmi().add_tokens(train, std::size(train));
    DForkTreeParams off = jp_params(2);
    off.jp_graft.enabled = false;
    off.jp_graft.suffix_tokens = {80, 81};
    DForkTreeBuilder disabled(off);
    disabled.pmi().add_tokens(train, std::size(train));
    TreeSpec a, b;
    legacy.build(10, 100, cs.data(), int32_t(cs.size()), a);
    disabled.build(10, 100, cs.data(), int32_t(cs.size()), b);
    check(std::memcmp(&a, &b, sizeof(TreeSpec)) == 0,
          "JP graft disabled is bit-identical");
}

void jp_suffix_table_classification() {
    check(uka::jp_suffix_piece_match("は") && uka::jp_suffix_piece_match("です") &&
          uka::jp_suffix_piece_match("。") && uka::jp_suffix_piece_match("ています"),
          "Japanese particle/ending table positive matches");
    check(uka::jp_suffix_piece_match(" です"), "suffix table accepts leading-space piece");
    check(!uka::jp_suffix_piece_match("猫") && !uka::jp_suffix_piece_match("compute") &&
          !uka::jp_suffix_piece_match("日本"),
          "suffix table rejects lexical/content pieces");
    const std::vector<std::string> pieces = {"", "猫", "は", "x", "。", "です", "日本"};
    auto ids = uka::collect_jp_suffix_token_ids(
        uint32_t(pieces.size()), [&](int32_t id) { return pieces[size_t(id)]; }, 8);
    check(ids.size() == 3 && ids[0] == 2 && ids[1] == 4 && ids[2] == 5,
          "suffix token-id collection order");
}

void jp_graft_latency() {
    std::vector<int32_t> train;
    for (int32_t rep = 0; rep < 600; ++rep)
        for (int32_t i = 0; i < 40; ++i)
            train.push_back(10 + (rep + i) % 40);

    std::vector<DForkCands> cs(15);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto lcg = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (auto& c : cs) {
        c.n = 16;
        float sum = 0.0f;
        for (int32_t j = 0; j < 16; ++j) {
            c.toks[j] = 10 + int32_t(lcg() % 40);
            c.probs[j] = float((lcg() % 1000) / 1000.0 + 0.02);
            sum += c.probs[j];
        }
        for (int32_t j = 0; j < 16; ++j) c.probs[j] = c.probs[j] / sum * 0.92f;
    }

    DForkTreeParams p;
    p.max_nodes = 31;
    p.beam_width = 31;
    DForkTreeBuilder base(p);
    base.pmi().add_tokens(train.data(), train.size());
    DForkTreeParams gp = p;
    gp.jp_graft.enabled = true;
    gp.jp_graft.width = 2;
    gp.jp_graft.static_suffix = true;
    gp.jp_graft.static_trigger = 1.0f;
    gp.jp_graft.suffix_tokens = {11, 12};
    DForkTreeBuilder graft(gp);
    graft.pmi().add_tokens(train.data(), train.size());

    TreeSpec t;
    base.build(10, 0, cs.data(), int32_t(cs.size()), t);
    graft.build(10, 0, cs.data(), int32_t(cs.size()), t);
    check(uka::tree_spec_validate(t), "JP latency tree validates");
    constexpr int groups = 7;
    constexpr int inner = 20;
    std::vector<double> base_samples, graft_samples;
    auto measure = [&](DForkTreeBuilder& b) {
        const auto t0 = Clock::now();
        for (int i = 0; i < inner; ++i) b.build(10, 0, cs.data(), int32_t(cs.size()), t);
        return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / inner;
    };
    for (int group = 0; group < groups; ++group) {
        if ((group & 1) == 0) {
            base_samples.push_back(measure(base));
            graft_samples.push_back(measure(graft));
        } else {
            graft_samples.push_back(measure(graft));
            base_samples.push_back(measure(base));
        }
    }
    std::sort(base_samples.begin(), base_samples.end());
    std::sort(graft_samples.begin(), graft_samples.end());
    const double base_us = base_samples[base_samples.size() / 2];
    const double graft_us = graft_samples[graft_samples.size() / 2];
    std::printf("JP graft latency: base %.1f us, graft %.1f us, delta %+.1f us (median of %d x %d)\n",
                base_us, graft_us, graft_us - base_us, groups, inner);
    check(graft_us < 20000.0 && graft_us - base_us < 5000.0,
          "JP graft CPU latency bound");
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
    jp_env_parse();
    jp_trigram_topk_order();
    jp_dynamic_graft_injects_on_offspine();
    jp_graft_deduplicates_existing_candidates();
    jp_graft_retains_budget();
    jp_static_suffix_fallback_and_trigger();
    jp_graft_off_bit_invariant();
    jp_suffix_table_classification();
    jp_graft_latency();
    benchmark();
    std::puts("All DForkTree tests passed.");
}
