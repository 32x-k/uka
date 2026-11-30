// CPU unit tests for the TargetRows + UniSpec draft-side helpers
// (UKA_TARGETROWS=1 / UKA_UNISPEC=1). Everything under test is deterministic:
// a retained target row applies only at an exact address match (context
// signature + anchor token), the confidence-weighted n-gram scores are pure
// functions of recorded history, and reranked DForkTree builds keep ancestor
// closure. Verification semantics are never exercised — these modules only
// reorder/prune draft candidates.
#include "uka/targetrows_unispec.hpp"
#include "uka/dforktree.hpp"
#include "uka/tree_spec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using uka::DForkCands;
using uka::DForkTreeBuilder;
using uka::TargetRowsCache;
using uka::TreeSpec;
using uka::UniSpecParams;
using uka::UniSpecScorer;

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

// ------------------------------- TargetRows --------------------------------

void row_record_find_alignment() {
    TargetRowsCache c;
    const int32_t ctx[3] = {1, 2, 3};
    const int32_t toks[2] = {10, 11};
    const float probs[2] = {0.7f, 0.3f};
    c.record(ctx, 3, 4, toks, probs, 2);
    const uka::TargetRow* r = c.find(ctx, 3, 4);
    check(r != nullptr, "row found at exact address");
    check(r && r->last_token == 4 && r->n == 2, "row stores anchor + top-K");
    check(r && r->toks[0] == 10 && r->toks[1] == 11, "row order prob-desc");
    check(c.find(ctx, 3, 5) == nullptr, "anchor mismatch -> no row");
    const int32_t ctx2[3] = {1, 2, 9};
    check(c.find(ctx2, 3, 4) == nullptr, "context mismatch -> no row");
    const int32_t ctx3[4] = {1, 2, 3, 4};
    check(c.find(ctx3, 4, 4) == nullptr, "longer context -> no row");
}

void row_normalization_and_ties() {
    TargetRowsCache c;
    const int32_t ctx[2] = {7, 8};
    // Unnormalized input probs get normalized on record.
    const int32_t t1[2] = {10, 11};
    const float p1[2] = {2.0f, 1.0f};
    c.record(ctx, 2, 9, t1, p1, 2);
    const uka::TargetRow* r = c.find(ctx, 2, 9);
    check(r && approx(r->probs[0], 2.0 / 3.0) && approx(r->probs[1], 1.0 / 3.0),
          "recorded probs normalized to sum 1");
    // Unsorted input is stored in canonical prob-desc order.
    const int32_t t2[2] = {5, 3};
    const float p2[2] = {0.1f, 0.5f};
    c.record(ctx, 2, 13, t2, p2, 2);
    r = c.find(ctx, 2, 13);
    check(r && r->toks[0] == 3 && r->toks[1] == 5, "canonical prob-desc order");
    // Equal probs break ties by ascending token id (deterministic).
    const int32_t t3[2] = {9, 4};
    const float p3[2] = {0.5f, 0.5f};
    c.record(ctx, 2, 17, t3, p3, 2);
    r = c.find(ctx, 2, 17);
    check(r && r->toks[0] == 4 && r->toks[1] == 9, "tie -> token-asc order");
    // Non-positive probs are dropped.
    const int32_t t4[3] = {1, 2, 3};
    const float p4[3] = {0.0f, 0.5f, -1.0f};
    c.record(ctx, 2, 21, t4, p4, 3);
    r = c.find(ctx, 2, 21);
    check(r && r->n == 1 && r->toks[0] == 2, "non-positive probs dropped");
}

void rerank_effect_and_mass() {
    TargetRowsCache c;
    const int32_t ctx[3] = {1, 2, 3};
    const int32_t rt[3] = {11, 10, 12}; // target ranks 11 > 10 > 12
    const float rp[3] = {0.6f, 0.3f, 0.05f};
    c.record(ctx, 3, 4, rt, rp, 3);

    int32_t ct[4] = {10, 11, 12, 13}; // draft ranks 10 > 11 > 12 > 13
    float cp[4] = {0.5f, 0.3f, 0.1f, 0.05f};
    const int32_t ct_orig[4] = {10, 11, 12, 13};
    check(c.rerank_depth1(ctx, 3, 4, ct, cp, 4), "rerank applies on exact address");
    // Blended scores: s_10=.5*.3=.15, s_11=.3*.6=.18 -> 11 promoted over 10.
    check(cp[1] > cp[0], "target-preferred candidate boosted above draft argmax");
    check(std::memcmp(ct, ct_orig, sizeof ct) == 0, "candidate tokens untouched");
    const double sum = double(cp[0]) + cp[1] + cp[2] + cp[3];
    check(approx(sum, 0.95, 1e-5), "marginal mass preserved after blend");
    check(cp[3] < 0.05f, "candidate missing from row suppressed");
    check(c.applied() == 1, "applied counter tracks hits");
}

void rerank_skip_is_bit_identical() {
    TargetRowsCache c;
    const int32_t ctx[3] = {1, 2, 3};
    const int32_t rt[1] = {11};
    const float rp[1] = {0.9f};
    c.record(ctx, 3, 4, rt, rp, 1);

    const float orig[3] = {0.5f, 0.3f, 0.1f};
    // Wrong anchor: complete skip, zero writes to the candidate list.
    {
        int32_t ct[3] = {10, 11, 12};
        float cp[3] = {0.5f, 0.3f, 0.1f};
        check(!c.rerank_depth1(ctx, 3, 5, ct, cp, 3), "anchor mismatch -> skip");
        check(std::memcmp(cp, orig, sizeof cp) == 0, "anchor mismatch -> bit-identical");
    }
    // Wrong context: same.
    {
        const int32_t ctx2[3] = {1, 2, 9};
        int32_t ct[3] = {10, 11, 12};
        float cp[3] = {0.5f, 0.3f, 0.1f};
        check(!c.rerank_depth1(ctx2, 3, 4, ct, cp, 3), "context mismatch -> skip");
        check(std::memcmp(cp, orig, sizeof cp) == 0, "context mismatch -> bit-identical");
    }
    check(c.applied() == 0, "no misapplication counted");
}

void rerank_deterministic() {
    TargetRowsCache c;
    const int32_t ctx[2] = {5, 6};
    const int32_t rt[3] = {30, 31, 32};
    const float rp[3] = {0.5f, 0.3f, 0.2f};
    c.record(ctx, 2, 7, rt, rp, 3);
    float a[4] = {0.4f, 0.35f, 0.15f, 0.1f};
    float b[4] = {0.4f, 0.35f, 0.15f, 0.1f};
    int32_t ct[4] = {30, 31, 32, 33};
    check(c.rerank_depth1(ctx, 2, 7, ct, a, 4), "rerank run 1");
    check(c.rerank_depth1(ctx, 2, 7, ct, b, 4), "rerank run 2");
    check(std::memcmp(a, b, sizeof a) == 0, "rerank output deterministic");
}

void row_ring_bound() {
    TargetRowsCache c;
    const int32_t rt[1] = {1};
    const float rp[1] = {1.0f};
    for (int32_t i = 0; i < 80; ++i) {
        const int32_t ctx[1] = {i};
        c.record(ctx, 1, 1000 + i, rt, rp, 1);
    }
    check(c.size() == uka::kTargetRowsCap, "row cache ring bound holds");
    const int32_t ctx0[1] = {0};
    check(c.find(ctx0, 1, 1000) == nullptr, "oldest row evicted first");
    const int32_t ctx79[1] = {79};
    check(c.find(ctx79, 1, 1079) != nullptr, "newest row retained");
}

void dforktree_integration() {
    // Baseline (feature off): two identical builds are byte-identical.
    DForkTreeBuilder b;
    std::vector<DForkCands> cs{
        cl({{100, 0.5f}, {200, 0.45f}}),
        cl({{300, 0.6f}, {400, 0.3f}}),
        cl({{500, 0.55f}, {600, 0.4f}}),
    };
    TreeSpec t0, t0b;
    b.build(42, 10, cs.data(), 3, t0);
    b.build(42, 10, cs.data(), 3, t0b);
    check(std::memcmp(&t0, &t0b, sizeof(TreeSpec)) == 0,
          "off-path build byte-identical");
    check(uka::tree_spec_validate(t0), "baseline tree validates");

    // Retain a target row at the root address (committed ctx ++ anchor) that
    // prefers the draft's rank-2 candidate 200.
    TargetRowsCache c;
    const int32_t ctx[2] = {7, 8};
    const int32_t rt[1] = {200};
    const float rp[1] = {0.9f};
    c.record(ctx, 2, 42, rt, rp, 1);
    check(c.rerank_depth1(ctx, 2, 42, cs[0].toks, cs[0].probs, cs[0].n),
          "depth-1 rerank applies at root address");

    TreeSpec t1;
    b.build(42, 10, cs.data(), 3, t1);
    check(uka::tree_spec_validate(t1), "reranked tree validates");
    // Ancestor closure holds structurally: every parent precedes its child.
    bool closed = true;
    for (int32_t i = 1; i < t1.n_nodes; ++i)
        if (t1.parent[i] < 0 || t1.parent[i] >= i) closed = false;
    check(closed, "ancestor closure preserved under rerank");
    // The target-preferred token now leads the first branch and is on-spine.
    int first_child = -1;
    for (int32_t i = 1; i < t1.n_nodes; ++i)
        if (t1.parent[i] == 0) { first_child = i; break; }
    check(first_child >= 0 && t1.tokens[first_child] == 200,
          "target-preferred token leads first branch");
    check(first_child >= 0 && (t1.spine_mask >> first_child & 1u),
          "promoted branch joins the spine");
}

// -------------------------------- UniSpec ----------------------------------

void unispec_confidence_weighting() {
    const int32_t pat[3] = {10, 20, 30};
    const float hi[3] = {1.0f, 1.0f, 1.0f};
    const float lo[3] = {0.02f, 0.02f, 0.02f};
    UniSpecScorer strong, weak;
    for (int i = 0; i < 50; ++i) {
        strong.note_committed(pat, 3, hi);
        weak.note_committed(pat, 3, lo);
    }
    const double s_hi = strong.score(10, 20, 30);
    const double s_lo = weak.score(10, 20, 30);
    check(s_hi > 0.5, "high-confidence n-gram strongly boosted");
    check(s_hi > 4.0 * s_lo, "low-confidence n-gram suppressed");
    // Competing continuation scores lower than the observed one.
    check(strong.score(10, 20, 30) > strong.score(10, 20, 99),
          "observed continuation beats alternative");
    // Deterministic: identical histories give identical scores.
    UniSpecScorer again;
    for (int i = 0; i < 50; ++i) again.note_committed(pat, 3, hi);
    check(again.score(10, 20, 30) == s_hi, "scorer deterministic");
}

void unispec_confidences_and_prune() {
    const int32_t pat[3] = {10, 20, 30};
    UniSpecScorer s;
    for (int i = 0; i < 50; ++i) s.note_committed(pat, 3);
    const int32_t ctx[2] = {10, 20};
    const int32_t drafts[2] = {30, 77};
    float confs[2] = {0.0f, 0.0f};
    s.confidences(ctx, 2, drafts, 2, confs);
    check(confs[0] > 0.5f, "chained draft gets high confidence");
    check(approx(confs[1], 0.02f, 1e-6), "unseen continuation clamps to floor");

    // Dynamic threshold: rejection rounds push it up, accepted rounds down.
    UniSpecScorer t;
    check(approx(t.threshold(), 0.275, 1e-6), "threshold starts mid-band");
    for (int i = 0; i < 8; ++i) t.note_round(0, 8);
    check(t.threshold() > 0.35f, "rejections raise prune threshold");
    for (int i = 0; i < 60; ++i) t.note_round(8, 8);
    check(t.threshold() < 0.06f, "acceptances relax toward thresh_min");

    const float pc[4] = {0.9f, 0.9f, 0.01f, 0.9f};
    check(t.pruned_len(pc, 4) == 2, "pruned_len stops at first weak draft");
    const float ok4[4] = {0.9f, 0.9f, 0.9f, 0.9f};
    check(t.pruned_len(ok4, 4) == 4, "pruned_len keeps confident prefix");
}

void unispec_memory_bound() {
    UniSpecParams p;
    p.max_bigram = 64;
    p.max_trigram = 128;
    UniSpecScorer s(p);
    std::vector<int32_t> seq(2000);
    std::iota(seq.begin(), seq.end(), 0); // all-distinct contexts
    s.note_committed(seq.data(), static_cast<int32_t>(seq.size()));
    check(s.bigram_entries() <= 64, "bigram table FIFO bound");
    check(s.trigram_entries() <= 128, "trigram table FIFO bound");
}

void unispec_context_break() {
    UniSpecScorer s;
    const int32_t a[2] = {1, 2};
    s.note_committed(a, 2);
    s.new_context();
    const int32_t b[1] = {3};
    s.note_committed(b, 1);
    check(s.score(-1, 2, 3) < 1e-3, "context break suppresses stale bigram");
    UniSpecScorer joined;
    const int32_t ab[3] = {1, 2, 3};
    joined.note_committed(ab, 3);
    check(joined.score(-1, 2, 3) > 0.05, "unbroken chain keeps bigram");
}

} // namespace

int main() {
    row_record_find_alignment();
    row_normalization_and_ties();
    rerank_effect_and_mass();
    rerank_skip_is_bit_identical();
    rerank_deterministic();
    row_ring_bound();
    dforktree_integration();
    unispec_confidence_weighting();
    unispec_confidences_and_prune();
    unispec_memory_bound();
    unispec_context_break();
    std::puts("All TargetRows/UniSpec tests passed.");
    return 0;
}
