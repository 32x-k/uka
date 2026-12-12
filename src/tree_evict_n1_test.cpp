#include "uka/tree_evict_select.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using uka::DForkCands;
using uka::DForkTreeBuilder;
using uka::TreeEvictChoice;
using uka::TreeEvictLutStatus;
using uka::TreeEvictProfile;
using uka::TreeEvictSet;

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

std::vector<DForkCands> chain_rows(float first, float rest) {
    std::vector<DForkCands> rows(7);
    for (int i = 0; i < 7; ++i) {
        rows[i].n = 1;
        rows[i].toks[0] = 100 + i;
        rows[i].probs[0] = i == 0 ? first : rest;
    }
    return rows;
}

TreeEvictProfile qwen125_exl3(double bpw = 2.18, int hot = 360, bool uniform = true) {
    TreeEvictProfile p;
    p.exl3 = true;
    p.embedding_length = 2560;
    p.block_count = 48;
    p.expert_count = 512;
    p.expert_used_count = 10;
    p.expert_ffn_length = 640;
    p.vocab_size = 248320;
    p.nominal_bpw = bpw;
    p.hot_per_layer = hot;
    p.hot_uniform = uniform;
    p.placement_fp = hot == 320 ? uka::kTreeEvictFrozenFp320 : uka::kTreeEvictFrozenFp360;
    p.kv_int8 = true;
    p.dual_gpu = true;
    p.primary_arch = "gfx1201";
    p.helper_arch = "gfx1151";
    p.draft_max_tokens = 7;
    return p;
}

TreeEvictProfile qwen35_all_hot() {
    TreeEvictProfile p;
    p.exl3 = false;
    p.embedding_length = 2048;
    p.block_count = 40;
    p.expert_count = 256;
    p.expert_used_count = 8;
    p.expert_ffn_length = 768;
    p.vocab_size = 151936;
    p.hot_per_layer = 256;
    p.hot_uniform = true;
    p.placement_fp = uka::kTreeEvict35BAllHotFp;
    p.kv_int8 = false;
    p.primary_arch = "gfx1201";
    p.draft_max_tokens = 7;
    p.device_moe_decode = true;
    p.parallel_gguf_tree = true;
    return p;
}

TreeEvictChoice choose(const std::vector<DForkCands>& rows) {
    DForkTreeBuilder builder;
    return uka::tree_evict_select(500, 0, 8, rows.data(), builder, false,
                                  TreeEvictSet::Compact);
}

void compact_env() {
    setenv("UKA_TREE_EVICT_COMPACT", "1", 1);
    unsetenv("UKA_TREE_EVICT_WIDE");
    unsetenv("UKA_TREE_EVICT_MODE");
}

void clear_tree_evict_cost_overrides() {
    unsetenv("UKA_TREE_EVICT_COST_N2");
    unsetenv("UKA_TREE_EVICT_COST_N3");
    unsetenv("UKA_TREE_EVICT_COST_N4");
    unsetenv("UKA_TREE_EVICT_COST_N5");
    unsetenv("UKA_TREE_EVICT_COST_N6");
    unsetenv("UKA_TREE_EVICT_COST_N7");
    unsetenv("UKA_TREE_EVICT_COST_N8");
}

void test_default_on_envs() {
    unsetenv("UKA_TREE_EVICT_WIDE");
    unsetenv("UKA_TREE_EVICT_COMPACT");
    unsetenv("UKA_TREE_EVICT");
    check(uka::tree_evict_set() == TreeEvictSet::Compact,
          "unset EVICT_COMPACT selects compact candidates by default");
    check(uka::tree_evict_requested(), "unset EVICT enables adaptive eviction by default");
    setenv("UKA_TREE_EVICT_COMPACT", "0", 1);
    check(uka::tree_evict_set() == TreeEvictSet::Legacy,
          "EVICT_COMPACT=0 restores the legacy candidate set");
    setenv("UKA_TREE_EVICT", "0", 1);
    check(!uka::tree_evict_requested(), "EVICT=0 disables adaptive eviction");
    unsetenv("UKA_TREE_EVICT");
}

void test_candidate_sets() {
    compact_env();
    unsetenv("UKA_TREE_EVICT_ALLOW_N1");
    auto nodes = uka::tree_evict_nodes(TreeEvictSet::Compact);
    check(nodes.size() == 5 && nodes[0] == 1 && nodes[1] == 2 && nodes[2] == 4 &&
          nodes[3] == 6 && nodes[4] == 8,
          "unset ALLOW_N1 enables the compact N=1 fallback by default");
    setenv("UKA_TREE_EVICT_ALLOW_N1", "0", 1);
    nodes = uka::tree_evict_nodes(TreeEvictSet::Compact);
    check(nodes.size() == 4 && nodes[0] == 2,
          "ALLOW_N1=0 keeps compact candidates unchanged");
    setenv("UKA_TREE_EVICT_ALLOW_N1", "1", 1);
    nodes = uka::tree_evict_nodes(TreeEvictSet::Compact);
    check(nodes.size() == 5 && nodes[0] == 1 && nodes[1] == 2 && nodes[2] == 4 &&
          nodes[3] == 6 && nodes[4] == 8,
          "ALLOW_N1=1 prepends N=1 to compact candidates");
    const auto verify = uka::tree_evict_verify_nodes(TreeEvictSet::Compact);
    check(verify.size() == 4 && verify[0] == 2,
          "verify precapture budget list excludes N=1");
    const auto nodes4 = uka::tree_evict_nodes(TreeEvictSet::Qwen125BExl3_4bpw);
    check(nodes4.size() == 8 && nodes4[0] == 1 && nodes4[1] == 2 && nodes4[2] == 3 &&
          nodes4[3] == 4 && nodes4[4] == 5 && nodes4[5] == 6 && nodes4[6] == 7 && nodes4[7] == 8,
          "4.05bpw EVICT uses every measured N=1..8 width by default");
    setenv("UKA_TREE_EVICT_MODE", "measured", 1);
    const auto measured_compact = uka::tree_evict_nodes(TreeEvictSet::Qwen125BExl3_4bpw);
    check(measured_compact.size() == 5 && measured_compact[0] == 1 && measured_compact[1] == 2 &&
          measured_compact[4] == 8,
          "measured mode keeps the compact N=1/2/4/6/8 candidate set");
    unsetenv("UKA_TREE_EVICT_MODE");
}

void test_n1_cost() {
    unsetenv("UKA_TREE_EVICT_MODE");
    clear_tree_evict_cost_overrides();
    const double c0 = uka::tree_evict_round_cost(TreeEvictSet::Compact, 1, 0);
    const double c8k = uka::tree_evict_round_cost(TreeEvictSet::Compact, 1, 8192);
    const double c128k = uka::tree_evict_round_cost(TreeEvictSet::Compact, 1, 131072);
    check(approx(c0, 1000.0 / 45.7 + 2.5, 1e-12), "N=1 short-context cost is plain M1 plus draft");
    check(c8k > c0 && c128k > c8k, "N=1 cost increases with context length");
    check(approx(c128k, 1000.0 / 41.82 + 2.5, 1e-12), "N=1 long-context cost reaches measured plain M1 plus draft");
    check(approx(uka::tree_evict_round_cost(TreeEvictSet::Compact, 2, 0),
                 35.652187, 1e-12), "N=2 compact cost lookup unchanged");

    constexpr double measured_defaults[] = {37.961, 44.169, 49.894, 53.938, 57.891, 63.529, 68.575};
    bool defaults_match = true;
    for (int nodes = 2; nodes <= 8; ++nodes) {
        defaults_match &= approx(uka::tree_evict_round_cost(TreeEvictSet::Qwen125BExl3_4bpw, nodes, 0),
                                 measured_defaults[nodes - 2], 1e-12);
    }
    check(defaults_match, "4.05bpw measured-all uses the recalibrated cost table by default");
    setenv("UKA_TREE_EVICT_COST_N4", "57.25", 1);
    check(approx(uka::tree_evict_round_cost(TreeEvictSet::Qwen125BExl3_4bpw, 4, 0),
                 57.25, 1e-12), "explicit N=4 cost override takes precedence over the embedded table");
    unsetenv("UKA_TREE_EVICT_COST_N4");

    setenv("UKA_TREE_EVICT_MODE", "measured", 1);
    check(approx(uka::tree_evict_round_cost(TreeEvictSet::Qwen125BExl3_4bpw, 2, 0),
                 37.961, 1e-12), "measured mode uses the embedded recalibrated table");
    unsetenv("UKA_TREE_EVICT_MODE");

    setenv("UKA_TREE_EVICT_MODE", "measured-all", 1);
    setenv("UKA_TREE_EVICT_COST_N2", "40.0", 1);
    setenv("UKA_TREE_EVICT_COST_N4", "50.0", 1);
    const auto measured_nodes = uka::tree_evict_nodes(TreeEvictSet::Qwen125BExl3_4bpw);
    check(measured_nodes.size() == 8 && measured_nodes[2] == 3 && measured_nodes[7] == 8,
          "measured-all exposes every N=2..8 width plus N=1");
    check(approx(uka::tree_evict_round_cost(TreeEvictSet::Qwen125BExl3_4bpw, 3, 0),
                 44.169, 1e-12), "odd-width measured cost uses the embedded recalibrated table");
    unsetenv("UKA_TREE_EVICT_COST_N2");
    unsetenv("UKA_TREE_EVICT_COST_N4");

    setenv("UKA_TREE_EVICT_MODE", "off", 1);
    check(approx(uka::tree_evict_round_cost(TreeEvictSet::Qwen125BExl3_4bpw, 4, 0),
                 65.287228, 1e-12), "TREE_EVICT_MODE=off restores the context-dependent LUT");
    unsetenv("UKA_TREE_EVICT_MODE");
}

void test_low_confidence_selects_n1() {
    compact_env();
    setenv("UKA_TREE_EVICT_ALLOW_N1", "1", 1);
    const auto rows = chain_rows(0.05f, 0.05f);
    const auto choice = choose(rows);
    check(choice.nodes == 1, "very low first-token confidence selects N=1");
    check(approx(choice.expected, 1.0, 1e-12), "N=1 expectation is exactly one bonus token");
}

void test_medium_high_confidence_selects_tree() {
    compact_env();
    setenv("UKA_TREE_EVICT_ALLOW_N1", "1", 1);

    const auto low_tail = chain_rows(0.99f, 0.01f);
    const auto n2 = choose(low_tail);
    check(n2.nodes == 2, "high first-token confidence without deep support selects N=2");

    const auto medium = chain_rows(0.5f, 0.5f);
    const auto n4 = choose(medium);
    check(n4.nodes == 4, "medium confidence sustained over depth selects N=4");

    const auto high = chain_rows(0.9f, 0.9f);
    const auto n8 = choose(high);
    check(n8.nodes == 8, "high confidence sustained over depth selects N=8");
    check(n4.nodes != 1 && n8.nodes != 1, "medium/high confidence never falls back to N=1");
}

void test_opt_in_off_invariance() {
    compact_env();
    setenv("UKA_TREE_EVICT_ALLOW_N1", "0", 1);
    const auto rows = chain_rows(0.05f, 0.05f);
    const auto choice = choose(rows);
    check(choice.nodes == 2, "ALLOW_N1=0 keeps very low confidence on the N=2 tree");
}

void test_min_nodes_and_expect_scale() {
    compact_env();
    setenv("UKA_TREE_EVICT_ALLOW_N1", "0", 1);
    const auto medium = chain_rows(0.5f, 0.5f);
    check(choose(medium).nodes == 4, "medium confidence baseline remains N=4 before minimum-width opt-in");
    setenv("UKA_TREE_EVICT_MIN_NODES", "6", 1);
    check(choose(medium).nodes >= 6, "MIN_NODES=6 filters smaller non-fallback verify widths");
    unsetenv("UKA_TREE_EVICT_MIN_NODES");

    const auto high = chain_rows(0.9f, 0.9f);
    const auto raw = choose(high);
    setenv("UKA_TREE_EVICT_EXPECT_SCALE", "0.5", 1);
    const auto scaled = choose(high);
    check(approx(scaled.expected, 1.0 + 0.5 * (raw.expected - 1.0), 1e-12),
          "EXPECT_SCALE scales only the draft-acceptance part of the expectation");
    unsetenv("UKA_TREE_EVICT_EXPECT_SCALE");
}

void test_lut_profile_matching() {
    const auto low = qwen125_exl3();
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, low).status == TreeEvictLutStatus::Exact,
          "125B EXL3 2.18bpw hot-360 compact LUT remains exact");
    check(uka::tree_evict_assess_lut(TreeEvictSet::Legacy, low).status == TreeEvictLutStatus::Exact,
          "125B EXL3 2.18bpw hot-360 legacy LUT remains exact");
    const auto long_compact = qwen125_exl3(2.18, 320, true);
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, long_compact).status == TreeEvictLutStatus::Exact,
          "125B EXL3 2.18bpw hot-320 long-context compact LUT remains exact");
    check(uka::tree_evict_assess_lut(TreeEvictSet::Wide, long_compact).status == TreeEvictLutStatus::Uncalibrated,
          "hot-320 compact calibration is not silently treated as wide-LUT calibration");

    auto high = qwen125_exl3(4.05, 180, true);
    high.placement_fp = uka::kTreeEvict4bpwUniform180Fp;
    high.kv_int8 = false;
    high.draft_max_tokens = 15;
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, high).status == TreeEvictLutStatus::Mismatch,
          "125B EXL3 4.05bpw is rejected as a mismatch for the 2.18bpw LUT");
    check(uka::tree_evict_assess_lut(TreeEvictSet::Qwen125BExl3_4bpw, high).status == TreeEvictLutStatus::Exact,
          "125B EXL3 4.05bpw uniform-180 FP16-KV profile exactly matches its dedicated LUT");
    auto high_draft7 = high;
    high_draft7.draft_max_tokens = 7;
    check(uka::tree_evict_assess_lut(TreeEvictSet::Qwen125BExl3_4bpw, high_draft7).status == TreeEvictLutStatus::Uncalibrated,
          "4.05bpw DFlash2 depth changes are outside the measured 15-token LUT envelope");
    auto high_kv8 = high;
    high_kv8.kv_int8 = true;
    check(uka::tree_evict_assess_lut(TreeEvictSet::Qwen125BExl3_4bpw, high_kv8).status == TreeEvictLutStatus::Uncalibrated,
          "4.05bpw INT8 KV is outside the measured FP16-KV LUT envelope");
    auto high_stale = high;
    high_stale.placement_fp ^= 1;
    check(uka::tree_evict_assess_lut(TreeEvictSet::Qwen125BExl3_4bpw, high_stale).status == TreeEvictLutStatus::Uncalibrated,
          "4.05bpw placement fingerprint changes are not silently accepted");
    auto unknown = qwen125_exl3(0.0);
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, unknown).status == TreeEvictLutStatus::Uncalibrated,
          "unknown EXL3 bitrate is explicitly uncalibrated");
    auto custom_placement = qwen125_exl3(2.18, 400, true);
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, custom_placement).status == TreeEvictLutStatus::Uncalibrated,
          "unmeasured hot-expert placement is explicitly uncalibrated");
    auto stale_placement = low;
    stale_placement.placement_fp ^= 1;
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, stale_placement).status == TreeEvictLutStatus::Uncalibrated,
          "same-size but different placement fingerprint is detected as stale");

    const auto gguf35 = qwen35_all_hot();
    check(uka::tree_evict_assess_lut(TreeEvictSet::Qwen35BAllHot, gguf35).status == TreeEvictLutStatus::Exact,
          "35B-A3B all-hot GGUF exact LUT selection remains exact");
    check(uka::tree_evict_assess_lut(TreeEvictSet::Compact, gguf35).status == TreeEvictLutStatus::Mismatch,
          "35B GGUF is not accepted by the 125B EXL3 LUT");
    auto partial35 = gguf35;
    partial35.hot_per_layer = 128;
    check(uka::tree_evict_assess_lut(TreeEvictSet::Qwen35BAllHot, partial35).status == TreeEvictLutStatus::Mismatch,
          "35B LUT rejects partial rather than all-hot placement");
}

void test_35b_width_and_depth() {
    unsetenv("UKA_TREE_EVICT_ALLOW_N1");
    constexpr auto set = TreeEvictSet::Qwen35BAllHot;
    const auto budgets = uka::tree_evict_nodes(set);
    check(budgets.front() == 1 && budgets.back() == 16, "35B covers one to sixteen verify rows");

    // One initialized draft position can provide many siblings, even when a
    // target budget is wider than the draft checkpoint's entire block.
    DForkCands row{};
    row.n = uka::kMaxBranch;
    for (int i = 0; i < row.n; ++i) {
        row.toks[i] = 100 + i;
        row.probs[i] = 0.001f;
    }
    DForkTreeBuilder builder;
    const auto low = uka::tree_evict_select(500, 0, 16, &row, builder, false, set, false, 1);
    check(low.nodes == 1, "35B low confidence selects serial decode");
    setenv("UKA_TREE_EVICT_ALLOW_N1", "0", 1);
    const auto no_fallback = uka::tree_evict_select(500, 0, 16, &row, builder, false, set, false, 1);
    check(no_fallback.nodes == 2 && no_fallback.spec.n_nodes == 2,
          "35B N=1 opt-out uses only initialized draft positions");
    unsetenv("UKA_TREE_EVICT_ALLOW_N1");
}

} // namespace

int main() {
    test_default_on_envs();
    test_candidate_sets();
    test_n1_cost();
    test_low_confidence_selects_n1();
    test_medium_high_confidence_selects_tree();
    test_opt_in_off_invariance();
    test_min_nodes_and_expect_scale();
    test_lut_profile_matching();
    test_35b_width_and_depth();
    std::printf("tree-evict-n1: all tests passed\n");
    return 0;
}
