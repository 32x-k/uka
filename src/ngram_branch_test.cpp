#include "uka/ngram_branch.hpp"

#include "uka/dforktree.hpp"
#include "uka/tree_evict_select.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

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

uka::TreeSpec chain_tree(int depth = 7) {
    std::vector<uka::DForkCands> rows(depth);
    for (int i = 0; i < depth; ++i) {
        rows[i].n = 1;
        rows[i].toks[0] = 100 + i;
        rows[i].probs[0] = 0.4f;
    }
    uka::DForkTreeParams params;
    params.max_nodes = depth;
    params.beam_width = depth;
    uka::DForkTreeBuilder builder(params);
    uka::TreeSpec tree;
    builder.build(99, 20, rows.data(), depth, tree);
    if (!uka::tree_spec_validate(tree)) fail("chain fixture validates");
    return tree;
}

uka::TreeSpec root_only_tree() {
    uka::TreeSpec tree{};
    tree.n_nodes = 1;
    tree.base_pos = 20;
    tree.tokens[0] = 99;
    tree.parent[0] = -1;
    tree.ancestor_mask[0] = 1;
    tree.position_ids[0] = 20;
    tree.path_indices[0] = 0;
    for (int j = 0; j < uka::kTreeConvTaps - 1; ++j)
        tree.conv_src[0][j] = j - (uka::kTreeConvTaps - 1);
    tree.conv_src[0][uka::kTreeConvTaps - 1] = 0;
    tree.valid_mask = tree.leaf_mask = tree.spine_mask = 1;
    return tree;
}

uka::NgramBranchLookup lookup_two(int32_t first = 900, int32_t second = 901) {
    uka::NgramBranchLookup lookup;
    lookup.match_len = 4;
    lookup.n = 2;
    lookup.tokens[0].token = first;
    lookup.tokens[0].confidence = 0.70f;
    lookup.tokens[0].count = 7;
    lookup.tokens[1].token = second;
    lookup.tokens[1].confidence = 0.20f;
    lookup.tokens[1].count = 2;
    return lookup;
}

uka::NgramBranchLookup chain_lookup(const std::vector<int32_t>& tokens, int32_t match_len) {
    uka::NgramBranchLookup lookup;
    lookup.match_len = match_len;
    lookup.chain_len = std::min<int32_t>(tokens.size(), uka::kNgramBranchMaxChain);
    lookup.n = std::min(lookup.chain_len, uka::kNgramBranchMaxSuggestions);
    const float confidence = match_len >= 6 ? 0.88f : 0.75f;
    for (int32_t i = 0; i < lookup.chain_len; ++i) {
        lookup.chain[i].token = tokens[static_cast<size_t>(i)];
        lookup.chain[i].confidence = confidence;
        lookup.chain[i].count = 1;
        if (i < uka::kNgramBranchMaxSuggestions) lookup.tokens[i] = lookup.chain[i];
    }
    return lookup;
}

uka::TreeSpec branching_tree() {
    std::vector<uka::DForkCands> rows(6);
    rows[0].n = 3;
    rows[0].toks[0] = 100;
    rows[0].probs[0] = 0.45f;
    rows[0].toks[1] = 200;
    rows[0].probs[1] = 0.35f;
    rows[0].toks[2] = 300;
    rows[0].probs[2] = 0.10f;
    for (int i = 1; i < 6; ++i) {
        rows[i].n = 1;
        rows[i].toks[0] = 100 + i;
        rows[i].probs[0] = 0.35f;
    }
    uka::DForkTreeParams params;
    params.max_nodes = 7;
    params.beam_width = 7;
    uka::DForkTreeBuilder builder(params);
    uka::TreeSpec tree;
    builder.build(99, 20, rows.data(), static_cast<int32_t>(rows.size()), tree);
    if (!uka::tree_spec_validate(tree)) fail("branching fixture validates");
    return tree;
}

bool has_chain(const uka::TreeSpec& tree, const std::vector<int32_t>& tokens) {
    int node = 0;
    for (const int32_t token : tokens) {
        int next = -1;
        for (int child = 1; child < tree.n_nodes; ++child) {
            if (tree.parent[child] == node && tree.tokens[child] == token) {
                next = child;
                break;
            }
        }
        if (next < 0) return false;
        node = next;
    }
    return true;
}

int chain_terminal_depth(const uka::TreeSpec& tree, const std::vector<int32_t>& tokens) {
    int node = 0;
    for (const int32_t token : tokens) {
        int next = -1;
        for (int child = 1; child < tree.n_nodes; ++child) {
            if (tree.parent[child] == node && tree.tokens[child] == token) {
                next = child;
                break;
            }
        }
        if (next < 0) return -1;
        node = next;
    }
    return tree.depth[node];
}

int count_root_children(const uka::TreeSpec& tree, int32_t token) {
    int count = 0;
    for (int i = 1; i < tree.n_nodes; ++i)
        if (tree.parent[i] == 0 && tree.tokens[i] == token) ++count;
    return count;
}

bool has_token(const uka::TreeSpec& tree, int32_t token) {
    for (int i = 0; i < tree.n_nodes; ++i)
        if (tree.tokens[i] == token) return true;
    return false;
}

void env_defaults() {
    unsetenv("UKA_NGRAM_BRANCH");
    unsetenv("UKA_NGRAM_V2");
    unsetenv("UKA_NGRAM_MIN_MATCH");
    unsetenv("UKA_NGRAM_MAX_NODES");
    unsetenv("UKA_NGRAM_CONF_THRESH");
    unsetenv("UKA_NGRAM_SPLIT_MATCH");
    const auto off = uka::NgramBranchParams::from_env();
    check(!off.enabled && !off.v2 && off.min_match == 4 && off.max_nodes == 2 &&
          approx(off.conf_thresh, 0.55, 1e-6), "N-gram branch defaults to isolated off config");
    setenv("UKA_NGRAM_BRANCH", "1", 1);
    setenv("UKA_NGRAM_MIN_MATCH", "99", 1);
    setenv("UKA_NGRAM_MAX_NODES", "99", 1);
    setenv("UKA_NGRAM_CONF_THRESH", "0.42", 1);
    const auto on = uka::NgramBranchParams::from_env();
    check(on.enabled && !on.v2 && on.min_match == uka::NgramBranchIndex::kMaxOrder &&
          on.max_nodes == uka::kNgramBranchMaxSuggestions && approx(on.conf_thresh, 0.42, 1e-6),
          "N-gram branch env parsing and clamps");
    unsetenv("UKA_NGRAM_BRANCH");
    unsetenv("UKA_NGRAM_MIN_MATCH");
    unsetenv("UKA_NGRAM_MAX_NODES");
    unsetenv("UKA_NGRAM_CONF_THRESH");
    setenv("UKA_NGRAM_V2", "1", 1);
    const auto v2 = uka::NgramBranchParams::from_env();
    check(v2.enabled && v2.v2 && v2.min_match == 5 && v2.split_match == 6,
          "UKA_NGRAM_V2=1 enables isolated v2 defaults");
    setenv("UKA_NGRAM_V2", "0", 1);
    const auto v2_off = uka::NgramBranchParams::from_env();
    check(!v2_off.enabled && !v2_off.v2 && v2_off.min_match == 4,
          "UKA_NGRAM_V2=0 leaves the legacy path unchanged");
    unsetenv("UKA_NGRAM_V2");
    unsetenv("UKA_NGRAM_SPLIT_MATCH");
}

void index_lookup() {
    uka::NgramBranchIndex index(4);
    const std::vector<int32_t> first{1, 2, 3, 4, 5, 9, 1, 2};
    const std::vector<int32_t> second{3, 4, 5, 9, 1, 2, 3, 4, 6};
    index.append_tokens(first.data(), first.size());
    index.append_tokens(second.data(), second.size());
    const int32_t context[] = {1, 2, 3, 4};
    const auto result = index.lookup(context, 4, 2);
    check(result.match_len == 4 && result.n == 2, "incremental 4-gram lookup match");
    check(result.tokens[0].token == 5 && result.tokens[0].count == 2 &&
          approx(result.tokens[0].confidence, 2.0 / 3.0, 1e-6),
          "successor frequency ordering and confidence");
    check(result.tokens[1].token == 6 && result.tokens[1].count == 1,
          "second branch successor");
    const int32_t short_context[] = {2, 3, 4};
    check(index.lookup(short_context, 3, 2).match_len == 0, "short context does not match");
    const int32_t unknown[] = {7, 8, 9, 10};
    check(index.lookup(unknown, 4, 2).n == 0, "unknown context does not match");
}

void injection_gating_and_cap() {
    uka::NgramBranchParams params;
    params.enabled = true;
    const auto lookup = lookup_two();

    uka::TreeSpec off_tree = chain_tree();
    const uka::TreeSpec before = off_tree;
    uka::NgramBranchParams off;
    uka::NgramBranchInjectionStats stats;
    check(!ngram_branch_inject(off_tree, lookup, 0.0f, off, &stats) &&
          std::memcmp(&off_tree, &before, sizeof(uka::TreeSpec)) == 0,
          "UKA_NGRAM_BRANCH default-off tree is bit-identical");

    uka::TreeSpec high_tree = chain_tree();
    check(!ngram_branch_inject(high_tree, lookup, 0.55f, params, &stats) &&
          std::memcmp(&high_tree, &before, sizeof(uka::TreeSpec)) == 0,
          "confidence 0.55 gates injection off");

    uka::TreeSpec tree = chain_tree();
    check(ngram_branch_inject(tree, lookup, 0.54f, params, &stats),
          "confidence below 0.55 injects branches");
    check(stats.injected == 2 && stats.replaced == 2 && stats.appended == 0,
          "full tree replaces exactly two weakest leaves");
    check(tree.n_nodes == 8 && tree.n_nodes <= uka::kNgramBranchMaxTreeNodes,
          "injection preserves hard node cap N <= 8");
    check(uka::tree_spec_validate(tree), "injected tree validates structurally");
    check(count_root_children(tree, 900) == 1 && count_root_children(tree, 901) == 1,
          "injected successors become root branches");
    check(!has_token(tree, 106) && !has_token(tree, 105),
          "lowest cumulative-probability tail leaves are replaced");
    bool injected_spine_clear = true;
    for (int i = 1; i < tree.n_nodes; ++i)
        if ((tree.tokens[i] == 900 || tree.tokens[i] == 901) && (tree.spine_mask & (1u << i)))
            injected_spine_clear = false;
    check(injected_spine_clear, "injected branches are not marked as drafter spine nodes");
}

void injection_merges_and_root_fallback() {
    uka::NgramBranchParams params;
    params.enabled = true;
    uka::NgramBranchInjectionStats stats;

    uka::TreeSpec tree = chain_tree();
    auto lookup = lookup_two(100, 900);
    check(ngram_branch_inject(tree, lookup, 0.1f, params, &stats),
          "duplicate root sequence still permits novel branch");
    check(stats.merged == 1 && stats.injected == 1 && count_root_children(tree, 100) == 1,
          "duplicate root token sequence is merged not duplicated");
    check(uka::tree_spec_validate(tree) && tree.n_nodes == 8,
          "merged injection tree remains valid and capped");

    uka::TreeSpec root = root_only_tree();
    lookup = lookup_two();
    check(ngram_branch_inject(root, lookup, 0.0f, params, &stats),
          "N=1 EVICT fallback can receive N-gram branches");
    check(stats.appended == 2 && stats.replaced == 0 && root.n_nodes == 3 &&
          uka::tree_spec_validate(root),
          "empty node budget is appended without exceeding cap");
}

void v2_index_lookup() {
    uka::NgramBranchIndex index(5);
    const std::vector<int32_t> history{
        70, 1, 2, 3, 4, 5, 10, 11, 12, 13,
        80, 1, 2, 3, 4, 5, 20, 21, 22, 23,
        90, 1, 2, 3, 4, 5, 30, 31, 32, 33,
    };
    index.append_tokens(history.data(), history.size());

    const int32_t long_context[] = {80, 1, 2, 3, 4, 5};
    const auto longer = index.lookup_chain(long_context, 6);
    check(longer.match_len == 6 && longer.occurrence_end == 15,
          "v2 lookup prefers the longest suffix match over recency");
    check(longer.chain_len == 7 && longer.chain[0].token == 20 &&
          longer.chain[1].token == 21 && longer.chain[2].token == 22 &&
          longer.chain[3].token == 23,
          "v2 lookup returns the matched occurrence continuation chain");
    check(approx(longer.chain[0].confidence, 0.88, 1e-6),
          "match length six receives the high EVICT-protection confidence");

    const int32_t tie_context[] = {1, 2, 3, 4, 5};
    const auto latest = index.lookup_chain(tie_context, 5);
    check(latest.match_len == 5 && latest.occurrence_end == 25,
          "equal-length v2 hits prefer the latest occurrence");
    check(latest.chain_len == 4 && latest.chain[0].token == 30 &&
          latest.chain[1].token == 31 && latest.chain[2].token == 32 &&
          latest.chain[3].token == 33,
          "latest equal-length hit supplies its own continuation");
    check(approx(latest.chain[0].confidence, 0.75, 1e-6),
          "match length five receives the base EVICT-protection confidence");
    const int32_t short_context[] = {2, 3, 4, 5};
    check(index.lookup_chain(short_context, 4).match_len == 0,
          "v2 lookup rejects contexts shorter than the minimum order");

    uka::NgramBranchIndex long_index(5);
    std::vector<int32_t> quote(2100);
    for (size_t i = 0; i < quote.size(); ++i)
        quote[i] = static_cast<int32_t>(10000 + static_cast<int32_t>((i * 37) % 18000));
    for (size_t i = 5; i < quote.size(); ++i) quote[i] = static_cast<int32_t>(20000 + i);
    const std::vector<int32_t> continuation{31000, 31001, 31002, 31003, 31004, 31005, 31006};
    std::vector<int32_t> long_history = quote;
    long_history.insert(long_history.end(), continuation.begin(), continuation.end());
    long_index.append_tokens(long_history.data(), long_history.size());
    const auto full = long_index.lookup_chain(quote.data(), quote.size());
    check(full.match_len == static_cast<int32_t>(quote.size()) &&
          full.chain_len == 7 && full.chain[0].token == 31000,
          "v2 lookup is not truncated to a 2048-token context window");

    uka::NgramBranchIndex distant_index(5);
    std::vector<int32_t> distant_history{
        400, 1, 2, 3, 4, 5, 600, 601, 602, 603,
    };
    for (int32_t i = 0; i < 2500; ++i) distant_history.push_back(20000 + i);
    distant_index.append_tokens(distant_history.data(), distant_history.size());
    const int32_t distant_context[] = {1, 2, 3, 4, 5};
    const auto distant = distant_index.lookup_chain(distant_context, 5);
    check(distant.match_len == 5 && distant.occurrence_end == 5 &&
          distant.chain_len == 7 && distant.chain[0].token == 600,
          "v2 lookup searches occurrences outside the latest 2048 tokens");
}

void v2_mode_a_chain_extension() {
    uka::NgramBranchParams params;
    params.enabled = true;
    params.v2 = true;
    params.min_match = 5;
    params.split_match = 6;
    const std::vector<int32_t> chain{200, 900, 901, 902, 903, 904, 905};
    const auto lookup = chain_lookup(chain, 5);

    uka::TreeSpec tree = branching_tree();
    uka::NgramBranchInjectionStats stats;
    check(ngram_branch_inject(tree, lookup, 1.0f, params, &stats),
          "mode A fires without any DFlash confidence gate");
    check(stats.mode == 1 && stats.chain_nodes == 7 && stats.appended == 6 && stats.replaced > 0,
          "mode A extends the matching top-two node and prunes for the hard cap");
    check(tree.n_nodes == 8 && tree.n_nodes <= uka::kNgramBranchMaxTreeNodes,
          "mode A keeps the total node count at the N=8 hard cap");
    check(uka::tree_spec_validate(tree), "mode A reconstructed tree validates");
    check(has_chain(tree, chain) && chain_terminal_depth(tree, chain) == 7,
          "mode A installs a seven-deep straight N-gram chain");
    int terminal = -1;
    for (int i = 1; i < tree.n_nodes; ++i)
        if (tree.tokens[i] == 905) terminal = i;
    check(terminal > 0 && approx(tree.score[terminal], 7.0 * std::log(0.75), 1e-5),
          "mode A chain carries non-decayed per-node confidence 0.75");
}

void v2_mode_b_strong_split() {
    uka::NgramBranchParams params;
    params.enabled = true;
    params.v2 = true;
    params.min_match = 5;
    params.split_match = 6;
    const std::vector<int32_t> chain{900, 901, 902, 903, 904, 905, 906};
    const auto lookup = chain_lookup(chain, 6);

    uka::TreeSpec tree = chain_tree();
    uka::NgramBranchInjectionStats stats;
    check(ngram_branch_inject(tree, lookup, 1.0f, params, &stats),
          "mode B fires for a strong mismatch without consulting DFlash confidence");
    check(stats.mode == 2 && stats.chain_nodes == 4 && stats.appended == 4,
          "mode B installs the four-node N-gram chain partition");
    check(tree.n_nodes == 8 && tree.n_nodes <= uka::kNgramBranchMaxTreeNodes,
          "mode B exactly uses but never exceeds the N=8 hard cap");
    check(uka::tree_spec_validate(tree), "mode B reconstructed tree validates");
    check(has_chain(tree, {900, 901, 902, 903}),
          "mode B lays out c[0..3] as a root-chain");
    check(has_token(tree, 100) && has_token(tree, 101) && has_token(tree, 102) &&
          !has_token(tree, 103),
          "mode B retains only the top DFlash partition inside the fixed N=8 frame");
    int terminal = -1;
    for (int i = 1; i < tree.n_nodes; ++i)
        if (tree.tokens[i] == 903) terminal = i;
    check(terminal > 0 && approx(tree.score[terminal], 4.0 * std::log(0.88), 1e-5),
          "mode B chain carries non-decayed per-node confidence 0.88");
}

void v2_evict_protection_and_exclusive_accounting() {
    unsetenv("UKA_TREE_EVICT_EXPECT_SCALE");
    std::vector<uka::DForkCands> rows(7);
    for (int i = 0; i < 7; ++i) {
        rows[i].n = 1;
        rows[i].toks[0] = 100 + i;
        rows[i].probs[0] = 0.20f;
    }
    uka::DForkTreeParams builder_params;
    builder_params.max_nodes = 7;
    builder_params.beam_width = 7;
    uka::DForkTreeBuilder builder(builder_params);

    uka::NgramBranchParams params;
    params.enabled = true;
    params.v2 = true;
    params.min_match = 5;
    params.split_match = 6;
    const std::vector<int32_t> chain{100, 900, 901, 902, 903, 904, 905};
    const auto lookup = chain_lookup(chain, 5);

    const auto baseline = uka::tree_evict_candidate_choice(
        99, 0, 8, rows.data(), builder, false, uka::TreeEvictSet::Compact, false, 7);
    const auto protected_choice = uka::tree_evict_candidate_choice(
        99, 0, 8, rows.data(), builder, false, uka::TreeEvictSet::Compact, false, 7,
        &lookup, &params);
    check(!baseline.ngram_injected && baseline.expected < 1.30,
          "EVICT baseline expectation stays low without v2 injection");
    check(protected_choice.ngram_injected && protected_choice.ngram_stats.mode == 1,
          "EVICT candidate evaluation applies v2 injection inside the N=8 candidate");
    check(protected_choice.expected > 3.4,
          "high-confidence injected chain is not treated as low-probability EVICT mass");
    check(uka::tree_spec_validate(protected_choice.spec) &&
          protected_choice.spec.n_nodes <= uka::kNgramBranchMaxTreeNodes,
          "EVICT-protected injected candidate remains valid and capped");

    const int32_t preds[] = {100, 900, 901, 902, 903, 904, 905, 906};
    const int32_t baseline_keep = uka::ngram_branch_baseline_accepted(
        protected_choice.pre_ngram_spec, preds, 8);
    check(baseline_keep == 2 && 8 - baseline_keep == 6,
          "exclusive accounting counts only accepted tokens unreachable in the baseline tree");
}

void latency_benchmark() {
    constexpr size_t count = 256 * 1024;
    std::vector<int32_t> history(count);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < count; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        history[i] = static_cast<int32_t>((rng >> 11) % 200000) + 1;
    }

    uka::NgramBranchIndex index(4);
    const auto build0 = Clock::now();
    index.append_tokens(history.data(), history.size());
    const auto build1 = Clock::now();

    int32_t sink = 0;
    for (int i = 0; i < 512; ++i) {
        const size_t pos = 4 + (static_cast<size_t>(i) * 7919) % (count - 5);
        const auto r = index.lookup(history.data() + pos - 4, 4, 2);
        sink += r.n > 0 ? r.tokens[0].token : 0;
    }

    constexpr int trials = 3000;
    std::vector<double> samples;
    samples.reserve(trials);
    int hits = 0;
    for (int i = 0; i < trials; ++i) {
        const size_t pos = 4 + (static_cast<size_t>(i) * 7919) % (count - 5);
        const auto t0 = Clock::now();
        const auto r = index.lookup(history.data() + pos - 4, 4, 2);
        const auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        hits += r.n > 0;
        sink += r.n > 0 ? r.tokens[0].token : 0;
    }
    std::sort(samples.begin(), samples.end());
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    const double median = samples[samples.size() / 2];
    const double p99 = samples[static_cast<size_t>(samples.size() * 0.99)];
    const double append_us = std::chrono::duration<double, std::micro>(build1 - build0).count();
    std::printf("256K tokens: append %.1f us total (%.3f us/token), lookup mean %.3f us, "
                "median %.3f us, p99 %.3f us, max %.3f us (%d/%d hits, sink=%d)\n",
                append_us, append_us / count, mean, median, p99, samples.back(), hits, trials, sink);
    check(hits == trials, "256K diverse-history lookups hit the index");
    check(p99 < 500.0, "256K lookup p99 latency below 0.5 ms");
}

} // namespace

int main() {
    env_defaults();
    index_lookup();
    injection_gating_and_cap();
    injection_merges_and_root_fallback();
    v2_index_lookup();
    v2_mode_a_chain_extension();
    v2_mode_b_strong_split();
    v2_evict_protection_and_exclusive_accounting();
    latency_benchmark();
    std::puts("ngram-branch: all tests passed");
    return 0;
}
