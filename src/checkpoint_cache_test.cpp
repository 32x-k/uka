// CPU unit test for the Single-Sequence Checkpoint Cache store core
// (include/uka/checkpoint_cache.hpp): prefix matching policy, LRU eviction
// under RAM/slot budgets, and metadata invariants. No GPU required.
#include "uka/checkpoint_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using uka::CheckpointBlob;
using uka::CheckpointStore;
using uka::SequenceCheckpoint;
using uka::ckpt_hash_tokens;

void check(bool ok, const char* description) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

SequenceCheckpoint make_ckpt(const std::string& key, std::vector<int32_t> tokens,
                             size_t blob_bytes = 0, int32_t hint = -1) {
    SequenceCheckpoint ck;
    ck.key = key;
    ck.tokens = std::move(tokens);
    ck.cur_pos = static_cast<int>(ck.tokens.size());
    ck.ple_prev[0] = 11;
    ck.ple_prev[1] = 22;
    ck.next_token_hint = hint;
    if (blob_bytes > 0) {
        CheckpointBlob b;
        b.name = "kv[0]";
        b.bytes.assign(blob_bytes, 0xAB);
        ck.blobs.push_back(std::move(b));
    }
    return ck;
}

void test_roundtrip_and_metadata() {
    CheckpointStore store;
    auto ck = make_ckpt("k1", {1, 2, 3, 4}, 100);
    check(store.put(ck), "put accepted");
    check(store.size() == 1, "one slot");
    check(store.total_bytes() == 100 + 4 * sizeof(int32_t), "byte accounting");

    const SequenceCheckpoint* got = store.find("k1");
    check(got != nullptr, "find hit");
    check(got->tokens == std::vector<int32_t>({1, 2, 3, 4}), "tokens preserved");
    check(got->cur_pos == 4, "cur_pos preserved");
    check(got->ple_prev[0] == 11 && got->ple_prev[1] == 22, "ple_prev preserved");
    check(got->decode_index_valid, "decode_index_valid preserved");
    check(!got->had_vision, "had_vision preserved");
    check(got->blobs.size() == 1 && got->blobs[0].bytes.size() == 100 &&
          got->blobs[0].bytes[42] == 0xAB, "blob bytes intact");
    check(store.find("nope") == nullptr, "find miss");

    // Incoherent metadata is rejected.
    auto bad = make_ckpt("bad", {1, 2, 3});
    bad.cur_pos = 9;
    check(!store.put(bad), "tokens.size() != cur_pos rejected");
    bad.cur_pos = -1;
    check(!store.put(bad), "negative cur_pos rejected");

    // Same-key replace updates accounting and content.
    auto ck2 = make_ckpt("k1", {1, 2, 3, 4, 5}, 50);
    check(store.put(ck2), "replace accepted");
    check(store.size() == 1, "replace keeps one slot");
    check(store.total_bytes() == 50 + 5 * sizeof(int32_t), "replace byte accounting");
    check(store.find("k1")->tokens.size() == 5, "replace content updated");

    check(store.erase("k1"), "erase hit");
    check(!store.erase("k1"), "erase miss");
    check(store.total_bytes() == 0, "erase byte accounting");
}

void test_prefix_match() {
    CheckpointStore store;
    store.put(make_ckpt("short", {10, 20}));
    store.put(make_ckpt("long", {10, 20, 30, 40, 50}));
    store.put(make_ckpt("diverge", {10, 99, 30}));
    store.put(make_ckpt("other", {7, 8}));

    const std::vector<int32_t> prompt{10, 20, 30, 40, 50, 60, 70};
    size_t hit = 0;
    const SequenceCheckpoint* best = store.best_prefix_match(prompt, hit);
    check(best != nullptr && best->key == "long" && hit == 5,
          "longest prefix checkpoint wins");

    // Prompt shorter than every checkpoint -> no match.
    const std::vector<int32_t> tiny{10};
    check(store.best_prefix_match(tiny, hit) == nullptr && hit == 0,
          "checkpoint longer than prompt cannot match");

    // Prompt with no common prefix -> no match.
    const std::vector<int32_t> alien{1, 2, 3};
    check(store.best_prefix_match(alien, hit) == nullptr && hit == 0, "no prefix -> no match");

    // Exact-length match requires a next-token hint; without one the shorter
    // usable checkpoint is picked instead.
    store.put(make_ckpt("exact_nohint", {10, 20, 30, 40, 50, 60, 70}));
    best = store.best_prefix_match(prompt, hit);
    check(best != nullptr && best->key == "long" && hit == 5,
          "exact-length checkpoint without hint is skipped");

    auto hinted = make_ckpt("exact_hint", {10, 20, 30, 40, 50, 60, 70});
    hinted.next_token_hint = 4242;
    store.put(hinted);
    best = store.best_prefix_match(prompt, hit);
    check(best != nullptr && best->key == "exact_hint" && hit == 7 &&
          best->next_token_hint == 4242,
          "exact-length checkpoint with hint matches");

    // Vision-built checkpoints never match text prompts.
    CheckpointStore vs;
    auto vis = make_ckpt("vis", {1, 2, 3});
    vis.had_vision = true;
    vs.put(vis);
    check(vs.best_prefix_match(std::vector<int32_t>{1, 2, 3, 4}, hit) == nullptr && hit == 0,
          "had_vision checkpoint excluded");

    // Empty token checkpoint never matches.
    CheckpointStore es;
    es.put(make_ckpt("empty", {}));
    check(es.best_prefix_match(std::vector<int32_t>{5}, hit) == nullptr && hit == 0,
          "empty checkpoint excluded");

    // Diagnostic overlap follows compressed radix edges even when the prompt
    // diverges inside an edge or is shorter than the stored checkpoint.
    check(store.longest_prefix_overlap({10, 20, 30, 40, 50, 60, 70, 8}) == 7,
          "diagnostic overlap reaches deepest stored prefix");
    check(store.longest_prefix_overlap({10, 20, 77}) == 2,
          "diagnostic overlap stops at first divergent token");
    check(store.longest_prefix_overlap({10}) == 1,
          "diagnostic overlap covers a prompt shorter than checkpoints");
    check(store.longest_prefix_overlap({7}) == 1,
          "diagnostic overlap covers a branch sharing only one token");
}

void test_budget_from_env() {
    size_t parsed = 0;
    check(CheckpointStore::parse_size_value("32", parsed) && parsed == 32,
          "decimal budget parse");
    check(!CheckpointStore::parse_size_value("", parsed) &&
          !CheckpointStore::parse_size_value("-1", parsed) &&
          !CheckpointStore::parse_size_value("12x", parsed),
          "invalid budget values rejected");

    unsetenv("UKA_PREFIX_CHECKPOINT_SLOTS");
    unsetenv("UKA_CKPT_MAX_SLOTS");
    unsetenv("UKA_PREFIX_CHECKPOINT_MAX_MB");
    unsetenv("UKA_CKPT_MAX_MB");
    CheckpointStore::BudgetConfig budget = CheckpointStore::budget_from_env();
    check(budget.max_slots == 32 && budget.max_bytes == (size_t(8) << 30),
          "default checkpoint budget is 32 slots within 8 GiB");

    setenv("UKA_CKPT_MAX_SLOTS", "9", 1);
    budget = CheckpointStore::budget_from_env();
    check(budget.max_slots == 9, "legacy slot override");
    setenv("UKA_PREFIX_CHECKPOINT_SLOTS", "5", 1);
    budget = CheckpointStore::budget_from_env();
    check(budget.max_slots == 5, "preferred slot override wins");
    setenv("UKA_PREFIX_CHECKPOINT_SLOTS", "0", 1);
    budget = CheckpointStore::budget_from_env();
    check(budget.max_slots == 0, "zero slot override disables checkpoint RAM store");
    setenv("UKA_CKPT_MAX_MB", "64", 1);
    budget = CheckpointStore::budget_from_env();
    check(budget.max_bytes == size_t(64) << 20, "legacy MiB budget override");

    unsetenv("UKA_PREFIX_CHECKPOINT_SLOTS");
    unsetenv("UKA_CKPT_MAX_SLOTS");
    unsetenv("UKA_PREFIX_CHECKPOINT_MAX_MB");
    unsetenv("UKA_CKPT_MAX_MB");
}

void test_auto_branch_compaction() {
    CheckpointStore chain(1u << 30, 8);
    chain.put(make_ckpt("auto:turn1", {1, 2}, 0, 50));
    chain.put(make_ckpt("auto:turn2", {1, 2, 3}, 0, 51));
    check(chain.size() == 1 && chain.find("auto:turn1") == nullptr &&
          chain.find("auto:turn2") != nullptr,
          "auto same-branch extension replaces unproven ancestor");
    // The surviving checkpoint has now been hit once through find(); a single
    // hit does not protect a per-turn tail from the next same-branch update.
    chain.put(make_ckpt("auto:turn3", {1, 2, 3, 4}, 0, 52));
    check(chain.size() == 1 && chain.find("auto:turn2") == nullptr &&
          chain.find("auto:turn3") != nullptr,
          "single-hit tail checkpoint remains compactable");

    CheckpointStore proven(1u << 30, 8);
    proven.put(make_ckpt("auto:shared", {1, 2}));
    size_t hit = 0;
    check(proven.best_prefix_match({1, 2, 77}, hit) != nullptr && hit == 2,
          "first shared-prefix hit");
    check(proven.best_prefix_match({1, 2, 78}, hit) != nullptr && hit == 2,
          "second shared-prefix hit");
    proven.put(make_ckpt("auto:extension", {1, 2, 3}));
    check(proven.size() == 2 && proven.find("auto:shared") != nullptr &&
          proven.find("auto:extension") != nullptr,
          "multiple-hit shared prefix is not compacted");

    CheckpointStore boundary_store(1u << 30, 8);
    auto boundary = make_ckpt("auto:boundary", {1, 2});
    boundary.alignment_boundary = true;
    boundary_store.put(boundary);
    boundary_store.put(make_ckpt("auto:tail", {1, 2, 3}));
    check(boundary_store.size() == 2 && boundary_store.find("auto:boundary") != nullptr,
          "aligned boundary checkpoint survives same-branch tail compaction");

    CheckpointStore fixed_store(1u << 30, 8);
    auto fixed = make_ckpt("auto:fixed", {1, 2});
    fixed.fixed_prefix_boundary = true;
    fixed_store.put(fixed);
    fixed_store.put(make_ckpt("auto:fixed-tail", {1, 2, 3}));
    check(fixed_store.size() == 2 && fixed_store.find("auto:fixed") != nullptr,
          "fixed-prefix boundary checkpoint survives same-branch tail compaction");

    CheckpointStore decode_store(1u << 30, 8);
    auto decode_tail = make_ckpt("auto:decode", {1, 2});
    decode_tail.decode_produced = true;
    decode_store.put(decode_tail);
    decode_store.put(make_ckpt("auto:decode-tail", {1, 2, 3}));
    check(decode_store.size() == 1 && decode_store.find("auto:decode") == nullptr &&
          decode_store.find("auto:decode-tail") != nullptr,
          "unproven post-decode tail follows same-branch compaction policy");

    CheckpointStore named(1u << 30, 8);
    named.put(make_ckpt("named-base", {1, 2}));
    named.put(make_ckpt("named-ext", {1, 2, 3}));
    check(named.size() == 2, "explicitly named checkpoints are not compacted implicitly");
}

void test_hit_protected_eviction() {
    CheckpointStore store(1u << 30, 4);
    store.put(make_ckpt("shared", {1}));
    size_t hit = 0;
    check(store.best_prefix_match({1, 90}, hit) != nullptr && hit == 1,
          "first eviction-protection hit");
    check(store.best_prefix_match({1, 91}, hit) != nullptr && hit == 1,
          "second eviction-protection hit");
    check(store.total_hits() == 2 && store.protected_slots() == 1,
          "resident hit statistics track protected prefix");

    store.put(make_ckpt("single-a", {2}));
    store.put(make_ckpt("single-b", {3}));
    store.put(make_ckpt("single-c", {4}));
    check(store.size() == 4, "slot cap filled before eviction");
    store.put(make_ckpt("single-d", {5}));
    check(store.size() == 4 && store.find("shared") != nullptr &&
          store.find("single-a") == nullptr,
          "multiple-hit shared prefix survives single-shot eviction");
    store.put(make_ckpt("single-e", {6}));
    check(store.size() == 4 && store.find("shared") != nullptr &&
          store.find("single-b") == nullptr,
          "LRU order still applies among unprotected checkpoints");

    CheckpointStore hard_cap(1u << 30, 2);
    hard_cap.put(make_ckpt("p1", {10}));
    hard_cap.put(make_ckpt("p2", {11}));
    check(hard_cap.best_prefix_match({10, 99}, hit) != nullptr &&
          hard_cap.best_prefix_match({10, 98}, hit) != nullptr &&
          hard_cap.best_prefix_match({11, 99}, hit) != nullptr &&
          hard_cap.best_prefix_match({11, 98}, hit) != nullptr,
          "all residents can become hit-protected");
    hard_cap.put(make_ckpt("p3", {12}));
    check(hard_cap.size() == 2,
          "hard slot cap is enforced even when every resident is protected");
}

void test_lru_eviction() {
    // Byte-budget eviction: 300-byte store, three 120-byte checkpoints.
    CheckpointStore store(300, 64);
    store.put(make_ckpt("a", {1}, 120));
    store.put(make_ckpt("b", {2}, 120));
    store.put(make_ckpt("c", {3}, 120));
    check(store.size() == 2, "byte budget evicts to fit");
    check(store.find("a") == nullptr, "oldest evicted first");
    // Touches "c" then "b", so "b" becomes most-recently-used.
    check(store.find("c") && store.find("b"), "newest survive");

    // Recency: "c" is now the LRU victim for the next insert.
    store.put(make_ckpt("d", {4}, 120));
    check(store.find("c") == nullptr, "least-recently-used evicted");
    check(store.find("b") && store.find("d"), "touched entry survives");

    // Oversized checkpoint is rejected without evicting residents.
    check(!store.put(make_ckpt("huge", {9}, 500)), "oversized rejected");
    check(store.size() == 2, "rejection does not evict");
    check(store.find("b") && store.find("d"), "residents intact");

    // Slot cap eviction.
    CheckpointStore slots(1u << 30, 2);
    slots.put(make_ckpt("s1", {1}));
    slots.put(make_ckpt("s2", {2}));
    slots.put(make_ckpt("s3", {3}));
    check(slots.size() == 2 && slots.find("s1") == nullptr, "slot cap evicts LRU");

    // Shrinking the byte budget evicts down to the new cap (104 B each: 100 B
    // blob + 4 B token). 130 B cap keeps only the most recent.
    CheckpointStore shrink(300, 64);
    shrink.put(make_ckpt("x", {1}, 100));
    shrink.put(make_ckpt("y", {2}, 100));
    shrink.set_max_bytes(130);
    check(shrink.size() == 1 && shrink.find("x") == nullptr && shrink.find("y") != nullptr,
          "set_max_bytes shrinks");
    shrink.set_max_bytes(0);
    check(shrink.size() == 0, "budget 0 drains store");
    check(!shrink.put(make_ckpt("z", {1}, 1)), "budget 0 rejects puts");

    // Zero slots: nothing is ever stored.
    CheckpointStore noslots(1u << 30, 0);
    check(!noslots.put(make_ckpt("n", {1})), "slot cap 0 rejects puts");
}

void test_radix_copy_on_write_and_branch_isolation() {
    CheckpointStore store;
    SequenceCheckpoint with_dflash = make_ckpt("dflash-meta", {7, 7, 7}, 32);
    with_dflash.dflash_ctx_next = 123;
    check(store.put(with_dflash), "put DFlash2 metadata checkpoint");
    const SequenceCheckpoint* meta = store.find("dflash-meta");
    check(meta != nullptr && meta->dflash_ctx_next == 123, "DFlash2 ctx_next metadata roundtrips");
    store.clear();

    store.put(make_ckpt("base", {1, 2, 3, 4, 5}, 32));
    const size_t one_edges = store.radix_edge_count();
    store.put(make_ckpt("ext", {1, 2, 3, 4, 5, 6}, 32));
    store.put(make_ckpt("fork", {1, 2, 9}, 32));

    // Shared prefixes are represented as shared compressed radix edges rather
    // than by re-walking every checkpoint payload.
    check(store.radix_edge_count() >= one_edges && store.radix_node_count() >= 3,
          "radix index expands on shared-prefix branches");

    size_t hit = 0;
    const SequenceCheckpoint* best = store.best_prefix_match({1, 2, 3, 4, 5, 6, 7}, hit);
    check(best != nullptr && best->key == "ext" && hit == 6, "radix deepest extension wins");
    best = store.best_prefix_match({1, 2, 9, 10}, hit);
    check(best != nullptr && best->key == "fork" && hit == 3, "radix divergent branch stays exact");
    check(store.best_prefix_match(std::vector<int32_t>{1, 2, 8}, hit) == nullptr && hit == 0,
          "radix mismatch does not fall back to substring reuse");

    // Restore is copy-on-write by construction: a consumer-owned copy can be
    // dirtied for the live branch without writing back into the immutable
    // checkpoint payload or into a sibling branch.
    best = store.best_prefix_match(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, hit);
    check(best != nullptr, "copy source present");
    SequenceCheckpoint live_copy = *best;
    live_copy.blobs[0].bytes[0] ^= 0xFF;
    const SequenceCheckpoint* again = store.find("ext");
    check(again != nullptr && again->blobs[0].bytes[0] == 0xAB,
          "copy-on-write mutation leaves immutable checkpoint intact");
    check(store.find("fork") != nullptr && store.find("fork")->tokens[2] == 9,
          "sibling branch not contaminated by copy-on-write restore");

    check(store.erase("fork"), "erase fork");
    check(store.best_prefix_match(std::vector<int32_t>{1, 2, 9, 10}, hit) == nullptr && hit == 0,
          "erased fork terminal no longer matches");
    best = store.best_prefix_match(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, hit);
    check(best != nullptr && best->key == "ext" && hit == 6,
          "shared radix prefix survives sibling erase");

    // Evicting the deeper terminal leaves only an inert skeleton edge; lookup
    // falls back to the shallower exact checkpoint rather than approximating.
    CheckpointStore shallow(1u << 30, 2);
    shallow.put(make_ckpt("base", {1, 2, 3, 4, 5}));
    shallow.put(make_ckpt("ext", {1, 2, 3, 4, 5, 6}));
    check(shallow.find("base") != nullptr, "touch shallow checkpoint");
    shallow.put(make_ckpt("other", {9, 9}));
    check(shallow.find("ext") == nullptr, "deeper checkpoint evicted by slot cap");
    best = shallow.best_prefix_match(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, hit);
    check(best != nullptr && best->key == "base" && hit == 5,
          "evicted deep radix terminal falls back to exact shallow prefix");

    // Feature-off invariance at the store boundary: zero slots is a hard-off
    // store, not a lossy approximate cache.
    CheckpointStore off(1u << 30, 0);
    check(!off.put(make_ckpt("off", {1, 2, 3})), "off store rejects checkpoint insertion");
    check(off.best_prefix_match(std::vector<int32_t>{1, 2, 3, 4}, hit) == nullptr && hit == 0,
          "off store never changes prefix behavior");
}

void test_prefill_retention() {
    CheckpointStore store(1024, 2);
    auto old = make_ckpt("auto:old", {1});
    old.fixed_prefix_boundary = true;
    store.put(old);
    store.note_hit(old.key);
    store.note_hit(old.key);
    auto aligned = make_ckpt("auto:grid", {1, 2, 3, 4}, 0, 7);
    aligned.alignment_boundary = true;
    store.put(aligned);
    auto tail = make_ckpt("auto:decode", {1, 2, 3, 4, 5});
    tail.decode_produced = true;
    check(store.put(tail) && !store.find(old.key) && store.find(aligned.key),
          "post-decode eviction keeps latest grid over a hot ancestor");
    size_t hit = 0;
    check(!store.best_prefix_match_aligned(aligned.tokens, hit, 4, true, {}, false, false),
          "guarded sampling cannot reuse an exact unmasked hint");
    store.set_max_bytes(36);
    auto longer = make_ckpt("auto:long", {1, 2, 3, 4, 5, 6});
    longer.decode_produced = true;
    bool skipped = false;
    check(!store.put(longer, &skipped) && skipped && store.size() == 2 && store.total_bytes() == 36,
          "byte pressure declines an oversized pair without evicting either resident");
}

void test_aligned_continuation_match() {
    CheckpointStore store;
    store.put(make_ckpt("aligned", {1, 2, 3, 4}));
    store.put(make_ckpt("unaligned", {1, 2, 3, 4, 5}));
    const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6};

    size_t hit = 0;
    const SequenceCheckpoint* best = store.best_prefix_match(prompt, hit);
    check(best != nullptr && best->key == "unaligned" && hit == 5,
          "legacy lookup still picks the longest prefix");

    best = store.best_prefix_match_aligned(prompt, hit, 4);
    check(best != nullptr && best->key == "aligned" && hit == 4,
          "aligned lookup skips unaligned partial continuations");

    auto exact = make_ckpt("exact-unaligned", prompt);
    exact.next_token_hint = 77;
    store.put(exact);
    best = store.best_prefix_match_aligned(prompt, hit, 4);
    check(best != nullptr && best->key == "exact-unaligned" && hit == 6,
          "exact matches remain eligible without chunk alignment");

    CheckpointStore miss;
    miss.put(make_ckpt("unaligned-only", {1, 2, 3, 4, 5}));
    check(miss.best_prefix_match_aligned(prompt, hit, 4) == nullptr && hit == 0,
          "unaligned partial checkpoint is not used lossily");

    CheckpointStore fixed_boundary;
    auto fixed = make_ckpt("fixed-system", {1, 2, 3, 4, 5});
    fixed.fixed_prefix_boundary = true;
    fixed_boundary.put(fixed);
    best = fixed_boundary.best_prefix_match_aligned(prompt, hit, 4);
    check(best != nullptr && best->key == "fixed-system" && hit == 5,
          "unaligned fixed-prefix boundary is eligible for strict continuation");

    CheckpointStore decode_boundary;
    auto decode_tail = make_ckpt("decode-tail", {1, 2, 3, 4, 5});
    decode_tail.decode_produced = true;
    decode_boundary.put(decode_tail);
    best = decode_boundary.best_prefix_match_aligned(prompt, hit, 4);
    check(best != nullptr && best->key == "decode-tail" && hit == 5,
          "unaligned post-decode boundary is eligible for strict continuation");

    auto decode_produced = make_ckpt("decode-produced", {1, 2, 3, 4});
    decode_produced.continuation_safe = false;
    CheckpointStore unsafe;
    unsafe.put(decode_produced);
    check(unsafe.best_prefix_match_aligned(prompt, hit, 4) == nullptr && hit == 0,
          "decode-produced checkpoint is not used for strict continuations");
    auto unsafe_exact = make_ckpt("decode-produced-exact", prompt, 0, 99);
    unsafe_exact.continuation_safe = false;
    unsafe.put(unsafe_exact);
    check(unsafe.best_prefix_match_aligned(prompt, hit, 4) == nullptr && hit == 0,
          "decode-produced exact checkpoint is not assumed lossless");
}

void test_cache_identity_matching() {
    CheckpointStore store;
    auto wrong = make_ckpt("wrong-head", {1, 2, 3, 4});
    wrong.cache_identity = "identity-without-native-head";
    auto right = make_ckpt("right-head", {1, 2});
    right.cache_identity = "identity-with-native-head-a";
    store.put(wrong);
    store.put(right);

    const std::vector<int32_t> prompt{1, 2, 3, 4, 5};
    size_t hit = 0;
    const SequenceCheckpoint* best = store.best_prefix_match(prompt, hit);
    check(best != nullptr && best->key == "wrong-head" && hit == 4,
          "legacy unfiltered lookup remains longest-prefix");

    best = store.best_prefix_match(prompt, hit, "identity-with-native-head-a");
    check(best != nullptr && best->key == "right-head" && hit == 2,
          "identity filter skips a longer mismatched checkpoint");
    check(store.best_prefix_match(prompt, hit, "identity-with-native-head-b") == nullptr && hit == 0,
          "different native-head identity has no reusable prefix");
    size_t identity_hit = 0;
    check(store.identity_blocked_prefix(prompt, 0, true, "identity-with-native-head-b", identity_hit) &&
          identity_hit == 4,
          "identity diagnostic identifies the longest otherwise-usable checkpoint");
    check(!store.identity_blocked_prefix(prompt, 0, true, {}, identity_hit) && identity_hit == 0,
          "identity diagnostic is empty without a required identity");
    check(store.best_prefix_match(prompt, hit, "identity-without-native-head") != nullptr && hit == 4,
          "matching no-native-head identity remains reusable");
}

void test_hash() {
    const std::vector<int32_t> a{1, 2, 3};
    const std::vector<int32_t> b{1, 2, 4};
    const std::vector<int32_t> c{1, 2, 3};
    check(ckpt_hash_tokens(a) == ckpt_hash_tokens(c), "hash deterministic");
    check(ckpt_hash_tokens(a) != ckpt_hash_tokens(b), "hash differs on content");
    check(ckpt_hash_tokens(std::vector<int32_t>{}) ==
          0xcbf29ce484222325ULL, "empty hash = offset basis");
}

} // namespace

int main() {
    test_roundtrip_and_metadata();
    test_prefix_match();
    test_budget_from_env();
    test_auto_branch_compaction();
    test_hit_protected_eviction();
    test_lru_eviction();
    test_radix_copy_on_write_and_branch_isolation();
    test_prefill_retention();
    test_aligned_continuation_match();
    test_cache_identity_matching();
    test_hash();
    std::printf("checkpoint_cache_test: all tests passed\n");
    return 0;
}
