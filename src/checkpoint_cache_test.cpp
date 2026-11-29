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
    test_lru_eviction();
    test_hash();
    std::printf("checkpoint_cache_test: all tests passed\n");
    return 0;
}
