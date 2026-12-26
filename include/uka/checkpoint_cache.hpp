#pragma once

// Single-Sequence Checkpoint Cache — CPU-only storage core.
//
// Holds opaque per-tensor RAM snapshots of a single sequence's recurrent state
// (QSA KV + indexer pooled keys, GDN state + conv state, PLE history, DFlash2
// hidden/ring-KV state, token prefix + absolute-position metadata). The
// GPU-side D2H/H2D plumbing lives in UkaEngine; this header is intentionally
// free of HIP types so the store can be unit-tested on the CPU.
//
// Restore semantics: a checkpoint is usable for a prompt iff its token list is
// a prefix of the prompt (strict prefix, or exact match when next_token_hint is
// set). Checkpoints are indexed by a compressed exact-prefix radix tree: shared
// prompt prefixes share radix edges, while every checkpoint payload itself is
// immutable. Restore copies bytes into the live device state (copy-on-write),
// so a divergent branch can never mutate the checkpoint it was forked from.

#include "uka/checkpoint_pages.hpp"
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace uka {

// FNV-1a 64-bit over a token sequence — stable content hash for auto keys.
inline uint64_t ckpt_hash_tokens(const int32_t* tokens, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint32_t>(tokens[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}
inline uint64_t ckpt_hash_tokens(const std::vector<int32_t>& tokens) {
    return ckpt_hash_tokens(tokens.data(), tokens.size());
}

struct SequenceCheckpoint {
    std::string key;
    std::vector<int32_t> tokens;     // committed token prefix (size == cur_pos)
    int cur_pos = 0;
    int32_t ple_prev[2] = {-1, -1};  // PLE n-gram token history
    bool decode_index_valid = true;  // sparse-indexer metadata validity flag
    bool had_vision = false;         // state was built with vision injections
    bool kv_int8 = false;            // KV blobs were dumped from --kv-int8 layout
    int32_t next_token_hint = -1;    // prediction after the last token (-1 = unknown)
    int dflash_ctx_next = -1;        // DFlash2 committed high-water mark (-1 = no drafter state)
    bool continuation_safe = true;
    // True for checkpoints taken at an exact chat fixed-prefix boundary (for
    // example the end of the system prompt). These boundaries are deliberate
    // branch points, so they may be reused even when not chunk-aligned and are
    // protected from same-branch tail compaction.
    bool fixed_prefix_boundary = false;
    // True for checkpoints taken after committed decode. Decode-produced state
    // is the canonical continuation state for a completed generation turn and
    // may be reused at its exact, unaligned token extent.
    bool decode_produced = false;
    // Content/configuration identity of the model + execution layout that
    // produced this state. Prefix reuse must compare this value, not tokens alone.
    std::string cache_identity;
    std::vector<CheckpointBlob> blobs;

    const CheckpointBlob* blob(std::string_view name) const {
        for (const auto& b : blobs) if (b.name == name) return &b;
        return nullptr;
    }

    bool disk_eligible = false;
    bool disk_origin = false;

    // True for checkpoints taken at the engine's aligned prefill boundary.
    // These are the shared-prefix candidates produced while a long prompt is
    // being prefilled; unlike per-turn tail checkpoints they are not compacted
    // away merely because a longer auto checkpoint extends the same branch.
    bool alignment_boundary = false;

    // Bookkeeping maintained by CheckpointStore.
    size_t total_bytes = 0;
    uint64_t last_used = 0;
    uint64_t hit_count = 0;
};

class CheckpointStore {
public:
    static constexpr size_t kDefaultMaxBytes = size_t(8) << 30; // 8 GiB
    static constexpr size_t kDefaultMaxSlots = 32;

    struct BudgetConfig {
        size_t max_bytes = kDefaultMaxBytes;
        size_t max_slots = kDefaultMaxSlots;
    };

    static bool parse_size_value(std::string_view text, size_t& out) {
        if (text.empty()) return false;
        const char* first = text.data();
        const char* last = first + text.size();
        const auto parsed = std::from_chars(first, last, out);
        return parsed.ec == std::errc{} && parsed.ptr == last;
    }

    // Resolve the RAM checkpoint budget. UKA_PREFIX_CHECKPOINT_SLOTS is the
    // preferred slot override; UKA_CKPT_MAX_SLOTS remains as the legacy alias.
    // Zero is a valid hard-off value for either dimension.
    static BudgetConfig budget_from_env() {
        BudgetConfig out;
        size_t value = 0;
        if (const char* env = std::getenv("UKA_PREFIX_CHECKPOINT_SLOTS");
            env && parse_size_value(env, value)) {
            out.max_slots = value;
        } else if (const char* legacy = std::getenv("UKA_CKPT_MAX_SLOTS");
                   legacy && parse_size_value(legacy, value)) {
            out.max_slots = value;
        }

        size_t mb = 0;
        bool have_mb = false;
        if (const char* env = std::getenv("UKA_PREFIX_CHECKPOINT_MAX_MB");
            env && parse_size_value(env, mb)) {
            have_mb = true;
        } else if (const char* legacy = std::getenv("UKA_CKPT_MAX_MB");
                   legacy && parse_size_value(legacy, mb)) {
            have_mb = true;
        }
        if (have_mb && mb <= (SIZE_MAX >> 20)) out.max_bytes = mb << 20;
        return out;
    }

    explicit CheckpointStore(size_t max_bytes = kDefaultMaxBytes,
                             size_t max_slots = kDefaultMaxSlots)
        : max_bytes_(max_bytes), max_slots_(max_slots) {}

    void on_evict(std::function<void(const SequenceCheckpoint&)> callback) {
        on_evict_ = std::move(callback);
    }

    const SequenceCheckpoint* peek(const std::string& key) const {
        auto it = slots_.find(key);
        return it == slots_.end() ? nullptr : &it->second;
    }

    size_t max_bytes() const { return max_bytes_; }
    size_t max_slots() const { return max_slots_; }
    size_t size() const { return slots_.size(); }
    size_t total_bytes() const { return total_bytes_; }

    // Resident hit statistics. Hits are counted only for successful key or
    // prefix lookups (the engine deliberately reports a hit only after the
    // checkpoint wins over the live prefix and restores successfully).
    uint64_t total_hits() const {
        uint64_t total = 0;
        for (const auto& item : slots_) total += item.second.hit_count;
        return total;
    }
    size_t protected_slots() const {
        size_t count = 0;
        for (const auto& item : slots_) count += item.second.hit_count > 1;
        return count;
    }

    void set_max_bytes(size_t b) {
        max_bytes_ = b;
        evict_until_fits(0);
    }
    void set_max_slots(size_t n) {
        max_slots_ = n;
        evict_until_fits(0);
    }

    // Insert or replace a checkpoint. Auto-keyed strict-prefix extensions
    // compact their unproven per-turn ancestors so one append-only session
    // cannot spend a slot on every turn; aligned boundary checkpoints and
    // prefixes with more than one hit are kept. Evicts least-recently-used
    // entries until the store fits the RAM + slot budgets. Returns false
    // (nothing stored) if the checkpoint itself exceeds the byte budget, or
    // if its metadata is incoherent (tokens.size() != cur_pos).
    bool put(SequenceCheckpoint ck, bool* skipped_tail = nullptr) {
        if (skipped_tail) *skipped_tail = false;
        if (ck.cur_pos < 0 || ck.tokens.size() != static_cast<size_t>(ck.cur_pos)) {
            return false;
        }
        ck.total_bytes = ck.tokens.size() * sizeof(int32_t);
        for (const auto& b : ck.blobs) {
            if (!b.valid() || b.size() > SIZE_MAX - ck.total_bytes) return false;
            ck.total_bytes += b.size();
        }
        if (max_slots_ == 0 || ck.total_bytes > max_bytes_) return false;
        // A generated tail can diverge on the very next render. Reserve its
        // deepest reusable prefill ancestor even over older multi-hit entries.
        // Decide before compaction so a declined tail cannot evict anything.
        const SequenceCheckpoint* keep = nullptr;
        if (auto_key(ck.key) && (ck.decode_produced ||
                (!ck.fixed_prefix_boundary && !ck.alignment_boundary))) {
            for (const auto& [key, candidate] : slots_) {
                if (key == ck.key || !auto_key(key) || candidate.decode_produced ||
                    (!candidate.fixed_prefix_boundary && !candidate.alignment_boundary) ||
                    candidate.had_vision || !candidate.continuation_safe ||
                    candidate.cache_identity != ck.cache_identity || candidate.kv_int8 != ck.kv_int8 ||
                    (keep && keep->cur_pos >= candidate.cur_pos) ||
                    !strict_prefix(candidate.tokens, ck.tokens)) continue;
                keep = &candidate;
            }
            if (keep && (max_slots_ < 2 || keep->total_bytes > max_bytes_ - extra_bytes(ck, *keep))) {
                if (skipped_tail) *skipped_tail = true;
                return false;
            }
        }
        auto it = slots_.find(ck.key);
        if (it != slots_.end()) {
            radix_remove(it->second.tokens, it->second.key);
            uncharge(it->second);
            slots_.erase(it);
        }
        compact_extended_ancestors(ck);
        charge(ck);
        evict_until_fits(0, true, keep);
        ck.last_used = ++tick_;
        const std::string key = ck.key;
        auto ins = slots_.emplace(key, std::move(ck));
        radix_insert(ins.first->second.tokens, key);
        return true;
    }

    // Mark a successful checkpoint use. Lookup-by-key callers count as uses;
    // prefix lookup callers may use this to defer counting until the winning
    // checkpoint has actually restored successfully.
    bool note_hit(const std::string& key) {
        auto it = slots_.find(key);
        if (it == slots_.end()) return false;
        it->second.last_used = ++tick_;
        ++it->second.hit_count;
        return true;
    }

    // Lookup by key. Counts as a use for LRU and hit protection.
    const SequenceCheckpoint* find(const std::string& key) {
        auto it = slots_.find(key);
        if (it == slots_.end()) return nullptr;
        note_hit(key);
        return &it->second;
    }

    // Longest usable prefix match: among all checkpoints whose token list is a
    // prefix of `prompt`, returns the one covering the most tokens. Checkpoints
    // that cover the whole prompt are only usable when they carry a
    // next_token_hint; vision-built checkpoints never match (their state
    // contains image injections a text prompt cannot reproduce).
    // Touches the winner for LRU. Returns nullptr when nothing matches.
    const SequenceCheckpoint* best_prefix_match(const std::vector<int32_t>& prompt,
                                                size_t& out_hit,
                                                std::string_view required_identity = {}) {
        return best_prefix_match_aligned(prompt, out_hit, 0, true, required_identity);
    }

    const SequenceCheckpoint* best_prefix_match_aligned(const std::vector<int32_t>& prompt,
                                                        size_t& out_hit,
                                                        int continuation_alignment,
                                                        bool allow_disk_origin = true,
                                                        std::string_view required_identity = {},
                                                        bool count_hit = true,
                                                        bool allow_exact = true) {
        out_hit = 0;
        const auto keys = radix_terminal_keys(prompt);
        for (auto kit = keys.rbegin(); kit != keys.rend(); ++kit) {
            auto it = slots_.find(*kit);
            if (it == slots_.end()) continue; // evicted skeleton edge (defensive)
            SequenceCheckpoint& ck = it->second;
            if (ck.had_vision || (ck.disk_origin && !allow_disk_origin)) continue;
            if (!required_identity.empty() && ck.cache_identity != required_identity) continue;
            const size_t n = ck.tokens.size();
            if (n == 0 || n > prompt.size()) continue;
            const bool exact = (n == prompt.size());
            if (!ck.continuation_safe) continue;
            if (exact && (!allow_exact || ck.next_token_hint < 0)) continue;
            if (!exact && continuation_alignment > 0 &&
                (ck.cur_pos % continuation_alignment) != 0 &&
                !ck.fixed_prefix_boundary && !ck.decode_produced) continue;
            ck.last_used = ++tick_;
            if (count_hit) ++ck.hit_count;
            out_hit = n;
            return &ck;
        }
        return nullptr;
    }

    // Longest exact token overlap between `prompt` and any indexed checkpoint
    // branch. Unlike best_prefix_match this is diagnostic only: it ignores
    // vision/identity/continuation eligibility and does not touch LRU state.
    size_t longest_prefix_overlap(const std::vector<int32_t>& prompt) const {
        size_t depth = 0;
        const RadixNode* node = &radix_root_;
        while (depth < prompt.size()) {
            auto it = node->edges.find(prompt[depth]);
            if (it == node->edges.end()) break;
            const RadixEdge& edge = it->second;
            size_t match = 0;
            while (match < edge.label.size() && depth + match < prompt.size() &&
                   edge.label[match] == prompt[depth + match]) {
                ++match;
            }
            depth += match;
            if (match < edge.label.size()) break;
            node = edge.child.get();
        }
        return depth;
    }

    // Diagnostic for telemetry: true when a checkpoint would be usable except
    // for cache_identity. Does not update LRU recency.
    bool identity_blocked_prefix(const std::vector<int32_t>& prompt,
                                 int continuation_alignment,
                                 bool allow_disk_origin,
                                 std::string_view required_identity,
                                 size_t& out_hit) const {
        out_hit = 0;
        if (required_identity.empty()) return false;
        const auto keys = radix_terminal_keys(prompt);
        for (auto kit = keys.rbegin(); kit != keys.rend(); ++kit) {
            auto it = slots_.find(*kit);
            if (it == slots_.end()) continue;
            const SequenceCheckpoint& ck = it->second;
            if (ck.had_vision || (ck.disk_origin && !allow_disk_origin)) continue;
            const size_t n = ck.tokens.size();
            if (n == 0 || n > prompt.size()) continue;
            const bool exact = (n == prompt.size());
            if (!ck.continuation_safe) continue;
            if (exact && ck.next_token_hint < 0) continue;
            if (!exact && continuation_alignment > 0 &&
                (ck.cur_pos % continuation_alignment) != 0 &&
                !ck.fixed_prefix_boundary && !ck.decode_produced) continue;
            if (ck.cache_identity == required_identity) continue;
            out_hit = n;
            return true;
        }
        return false;
    }

    bool erase(const std::string& key) {
        auto it = slots_.find(key);
        if (it == slots_.end()) return false;
        radix_remove(it->second.tokens, it->second.key);
        uncharge(it->second);
        slots_.erase(it);
        return true;
    }

    void clear() {
        page_refs_.clear();
        slots_.clear();
        radix_root_ = RadixNode{};
        total_bytes_ = 0;
    }

    // Test/diagnostic introspection for the compressed radix index.
    size_t radix_node_count() const { return radix_count_nodes(radix_root_); }
    size_t radix_edge_count() const { return radix_count_edges(radix_root_); }

private:
    struct RadixNode;
    struct RadixEdge {
        std::vector<int32_t> label;
        std::unique_ptr<RadixNode> child;
    };
    struct RadixNode {
        std::map<int32_t, RadixEdge> edges; // keyed by the edge's first token
        std::string terminal_key;
    };

    static size_t radix_count_nodes(const RadixNode& node) {
        size_t n = 1;
        for (const auto& [first, edge] : node.edges) n += radix_count_nodes(*edge.child);
        return n;
    }
    static size_t radix_count_edges(const RadixNode& node) {
        size_t n = node.edges.size();
        for (const auto& [first, edge] : node.edges) n += radix_count_edges(*edge.child);
        return n;
    }

    void radix_insert(const std::vector<int32_t>& tokens, const std::string& key) {
        if (tokens.empty()) return; // empty checkpoints are stored but never match
        RadixNode* node = &radix_root_;
        size_t depth = 0;
        while (depth < tokens.size()) {
            const int32_t first = tokens[depth];
            auto it = node->edges.find(first);
            if (it == node->edges.end()) {
                RadixEdge edge;
                edge.label.assign(tokens.begin() + depth, tokens.end());
                edge.child = std::make_unique<RadixNode>();
                edge.child->terminal_key = key;
                node->edges.emplace(first, std::move(edge));
                return;
            }

            RadixEdge& edge = it->second;
            size_t match = 0;
            while (match < edge.label.size() && depth + match < tokens.size() &&
                   edge.label[match] == tokens[depth + match]) {
                ++match;
            }
            if (match < edge.label.size()) {
                // Split the existing compressed edge. The middle node keeps the
                // shared prefix immutable; the old suffix and the new branch
                // become independent copy-on-write children.
                auto middle = std::make_unique<RadixNode>();
                RadixEdge suffix;
                suffix.label.assign(edge.label.begin() + match, edge.label.end());
                suffix.child = std::move(edge.child);
                const int32_t suffix_first = suffix.label.front();
                middle->edges.emplace(suffix_first, std::move(suffix));
                edge.label.resize(match);
                RadixNode* middle_raw = middle.get();
                edge.child = std::move(middle);
                depth += match;
                if (depth == tokens.size()) {
                    middle_raw->terminal_key = key;
                    return;
                }
                node = middle_raw;
                continue;
            }

            depth += match;
            node = edge.child.get();
            if (depth == tokens.size()) {
                node->terminal_key = key;
                return;
            }
        }
    }

    // Remove one terminal and prune childless skeleton branches. Returns true
    // from each recursion frame when that node became completely inert; `found`
    // distinguishes a real terminal removal from a mismatched path so parents
    // do not prune a different live branch.
    static bool radix_remove_rec(RadixNode& node, const std::vector<int32_t>& tokens,
                                 size_t depth, const std::string& key, bool& found) {
        if (depth == tokens.size()) {
            if (node.terminal_key == key) {
                node.terminal_key.clear();
                found = true;
            }
            return node.terminal_key.empty() && node.edges.empty();
        }
        auto it = node.edges.find(tokens[depth]);
        if (it == node.edges.end()) return false;
        RadixEdge& edge = it->second;
        if (edge.label.size() > tokens.size() - depth) return false;
        for (size_t i = 0; i < edge.label.size(); ++i) {
            if (edge.label[i] != tokens[depth + i]) return false;
        }
        const bool child_inert = radix_remove_rec(*edge.child, tokens, depth + edge.label.size(), key, found);
        if (found && child_inert) node.edges.erase(it);
        return node.terminal_key.empty() && node.edges.empty();
    }

    void radix_remove(const std::vector<int32_t>& tokens, const std::string& key) {
        if (tokens.empty()) return;
        bool found = false;
        radix_remove_rec(radix_root_, tokens, 0, key, found);
    }

    // Terminal checkpoint keys along `prompt`, ordered shallowest -> deepest.
    // Structural nodes without terminals are harmless: they carry no key.
    std::vector<std::string> radix_terminal_keys(const std::vector<int32_t>& prompt) const {
        std::vector<std::string> keys;
        const RadixNode* node = &radix_root_;
        size_t depth = 0;
        while (depth < prompt.size()) {
            auto it = node->edges.find(prompt[depth]);
            if (it == node->edges.end()) break;
            const RadixEdge& edge = it->second;
            size_t match = 0;
            while (match < edge.label.size() && depth + match < prompt.size() &&
                   edge.label[match] == prompt[depth + match]) {
                ++match;
            }
            if (match < edge.label.size()) break;
            depth += match;
            node = edge.child.get();
            if (!node->terminal_key.empty()) keys.push_back(node->terminal_key);
        }
        return keys;
    }

    static bool auto_key(const std::string& key) {
        return key.starts_with("auto:");
    }

    static bool strict_prefix(const std::vector<int32_t>& prefix,
                              const std::vector<int32_t>& full) {
        return prefix.size() < full.size() &&
               std::equal(prefix.begin(), prefix.end(), full.begin());
    }

    using SlotMap = std::unordered_map<std::string, SequenceCheckpoint>;

    void remove_entry(SlotMap::iterator it, bool notify) {
        if (notify && on_evict_) on_evict_(it->second);
        radix_remove(it->second.tokens, it->second.key);
        uncharge(it->second);
        slots_.erase(it);
    }

    // Auto checkpoints are ephemeral content-addressed cache entries. When a
    // new one extends an older auto checkpoint on the same token branch, the
    // older per-turn tail is redundant for the append-only session that just
    // produced it. Keep aligned and deliberate boundary checkpoints (shared-prefix
    // or branch-point candidates) and entries already proven useful by multiple hits. Named
    // checkpoints are user-visible handles and are never compacted implicitly.
    void compact_extended_ancestors(const SequenceCheckpoint& incoming) {
        if (!auto_key(incoming.key)) return;
        std::vector<std::string> victims;
        for (const auto& item : slots_) {
            const SequenceCheckpoint& existing = item.second;
            if (!auto_key(existing.key) || existing.alignment_boundary ||
                existing.fixed_prefix_boundary || existing.hit_count > 1 ||
                existing.cache_identity != incoming.cache_identity ||
                existing.had_vision != incoming.had_vision ||
                existing.kv_int8 != incoming.kv_int8 ||
                !strict_prefix(existing.tokens, incoming.tokens)) {
                continue;
            }
            victims.push_back(existing.key);
        }
        for (const std::string& key : victims) {
            auto it = slots_.find(key);
            if (it != slots_.end()) remove_entry(it, true);
        }
    }

    void evict_until_fits(size_t incoming, bool incoming_occupies_slot = false,
                          const SequenceCheckpoint* keep = nullptr) {
        while (!slots_.empty() &&
               (total_bytes_ + incoming > max_bytes_ ||
                slots_.size() + (incoming_occupies_slot ? 1 : 0) > max_slots_)) {
            auto victim = slots_.end();
            for (auto it = slots_.begin(); it != slots_.end(); ++it) {
                if (&it->second == keep) continue;
                // Prefer unproven entries, then LRU within either group.
                const auto rank = [](const SequenceCheckpoint& entry) {
                    return std::pair{entry.hit_count > 1, entry.last_used};
                };
                if (victim == slots_.end() || rank(it->second) < rank(victim->second)) victim = it;
            }
            remove_entry(victim, true);
        }
    }

    // Count store ownership separately from transient callers and disk readers.
    using PageRefs = std::unordered_map<const void*, size_t>;
    PageRefs page_refs_;

    static size_t extra_bytes(const SequenceCheckpoint& ck, const SequenceCheckpoint& base) {
        PageRefs seen;
        for (const auto& b : base.blobs)
            for (const auto& page : b.pages) seen.emplace(page.get(), 1);
        size_t extra = ck.total_bytes;
        for (const auto& b : ck.blobs)
            for (const auto& page : b.pages)
                if (!seen.emplace(page.get(), 1).second) extra -= page->size();
        return extra;
    }

    void charge(const SequenceCheckpoint& ck) {
        total_bytes_ += ck.total_bytes;
        for (const auto& b : ck.blobs)
            for (const auto& page : b.pages)
                if (page_refs_[page.get()]++ != 0) total_bytes_ -= page->size();
    }

    void uncharge(const SequenceCheckpoint& ck) {
        size_t freed = ck.total_bytes;
        for (const auto& b : ck.blobs) {
            for (const auto& page : b.pages) {
                auto it = page_refs_.find(page.get());
                if (--it->second) freed -= page->size();
                else page_refs_.erase(it);
            }
        }
        total_bytes_ -= freed;
    }

    SlotMap slots_;
    RadixNode radix_root_;
    size_t total_bytes_ = 0;
    size_t max_bytes_;
    size_t max_slots_;
    uint64_t tick_ = 0;
    std::function<void(const SequenceCheckpoint&)> on_evict_;
};

} // namespace uka
