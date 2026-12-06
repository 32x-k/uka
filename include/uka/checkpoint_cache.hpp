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

#include <cstddef>
#include <cstdint>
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

// One named device-state dump (e.g. "gdn_state[3]", "kv_k[7]").
struct CheckpointBlob {
    std::string name;
    std::vector<uint8_t> bytes;
};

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
    // Content/configuration identity of the model + execution layout that
    // produced this state. Prefix reuse must compare this value, not tokens alone.
    std::string cache_identity;
    std::vector<CheckpointBlob> blobs;

    bool disk_eligible = false;
    bool disk_origin = false;

    // Bookkeeping maintained by CheckpointStore.
    size_t total_bytes = 0;
    uint64_t last_used = 0;
};

class CheckpointStore {
public:
    static constexpr size_t kDefaultMaxBytes = size_t(8) << 30; // 8 GiB
    static constexpr size_t kDefaultMaxSlots = 8;

    explicit CheckpointStore(size_t max_bytes = kDefaultMaxBytes,
                             size_t max_slots = kDefaultMaxSlots)
        : max_bytes_(max_bytes), max_slots_(max_slots) {}

    void on_evict(std::function<void(const SequenceCheckpoint&)> callback) {
        on_evict_ = std::move(callback);
    }

    size_t max_bytes() const { return max_bytes_; }
    size_t max_slots() const { return max_slots_; }
    size_t size() const { return slots_.size(); }
    size_t total_bytes() const { return total_bytes_; }

    void set_max_bytes(size_t b) {
        max_bytes_ = b;
        evict_until_fits(0);
    }
    void set_max_slots(size_t n) {
        max_slots_ = n;
        evict_until_fits(0);
    }

    // Insert or replace a checkpoint. Evicts least-recently-used entries until
    // the store fits the RAM + slot budgets. Returns false (nothing stored) if
    // the checkpoint itself exceeds the byte budget, or if its metadata is
    // incoherent (tokens.size() != cur_pos).
    bool put(SequenceCheckpoint ck) {
        if (ck.cur_pos < 0 || ck.tokens.size() != static_cast<size_t>(ck.cur_pos)) {
            return false;
        }
        ck.total_bytes = ck.tokens.size() * sizeof(int32_t);
        for (const auto& b : ck.blobs) ck.total_bytes += b.bytes.size();
        if (max_slots_ == 0 || ck.total_bytes > max_bytes_) return false;
        auto it = slots_.find(ck.key);
        if (it != slots_.end()) {
            radix_remove(it->second.tokens, it->second.key);
            total_bytes_ -= it->second.total_bytes;
            slots_.erase(it);
        }
        evict_until_fits(ck.total_bytes);
        ck.last_used = ++tick_;
        total_bytes_ += ck.total_bytes;
        const std::string key = ck.key;
        auto ins = slots_.emplace(key, std::move(ck));
        radix_insert(ins.first->second.tokens, key);
        return true;
    }

    // Lookup by key. Counts as a use for LRU.
    const SequenceCheckpoint* find(const std::string& key) {
        auto it = slots_.find(key);
        if (it == slots_.end()) return nullptr;
        it->second.last_used = ++tick_;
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
                                                        std::string_view required_identity = {}) {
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
            if (exact && ck.next_token_hint < 0) continue;
            if (!exact && continuation_alignment > 0 &&
                (ck.cur_pos % continuation_alignment) != 0) continue;
            ck.last_used = ++tick_;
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
                (ck.cur_pos % continuation_alignment) != 0) continue;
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
        total_bytes_ -= it->second.total_bytes;
        slots_.erase(it);
        return true;
    }

    void clear() {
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

    void evict_until_fits(size_t incoming) {
        while (!slots_.empty() &&
               (total_bytes_ + incoming > max_bytes_ ||
                slots_.size() + (incoming ? 1 : 0) > max_slots_)) {
            auto victim = slots_.begin();
            for (auto it = slots_.begin(); it != slots_.end(); ++it) {
                if (it->second.last_used < victim->second.last_used) victim = it;
            }
            if (on_evict_) on_evict_(victim->second);
            radix_remove(victim->second.tokens, victim->second.key);
            total_bytes_ -= victim->second.total_bytes;
            slots_.erase(victim);
        }
    }

    std::unordered_map<std::string, SequenceCheckpoint> slots_;
    RadixNode radix_root_;
    size_t total_bytes_ = 0;
    size_t max_bytes_;
    size_t max_slots_;
    uint64_t tick_ = 0;
    std::function<void(const SequenceCheckpoint&)> on_evict_;
};

} // namespace uka
