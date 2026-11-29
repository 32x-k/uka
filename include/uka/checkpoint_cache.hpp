#pragma once

// Single-Sequence Checkpoint Cache — CPU-only storage core.
//
// Holds opaque per-tensor RAM snapshots of a single sequence's recurrent state
// (QSA KV, GDN state + conv state, PLE history, token prefix + metadata). The
// GPU-side D2H/H2D plumbing lives in UkaEngine; this header is intentionally
// free of HIP types so the store can be unit-tested on the CPU.
//
// Restore semantics: a checkpoint is usable for a prompt iff its token list is
// a prefix of the prompt (strict prefix, or exact match when next_token_hint is
// set). After an H2D restore the engine only needs to prefill the suffix.

#include <cstddef>
#include <cstdint>
#include <string>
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
    std::vector<CheckpointBlob> blobs;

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
            total_bytes_ -= it->second.total_bytes;
            slots_.erase(it);
        }
        evict_until_fits(ck.total_bytes);
        ck.last_used = ++tick_;
        total_bytes_ += ck.total_bytes;
        slots_.emplace(ck.key, std::move(ck));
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
                                                size_t& out_hit) {
        const SequenceCheckpoint* best = nullptr;
        size_t best_len = 0;
        for (auto& [key, ck] : slots_) {
            if (ck.had_vision) continue;
            const size_t n = ck.tokens.size();
            if (n > prompt.size()) continue;
            if (n == prompt.size() && ck.next_token_hint < 0) continue;
            if (n <= best_len) continue;
            bool prefix = true;
            for (size_t i = 0; i < n; ++i) {
                if (ck.tokens[i] != prompt[i]) { prefix = false; break; }
            }
            if (!prefix) continue;
            best = &ck;
            best_len = n;
        }
        out_hit = best_len;
        if (best) {
            auto it = slots_.find(best->key);
            it->second.last_used = ++tick_;
            return &it->second;
        }
        return nullptr;
    }

    bool erase(const std::string& key) {
        auto it = slots_.find(key);
        if (it == slots_.end()) return false;
        total_bytes_ -= it->second.total_bytes;
        slots_.erase(it);
        return true;
    }

    void clear() {
        slots_.clear();
        total_bytes_ = 0;
    }

private:
    void evict_until_fits(size_t incoming) {
        while (!slots_.empty() &&
               (total_bytes_ + incoming > max_bytes_ ||
                slots_.size() + (incoming ? 1 : 0) > max_slots_)) {
            auto victim = slots_.begin();
            for (auto it = slots_.begin(); it != slots_.end(); ++it) {
                if (it->second.last_used < victim->second.last_used) victim = it;
            }
            total_bytes_ -= victim->second.total_bytes;
            slots_.erase(victim);
        }
    }

    std::unordered_map<std::string, SequenceCheckpoint> slots_;
    size_t total_bytes_ = 0;
    size_t max_bytes_;
    size_t max_slots_;
    uint64_t tick_ = 0;
};

} // namespace uka
