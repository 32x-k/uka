#pragma once

#include "uka/tree_spec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace uka {

inline constexpr int kNgramBranchMaxTreeNodes = 8;
inline constexpr int kNgramBranchMaxSuggestions = 4;
inline constexpr int kNgramBranchMaxChain = 7;

struct NgramBranchParams {
    bool enabled = false;
    bool v2 = false;
    int32_t min_match = 4;
    int32_t max_nodes = 2;
    float conf_thresh = 0.55f;
    int32_t split_match = 6;

    static NgramBranchParams from_env();
};

struct NgramBranchToken {
    int32_t token = 0;
    float confidence = 0.0f;
    uint32_t count = 0;
};

struct NgramBranchLookup {
    int32_t match_len = 0;
    int32_t n = 0;
    bool timed_out = false;
    std::array<NgramBranchToken, kNgramBranchMaxSuggestions> tokens{};
    int32_t chain_len = 0;
    int32_t occurrence_end = -1;
    std::array<NgramBranchToken, kNgramBranchMaxChain> chain{};
};

class NgramBranchIndex {
public:
    static constexpr int kMaxOrder = 6;

    explicit NgramBranchIndex(int32_t min_match = 4);

    void configure(int32_t min_match);
    void reset();
    void append_tokens(const int32_t* tokens, std::size_t n);
    NgramBranchLookup lookup(const int32_t* recent_tokens, std::size_t n_recent,
                             int32_t max_nodes = 2, double timeout_ms = 0.5) const;
    NgramBranchLookup lookup_chain(const int32_t* recent_tokens, std::size_t n_recent,
                                   int32_t max_chain = kNgramBranchMaxChain,
                                   double timeout_ms = 0.5) const;

    int32_t order() const { return order_; }
    std::size_t entries() const;

private:
    static constexpr int32_t kTokenBits = 21;
    static constexpr uint32_t kTokenSpace = 1u << kTokenBits;
    static constexpr int kMaxSuccessors = 8;

    struct Key {
        uint64_t lo = 0;
        uint64_t hi = 0;
        bool operator==(const Key&) const = default;
    };

    struct KeyHash {
        std::size_t operator()(const Key& key) const;
    };

    struct Successor {
        int32_t token = 0;
        uint32_t count = 0;
    };

    struct Entry {
        std::array<Successor, kMaxSuccessors> successors{};
        uint32_t n_successors = 0;
        uint64_t total = 0;
    };

    static bool valid_token(int32_t token) {
        return token >= 0 && static_cast<uint32_t>(token) < kTokenSpace;
    }
    static bool make_key(const int32_t* tokens, int32_t order, Key& key);
    static void note_successor(Entry& entry, int32_t token);

    void reset_locked();

    mutable std::shared_timed_mutex mutex_;
    int32_t order_ = 4;
    std::array<int32_t, kMaxOrder> tail_{};
    int32_t tail_len_ = 0;
    std::unordered_map<Key, Entry, KeyHash> table_;
    std::unordered_map<Key, std::vector<int32_t>, KeyHash> positions_;
    std::vector<int32_t> stream_;
};

struct NgramBranchInjectionStats {
    int32_t injected = 0;
    int32_t appended = 0;
    int32_t replaced = 0;
    int32_t merged = 0;
    int32_t mode = 0;
    int32_t chain_nodes = 0;
};

inline bool ngram_branch_v2_triggered(const NgramBranchLookup& lookup,
                                      const NgramBranchParams& params) {
    return params.enabled && params.v2 && !lookup.timed_out &&
           lookup.match_len >= params.min_match && lookup.chain_len > 0;
}

bool ngram_branch_inject(TreeSpec& spec, const NgramBranchLookup& lookup,
                         float dflash_first_conf, const NgramBranchParams& params,
                         NgramBranchInjectionStats* stats = nullptr,
                         int32_t node_cap = kNgramBranchMaxTreeNodes);

int32_t ngram_branch_baseline_accepted(const TreeSpec& baseline,
                                       const int32_t* path_preds,
                                       int32_t n_keep);

} // namespace uka
