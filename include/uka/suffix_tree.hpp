#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace uka {

struct DraftResult {
    std::vector<int32_t> tokens;
    float expected_accept = 0; // Sum of estimated prefix acceptance probabilities.
    int match_len = 0;         // Longest observed context with a known successor.
};

class SuffixDrafter {
public:
    using DraftResult = uka::DraftResult;

    void reset();
    // Only append committed tokens. Calls may split the stream at any position.
    void append_tokens(const int32_t* tokens, std::size_t n);
    DraftResult speculate(const int32_t* recent_tokens, std::size_t n_recent,
                          int max_draft_len = 8, float min_prob = 0.1f) const;

private:
    static constexpr unsigned depth = 32;
    struct Node {
        uint32_t suffix = 0;
        uint32_t best = 0;
        int32_t token = 0;
        uint64_t count = 0;
        uint64_t continuations = 0;
    };

    // The root is zero. Each edge key packs its parent ID and full token ID.
    std::vector<Node> nodes_{Node{}};
    std::unordered_map<uint64_t, uint32_t> edges_;
    std::array<uint32_t, depth + 1> tail_{};
    unsigned tail_length_ = 0;
};

} // namespace uka
