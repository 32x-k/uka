#include "uka/suffix_tree.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>

namespace uka {
namespace {
uint64_t edge_key(uint32_t parent, int32_t token) {
    return (uint64_t{parent} << 32) | static_cast<uint32_t>(token);
}
} // namespace

void SuffixDrafter::reset() {
    nodes_.assign(1, Node{});
    edges_.clear();
    tail_length_ = 0;
}

void SuffixDrafter::append_tokens(const int32_t* tokens, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        // Extend every old suffix, shortest first so its suffix link is known.
        uint32_t shorter = 0;
        for (unsigned len = 0; len <= tail_length_; ++len) {
            const auto parent = tail_[len];
            auto [edge, inserted] = edges_.try_emplace(edge_key(parent, tokens[i]),
                                                       static_cast<uint32_t>(nodes_.size()));
            const auto child = edge->second;
            if (inserted) {
                if (nodes_.size() > std::numeric_limits<uint32_t>::max()) std::abort();
                nodes_.push_back(Node{.suffix = shorter, .token = tokens[i]});
            }
            ++nodes_[child].count;
            auto& context = nodes_[parent];
            ++context.continuations;
            const auto& candidate = nodes_[child];
            const auto& best = nodes_[context.best];
            if (!context.best || candidate.count > best.count ||
                (candidate.count == best.count && candidate.token < best.token)) {
                context.best = child;
            }
            tail_[len] = shorter;
            shorter = child;
        }
        if (tail_length_ < depth) tail_[++tail_length_] = shorter;
    }
}

DraftResult SuffixDrafter::speculate(const int32_t* recent_tokens, std::size_t n_recent,
                                    int max_draft_len, float min_prob) const {
    DraftResult result;
    uint32_t context = 0;
    int length = 0;
    const auto start = n_recent - std::min<std::size_t>(depth, n_recent);
    for (auto i = start; i < n_recent; ++i) {
        for (;;) {
            auto edge = edges_.find(edge_key(context, recent_tokens[i]));
            if (edge != edges_.end()) {
                context = edge->second;
                ++length;
                break;
            }
            if (!context) break;
            context = nodes_[context].suffix;
            --length;
        }
    }
    while (context && !nodes_[context].best) {
        context = nodes_[context].suffix;
        --length;
    }
    result.match_len = length;
    double prefix_prob = 1;
    for (int i = 0; context && i < max_draft_len; ++i) {
        const auto& parent = nodes_[context];
        const auto& next = nodes_[parent.best];
        const double prob = static_cast<double>(next.count) / parent.continuations;
        if (static_cast<float>(prob) < min_prob) break;
        prefix_prob *= prob;
        result.expected_accept += static_cast<float>(prefix_prob);
        result.tokens.push_back(next.token);
        context = parent.best;
        // Back off when a path ends or the depth limit is reached.
        while (context && !nodes_[context].best) context = nodes_[context].suffix;
    }
    return result;
}

} // namespace uka
