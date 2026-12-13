#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace uka {

// The caller supplies the target's committed frontier, excluding the pending
// prediction. The backing token buffer may contain additional speculative rows.
// Use one instance per sequence with a fixed guard and window size.
class DflashOnlineRetrieval {
public:
    struct Match {
        int start = -1;
        int score = 0;
    };

    // Retain word pieces (including non-ASCII text and byte fallback pieces).
    // Pure ASCII punctuation, whitespace and numbers are weak anchors.
    static bool word_piece(std::string_view piece) {
        if (piece.starts_with("<|") && piece.ends_with("|>")) return false;
        return std::any_of(piece.begin(), piece.end(), [](unsigned char byte) {
            return (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || byte >= 128;
        });
    }

    void index_committed(const std::vector<int32_t>& tokens, int committed, int guard) {
        const int end = std::min(committed, static_cast<int>(tokens.size())) - guard;
        for (int pos = indexed_end_; pos < end; ++pos) {
            for (int length = 2; length <= 4 && length <= pos + 1; ++length) {
                const int start = pos + 1 - length;
                auto& hits = index_[key(tokens, start, length)];
                if (hits.count < kMaxHits) hits.starts[hits.count] = start;
                if (hits.count <= kMaxHits) ++hits.count;
            }
        }
        indexed_end_ = std::max(indexed_end_, end);
    }

    Match select(const std::vector<int32_t>& tokens, int committed, int guard, int rows, const std::vector<uint8_t>& word_pieces,
                 bool hierarchical = false, int gate = 0) {
        if (committed > static_cast<int>(tokens.size()) || committed - guard < rows) return {};
        if (committed < last_query_ || committed - guard < indexed_end_) return {};
        // Absolute positions are monotonic within one sequence.
        if (committed == last_query_ || (!gate && committed - last_query_ < kRefreshTokens)) return current_;
        last_query_ = committed;
        index_committed(tokens, committed, guard);

        const int last_window = (committed - guard - rows) / kStride;
        windows_.resize(last_window + 1);
        touched_.clear();
        const int tail_begin = std::max(0, committed - kTail);
        // If the same phrase is already nearby, a historical occurrence is
        // weak evidence that the drafter benefits from replacing local KV.
        std::array<uint64_t, 3 * kNearby> local{};
        int local_count = 0;
        for (int pos = std::max(0, tail_begin - kNearby); pos + 2 <= tail_begin; ++pos) {
            for (int length = 2; length <= 4 && pos + length <= tail_begin; ++length) {
                local[local_count++] = key(tokens, pos, length);
            }
        }
        std::sort(local.begin(), local.begin() + local_count);
        struct QueryGram {
            uint64_t hash;
            int length;
        };
        std::array<QueryGram, 3 * kTail> query{};
        int count = 0;
        for (int pos = tail_begin; pos + 2 <= committed; ++pos) {
            if (!is_word(tokens[pos], word_pieces)) continue;
            for (int length = 2; length <= 4 && pos + length <= committed; ++length) {
                if (is_word(tokens[pos + length - 1], word_pieces)) {
                    query[count++] = {key(tokens, pos, length), length};
                }
            }
        }
        std::sort(query.begin(), query.begin() + count,
                  [](const QueryGram& a, const QueryGram& b) { return a.hash < b.hash; });

        std::array<Evidence, 3 * kTail> evidence{};
        int evidence_count = 0;
        for (int gram = 0; gram < count; ++gram) {
            const auto [hash, length] = query[gram];
            // Phrases repeated within the query are also locally available.
            if ((gram > 0 && query[gram - 1].hash == hash) ||
                (gram + 1 < count && query[gram + 1].hash == hash)) continue;
            const auto found = index_.find(hash);
            if (found == index_.end() || found->second.count > kMaxHits ||
                std::binary_search(local.begin(), local.begin() + local_count, hash)) continue;

            const int base_weight = length == 2 ? 3 : (length == 3 ? 5 : 7);
            const int weight = std::max(1, base_weight / found->second.count);
            evidence[evidence_count++] = {&found->second, length, weight};
        }
        if (hierarchical) shortlist_blocks(evidence.data(), evidence_count, committed, guard, rows, last_window);

        for (int gram = 0; gram < evidence_count; ++gram) {
            const auto& [postings, length, weight] = evidence[gram];
            const auto& hits = *postings;
            for (int i = 0; i < hits.count; ++i) {
                const int hit = hits.starts[i];
                const int first = std::max(0, (hit + length - rows + kStride - 1) / kStride);
                const int last = std::min(last_window, hit / kStride);
                for (int slot = first; slot <= last; ++slot) {
                    if (hierarchical && !blocks_[slot / kBlockWindows].selected) continue;
                    auto& window = windows_[slot];
                    if (window.query != committed) {
                        window = {committed, -1, 0, 0};
                        touched_.push_back(slot);
                    }
                    if (window.last_gram == gram) continue;
                    window.last_gram = gram;
                    window.score += weight;
                    // Leave room after the match for the details being recalled.
                    const int offset = hit - slot * kStride;
                    window.distance += std::max(offset - rows / 4, rows / 4 - offset);
                }
            }
        }

        Match best;
        int best_distance = 0;
        for (int slot : touched_) {
            const int start = slot * kStride;
            const int score = windows_[slot].score;
            const int distance = windows_[slot].distance;
            if (score > best.score ||
                (score == best.score && (distance < best_distance ||
                 (distance == best_distance && start < best.start)))) {
                best = {start, score};
                best_distance = distance;
            }
        }
        const int threshold = gate ? gate : kMinScore;
        if (best.score < threshold) return current_ = {-1, best.score};

        if (current_.start >= 0) {
            const auto& incumbent = windows_[current_.start / kStride];
            if (incumbent.query == committed && incumbent.score >= threshold &&
                best.score < incumbent.score + kSwitchMargin) {
                current_.score = incumbent.score;
                return current_;
            }
        }
        return current_ = best;
    }

private:
    static constexpr int kTail = 128;
    static constexpr int kNearby = 256;
    static constexpr int kStride = 64;
    static constexpr int kMaxHits = 8;
    static constexpr int kRefreshTokens = 16;
    static constexpr int kMinScore = 12;
    static constexpr int kSwitchMargin = 4;

    struct Postings {
        std::array<int, kMaxHits> starts{};
        int count = 0;
    };
    struct Evidence {
        const Postings* postings;
        int length;
        int weight;
    };
    static constexpr int kBlockWindows = 16; // 1,024 tokens between block starts.
    static constexpr int kShortlist = 4;
    struct Block {
        int last_gram = -1;
        int score = 0;
        bool selected = false;
    };

    void shortlist_blocks(const Evidence* evidence, int count, int committed, int guard,
                          int rows, int last_window) {
        blocks_.assign(last_window / kBlockWindows + 1, {});
        block_order_.clear();
        for (int gram = 0; gram < count; ++gram) {
            const auto& [postings, length, weight] = evidence[gram];
            for (int i = 0; i < postings->count; ++i) {
                const int hit = postings->starts[i];
                if (hit + length > committed - guard) continue;
                const int first = std::max(0, (hit + length - rows + kStride - 1) / kStride);
                const int last = std::min(last_window, hit / kStride);
                if (first > last) continue;
                for (int block = first / kBlockWindows; block <= last / kBlockWindows; ++block) {
                    auto& stats = blocks_[block];
                    if (stats.last_gram == gram) continue;
                    if (stats.score == 0) block_order_.push_back(block);
                    stats.last_gram = gram;
                    stats.score += weight;
                }
            }
        }
        const auto end = block_order_.begin() + std::min<size_t>(kShortlist, block_order_.size());
        std::partial_sort(block_order_.begin(), end, block_order_.end(), [&](int a, int b) {
            return blocks_[a].score > blocks_[b].score || (blocks_[a].score == blocks_[b].score && a < b);
        });
        for (auto it = block_order_.begin(); it != end; ++it) blocks_[*it].selected = true;
        if (current_.start >= 0) blocks_[current_.start / (kStride * kBlockWindows)].selected = true;
    }

    struct Window {
        int query = -1;
        int last_gram = 0;
        int score = 0;
        int distance = 0;
    };

    static bool is_word(int32_t token, const std::vector<uint8_t>& word_pieces) {
        return token >= 0 && static_cast<size_t>(token) < word_pieces.size() && word_pieces[token];
    }

    static uint64_t key(const std::vector<int32_t>& tokens, int start, int length) {
        uint64_t hash = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(length);
        for (int i = 0; i < length; ++i) {
            hash = (hash ^ static_cast<uint32_t>(tokens[start + i])) * 0x100000001b3ULL;
        }
        return hash;
    }

    std::unordered_map<uint64_t, Postings> index_;
    std::vector<Window> windows_;
    std::vector<Block> blocks_;
    std::vector<int> block_order_;
    std::vector<int> touched_;
    int indexed_end_ = 0;
    int last_query_ = -kRefreshTokens;
    Match current_;
};

} // namespace uka
