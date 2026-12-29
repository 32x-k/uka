#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace uka::detail {
// One immutable input chunk, one append-only output. Store offsets instead
// of pointers so reallocation of the output cannot invalidate a hit. Spans
// must be independent pre-tokens, never fragments of a larger BPE input.
class PieceCache {
    struct Entry {
        std::string_view bytes;
        size_t start = 0, count = 0;
    };
    std::vector<Entry> slots_;

public:
    explicit PieceCache(size_t bytes) : slots_(bytes >= 512 ? 1024 : 0) {}

    template <class Encode>
    void append(std::string_view bytes, std::vector<int32_t>& ids, Encode encode) {
        if (slots_.empty()) {
            encode();
            return;
        }
        auto& hit = slots_[std::hash<std::string_view>{}(bytes) % slots_.size()];
        const size_t start = ids.size();
        if (hit.bytes == bytes) {
            if (!hit.count) return;
            ids.resize(start + hit.count);
            std::copy_n(ids.data() + hit.start, hit.count, ids.data() + start);
            return;
        }
        encode();
        hit = {bytes, start, ids.size() - start};
    }
};
} // namespace uka::detail
