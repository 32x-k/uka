#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <memory>
#include <string>
#include <vector>

namespace uka {

// Each head starts a fresh page sequence: its packed offset changes on append.
// Published pages are immutable. Dirty pages are the ones whose handles differ
// from the corresponding page in the live snapshot.
struct CheckpointBlob {
    using Page = std::shared_ptr<const std::vector<uint8_t>>;
    static constexpr size_t page_bytes = 256 * 1024;

    std::string name;
    std::vector<uint8_t> bytes; // contiguous, independently mutable recurrent state
    size_t heads = 0;
    size_t head_bytes = 0;
    std::vector<Page> pages{};

    size_t size() const { return heads ? heads * head_bytes : bytes.size(); }
    size_t per_head() const { return head_bytes / page_bytes + (head_bytes % page_bytes != 0); }

    bool valid() const {
        if (!heads) return pages.empty() && !head_bytes;
        if (!bytes.empty() || head_bytes > SIZE_MAX / heads || pages.size() != heads * per_head())
            return false;
        for (size_t i = 0; i < pages.size(); ++i) {
            const size_t offset = (i % per_head()) * page_bytes;
            if (!pages[i] || pages[i]->size() != std::min(page_bytes, head_bytes - offset)) return false;
        }
        return true;
    }

    // Empty for append-only KV. Writers that replace committed rows mark the
    // affected pages in head-major order using the *new* per-head extent.
    using DirtyMask = std::span<const uint8_t>;

    // Only a snapshot known to still occupy the device prefix may be supplied.
    // read(head, offset, destination, length) never reads a clean prefix.
    template<class Read>
    bool capture(size_t count, size_t extent, const CheckpointBlob* live, Read read,
                 DirtyMask dirty = {}) {
        if (!count || extent > SIZE_MAX / count || live == this) return false;
        if (live && !live->valid()) return false;
        const size_t width = extent / page_bytes + (extent % page_bytes != 0);
        if (!dirty.empty() && dirty.size() != count * width) return false;
        std::vector<Page> next;
        next.reserve(count * width);
        if (live && (live->heads != count || live->head_bytes > extent || live->name != name))
            live = nullptr;
        for (size_t h = 0; h < count; ++h) {
            for (size_t p = 0; p < width; ++p) {
                const size_t off = p * page_bytes;
                const size_t n = std::min(page_bytes, extent - off);
                Page old;
                if (live && p < live->per_head() && (dirty.empty() || !dirty[h * width + p]))
                    old = live->pages[h * live->per_head() + p];
                if (old && old->size() == n) {
                    next.push_back(old);
                    continue;
                }
                std::vector<uint8_t> data(n);
                const size_t clean = old ? old->size() : 0;
                if (old) std::copy(old->begin(), old->end(), data.begin());
                if (!read(h, off + clean, data.data() + clean, n - clean)) return false;
                next.push_back(std::make_shared<const std::vector<uint8_t>>(std::move(data)));
            }
        }
        heads = count;
        head_bytes = extent;
        bytes.clear();
        pages = std::move(next);
        return true;
    }

    template<class Write>
    bool restore(const CheckpointBlob* live, Write write) const {
        if (!heads || !valid() || (live && !live->valid())) return false;
        for (size_t i = 0; i < pages.size(); ++i) {
            const size_t h = i / per_head(), p = i % per_head();
            if (live && live->name == name && live->heads == heads && p < live->per_head() &&
                live->pages[h * live->per_head() + p] == pages[i]) continue;
            if (!write(h, p * page_bytes, pages[i]->data(), pages[i]->size())) return false;
        }
        return true;
    }
};

} // namespace uka
