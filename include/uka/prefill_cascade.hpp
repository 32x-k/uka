#pragma once

#include <cstdlib>
#include <string_view>

namespace uka {

// CASCADE_EP uses two prefill chunks by default. The legacy pipeline is
// selected explicitly by 0, 1, off, or false. Each
// chunk owns pinned exchange generations and sync events, limiting the count.
inline constexpr int kMaxPrefillCascadeChunks = 4;

inline int prefill_cascade_env_chunks(const char* value) {
    if (!value || !*value) return 2; // unset/empty: two chunks
    const std::string_view setting(value);
    if (setting == "off" || setting == "false") return 0;
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || v < 0) return 1;
    if (v <= 1) return 0; // legacy A/B pipeline
    return v > kMaxPrefillCascadeChunks ? kMaxPrefillCascadeChunks : int(v);
}

// Balanced contiguous chunk sizes in original token order.  Any remainder is
// placed in the later chunks: the first chunk is kept minimally small so its
// router/cold-expert work reaches the helper as early as possible, while the
// concatenated row order remains exactly the input order.
inline void prefill_cascade_chunk_sizes(int T, int chunks, int* out) {
    if (chunks < 1) chunks = 1;
    if (chunks > kMaxPrefillCascadeChunks) chunks = kMaxPrefillCascadeChunks;
    const int base = T / chunks;
    const int rem = T % chunks;
    for (int i = 0; i < chunks; ++i) {
        const int tail_index = i - (chunks - rem);
        out[i] = base + (rem > 0 && tail_index >= 0 ? 1 : 0);
    }
}

// Fixed per-generation stride used by the runtime.  Basing it on the scratch
// cap rather than the current T keeps generations disjoint when the final
// prefill chunk is short.
inline constexpr int prefill_cascade_token_stride(int max_T, int chunks) {
    return (max_T + chunks - 1) / chunks;
}

// Conservative bitwise-lossless activation shape.  Two chunks are exactly the
// legacy ASAP halves, so every T keeps the same GDN invocation boundaries.
// Four chunks are enabled only when each quarter is a whole GDN WY chunk
// (32 rows) and each legacy half splits exactly in two; otherwise the runtime
// deliberately falls back to the legacy two-half pipeline rather than risking
// a different mathematical chunking of the recurrent state scan.  Odd counts
// cannot subdivide the two legacy halves uniformly and are therefore inert.
inline constexpr bool prefill_cascade_shape_safe(int T, int chunks) {
    if (chunks == 2) return T >= 2;
    if (chunks == 4) return T % 128 == 0;
    return false;
}

// Whole first prompt, in the dense QSA range. Shorter prompts already use
// one batch. Keep the two-way pipeline for larger chunks and continuations.
inline constexpr bool prefill_join_shape(int rows, int total, int pos0, int index_budget) {
    return rows >= 64 && rows <= 128 && rows == total && pos0 == 0 && rows <= index_budget;
}

// The WY scan, four-token indexer pooling and masked attention all depend
// on the original call boundaries, even when projections and FFNs are joined.
template <class F>
inline void prefill_attention_parts(int rows, bool joined, F&& issue) {
    if (joined) {
        issue(0, rows / 2);
        issue(rows / 2, rows - rows / 2);
    } else {
        issue(0, rows);
    }
}

} // namespace uka
