#pragma once

#include <cstdlib>

namespace uka {

// Opt-in CASCADE_EP micro-batch scheduling for EXL3 prefill.  The env is
// deliberately tri-state: unset means "use the legacy default pipeline"
// (so existing launches remain bit-for-bit unchanged), while a numeric value
// selects the requested number of cascade chunks.  Four is the implementation
// maximum because each chunk owns pinned exchange generations and sync events.
inline constexpr int kMaxPrefillCascadeChunks = 4;

inline int prefill_cascade_env_chunks(const char* value) {
    if (!value || !*value) return 0; // unset/empty: legacy default pipeline
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || v < 1) return 1;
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

} // namespace uka
