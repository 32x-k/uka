#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace uka {

// Memory plan for one QSA layer whose committed FP16 K/V lives in coherent
// UMA memory.  The speculative tail is deliberately disjoint from the
// committed row range so an unaccepted verify token can never overwrite a
// committed position, even speculatively.
struct KvOffloadLayout {
    size_t k_offset = 0;
    size_t v_offset = 0;
    size_t k_scratch_offset = 0;
    size_t v_scratch_offset = 0;
    size_t committed_bytes = 0; // bytes in one of K or V, all KV heads
    size_t scratch_bytes = 0;   // bytes in one of K-scratch or V-scratch
    size_t total_bytes = 0;
    uint32_t scratch_slots = 0;
};

inline constexpr size_t kvoff_align_up(size_t value, size_t alignment = 4096) {
    return (value + alignment - 1) / alignment * alignment;
}

inline KvOffloadLayout make_kvoff_layout(uint32_t n_kv, uint32_t max_seq,
                                         uint32_t head_dim, uint32_t scratch_slots) {
    KvOffloadLayout out;
    out.scratch_slots = scratch_slots;
    out.committed_bytes = size_t(n_kv) * max_seq * head_dim * sizeof(uint16_t);
    out.scratch_bytes = size_t(n_kv) * scratch_slots * head_dim * sizeof(uint16_t);
    out.k_offset = 0;
    out.v_offset = kvoff_align_up(out.k_offset + out.committed_bytes);
    out.k_scratch_offset = kvoff_align_up(out.v_offset + out.committed_bytes);
    out.v_scratch_offset = kvoff_align_up(out.k_scratch_offset + out.scratch_bytes);
    out.total_bytes = kvoff_align_up(out.v_scratch_offset + out.scratch_bytes);
    return out;
}

// A short staging allocation must never truncate a verify prefix.
inline constexpr int kKvPrefetchRows = 131072;
inline bool kv_prefetch_enabled() {
    const char* value = std::getenv("UKA_KV_PREFETCH");
    return value && value[0] == '1' && value[1] == 0;
}
inline constexpr size_t kv_extra_stage_bytes(int seq, size_t heads, size_t dim, int existing) {
    const int rows = seq < kKvPrefetchRows ? seq : kKvPrefetchRows;
    return rows > existing ? size_t(rows - existing) * heads * dim * 2 * sizeof(uint16_t) : 0;
}
inline constexpr bool kv_prefix_fits(int rows, int capacity) {
    return rows > 0 && rows <= capacity && rows <= kKvPrefetchRows;
}

inline const char* kv_offload_override() {
    if (const char* value = std::getenv("UKA_KV_OFFLOAD_8060S")) return value;
    return std::getenv("UKA_KV_OFFLOAD_HELPER");
}

inline bool kv_offload_env_enabled() {
    const char* value = kv_offload_override();
    return value && value[0] != '\0' && value[0] != '0';
}

// Test-only escape hatch for running the same exact FP16 indexer selection
// with local R9700 KV.  Production offload enables this path implicitly.
inline bool kv_fp16_index_env_enabled() {
    const char* value = std::getenv("UKA_QSA_FP16_INDEX");
    return value && value[0] != '\0' && value[0] != '0';
}

inline bool kvoff_layout_disjoint(const KvOffloadLayout& layout) {
    const auto disjoint = [](size_t a0, size_t a1, size_t b0, size_t b1) {
        return a1 <= b0 || b1 <= a0;
    };
    const size_t k0 = layout.k_offset, k1 = layout.k_offset + layout.committed_bytes;
    const size_t v0 = layout.v_offset, v1 = layout.v_offset + layout.committed_bytes;
    const size_t ks0 = layout.k_scratch_offset, ks1 = layout.k_scratch_offset + layout.scratch_bytes;
    const size_t vs0 = layout.v_scratch_offset, vs1 = layout.v_scratch_offset + layout.scratch_bytes;
    return disjoint(k0, k1, v0, v1) && disjoint(k0, k1, ks0, ks1) &&
           disjoint(k0, k1, vs0, vs1) && disjoint(v0, v1, ks0, ks1) &&
           disjoint(v0, v1, vs0, vs1) && disjoint(ks0, ks1, vs0, vs1) &&
           vs1 <= layout.total_bytes;
}

} // namespace uka
