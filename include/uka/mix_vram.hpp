#pragma once

#include "uka/gguf.hpp"
#include <algorithm>
#include <cstdlib>

namespace uka {

inline constexpr uint64_t kVramGiB = 1ull << 30;
inline constexpr uint64_t kMixDefaultBudget = 310 * kVramGiB / 10;

inline uint64_t mix_vram_budget(const char* value) {
    if (!value || !*value) return kMixDefaultBudget;
    char* end = nullptr;
    const double bytes = std::strtod(value, &end) * kVramGiB;
    return !*end && bytes >= 1 && bytes < double(UINT64_MAX) ? uint64_t(bytes) : 0;
}

enum class OffloadMode { Auto, Local, Helper };

struct MixVram {
    uint64_t weights, gdn, scratch, mtp, kv, index, twx;
    uint64_t base() const { return weights + gdn + scratch + mtp; }
    uint64_t local() const { return base() + kv + index + twx; }
};

// MIX1 supports FP16 KV only. The exact compressed keys stay on the primary
// even when the helper owns the Twindex FP32 means and FP16 codes.
inline MixVram estimate_mix_vram(const Qwen4ExpConfig& c, uint64_t seq, uint64_t weights,
                                 bool twx, bool index, uint64_t mtp_weights) {
    const uint64_t state = uint64_t(c.ssm_state_size) * c.ssm_time_step_rank * c.ssm_state_size;
    const uint64_t conv = c.gdn_qkv_width() * (c.ssm_conv_kernel - 1);
    const uint64_t one_kv = 2 * seq * c.head_count_kv * c.key_length * sizeof(uint16_t);
    const uint64_t rows = ((seq + 3) / 4) * c.qsa_layer_count();
    // Dominant FP32 buffers from init_verify_scratch and mix::Runtime::init.
    // Include the one-layer FP16 staging window and leave room for smaller
    // decode buffers, packed activations, modules and allocator overhead.
    constexpr uint64_t batch = 1024, verify = 16, splits = 32, qsa_rows = 64;
    const uint64_t h = c.embedding_length, q = c.head_count * uint64_t(c.key_length);
    const uint64_t dense = batch * (7 * c.hc_dim() + 5 * h + 2 * c.gdn_qkv_width() +
        2 * c.ssm_inner_size + 3 * q + q / 2 + 2 * c.head_count_kv * c.key_length);
    const uint64_t moe = batch * (c.expert_used_count * (h + c.expert_ffn_length) + c.hc_dim());
    const uint64_t replay = verify * c.gdn_layer_count() * (2 * c.gdn_qkv_width() + 3 * c.ssm_inner_size);
    const uint64_t indexing = (twx || index) ? batch * c.qsa_layer_count() * c.indexer_qk_width() : 0;
    const uint64_t staging = std::min<uint64_t>(seq, 16384) * c.head_count_kv * c.key_length;
    const uint64_t scratch = sizeof(float) * (dense + moe + replay + indexing +
        qsa_rows * splits * q + staging) + (320ull << 20);
    return {weights, 2 * c.gdn_layer_count() * (state + conv) * sizeof(float),
            scratch, mtp_weights ? mtp_weights + one_kv : 0,
            one_kv * c.qsa_layer_count(),
            (twx || index) ? rows * c.indexer_key_length * sizeof(uint16_t) : 0,
            twx ? rows * (c.indexer_key_length * sizeof(float) + 64 * sizeof(uint16_t)) : 0};
}

// Moving from one chunk to four grows only the routed pairs and
// the per-token residual, three hidden rows, injection, index and token.
// Dense projection and recurrent scratch stay at one chunk.
inline uint64_t mix_route_bundle_bytes(const Qwen4ExpConfig& c, uint64_t chunk) {
    const uint64_t h = c.embedding_length, ffn = c.expert_ffn_length;
    const uint64_t per_pair = std::max(h, 2 * ffn) + ffn;
    const uint64_t per_token = c.hc_dim() + 3 * h + c.hc_count + c.indexer_key_length + 1;
    // Include the route buckets and allocation granularity.
    return 3 * chunk * sizeof(float) * (per_token + c.expert_used_count * per_pair) + (32ull << 20);
}

inline bool mix_route_bundle_fits(uint64_t bytes, uint64_t vocab, uint64_t available, uint64_t free) {
    // Leave the optional 3-bit greedy index, its radii and allocator margin
    // the same space it would have had without bundling.
    const uint64_t index = vocab * (2048 * 3 / 8 + sizeof(uint32_t)) + (160ull << 20);
    return available >= bytes + index && free >= bytes + index + kVramGiB;
}

struct MixPlacement {
    bool kv, twx;
    uint64_t primary;
};

inline MixPlacement place_mix(const MixVram& v, uint64_t budget, bool helper,
                              OffloadMode kv = OffloadMode::Auto,
                              OffloadMode twx = OffloadMode::Auto) {
    const bool move_kv = helper && (kv == OffloadMode::Helper ||
        (kv == OffloadMode::Auto && v.local() > budget));
    const auto remaining = v.local() - (move_kv ? v.kv : 0);
    const bool move_twx = move_kv && v.twx && (twx == OffloadMode::Helper ||
        (twx == OffloadMode::Auto && remaining > budget));
    return {move_kv, move_twx, remaining - (move_twx ? v.twx : 0)};
}

} // namespace uka
