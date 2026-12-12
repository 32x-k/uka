#pragma once

#include "uka/env_flags.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string_view>

namespace uka {

enum class TreeEvictSet { Legacy, Compact, Wide, Qwen35BAllHot, Qwen125BExl3_4bpw };

// Runtime profile axes that determine whether a measured round-cost LUT is
// applicable. The LUTs are performance measurements, not model-independent
// constants: bitrate, geometry, placement, KV layout, GPU pair, and drafter
// depth all change the width cost curve.
struct TreeEvictProfile {
    bool exl3 = false;
    uint32_t embedding_length = 0;
    uint32_t block_count = 0;
    uint32_t expert_count = 0;
    uint32_t expert_used_count = 0;
    uint32_t expert_ffn_length = 0;
    uint32_t vocab_size = 0;
    double nominal_bpw = 0.0;       // EXL3 quantization_config bits; 0 = unknown / GGUF
    int hot_per_layer = 0;
    bool hot_uniform = false;
    uint64_t placement_fp = 0;
    bool kv_int8 = false;
    bool dual_gpu = false;
    std::string_view primary_arch;
    std::string_view helper_arch;
    int draft_max_tokens = 0;
    bool device_moe_decode = false;
    bool parallel_gguf_tree = false;
    bool treewy = false;
};

// Frozen-profile placement fingerprints for the documented calibration arms.
// These are the engine's exact hot_slot FNV-1a fingerprints (not file hashes):
// uka-check-baseline/hot_profile.frozen with uniform 320/360 slots on the 125B
// 48x512 geometry, uniform 180 slots on the same geometry for the 4.05bpw
// Vemloir calibration, and identity all-hot placement on the 35B 40x256 geometry.
inline constexpr uint64_t kTreeEvictFrozenFp320 = 0x52dd567b024e4381ULL;
inline constexpr uint64_t kTreeEvictFrozenFp360 = 0xb9b1c58b03b34909ULL;
inline constexpr uint64_t kTreeEvict35BAllHotFp = 0x85100e01935ba963ULL;
inline constexpr uint64_t kTreeEvict4bpwUniform180Fp = 0x1c887fda516526bfULL;

enum class TreeEvictLutStatus { Exact, Uncalibrated, Mismatch };
struct TreeEvictLutAssessment {
    TreeEvictLutStatus status = TreeEvictLutStatus::Mismatch;
    const char* reason = "unassessed";
};

inline bool tree_evict_qwen125b_geometry(const TreeEvictProfile& p) {
    return p.embedding_length == 2560 && p.block_count == 48 &&
           p.expert_count == 512 && p.expert_used_count == 10 &&
           p.expert_ffn_length == 640 && p.vocab_size == 248320;
}

inline bool tree_evict_qwen35b_geometry(const TreeEvictProfile& p) {
    return p.embedding_length == 2048 && p.block_count == 40 &&
           p.expert_count == 256;
}

inline bool tree_evict_gfx1201_1151_pair(const TreeEvictProfile& p) {
    return p.dual_gpu && p.primary_arch.starts_with("gfx1201") &&
           p.helper_arch.starts_with("gfx1151");
}

// Classify the applicability of a compile-time LUT without changing width
// selection. Exact means the profile matches a documented calibration arm;
// Uncalibrated means the LUT remains usable but is outside its measured
// placement/runtime envelope; Mismatch means a core model/backend/quantization
// assumption differs and silent reuse can invert throughput.
inline TreeEvictLutAssessment tree_evict_assess_lut(TreeEvictSet set, const TreeEvictProfile& p) {
    constexpr double kLowBpw = 2.18;
    const bool low_bpw = p.nominal_bpw >= kLowBpw - 0.15 && p.nominal_bpw <= kLowBpw + 0.15;
    const bool all_hot = p.expert_count != 0 && p.hot_per_layer >= static_cast<int>(p.expert_count);

    if (set == TreeEvictSet::Qwen125BExl3_4bpw) {
        constexpr double k4bpw = 4.05;
        const bool measured_bpw = p.nominal_bpw >= k4bpw - 0.15 && p.nominal_bpw <= k4bpw + 0.15;
        if (!p.exl3)
            return {TreeEvictLutStatus::Mismatch, "4.05bpw EXL3 LUT selected for a GGUF backend"};
        if (!tree_evict_qwen125b_geometry(p))
            return {TreeEvictLutStatus::Mismatch, "4.05bpw EXL3 LUT selected for different model geometry"};
        if (!measured_bpw)
            return {TreeEvictLutStatus::Mismatch, "EXL3 bitrate differs from the measured 4.05bpw LUT"};
        if (p.kv_int8)
            return {TreeEvictLutStatus::Uncalibrated, "measured 4.05bpw LUT used FP16 KV"};
        if (!tree_evict_gfx1201_1151_pair(p))
            return {TreeEvictLutStatus::Uncalibrated, "measured 4.05bpw LUT used the R9700+8060S gfx1201/gfx1151 pair"};
        if (!p.hot_uniform || p.hot_per_layer != 180)
            return {TreeEvictLutStatus::Uncalibrated,
                    "hot-expert placement is outside the measured uniform-180 4.05bpw LUT envelope"};
        if (p.placement_fp != kTreeEvict4bpwUniform180Fp)
            return {TreeEvictLutStatus::Uncalibrated,
                    "hot-expert placement fingerprint differs from the measured uniform-180 4.05bpw LUT profile"};
        if (p.draft_max_tokens != 15)
            return {TreeEvictLutStatus::Uncalibrated,
                    "DFlash2 depth differs from the measured 15-token 4.05bpw LUT profile"};
        return {TreeEvictLutStatus::Exact, "measured 125B EXL3 4.05bpw uniform-180 profile"};
    }

    if (set == TreeEvictSet::Qwen35BAllHot) {
        if (p.exl3 || !tree_evict_qwen35b_geometry(p))
            return {TreeEvictLutStatus::Mismatch, "35B all-hot GGUF LUT selected for non-35B-GGUF geometry"};
        if (!all_hot)
            return {TreeEvictLutStatus::Mismatch, "35B LUT requires all-expert R9700 residency"};
        if (!p.device_moe_decode || !p.parallel_gguf_tree || p.treewy)
            return {TreeEvictLutStatus::Mismatch, "35B LUT requires device-dispatched parallel GGUF tree mode"};
        if (p.kv_int8 || p.draft_max_tokens != 7 || !p.primary_arch.starts_with("gfx1201"))
            return {TreeEvictLutStatus::Uncalibrated, "35B runtime/KV/drafter profile is outside the measured LUT"};
        if (p.placement_fp != kTreeEvict35BAllHotFp)
            return {TreeEvictLutStatus::Uncalibrated, "35B placement fingerprint differs from the all-hot LUT profile"};
        return {TreeEvictLutStatus::Exact, "measured 35B-A3B all-hot GGUF profile"};
    }

    if (!p.exl3)
        return {TreeEvictLutStatus::Mismatch, "125B EXL3 LUT selected for a GGUF backend"};
    if (!tree_evict_qwen125b_geometry(p))
        return {TreeEvictLutStatus::Mismatch, "125B EXL3 LUT selected for different model geometry"};
    if (p.nominal_bpw >= 3.0)
        return {TreeEvictLutStatus::Mismatch, "EXL3 bitrate is approximately 4bpw-class, not the measured 2.18bpw LUT"};
    if (p.nominal_bpw <= 0.0)
        return {TreeEvictLutStatus::Uncalibrated, "EXL3 nominal bitrate is unknown"};
    if (!low_bpw)
        return {TreeEvictLutStatus::Uncalibrated, "EXL3 nominal bitrate differs from measured 2.18bpw"};
    if (!p.kv_int8)
        return {TreeEvictLutStatus::Uncalibrated, "measured 125B LUT used INT8 KV"};
    if (!tree_evict_gfx1201_1151_pair(p))
        return {TreeEvictLutStatus::Uncalibrated, "measured 125B LUT used the R9700+8060S gfx1201/gfx1151 pair"};

    const bool measured_count = p.hot_uniform &&
        (p.hot_per_layer == 360 || (set == TreeEvictSet::Compact && p.hot_per_layer == 320));
    if (!measured_count) {
        return {TreeEvictLutStatus::Uncalibrated,
                "hot-expert placement is outside the measured 320/360 uniform-profile LUT envelope"};
    }
    const uint64_t expected_fp = p.hot_per_layer == 320 ? kTreeEvictFrozenFp320 : kTreeEvictFrozenFp360;
    if (p.placement_fp != expected_fp) {
        return {TreeEvictLutStatus::Uncalibrated,
                "hot-expert placement fingerprint differs from the frozen measured LUT profile"};
    }
    return {TreeEvictLutStatus::Exact, "measured 125B EXL3 2.18bpw placement profile"};
}

inline constexpr std::array kTreeEvictNodes{4, 6, 8};
inline constexpr std::array kTreeEvictCompactNodes{2, 4, 6, 8};
inline constexpr std::array kTreeEvictWideNodes{2, 4, 6, 8, 10, 12};
inline constexpr std::array kTreeEvictN1Nodes{1, 4, 6, 8};
inline constexpr std::array kTreeEvictCompactN1Nodes{1, 2, 4, 6, 8};
inline constexpr std::array kTreeEvictMeasuredAllNodes{2, 3, 4, 5, 6, 7, 8};
inline constexpr std::array kTreeEvictMeasuredAllN1Nodes{1, 2, 3, 4, 5, 6, 7, 8};
inline constexpr std::array kTreeEvictWideN1Nodes{1, 2, 4, 6, 8, 10, 12};
inline constexpr std::array<double, 7> kTreeEvict4bpwMeasuredCosts{
    37.961, 44.169, 49.894, 53.938, 57.891, 63.529, 68.575
};

template <size_t Width>
struct TreeEvictCostRow {
    int context;
    std::array<double, Width> round_ms;
};

// R9700 + 8060S, Qwen3.8-Flash-Next EXL3 + DFlash2. See docs/tree_evict_lut.json.
inline constexpr std::array<TreeEvictCostRow<kTreeEvictNodes.size()>, 9> kTreeEvictCosts{{
    {0, {51.116897, 58.500201, 64.620272}},
    {1024, {42.044047, 49.645713, 54.045552}},
    {2048, {44.532279, 52.862233, 58.176198}},
    {3072, {42.448291, 49.219381, 53.793189}},
    {4096, {45.856236, 55.302474, 62.013646}},
    {5120, {45.591094, 54.639200, 60.668787}},
    {6144, {43.730722, 51.151252, 57.350115}},
    {7168, {43.817225, 50.554529, 55.497291}},
    {8192, {42.640899, 48.597752, 52.814357}},
}};

inline constexpr std::array<TreeEvictCostRow<kTreeEvictWideNodes.size()>, 9> kTreeEvictWideCosts{{
    {0, {39.050793, 43.269723, 49.036976, 52.874609, 107.641338, 123.078208}},
    {1024, {40.671093, 46.105132, 52.530173, 56.648523, 111.299012, 127.080898}},
    {2048, {42.071628, 47.769176, 55.739521, 60.301899, 117.276042, 139.383984}},
    {3072, {41.077071, 45.354735, 52.714060, 56.620678, 112.364346, 127.123242}},
    {4096, {42.512637, 48.683705, 58.419808, 64.474750, 128.202448, 149.432002}},
    {5120, {42.642339, 48.425488, 56.870980, 62.655212, 122.202171, 145.340704}},
    {6144, {41.718274, 47.177687, 54.170577, 59.651588, 114.179543, 131.746238}},
    {7168, {41.704061, 47.057138, 53.413071, 57.877817, 112.424737, 126.604709}},
    {8192, {39.881355, 45.572190, 51.985090, 55.857357, 110.774943, 125.536434}},
}};

inline constexpr std::array<TreeEvictCostRow<kTreeEvictCompactNodes.size()>, 13> kTreeEvictCompactCosts{{
    {0, {35.652187, 39.616170, 45.537470, 49.646245}},
    {1024, {37.337267, 42.173921, 49.600690, 53.752778}},
    {2048, {38.929815, 44.758612, 52.701557, 57.478008}},
    {3072, {38.141286, 42.519801, 49.388229, 53.789355}},
    {4096, {39.115651, 45.495085, 54.952849, 61.382210}},
    {5120, {39.438151, 45.108214, 53.764300, 59.528780}},
    {6144, {38.138573, 43.489026, 50.890530, 56.697102}},
    {7168, {37.921182, 43.279881, 49.948413, 54.853318}},
    {8192, {36.474944, 42.171648, 48.163126, 52.093412}},
    {16384, {44.738195, 54.414865, 65.275544, 76.065232}},
    {32768, {43.876922, 54.693365, 68.961229, 80.592287}},
    {65536, {46.699694, 58.824652, 72.656547, 86.227776}},
    {131072, {53.121477, 72.522971, 93.633909, 112.319435}},
}};

// R9700 + 8060S, Qwen3.8-Flash-Next EXL3 4.05bpw H8, uniform 180 hot
// experts, FP16 KV, DFlash2. Values are median total round milliseconds;
// the corresponding verify-only measurements are kept in the P2+P3 report.
inline constexpr std::array<TreeEvictCostRow<kTreeEvictCompactNodes.size()>, 9> kTreeEvict4bpwCosts{{
    {0, {51.357417, 65.287228, 74.131000, 85.457648}},
    {1024, {46.408422, 58.357292, 66.060339, 74.955429}},
    {2048, {48.067839, 58.863274, 66.218073, 76.581502}},
    {3072, {47.994099, 58.877373, 65.951939, 74.766816}},
    {4096, {47.732972, 60.916884, 67.405100, 76.917049}},
    {5120, {68.220368, 100.169742, 113.212791, 133.467431}},
    {6144, {74.692407, 101.280698, 110.260117, 129.829247}},
    {7168, {72.765748, 105.470540, 116.893621, 138.444117}},
    {8192, {55.088352, 68.753416, 78.606977, 90.222110}},
}};

inline constexpr std::array<TreeEvictCostRow<1>, 2> kTreeEvict4bpwPlainM1Costs{{
    {0, {30.710581}},
    {8192, {30.710581}},
}};
inline constexpr std::array<TreeEvictCostRow<1>, 9> kTreeEvict4bpwDraftCosts{{
    {0, {4.802253}},
    {1024, {5.987595}},
    {2048, {6.838256}},
    {3072, {6.893834}},
    {4096, {6.906790}},
    {5120, {7.390773}},
    {6144, {7.374918}},
    {7168, {7.403730}},
    {8192, {6.984855}},
}};

inline constexpr std::array<TreeEvictCostRow<1>, 2> kTreeEvictPlainM1Costs{{
    {0, {1000.0 / 45.7}},
    {131072, {1000.0 / 41.82}},
}};
inline constexpr double kTreeEvictN1DraftMs = 2.5;

inline constexpr std::array kTreeEvict35BNodes{2, 4, 6, 8, 12, 16};
inline constexpr std::array kTreeEvict35BN1Nodes{1, 2, 4, 6, 8, 12, 16};

// R9700 all-hot Qwen4-35B-A3B, parallel GGUF tree with direct verify launches.
inline constexpr std::array<TreeEvictCostRow<kTreeEvict35BN1Nodes.size()>, 2> kTreeEvict35BVerify{{
    {32, {10.65, 16.10, 19.70, 21.98, 28.05, 36.53, 46.07}},
    {2112, {10.77, 15.99, 19.07, 21.30, 27.82, 37.47, 46.84}},
}};
inline constexpr std::array<TreeEvictCostRow<1>, 2> kTreeEvict35BDraft{{
    {32, {2.16}},
    {2112, {2.36}},
}};

inline TreeEvictSet tree_evict_set() {
    if (const char* wide = std::getenv("UKA_TREE_EVICT_WIDE"); wide && std::string_view(wide) == "1")
        return TreeEvictSet::Wide;
    if (!env_flag_default_on(std::getenv("UKA_TREE_EVICT_COMPACT")))
        return TreeEvictSet::Legacy;
    return TreeEvictSet::Compact;
}

inline bool tree_evict_n1_allowed() {
    return env_flag_default_on(std::getenv("UKA_TREE_EVICT_ALLOW_N1"));
}

inline int tree_evict_min_nodes() {
    const char* value = std::getenv("UKA_TREE_EVICT_MIN_NODES");
    if (!value || !*value) return 1;
    const int parsed = std::atoi(value);
    return std::max(1, parsed);
}

inline double tree_evict_expect_scale() {
    const char* value = std::getenv("UKA_TREE_EVICT_EXPECT_SCALE");
    if (!value || !*value) return 1.0;
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) return 1.0;
    return parsed;
}

inline bool tree_evict_measured_cost_mode() {
    const char* value = std::getenv("UKA_TREE_EVICT_MODE");
    if (!value || !*value) return true;
    return std::string_view(value) == "measured" || std::string_view(value) == "measured-all";
}

inline bool tree_evict_measured_all_nodes() {
    const char* value = std::getenv("UKA_TREE_EVICT_MODE");
    return !value || !*value || std::string_view(value) == "measured-all";
}

inline double tree_evict_cost_override(int nodes) {
    const char* value = nullptr;
    switch (nodes) {
        case 2: value = std::getenv("UKA_TREE_EVICT_COST_N2"); break;
        case 3: value = std::getenv("UKA_TREE_EVICT_COST_N3"); break;
        case 4: value = std::getenv("UKA_TREE_EVICT_COST_N4"); break;
        case 5: value = std::getenv("UKA_TREE_EVICT_COST_N5"); break;
        case 6: value = std::getenv("UKA_TREE_EVICT_COST_N6"); break;
        case 7: value = std::getenv("UKA_TREE_EVICT_COST_N7"); break;
        case 8: value = std::getenv("UKA_TREE_EVICT_COST_N8"); break;
        default: return 0.0;
    }
    if (!value || !*value) return 0.0;
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0) return 0.0;
    return parsed;
}

inline double tree_evict_4bpw_measured_cost(int nodes) {
    if (nodes < 2 || nodes > 8) return 0.0;
    return kTreeEvict4bpwMeasuredCosts[static_cast<size_t>(nodes - 2)];
}

inline std::span<const int> tree_evict_verify_nodes(TreeEvictSet set) {
    switch (set) {
        case TreeEvictSet::Qwen35BAllHot: return kTreeEvict35BNodes;
        case TreeEvictSet::Qwen125BExl3_4bpw:
            if (tree_evict_measured_all_nodes()) return kTreeEvictMeasuredAllNodes;
            return kTreeEvictCompactNodes;
        case TreeEvictSet::Compact: return kTreeEvictCompactNodes;
        case TreeEvictSet::Wide: return kTreeEvictWideNodes;
        default: return kTreeEvictNodes;
    }
}

inline std::span<const int> tree_evict_nodes(TreeEvictSet set) {
    if (tree_evict_n1_allowed()) {
        switch (set) {
            case TreeEvictSet::Qwen35BAllHot: return kTreeEvict35BN1Nodes;
            case TreeEvictSet::Qwen125BExl3_4bpw:
                if (tree_evict_measured_all_nodes()) return kTreeEvictMeasuredAllN1Nodes;
                return kTreeEvictCompactN1Nodes;
            case TreeEvictSet::Compact: return kTreeEvictCompactN1Nodes;
            case TreeEvictSet::Wide: return kTreeEvictWideN1Nodes;
            default: return kTreeEvictN1Nodes;
        }
    }
    return tree_evict_verify_nodes(set);
}

inline bool tree_evict_requested() {
    return env_flag_default_on(std::getenv("UKA_TREE_EVICT"));
}

template <size_t Width, size_t Rows>
inline double tree_evict_round_cost(const std::array<TreeEvictCostRow<Width>, Rows>& costs,
                                    size_t index, int context) {
    const auto upper = std::lower_bound(costs.begin(), costs.end(), context,
        [](const auto& row, int pos) { return row.context < pos; });
    if (upper == costs.begin()) return upper->round_ms[index];
    if (upper == costs.end()) return costs.back().round_ms[index];
    const auto& lower = *(upper - 1);
    const double fraction = double(context - lower.context) / (upper->context - lower.context);
    return lower.round_ms[index] + fraction * (upper->round_ms[index] - lower.round_ms[index]);
}

inline double tree_evict_plain_m1_cost(int context) {
    return tree_evict_round_cost(kTreeEvictPlainM1Costs, 0, context);
}

inline double tree_evict_round_cost(TreeEvictSet set, int nodes, int context) {
    if (set == TreeEvictSet::Qwen35BAllHot) {
        const auto it = std::find(kTreeEvict35BN1Nodes.begin(), kTreeEvict35BN1Nodes.end(), nodes);
        if (it == kTreeEvict35BN1Nodes.end()) return 0.0;
        const size_t index = static_cast<size_t>(it - kTreeEvict35BN1Nodes.begin());
        return tree_evict_round_cost(kTreeEvict35BVerify, index, context) +
               tree_evict_round_cost(kTreeEvict35BDraft, 0, context);
    }
    if (nodes == 1) {
        if (set == TreeEvictSet::Qwen125BExl3_4bpw)
            return tree_evict_round_cost(kTreeEvict4bpwPlainM1Costs, 0, context) +
                   tree_evict_round_cost(kTreeEvict4bpwDraftCosts, 0, context);
        return tree_evict_plain_m1_cost(context) + kTreeEvictN1DraftMs;
    }
    const bool measured_qwen = set == TreeEvictSet::Qwen125BExl3_4bpw && tree_evict_measured_cost_mode();
    if (measured_qwen) {
        const double override_cost = tree_evict_cost_override(nodes);
        if (override_cost > 0.0) return override_cost;
        return tree_evict_4bpw_measured_cost(nodes);
    }
    const auto widths = tree_evict_verify_nodes(set);
    const auto it = std::find(widths.begin(), widths.end(), nodes);
    if (it == widths.end()) return 0.0;
    const size_t index = static_cast<size_t>(it - widths.begin());
    switch (set) {
        case TreeEvictSet::Qwen125BExl3_4bpw: return tree_evict_round_cost(kTreeEvict4bpwCosts, index, context);
        case TreeEvictSet::Compact: return tree_evict_round_cost(kTreeEvictCompactCosts, index, context);
        case TreeEvictSet::Wide: return tree_evict_round_cost(kTreeEvictWideCosts, index, context);
        default: return tree_evict_round_cost(kTreeEvictCosts, index, context);
    }
}

} // namespace uka
