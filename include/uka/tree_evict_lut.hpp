#pragma once

#include "uka/env_flags.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <string_view>

namespace uka {

enum class TreeEvictSet { Legacy, Compact, Wide, Qwen35BAllHot };

inline constexpr std::array kTreeEvictNodes{4, 6, 8};
inline constexpr std::array kTreeEvictCompactNodes{2, 4, 6, 8};
inline constexpr std::array kTreeEvictWideNodes{2, 4, 6, 8, 10, 12};
inline constexpr std::array kTreeEvictN1Nodes{1, 4, 6, 8};
inline constexpr std::array kTreeEvictCompactN1Nodes{1, 2, 4, 6, 8};
inline constexpr std::array kTreeEvictWideN1Nodes{1, 2, 4, 6, 8, 10, 12};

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

inline std::span<const int> tree_evict_verify_nodes(TreeEvictSet set) {
    switch (set) {
        case TreeEvictSet::Qwen35BAllHot: return kTreeEvict35BNodes;
        case TreeEvictSet::Compact: return kTreeEvictCompactNodes;
        case TreeEvictSet::Wide: return kTreeEvictWideNodes;
        default: return kTreeEvictNodes;
    }
}

inline std::span<const int> tree_evict_nodes(TreeEvictSet set) {
    if (tree_evict_n1_allowed()) {
        switch (set) {
            case TreeEvictSet::Qwen35BAllHot: return kTreeEvict35BN1Nodes;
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
    if (nodes == 1) return tree_evict_plain_m1_cost(context) + kTreeEvictN1DraftMs;
    const auto widths = tree_evict_verify_nodes(set);
    const auto it = std::find(widths.begin(), widths.end(), nodes);
    if (it == widths.end()) return 0.0;
    const size_t index = static_cast<size_t>(it - widths.begin());
    switch (set) {
        case TreeEvictSet::Compact: return tree_evict_round_cost(kTreeEvictCompactCosts, index, context);
        case TreeEvictSet::Wide: return tree_evict_round_cost(kTreeEvictWideCosts, index, context);
        default: return tree_evict_round_cost(kTreeEvictCosts, index, context);
    }
}

} // namespace uka
