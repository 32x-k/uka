#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string_view>

namespace uka {

inline constexpr std::array kTreeEvictNodes{4, 6, 8};

struct TreeEvictCostRow {
    int context;
    std::array<double, kTreeEvictNodes.size()> round_ms;
};

// R9700 + 8060S, Qwen3.8-Flash-Next EXL3 + DFlash2. See docs/tree_evict_lut.json.
inline constexpr std::array<TreeEvictCostRow, 9> kTreeEvictCosts{{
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

inline bool tree_evict_requested() {
    const char* value = std::getenv("UKA_TREE_EVICT");
    return value && std::string_view(value) == "1";
}

inline double tree_evict_round_cost(size_t index, int context) {
    const auto upper = std::lower_bound(kTreeEvictCosts.begin(), kTreeEvictCosts.end(), context,
        [](const TreeEvictCostRow& row, int pos) { return row.context < pos; });
    if (upper == kTreeEvictCosts.begin()) return upper->round_ms[index];
    if (upper == kTreeEvictCosts.end()) return kTreeEvictCosts.back().round_ms[index];
    const auto& lower = *(upper - 1);
    const double fraction = double(context - lower.context) / (upper->context - lower.context);
    return lower.round_ms[index] + fraction * (upper->round_ms[index] - lower.round_ms[index]);
}

} // namespace uka
