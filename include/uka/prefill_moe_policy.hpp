#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace uka {

// A cold expert can consume the pinned FP16 activations. Prove residency for
// every expert before routing, including experts absent from this microbatch.
constexpr bool prefill_all_experts_resident(std::span<const int32_t> hot_slots, int expert_count) {
    return expert_count > 0 && hot_slots.size() == static_cast<std::size_t>(expert_count) &&
           std::ranges::all_of(hot_slots, [](int32_t slot) { return slot >= 0; });
}

} // namespace uka
