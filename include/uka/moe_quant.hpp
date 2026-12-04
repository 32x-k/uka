#pragma once

#include "uka/quant.hpp"

namespace uka {

inline constexpr bool moe_stage1_type_supported(TensorType t) {
    return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K || t == TensorType::IQ4_XS;
}

inline constexpr bool moe_down_type_supported(TensorType t) {
    return t == TensorType::Q5_1 || t == TensorType::Q8_0 ||
           t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K;
}

inline constexpr bool moe_stage1_types_supported(TensorType gate, TensorType up) {
    if (!moe_stage1_type_supported(gate) || !moe_stage1_type_supported(up)) return false;
    if (gate == TensorType::IQ4_XS || up == TensorType::IQ4_XS) return gate == up;
    return true;
}

inline constexpr bool moe_types_supported(TensorType gate, TensorType up, TensorType down) {
    return moe_stage1_types_supported(gate, up) && moe_down_type_supported(down);
}

inline constexpr bool moe_wmma_stage1_types(TensorType gate, TensorType up) {
    return (gate == TensorType::Q4_K || gate == TensorType::Q5_K) &&
           (up   == TensorType::Q4_K || up   == TensorType::Q5_K);
}

inline constexpr bool moe_wmma_stage2_type(TensorType down) {
    return down == TensorType::Q5_1 || down == TensorType::Q8_0;
}

inline constexpr uint32_t moe_k_block_bytes(TensorType t) {
    return t == TensorType::Q4_K ? 144u :
           t == TensorType::Q5_K ? 176u :
           t == TensorType::Q6_K ? 210u : 0u;
}

} // namespace uka
