#pragma once

#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace uka::detail {

template<class T>
T le(const uint8_t* p) {
    using U = std::conditional_t<sizeof(T) == 8, uint64_t,
              std::conditional_t<sizeof(T) == 4, uint32_t,
              std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;
    static_assert(sizeof(T) == sizeof(U));
    U bits;
    std::memcpy(&bits, p, sizeof(bits));
    if constexpr (std::endian::native == std::endian::big)
        bits = std::byteswap(bits);
    return std::bit_cast<T>(bits);
}

inline void store_le32(uint8_t* p, uint32_t bits) {
    if constexpr (std::endian::native == std::endian::big)
        bits = std::byteswap(bits);
    std::memcpy(p, &bits, sizeof(bits));
}

inline uint16_t f32_to_bf16_bits(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t expanded = uint32_t(bits) << 16;
    float result;
    std::memcpy(&result, &expanded, sizeof(result));
    return result;
}

} // namespace uka::detail
