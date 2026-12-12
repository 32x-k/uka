// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include "uka/mix_reader.hpp"
#include "../float_bits.hpp"

#include <bit>
#include <cstring>
#include <limits>

namespace uka::mix::detail {

static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

using uka::detail::le;
using uka::detail::store_le32;

inline void require(bool condition, std::string_view message) {
    if (!condition)
        throw MixError(std::string(message));
}

inline size_t product(size_t a, size_t b) {
    require(!b || a <= std::numeric_limits<size_t>::max() / b, "size product overflows");
    return a * b;
}

inline size_t ceil_div(size_t n, size_t d) {
    return n / d + (n % d != 0);
}

inline unsigned code_at(const uint8_t* row, size_t bit, unsigned bits) {
    const auto shift = static_cast<unsigned>(bit % 8);
    unsigned word = row[bit / 8];
    if (shift + bits > 8)
        word |= unsigned(row[bit / 8 + 1]) << 8;
    return (word >> shift) & ((1u << bits) - 1);
}

struct QuantEntry {
    const MixEntry& entry;
    Bytes codes, scales, columns;
    bool i8, bf16, rotated;
    size_t groups, lanes, steps, row_bytes;
    unsigned bits, state_bits;
    std::array<std::array<uint32_t, 2>, 4> ab{};

    QuantEntry(const MixReader& reader, size_t index);
    float scale(size_t row, size_t group) const;
    int8_t value(size_t row, size_t col) const;
    void validate() const;
};

} // namespace uka::mix::detail
