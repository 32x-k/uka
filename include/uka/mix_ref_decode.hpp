// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include "uka/mix_reader.hpp"

namespace uka::mix {

constexpr int8_t mad_value(uint32_t state, uint32_t a = MAD_A, uint32_t b = MAD_B) {
    const uint32_t h = ((state & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
    return static_cast<int8_t>(int((h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24)) - 126);
}

std::vector<uint8_t> unpack_codes(Bytes packed, size_t rows, size_t cols, unsigned bits);
void fwht128(std::span<double, BLOCK_K> block);
void unrotate_weight(std::span<float> weights);

struct PlainDecode {
    DType dtype;
    // Exact serialized elements in little-endian order, in the entry's shape.
    Bytes array;
    std::vector<float> float32;  // BF16 expansion, when applicable.
};

struct QuantDecode {
    std::vector<int8_t> q;
    std::vector<float> scale, w_rot, w;
};

using DecodedEntry = std::variant<PlainDecode, QuantDecode>;
DecodedEntry decode_entry(const MixReader& reader, size_t entry);

} // namespace uka::mix
