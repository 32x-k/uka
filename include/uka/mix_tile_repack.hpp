// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include "uka/mix_reader.hpp"

namespace uka::mix {

void repack_i8_g4(Bytes bytes, std::span<uint8_t> out);

inline constexpr size_t IQR_TILE_ROWS = 16;
inline constexpr size_t IQR_LANES = 32;
inline constexpr size_t IQR_TILE_ALIGNMENT = 256;

// Dword position within a 16x128 unit. Inputs are a valid bitrate (2..7),
// lane (0..31) and lane-local dword (0..2*bits-1).
constexpr size_t unit_dword_index(unsigned bits, size_t lane, size_t dword) {
    const size_t full = (bits / 2) * 4;
    if (dword < full)
        return ((dword / 4) * IQR_LANES + lane) * 4 + dword % 4;
    return full * IQR_LANES + lane * 2 + (dword - full);
}

class IqrTile {
public:
    Bytes bytes() const { return data_ ? Bytes(data_.get(), size_) : Bytes{}; }

private:
    struct Delete {
        void operator()(uint8_t* p) const noexcept;
    };
    std::unique_ptr<uint8_t[], Delete> data_;
    size_t size_ = 0;

    friend IqrTile repack_mad1_to_iqr_tile(Bytes, size_t, size_t, unsigned, unsigned);
};

size_t tile_bytes(size_t rows, size_t cols, unsigned bits);
// Worker ranges own disjoint row tiles. The returned bytes are 256-byte aligned.
IqrTile repack_mad1_to_iqr_tile(Bytes codes, size_t rows, size_t cols, unsigned bits, unsigned workers = 1);
// The caller may supply an unaligned, disjoint range in a larger staging buffer.
void repack_mad1_into(Bytes codes, size_t rows, size_t cols, unsigned bits,
                      std::span<uint8_t> dst, unsigned workers = 1);
std::vector<uint8_t> unrepack_iqr_tile_to_mad1(Bytes tile, size_t rows, size_t cols, unsigned bits);
uint8_t iqr_tile_code(Bytes tile, size_t rows, size_t cols, unsigned bits, size_t row, size_t col);

} // namespace uka::mix
