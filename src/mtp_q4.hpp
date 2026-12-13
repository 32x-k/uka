#pragma once

#include "uka/quant.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace uka::mtp_q4 {

// GGML Q4_0 pairs elements i and i+16. The signed extremum maps to -8.
struct Block {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(Block) == 18);

inline bool pack(const uint8_t* src, uint8_t* dst, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b) {
        BlockQ8_0 in;
        std::memcpy(&in, src + b * sizeof(in), sizeof(in));
        if ((in.d & 0x7c00) == 0x7c00) return false;
        _Float16 scale;
        std::memcpy(&scale, &in.d, sizeof(scale));
        int peak = 0;
        for (int q : in.qs)
            if (std::abs(q) > std::abs(peak)) peak = q;
        Block out{};
        const _Float16 d = peak ? float(scale) * (-0.125f * peak) : 0.0f;
        std::memcpy(&out.d, &d, sizeof(d));
        if ((out.d & 0x7c00) == 0x7c00) return false;
        const float mul = peak && scale != 0 ? -8.0f / peak : 0.0f;
        auto code = [mul](int q) { return std::clamp(int(q * mul + 8.5f), 0, 15); };
        for (int i = 0; i < 16; ++i)
            out.qs[i] = code(in.qs[i]) | (code(in.qs[i + 16]) << 4);
        std::memcpy(dst + b * sizeof(out), &out, sizeof(out));
    }
    return true;
}

} // namespace uka::mtp_q4
