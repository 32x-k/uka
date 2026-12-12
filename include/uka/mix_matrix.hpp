#pragma once

#include <cstdint>

namespace uka::mix {

// Device-side description shared by HIP module launchers and the routed kernels.
// bits == 8 selects i8, otherwise codes are MAD1 iqr_tile.
struct Matrix {
    const uint8_t* codes = nullptr;
    const float* row_scale = nullptr;
    const uint16_t* group_scale = nullptr;
    const float* col_scale = nullptr;
    uint32_t bits = 0;
    uint32_t run_tiles = 0;
    uint32_t state_mask = 0;
    uint32_t rotated = 0;
};

struct I8MultiProjection {
    const uint8_t* codes[3];
    const uint16_t* scales[3];
    float* y[3];
    unsigned rows[3];
    unsigned count;
};

// Up to 64 routes share one weight tile while keeping original pair slots.
struct RoutedGroup {
    static constexpr unsigned exact_width = 8;
    static constexpr unsigned width = 64;
    unsigned expert;
    unsigned count;
    unsigned pairs[width];
};

struct Expert {
    Matrix gate_up;
    Matrix down;
};

} // namespace uka::mix
