// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include "uka/backend_boundary.hpp"

namespace uka::mix {

// gfx1201 code object: mix_wave32.gfx1201.hsaco. All launches use a
// 128x1x1 workgroup. X and Y are contiguous float32 matrices.
// X is 16-byte aligned and K = groups * 128.
inline constexpr uint32_t MIX_WAVE32_WORKGROUP = 128;
inline constexpr uint32_t MIX_MAD1_BATCH_TILE = 4;
inline constexpr uint32_t MIX_I8_BATCH_TILE = 4;

// fwht128_wave32(input, output, blocks). Grid: ceil(blocks / 4).
// blocks is the number of consecutive 128-element vectors. Input and output
// may alias exactly. The transform is unnormalized.
using Fwht128Wave32 = backend::StaticKernelSpec<const float*, float*, uint64_t>;

// mix_mad1_iqr_gemv_wave32_u{2,3,4,5,6}(
//     x_rot, iqr_codes, row_scale, group_scale, col_scale, y,
//     rows, groups, run_tiles, state_mask).
// Grid: ceil(rows / 64) by M. Codes are 256-byte-aligned iqr_tile bytes.
// rows is a multiple of 16 * run_tiles, which is run_rows (16..256, power
// of two). state_mask = (1u << L) - 1, with bitrate < L <= 16.
// Set either row_scale[N] (FP32, optional col_scale[groups] FP32) or
// group_scale[N,groups] (BF16), and pass nullptr for unused planes.
using MixMad1Wave32 = backend::StaticKernelSpec<
    const float*, const uint8_t*, const float*, const uint16_t*, const float*, float*,
    uint32_t, uint32_t, uint32_t, uint32_t>;

// mix_mad1_iqr_gemv_wave32_batch_u{2,3,4,5,6} takes the same arguments
// plus the number of input rows (tokens). Grid: ceil(rows / 16) by
// ceil(batch / 4). The final block may consume fewer than four tokens.
using MixMad1BatchWave32 = backend::StaticKernelSpec<
    const float*, const uint8_t*, const float*, const uint16_t*, const float*, float*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;

// mix_i8_g128_gemv_wave32(x_rot, codes, scales, y, rows, groups, batch).
// Grid: ceil(rows / 4) by ceil(batch / 4). Codes are -127..127 in
// row-major [N,K], aligned to 4 bytes. Scales are BF16 [N,groups].
using MixI8Wave32 = backend::StaticKernelSpec<
    const float*, const int8_t*, const uint16_t*, float*, uint32_t, uint32_t, uint32_t>;

} // namespace uka::mix
