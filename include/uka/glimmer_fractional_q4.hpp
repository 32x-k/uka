#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// Canonical Muse Glimmer 1.5 30B `fractional_q4` / W4A8 CPU reference.
//
// Storage format (packed_quant_config.json / qat_quantization_spec.json, fixed):
//   weight_packed  U8  [N, K/2]     low nibble = even column, high nibble = odd
//   weight_scale   F16 [N, K/256]   per 256-column group
//   weight_offset  F16 [N, K/256]   fractional zero point (NOT an integer zp)
//   W(n,k) = (q(n,k) + offset(n, k/256)) * scale(n, k/256)
//
// Activation (target, W4A8): one FP16 scale per token row,
//   s_a = f16(max(amax/127, 2^-24)), q_a = clamp(rtne(x/s_a), -127, 127).
//
// Exact gs256 identity implemented here (no re-quantization, no BF16 round trip
// inside the dot):
//   y[n] = s_a * sum_g s_w[n,g] * (dot_int32(q_w[n,g], q_a[g])
//                                  + o_w[n,g] * sum_int32(q_a[g]))
//
// The global-KV cache variant (group size 32) uses the same fractional formula;
// only the group width changes.
namespace uka::glimmer {

inline constexpr int64_t kFractionalQ4GroupSize = 256;  // language weights
inline constexpr int64_t kGlobalKvGroupSize = 32;       // global-layer KV cache
inline constexpr int64_t kPackedBytesPerFractionalGroup = kFractionalQ4GroupSize / 2; // 128
inline constexpr int64_t kVisionAffineGroupSize = 32;   // vision int4_affine / int8 gs
inline constexpr float kMinFractionalScale = 1.0f / 16777216.0f; // 2^-24

// ---------------------------------------------------------------------------
// Half / bfloat16 bit helpers (explicit round-to-nearest-even, no host _Float16)
// ---------------------------------------------------------------------------
uint16_t f64_to_f16_bits(double value);
uint16_t f32_to_f16_bits(float value);
float f16_bits_to_f32(uint16_t bits);
uint16_t f32_to_bf16_bits(float value);
float bf16_bits_to_f32(uint16_t bits);

// Ties-to-even rounding independent of the FPU rounding mode.
double round_ties_even(double value);

// ---------------------------------------------------------------------------
// Canonical packing
// ---------------------------------------------------------------------------
// codes.size() must be even; packed.size() must be codes.size()/2.
bool pack_fractional_codes(std::span<const uint8_t> codes, std::span<uint8_t> packed);
bool unpack_fractional_codes(std::span<const uint8_t> packed, std::span<uint8_t> codes);

// ---------------------------------------------------------------------------
// Group quantization (identical for gs256 weights and gs32 global KV)
// ---------------------------------------------------------------------------
struct FractionalGroupParams {
    float scale = 0.0f;       // FP16-rounded scale
    float offset = 0.0f;      // FP16-rounded fractional offset
    uint16_t scale_bits = 0;  // raw FP16 bits, preserved for the packed layout
    uint16_t offset_bits = 0; // raw FP16 bits, preserved for the packed layout
};

// span = (high > low) ? high - low : |high|; scale = f16(max(span/15, 2^-24));
// offset = f16(low/scale). Group values must be finite.
FractionalGroupParams fractional_group_params(std::span<const float> group);

// q = clamp(rtne(x/scale - offset), 0, 15) for every element of `group`.
bool fractional_quantize_group(std::span<const float> group, const FractionalGroupParams& params,
                               std::span<uint8_t> codes);

void fractional_dequantize_group_f32(std::span<const uint8_t> codes, const FractionalGroupParams& params,
                                     std::span<float> out);
void fractional_dequantize_group_bf16(std::span<const uint8_t> codes, const FractionalGroupParams& params,
                                      std::span<uint16_t> out_bits);

// ---------------------------------------------------------------------------
// W4A8 activation quantization (one FP16 scale per token row)
// ---------------------------------------------------------------------------
struct ActivationQuantParams {
    float scale = 0.0f;
    uint16_t scale_bits = 0;
};

ActivationQuantParams activation_quant_params(std::span<const float> token);

bool activation_quantize_token(std::span<const float> token, const ActivationQuantParams& params,
                               std::span<int8_t> codes);

// ---------------------------------------------------------------------------
// Packed gs256 matrix view (no ownership; caller keeps the tensor alive)
// ---------------------------------------------------------------------------
struct FractionalMatrix {
    int64_t rows = 0;
    int64_t cols = 0;                        // K, a positive multiple of 256
    std::span<const uint8_t> packed;         // rows * cols/2
    std::span<const uint16_t> scale_bits;    // rows * groups, raw FP16 bits
    std::span<const uint16_t> offset_bits;   // rows * groups, raw FP16 bits

    int64_t groups() const { return cols / kFractionalQ4GroupSize; }
    // False when the spans cannot describe rows x cols of gs256 data.
    bool valid() const;

    uint8_t code(int64_t row, int64_t col) const;
    float scale(int64_t row, int64_t group) const;
    float offset(int64_t row, int64_t group) const;
};

// Signed-operand recentering for signed-only WMMA paths:
// q' = q - 8, o' = o + 8 keeps (q + o) invariant.
void recenter_codes_signed(std::span<const uint8_t> codes, std::span<int8_t> signed_codes);
float recenter_offset(float offset);

// ---------------------------------------------------------------------------
// W4A8 dot products
// ---------------------------------------------------------------------------
// Integer part only: sum of q_w * q_a for one 256-code group (fits int32:
// 15 * 127 * 256 = 487,680) and the activation sum sidecar.
int32_t w4a8_group_int_dot(std::span<const uint8_t> codes, std::span<const int8_t> activation);
// Same dot computed directly from canonical packed bytes (low nibble = even
// column), without materialising the unpacked codes.
int32_t w4a8_group_int_dot_packed(std::span<const uint8_t> packed_codes,
                                  std::span<const int8_t> activation);
// Signed-operand variant used by the recentered WMMA layout (q - 8).
int32_t w4a8_group_int_dot_i8(std::span<const int8_t> codes, std::span<const int8_t> activation);
int32_t w4a8_activation_sum(std::span<const int8_t> activation);

// Reference row dot with FP64 accumulation:
//   s_a * sum_g s_w * (dot_int32 + o_w * sum_a)
double w4a8_row_dot_f64(const FractionalMatrix& matrix, int64_t row,
                        std::span<const int8_t> activation, float activation_scale);

// Same identity with FP32 accumulation, to expose the reduction-order error of a
// GPU-style implementation. Not bit-identical to the FP64 reference by design.
float w4a8_row_dot_f32(const FractionalMatrix& matrix, int64_t row,
                       std::span<const int8_t> activation, float activation_scale);

// Full GEMV over all rows. `out` must have matrix.rows entries.
bool w4a8_gemv_f64(const FractionalMatrix& matrix, std::span<const int8_t> activation,
                   float activation_scale, std::span<double> out);
bool w4a8_gemv_f32(const FractionalMatrix& matrix, std::span<const int8_t> activation,
                   float activation_scale, std::span<float> out);

// Dequantize one row to FP32 / BF16 bits for weight-only reference paths.
bool fractional_dequantize_row_f32(const FractionalMatrix& matrix, int64_t row, std::span<float> out);
bool fractional_dequantize_row_bf16(const FractionalMatrix& matrix, int64_t row,
                                    std::span<uint16_t> out_bits);

} // namespace uka::glimmer
