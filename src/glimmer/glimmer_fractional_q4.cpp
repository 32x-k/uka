#include "uka/glimmer_fractional_q4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace uka::glimmer {
namespace {

constexpr uint32_t kF16Sign = 0x8000u;
constexpr uint32_t kF16ExpMask = 0x7C00u;
constexpr uint32_t kF16Inf = 0x7C00u;
constexpr uint32_t kF16MaxMant = 0x03FFu;

// Two's-complement-free clamping used by both quantizers.
int32_t clamp_int(double value, int32_t low, int32_t high) {
    if (!(value > static_cast<double>(low))) return low;  // also catches NaN
    if (value > static_cast<double>(high)) return high;
    return static_cast<int32_t>(value);
}

} // namespace

double round_ties_even(double value) {
    if (!std::isfinite(value)) return value;
    const double floor_value = std::floor(value);
    const double remainder = value - floor_value;
    if (remainder < 0.5) return floor_value;
    if (remainder > 0.5) return floor_value + 1.0;
    return (std::fmod(floor_value, 2.0) == 0.0) ? floor_value : floor_value + 1.0;
}

uint16_t f64_to_f16_bits(double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & kF16Sign);
    const uint32_t exponent = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
    uint64_t mantissa = bits & ((uint64_t{1} << 52) - 1);

    if (exponent == 0x7FFu) {
        // Infinity stays infinity; NaN keeps a non-zero mantissa.
        if (mantissa == 0) return static_cast<uint16_t>(sign | kF16Inf);
        return static_cast<uint16_t>(sign | kF16ExpMask | 0x0200u | (mantissa ? 1u : 0u));
    }

    const int64_t new_exponent = static_cast<int64_t>(exponent) - 1023 + 15;
    if (new_exponent >= 31) return static_cast<uint16_t>(sign | kF16Inf);
    if (new_exponent <= 0) {
        // Subnormal half: values below 2^-25 round to zero (ties-to-even).
        if (new_exponent < -10) return sign;
        mantissa |= uint64_t{1} << 52;
        const int shift = static_cast<int>(43 - new_exponent); // 43..53
        uint64_t half = mantissa >> shift;
        const uint64_t rest = mantissa & ((uint64_t{1} << shift) - 1);
        const uint64_t halfway = uint64_t{1} << (shift - 1);
        if (rest > halfway || (rest == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(half));
    }

    uint64_t half = (static_cast<uint64_t>(new_exponent) << 10) | (mantissa >> 42);
    const uint64_t rest = mantissa & ((uint64_t{1} << 42) - 1);
    const uint64_t halfway = uint64_t{1} << 41;
    if (rest > halfway || (rest == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(half));
}

uint16_t f32_to_f16_bits(float value) { return f64_to_f16_bits(static_cast<double>(value)); }

float f16_bits_to_f32(uint16_t bits) {
    const int sign = (bits & kF16Sign) ? -1 : 1;
    const uint32_t exponent = (bits >> 10) & 0x1Fu;
    const uint32_t mantissa = bits & kF16MaxMant;
    if (exponent == 0) {
        return static_cast<float>(sign * std::ldexp(static_cast<double>(mantissa), -24));
    }
    if (exponent == 0x1Fu) {
        return mantissa ? std::numeric_limits<float>::quiet_NaN()
                        : (sign < 0 ? -std::numeric_limits<float>::infinity()
                                    : std::numeric_limits<float>::infinity());
    }
    return static_cast<float>(sign * std::ldexp(static_cast<double>(1024 + mantissa),
                                               static_cast<int>(exponent) - 25));
}

uint16_t f32_to_bf16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

bool pack_fractional_codes(std::span<const uint8_t> codes, std::span<uint8_t> packed) {
    if (codes.size() % 2 != 0 || packed.size() != codes.size() / 2) return false;
    for (size_t i = 0; i < packed.size(); ++i) {
        const uint8_t low = codes[2 * i] & 0x0Fu;
        const uint8_t high = codes[2 * i + 1] & 0x0Fu;
        packed[i] = static_cast<uint8_t>(low | (high << 4));
    }
    return true;
}

bool unpack_fractional_codes(std::span<const uint8_t> packed, std::span<uint8_t> codes) {
    if (codes.size() != packed.size() * 2) return false;
    for (size_t i = 0; i < packed.size(); ++i) {
        codes[2 * i] = packed[i] & 0x0Fu;
        codes[2 * i + 1] = static_cast<uint8_t>(packed[i] >> 4);
    }
    return true;
}

FractionalGroupParams fractional_group_params(std::span<const float> group) {
    FractionalGroupParams params;
    if (group.empty()) {
        params.scale_bits = f64_to_f16_bits(static_cast<double>(kMinFractionalScale));
        params.scale = f16_bits_to_f32(params.scale_bits);
        params.offset_bits = f64_to_f16_bits(0.0);
        params.offset = 0.0f;
        return params;
    }
    double low = static_cast<double>(group[0]);
    double high = low;
    for (float value : group) {
        const double wide = static_cast<double>(value);
        if (wide < low) low = wide;
        if (wide > high) high = wide;
    }
    const double span = (high > low) ? (high - low) : std::fabs(high);
    double scale = span / 15.0;
    if (!(scale > static_cast<double>(kMinFractionalScale))) {
        scale = static_cast<double>(kMinFractionalScale);
    }
    params.scale_bits = f64_to_f16_bits(scale);
    params.scale = f16_bits_to_f32(params.scale_bits);
    params.offset_bits = f64_to_f16_bits(low / static_cast<double>(params.scale));
    params.offset = f16_bits_to_f32(params.offset_bits);
    return params;
}

bool fractional_quantize_group(std::span<const float> group, const FractionalGroupParams& params,
                               std::span<uint8_t> codes) {
    if (codes.size() != group.size()) return false;
    if (!(params.scale > 0.0f) || !std::isfinite(params.scale) || !std::isfinite(params.offset)) {
        return false;
    }
    const double scale = static_cast<double>(params.scale);
    const double offset = static_cast<double>(params.offset);
    for (size_t i = 0; i < group.size(); ++i) {
        const double value = static_cast<double>(group[i]);
        if (!std::isfinite(value)) return false;
        // Oracle parity: divide in FP64, round to FP32, subtract in FP64, then
        // round ties-to-even. f32 division would double-round against the
        // Python reference on rare midpoints.
        const double scaled = static_cast<double>(static_cast<float>(value / scale));
        const double shifted = static_cast<double>(static_cast<float>(scaled - offset));
        codes[i] = static_cast<uint8_t>(clamp_int(round_ties_even(shifted), 0, 15));
    }
    return true;
}

void fractional_dequantize_group_f32(std::span<const uint8_t> codes, const FractionalGroupParams& params,
                                     std::span<float> out) {
    const size_t count = std::min(codes.size(), out.size());
    for (size_t i = 0; i < count; ++i) {
        out[i] = (static_cast<float>(codes[i]) + params.offset) * params.scale;
    }
}

void fractional_dequantize_group_bf16(std::span<const uint8_t> codes, const FractionalGroupParams& params,
                                      std::span<uint16_t> out_bits) {
    const size_t count = std::min(codes.size(), out_bits.size());
    for (size_t i = 0; i < count; ++i) {
        const float wide = (static_cast<float>(codes[i]) + params.offset) * params.scale;
        out_bits[i] = f32_to_bf16_bits(wide);
    }
}

ActivationQuantParams activation_quant_params(std::span<const float> token) {
    ActivationQuantParams params;
    double amax = 0.0;
    for (float value : token) {
        const double magnitude = std::fabs(static_cast<double>(value));
        if (magnitude > amax) amax = magnitude;
    }
    double scale = amax / 127.0;
    if (!(scale > static_cast<double>(kMinFractionalScale))) {
        scale = static_cast<double>(kMinFractionalScale);
    }
    params.scale_bits = f64_to_f16_bits(scale);
    params.scale = f16_bits_to_f32(params.scale_bits);
    return params;
}

bool activation_quantize_token(std::span<const float> token, const ActivationQuantParams& params,
                               std::span<int8_t> codes) {
    if (codes.size() != token.size()) return false;
    if (!(params.scale > 0.0f) || !std::isfinite(params.scale)) return false;
    const double scale = static_cast<double>(params.scale);
    for (size_t i = 0; i < token.size(); ++i) {
        const double value = static_cast<double>(token[i]);
        if (!std::isfinite(value)) return false;
        const double scaled = static_cast<double>(static_cast<float>(value / scale));
        codes[i] = static_cast<int8_t>(clamp_int(round_ties_even(scaled), -127, 127));
    }
    return true;
}

bool FractionalMatrix::valid() const {
    if (rows <= 0 || cols <= 0) return false;
    if (cols % kFractionalQ4GroupSize != 0) return false;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    const int64_t packed_bytes = rows * (cols / 2);
    if (packed_bytes / rows != cols / 2) return false; // overflow guard
    return packed.size() == static_cast<size_t>(packed_bytes) &&
           scale_bits.size() == static_cast<size_t>(rows * groups) &&
           offset_bits.size() == static_cast<size_t>(rows * groups);
}

uint8_t FractionalMatrix::code(int64_t row, int64_t col) const {
    const int64_t byte = row * (cols / 2) + (col >> 1);
    const uint8_t value = packed[static_cast<size_t>(byte)];
    return (col & 1) ? static_cast<uint8_t>(value >> 4) : static_cast<uint8_t>(value & 0x0Fu);
}

float FractionalMatrix::scale(int64_t row, int64_t group) const {
    return f16_bits_to_f32(scale_bits[static_cast<size_t>(row * groups() + group)]);
}

float FractionalMatrix::offset(int64_t row, int64_t group) const {
    return f16_bits_to_f32(offset_bits[static_cast<size_t>(row * groups() + group)]);
}

void recenter_codes_signed(std::span<const uint8_t> codes, std::span<int8_t> signed_codes) {
    const size_t count = std::min(codes.size(), signed_codes.size());
    for (size_t i = 0; i < count; ++i) {
        signed_codes[i] = static_cast<int8_t>(static_cast<int>(codes[i]) - 8);
    }
}

float recenter_offset(float offset) { return offset + 8.0f; }

int32_t w4a8_group_int_dot(std::span<const uint8_t> codes, std::span<const int8_t> activation) {
    const size_t count = std::min(codes.size(), activation.size());
    int32_t sum = 0;
    for (size_t i = 0; i < count; ++i) {
        sum += static_cast<int32_t>(codes[i]) * static_cast<int32_t>(activation[i]);
    }
    return sum;
}

int32_t w4a8_group_int_dot_packed(std::span<const uint8_t> packed_codes,
                                  std::span<const int8_t> activation) {
    const size_t count = std::min(packed_codes.size() * 2, activation.size());
    int32_t sum = 0;
    for (size_t i = 0; i + 1 < count; i += 2) {
        const uint8_t byte = packed_codes[i / 2];
        sum += static_cast<int32_t>(byte & 0x0Fu) * static_cast<int32_t>(activation[i]);
        sum += static_cast<int32_t>(byte >> 4) * static_cast<int32_t>(activation[i + 1]);
    }
    return sum;
}

int32_t w4a8_group_int_dot_i8(std::span<const int8_t> codes, std::span<const int8_t> activation) {
    const size_t count = std::min(codes.size(), activation.size());
    int32_t sum = 0;
    for (size_t i = 0; i < count; ++i) {
        sum += static_cast<int32_t>(codes[i]) * static_cast<int32_t>(activation[i]);
    }
    return sum;
}

int32_t w4a8_activation_sum(std::span<const int8_t> activation) {
    int32_t sum = 0;
    for (int8_t value : activation) sum += static_cast<int32_t>(value);
    return sum;
}

double w4a8_row_dot_f64(const FractionalMatrix& matrix, int64_t row,
                        std::span<const int8_t> activation, float activation_scale) {
    if (!matrix.valid() || row < 0 || row >= matrix.rows) return std::numeric_limits<double>::quiet_NaN();
    const int64_t groups = matrix.groups();
    const uint8_t* row_codes = matrix.packed.data() + row * (matrix.cols / 2);
    double acc = 0.0;
    for (int64_t group = 0; group < groups; ++group) {
        const int64_t col0 = group * kFractionalQ4GroupSize;
        const auto codes = std::span<const uint8_t>(row_codes + col0 / 2,
                                                   static_cast<size_t>(kFractionalQ4GroupSize / 2));
        const auto act = activation.subspan(static_cast<size_t>(col0),
                                            static_cast<size_t>(kFractionalQ4GroupSize));
        const int32_t int_dot = w4a8_group_int_dot_packed(codes, act);
        const int32_t sum_a = w4a8_activation_sum(act);
        const double weight_scale = static_cast<double>(matrix.scale(row, group));
        const double weight_offset = static_cast<double>(matrix.offset(row, group));
        acc += weight_scale * (static_cast<double>(int_dot) + weight_offset * static_cast<double>(sum_a));
    }
    return static_cast<double>(activation_scale) * acc;
}

float w4a8_row_dot_f32(const FractionalMatrix& matrix, int64_t row,
                       std::span<const int8_t> activation, float activation_scale) {
    if (!matrix.valid() || row < 0 || row >= matrix.rows) return std::numeric_limits<float>::quiet_NaN();
    const int64_t groups = matrix.groups();
    const uint8_t* row_codes = matrix.packed.data() + row * (matrix.cols / 2);
    float acc = 0.0f;
    for (int64_t group = 0; group < groups; ++group) {
        const int64_t col0 = group * kFractionalQ4GroupSize;
        const auto codes = std::span<const uint8_t>(row_codes + col0 / 2,
                                                   static_cast<size_t>(kFractionalQ4GroupSize / 2));
        const auto act = activation.subspan(static_cast<size_t>(col0),
                                            static_cast<size_t>(kFractionalQ4GroupSize));
        const int32_t int_dot = w4a8_group_int_dot_packed(codes, act);
        const int32_t sum_a = w4a8_activation_sum(act);
        const float weight_scale = matrix.scale(row, group);
        const float weight_offset = matrix.offset(row, group);
        acc += weight_scale * (static_cast<float>(int_dot) + weight_offset * static_cast<float>(sum_a));
    }
    return activation_scale * acc;
}

bool w4a8_gemv_f64(const FractionalMatrix& matrix, std::span<const int8_t> activation,
                   float activation_scale, std::span<double> out) {
    if (!matrix.valid() || activation.size() != static_cast<size_t>(matrix.cols) ||
        out.size() != static_cast<size_t>(matrix.rows)) {
        return false;
    }
    for (int64_t row = 0; row < matrix.rows; ++row) {
        out[static_cast<size_t>(row)] = w4a8_row_dot_f64(matrix, row, activation, activation_scale);
    }
    return true;
}

bool w4a8_gemv_f32(const FractionalMatrix& matrix, std::span<const int8_t> activation,
                   float activation_scale, std::span<float> out) {
    if (!matrix.valid() || activation.size() != static_cast<size_t>(matrix.cols) ||
        out.size() != static_cast<size_t>(matrix.rows)) {
        return false;
    }
    for (int64_t row = 0; row < matrix.rows; ++row) {
        out[static_cast<size_t>(row)] = w4a8_row_dot_f32(matrix, row, activation, activation_scale);
    }
    return true;
}

bool fractional_dequantize_row_f32(const FractionalMatrix& matrix, int64_t row, std::span<float> out) {
    if (!matrix.valid() || row < 0 || row >= matrix.rows ||
        out.size() != static_cast<size_t>(matrix.cols)) {
        return false;
    }
    for (int64_t group = 0; group < matrix.groups(); ++group) {
        const FractionalGroupParams params{
            matrix.scale(row, group), matrix.offset(row, group),
            matrix.scale_bits[static_cast<size_t>(row * matrix.groups() + group)],
            matrix.offset_bits[static_cast<size_t>(row * matrix.groups() + group)]};
        const int64_t col0 = group * kFractionalQ4GroupSize;
        const auto codes = matrix.packed.subspan(static_cast<size_t>(row * (matrix.cols / 2) + col0 / 2),
                                                 static_cast<size_t>(kFractionalQ4GroupSize / 2));
        std::array<uint8_t, kFractionalQ4GroupSize> unpacked{};
        unpack_fractional_codes(codes, unpacked);
        fractional_dequantize_group_f32(unpacked, params,
                                        out.subspan(static_cast<size_t>(col0),
                                                    static_cast<size_t>(kFractionalQ4GroupSize)));
    }
    return true;
}

bool fractional_dequantize_row_bf16(const FractionalMatrix& matrix, int64_t row,
                                    std::span<uint16_t> out_bits) {
    if (!matrix.valid() || row < 0 || row >= matrix.rows ||
        out_bits.size() != static_cast<size_t>(matrix.cols)) {
        return false;
    }
    for (int64_t group = 0; group < matrix.groups(); ++group) {
        const FractionalGroupParams params{
            matrix.scale(row, group), matrix.offset(row, group),
            matrix.scale_bits[static_cast<size_t>(row * matrix.groups() + group)],
            matrix.offset_bits[static_cast<size_t>(row * matrix.groups() + group)]};
        const int64_t col0 = group * kFractionalQ4GroupSize;
        const auto codes = matrix.packed.subspan(static_cast<size_t>(row * (matrix.cols / 2) + col0 / 2),
                                                 static_cast<size_t>(kFractionalQ4GroupSize / 2));
        std::array<uint8_t, kFractionalQ4GroupSize> unpacked{};
        unpack_fractional_codes(codes, unpacked);
        fractional_dequantize_group_bf16(unpacked, params,
                                         out_bits.subspan(static_cast<size_t>(col0),
                                                          static_cast<size_t>(kFractionalQ4GroupSize)));
    }
    return true;
}

} // namespace uka::glimmer
