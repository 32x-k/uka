#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

// CPU oracle test for the canonical Muse Glimmer 1.5 30B `fractional_q4` /
// W4A8 reference implementation.
//
// Section 1 compares the C++ reference against synthetic_vectors.json, which is
// produced by the dependency-free Python oracle (see fixtures/). Section 2
// exercises the multi-group K = 6656 / 19968 shapes that the real language
// model uses, including per-group scale/offset and a single token-wide A8 scale.

namespace {

using namespace uka::glimmer;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

void check_close(double got, double want, double rel, double abs_tol, const std::string& what) {
    const double diff = std::fabs(got - want);
    const double limit = std::max(abs_tol, rel * std::fabs(want));
    if (!(diff <= limit)) {
        std::fprintf(stderr, "FAIL %s: got %.17g want %.17g (diff %.3g > %.3g)\n", what.c_str(), got,
                     want, diff, limit);
        ++g_failures;
    }
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return false;
    out.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    return true;
}

const JsonValue* member(const JsonValue& object, std::string_view key, const std::string& where) {
    const JsonValue* value = object.find(key);
    if (!value) {
        std::fprintf(stderr, "FAIL %s: missing member '%s'\n", where.c_str(), std::string(key).c_str());
        ++g_failures;
    }
    return value;
}

std::vector<double> number_array(const JsonValue& value, const std::string& where) {
    std::vector<double> out;
    if (!value.is_array()) {
        std::fprintf(stderr, "FAIL %s: not an array\n", where.c_str());
        ++g_failures;
        return out;
    }
    out.reserve(value.array.size());
    for (const auto& item : value.array) {
        if (!item.is_number()) {
            std::fprintf(stderr, "FAIL %s: non-numeric array entry\n", where.c_str());
            ++g_failures;
            return {};
        }
        out.push_back(item.number);
    }
    return out;
}

std::string hex_of(std::span<const uint8_t> bytes) {
    static const char kDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (uint8_t byte : bytes) {
        out.push_back(kDigits[byte >> 4]);
        out.push_back(kDigits[byte & 0x0F]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Section 1: parity with the Python synthetic oracle
// ---------------------------------------------------------------------------
void run_python_vectors(const std::string& path) {
    std::string text;
    if (!read_file(path, text)) {
        std::fprintf(stderr, "FAIL cannot read %s\n", path.c_str());
        ++g_failures;
        return;
    }
    JsonValue root;
    std::string error;
    if (!parse_json(text, root, error)) {
        std::fprintf(stderr, "FAIL synthetic_vectors.json: %s\n", error.c_str());
        ++g_failures;
        return;
    }
    const JsonValue* cases = member(root, "cases", "synthetic_vectors.json");
    if (!cases || !cases->is_array()) return;

    size_t index = 0;
    for (const auto& entry : cases->array) {
        const std::string where = "case[" + std::to_string(index++) + "]";
        const JsonValue* name_value = member(entry, "name", where);
        const std::string name = name_value && name_value->is_string() ? name_value->string : where;
        const JsonValue* group_size_value = member(entry, "group_size", where);
        const JsonValue* input_value = member(entry, "input_fp32", where);
        if (!group_size_value || !input_value) continue;
        const int64_t group_size = group_size_value->integer;
        const std::vector<double> input_double = number_array(*input_value, where + " input");
        std::vector<float> input;
        input.reserve(input_double.size());
        for (double value : input_double) input.push_back(static_cast<float>(value));
        check(static_cast<int64_t>(input.size()) == group_size, where + " " + name + " group size");

        const FractionalGroupParams params = fractional_group_params(input);

        const JsonValue* scale_value = member(entry, "weight_scale_f16", where);
        const JsonValue* offset_value = member(entry, "weight_offset_f16", where);
        if (scale_value) {
            check(params.scale == static_cast<float>(scale_value->number), where + " " + name + " scale");
            check(params.scale_bits == f32_to_f16_bits(static_cast<float>(scale_value->number)),
                  where + " " + name + " scale bits");
        }
        if (offset_value) {
            check(params.offset == static_cast<float>(offset_value->number), where + " " + name + " offset");
            check(params.offset_bits == f32_to_f16_bits(static_cast<float>(offset_value->number)),
                  where + " " + name + " offset bits");
        }

        std::vector<uint8_t> codes(input.size());
        check(fractional_quantize_group(input, params, codes), where + " " + name + " quantize");
        const JsonValue* codes_value = member(entry, "codes", where);
        if (codes_value) {
            const std::vector<double> expected = number_array(*codes_value, where + " codes");
            bool same = expected.size() == codes.size();
            for (size_t i = 0; same && i < codes.size(); ++i) {
                same = static_cast<int>(codes[i]) == static_cast<int>(expected[i]);
            }
            check(same, where + " " + name + " codes");
        }

        std::vector<uint8_t> packed(codes.size() / 2);
        check(pack_fractional_codes(codes, packed), where + " " + name + " pack");
        const JsonValue* packed_value = member(entry, "packed_hex", where);
        if (packed_value && packed_value->is_string()) {
            check(hex_of(packed) == packed_value->string, where + " " + name + " packed_hex");
        }

        std::vector<uint8_t> unpacked(codes.size());
        check(unpack_fractional_codes(packed, unpacked), where + " " + name + " unpack");
        check(unpacked == codes, where + " " + name + " unpack round trip");

        std::vector<uint16_t> bf16_bits(codes.size());
        fractional_dequantize_group_bf16(codes, params, bf16_bits);
        const JsonValue* dequant_value = member(entry, "dequant_bf16_hex", where);
        if (dequant_value && dequant_value->is_array()) {
            bool same = dequant_value->array.size() == bf16_bits.size();
            for (size_t i = 0; same && i < bf16_bits.size(); ++i) {
                const JsonValue& item = dequant_value->array[i];
                if (!item.is_string()) {
                    same = false;
                    break;
                }
                same = static_cast<uint16_t>(std::stoi(item.string, nullptr, 16)) == bf16_bits[i];
            }
            check(same, where + " " + name + " dequant_bf16_hex");
        }

        // The Python oracle draws its A8 inputs from its own RNG stream and does
        // not serialise them, so the activation codes are taken verbatim and the
        // A8 quantiser itself is checked against an independent transcription of
        // the spec formula in run_activation_checks().
        const JsonValue* act_value = member(entry, "activation_codes", where);
        const JsonValue* act_scale_value = member(entry, "activation_scale_f16", where);
        if (act_value && act_scale_value) {
            const std::vector<double> expected = number_array(*act_value, where + " activation_codes");
            std::vector<int8_t> act_codes(expected.size());
            for (size_t i = 0; i < expected.size(); ++i) {
                act_codes[i] = static_cast<int8_t>(expected[i]);
            }
            const float act_scale = static_cast<float>(act_scale_value->number);
            check(static_cast<double>(act_scale) == act_scale_value->number,
                  where + " " + name + " activation scale round trip");

            const int32_t int_dot = w4a8_group_int_dot(codes, act_codes);
            const int32_t sum_a = w4a8_activation_sum(act_codes);
            const JsonValue* int_dot_value = member(entry, "int_dot", where);
            const JsonValue* sum_a_value = member(entry, "sum_a", where);
            if (int_dot_value) check(int_dot == int_dot_value->integer, where + " " + name + " int_dot");
            if (sum_a_value) check(sum_a == sum_a_value->integer, where + " " + name + " sum_a");

            const int32_t packed_dot = w4a8_group_int_dot_packed(packed, act_codes);
            check(packed_dot == int_dot, where + " " + name + " packed int_dot");

            const JsonValue* dot_value = member(entry, "dot_grid_fp64", where);
            const double dot = static_cast<double>(act_scale) * static_cast<double>(params.scale) *
                               (static_cast<double>(int_dot) +
                                static_cast<double>(params.offset) * static_cast<double>(sum_a));
            if (dot_value) {
                check_close(dot, dot_value->number, 1e-12, 1e-11, where + " " + name + " dot_grid_fp64");
            }

            if (group_size == kFractionalQ4GroupSize) {
                FractionalMatrix matrix;
                matrix.rows = 1;
                matrix.cols = group_size;
                matrix.packed = packed;
                matrix.scale_bits = std::span<const uint16_t>(&params.scale_bits, 1);
                matrix.offset_bits = std::span<const uint16_t>(&params.offset_bits, 1);
                check(matrix.valid(), where + " " + name + " matrix valid");
                const double row_dot = w4a8_row_dot_f64(matrix, 0, act_codes, act_scale);
                check_close(row_dot, dot, 1e-14, 0.0, where + " " + name + " row dot");
                const float row_dot_f32 = w4a8_row_dot_f32(matrix, 0, act_codes, act_scale);
                check_close(row_dot_f32, dot, 1e-6, 1e-6, where + " " + name + " row dot f32");
            }
        }
    }
    std::printf("python vectors: %zu cases checked\n", index);
}

// ---------------------------------------------------------------------------
// Section 2: fixed-format unit checks
// ---------------------------------------------------------------------------
void run_format_checks() {
    // Nibble sentinel: low nibble = even column.
    const std::vector<uint8_t> sentinel = {0, 15, 1, 14};
    std::vector<uint8_t> packed(2);
    check(pack_fractional_codes(sentinel, packed), "pack sentinel");
    check(packed == std::vector<uint8_t>({0xF0, 0xE1}), "packed sentinel bytes");
    check(pack_fractional_codes(std::span<const uint8_t>(sentinel).first(3), packed) == false,
          "odd code count rejected");

    // Exhaustive FP16 <-> FP32 round trip (NaN excluded).
    size_t f16_round_trip_failures = 0;
    for (uint32_t bits = 0; bits < 0x10000; ++bits) {
        const uint16_t half = static_cast<uint16_t>(bits);
        const float wide = f16_bits_to_f32(half);
        if (std::isnan(wide)) continue;
        if (f32_to_f16_bits(wide) != half) ++f16_round_trip_failures;
    }
    check(f16_round_trip_failures == 0, "FP16 round trip over all 65536 bit patterns");

    // Exhaustive BF16 <-> FP32 round trip (NaN excluded).
    size_t bf16_round_trip_failures = 0;
    for (uint32_t bits = 0; bits < 0x10000; ++bits) {
        const uint16_t half = static_cast<uint16_t>(bits);
        const float wide = bf16_bits_to_f32(half);
        if (std::isnan(wide)) continue;
        if (f32_to_bf16_bits(wide) != half) ++bf16_round_trip_failures;
    }
    check(bf16_round_trip_failures == 0, "BF16 round trip over all 65536 bit patterns");

    // FP16 subnormal / overflow / tie boundaries.
    check(f32_to_f16_bits(1.0f / 16777216.0f) == 0x0001, "2^-24 is the smallest FP16 subnormal");
    check(f32_to_f16_bits(1.0f / 33554432.0f) == 0x0000, "2^-25 ties to zero");
    check(f32_to_f16_bits(1.5f / 33554432.0f) == 0x0001, "1.5*2^-25 rounds up");
    check(f32_to_f16_bits(3.0f / 33554432.0f) == 0x0002, "3*2^-25 ties to even (2)");
    check(f32_to_f16_bits(1.0f) == 0x3C00, "1.0 FP16 bits");
    check(f32_to_f16_bits(65504.0f) == 0x7BFF, "FP16 max finite");
    check(f32_to_f16_bits(70000.0f) == 0x7C00, "FP16 overflow to infinity");
    check(f32_to_f16_bits(-0.0f) == 0x8000, "negative zero keeps its sign");
    check(f32_to_bf16_bits(1.0f) == 0x3F80, "1.0 BF16 bits");

    // Ties-to-even is independent of the FPU rounding mode.
    check(round_ties_even(0.5) == 0.0, "round_ties_even 0.5");
    check(round_ties_even(1.5) == 2.0, "round_ties_even 1.5");
    check(round_ties_even(2.5) == 2.0, "round_ties_even 2.5");
    check(round_ties_even(-0.5) == 0.0, "round_ties_even -0.5");
    check(round_ties_even(-1.5) == -2.0, "round_ties_even -1.5");

    // Zero / constant groups use the 2^-24 scale floor and a zero or shifted offset.
    const std::vector<float> zeros(256, 0.0f);
    const FractionalGroupParams zero_params = fractional_group_params(zeros);
    check(zero_params.scale == kMinFractionalScale, "zero group scale floor");
    check(zero_params.scale_bits == 0x0001, "zero group scale bits");
    check(zero_params.offset == 0.0f, "zero group offset");

    // A constant group has zero span, so the span falls back to |high| and every
    // code collapses to 0 with the offset carrying the whole value.
    const std::vector<float> constant(256, 0.5f);
    const FractionalGroupParams constant_params = fractional_group_params(constant);
    check(constant_params.scale == f16_bits_to_f32(f32_to_f16_bits(0.5f / 15.0f)),
          "constant group scale is |high|/15");
    check(constant_params.offset == 15.0f, "constant group offset is 15");
    std::vector<uint8_t> constant_codes(256);
    check(fractional_quantize_group(constant, constant_params, constant_codes), "constant quantize");
    check(std::all_of(constant_codes.begin(), constant_codes.end(), [](uint8_t v) { return v == 0; }),
          "constant group codes are all zero");

    // Activation: an all-zero token still yields a legal FP16 scale.
    std::vector<float> zero_token(6656, 0.0f);
    const ActivationQuantParams zero_act = activation_quant_params(zero_token);
    check(zero_act.scale == kMinFractionalScale, "zero token activation scale floor");
    check(zero_act.scale_bits == 0x0001, "zero token activation scale bits");
    std::vector<int8_t> zero_codes(zero_token.size());
    check(activation_quantize_token(zero_token, zero_act, zero_codes), "zero token quantize");
    check(std::all_of(zero_codes.begin(), zero_codes.end(), [](int8_t v) { return v == 0; }),
          "zero token codes");

    // Clamping and RTNE at the code boundaries.
    FractionalGroupParams unit;
    unit.scale = 1.0f;
    unit.scale_bits = f32_to_f16_bits(1.0f);
    unit.offset = 0.0f;
    unit.offset_bits = 0x0000;
    const std::vector<float> boundary = {-3.0f, -0.5f, 0.5f, 1.5f, 2.5f, 14.5f, 15.5f, 100.0f};
    std::vector<uint8_t> boundary_codes(boundary.size());
    check(fractional_quantize_group(boundary, unit, boundary_codes), "boundary quantize");
    const std::vector<uint8_t> expected = {0, 0, 0, 2, 2, 14, 15, 15};
    check(boundary_codes == expected, "boundary codes clamp + RTNE");

    // Non-finite inputs are rejected instead of producing garbage codes.
    std::vector<float> nonfinite(256, 0.0f);
    nonfinite[7] = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> nonfinite_codes(256);
    check(fractional_quantize_group(nonfinite, unit, nonfinite_codes) == false, "NaN group rejected");
    std::vector<float> infinite(256, 0.0f);
    infinite[3] = std::numeric_limits<float>::infinity();
    std::vector<int8_t> infinite_codes(256);
    check(activation_quantize_token(infinite, zero_act, infinite_codes) == false,
          "infinite activation rejected");

    // Signed recentering keeps the dot product invariant.
    std::vector<uint8_t> codes(256);
    std::vector<int8_t> act(256);
    for (int i = 0; i < 256; ++i) {
        codes[static_cast<size_t>(i)] = static_cast<uint8_t>((i * 7 + 3) % 16);
        act[static_cast<size_t>(i)] = static_cast<int8_t>((i % 255) - 127);
    }
    std::vector<int8_t> signed_codes(256);
    recenter_codes_signed(codes, signed_codes);
    const float offset = 0.3125f;
    const int32_t sum_a = w4a8_activation_sum(act);
    const double plain = static_cast<double>(w4a8_group_int_dot(codes, act)) +
                         static_cast<double>(offset) * static_cast<double>(sum_a);
    const double recentered = static_cast<double>(w4a8_group_int_dot_i8(signed_codes, act)) +
                              static_cast<double>(recenter_offset(offset)) * static_cast<double>(sum_a);
    check_close(recentered, plain, 1e-15, 1e-9, "signed recentering identity");
}

// ---------------------------------------------------------------------------
// Section 3: A8 quantiser against an independent transcription of the spec
// ---------------------------------------------------------------------------
// s_a = f16(max(amax/127, 2^-24)); q_a = clamp(rtne(x/s_a), -127, 127)
// This reference uses long double arithmetic and std::nearbyint (default FPU
// rounding mode) instead of the module's double arithmetic and explicit
// ties-to-even helper, so agreement is not tautological.
void run_activation_checks() {
    const auto reference_scale = [](const std::vector<float>& token) {
        long double amax = 0.0L;
        for (float value : token) {
            const long double magnitude = std::fabs(static_cast<long double>(value));
            if (magnitude > amax) amax = magnitude;
        }
        long double scale = amax / 127.0L;
        const long double floor_scale = 1.0L / 16777216.0L;
        if (scale < floor_scale) scale = floor_scale;
        // The stored scale is the FP16-rounded value, as in the packed format.
        return f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(static_cast<double>(scale))));
    };

    std::mt19937 rng(0x6733u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int trial = 0; trial < 8; ++trial) {
        std::vector<float> token(6656);
        for (auto& value : token) value = dist(rng);
        // Force exact FP16 midpoint candidates into the token.
        token[1] = 0.5f;
        token[2] = 1.5f;
        token[3] = -2.5f;
        token[4] = 1.0f / 16777216.0f;
        token[5] = 1.0f / 33554432.0f;
        const ActivationQuantParams params = activation_quant_params(token);
        check(params.scale == reference_scale(token), "A8 scale matches spec transcription");
        check(params.scale_bits == f32_to_f16_bits(reference_scale(token)), "A8 scale bits");
        std::vector<int8_t> codes(token.size());
        check(activation_quantize_token(token, params, codes), "A8 quantize");
        size_t mismatches = 0;
        const double scale = static_cast<double>(params.scale);
        for (size_t i = 0; i < token.size(); ++i) {
            long double scaled = static_cast<long double>(token[i]) / static_cast<long double>(scale);
            long double rounded = std::nearbyint(scaled);
            if (rounded > 127.0L) rounded = 127.0L;
            if (rounded < -127.0L) rounded = -127.0L;
            if (static_cast<int>(codes[i]) != static_cast<int>(rounded)) ++mismatches;
        }
        check(mismatches == 0, "A8 codes match spec transcription (trial " + std::to_string(trial) + ")");
    }

    // Single scale per token: scaling every element by the same factor must not
    // change the codes, only the stored scale.
    std::vector<float> base(6656);
    for (auto& value : base) value = dist(rng);
    std::vector<float> scaled = base;
    for (auto& value : scaled) value *= 4.0f;
    const ActivationQuantParams base_params = activation_quant_params(base);
    const ActivationQuantParams scaled_params = activation_quant_params(scaled);
    check(scaled_params.scale == base_params.scale * 4.0f, "A8 scale scales linearly");
    std::vector<int8_t> base_codes(base.size());
    std::vector<int8_t> scaled_codes(scaled.size());
    activation_quantize_token(base, base_params, base_codes);
    activation_quantize_token(scaled, scaled_params, scaled_codes);
    size_t code_mismatches = 0;
    for (size_t i = 0; i < base.size(); ++i) {
        if (base_codes[i] != scaled_codes[i]) ++code_mismatches;
    }
    check(code_mismatches == 0, "A8 codes are scale invariant for an exact power-of-two factor");
}

// ---------------------------------------------------------------------------
// Section 4: real language-model widths with multiple gs256 groups
// ---------------------------------------------------------------------------
struct SyntheticMatrix {
    FractionalMatrix matrix;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale_bits;
    std::vector<uint16_t> offset_bits;
    std::vector<float> weights; // FP32 dequantized reference (per group)
};

SyntheticMatrix build_matrix(int64_t rows, int64_t cols, uint32_t seed) {
    SyntheticMatrix out;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    out.packed.assign(static_cast<size_t>(rows * cols / 2), 0);
    out.scale_bits.assign(static_cast<size_t>(rows * groups), 0);
    out.offset_bits.assign(static_cast<size_t>(rows * groups), 0);
    out.weights.assign(static_cast<size_t>(rows * cols), 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> group_values(static_cast<size_t>(kFractionalQ4GroupSize));
    std::vector<uint8_t> codes(static_cast<size_t>(kFractionalQ4GroupSize));
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t group = 0; group < groups; ++group) {
            for (int64_t i = 0; i < kFractionalQ4GroupSize; ++i) {
                // A per-group mean shift makes every group's fractional offset
                // distinct and non-zero, so a dropped offset correction cannot
                // hide behind a symmetric distribution.
                group_values[static_cast<size_t>(i)] =
                    dist(rng) + 0.25f * static_cast<float>(group % 5) - 0.5f;
            }
            const FractionalGroupParams params = fractional_group_params(group_values);
            fractional_quantize_group(group_values, params, codes);
            const size_t offset = static_cast<size_t>(row * groups + group);
            out.scale_bits[offset] = params.scale_bits;
            out.offset_bits[offset] = params.offset_bits;
            pack_fractional_codes(codes,
                                  std::span<uint8_t>(out.packed.data() +
                                                         (row * (cols / 2) + group * kFractionalQ4GroupSize / 2),
                                                     static_cast<size_t>(kFractionalQ4GroupSize / 2)));
            for (int64_t i = 0; i < kFractionalQ4GroupSize; ++i) {
                const float value = (static_cast<float>(codes[static_cast<size_t>(i)]) + params.offset) *
                                    params.scale;
                out.weights[static_cast<size_t>(row * cols + group * kFractionalQ4GroupSize + i)] = value;
            }
        }
    }
    out.matrix.rows = rows;
    out.matrix.cols = cols;
    out.matrix.packed = out.packed;
    out.matrix.scale_bits = out.scale_bits;
    out.matrix.offset_bits = out.offset_bits;
    return out;
}

void run_width_checks(int64_t cols) {
    const std::string tag = "K=" + std::to_string(cols);
    const int64_t rows = 3;
    SyntheticMatrix synthetic = build_matrix(rows, cols, static_cast<uint32_t>(cols));
    check(synthetic.matrix.valid(), tag + " matrix valid");
    check(synthetic.matrix.groups() == cols / kFractionalQ4GroupSize, tag + " group count");

    // One token-wide FP16 activation scale, independent of the weight groups.
    std::vector<float> token(static_cast<size_t>(cols));
    std::mt19937 rng(static_cast<uint32_t>(cols * 31 + 7));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& value : token) value = dist(rng);
    const ActivationQuantParams act = activation_quant_params(token);
    std::vector<int8_t> act_codes(token.size());
    check(activation_quantize_token(token, act, act_codes), tag + " activation quantize");

    // Distinct groups must not share a scale: the packed layout stores one
    // fp16 pair per 256 columns, so a per-row broadcast would be wrong.
    bool distinct_scales = false;
    for (int64_t group = 1; group < synthetic.matrix.groups(); ++group) {
        if (synthetic.scale_bits[static_cast<size_t>(group)] != synthetic.scale_bits[0]) {
            distinct_scales = true;
            break;
        }
    }
    check(distinct_scales, tag + " per-group scales differ");

    std::vector<double> got(static_cast<size_t>(rows));
    check(w4a8_gemv_f64(synthetic.matrix, act_codes, act.scale, got), tag + " gemv f64");

    // Independent reference: dequantize every weight, scale every activation,
    // accumulate in FP64 with fsum-like ordering (ascending index).
    for (int64_t row = 0; row < rows; ++row) {
        long double reference = 0.0L;
        for (int64_t col = 0; col < cols; ++col) {
            reference += static_cast<long double>(
                             synthetic.weights[static_cast<size_t>(row * cols + col)]) *
                         static_cast<long double>(static_cast<double>(act_codes[static_cast<size_t>(col)]) *
                                                  static_cast<double>(act.scale));
        }
        check_close(got[static_cast<size_t>(row)], static_cast<double>(reference), 1e-12, 1e-9,
                    tag + " row " + std::to_string(row) + " gemv f64 vs elementwise reference");
    }

    // Dropping the fractional offset correction must change the result, so the
    // comparison above actually guards the offset term.
    {
        double without_offset = 0.0;
        const int64_t row = 0;
        for (int64_t group = 0; group < synthetic.matrix.groups(); ++group) {
            const auto codes = std::span<const uint8_t>(
                synthetic.packed.data() + row * (cols / 2) + group * kFractionalQ4GroupSize / 2,
                static_cast<size_t>(kFractionalQ4GroupSize / 2));
            const auto slice = std::span<const int8_t>(
                act_codes.data() + group * kFractionalQ4GroupSize,
                static_cast<size_t>(kFractionalQ4GroupSize));
            without_offset += static_cast<double>(synthetic.matrix.scale(row, group)) *
                              static_cast<double>(w4a8_group_int_dot_packed(codes, slice));
        }
        without_offset *= static_cast<double>(act.scale);
        const double relative = std::fabs(without_offset - got[0]) / std::max(std::fabs(got[0]), 1e-30);
        check(relative > 1e-3, tag + " offset correction is material (rel diff " +
                                   std::to_string(relative) + ")");
    }

    // FP32 accumulation is not bit-identical, but must stay close to FP64.
    std::vector<float> got_f32(static_cast<size_t>(rows));
    check(w4a8_gemv_f32(synthetic.matrix, act_codes, act.scale, got_f32), tag + " gemv f32");
    for (int64_t row = 0; row < rows; ++row) {
        check_close(got_f32[static_cast<size_t>(row)], got[static_cast<size_t>(row)], 1e-5, 1e-3,
                    tag + " row " + std::to_string(row) + " gemv f32 vs f64");
    }

    // Determinism: identical inputs must reproduce identical bits.
    std::vector<double> again(static_cast<size_t>(rows));
    check(w4a8_gemv_f64(synthetic.matrix, act_codes, act.scale, again), tag + " gemv f64 repeat");
    check(std::memcmp(got.data(), again.data(), got.size() * sizeof(double)) == 0,
          tag + " f64 determinism");

    // Only one group active: the row dot must equal that group's contribution.
    {
        const int64_t row = 1;
        const int64_t group = synthetic.matrix.groups() / 2;
        std::vector<int8_t> sparse_act(static_cast<size_t>(cols), 0);
        for (int64_t i = 0; i < kFractionalQ4GroupSize; ++i) {
            sparse_act[static_cast<size_t>(group * kFractionalQ4GroupSize + i)] =
                act_codes[static_cast<size_t>(group * kFractionalQ4GroupSize + i)];
        }
        const double sparse_dot = w4a8_row_dot_f64(synthetic.matrix, row, sparse_act, act.scale);
        const auto codes = std::span<const uint8_t>(
            synthetic.packed.data() + row * (cols / 2) + group * kFractionalQ4GroupSize / 2,
            static_cast<size_t>(kFractionalQ4GroupSize / 2));
        const auto slice = std::span<const int8_t>(sparse_act.data() + group * kFractionalQ4GroupSize,
                                                   static_cast<size_t>(kFractionalQ4GroupSize));
        const double expected =
            static_cast<double>(act.scale) * static_cast<double>(synthetic.matrix.scale(row, group)) *
            (static_cast<double>(w4a8_group_int_dot_packed(codes, slice)) +
             static_cast<double>(synthetic.matrix.offset(row, group)) *
                 static_cast<double>(w4a8_activation_sum(slice)));
        check_close(sparse_dot, expected, 1e-15, 0.0, tag + " single-group isolation");
    }

    // Row dequantization matches the elementwise reference bit for bit.
    {
        std::vector<uint16_t> row_bits(static_cast<size_t>(cols));
        check(fractional_dequantize_row_bf16(synthetic.matrix, 2, row_bits), tag + " dequantize row bf16");
        size_t mismatches = 0;
        for (int64_t col = 0; col < cols; ++col) {
            if (row_bits[static_cast<size_t>(col)] !=
                f32_to_bf16_bits(synthetic.weights[static_cast<size_t>(2 * cols + col)])) {
                ++mismatches;
            }
        }
        check(mismatches == 0, tag + " row bf16 dequantize parity");
    }

    // Shape guards: a K tail that is not a whole group is rejected, not padded.
    {
        SyntheticMatrix truncated = build_matrix(1, kFractionalQ4GroupSize, 1);
        truncated.matrix.cols = kFractionalQ4GroupSize + 128;
        check(truncated.matrix.valid() == false, tag + " partial group rejected");
        std::vector<double> sink(1);
        std::vector<int8_t> short_act(static_cast<size_t>(kFractionalQ4GroupSize + 128), 0);
        check(w4a8_gemv_f64(truncated.matrix, short_act, 1.0f, sink) == false,
              tag + " partial group gemv rejected");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string vectors_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--vectors" && i + 1 < argc) {
            vectors_path = argv[++i];
        } else if (arg.rfind("--", 0) == 0) {
            std::fprintf(stderr, "unknown option %s\n", arg.c_str());
            return 2;
        } else {
            vectors_path = arg;
        }
    }
    if (vectors_path.empty()) {
        if (const char* env = std::getenv("UKA_GLIMMER_VECTORS")) vectors_path = env;
    }
    if (vectors_path.empty()) {
        std::fprintf(stderr, "usage: %s <synthetic_vectors.json>\n", argv[0]);
        return 2;
    }

    run_python_vectors(vectors_path);
    run_format_checks();
    run_activation_checks();
    run_width_checks(6656);  // q/k/v/gate/o projections, embed_tokens, lm_head
    run_width_checks(19968); // mlp.gate_proj / mlp.up_proj

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS fractional_q4 reference (K=6656, K=19968)\n");
    return 0;
}
