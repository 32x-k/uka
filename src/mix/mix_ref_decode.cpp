// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#include "uka/mix_ref_decode.hpp"
#include "common.hpp"
#include "../float_bits.hpp"

#include <algorithm>
#include <cmath>

namespace uka::mix {
using detail::require;

std::vector<uint8_t> unpack_codes(Bytes packed, size_t rows, size_t cols, unsigned bits) {
    require(rows && cols && bits >= 2 && bits <= 7, "invalid code geometry");
    const size_t row_bits = detail::product(cols, bits);
    const size_t stride = detail::ceil_div(row_bits, 8);
    require(packed.size() == detail::product(rows, stride), "incorrect packed code length");
    std::vector<uint8_t> out(detail::product(rows, cols));
    for (size_t r = 0; r < rows; ++r) {
        const auto* row = packed.data() + r * stride;
        if (row_bits % 8)
            require((row[stride - 1] >> (row_bits % 8)) == 0, "non-zero code row padding");
        for (size_t c = 0; c < cols; ++c)
            out[r * cols + c] = static_cast<uint8_t>(detail::code_at(row, c * bits, bits));
    }
    return out;
}

void fwht128(std::span<double, BLOCK_K> block) {
    for (size_t h = 1; h < BLOCK_K; h *= 2) {
        for (size_t base = 0; base < BLOCK_K; base += 2 * h) {
            for (size_t i = base; i < base + h; ++i) {
                const double a = block[i], b = block[i + h];
                block[i] = a + b;
                block[i + h] = a - b;
            }
        }
    }
}

void unrotate_weight(std::span<float> weights) {
    require(weights.size() % BLOCK_K == 0, "FWHT input size is not divisible by 128");
    for (size_t i = 0; i < weights.size(); i += BLOCK_K) {
        std::array<double, BLOCK_K> block;
        std::ranges::copy(weights.subspan(i, BLOCK_K), block.begin());
        fwht128(block);
        for (size_t j = 0; j < BLOCK_K; ++j) {
            const float v = static_cast<float>(block[j]);
            require(std::isfinite(v), "inverse fwht128 is not finite in float32");
            weights[i + j] = v;
        }
    }
}

namespace detail {

QuantEntry::QuantEntry(const MixReader& reader, size_t index)
    : entry(reader.entries()[index]) {
    const auto& enc = reader.encoding(index);
    i8 = std::string_view(enc.scheme) == "i8";
    rotated = std::string_view(enc.transform) == "fwht128";
    bf16 = static_cast<DType>(enc.planes[i8 ? 1 : 2].dtype) == DType::bf16;
    codes = reader.plane_span(index, 0);
    scales = reader.plane_span(index, i8 ? 1 : 2);
    if (enc.n_planes == 4)
        columns = reader.plane_span(index, 3);
    groups = entry.cols / BLOCK_K;
    lanes = size_t(enc.planes[0].block[0]);
    steps = i8 ? 0 : size_t(enc.planes[1].block[0]) / lanes;
    bits = dtype_bits(static_cast<DType>(enc.planes[0].dtype));
    state_bits = i8 ? 0 : unsigned(enc.planes[1].block[1]);
    row_bytes = entry.cols / 8 * bits;
    if (!i8) {
        const auto constants = reader.plane_span(index, 1);
        for (size_t lane = 0; lane < lanes; ++lane)
            ab[lane] = {le<uint32_t>(constants.data() + lane * 8), le<uint32_t>(constants.data() + lane * 8 + 4)};
    }
}

float QuantEntry::scale(size_t row, size_t group) const {
    if (bf16)
        return uka::detail::bf16_bits_to_f32(le<uint16_t>(scales.data() + (row * groups + group) * 2));
    const float rs = le<float>(scales.data() + row * 4);
    return columns.empty() ? rs : rs * le<float>(columns.data() + group * 4);
}

int8_t QuantEntry::value(size_t row, size_t col) const {
    if (i8)
        return le<int8_t>(codes.data() + row * row_bytes + col);
    const size_t step = row / lanes;
    const size_t begin = step / steps * steps;
    uint32_t state = 0;
    size_t pos = step;
    // The newest code occupies the low bits. Wrap within this run only.
    for (unsigned shift = 0; shift < state_bits; shift += bits) {
        state |= code_at(codes.data() + pos * row_bytes, col * bits, bits) << shift;
        pos = pos == begin ? begin + steps - 1 : pos - 1;
    }
    const auto& pair = ab[row % lanes];
    return mad_value(state & ((1u << state_bits) - 1), pair[0], pair[1]);
}

void QuantEntry::validate() const {
    if (i8) {
        require(std::ranges::find(codes, 0x80) == codes.end(), "i8 code -128 is outside the symmetric range");
    } else {
        for (size_t lane = 0; lane < lanes; ++lane) {
            const auto [a, b] = ab[lane];
            bool nonzero = false;
            for (uint32_t st = 0; st < (1u << state_bits) && !nonzero; ++st)
                nonzero = mad_value(st, a, b) != 0;
            require(nonzero, "all-zero MAD codebook");
        }
    }

    const auto maximum_scale = [](Bytes raw, bool bf16) {
        const size_t width = bf16 ? 2 : 4;
        float maximum = 0;
        for (size_t i = 0; i < raw.size(); i += width) {
            const float s = bf16 ? uka::detail::bf16_bits_to_f32(le<uint16_t>(raw.data() + i))
                                 : le<float>(raw.data() + i);
            require(std::isfinite(s) && s >= 0, "non-finite or negative scale");
            maximum = std::max(maximum, s);
        }
        return maximum;
    };
    // Row and column scales form an outer product of non-negative floats.
    // Its float32 maximum is the product of the two maxima.
    float maximum = maximum_scale(scales, bf16);
    if (!columns.empty())
        maximum *= maximum_scale(columns, false);
    const int qmax = i8 ? 127 : 126;
    require(std::isfinite(float(qmax) * maximum), "qmax * scale overflows float32");

    constexpr double rounding_margin = 1.0 + 0x1p-20;
    if (!rotated || BLOCK_K * qmax * double(maximum) * rounding_margin < std::numeric_limits<float>::max())
        return;
    // When the bound is inconclusive, check one block at a time. Large
    // tensors need no full-sized temporary during validation.
    for (size_t r = 0; r < entry.rows; ++r) {
        for (size_t g = 0; g < groups; ++g) {
            const float s = scale(r, g);
            std::array<float, BLOCK_K> block;
            for (size_t c = 0; c < BLOCK_K; ++c)
                block[c] = float(value(r, g * BLOCK_K + c)) * s;
            unrotate_weight(block);
        }
    }
}

} // namespace detail

DecodedEntry decode_entry(const MixReader& reader, size_t index) {
    const auto& enc = reader.encoding(index);
    if (std::string_view(enc.scheme) == "plain") {
        PlainDecode out{static_cast<DType>(enc.planes[0].dtype), reader.plane_span(index, 0), {}};
        if (out.dtype == DType::bf16) {
            out.float32.resize(out.array.size() / 2);
            for (size_t i = 0; i < out.float32.size(); ++i)
                out.float32[i] = uka::detail::bf16_bits_to_f32(detail::le<uint16_t>(out.array.data() + i * 2));
        }
        return out;
    }

    const detail::QuantEntry q(reader, index);
    const auto count = q.entry.rows * q.entry.cols;
    QuantDecode out;
    out.q.resize(count);
    out.scale.resize(count);
    out.w_rot.resize(count);
    size_t i = 0;
    for (size_t r = 0; r < q.entry.rows; ++r) {
        for (size_t g = 0; g < q.groups; ++g) {
            const float s = q.scale(r, g);
            for (size_t c = 0; c < BLOCK_K; ++c, ++i) {
                out.q[i] = q.value(r, g * BLOCK_K + c);
                out.scale[i] = s;
                out.w_rot[i] = float(out.q[i]) * s;
            }
        }
    }
    out.w = out.w_rot;
    if (q.rotated)
        unrotate_weight(out.w);
    return out;
}

} // namespace uka::mix
