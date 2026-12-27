// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#include "uka/mix_tile_repack.hpp"
#include "common.hpp"

#include <algorithm>
#include <functional>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <new>
#include <thread>

namespace uka::mix {

void repack_i8_g4(Bytes bytes, std::span<uint8_t> out) {
    if (bytes.size() % 512 || bytes.size() != out.size())
        throw MixError("invalid i8 four-group code span");
    // [row][group/4][group%4][lane][4 bytes] -> [...][lane][group%4][4 bytes]
    for (size_t off = 0; off < bytes.size(); off += 512)
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned u = 0; u < 4; ++u)
                std::memcpy(out.data() + off + lane * 16 + u * 4,
                            bytes.data() + off + u * 128 + lane * 4, 4);
}

namespace {

constexpr size_t columns_per_lane = BLOCK_K / IQR_LANES;
using detail::code_at;
using detail::le;
using detail::require;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Transpose fields of size Shift between two sets of 24-bit words.
// Each pair first trades alternating 6-bit codes, then each set of
// four trades 12-bit pairs. No field crosses into a different lane.
template <unsigned Shift>
__attribute__((target("avx512f"))) inline void exchange_fields(__m512i& a, __m512i& b) {
    const auto low = _mm512_set1_epi32(Shift == 6 ? 0x03f03f : 0xfff);
    const auto diff = _mm512_and_si512(low, _mm512_xor_si512(b, _mm512_srli_epi32(a, Shift)));
    a = _mm512_xor_si512(a, _mm512_slli_epi32(diff, Shift));
    b = _mm512_xor_si512(b, diff);
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) void pack_six_rows(const uint8_t* src, uint8_t* dst,
                                                                          size_t stride, size_t blocks) {
    // Each half of a 128-column K block has exactly 48 input bytes per row.
    // Zero the other bytes so index 48 supplies a padding byte even at EOF.
    // 16 lanes of four columns, interleaved in the order needed by
    // the final lane-local 4x4 dword transposes.
    static constexpr auto shuffle = [] {
        std::array<uint8_t, 64> v{};
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned lane = (j % 4) * 4 + j / 4;
            for (unsigned b = 0; b < 4; ++b)
                v[4 * j + b] = b == 3 ? 48 : lane * 3 + b;
        }
        return v;
    }();
    const auto perm = _mm512_loadu_si512(shuffle.data());
    for (size_t block = 0; block < blocks; ++block)
        for (unsigned half = 0; half < 2; ++half) {
            __m512i row[16], word[12];
            for (unsigned i = 0; i < 16; ++i) {
                const auto* q = src + (15 - i) * stride + block * 96 + half * 48;
                auto v = _mm512_maskz_loadu_epi8((1ull << 48) - 1, q);
                row[i] = _mm512_permutexvar_epi8(perm, v);
            }
            for (unsigned i = 0; i < 16; i += 4) {
                exchange_fields<6>(row[i], row[i + 1]);
                exchange_fields<6>(row[i + 2], row[i + 3]);
                exchange_fields<12>(row[i], row[i + 2]);
                exchange_fields<12>(row[i + 1], row[i + 3]);
            }
            // A column has four 24-bit runs, packed into three dwords.
            for (unsigned i = 0; i < 4; ++i) {
                word[3 * i] = _mm512_or_si512(row[i], _mm512_slli_epi32(row[4 + i], 24));
                word[3 * i + 1] =
                    _mm512_or_si512(_mm512_srli_epi32(row[4 + i], 8), _mm512_slli_epi32(row[8 + i], 16));
                word[3 * i + 2] =
                    _mm512_or_si512(_mm512_srli_epi32(row[8 + i], 16), _mm512_slli_epi32(row[12 + i], 8));
            }
            for (unsigned i = 0; i < 12; i += 4) {
                auto* p = dst + block * 1536 + (i / 4) * 512 + half * 256;
                auto a = _mm512_unpacklo_epi32(word[i], word[i + 2]);
                auto b = _mm512_unpacklo_epi32(word[i + 1], word[i + 3]);
                auto c = _mm512_unpackhi_epi32(word[i], word[i + 2]);
                auto e = _mm512_unpackhi_epi32(word[i + 1], word[i + 3]);
                _mm512_storeu_si512(p, _mm512_unpacklo_epi32(a, b));
                _mm512_storeu_si512(p + 64, _mm512_unpackhi_epi32(a, b));
                _mm512_storeu_si512(p + 128, _mm512_unpacklo_epi32(c, e));
                _mm512_storeu_si512(p + 192, _mm512_unpackhi_epi32(c, e));
            }
        }
}
#endif

// Coalesced lanes contain their four columns in order, with rows in reverse
// order inside each column. Each lane owns exactly 2*bits dwords.
uint8_t unit_code(const uint8_t* unit, unsigned bits, size_t row, size_t col) {
    const size_t lane = col / columns_per_lane;
    const size_t bit = ((col % columns_per_lane) * IQR_TILE_ROWS + (IQR_TILE_ROWS - 1 - row)) * bits;
    const size_t dw = bit / 32, shift = bit % 32;
    uint32_t word = le<uint32_t>(unit + 4 * unit_dword_index(bits, lane, dw)) >> shift;
    if (shift + bits > 32)
        word |= le<uint32_t>(unit + 4 * unit_dword_index(bits, lane, dw + 1)) << (32 - shift);
    return static_cast<uint8_t>(word & ((1u << bits) - 1));
}

} // namespace

size_t tile_bytes(size_t rows, size_t cols, unsigned bits) {
    require(rows && cols && rows % IQR_TILE_ROWS == 0 && cols % BLOCK_K == 0 &&
            bits >= 2 && bits <= 7, "IQR needs positive 16x128 multiples and 2..7 bits");
    return detail::product(detail::product(rows / IQR_TILE_ROWS, cols / BLOCK_K), IQR_TILE_ALIGNMENT * bits);
}

void IqrTile::Delete::operator()(uint8_t* p) const noexcept {
    ::operator delete[](p, std::align_val_t{IQR_TILE_ALIGNMENT});
}

IqrTile repack_mad1_to_iqr_tile(Bytes codes, size_t rows, size_t cols, unsigned bits, unsigned workers) {
    const size_t bytes = tile_bytes(rows, cols, bits);
    require(codes.size() == bytes, "packed codes have incorrect length");
    require(workers > 0, "repack worker count must be positive");
    IqrTile output;
    output.data_.reset(static_cast<uint8_t*>(::operator new[](bytes, std::align_val_t{IQR_TILE_ALIGNMENT})));
    output.size_ = bytes;
    repack_mad1_into(codes, rows, cols, bits, {output.data_.get(), bytes}, workers);
    return output;
}

void repack_mad1_into(Bytes codes, size_t rows, size_t cols, unsigned bits,
                      std::span<uint8_t> dst, unsigned workers) {
    const size_t bytes = tile_bytes(rows, cols, bits);
    require(codes.size() == bytes, "packed codes have incorrect length");
    require(dst.size() == bytes, "IQR destination has incorrect length");
    require(workers > 0, "repack worker count must be positive");
    const std::less_equal<const uint8_t*> before;
    require(before(codes.data() + bytes, dst.data()) || before(dst.data() + bytes, codes.data()),
            "IQR destination overlaps input");
    const size_t rt_count = rows / IQR_TILE_ROWS, kb_count = cols / BLOCK_K;
    const size_t stride = bytes / rows, unit_bytes = IQR_TILE_ALIGNMENT * bits;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool vector_six = bits == 6 && __builtin_cpu_supports("avx512vbmi") &&
                            __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512f");
#endif
    const auto repack_rows = [&](size_t begin, size_t end) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (vector_six) {
            for (size_t rt = begin; rt < end; ++rt) {
                const size_t offset = rt * IQR_TILE_ROWS * stride;
                pack_six_rows(codes.data() + offset, dst.data() + offset, stride, kb_count);
            }
            return;
        }
#endif
        for (size_t rt = begin; rt < end; ++rt) {
            for (size_t kb = 0; kb < kb_count; ++kb) {
                auto* unit = dst.data() + (rt * kb_count + kb) * unit_bytes;
                const auto* tile_input = codes.data() + rt * IQR_TILE_ROWS * stride + kb * (BLOCK_K / 8) * bits;
                for (size_t lane = 0; lane < IQR_LANES; ++lane) {
                    std::array<uint32_t, 14> words{};
                    size_t bit = 0;
                    for (size_t e = 0; e < columns_per_lane; ++e) {
                        const size_t col_bit = (columns_per_lane * lane + e) * bits;
                        for (size_t q = 0; q < IQR_TILE_ROWS; ++q, bit += bits) {
                            const auto* row = tile_input + (IQR_TILE_ROWS - 1 - q) * stride;
                            const uint32_t code = code_at(row, col_bit, bits);
                            const size_t dw = bit / 32, shift = bit % 32;
                            words[dw] |= code << shift;
                            if (shift + bits > 32)
                                words[dw + 1] |= code >> (32 - shift);
                        }
                    }
                    for (size_t dw = 0; dw < 2 * bits; ++dw)
                        detail::store_le32(unit + 4 * unit_dword_index(bits, lane, dw), words[dw]);
                }
            }
        }
    };
    {
        const size_t count = std::min<size_t>(workers, rt_count);
        const size_t per_worker = rt_count / count, extra = rt_count % count;
        std::vector<std::jthread> threads;
        threads.reserve(count - 1);
        size_t next = per_worker + (extra != 0);
        const size_t first_end = next;
        for (size_t i = 1; i < count; ++i) {
            const size_t end = next + per_worker + (i < extra);
            threads.emplace_back(repack_rows, next, end);
            next = end;
        }
        repack_rows(0, first_end);
    }
}

std::vector<uint8_t> unrepack_iqr_tile_to_mad1(Bytes tile, size_t rows, size_t cols, unsigned bits) {
    const size_t bytes = tile_bytes(rows, cols, bits);
    require(tile.size() == bytes, "IQR tile has incorrect length");
    std::vector<uint8_t> codes(bytes);
    const size_t stride = bytes / rows, kb_count = cols / BLOCK_K;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t kb = 0; kb < kb_count; ++kb) {
            const auto* unit = tile.data() + (r / IQR_TILE_ROWS * kb_count + kb) * IQR_TILE_ALIGNMENT * bits;
            auto* row = codes.data() + r * stride + kb * (BLOCK_K / 8) * bits;
            for (size_t c = 0; c < BLOCK_K; ++c) {
                const size_t bit = c * bits, shift = bit % 8;
                const unsigned code = unit_code(unit, bits, r % IQR_TILE_ROWS, c);
                row[bit / 8] |= uint8_t(code << shift);
                if (shift + bits > 8)
                    row[bit / 8 + 1] |= uint8_t(code >> (8 - shift));
            }
        }
    }
    return codes;
}

uint8_t iqr_tile_code(Bytes tile, size_t rows, size_t cols, unsigned bits, size_t row, size_t col) {
    require(tile.size() == tile_bytes(rows, cols, bits), "IQR tile has incorrect length");
    require(row < rows && col < cols, "IQR coordinates out of range");
    const size_t unit = row / IQR_TILE_ROWS * (cols / BLOCK_K) + col / BLOCK_K;
    return unit_code(tile.data() + unit * IQR_TILE_ALIGNMENT * bits, bits, row % IQR_TILE_ROWS, col % BLOCK_K);
}

} // namespace uka::mix
