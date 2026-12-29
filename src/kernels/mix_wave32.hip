// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#include "reduce_tile.cuh"
#include "uka/mix_abi.hpp"
#include "uka/mix_matrix.hpp"

#include <hip/hip_runtime.h>
#include <utility>

namespace {

using namespace uka::mix;
constexpr unsigned wave = 32;
constexpr unsigned waves_per_block = 4;
constexpr unsigned threads = wave * waves_per_block;
constexpr unsigned tile_rows = 16;

__device__ __forceinline__ unsigned lane_id() { return threadIdx.x % wave; }

__device__ __forceinline__ size_t wave_index() {
    return size_t(blockIdx.x) * waves_per_block + threadIdx.x / wave;
}

__device__ __forceinline__ float sum_wave(float value) {
    #pragma unroll
    for (unsigned d = wave / 2; d != 0; d /= 2)
        value += __shfl_down(value, d, wave);
    return value;
}

__device__ __forceinline__ float bf16(uint16_t value) {
    return __uint_as_float(uint32_t(value) << 16);
}

// The first tile of each run takes its seed from the last tile of that run.
__device__ __forceinline__ size_t previous_tile(size_t tile, unsigned run_tiles) {
    return (tile & (run_tiles - 1)) == 0 ? tile + run_tiles - 1 : tile - 1;
}

// Each lane owns four columns. Their 16 codes run from row 15 at the
// least significant end to row 0 at the most significant end.
template<unsigned Bits>
struct IqrLane {
    uint32_t words[2 * Bits];

    __device__ __forceinline__ explicit IqrLane(const uint8_t* unit) {
        const auto* data = static_cast<const uint8_t*>(__builtin_assume_aligned(unit, 16));
        const unsigned lane = lane_id();
        #pragma unroll
        for (unsigned plane = 0; plane < Bits / 2; ++plane) {
            uint4 v;
            __builtin_memcpy(&v, data + (plane * wave + lane) * sizeof(v), sizeof(v));
            words[4 * plane] = v.x;
            words[4 * plane + 1] = v.y;
            words[4 * plane + 2] = v.z;
            words[4 * plane + 3] = v.w;
        }
        if constexpr (Bits % 2) {
            uint2 v;
            __builtin_memcpy(&v, data + (Bits / 2) * wave * sizeof(uint4) + lane * sizeof(v), sizeof(v));
            words[2 * Bits - 2] = v.x;
            words[2 * Bits - 1] = v.y;
        }
    }

    template<unsigned Column, unsigned Row>
    __device__ __forceinline__ uint32_t state(const uint8_t* prev) const {
        constexpr unsigned end = (Column + 1) * tile_rows * Bits;
        constexpr unsigned start = end - (Row + 1) * Bits;
        constexpr unsigned index = start / 32;
        constexpr unsigned shift = start % 32;
        constexpr unsigned remaining = end - start;
        // The trellis state is a contiguous window starting at this code.
        // Read the next word for windows that cross a boundary in this column.
        uint32_t value = words[index] >> shift;
        if constexpr (shift + MAX_STATE_BITS > 32 && remaining > 32 - shift)
            value |= words[index + 1] << (32 - shift);
        if constexpr (remaining < MAX_STATE_BITS) {
            constexpr unsigned seed_word = Column * tile_rows * Bits / 32;
            constexpr unsigned seed_shift = Column * tile_rows * Bits % 32;
            static_assert(seed_shift + MAX_STATE_BITS <= 32);
            // At a column boundary, finish the window with the last codes
            // of the preceding tile in the same trellis run.
            constexpr unsigned plane = seed_word / 4;
            constexpr unsigned stride = (Bits % 2 && plane == Bits / 2) ? 2 : 4;
            const auto* prior_plane = reinterpret_cast<const uint32_t*>(prev + plane * wave * sizeof(uint4));
            const uint32_t prior = prior_plane[lane_id() * stride + seed_word % 4];
            value = (value & ((1u << remaining) - 1)) | ((prior >> seed_shift) << remaining);
        }
        return value;
    }
};

__device__ __forceinline__ float mad1_value(uint32_t state, float scale) {
    static_assert(MAX_STATE_BITS <= 24 && MAD_A < (1u << 24));
    uint32_t hash;
    asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(hash) : "v"(state), "s"(MAD_A), "s"(MAD_B));
    const uint32_t p = hash & 0x3F3F3F3Fu;
    const int q = int(__builtin_amdgcn_sad_u8(p, 0u, uint32_t(-126)));
    return float(q) * scale;
}

template<unsigned Bits, unsigned Row, unsigned Column>
__device__ __forceinline__ float mad1_weight(
    const IqrLane<Bits>& current, const uint8_t* previous, unsigned state_mask, float scale) {
    const uint32_t state = current.template state<Column, Row>(previous) & state_mask;
    return mad1_value(state, scale);
}

// Match the CPU reference's four FMAs per lane and row in column order.
// Sharing a decoded row only changes which activations consume the weights.
template<unsigned Bits, unsigned Base, unsigned Row, unsigned Height, unsigned Count>
__device__ __forceinline__ void mad1_row(
    float (&accum)[Height][Count], const IqrLane<Bits>& current, const uint8_t* previous,
    unsigned state_mask, float scale, const float4 (&x)[Count]) {
    const float w0 = mad1_weight<Bits, Base + Row, 0>(current, previous, state_mask, scale);
    const float w1 = mad1_weight<Bits, Base + Row, 1>(current, previous, state_mask, scale);
    const float w2 = mad1_weight<Bits, Base + Row, 2>(current, previous, state_mask, scale);
    const float w3 = mad1_weight<Bits, Base + Row, 3>(current, previous, state_mask, scale);
    #pragma unroll
    for (unsigned m = 0; m < Count; ++m) {
        float v = fmaf(w0, x[m].x, accum[Row][m]);
        v = fmaf(w1, x[m].y, v);
        v = fmaf(w2, x[m].z, v);
        accum[Row][m] = fmaf(w3, x[m].w, v);
    }

    // Bound the lifetimes of hash and FMA temporaries across unrolled rows.
    // This is a compiler scheduling barrier and emits no GPU synchronization.
    constexpr unsigned single_rows_per_schedule = Bits == 4 ? 8 : 4;
    constexpr unsigned rows_per_schedule = Count == 1 ? single_rows_per_schedule : 2;
    if constexpr (Row % rows_per_schedule == rows_per_schedule - 1)
        __builtin_amdgcn_sched_barrier(0);
}

template<unsigned Bits, unsigned Base = 0, unsigned Height, unsigned Count, unsigned... Row>
__device__ __forceinline__ void mad1_rows(
    float (&accum)[Height][Count], const IqrLane<Bits>& current, const uint8_t* previous,
    unsigned state_mask, const float (&scale)[Height], const float4 (&x)[Count],
    std::integer_sequence<unsigned, Row...>) {
    (mad1_row<Bits, Base, Row>(accum, current, previous, state_mask, scale[Row], x), ...);
}

template<unsigned Bits>
__device__ __forceinline__ void mad1_single(
    const float* x_rot, const uint8_t* codes, const float* row_scale,
    const uint16_t* group_scale, const float* col_scale, float* y,
    unsigned rows, unsigned groups, unsigned run_tiles, unsigned state_mask,
    size_t token) {
    // Every lane in a wave accesses the same output rows and scales.
    const size_t tile = __builtin_amdgcn_readfirstlane(unsigned(wave_index()));
    const size_t row = tile * tile_rows;
    if (row >= rows)
        return;

    const size_t prev = previous_tile(tile, run_tiles);
    constexpr unsigned unit_bytes = 256 * Bits;
    const size_t x_stride = size_t(groups) * wave;
    const auto* x = reinterpret_cast<const float4*>(x_rot) + token * x_stride + lane_id();
    auto* out = y + token * rows + row;
    float accum[tile_rows][1]{};
    float row_scales[tile_rows];
    if (row_scale) {
        #pragma unroll
        for (unsigned r = 0; r < tile_rows; ++r)
            row_scales[r] = row_scale[row + r];
    }

    for (unsigned g = 0; g < groups; ++g) {
        const IqrLane<Bits> current(codes + (tile * groups + g) * unit_bytes);
        const auto* previous = codes + (prev * groups + g) * unit_bytes;
        const float4 activation[]{x[g * wave]};

        float scales[tile_rows];
        const float column = col_scale ? col_scale[g] : 1.0f;
        #pragma unroll
        for (unsigned r = 0; r < tile_rows; ++r)
            scales[r] = row_scale ? row_scales[r] * column : bf16(group_scale[(row + r) * groups + g]);
        mad1_rows(accum, current, previous, state_mask, scales, activation,
                  std::make_integer_sequence<unsigned, tile_rows>{});
    }

    #pragma unroll
    for (unsigned r = 0; r < tile_rows; ++r) {
        const float result = sum_wave(accum[r][0]);
        if (lane_id() == 0)
            out[r] = result;
    }
}

template<unsigned Bits, bool Indexed = false>
__device__ __forceinline__ void mad1_batch_impl(
    const float* x_rot, const uint8_t* codes, const float* row_scale,
    const uint16_t* group_scale, const float* col_scale, float* y,
    unsigned rows, unsigned groups, unsigned run_tiles, unsigned state_mask, unsigned batch,
    size_t first, const unsigned* pairs = nullptr, unsigned divisor = 1) {
    constexpr unsigned count = Indexed ? RoutedGroup::exact_width : 4;
    constexpr unsigned height = tile_rows / waves_per_block;
    const unsigned wave_in_block = __builtin_amdgcn_readfirstlane(threadIdx.x / wave);
    const size_t tile = blockIdx.x;
    const size_t row = tile * tile_rows + wave_in_block * height;
    if (tile * tile_rows >= rows)
        return;
    const size_t prev = previous_tile(tile, run_tiles);
    constexpr unsigned unit_bytes = 256 * Bits;
    const size_t x_stride = size_t(groups) * wave;
    const auto* x = reinterpret_cast<const float4*>(x_rot) + first * x_stride + lane_id();
    auto* out = y + first * rows + row;
    size_t inputs[count];
    if constexpr (Indexed) {
        #pragma unroll
        for (unsigned m = 0; m < count; ++m) {
            inputs[m] = size_t(pairs[m] / divisor) * x_stride;
        }
    }
    float accum[height][count]{};
    float row_scales[height];
    if (row_scale) {
        #pragma unroll
        for (unsigned r = 0; r < height; ++r)
            row_scales[r] = row_scale[row + r];
    }
    // Contiguous batches share a packed tile through LDS. Routed batches
    // load directly so the four waves can progress independently.
    __shared__ __align__(16) uint2 packed[unit_bytes / sizeof(uint2)];

    for (unsigned g = 0; g < groups; ++g) {
        const auto* source = reinterpret_cast<const uint2*>(codes + (tile * groups + g) * unit_bytes);
        // Routed tiles reuse cache lines across waves without a workgroup barrier.
        if constexpr (!Indexed) {
            #pragma unroll
            for (unsigned plane = 0; plane < Bits / 4; ++plane)
                packed[plane * threads + threadIdx.x] = source[plane * threads + threadIdx.x];
            if constexpr (Bits % 4) {
                if (threadIdx.x < (Bits % 4) * wave)
                    packed[(Bits / 4) * threads + threadIdx.x] = source[(Bits / 4) * threads + threadIdx.x];
            }
        }
        const auto* previous = codes + (prev * groups + g) * unit_bytes;
        float4 activation[count]{};
        #pragma unroll
        for (unsigned m = 0; m < count; ++m)
            if (Indexed || first + m < batch)
                activation[m] = x[(Indexed ? inputs[m] : m * x_stride) + g * wave];
        float scale[height];
        const float column = col_scale ? col_scale[g] : 1.0f;
        #pragma unroll
        for (unsigned r = 0; r < height; ++r)
            scale[r] = row_scale ? row_scales[r] * column : bf16(group_scale[(row + r) * groups + g]);
        if constexpr (!Indexed) __syncthreads();
        const IqrLane<Bits> current(reinterpret_cast<const uint8_t*>(Indexed ? source : packed));
        using Rows = std::make_integer_sequence<unsigned, height>;
        switch (wave_in_block) {
        case 0: mad1_rows<Bits, 0>(accum, current, previous, state_mask, scale, activation, Rows{}); break;
        case 1: mad1_rows<Bits, height>(accum, current, previous, state_mask, scale, activation, Rows{}); break;
        case 2: mad1_rows<Bits, 2 * height>(accum, current, previous, state_mask, scale, activation, Rows{}); break;
        default: mad1_rows<Bits, 3 * height>(accum, current, previous, state_mask, scale, activation, Rows{}); break;
        }
        if constexpr (!Indexed) __syncthreads(); // All waves must finish reading before the next tile is staged.
    }

    if constexpr (Indexed) {
        static_assert(height == 4 && count == 8);
        const float result = uka::kernels::reduce_4x8_tile(accum);
        const unsigned m = lane_id() / height;
        if (m < batch)
            y[size_t(pairs[m]) * rows + row + lane_id() % height] = result;
        return;
    }
    #pragma unroll
    for (unsigned r = 0; r < height; ++r) {
        #pragma unroll
        for (unsigned m = 0; m < count; ++m) {
            if (first + m < batch) {
                const float result = sum_wave(accum[r][m]);
                if (lane_id() == 0) {
                    out[size_t(m) * rows + r] = result;
                }
            }
        }
    }
}

template<unsigned Bits>
__device__ __forceinline__ void mad1_batch(
    const float* x_rot, const uint8_t* codes, const float* row_scale,
    const uint16_t* group_scale, const float* col_scale, float* y,
    unsigned rows, unsigned groups, unsigned run_tiles, unsigned state_mask, unsigned batch) {
    constexpr unsigned count = 4;
    mad1_batch_impl<Bits>(x_rot, codes, row_scale, group_scale, col_scale, y,
                          rows, groups, run_tiles, state_mask, batch, size_t(blockIdx.y) * count);
}

} // namespace

using Half4 = _Float16 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4 butterfly128(float4 v) {
    const float a = v.x + v.y, b = v.x - v.y;
    const float c = v.z + v.w, d = v.z - v.w;
    float4 transformed{a + c, b + d, a - c, b - d};

    #pragma unroll
    for (unsigned stride = 1; stride < wave; stride *= 2) {
        const float4 peer{__shfl_xor(transformed.x, stride, wave),
                          __shfl_xor(transformed.y, stride, wave),
                          __shfl_xor(transformed.z, stride, wave),
                          __shfl_xor(transformed.w, stride, wave)};
        if (lane_id() & stride)
            transformed = {peer.x - transformed.x, peer.y - transformed.y,
                           peer.z - transformed.z, peer.w - transformed.w};
        else
            transformed = {transformed.x + peer.x, transformed.y + peer.y,
                           transformed.z + peer.z, transformed.w + peer.w};
    }
    return transformed;
}

template<class T>
__device__ __forceinline__ void rotate128(const float4* input, T* output, uint64_t blocks) {
    const size_t block = wave_index();
    if (block >= blocks)
        return;

    const size_t index = block * wave + lane_id();
    const float4 transformed = butterfly128(input[index]);
    if constexpr (sizeof(T) == sizeof(float4)) output[index] = transformed;
    else output[index] = Half4{_Float16(transformed.x), _Float16(transformed.y),
                               _Float16(transformed.z), _Float16(transformed.w)};
}

extern "C" __global__ __launch_bounds__(threads)
void fwht128_wave32(const float4* input, float4* output, uint64_t blocks) {
    rotate128(input, output, blocks);
}

// Match the WMMA operand conversion once per activation instead of once
// for every expert output tile.
extern "C" __global__ __launch_bounds__(threads)
void fwht128_wave32_half(const float4* input, Half4* output, uint64_t blocks) {
    rotate128(input, output, blocks);
}

// Gate and up are separate for shared experts, interleaved by row for routed experts.
template<class T>
__device__ __forceinline__ void swiglu_rotate(const float4* gate, const float4* up, T* out,
                                              unsigned width, unsigned stride) {
    const unsigned i = blockIdx.x * threads + threadIdx.x;
    if (i >= width) return;
    const size_t j = size_t(blockIdx.y) * stride + i;
    const float4 g = gate[j], u = up[j];
    auto act = [](float x, float y) { return (x / (1.0f + expf(-x))) * y; };
    const float4 v = butterfly128({act(g.x, u.x), act(g.y, u.y), act(g.z, u.z), act(g.w, u.w)});
    const size_t dest = size_t(blockIdx.y) * width + i;
    if constexpr (sizeof(T) == sizeof(float4)) out[dest] = v;
    else out[dest] = Half4{_Float16(v.x), _Float16(v.y), _Float16(v.z), _Float16(v.w)};
}

extern "C" __global__ __launch_bounds__(threads)
void mix_swiglu_fwht(const float4* gate, const float4* up, float4* out, unsigned width, unsigned stride) {
    swiglu_rotate(gate, up, out, width, stride);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_swiglu_fwht_half(const float4* gate, const float4* up, Half4* out, unsigned width, unsigned stride) {
    swiglu_rotate(gate, up, out, width, stride);
}

// The single-token entry points use the original grid and argument layout.
#define MIX_MAD1_KERNEL(bits) \
extern "C" __global__ __launch_bounds__(threads) \
void mix_mad1_iqr_gemv_wave32_u##bits( \
    const float* x_rot, const uint8_t* codes, const float* row_scale, \
    const uint16_t* group_scale, const float* col_scale, float* y, \
    unsigned rows, unsigned groups, unsigned run_tiles, unsigned state_mask) { \
    mad1_single<bits>(x_rot, codes, row_scale, group_scale, col_scale, y, \
               rows, groups, run_tiles, state_mask, blockIdx.y); \
}

// One workgroup per 16 output rows and up to four tokens.
#define MIX_MAD1_BATCH_KERNEL(bits) \
extern "C" __global__ __launch_bounds__(threads) \
void mix_mad1_iqr_gemv_wave32_batch_u##bits( \
    const float* x_rot, const uint8_t* codes, const float* row_scale, \
    const uint16_t* group_scale, const float* col_scale, float* y, \
    unsigned rows, unsigned groups, unsigned run_tiles, unsigned state_mask, unsigned batch) { \
    mad1_batch<bits>(x_rot, codes, row_scale, group_scale, col_scale, y, \
                     rows, groups, run_tiles, state_mask, batch); \
}

MIX_MAD1_BATCH_KERNEL(2)
MIX_MAD1_BATCH_KERNEL(3)
MIX_MAD1_BATCH_KERNEL(4)
MIX_MAD1_BATCH_KERNEL(5)
MIX_MAD1_BATCH_KERNEL(6)
#undef MIX_MAD1_BATCH_KERNEL

MIX_MAD1_KERNEL(2)
MIX_MAD1_KERNEL(3)
MIX_MAD1_KERNEL(4)
MIX_MAD1_KERNEL(5)
MIX_MAD1_KERNEL(6)
#undef MIX_MAD1_KERNEL

// Four consecutive groups share one aligned vector per lane. Keep the
// original per-lane FMA order, including for speculative verification.
template<unsigned M>
__device__ __forceinline__ void i8_g4(const float4* x, const uint4* codes, const uint16_t* scales,
                                       float* y, unsigned rows, unsigned groups, unsigned batch, unsigned row) {
    if (row >= rows) return;
    const unsigned first = M <= 2 ? 0 : blockIdx.y * M;
    float acc[M]{};
    for (unsigned g = 0; g < groups; g += 4) {
        const size_t index = size_t(row) * groups + g;
        const uint4 v = codes[index / 4 * wave + lane_id()];
        const unsigned words[] = {v.x, v.y, v.z, v.w};
        const ushort4 raw = reinterpret_cast<const ushort4*>(scales)[index / 4];
        const uint16_t scale[] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            const unsigned w = words[u];
            const float s = bf16(scale[u]);
            #pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                if (first + m >= batch) continue;
                const float4 a = x[(size_t(first + m) * groups + g + u) * wave + lane_id()];
                float z = fmaf(int8_t(w) * s, a.x, acc[m]);
                z = fmaf(int8_t(w >> 8) * s, a.y, z);
                z = fmaf(int8_t(w >> 16) * s, a.z, z);
                acc[m] = fmaf(int8_t(w >> 24) * s, a.w, z);
            }
        }
    }
    #pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        const float value = sum_wave(acc[m]);
        if (!lane_id() && first + m < batch) y[size_t(first + m) * rows + row] = value;
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g4(const float4* x, const uint4* codes, const uint16_t* scales,
               float* y, unsigned rows, unsigned groups, unsigned batch) {
    if (batch == 1) i8_g4<1>(x, codes, scales, y, rows, groups, 1, wave_index());
    else if (batch == 2 && groups == 4) i8_g4<2>(x, codes, scales, y, rows, 4, 2, wave_index());
    else if (batch == 2 && groups == 16) i8_g4<2>(x, codes, scales, y, rows, 16, 2, wave_index());
    else i8_g4<4>(x, codes, scales, y, rows, groups, batch, wave_index());
}

#include "mix_greedy.cuh"

// Shared down has exactly four groups and rows divisible by eight.
// Reuse the input across two rows per wave.
extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g4_down(const float4* x, const uint4* codes, const ushort4* scales,
                    float* y, unsigned rows, unsigned, unsigned) {
    const unsigned row = wave_index() * 2;
    const unsigned lane = lane_id();
    float acc[2]{};
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const uint4 v = codes[(row + i) * wave + lane];
        const ushort4 raw = scales[row + i];
        const unsigned w[] = {v.x, v.y, v.z, v.w};
        const uint16_t scale[] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            const float4 a = x[u * wave + lane];
            const float s = bf16(scale[u]);
            float z = fmaf(int8_t(w[u]) * s, a.x, acc[i]);
            z = fmaf(int8_t(w[u] >> 8) * s, a.y, z);
            z = fmaf(int8_t(w[u] >> 16) * s, a.z, z);
            acc[i] = fmaf(int8_t(w[u] >> 24) * s, a.w, z);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const float value = sum_wave(acc[i]);
        if (!lane && row < rows) y[row + i] = value;
    }
}

// A wave reuses each packed i8 word and scale for up to four activations.
template<unsigned BatchTile, bool Indexed = false>
__device__ __forceinline__ void i8_gemv(const float4* x_rot, const int8_t* codes,
                             const uint16_t* scales, float* y,
                             unsigned rows, unsigned groups, unsigned batch, unsigned tile,
                             const unsigned* pairs = nullptr, unsigned divisor = 1,
                             unsigned row_offset = 0) {
    const size_t row = wave_index() + row_offset;
    if (row >= rows)
        return;
    constexpr unsigned batch_tile = BatchTile;
    const unsigned first = tile * batch_tile;
    const auto stride = size_t(groups) * wave;
    const auto* x = x_rot + first * stride + lane_id();
    size_t inputs[batch_tile], outputs[batch_tile];
    if constexpr (Indexed) {
        #pragma unroll
        for (unsigned m = 0; m < batch_tile; ++m) {
            inputs[m] = size_t(pairs[m] / divisor) * stride;
            outputs[m] = size_t(pairs[m]) * rows + row;
        }
    }
    const auto* w = reinterpret_cast<const uint32_t*>(codes) + row * stride + lane_id();
    float accum[batch_tile]{};
    auto accumulate = [&](unsigned g) {
        const uint32_t packed = w[g * wave];
        const float scale = bf16(scales[row * groups + g]);
        const float wx = float(int8_t(packed)) * scale;
        const float wy = float(int8_t(packed >> 8)) * scale;
        const float wz = float(int8_t(packed >> 16)) * scale;
        const float ww = float(int8_t(packed >> 24)) * scale;
        #pragma unroll
        for (unsigned m = 0; m < batch_tile; ++m) {
            if (m < batch - first) {
                const float4 activation = x[(Indexed ? inputs[m] : m * stride) + g * wave];
                auto value = fmaf(wx, activation.x, accum[m]);
                value = fmaf(wy, activation.y, value);
                value = fmaf(wz, activation.z, value);
                accum[m] = fmaf(ww, activation.w, value);
            }
        }
    };
    if constexpr (BatchTile == 2) {
        // Issue independent groups together without splitting either FMA chain.
        #pragma unroll 4
        for (unsigned g = 0; g < groups; ++g) accumulate(g);
    } else {
        for (unsigned g = 0; g < groups; ++g) accumulate(g);
    }
    #pragma unroll
    for (unsigned m = 0; m < batch_tile; ++m) {
        if (m < batch - first) {
            const float result = sum_wave(accum[m]);
            if (lane_id() == 0) {
                if constexpr (Indexed) y[outputs[m]] = result;
                else y[size_t(first + m) * rows + row] = result;
            }
        }
    }
}

__device__ __forceinline__ void quantize_group(float4 v, int8_t* codes, float* scales, size_t group) {
    const unsigned lane = lane_id();
    float max_abs = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (unsigned offset = 16; offset; offset >>= 1)
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, offset, wave));
    const float scale = max_abs / 127.0f;
    if (lane == 0) scales[group] = scale;
    const auto quant = [scale](float e) {
        return scale > 0.0f && isfinite(scale)
            ? int8_t(fminf(127.0f, fmaxf(-127.0f, rintf(e / scale)))) : int8_t{0};
    };
    const int8_t packed[]{quant(v.x), quant(v.y), quant(v.z), quant(v.w)};
    __builtin_memcpy(codes + group * BLOCK_K + lane * sizeof(packed), packed, sizeof(packed));
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_prefill_quant(const float4* x, int8_t* codes, float* scales, uint64_t groups) {
    const auto group = wave_index();
    if (group < groups) quantize_group(x[group * wave + lane_id()], codes, scales, group);
}

// FWHT and quantization use the same 128 values in the same wave.
extern "C" __global__ __launch_bounds__(threads)
void mix_i8_fwht_quant(const float4* x, const float4* up, int8_t* codes, float* scales, uint64_t groups) {
    const auto group = wave_index();
    if (group >= groups) return;
    const auto i = group * wave + lane_id();
    float4 v = x[i];
    if (up) {
        const float4 u = up[i];
        auto act = [](float a, float b) { return (a / (1.0f + expf(-a))) * b; };
        v = {act(v.x, u.x), act(v.y, u.y), act(v.z, u.z), act(v.w, u.w)};
    }
    quantize_group(butterfly128(v), codes, scales, group);
}

// [group][K16][N16][lane][8 bytes]. Each wave can fetch a complete
// weight fragment directly. The packed path requires rows divisible by 64.
extern "C" __global__ __launch_bounds__(threads)
void mix_i8_pack(const int8_t* weights, int8_t* packed, unsigned rows, unsigned groups) {
    __shared__ uint4 tile[16][9];
    const unsigned t = threadIdx.x, g = blockIdx.y, n = blockIdx.x * 16;
    tile[t / 8][t % 8] = reinterpret_cast<const uint4*>(weights)[((n + t / 8) * groups + g) * 8 + t % 8];
    __syncthreads();
    #pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
        const unsigned i = t + h * threads;
        const unsigned offset = ((g * 8 + i / wave) * rows + n) * 2 + i % wave;
        reinterpret_cast<uint2*>(packed)[offset] = reinterpret_cast<uint2*>(&tile[i % 16][i / wave])[i / 16 % 2];
    }
}

template<bool Packed>
__device__ __forceinline__ void i8_prefill_wmma(const int8_t* activations, const float* activation_scales,
                         const int8_t* weights, const uint16_t* weight_scales,
                         float* out, unsigned rows, unsigned groups, unsigned batch) {
    using PackedI8 = int __attribute__((ext_vector_type(2)));
    using AccI32 = int __attribute__((ext_vector_type(8)));
    static_assert(BLOCK_K % 16 == 0 && BLOCK_K * 128 * 128 <= INT32_MAX);
    // Four waves cover 64x64. Coalesced 16-byte loads feed both
    // consumers of each panel. The XOR swizzle distributes K across LDS.
    // Alternate LDS buffers for unpacked weights. Packed weights stream
    // directly to registers and only need one activation panel.
    constexpr unsigned buffers = Packed ? 1 : 2;
    __shared__ uint4 panels[buffers][Packed ? 1 : 2][64][8];
    const unsigned tile_n = blockIdx.x * 64;
    const unsigned tile_m = blockIdx.y * 64;
    const unsigned lane = lane_id(), half = lane / 16;
    const unsigned n = (threadIdx.x / 32 % 2) * 32;
    const unsigned m = (threadIdx.x / 64) * 32;
    const unsigned col = tile_n + n + (lane & 15);
    const unsigned token = tile_m + m + (lane & 15);
    const unsigned c = threadIdx.x % 8;
    float accum[2][2][8]{};
    auto stage = [&](unsigned g) {
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            const unsigned i = threadIdx.x / 8 + r * 16;
            const size_t ag = size_t(min(tile_m + i, batch - 1)) * groups + g;
            panels[g % buffers][0][i][c ^ (i & 7)] = reinterpret_cast<const uint4*>(activations)[ag * 8 + c];
            if constexpr (!Packed) {
                const size_t bg = size_t(min(tile_n + i, rows - 1)) * groups + g;
                panels[g % buffers][1][i][c ^ (i & 7)] = reinterpret_cast<const uint4*>(weights)[bg * 8 + c];
            }
        }
    };
    if (!Packed && groups) stage(0);
    for (unsigned g = 0; g < groups; ++g) {
        if constexpr (Packed) stage(g);
        __syncthreads();
        if (!Packed && g + 1 < groups) stage(g + 1);
        AccI32 partial[2][2]{};
        #pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            PackedI8 av[2], bv[2];
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned r = (lane & 15) + i * 16;
                const unsigned j = k ^ (lane & 7);
                __builtin_memcpy(&av[i], reinterpret_cast<const char*>(&panels[g % buffers][0][m + r][j]) + half * 8, 8);
                if constexpr (Packed) {
                    const unsigned panel = (g * 8 + k) * (rows / 16) + (tile_n + n) / 16 + i;
                    __builtin_memcpy(&bv[i], weights + (panel * wave + lane) * 8, 8);
                } else {
                    __builtin_memcpy(&bv[i], reinterpret_cast<const char*>(&panels[g % buffers][1][n + r][j]) + half * 8, 8);
                }
            }
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i)
                #pragma unroll
                for (unsigned j = 0; j < 2; ++j)
                    partial[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, av[i], true, bv[j], partial[i][j], false);
        }
        if constexpr (Packed) __syncthreads();
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const float scale = activation_scales[size_t(min(token + i * 16, batch - 1)) * groups + g];
            #pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const float ws = bf16(weight_scales[size_t(min(col + j * 16, rows - 1)) * groups + g]);
                #pragma unroll
                for (unsigned r = 0; r < 8; ++r) {
                    const float xs = __shfl(scale, half * 8 + r, wave);
                    accum[i][j][r] = fmaf(float(partial[i][j][r]), xs * ws, accum[i][j][r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i)
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j)
            #pragma unroll
            for (unsigned r = 0; r < 8; ++r) {
                const unsigned row = tile_m + m + i * 16 + half * 8 + r;
                if (row < batch && col + j * 16 < rows)
                    out[size_t(row) * rows + col + j * 16] = accum[i][j][r];
            }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_prefill_wmma(const int8_t* activations, const float* activation_scales,
                         const int8_t* weights, const uint16_t* weight_scales,
                         float* out, unsigned rows, unsigned groups, unsigned batch) {
    i8_prefill_wmma<false>(activations, activation_scales, weights, weight_scales, out, rows, groups, batch);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_prefill_wmma_packed(const int8_t* activations, const float* activation_scales,
                         const int8_t* weights, const uint16_t* weight_scales,
                         float* out, unsigned rows, unsigned groups, unsigned batch) {
    i8_prefill_wmma<true>(activations, activation_scales, weights, weight_scales, out, rows, groups, batch);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32(const float4* x, const int8_t* codes, const uint16_t* scales,
                             float* y, unsigned rows, unsigned groups, unsigned batch) {
    i8_gemv<4>(x, codes, scales, y, rows, groups, batch, blockIdx.y);
}


extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_t2(const float4* x, const int8_t* codes, const uint16_t* scales,
                                float* y, unsigned rows, unsigned groups, unsigned batch) {
    if (batch == 2) i8_gemv<2>(x, codes, scales, y, rows, groups, 2, 0);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_t8(const float4* x, const int8_t* codes, const uint16_t* scales,
                                float* y, unsigned rows, unsigned groups, unsigned batch) {
    i8_gemv<8>(x, codes, scales, y, rows, groups, batch, blockIdx.y);
}
// Keep the original lane's four FMAs and reduction tree. Each wave now
// reuses a token vector across R rows and a decoded weight across 8 tokens.
template<unsigned R, bool Indexed = false, bool G4 = false>
__device__ __forceinline__ void i8_tile(const float4* __restrict__ x,
        const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
        float* __restrict__ y, unsigned rows, unsigned groups, unsigned batch,
        const unsigned* pairs = nullptr, unsigned divisor = 1) {
    constexpr unsigned M = 8;
    const unsigned row = wave_index() * R;
    const unsigned first = Indexed ? 0 : blockIdx.y * M;
    const unsigned stride = groups * wave;
    unsigned indices[M];
    #pragma unroll
    for (unsigned m = 0; m < M; ++m)
        indices[m] = Indexed ? pairs[m] / divisor : min(first + m, batch - 1);
    float acc[R][M]{};
    constexpr unsigned step = G4 ? 4 : 1;
    for (unsigned base = 0; base < groups; base += step) {
        using Words = unsigned __attribute__((ext_vector_type(4)));
        Words packed[R];
        if constexpr (G4) {
            #pragma unroll
            for (unsigned r = 0; r < R; ++r)
                packed[r] = reinterpret_cast<const Words*>(codes)[((row + r) * groups + base) / 4 * wave + lane_id()];
        }
        #pragma unroll
        for (unsigned j = 0; j < step; ++j) {
            const unsigned g = base + j;
            float4 a[M];
            #pragma unroll
            for (unsigned m = 0; m < M; ++m)
                a[m] = x[size_t(indices[m]) * stride + g * wave + lane_id()];
            #pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                const size_t group = size_t(row + r) * groups + g;
                const unsigned w = G4 ? packed[r][j] : reinterpret_cast<const unsigned*>(codes)[group * wave + lane_id()];
                const float s = bf16(scales[group]);
                const float u = int8_t(w) * s, v = int8_t(w >> 8) * s;
                const float p = int8_t(w >> 16) * s, q = int8_t(w >> 24) * s;
                #pragma unroll
                for (unsigned m = 0; m < M; ++m) {
                    float z = fmaf(u, a[m].x, acc[r][m]);
                    z = fmaf(v, a[m].y, z);
                    z = fmaf(p, a[m].z, z);
                    acc[r][m] = fmaf(q, a[m].w, z);
                }
            }
        }
    }
    const float result = uka::kernels::reduce_4x8_tile(acc);
    const unsigned m = lane_id() / R;
    if (first + m < batch) {
        const unsigned dest = Indexed ? pairs[m] : first + m;
        y[size_t(dest) * rows + row + lane_id() % R] = result;
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_tile4(const float4* x, const int8_t* codes, const uint16_t* scales,
                  float* y, unsigned rows, unsigned groups, unsigned batch) {
    i8_tile<4>(x, codes, scales, y, rows, groups, batch);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_tile4_g4(const float4* x, const int8_t* codes, const uint16_t* scales,
                     float* y, unsigned rows, unsigned groups, unsigned batch) {
    i8_tile<4, false, true>(x, codes, scales, y, rows, groups, batch);
}

// M=1 keeps the same per-lane group order and wave reduction as the batch
// kernel, but issues four independent weight groups before the FMA chain.
template<bool UseLds>
__device__ __forceinline__ void i8_gemv_m1u4(
    const float4* __restrict__ x_rot, const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales, float* __restrict__ y,
    unsigned rows, unsigned groups) {
    extern __shared__ float4 x_shared[];
    if constexpr (UseLds) {
        const unsigned vectors = groups * wave;
        for (unsigned i = threadIdx.x; i < vectors; i += threads)
            x_shared[i] = x_rot[i];
        __syncthreads();
    }
    const size_t row = wave_index();
    if (row >= rows)
        return;
    const auto stride = size_t(groups) * wave;
    const auto* x = x_rot + lane_id();
    const auto* w = reinterpret_cast<const uint32_t*>(codes) + row * stride + lane_id();
    float accum = 0.0f;
    unsigned g = 0;
    for (; g + 3 < groups; g += 4) {
        uint32_t packed[4];
        uint16_t raw_scale[4];
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            packed[u] = w[(g + u) * wave];
            raw_scale[u] = scales[row * groups + g + u];
        }
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            const float4 activation = UseLds ? x_shared[(g + u) * wave + lane_id()]
                                             : x[(g + u) * wave];
            const float scale = bf16(raw_scale[u]);
            const float wx = float(int8_t(packed[u])) * scale;
            const float wy = float(int8_t(packed[u] >> 8)) * scale;
            const float wz = float(int8_t(packed[u] >> 16)) * scale;
            const float ww = float(int8_t(packed[u] >> 24)) * scale;
            auto value = fmaf(wx, activation.x, accum);
            value = fmaf(wy, activation.y, value);
            value = fmaf(wz, activation.z, value);
            accum = fmaf(ww, activation.w, value);
        }
    }
    for (; g < groups; ++g) {
        const uint32_t packed = w[g * wave];
        const float4 activation = UseLds ? x_shared[g * wave + lane_id()] : x[g * wave];
        const float scale = bf16(scales[row * groups + g]);
        const float wx = float(int8_t(packed)) * scale;
        const float wy = float(int8_t(packed >> 8)) * scale;
        const float wz = float(int8_t(packed >> 16)) * scale;
        const float ww = float(int8_t(packed >> 24)) * scale;
        auto value = fmaf(wx, activation.x, accum);
        value = fmaf(wy, activation.y, value);
        value = fmaf(wz, activation.z, value);
        accum = fmaf(ww, activation.w, value);
    }
    const float result = sum_wave(accum);
    if (lane_id() == 0)
        y[row] = result;
}

// Two adjacent rows per wave reuse each activation vector while preserving
// every row's original serial FMA order.
__device__ __forceinline__ void i8_gemv_m1_r2u4(
    const float4* __restrict__ x_rot, const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales, float* __restrict__ y,
    unsigned rows, unsigned groups) {
    const size_t first_row = wave_index() * 2;
    if (first_row >= rows)
        return;
    const auto stride = size_t(groups) * wave;
    const auto* x = x_rot + lane_id();
    float accum[2]{};
    unsigned g = 0;
    for (; g + 3 < groups; g += 4) {
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            const float4 activation = x[(g + u) * wave];
            uint32_t packed[2];
            uint16_t raw_scale[2];
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                const size_t row = first_row + r;
                if (row < rows) {
                    packed[r] = reinterpret_cast<const uint32_t*>(codes)[row * stride + (g + u) * wave + lane_id()];
                    raw_scale[r] = scales[row * groups + g + u];
                }
            }
            #pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                const size_t row = first_row + r;
                if (row < rows) {
                    const float scale = bf16(raw_scale[r]);
                    const float wx = float(int8_t(packed[r])) * scale;
                    const float wy = float(int8_t(packed[r] >> 8)) * scale;
                    const float wz = float(int8_t(packed[r] >> 16)) * scale;
                    const float ww = float(int8_t(packed[r] >> 24)) * scale;
                    auto value = fmaf(wx, activation.x, accum[r]);
                    value = fmaf(wy, activation.y, value);
                    value = fmaf(wz, activation.z, value);
                    accum[r] = fmaf(ww, activation.w, value);
                }
            }
        }
    }
    for (; g < groups; ++g) {
        const float4 activation = x[g * wave];
        #pragma unroll
        for (unsigned r = 0; r < 2; ++r) {
            const size_t row = first_row + r;
            if (row < rows) {
                const uint32_t packed = reinterpret_cast<const uint32_t*>(codes)[row * stride + g * wave + lane_id()];
                const float scale = bf16(scales[row * groups + g]);
                const float wx = float(int8_t(packed)) * scale;
                const float wy = float(int8_t(packed >> 8)) * scale;
                const float wz = float(int8_t(packed >> 16)) * scale;
                const float ww = float(int8_t(packed >> 24)) * scale;
                auto value = fmaf(wx, activation.x, accum[r]);
                value = fmaf(wy, activation.y, value);
                value = fmaf(wz, activation.z, value);
                accum[r] = fmaf(ww, activation.w, value);
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
        const size_t row = first_row + r;
        if (row < rows) {
            const float result = sum_wave(accum[r]);
            if (lane_id() == 0)
                y[row] = result;
        }
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_m1u4(const float4* x, const int8_t* codes, const uint16_t* scales,
                                  float* y, unsigned rows, unsigned groups, unsigned batch) {
    if (batch)
        i8_gemv_m1u4<false>(x, codes, scales, y, rows, groups);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_m1u4_lds(const float4* x, const int8_t* codes, const uint16_t* scales,
                                      float* y, unsigned rows, unsigned groups, unsigned batch) {
    if (batch)
        i8_gemv_m1u4<true>(x, codes, scales, y, rows, groups);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_m1r2u4(const float4* x, const int8_t* codes, const uint16_t* scales,
                                     float* y, unsigned rows, unsigned groups, unsigned batch) {
    if (batch)
        i8_gemv_m1_r2u4(x, codes, scales, y, rows, groups);
}

// Reuse activations and issue independent groups before the per-row FMA
// chains. Each lane still processes the same four columns of every group.
template<unsigned Rows, unsigned Groups, unsigned Step>
__device__ __forceinline__ void i8_rows(const float4* x, const uint8_t* codes,
                                         const uint16_t* scales, float* out) {
    static_assert(Groups % Step == 0);
    const unsigned start = wave_index() * Rows;
    const auto* w = reinterpret_cast<const uint32_t*>(codes) + start * Groups * wave + lane_id();
    float acc[Rows]{};
    #pragma unroll 1
    for (unsigned g = 0; g < Groups; g += Step) {
        uint32_t words[Step][Rows];
        float4 act[Step];
        uint16_t scale[Rows][Step];
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            __builtin_memcpy(scale[r], scales + (start + r) * Groups + g, 2 * Step);
        #pragma unroll
        for (unsigned u = 0; u < Step; ++u) {
            #pragma unroll
            for (unsigned r = 0; r < Rows; ++r)
                words[u][r] = w[(r * Groups + g + u) * wave];
            act[u] = x[(g + u) * wave + lane_id()];
        }
        #pragma unroll
        for (unsigned u = 0; u < Step; ++u) {
            #pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const float s = bf16(scale[r][u]);
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c)
                    acc[r] = fmaf(int8_t(words[u][r] >> (c * 8)) * s, act[u][c], acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        const float result = sum_wave(acc[r]);
        if (!lane_id()) out[start + r] = result;
    }
}


// Specialize the common unpermuted dense layout used with i8 WMMA prefill.
extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_m1r2u4_dense(const float4* x, const int8_t* codes, const uint16_t* scales,
                                     float* y, unsigned rows, unsigned groups, unsigned batch) {
    if (batch) {
        if (groups == 32 && rows == 2048)
            i8_rows<2, 32, 8>(x, reinterpret_cast<const uint8_t*>(codes), scales, y);
        else if (groups == 4 && rows == 2048)
            i8_gemv_m1_r2u4(x, codes, scales, y, 2048, 4);
        else
            i8_gemv_m1_r2u4(x, codes, scales, y, rows, groups);
    }
}


// Concatenated independent M=1 rows sharing one rotated input.  Row ownership
// does not affect arithmetic: every selected row uses the same lane-strided
// group order, serial FMA chain, and wave reduction as mix_i8_g128_gemv_wave32.
template<bool G4>
__device__ __forceinline__
void i8_multi(const float4* x, I8MultiProjection projections,
                                     unsigned groups, unsigned batch) {
    if (!batch)
        return;
    const size_t global_row = wave_index();
    unsigned segment = 0;
    unsigned row = unsigned(global_row);
    if (projections.count > 0 && row >= projections.rows[0]) {
        row -= projections.rows[0];
        segment = 1;
        if (projections.count > 1 && row >= projections.rows[1]) {
            row -= projections.rows[1];
            segment = 2;
        }
    }
    if (segment >= projections.count || row >= projections.rows[segment])
        return;
    if constexpr (G4) {
        i8_g4<1>(x, reinterpret_cast<const uint4*>(projections.codes[segment]), projections.scales[segment],
                 projections.y[segment], projections.rows[segment], groups, 1, row);
        return;
    }
    const auto stride = size_t(groups) * wave;
    const auto* activation_base = x + lane_id();
    const auto* w = reinterpret_cast<const uint32_t*>(projections.codes[segment]) + size_t(row) * stride + lane_id();
    const uint16_t* scales = projections.scales[segment] + size_t(row) * groups;
    float accum = 0.0f;
    unsigned g = 0;
    for (; g + 3 < groups; g += 4) {
        uint32_t packed[4];
        uint16_t raw_scale[4];
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            packed[u] = w[(g + u) * wave];
            raw_scale[u] = scales[g + u];
        }
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            const float4 activation = activation_base[(g + u) * wave];
            const float scale = bf16(raw_scale[u]);
            const float wx = float(int8_t(packed[u])) * scale;
            const float wy = float(int8_t(packed[u] >> 8)) * scale;
            const float wz = float(int8_t(packed[u] >> 16)) * scale;
            const float ww = float(int8_t(packed[u] >> 24)) * scale;
            auto value = fmaf(wx, activation.x, accum);
            value = fmaf(wy, activation.y, value);
            value = fmaf(wz, activation.z, value);
            accum = fmaf(ww, activation.w, value);
        }
    }
    for (; g < groups; ++g) {
        const uint32_t packed = w[g * wave];
        const float4 activation = activation_base[g * wave];
        const float scale = bf16(scales[g]);
        const float wx = float(int8_t(packed)) * scale;
        const float wy = float(int8_t(packed >> 8)) * scale;
        const float wz = float(int8_t(packed >> 16)) * scale;
        const float ww = float(int8_t(packed >> 24)) * scale;
        auto value = fmaf(wx, activation.x, accum);
        value = fmaf(wy, activation.y, value);
        value = fmaf(wz, activation.z, value);
        accum = fmaf(ww, activation.w, value);
    }
    const float result = sum_wave(accum);
    if (lane_id() == 0)
        projections.y[segment][row] = result;
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_m1multi(const float4* x, I8MultiProjection projections,
                                     unsigned groups, unsigned batch) {
    i8_multi<false>(x, projections, groups, batch);
}

// Specialize the common unpermuted dense layout used with i8 WMMA prefill.
extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g128_gemv_wave32_m1multi_dense(const float4* x, I8MultiProjection projections,
                                     unsigned groups, unsigned batch) {
    if (groups == 16)
        i8_multi<false>(x, projections, 16, batch);
    else
        i8_multi<false>(x, projections, groups, batch);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_i8_g4_multi(const float4* x, I8MultiProjection projections, unsigned groups, unsigned batch) {
    i8_multi<true>(x, projections, groups, batch);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_embed(const uint8_t* codes, const uint16_t* scales, const int32_t* ids,
               int32_t token, float* out, unsigned hidden, unsigned hc) {
    const unsigned col = blockIdx.x * threads + threadIdx.x;
    if (col >= hidden) return;
    const size_t row = ids ? ids[blockIdx.y] : token;
    const float value = float(int8_t(codes[row * hidden + col])) *
                        bf16(scales[(row * hidden + col) / 128]);
    for (unsigned c = 0; c < hc; ++c)
        out[(size_t(blockIdx.y) * hc + c) * hidden + col] = value;
}

template<unsigned Bits>
__device__ __forceinline__ void routed_mad1(const Matrix& m, const float* x, float* y,
                                             unsigned rows, unsigned groups) {
    // The input/output were already shifted to this routed pair.  Use the
    // tiled four-wave implementation with token slot zero: it stages every
    // packed tile once while giving each wave four independent rows.  Every
    // row keeps the single-token kernel's serial group and FMA order.
    mad1_batch_impl<Bits>(x, m.codes, m.row_scale, m.group_scale, m.col_scale, y,
                          rows, groups, m.run_tiles, m.state_mask, 1, 0);
}

// Each 6-bit column occupies three dwords. Four adjacent 12-bit
// states need the same 30 bits (four codes and their predecessor).
// Only the first wave crosses the seam into the previous tile.
__device__ __forceinline__ void read_mad6(const Matrix& m, unsigned groups, unsigned g,
                                          unsigned tile, unsigned w, uint32_t (&span)[4],
                                          unsigned lane = lane_id()) {
    constexpr unsigned unit_words = tile_rows * BLOCK_K * 6 / 32;
    const auto* data = reinterpret_cast<const uint32_t*>(m.codes);
    const unsigned start = 72 - 24 * w, word = start / 32;
    const auto* cur = data + size_t(tile) * groups * unit_words + 4 * lane;
    const auto* prev = w ? cur : data + previous_tile(tile, m.run_tiles) * groups * unit_words + 4 * lane;
    #pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        auto addr = [&](unsigned k) {
            const unsigned j = c * 3 + k;
            return (j / 4) * (wave * 4) + j % 4 + g * unit_words;
        };
        const unsigned a = cur[addr(word)], b = prev[addr(w ? word + 1 : 0)];
        span[c] = __builtin_amdgcn_alignbit(b, a, start % 32);
    }
}

// Single-token routed pairs need only four rows per wave. Keep each
// 30-bit window in registers and preserve the exact lane-local FMA order.
__device__ __forceinline__ void routed_six(const Matrix& m, const float* x, float* y, unsigned rows,
                                           unsigned groups) {
    const unsigned w = __builtin_amdgcn_readfirstlane(threadIdx.x / wave);
    const unsigned tile = blockIdx.x;
    if (tile * tile_rows >= rows) return;
    float4 scale;
    __builtin_memcpy(&scale, m.row_scale + tile * tile_rows + 4 * w, sizeof(scale));
    float acc[4]{};
    for (unsigned g = 0; g < groups; ++g) {
        const auto act = reinterpret_cast<const float4*>(x)[g * wave + lane_id()];
        uint32_t span[4];
        read_mad6(m, groups, g, tile, w, span);
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                const unsigned state = (span[c] >> ((3 - r) * 6)) & 4095;
                acc[r] = fmaf(mad1_value(state, scale[r]), act[c], acc[r]);
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        const float result = sum_wave(acc[r]);
        if (lane_id() == 0) y[tile * tile_rows + 4 * w + r] = result;
    }
}

// One grid row per routed pair. The selected descriptor is uniform within a
// workgroup, so the MAD1 specialization never diverges within a wave.
extern "C" __global__ __launch_bounds__(threads)
void mix_routed_project(const Expert* experts, const int32_t* ids, const float* x,
                        float* y, unsigned rows, unsigned groups, unsigned top_k,
                        unsigned expert_count, bool down) {
    const unsigned pair = blockIdx.y;
    const unsigned eid = ids[pair];
    const unsigned cols = groups * 128;
    if (eid >= expert_count) {
        for (unsigned row = blockIdx.x * 16 + threadIdx.x; row < rows && row < (blockIdx.x + 1) * 16; ++row)
            y[size_t(pair) * rows + row] = __uint_as_float(0x7FC00000u);
        return;
    }
    const Matrix& m = down ? experts[eid].down : experts[eid].gate_up;
    x += size_t(down ? pair : pair / top_k) * cols;
    y += size_t(pair) * rows;
    // Two i8 rows per wave halve the grid for mixed i8/MAD1 routing.
    if (m.bits == 8 && rows % tile_rows == 0 && (groups == 4 || groups == 16)) {
        if (blockIdx.x >= rows / 8) return;
        const auto* input = reinterpret_cast<const float4*>(x);
        if (groups == 4) return i8_rows<2, 4, 4>(input, m.codes, m.group_scale, y);
        return i8_rows<2, 16, 4>(input, m.codes, m.group_scale, y);
    }
    if (m.bits == 6 && m.row_scale && !m.col_scale && m.state_mask == 4095 && rows % tile_rows == 0)
        return routed_six(m, x, y, rows, groups);
    switch (m.bits) {
    case 2: routed_mad1<2>(m, x, y, rows, groups); break;
    case 3: routed_mad1<3>(m, x, y, rows, groups); break;
    case 4: routed_mad1<4>(m, x, y, rows, groups); break;
    case 5: routed_mad1<5>(m, x, y, rows, groups); break;
    case 6: routed_mad1<6>(m, x, y, rows, groups); break;
    case 8: i8_gemv<1>(reinterpret_cast<const float4*>(x), reinterpret_cast<const int8_t*>(m.codes),
                       m.group_scale, y, rows, groups, 1, 0); break;
    }
}

// Count, reserve contiguous tiles per expert, then scatter original pair
// IDs. Slot order is immaterial: the final weighted sum still reads top-k
// pairs in router order. The last bucket handles invalid expert IDs.
template<class Group>
__device__ __forceinline__ void group_routes(const int32_t* ids, unsigned pairs, unsigned expert_count,
                                              Group* groups, unsigned* group_count, unsigned width) {
    extern __shared__ unsigned counts[];
    unsigned* bases = counts + expert_count + 1;
    __shared__ unsigned total;
    if (threadIdx.x == 0) total = 0;
    for (unsigned e = threadIdx.x; e <= expert_count; e += threads) counts[e] = 0;
    __syncthreads();
    for (unsigned p = threadIdx.x; p < pairs; p += threads)
        atomicAdd(&counts[min(unsigned(ids[p]), expert_count)], 1u);
    __syncthreads();
    for (unsigned e = threadIdx.x; e <= expert_count; e += threads) {
        const unsigned n = counts[e];
        if (!n) continue;
        const unsigned base = atomicAdd(&total, (n + width - 1) / width);
        bases[e] = base;
        counts[e] = 0;
        for (unsigned off = 0; off < n; off += width) {
            auto& group = groups[base + off / width];
            group.expert = e;
            group.count = min(width, n - off);
            for (unsigned j = group.count; j < width; ++j) group.pairs[j] = 0;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *group_count = total;
    for (unsigned p = threadIdx.x; p < pairs; p += threads) {
        const unsigned e = min(unsigned(ids[p]), expert_count);
        const unsigned slot = atomicAdd(&counts[e], 1u);
        groups[bases[e] + slot / width].pairs[slot % width] = p;
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_prefill_group_routes(const int32_t* ids, unsigned pairs, unsigned expert_count,
                              RoutedGroup* groups, unsigned* group_count, unsigned width) {
    group_routes(ids, pairs, expert_count, groups, group_count, width);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_prefill_wmma_routes(const int32_t* ids, unsigned pairs, unsigned expert_count,
                             WmmaGroup* groups, unsigned* group_count, unsigned width) {
    group_routes(ids, pairs, expert_count, groups, group_count, width);
}

template<unsigned Bits>
__device__ __forceinline__ void grouped_mad1(const Matrix& m, const float* x, float* y,
                                              unsigned rows, unsigned groups,
                                              const RoutedGroup& route, unsigned divisor) {
    mad1_batch_impl<Bits, true>(x, m.codes, m.row_scale, m.group_scale, m.col_scale, y,
                               rows, groups, m.run_tiles, m.state_mask, route.count, 0, route.pairs, divisor);
}

using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));

// HC down uses only 32 blocks with the general 64x128 GEMM. Pack one
// WMMA fragment per wave so smaller 32x16 tiles can read both operands
// directly. The FP32 -> FP16 conversion and K order match GEMM v5.
extern "C" __global__ __launch_bounds__(threads)
void mix_hc_pack(const Float8* in, Half8* out, unsigned rows, unsigned cols) {
    __shared__ Half8 tile[16][9];
    const unsigned t = threadIdx.x, n = blockIdx.x * 16;
    const unsigned offset = (n + t / 8) * (cols / 8) + blockIdx.y * 8 + t % 8;
    tile[t / 8][t % 8] = __builtin_convertvector(in[offset], Half8);
    __syncthreads();
    const unsigned k = blockIdx.y * 4 + t / wave;
    out[(k * rows + n) * 2 + lane_id()] = tile[t % 16][t / 16 % 2 + t / wave * 2];
}

extern "C" __global__ __launch_bounds__(threads)
void mix_hc_down(const Half8* weights, const Half8* x, float* y) {
    const unsigned m = (blockIdx.y * waves_per_block + threadIdx.x / wave) * 32;
    const unsigned n = blockIdx.x * 16, lane = lane_id();
    Float8 sum[2]{};
    #pragma unroll 4
    for (unsigned k = 0; k < 8192 / 16; ++k) {
        const Half8 b = weights[(k * 256 + n) * 2 + lane];
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const Half8 a = x[(k * 1024 + m + i * 16) * 2 + lane];
            sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sum[i]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i)
        #pragma unroll
        for (unsigned r = 0; r < 8; ++r)
            y[(m + i * 16 + lane / 16 * 8 + r) * 256 + n + lane % 16] = sum[i][r];
}

// The 16 K steps in HC up consume the down epilogue directly. Swap
// WMMA operands in down so each lane owns eight consecutive features
// of one token, already in the fragment layout needed by up.
extern "C" __global__ __launch_bounds__(threads)
void mix_hc_down_silu(const Half8* weights, const Half8* x, Half8* lo) {
    const unsigned m = (blockIdx.y * waves_per_block + threadIdx.x / wave) * 32;
    const unsigned n = blockIdx.x * 16, lane = lane_id();
    Float8 sum[2]{};
    #pragma unroll 4
    for (unsigned k = 0; k < 8192 / 16; ++k) {
        const Half8 b = weights[(k * 256 + n) * 2 + lane];
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const Half8 a = x[(k * 1024 + m + i * 16) * 2 + lane];
            sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b, a, sum[i]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        #pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
            const float v = sum[i][r] * 0.25f;
            sum[i][r] = v / (1.0f + expf(-v));
        }
        lo[(blockIdx.x * 1024 + m + i * 16) * 2 + lane] = __builtin_convertvector(sum[i], Half8);
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_hc_up(const Half8* weights, const Half8* lo, const float* xn, float* mixed) {
    const unsigned m = (blockIdx.y * waves_per_block + threadIdx.x / wave) * 32;
    const unsigned n = blockIdx.x * 16, lane = lane_id();
    Float8 sum[2][4]{};
    #pragma unroll 4
    for (unsigned k = 0; k < 16; ++k) {
        const Half8 a0 = lo[(k * 1024 + m) * 2 + lane];
        const Half8 a1 = lo[(k * 1024 + m + 16) * 2 + lane];
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const Half8 b = weights[(k * 8192 + c * 2048 + n) * 2 + lane];
            sum[0][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, sum[0][c]);
            sum[1][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, sum[1][c]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        #pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
            const unsigned row = m + i * 16 + lane / 16 * 8 + r;
            const unsigned col = n + lane % 16;
            float v = 0;
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c)
                v = fmaf(xn[row * 8192 + c * 2048 + col], 1.0f / (1.0f + expf(-sum[i][c][r])), v);
            mixed[row * 2048 + col] = v * 0.25f;
        }
    }
}

template<unsigned Bits, unsigned R>
__device__ __forceinline__ void stage_mad1_row(const Matrix& m, const IqrLane<Bits>& current,
                                               const uint8_t* previous, unsigned row, unsigned groups,
                                               unsigned g, _Float16* dst) {
    const float scale = m.row_scale
        ? m.row_scale[row + R] * (m.col_scale ? m.col_scale[g] : 1.0f)
        : bf16(m.group_scale[(row + R) * groups + g]);
    dst[0] = mad1_weight<Bits, R, 0>(current, previous, m.state_mask, scale);
    dst[1] = mad1_weight<Bits, R, 1>(current, previous, m.state_mask, scale);
    dst[2] = mad1_weight<Bits, R, 2>(current, previous, m.state_mask, scale);
    dst[3] = mad1_weight<Bits, R, 3>(current, previous, m.state_mask, scale);
}

template <unsigned Width = BLOCK_K>
__device__ __forceinline__ void stage_mad6(const Matrix& m, unsigned groups, unsigned g,
                                          unsigned tile, unsigned w, _Float16* weights,
                                          unsigned first_lane = 0) {
    constexpr unsigned pitch = Width == BLOCK_K ? BLOCK_K + 8 : Width;
    const unsigned lane = lane_id() % (Width / 4);
    float4 scale;
    __builtin_memcpy(&scale, m.row_scale + tile * tile_rows + 4 * w, sizeof(scale));
    uint32_t span[4];
    read_mad6(m, groups, g, tile, w, span, first_lane + lane);
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        Half4 v;
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned state = (span[c] >> ((3 - r) * 6)) & 4095;
            v[c] = mad1_value(state, scale[r]);
        }
        __builtin_memcpy(weights + (w * 4 + r) * pitch + lane * 4, &v, sizeof(v));
    }
}

// Small expert buckets leave most of the block waiting at each barrier.
// Give each wave a separate output tile and reuse it across up to three
// 16-pair panels. Keep both the WMMA K order and the original pair slots.
template <unsigned Panels, bool Mad6>
__device__ __forceinline__ void wave_wmma(const Matrix& m, const _Float16* x, float* y, unsigned rows,
                                          unsigned groups, const WmmaGroup& route, unsigned divisor,
                                          _Float16* stage) {
    constexpr unsigned slice = 32;
    static_assert(waves_per_block * slice == BLOCK_K);
    const unsigned w = __builtin_amdgcn_readfirstlane(threadIdx.x / wave);
    const unsigned tile = blockIdx.x * waves_per_block + w;
    if (tile >= rows / tile_rows) return;
    const unsigned lane = lane_id(), col = lane & 15, half = (lane >> 4) * 8;
    const unsigned row = tile * tile_rows + col;
    const size_t stride = size_t(groups) * BLOCK_K;
    const _Float16* a[Panels];
    Float8 sum[Panels]{};
    #pragma unroll
    for (unsigned p = 0; p < Panels; ++p) {
        const unsigned pair = route.pairs[col + p * 16];
        const unsigned tok = divisor == 8 ? pair / 8 : (divisor == 1 ? pair : pair / divisor);
        a[p] = x + tok * stride + half;
    }
    auto accumulate = [&](Half8 bv, unsigned k) {
        #pragma unroll
        for (unsigned p = 0; p < Panels; ++p) {
            Half8 av;
            __builtin_memcpy(&av, a[p] + k, sizeof(av));
            sum[p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, sum[p]);
        }
    };
    if constexpr (Mad6) {
        // Eight lanes per four rows. The 16x32 transpose stays in this
        // wave's part of LDS, so neither fence waits for another tile.
        auto* weights = stage + w * tile_rows * slice;
        #pragma unroll 1
        for (unsigned g = 0; g < groups * 4; ++g) {
            stage_mad6<slice>(m, groups, g / 4, tile, lane / 8, weights, (g % 4) * 8);
            __syncwarp();
            #pragma unroll
            for (unsigned k = 0; k < slice; k += 16) {
                Half8 bv;
                __builtin_memcpy(&bv, weights + col * slice + half + k, sizeof(bv));
                accumulate(bv, g * slice + k);
            }
            __syncwarp();
        }
    } else {
        const auto* q = reinterpret_cast<const int8_t*>(m.codes) + row * stride + half;
        for (unsigned g = 0; g < groups; ++g) {
            const float scale = bf16(m.group_scale[size_t(row) * groups + g]);
            #pragma unroll 2
            for (unsigned k = 0; k < BLOCK_K; k += 16) {
                int8_t values[8];
                __builtin_memcpy(values, q + g * BLOCK_K + k, sizeof(values));
                Half8 bv;
                #pragma unroll
                for (unsigned j = 0; j < 8; ++j) bv[j] = float(values[j]) * scale;
                accumulate(bv, g * BLOCK_K + k);
            }
        }
    }
    #pragma unroll
    for (unsigned p = 0; p < Panels; ++p) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned i = p * 16 + half + j;
            if (i < route.count) y[size_t(route.pairs[i]) * rows + row] = sum[p][j];
        }
    }
}

// Four waves decode four rows each into one 16x128 LDS tile. Every
// active wave then consumes the whole tile for up to two 16-pair panels.
template <unsigned Bits, bool FourStates = false, unsigned... R>
__device__ __forceinline__ void grouped_wmma(const Matrix& m, const _Float16* x, float* y, unsigned rows,
                                             unsigned groups, const WmmaGroup& route, unsigned divisor,
                                             _Float16* weights, std::integer_sequence<unsigned, R...>) {
    static_assert(WmmaGroup::width == 32 * waves_per_block);
    const unsigned tile = blockIdx.x;
    const unsigned row = tile * tile_rows;
    constexpr unsigned pitch = BLOCK_K + 8;
    constexpr unsigned bytes = 256 * Bits;
    const unsigned lane = lane_id(), col = lane & 15, half = (lane >> 4) * 8;
    const unsigned w = __builtin_amdgcn_readfirstlane(threadIdx.x / wave);
    const unsigned output = row + col;
    // A second 16-pair panel amortizes trellis decode and both barriers.
    const unsigned first = w * 16;
    const size_t stride = size_t(groups) * BLOCK_K;
    const auto* a0 = x + (route.pairs[col + first] / divisor) * stride + half;
    const auto* a1 = x + (route.pairs[col + first + 64] / divisor) * stride + half;
    Float8 sum[2]{};
    for (unsigned g = 0; g < groups; ++g) {
        if constexpr (FourStates) {
            static_assert(Bits == 6);
            stage_mad6(m, groups, g, tile, w, weights);
        } else if constexpr (Bits == 8) {
            #pragma unroll
            for (unsigned r = 0; r < 4; r++) {
                const unsigned outrow = min(row + w * 4 + r, rows - 1);
                const float scale = bf16(m.group_scale[outrow * groups + g]);
                auto q =
                    reinterpret_cast<const int8_t*>(m.codes) + (outrow * groups + g) * BLOCK_K + lane * 4;
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    weights[(w * 4 + r) * pitch + lane * 4 + j] = float(q[j]) * scale;
            }
        } else {
            const auto* code = m.codes + size_t(tile) * groups * bytes;
            const auto* prior = m.codes + previous_tile(tile, m.run_tiles) * groups * bytes;
            const IqrLane<Bits> current(code + g * bytes);
            auto stage = [&]<unsigned base>() {
                (stage_mad1_row<Bits, base + R>(m, current, prior + g * bytes, row, groups, g,
                                                weights + (base + R) * pitch + lane * 4),
                 ...);
            };
            switch (w) {
            case 0:
                stage.template operator()<0>();
                break;
            case 1:
                stage.template operator()<4>();
                break;
            case 2:
                stage.template operator()<8>();
                break;
            default:
                stage.template operator()<12>();
                break;
            }
        }
        // Only the weight panel in LDS is exchanged between waves.
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (unsigned panel = 0; panel < 2; ++panel) {
            if (route.count <= first + panel * 64) continue;
            const auto* a = panel ? a1 : a0;
            #pragma unroll
            for (unsigned k = 0; k < BLOCK_K; k += 16) {
                Half8 av, bv;
                __builtin_memcpy(&bv, weights + col * pitch + half + k, sizeof(bv));
                __builtin_memcpy(&av, a + g * BLOCK_K + k, sizeof(av));
                sum[panel] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, sum[panel]);
            }
        }
        __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (unsigned panel = 0; panel < 2; ++panel) {
        #pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            const unsigned idx = first + panel * 64 + half + j;
            if (idx < route.count && output < rows)
                y[size_t(route.pairs[idx]) * rows + output] = sum[panel][j];
        }
    }
}

extern "C" __global__ __launch_bounds__(threads) void mix_prefill_group_wmma(
    const Expert* experts, const WmmaGroup* routes, const unsigned* group_count, const _Float16* x,
    float* y, unsigned rows, unsigned groups, unsigned top_k, unsigned expert_count, bool down) {
    if (blockIdx.y >= *group_count) return;
    const auto& route = routes[blockIdx.y];
    if (route.expert >= expert_count) {
        const unsigned row = blockIdx.x * threads + threadIdx.x;
        if (row < rows)
            for (unsigned m = 0; m < route.count; ++m)
                y[size_t(route.pairs[m]) * rows + row] = __uint_as_float(0x7FC00000u);
        return;
    }
    __shared__ __align__(16) _Float16 stage[tile_rows * (BLOCK_K + 8)];
    const Matrix& m = down ? experts[route.expert].down : experts[route.expert].gate_up;
    const unsigned divisor = down ? 1 : top_k;
    auto project = [&]<unsigned Bits>() {
        grouped_wmma<Bits>(m, x, y, rows, groups, route, divisor, stage,
                        std::make_integer_sequence<unsigned, 4>{});
    };
    auto small = [&]<bool Mad6>() {
        if (route.count <= 16)
            wave_wmma<1, Mad6>(m, x, y, rows, groups, route, divisor, stage);
        else if (route.count <= 32)
            wave_wmma<2, Mad6>(m, x, y, rows, groups, route, divisor, stage);
        else
            wave_wmma<3, Mad6>(m, x, y, rows, groups, route, divisor, stage);
    };
    switch (m.bits) {
    case 2: project.template operator()<2>(); break;
    case 3: project.template operator()<3>(); break;
    case 4: project.template operator()<4>(); break;
    case 5: project.template operator()<5>(); break;
    case 6:
        if (m.row_scale && !m.col_scale && m.state_mask == 4095 && rows % tile_rows == 0) {
            if (route.count <= 48) return small.template operator()<true>();
            grouped_wmma<6, true>(m, x, y, rows, groups, route, divisor, stage,
                                  std::make_integer_sequence<unsigned, 4>{});
        } else {
            project.template operator()<6>();
        }
        break;
    case 8:
        if (route.count <= 48 && rows % tile_rows == 0) return small.template operator()<false>();
        project.template operator()<8>();
        break;
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_prefill_group_i8(const Expert* experts, const RoutedGroup* routes,
                               const unsigned* group_count, const float* x, float* y,
                               unsigned rows, unsigned groups, unsigned top_k,
                               unsigned expert_count, bool down) {
    if (blockIdx.y >= *group_count) return;
    const RoutedGroup& route = routes[blockIdx.y];
    if (route.expert >= expert_count) return;
    const Matrix& m = down ? experts[route.expert].down : experts[route.expert].gate_up;
    if (m.bits != 8) return;
    static_assert(RoutedGroup::exact_width == 8);
    if (rows % tile_rows) {
        for (unsigned r = 0; r < tile_rows; r += waves_per_block)
            i8_gemv<8, true>(reinterpret_cast<const float4*>(x),
                reinterpret_cast<const int8_t*>(m.codes), m.group_scale, y, rows, groups,
                route.count, 0, route.pairs, down ? 1 : top_k,
                blockIdx.x * (tile_rows - waves_per_block) + r);
        return;
    }
    i8_tile<4, true>(reinterpret_cast<const float4*>(x), reinterpret_cast<const int8_t*>(m.codes),
                     m.group_scale, y, rows, groups, route.count, route.pairs, down ? 1 : top_k);
}

extern "C" __global__ __launch_bounds__(threads)
void mix_prefill_group_project(const Expert* experts, const RoutedGroup* routes,
                               const unsigned* group_count, const float* x, float* y,
                               unsigned rows, unsigned groups, unsigned top_k,
                               unsigned expert_count, bool down) {
    if (blockIdx.y >= *group_count) return;
    const RoutedGroup& route = routes[blockIdx.y];
    if (route.expert >= expert_count) {
        const unsigned row = blockIdx.x * threads + threadIdx.x;
        if (row < rows)
            for (unsigned m = 0; m < route.count; ++m)
                y[size_t(route.pairs[m]) * rows + row] = __uint_as_float(0x7FC00000u);
        return;
    }
    const Matrix& m = down ? experts[route.expert].down : experts[route.expert].gate_up;
    const unsigned divisor = down ? 1 : top_k;
    switch (m.bits) {
    case 2: grouped_mad1<2>(m, x, y, rows, groups, route, divisor); break;
    case 3: grouped_mad1<3>(m, x, y, rows, groups, route, divisor); break;
    case 4: grouped_mad1<4>(m, x, y, rows, groups, route, divisor); break;
    case 5: grouped_mad1<5>(m, x, y, rows, groups, route, divisor); break;
    case 6: grouped_mad1<6>(m, x, y, rows, groups, route, divisor); break;
    // i8 tiles are handled by mix_prefill_group_i8.
    }
}

extern "C" __global__ __launch_bounds__(threads)
void mix_routed_swiglu(const float* gate_up, float* out, unsigned ffn) {
    const unsigned col = blockIdx.x * threads + threadIdx.x;
    if (col >= ffn) return;
    const auto* row = gate_up + size_t(blockIdx.y) * ffn * 2;
    const float gate = row[col];
    out[size_t(blockIdx.y) * ffn + col] = (gate / (1.0f + expf(-gate))) * row[ffn + col];
}

extern "C" __global__ __launch_bounds__(threads)
void mix_routed_reduce(const float* down, const float* weights, float* shared_out,
                       unsigned hidden, unsigned top_k) {
    const unsigned col = blockIdx.x * threads + threadIdx.x;
    if (col >= hidden) return;
    const size_t first = size_t(blockIdx.y) * top_k;
    float sum = 0;
    for (unsigned j = 0; j < top_k; ++j)
        sum = fmaf(weights[first + j], down[(first + j) * hidden + col], sum);
    shared_out[size_t(blockIdx.y) * hidden + col] += sum;
}
