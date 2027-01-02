// Canonical Muse Glimmer 1.5 30B fractional_q4 W4A8 kernels and text graph.
//
// The packed layout is fixed by packed_quant_config.json:
//   weight_packed U8 [N, K/2] (low nibble = even column)
//   weight_scale / weight_offset F16 [N, K/256] (fractional zero point)
// and the exact gs256 identity is
//   y[n] = s_a * sum_g s_w[n,g] * (dot_int32(q_w[n,g], q_a[g])
//                                  + o_w[n,g] * sum_int32(q_a[g])).
//
// The fallback kernels use wave32 and the signed 4x8 dot product
// (v_dot4_i32_i8) through __builtin_amdgcn_sudot4. Activations are stored in an
// 8-column even/odd interleaved order so that one uint2 load feeds both nibble
// halves of one packed uint32 weight word. The quantizer writes that order, so
// no other kernel has to know about it.
//
// gfx1201 (R9700) and gfx1151 (8060S) share the source; both are compiled and
// checked for numeric parity and Spill = 0 / Scratch = 0.

#include "glimmer_attention.hpp"
#include "glimmer_bf16.hpp"
#include "glimmer_candidates.hpp"
#include "glimmer_resident.hpp"
#include <atomic>
#include <array>
#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/rdna_wave.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "pclq.hpp"

namespace uka::glimmer::gpu {
namespace {

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float value) {
    const __half h = __float2half_rn(value);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(wide);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float value) {
    // Round-to-nearest-even, matching f32_to_bf16_bits in the CPU reference.
    uint32_t bits = __float_as_uint(value);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
#if __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(false, a, true, b, c, false);
#else
    int sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int av = static_cast<int>(static_cast<int8_t>((a >> (8 * i)) & 0xFFu));
        const int bv = static_cast<int>(static_cast<int8_t>((b >> (8 * i)) & 0xFFu));
        sum += av * bv;
    }
    return sum;
#endif
}

__device__ __forceinline__ int wave_sum_i32(int value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor(value, offset, 32);
    return value;
}

__device__ __forceinline__ float wave_sum_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor(value, offset, 32);
    return value;
}

__device__ __forceinline__ float wave_max_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value = fmaxf(value, __shfl_xor(value, offset, 32));
    return value;
}

__device__ __forceinline__ float wave_min_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value = fminf(value, __shfl_xor(value, offset, 32));
    return value;
}

// A captured HIP graph embeds kernel arguments by value, so the start position
// has to be read from device memory on replay. The eager path keeps passing it
// by value; both forms execute the same arithmetic.
template <bool DevicePosition>
__device__ __forceinline__ int64_t resolve_position(int64_t host_value, const int64_t* device) {
    return DevicePosition ? *device : host_value;
}

// 128-bit WMMA fragments for the gfx1201 / gfx1151 fast attention paths.
using half8 = _Float16 __attribute__((ext_vector_type(8)));
using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

template <typename T>
__device__ __forceinline__ half16 load_h16(const T* p) {
    half16 out;
    __builtin_memcpy(&out, p, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// Activation quantization
// ---------------------------------------------------------------------------
constexpr int kQuantThreads = 256;

__global__ void quantize_amax_kernel(const float* __restrict__ x, int cols,
                                     uint16_t* __restrict__ scale_bits) {
    const int64_t token = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + token * cols;
    float amax = 0.0f;
    for (int i = tid; i < cols; i += kQuantThreads) amax = fmaxf(amax, fabsf(src[i]));
    __shared__ float scratch[kQuantThreads];
    scratch[tid] = amax;
    __syncthreads();
    for (int stride = kQuantThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) {
        // 2^-24 floor, then round the scale to FP16 exactly like the CPU path.
        const float scale = fmaxf(scratch[0] / 127.0f, 0x1p-24f);
        scale_bits[token] = f32_to_f16_bits(scale);
    }
}

// One wave per (token, 256-column group). `codes` is written in the 8-column
// even/odd interleaved order used by the dot4 matmul kernels.
__global__ void quantize_tokens_kernel(const float* __restrict__ x, int cols,
                                       const uint16_t* __restrict__ scale_bits,
                                       int8_t* __restrict__ codes, int32_t* __restrict__ sums,
                                       int8_t* __restrict__ codes_hi, int8_t* __restrict__ codes_lo) {
    const int64_t token = blockIdx.x;
    const int group = blockIdx.y;
    const int lane = threadIdx.x;
    const float scale = f16_to_f32(scale_bits[token]);
    const float* src = x + token * cols + group * 256 + lane * 8;
    float values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float q = rintf(src[j] / scale);
        values[j] = fminf(fmaxf(q, -127.0f), 127.0f);
    }
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += static_cast<int>(values[j]);
    sum = wave_sum_i32(sum);
    if (lane == 0) sums[token * (cols / 256) + group] = sum;

    // Convert through int32_t: a direct float -> uint8_t cast of a negative value
    // is undefined and the backend is free to fold it to a poison byte.
    const uint32_t lo = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[0])))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[2]))) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[4]))) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[6]))) << 24);
    const uint32_t hi = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[1])))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[3]))) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[5]))) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values[7]))) << 24);
    uint2* dst = reinterpret_cast<uint2*>(codes + token * cols + (group * 32 + lane) * 8);
    *dst = make_uint2(lo, hi);

    // The 4-bit matrix-core form: a = 16*hi + lo with hi in [-8,7] (signed int4)
    // and lo in [0,15] (unsigned int4), packed two codes per byte in natural
    // column order so one 8-byte load feeds one 16-wide K fragment.
    if (codes_hi != nullptr && codes_lo != nullptr) {
        uint32_t hi_word = 0;
        uint32_t lo_word = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int code = static_cast<int>(values[j]);
            lo_word |= (static_cast<uint32_t>(code) & 0xFu) << (4 * j);
            hi_word |= (static_cast<uint32_t>(code >> 4) & 0xFu) << (4 * j);
        }
        const int64_t byte_offset = static_cast<int64_t>(token) * (cols / 2) + group * 128 + lane * 4;
        *reinterpret_cast<uint32_t*>(codes_hi + byte_offset) = hi_word;
        *reinterpret_cast<uint32_t*>(codes_lo + byte_offset) = lo_word;
    }
}

// ---------------------------------------------------------------------------
// W4A8 GEMV (B = 1): one wave per output row.
// ---------------------------------------------------------------------------
// Sixteen rows per block (one wave each). The activation is staged in shared
// memory once per block, so the staging cost per row is cols/16 bytes; at the
// old eight rows that overhead was a quarter of the weight traffic and the wide
// ffn shapes topped out near 400 GB/s.
constexpr int kGemvRowsPerBlock = 16;
constexpr int kGemvThreads = kGemvRowsPerBlock * 32;

__device__ __forceinline__ void gemv_row(const uint8_t* __restrict__ packed,
                                        const uint16_t* __restrict__ scale,
                                        const uint16_t* __restrict__ offset, int row, int cols,
                                        const int8_t* __restrict__ s_act,
                                        const int32_t* __restrict__ s_sums, float a_scale,
                                        float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int groups = cols / 256;
    const uint8_t* row_codes = packed + static_cast<int64_t>(row) * (cols / 2);
    float acc = 0.0f;
    // Eight groups per step: their weight loads and integer reductions are
    // independent, so eight times as many bytes stay in flight. No sum order
    // changes (the int32 dot is exact, and the per-group scale/offset is still
    // applied in increasing group order).
    int g = 0;
    for (; g + 8 <= groups; g += 8) {
        uint32_t w[8];
        uint2 a[8];
        int dot[8];
        for (int k = 0; k < 8; ++k) {
            w[k] = __ldg(reinterpret_cast<const uint32_t*>(row_codes + (g + k) * 128 + lane * 4));
            a[k] = *reinterpret_cast<const uint2*>(s_act + (g + k) * 256 + lane * 8);
        }
        for (int k = 0; k < 8; ++k) {
            dot[k] = dot4(w[k] & 0x0F0F0F0Fu, a[k].x, 0);
            dot[k] = dot4((w[k] >> 4) & 0x0F0F0F0Fu, a[k].y, dot[k]);
        }
        for (int k = 0; k < 8; ++k) dot[k] = wave_sum_i32(dot[k]);
        if (lane == 0) {
            for (int k = 0; k < 8; ++k) {
                const int64_t gi = static_cast<int64_t>(row) * groups + g + k;
                const float s = f16_to_f32(scale[gi]);
                const float o = f16_to_f32(offset[gi]);
                acc += s * (static_cast<float>(dot[k]) + o * static_cast<float>(s_sums[g + k]));
            }
        }
    }
    for (; g < groups; ++g) {
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(row_codes + g * 128 + lane * 4));
        const uint2 a = *reinterpret_cast<const uint2*>(s_act + g * 256 + lane * 8);
        int dot = dot4(w & 0x0F0F0F0Fu, a.x, 0);
        dot = dot4((w >> 4) & 0x0F0F0F0Fu, a.y, dot);
        dot = wave_sum_i32(dot);
        if (lane == 0) {
            const float s = f16_to_f32(scale[static_cast<int64_t>(row) * groups + g]);
            const float o = f16_to_f32(offset[static_cast<int64_t>(row) * groups + g]);
            acc += s * (static_cast<float>(dot) + o * static_cast<float>(s_sums[g]));
        }
    }
    if (lane == 0) out[row] = a_scale * acc;
}

__device__ __forceinline__ void gemv_stage_activation(const int8_t* __restrict__ act,
                                                      const int32_t* __restrict__ sums, int cols,
                                                      int8_t* s_act, int32_t* s_sums) {
    const int tid = threadIdx.x;
    const int vecs = cols / 16;
    auto* dst = reinterpret_cast<uint4*>(s_act);
    const auto* src = reinterpret_cast<const uint4*>(act);
    for (int i = tid; i < vecs; i += kGemvThreads) dst[i] = src[i];
    for (int i = vecs * 16 + tid; i < cols; i += kGemvThreads) s_act[i] = act[i];
    if (tid < cols / 256) s_sums[tid] = sums[tid];
}

__global__ void w4a8_gemv_kernel(const uint8_t* __restrict__ packed,
                                 const uint16_t* __restrict__ scale,
                                 const uint16_t* __restrict__ offset,
                                 const int8_t* __restrict__ act, const int32_t* __restrict__ sums,
                                 const uint16_t* __restrict__ act_scale_bits, int rows, int cols,
                                 float* __restrict__ out) {
    extern __shared__ int8_t smem[];
    int8_t* s_act = smem;
    int32_t* s_sums = reinterpret_cast<int32_t*>(smem + cols);
    gemv_stage_activation(act, sums, cols, s_act, s_sums);
    __syncthreads();

    const int row = blockIdx.x * kGemvRowsPerBlock + (threadIdx.x >> 5);
    if (row >= rows) return;
    const float a_scale = f16_to_f32(act_scale_bits[0]);
    gemv_row(packed, scale, offset, row, cols, s_act, s_sums, a_scale, out);
}

// q, k, v and the attention gate all consume the same activation and have the
// same column count. One grid keeps the projection phase long enough to reach
// streaming bandwidth instead of paying the short-kernel ramp four times.
struct GemvMat {
    const uint8_t* packed;
    const uint16_t* scale;
    const uint16_t* offset;
    float* out;
    int rows;
};

__global__ void w4a8_gemv_multi_kernel(GemvMat m0, GemvMat m1, GemvMat m2, GemvMat m3,
                                       const int8_t* __restrict__ act,
                                       const int32_t* __restrict__ sums,
                                       const uint16_t* __restrict__ act_scale_bits, int cols) {
    extern __shared__ int8_t smem[];
    int8_t* s_act = smem;
    int32_t* s_sums = reinterpret_cast<int32_t*>(smem + cols);
    gemv_stage_activation(act, sums, cols, s_act, s_sums);
    __syncthreads();

    const int grow = blockIdx.x * kGemvRowsPerBlock + (threadIdx.x >> 5);
    const uint8_t* packed;
    const uint16_t* scale;
    const uint16_t* offset;
    float* out;
    int row;
    if (grow < m0.rows) {
        packed = m0.packed;
        scale = m0.scale;
        offset = m0.offset;
        out = m0.out;
        row = grow;
    } else if (grow < m0.rows + m1.rows) {
        packed = m1.packed;
        scale = m1.scale;
        offset = m1.offset;
        out = m1.out;
        row = grow - m0.rows;
    } else if (grow < m0.rows + m1.rows + m2.rows) {
        packed = m2.packed;
        scale = m2.scale;
        offset = m2.offset;
        out = m2.out;
        row = grow - m0.rows - m1.rows;
    } else if (grow < m0.rows + m1.rows + m2.rows + m3.rows) {
        packed = m3.packed;
        scale = m3.scale;
        offset = m3.offset;
        out = m3.out;
        row = grow - m0.rows - m1.rows - m2.rows;
    } else {
        return;
    }
    const float a_scale = f16_to_f32(act_scale_bits[0]);
    gemv_row(packed, scale, offset, row, cols, s_act, s_sums, a_scale, out);
}

// ---------------------------------------------------------------------------
// W4A8 batched GEMM: 32 rows x 32 tokens per workgroup, 256 threads.
// Each thread owns one row and four tokens, so the group reduction stays
// inside the thread and the packed weights are read once per row per group.
// ---------------------------------------------------------------------------
constexpr int kGemmRows = 32;
constexpr int kGemmTokens = 32;
constexpr int kGemmThreads = 256;
constexpr int kGemmWords = 32; // 32 uint32 packed words = 256 codes per group

__global__ void w4a8_gemm_kernel(const uint8_t* __restrict__ packed,
                                 const uint16_t* __restrict__ scale,
                                 const uint16_t* __restrict__ offset,
                                 const int8_t* __restrict__ act, const int32_t* __restrict__ sums,
                                 const uint16_t* __restrict__ act_scale_bits, int rows, int cols,
                                 int tokens, float* __restrict__ out) {
    __shared__ uint32_t s_w[kGemmRows * kGemmWords];
    __shared__ uint2 s_a[kGemmTokens * kGemmWords];
    __shared__ int32_t s_sums[kGemmTokens];
    __shared__ float s_ascale[kGemmTokens];

    const int row0 = blockIdx.x * kGemmRows;
    const int token0 = blockIdx.y * kGemmTokens;
    const int tid = threadIdx.x;
    const int groups = cols / 256;

    if (tid < kGemmTokens) {
        const int token = token0 + tid;
        s_ascale[tid] = token < tokens ? f16_to_f32(act_scale_bits[token]) : 0.0f;
    }

    const int row_in_tile = tid & (kGemmRows - 1);
    const int token_base = (tid >> 5) * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < groups; ++g) {
        __syncthreads();
#pragma unroll
        for (int i = tid; i < kGemmRows * kGemmWords; i += kGemmThreads) {
            const int r = i >> 5;
            const int word = i & (kGemmWords - 1);
            const int row = row0 + r;
            s_w[i] = row < rows ? *reinterpret_cast<const uint32_t*>(packed +
                                                                    static_cast<int64_t>(row) * (cols / 2) +
                                                                    g * 128 + word * 4)
                                : 0u;
        }
#pragma unroll
        for (int i = tid; i < kGemmTokens * kGemmWords; i += kGemmThreads) {
            const int t = i >> 5;
            const int word = i & (kGemmWords - 1);
            const int token = token0 + t;
            s_a[i] = token < tokens
                         ? *reinterpret_cast<const uint2*>(act + static_cast<int64_t>(token) * cols +
                                                           g * 256 + word * 8)
                         : make_uint2(0u, 0u);
        }
        if (tid < kGemmTokens) {
            const int token = token0 + tid;
            s_sums[tid] = token < tokens ? sums[static_cast<int64_t>(token) * groups + g] : 0;
        }
        __syncthreads();

        const int row = row0 + row_in_tile;
        if (row < rows) {
            uint32_t w[kGemmWords];
#pragma unroll
            for (int i = 0; i < kGemmWords; ++i) w[i] = s_w[row_in_tile * kGemmWords + i];
            const float s = f16_to_f32(scale[static_cast<int64_t>(row) * groups + g]);
            const float o = f16_to_f32(offset[static_cast<int64_t>(row) * groups + g]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = token_base + j;
                if (token0 + t < tokens) {
                    int dot = 0;
#pragma unroll
                    for (int i = 0; i < kGemmWords; ++i) {
                        const uint2 a = s_a[t * kGemmWords + i];
                        dot = dot4(w[i] & 0x0F0F0F0Fu, a.x, dot);
                        dot = dot4((w[i] >> 4) & 0x0F0F0F0Fu, a.y, dot);
                    }
                    acc[j] += s * (static_cast<float>(dot) + o * static_cast<float>(s_sums[t]));
                }
            }
        }
    }

    if (row0 + row_in_tile < rows) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = token_base + j;
            if (token0 + t < tokens) {
                out[static_cast<int64_t>(token0 + t) * rows + row0 + row_in_tile] =
                    s_ascale[t] * acc[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RDNA 3.5 wave64 duplicates each 16-byte input fragment across four
// quarter waves. Lane r + 16*q returns tokens q, q+4, q+8, q+12 for row r.
// Stage canonical bytes once, with one extra vector per row for LDS banking.
template<int Tiles>
#if defined(__gfx1151__)
__attribute__((target("wavefrontsize64")))
#endif
__global__ void w4a8_wave64_kernel(MatrixView matrix, ActivationView activation,
                                    int tokens, float* out) {
#if defined(__gfx1151__)
    using Frag = int __attribute__((ext_vector_type(4)));
    __shared__ uint2 weights[32][17];
    __shared__ Frag codes[16 * Tiles][17];
    __shared__ int sums[16 * Tiles];
    const int tid = __builtin_amdgcn_workitem_id_x();
    const int r = tid / 64 * 16 + tid % 16;
    const int base = __builtin_amdgcn_workgroup_id_x() * 32;
    const int row = base + r;
    const int first = __builtin_amdgcn_workgroup_id_y() * 16 * Tiles;
    const int q = tid / 16 % 4;
    const int groups = matrix.cols / 256;
    const auto* packed = static_cast<const uint2*>(matrix.packed);
    const auto* act = reinterpret_cast<const Frag*>(activation.codes);
    const auto* scales = static_cast<const uint16_t*>(matrix.scale);
    const auto* offsets = static_cast<const uint16_t*>(matrix.offset);
    float acc[Tiles][4] = {};
    for (int g = 0; g < groups; ++g) {
        __syncthreads();
#pragma unroll
        for (int i = tid; i < 32 * 16; i += 128) {
            const int src = base + i / 16;
            weights[i / 16][i % 16] = packed[(src * groups + g) * 16 + i % 16];
        }
#pragma unroll
        for (int i = tid; i < 16 * 16 * Tiles; i += 128) {
            const int t = first + i / 16;
            codes[i / 16][i % 16] = t < tokens ? act[(t * groups + g) * 16 + i % 16] : Frag{};
        }
        if (tid < 16 * Tiles) {
            const int t = first + tid;
            sums[tid] = t < tokens ? activation.group_sums[t * groups + g] : 0;
        }
        const float s = float(__builtin_bit_cast(_Float16, scales[row * groups + g]));
        const float o = float(__builtin_bit_cast(_Float16, offsets[row * groups + g]));
        __syncthreads();
        Frag dot[Tiles] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint2 w = weights[r][k];
            const Frag b = {int(w.x), int(w.x >> 4), int(w.y), int(w.y >> 4)};
#pragma unroll
            for (int j = 0; j < Tiles; ++j)
                dot[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64(
                    true, codes[j * 16 + tid % 16][k], false, b & 0x0f0f0f0f, dot[j], false);
        }
#pragma unroll
        for (int j = 0; j < Tiles; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[j][i] += s * (float(dot[j][i]) + o * float(sums[j * 16 + q + i * 4]));
        }
    }
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = first + j * 16 + q + i * 4;
            if (t < tokens) {
                const float scale = float(__builtin_bit_cast(_Float16, activation.scale_bits[t]));
                out[t * matrix.rows + row] = scale * acc[j][i];
            }
        }
    }
#else
    (void)matrix;
    (void)activation;
    (void)tokens;
    (void)out;
#endif
}

// W4A8 batched GEMM on the gfx12 matrix core (v_wmma_i32_16x16x32_iu4).
//
// A 4-bit MMA needs both operands in int4. The weights already are (unsigned
// 0..15), and an int8 activation splits exactly as a = 16*hi + lo, with
// hi = a >> 4 in [-8, 7] (signed int4) and lo = a & 15 in [0, 15] (unsigned
// int4). Two MMAs over the same weight fragment therefore reproduce the exact
// int32 group dot product,  dot = 16*dot(hi, w) + dot(lo, w),  so this path is
// bit-identical to the dot4 kernels rather than an approximation.
//
// Fragment layout, measured on gfx1201:
//   A 16x32 signed    lane L -> row L%16,   K = 16*(L/16) + [0..15], nibble j
//   B 32x16 unsigned  lane L -> col L%16,   K = 16*(L/16) + [0..15], nibble j
//   D 16x16 int32     lane L -> col L%16,   rows 8*(L/16) + [0..7]
// Nibble j is the low nibble of byte j/2, so every fragment is one uint2 load of
// 8 packed bytes at offset 8*(L/16) inside the group.
//
// One workgroup stages GRP consecutive 256-column groups of NT*16 weight rows in
// LDS and gives each wave one 16x16 output tile: MT tiles over tokens, NT over
// weight rows. Staging several groups at once keeps 128*GRP contiguous bytes per
// row, which is what holds the DRAM bursts together when few rows are staged.
// ---------------------------------------------------------------------------
typedef int int2v __attribute__((ext_vector_type(2)));
typedef int int8v __attribute__((ext_vector_type(8)));

constexpr int kWmmaGroupBytes = 128; // packed weight bytes per 256-column group
constexpr int kWmmaStepBytes = 16;   // packed bytes per 32-column MMA step

__device__ __forceinline__ int2v to_int2v(uint2 v) {
    int2v r;
    r[0] = static_cast<int>(v.x);
    r[1] = static_cast<int>(v.y);
    return r;
}

__device__ __forceinline__ int8v wmma_iu4_signed(int8v acc, int2v a, int2v b) {
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12)
    return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, false, b, acc, false);
#else
    // Only reachable on architectures without the gfx12 4-bit MMA; the host
    // dispatch never selects this kernel there.
    (void)a;
    (void)b;
    return acc;
#endif
}

__device__ __forceinline__ int8v wmma_iu4_unsigned(int8v acc, int2v a, int2v b) {
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12)
    return __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, a, false, b, acc, false);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

// One wave owns two N tiles. A fragment is read once and consumed
// twice, including both signed and unsigned activation nibbles.
// A block owns 128 tokens by 64 rows. The caller checks that all
// tiles and both 256-column groups of each stage are complete.
__global__ void w4a8_wmma_pair_kernel(const uint8_t* __restrict__ packed,
                                      const uint16_t* __restrict__ scale,
                                      const uint16_t* __restrict__ offset,
                                      const int8_t* __restrict__ act_hi,
                                      const int8_t* __restrict__ act_lo,
                                      const int32_t* __restrict__ sums,
                                      const uint16_t* __restrict__ scales,
                                      int rows, int cols, float* __restrict__ out) {
    constexpr int MT = 8, NT = 4, Tiles = 2;
    constexpr int nr = NT * 16, mr = MT * 16, span = 2 * kWmmaGroupBytes;
    constexpr int threads = MT * (NT / Tiles) * 32;
    struct alignas(16) WeightPair {
        uint2 half[2];
    };
    __shared__ WeightPair w[2][nr][span / 16];
    __shared__ int2 sum[2][mr];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int mt = wave / (NT / Tiles), nr0 = (wave % (NT / Tiles)) * 16 * Tiles;
    const int groups = cols / 256, bytes = cols / 2;
    const int row0 = blockIdx.x * nr, tok0 = blockIdx.y * mr;
    auto stage = [&](int sp) {
#pragma unroll
        for (int i = 0; i < nr * (span / 16); i += threads) {
            int index = tid + i;
            int r = index / (span / 16), b = index % (span / 16);
            auto src = packed + int64_t(row0 + r) * bytes + sp * span;
            // Skew the vector slot by row to spread simultaneous reads
            // over the banks while keeping each transfer 16-byte aligned.
            __builtin_memcpy(&w[sp & 1][r][b ^ (r & 7)], src + b * 16, 16);
        }
        if (tid < mr) {
            auto s = sums + int64_t(tok0 + tid) * groups;
            __builtin_memcpy(&sum[sp & 1][tid], s + sp * 2, sizeof(int2));
        }
    };
    // The next stage writes a disjoint page. One barrier per step
    // covers both readiness of the next page and reuse of the old one.
    stage(0);
    __syncthreads();
    float acc[Tiles][8]{};
    const int half_k = lane / 16, l = lane % 16, ti = mt * 16 + l;
    const int64_t act = int64_t(tok0 + ti) * bytes + half_k * 8;
    for (int sp = 0; sp < groups / 2; ++sp) {
        if (sp + 1 < groups / 2) stage(sp + 1);
        const auto* hi = reinterpret_cast<const uint8_t*>(act_hi) + act + sp * span;
        const auto* lo = reinterpret_cast<const uint8_t*>(act_lo) + act + sp * span;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            int8v ah[Tiles]{}, al[Tiles]{};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int step = gg * 8 + k;
                int2v x = to_int2v(*reinterpret_cast<const uint2*>(hi + step * 16));
                int2v y = to_int2v(*reinterpret_cast<const uint2*>(lo + step * 16));
#pragma unroll
                for (int b = 0; b < Tiles; ++b) {
                    int r = nr0 + l + b * 16;
                    const auto& pair = w[sp & 1][r][step ^ (r & 7)];
                    int2v f = to_int2v(pair.half[half_k]);
                    ah[b] = wmma_iu4_signed(ah[b], x, f);
                    al[b] = wmma_iu4_unsigned(al[b], y, f);
                }
            }
#pragma unroll
            for (int b = 0; b < Tiles; ++b) {
                int row = row0 + nr0 + l + b * 16;
                int64_t gi = int64_t(row) * groups + sp * 2 + gg;
                float s = f16_to_f32(scale[gi]), z = f16_to_f32(offset[gi]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int dot = 16 * ah[b][i] + al[b][i];
                    auto ab = sum[sp & 1][mt * 16 + 8 * half_k + i];
                    float sa = static_cast<float>(gg ? ab.y : ab.x);
                    acc[b][i] += s * (static_cast<float>(dot) + z * sa);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int tok = tok0 + mt * 16 + half_k * 8 + i;
        float a_scale = f16_to_f32(scales[tok]);
#pragma unroll
        for (int b = 0; b < Tiles; ++b)
            out[int64_t(tok) * rows + row0 + nr0 + l + b * 16] = a_scale * acc[b][i];
    }
}

template <int MT, int NT, int GRP>
__global__ void w4a8_wmma_gemm_kernel(const uint8_t* __restrict__ packed,
                                      const uint16_t* __restrict__ scale,
                                      const uint16_t* __restrict__ offset,
                                      const int8_t* __restrict__ act_hi,
                                      const int8_t* __restrict__ act_lo,
                                      const int32_t* __restrict__ sums,
                                      const uint16_t* __restrict__ act_scale_bits, int rows,
                                      int cols, int tokens, float* __restrict__ out) {
    extern __shared__ int8_t smem[];
    constexpr int kStageRows = NT * 16;
    constexpr int kSpanBytes = GRP * kWmmaGroupBytes; // packed weight bytes per stage
    constexpr int kSpanStride = kSpanBytes + 8;
    constexpr int kStageBytes = kStageRows * kSpanStride;
    uint8_t* const stage0 = reinterpret_cast<uint8_t*>(smem);
    uint8_t* const stage1 = stage0 + kStageBytes;
    int32_t* const sum_lds = reinterpret_cast<int32_t*>(stage1 + kStageBytes);

    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int mt = wave / NT;
    const int nt = wave - mt * NT;
    const int groups = cols / 256;
    const int stages = groups / GRP;
    const int bytes = cols / 2;
    const int row_block = static_cast<int>(blockIdx.x) * (NT * 16);
    const int token_block = static_cast<int>(blockIdx.y) * (MT * 16);

    const int khalf = lane >> 4;                      // K half inside a group
    const int row_local = nt * 16 + (lane & 15);      // staged weight row
    const int row = row_block + row_local;
    const int wave_token = token_block + mt * 16;     // first token of this wave's tile
    const int token_frag = wave_token + (lane & 15);  // A fragment row (token)
    const int token_load = token_frag < tokens ? token_frag : tokens - 1;
    const int frag_offset = khalf * 8;

    const uint8_t* const act_hi_row =
        reinterpret_cast<const uint8_t*>(act_hi) + static_cast<int64_t>(token_load) * bytes;
    const uint8_t* const act_lo_row =
        reinterpret_cast<const uint8_t*>(act_lo) + static_cast<int64_t>(token_load) * bytes;

    auto stage_span = [&](int span, uint8_t* dst) {
        constexpr int kChunksPerRow = kSpanBytes / 16;
        const int chunks = kStageRows * kChunksPerRow;
        for (int i = tid; i < chunks; i += threads) {
            const int r = i / kChunksPerRow;
            const int c = (i % kChunksPerRow) * 16;
            uint4 value = make_uint4(0u, 0u, 0u, 0u);
            const int src_row = row_block + r;
            if (src_row < rows) {
                value = *reinterpret_cast<const uint4*>(packed +
                                                       static_cast<int64_t>(src_row) * bytes +
                                                       span * kSpanBytes + c);
            }
            *reinterpret_cast<uint4*>(dst + r * kSpanStride + c) = value;
        }
    };

    // The per-group activation sums are read once per output row and group.
    // Stage the block's token slice into LDS so the epilogue reads a broadcast
    // LDS word instead of a strided global load.
    const int sum_stride = groups + 1;
    const int sum_rows = MT * 16;
    const int sum_count = sum_rows * groups;
    for (int i = tid; i < sum_count; i += threads) {
        const int r = i / groups;
        const int g = i - r * groups;
        const int token = token_block + r;
        const int t = token < tokens ? token : tokens - 1;
        sum_lds[r * sum_stride + g] = sums[static_cast<int64_t>(t) * groups + g];
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    stage_span(0, stage0);
    __syncthreads();

    for (int sp = 0; sp < stages; ++sp) {
        uint8_t* const cur = (sp & 1) == 0 ? stage0 : stage1;
        if (sp + 1 < stages) stage_span(sp + 1, (sp & 1) == 0 ? stage1 : stage0);

        const uint8_t* const wrow = cur + row_local * kSpanStride + frag_offset;
        const uint8_t* const ahi = act_hi_row + sp * kSpanBytes + frag_offset;
        const uint8_t* const alo = act_lo_row + sp * kSpanBytes + frag_offset;
        // Each lane owns one weight row, so its GRP scale/offset values are
        // contiguous: load them once per stage instead of once per group.
        float s_w_reg[GRP];
        float o_w_reg[GRP];
        if (row < rows) {
            const int64_t base = static_cast<int64_t>(row) * groups + sp * GRP;
#pragma unroll
            for (int gg = 0; gg < GRP; ++gg) {
                s_w_reg[gg] = f16_to_f32(scale[base + gg]);
                o_w_reg[gg] = f16_to_f32(offset[base + gg]);
            }
        }
#pragma unroll
        for (int gg = 0; gg < GRP; ++gg) {
            const int g = sp * GRP + gg;
            int8v acc_hi = {};
            int8v acc_lo = {};
            const uint8_t* const wg = wrow + gg * kWmmaGroupBytes;
#pragma unroll
            for (int s = 0; s < kWmmaGroupBytes / kWmmaStepBytes; ++s) {
                const int off = gg * kWmmaGroupBytes + s * kWmmaStepBytes;
                const int2v av_hi = to_int2v(*reinterpret_cast<const uint2*>(ahi + off));
                const int2v av_lo = to_int2v(*reinterpret_cast<const uint2*>(alo + off));
                const int2v bv = to_int2v(*reinterpret_cast<const uint2*>(wg + s * kWmmaStepBytes));
                acc_hi = wmma_iu4_signed(acc_hi, av_hi, bv);
                acc_lo = wmma_iu4_unsigned(acc_lo, av_lo, bv);
            }
            if (row < rows) {
                const float s_w = s_w_reg[gg];
                const float o_w = o_w_reg[gg];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int dot = 16 * acc_hi[i] + acc_lo[i];
                    const int sum_row = mt * 16 + 8 * khalf + i;
                    const float sum_a =
                        static_cast<float>(sum_lds[sum_row * sum_stride + g]);
                    acc[i] += s_w * (static_cast<float>(dot) + o_w * sum_a);
                }
            }
        }
        __syncthreads();
    }

    if (row >= rows) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = wave_token + 8 * khalf + i;
        if (token < tokens) {
            const float a_scale = f16_to_f32(act_scale_bits[token]);
            out[static_cast<int64_t>(token) * rows + row] = a_scale * acc[i];
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm / RoPE / embedding / elementwise kernels
// ---------------------------------------------------------------------------
constexpr int kNormThreads = 256;
constexpr int kRowThreads = 1024;
constexpr int kAttnSplits = 4;

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                               int cols, float eps, float post_scale, float* __restrict__ out) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + row * cols;
    float sum = 0.0f;
    for (int i = tid; i < cols; i += kNormThreads) sum += src[i] * src[i];
    __shared__ float scratch[kNormThreads];
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(scratch[0] / static_cast<float>(cols) + eps) * post_scale;
    float* dst = out + row * cols;
    if (weight != nullptr) {
        for (int i = tid; i < cols; i += kNormThreads) {
            dst[i] = src[i] * scale * (1.0f + weight[i]);
        }
    } else {
        for (int i = tid; i < cols; i += kNormThreads) dst[i] = src[i] * scale;
    }
}

template <bool DevicePosition>
__global__ void rope_kernel(float* __restrict__ values, int64_t rows, int64_t heads, int head_dim,
                            int64_t start_position, const int64_t* __restrict__ position_dev,
                            float theta) {
    (void)rows;
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    const int64_t row = blockIdx.x;
    const int64_t head = blockIdx.y;
    const int lane = threadIdx.x;
    float* base = values + (row * heads + head) * head_dim;
    const int half = head_dim / 2;
    const float position = static_cast<float>(start + row);
    for (int d = lane; d < half; d += 32) {
        const float exponent = static_cast<float>(2 * d) / static_cast<float>(head_dim);
        const float angle = position * expf(-exponent * logf(theta));
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x1 = base[d];
        const float x2 = base[d + half];
        base[d] = x1 * c - x2 * s;
        base[d + half] = x2 * c + x1 * s;
    }
}

__global__ void embedding_lookup_kernel(const uint8_t* __restrict__ packed,
                                        const uint16_t* __restrict__ scale,
                                        const uint16_t* __restrict__ offset,
                                        const int32_t* __restrict__ tokens, int hidden, int groups,
                                        float* __restrict__ out) {
    const int64_t index = blockIdx.x;
    const int token = tokens[index];
    const int tid = threadIdx.x;
    const uint8_t* row = packed + static_cast<int64_t>(token) * (hidden / 2);
    const uint16_t* srow = scale + static_cast<int64_t>(token) * groups;
    const uint16_t* orow = offset + static_cast<int64_t>(token) * groups;
    float* dst = out + index * hidden;
    for (int k = tid; k < hidden; k += kNormThreads) {
        const uint8_t byte = row[k >> 1];
        const int code = (k & 1) ? (byte >> 4) : (byte & 0x0Fu);
        const float s = f16_to_f32(srow[k / 256]);
        const float o = f16_to_f32(orow[k / 256]);
        dst[k] = (static_cast<float>(code) + o) * s;
    }
}

// ---------------------------------------------------------------------------
// Fused epilogues.
//
// Each of these kernels performs one elementwise producer (rmsnorm, gating,
// swiglu) and then the two quantization passes in the same block. The
// arithmetic is unchanged: the producer writes the same floats to `out`, the
// amax reduction uses the same tree, and the group codes use the same wave
// reduction. Fusing removes two graph nodes per quantization point, which is
// what dominated decode once the 52-layer graph removed host launch gaps.
// ---------------------------------------------------------------------------
template <int Threads>
__device__ __forceinline__ void quantize_row_after_fill(
    const float* __restrict__ values, int cols, uint16_t* __restrict__ scale_bits,
    int8_t* __restrict__ codes, int32_t* __restrict__ sums, int8_t* __restrict__ codes_hi,
    int8_t* __restrict__ codes_lo, float* __restrict__ scratch, bool do_quantize) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __syncthreads();
    float amax = 0.0f;
    if (cols % 4 == 0) {
        const int vecs = cols / 4;
        const auto* vv = reinterpret_cast<const float4*>(values);
        for (int i = tid; i < vecs; i += Threads) {
            const float4 v4 = vv[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)),
                                     fmaxf(fabsf(v4.z), fabsf(v4.w))));
        }
    } else {
        for (int i = tid; i < cols; i += Threads) amax = fmaxf(amax, fabsf(values[i]));
    }
    scratch[tid] = amax;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
        __syncthreads();
    }
    const uint16_t bits = f32_to_f16_bits(fmaxf(scratch[0] / 127.0f, 0x1p-24f));
    if (tid == 0) scale_bits[0] = bits;
    const float scale = f16_to_f32(bits);
    if (!do_quantize) return;
    const int groups = cols / 256;
    for (int g = warp; g < groups; g += Threads / 32) {
        const float* src = values + g * 256 + lane * 8;
        float values8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float q = rintf(src[j] / scale);
            values8[j] = fminf(fmaxf(q, -127.0f), 127.0f);
        }
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += static_cast<int>(values8[j]);
        sum = wave_sum_i32(sum);
        if (lane == 0) sums[g] = sum;
        const uint32_t lo =
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[0])))) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[2]))) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[4]))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[6]))) << 24);
        const uint32_t hi =
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[1])))) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[3]))) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[5]))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(values8[7]))) << 24);
        uint2* dst = reinterpret_cast<uint2*>(codes + (g * 32 + lane) * 8);
        *dst = make_uint2(lo, hi);
        if (codes_hi != nullptr && codes_lo != nullptr) {
            uint32_t hi_word = 0;
            uint32_t lo_word = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int code = static_cast<int>(values8[j]);
                lo_word |= (static_cast<uint32_t>(code) & 0xFu) << (4 * j);
                hi_word |= (static_cast<uint32_t>(code >> 4) & 0xFu) << (4 * j);
            }
            *reinterpret_cast<uint32_t*>(codes_hi + g * 128 + lane * 4) = hi_word;
            *reinterpret_cast<uint32_t*>(codes_lo + g * 128 + lane * 4) = lo_word;
        }
    }
}

__global__ void quantize_fused_test_kernel(const float* __restrict__ x, int cols,
                                          uint16_t* __restrict__ scale_bits,
                                          int8_t* __restrict__ codes, int32_t* __restrict__ sums,
                                          int8_t* __restrict__ codes_hi,
                                          int8_t* __restrict__ codes_lo) {
    const int64_t row = blockIdx.x;
    __shared__ float scratch[kNormThreads];
    quantize_row_after_fill<kNormThreads>(x + row * cols, cols, scale_bits + row,
                                          codes + row * cols, sums + row * (cols / 256),
                                          codes_hi != nullptr ? codes_hi + row * (cols / 2)
                                                              : nullptr,
                                          codes_lo != nullptr ? codes_lo + row * (cols / 2)
                                                              : nullptr,
                                          scratch, true);
}

template <int Threads>
__global__ void rmsnorm_quantize_kernel(const float* __restrict__ x,
                                        const float* __restrict__ weight, int cols, float eps,
                                        float post_scale, float* __restrict__ out,
                                        uint16_t* __restrict__ scale_bits,
                                        int8_t* __restrict__ codes, int32_t* __restrict__ sums,
                                        int8_t* __restrict__ codes_hi,
                                        int8_t* __restrict__ codes_lo) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + row * cols;
    __shared__ float scratch[Threads];
    // The RMS sum keeps the original 256-lane reduction order: its float
    // rounding is part of the lossless contract. The wider block only speeds
    // up the elementwise passes that follow.
    if (tid < kNormThreads) {
        float sum = 0.0f;
        for (int i = tid; i < cols; i += kNormThreads) sum += src[i] * src[i];
        scratch[tid] = sum;
    }
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(scratch[0] / static_cast<float>(cols) + eps) * post_scale;
    float* dst = out + row * cols;
    if (weight != nullptr) {
        if (cols % 4 == 0) {
            const int vecs = cols / 4;
            const auto* sv = reinterpret_cast<const float4*>(src);
            const auto* wv = reinterpret_cast<const float4*>(weight);
            auto* dv = reinterpret_cast<float4*>(dst);
            for (int i = tid; i < vecs; i += Threads) {
                const float4 s4 = sv[i];
                const float4 w4 = wv[i];
                dv[i] = make_float4(s4.x * scale * (1.0f + w4.x), s4.y * scale * (1.0f + w4.y),
                                    s4.z * scale * (1.0f + w4.z), s4.w * scale * (1.0f + w4.w));
            }
        } else {
            for (int i = tid; i < cols; i += Threads) {
                dst[i] = src[i] * scale * (1.0f + weight[i]);
            }
        }
    } else {
        if (cols % 4 == 0) {
            const int vecs = cols / 4;
            const auto* sv = reinterpret_cast<const float4*>(src);
            auto* dv = reinterpret_cast<float4*>(dst);
            for (int i = tid; i < vecs; i += Threads) {
                const float4 s4 = sv[i];
                dv[i] = make_float4(s4.x * scale, s4.y * scale, s4.z * scale, s4.w * scale);
            }
        } else {
            for (int i = tid; i < cols; i += Threads) dst[i] = src[i] * scale;
        }
    }
    quantize_row_after_fill<Threads>(dst, cols, scale_bits + row, codes + row * cols,
                            sums + row * (cols / 256),
                            codes_hi != nullptr ? codes_hi + row * (cols / 2) : nullptr,
                            codes_lo != nullptr ? codes_lo + row * (cols / 2) : nullptr, scratch,
                            true);
}

template <int Threads>
__global__ void rmsnorm_add_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                   int cols, float eps, float post_scale, float* __restrict__ dst) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + row * cols;
    __shared__ float scratch[Threads];
    // The RMS sum keeps the original 256-lane reduction order: its float
    // rounding is part of the lossless contract. The wider block only speeds
    // up the elementwise passes that follow.
    if (tid < kNormThreads) {
        float sum = 0.0f;
        for (int i = tid; i < cols; i += kNormThreads) sum += src[i] * src[i];
        scratch[tid] = sum;
    }
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(scratch[0] / static_cast<float>(cols) + eps) * post_scale;
    float* out = dst + row * cols;
    if (weight != nullptr) {
        if (cols % 4 == 0) {
            const int vecs = cols / 4;
            const auto* sv = reinterpret_cast<const float4*>(src);
            const auto* wv = reinterpret_cast<const float4*>(weight);
            auto* dv = reinterpret_cast<float4*>(out);
            for (int i = tid; i < vecs; i += Threads) {
                const float4 s4 = sv[i];
                const float4 w4 = wv[i];
                const float4 d4 = dv[i];
                dv[i] = make_float4(d4.x + s4.x * scale * (1.0f + w4.x),
                                    d4.y + s4.y * scale * (1.0f + w4.y),
                                    d4.z + s4.z * scale * (1.0f + w4.z),
                                    d4.w + s4.w * scale * (1.0f + w4.w));
            }
        } else {
            for (int i = tid; i < cols; i += Threads) {
                out[i] += src[i] * scale * (1.0f + weight[i]);
            }
        }
    } else {
        if (cols % 4 == 0) {
            const int vecs = cols / 4;
            const auto* sv = reinterpret_cast<const float4*>(src);
            auto* dv = reinterpret_cast<float4*>(out);
            for (int i = tid; i < vecs; i += Threads) {
                const float4 s4 = sv[i];
                const float4 d4 = dv[i];
                dv[i] = make_float4(d4.x + s4.x * scale, d4.y + s4.y * scale,
                                    d4.z + s4.z * scale, d4.w + s4.w * scale);
            }
        } else {
            for (int i = tid; i < cols; i += Threads) out[i] += src[i] * scale;
        }
    }
}

template <int Threads>
__global__ void gating_quantize_kernel(float* __restrict__ attn, const float* __restrict__ gate,
                                       int cols, uint16_t* __restrict__ scale_bits,
                                       int8_t* __restrict__ codes, int32_t* __restrict__ sums,
                                       int8_t* __restrict__ codes_hi,
                                       int8_t* __restrict__ codes_lo) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    float* dst = attn + row * cols;
    const float* g = gate + row * cols;
    for (int i = tid; i < cols; i += Threads) {
        dst[i] *= 1.0f / (1.0f + expf(-g[i]));
    }
    __shared__ float scratch[Threads];
    quantize_row_after_fill<Threads>(dst, cols, scale_bits + row, codes + row * cols,
                            sums + row * (cols / 256),
                            codes_hi != nullptr ? codes_hi + row * (cols / 2) : nullptr,
                            codes_lo != nullptr ? codes_lo + row * (cols / 2) : nullptr, scratch,
                            true);
}

template <int Threads>
__global__ void swiglu_quantize_kernel(float* __restrict__ gate, const float* __restrict__ up,
                                       int cols, uint16_t* __restrict__ scale_bits,
                                       int8_t* __restrict__ codes, int32_t* __restrict__ sums,
                                       int8_t* __restrict__ codes_hi,
                                       int8_t* __restrict__ codes_lo) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    float* dst = gate + row * cols;
    const float* u = up + row * cols;
    for (int i = tid; i < cols; i += Threads) {
        const float g = dst[i];
        dst[i] = (g / (1.0f + expf(-g))) * u[i];
    }
    __shared__ float scratch[Threads];
    quantize_row_after_fill<Threads>(dst, cols, scale_bits + row, codes + row * cols,
                            sums + row * (cols / 256),
                            codes_hi != nullptr ? codes_hi + row * (cols / 2) : nullptr,
                            codes_lo != nullptr ? codes_lo + row * (cols / 2) : nullptr, scratch,
                            true);
}

static void launch_rmsnorm_quantize(hipStream_t stream, int64_t rows, bool wide,
                                    const float* x, const float* weight, int cols, float eps,
                                    float post_scale, float* out, uint16_t* scale_bits,
                                    int8_t* codes, int32_t* sums, int8_t* codes_hi,
                                    int8_t* codes_lo) {
    if (wide) {
        rmsnorm_quantize_kernel<kRowThreads><<<static_cast<unsigned>(rows), kRowThreads, 0,
                                               stream>>>(x, weight, cols, eps, post_scale, out,
                                                         scale_bits, codes, sums, codes_hi,
                                                         codes_lo);
    } else {
        rmsnorm_quantize_kernel<kNormThreads><<<static_cast<unsigned>(rows), kNormThreads, 0,
                                                stream>>>(x, weight, cols, eps, post_scale, out,
                                                          scale_bits, codes, sums, codes_hi,
                                                          codes_lo);
    }
}

static void launch_rmsnorm_add(hipStream_t stream, int64_t rows, bool wide, const float* x,
                               const float* weight, int cols, float eps, float post_scale,
                               float* dst) {
    if (wide) {
        rmsnorm_add_kernel<kRowThreads><<<static_cast<unsigned>(rows), kRowThreads, 0, stream>>>(
            x, weight, cols, eps, post_scale, dst);
    } else {
        rmsnorm_add_kernel<kNormThreads><<<static_cast<unsigned>(rows), kNormThreads, 0, stream>>>(
            x, weight, cols, eps, post_scale, dst);
    }
}

static void launch_gating_quantize(hipStream_t stream, int64_t rows, bool wide, float* attn,
                                   const float* gate, int cols, uint16_t* scale_bits,
                                   int8_t* codes, int32_t* sums, int8_t* codes_hi,
                                   int8_t* codes_lo) {
    if (wide) {
        gating_quantize_kernel<kRowThreads><<<static_cast<unsigned>(rows), kRowThreads, 0,
                                              stream>>>(attn, gate, cols, scale_bits, codes, sums,
                                                        codes_hi, codes_lo);
    } else {
        gating_quantize_kernel<kNormThreads><<<static_cast<unsigned>(rows), kNormThreads, 0,
                                               stream>>>(attn, gate, cols, scale_bits, codes, sums,
                                                         codes_hi, codes_lo);
    }
}

static void launch_swiglu_quantize(hipStream_t stream, int64_t rows, bool wide, float* gate,
                                   const float* up, int cols, uint16_t* scale_bits,
                                   int8_t* codes, int32_t* sums, int8_t* codes_hi,
                                   int8_t* codes_lo) {
    if (wide) {
        swiglu_quantize_kernel<kRowThreads><<<static_cast<unsigned>(rows), kRowThreads, 0,
                                              stream>>>(gate, up, cols, scale_bits, codes, sums,
                                                        codes_hi, codes_lo);
    } else {
        swiglu_quantize_kernel<kNormThreads><<<static_cast<unsigned>(rows), kNormThreads, 0,
                                               stream>>>(gate, up, cols, scale_bits, codes, sums,
                                                         codes_hi, codes_lo);
    }
}

#include "pclq_epilogue.hpp"

__global__ void qk_rmsnorm_kernel(float* __restrict__ q, float* __restrict__ k, int64_t rows_q,
                                  int64_t rows_k, int cols, float eps, float q_scale,
                                  float k_scale) {
    (void)rows_k;
    const int64_t block = blockIdx.x;
    float* base = nullptr;
    int64_t row = 0;
    float post = 1.0f;
    if (block < rows_q) {
        base = q;
        row = block;
        post = q_scale;
    } else {
        base = k;
        row = block - rows_q;
        post = k_scale;
    }
    const int tid = threadIdx.x;
    float* src = base + row * cols;
    float sum = 0.0f;
    for (int i = tid; i < cols; i += kNormThreads) sum += src[i] * src[i];
    __shared__ float scratch[kNormThreads];
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(scratch[0] / static_cast<float>(cols) + eps) * post;
    for (int i = tid; i < cols; i += kNormThreads) src[i] *= scale;
}

template <bool DevicePosition>
__global__ void qk_rope_kernel(float* __restrict__ q, float* __restrict__ k, int64_t rows_q,
                               int64_t rows_k, int64_t q_heads, int64_t k_heads, int head_dim,
                               int64_t start_position, const int64_t* __restrict__ position_dev,
                               float theta) {
    (void)rows_k;
    const int64_t block = blockIdx.x;
    const int64_t q_blocks = rows_q;
    float* base = nullptr;
    int64_t row = 0;
    int64_t head = 0;
    int64_t heads = 0;
    if (block < q_blocks) {
        base = q;
        heads = q_heads;
        row = block / q_heads;
        head = block % q_heads;
    } else {
        const int64_t r = block - q_blocks;
        base = k;
        heads = k_heads;
        row = r / k_heads;
        head = r % k_heads;
    }
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    const int lane = threadIdx.x;
    float* ptr = base + (row * heads + head) * head_dim;
    const int half = head_dim / 2;
    const float position = static_cast<float>(start + row);
    for (int d = lane; d < half; d += 32) {
        const float exponent = static_cast<float>(2 * d) / static_cast<float>(head_dim);
        const float angle = position * expf(-exponent * logf(theta));
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float x1 = ptr[d];
        const float x2 = ptr[d + half];
        ptr[d] = x1 * c - x2 * s;
        ptr[d + half] = x2 * c + x1 * s;
    }
}

__global__ void finalize_logits_kernel(float* __restrict__ logits, int64_t count, float multiplier,
                                       float softcap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = logits[i] * multiplier;
        if (softcap > 0.0f) value = softcap * tanhf(value / softcap);
        logits[i] = value;
    }
}

// ---------------------------------------------------------------------------
// KV cache kernels
// ---------------------------------------------------------------------------
template <bool DevicePosition>
__global__ void kv_store_swa_kernel(uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                    const float* __restrict__ k, const float* __restrict__ v,
                                    int kv_heads, int head_dim, int ring, int64_t start_position,
                                    const int64_t* __restrict__ position_dev, int64_t tokens) {
    (void)tokens;
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    const int64_t t = blockIdx.x;
    const int h = blockIdx.y;
    const int64_t position = start + t;
    const int64_t slot = position % ring;
    const int64_t dst = (static_cast<int64_t>(h) * ring + slot) * head_dim;
    const int64_t src = (t * kv_heads + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst + d] = f32_to_bf16_bits(k[src + d]);
        v_cache[dst + d] = f32_to_bf16_bits(v[src + d]);
    }
}

// gs32 fractional_q4 KV quantization, one wave per 32-element group.
template <bool DevicePosition>
__global__ void kv_store_global_kernel(uint8_t* __restrict__ k_packed,
                                       uint8_t* __restrict__ v_packed,
                                       uint16_t* __restrict__ k_scale,
                                       uint16_t* __restrict__ k_offset,
                                       uint16_t* __restrict__ v_scale,
                                       uint16_t* __restrict__ v_offset,
                                       const float* __restrict__ k, const float* __restrict__ v,
                                       int kv_heads, int head_dim, int64_t capacity,
                                       int64_t start_position,
                                       const int64_t* __restrict__ position_dev, int64_t tokens) {
    (void)tokens;
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    const int64_t t = blockIdx.x;
    const int h = blockIdx.y;
    const int64_t position = start + t;
    const int lane = threadIdx.x & 31;
    const int group = threadIdx.x >> 5;
    const int groups = head_dim / 32;
    if (group >= groups) return;
    const int64_t src = (t * kv_heads + h) * head_dim + group * 32;
    const int64_t packed_base = ((static_cast<int64_t>(h) * capacity + position) * (head_dim / 2)) +
                                group * 16;
    const int64_t param_index = (static_cast<int64_t>(h) * capacity + position) * groups + group;

    const float kx = k[src + lane];
    const float vx = v[src + lane];

    const float k_hi = wave_max_f32(kx);
    const float k_lo = wave_min_f32(kx);
    const float k_span = k_hi > k_lo ? k_hi - k_lo : fabsf(k_hi);
    const float k_s = f16_to_f32(f32_to_f16_bits(fmaxf(k_span / 15.0f, 0x1p-24f)));
    const float k_o = f16_to_f32(f32_to_f16_bits(k_lo / k_s));
    int kq = static_cast<int>(rintf(kx / k_s - k_o));
    kq = min(max(kq, 0), 15);

    const float v_hi = wave_max_f32(vx);
    const float v_lo = wave_min_f32(vx);
    const float v_span = v_hi > v_lo ? v_hi - v_lo : fabsf(v_hi);
    const float v_s = f16_to_f32(f32_to_f16_bits(fmaxf(v_span / 15.0f, 0x1p-24f)));
    const float v_o = f16_to_f32(f32_to_f16_bits(v_lo / v_s));
    int vq = static_cast<int>(rintf(vx / v_s - v_o));
    vq = min(max(vq, 0), 15);

    const int k_other = __shfl_xor(kq, 1);
    const int v_other = __shfl_xor(vq, 1);
    if ((lane & 1) == 0) {
        k_packed[packed_base + lane / 2] = static_cast<uint8_t>(kq | (k_other << 4));
        v_packed[packed_base + lane / 2] = static_cast<uint8_t>(vq | (v_other << 4));
    }
    if (lane == 0) {
        k_scale[param_index] = f32_to_f16_bits(k_s);
        k_offset[param_index] = f32_to_f16_bits(k_o);
        v_scale[param_index] = f32_to_f16_bits(v_s);
        v_offset[param_index] = f32_to_f16_bits(v_o);
    }
}

// Causal attention, one wave per (query token, Q head). Each lane owns
// head_dim/32 (<= 4) contiguous dimensions.
template <bool Global, bool DevicePosition>
__global__ void attention_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_swa,
                                 const uint16_t* __restrict__ v_swa,
                                 const uint8_t* __restrict__ k_packed,
                                 const uint8_t* __restrict__ v_packed,
                                 const uint16_t* __restrict__ k_scale,
                                 const uint16_t* __restrict__ k_offset,
                                 const uint16_t* __restrict__ v_scale,
                                 const uint16_t* __restrict__ v_offset, int q_heads, int kv_heads,
                                 int head_dim, int window, int ring, int64_t capacity,
                                 int64_t start_position, const int64_t* __restrict__ position_dev,
                                 int64_t tokens, float* __restrict__ out) {
    (void)tokens;
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    // kAttnSplits waves cooperate on one (token, q head) row: each wave runs the
    // online softmax over a contiguous slice of the key range, then wave 0 merges
    // the partial (max, sum, accumulator) triples. A single wave per row would
    // leave the CU idle because the softmax recurrence is strictly serial.
    __shared__ float s_m[kAttnSplits];
    __shared__ float s_l[kAttnSplits];
    __shared__ float s_acc[kAttnSplits][32][4];

    const int64_t t = blockIdx.x;
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int dims = head_dim / 32;
    const int d0 = lane * dims;
    const int64_t position = start + t;
    const int kvh = qh / (q_heads / kv_heads);
    const float* qrow = q + (t * q_heads + qh) * head_dim;
    const float inv_scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    float qreg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qreg[j] = j < dims ? qrow[d0 + j] : 0.0f;

    const int64_t first = Global ? 0 : (position - window + 1 > 0 ? position - window + 1 : 0);
    const int groups = head_dim / 32;
    const int group = d0 / 32;
    const int group_offset = d0 % 32;

    const int64_t keys = position - first + 1;
    const int64_t chunk = (keys + kAttnSplits - 1) / kAttnSplits;
    const int64_t begin = first + wave * chunk;
    const int64_t last_key = first + (wave + 1) * chunk;
    const int64_t end = last_key < position + 1 ? last_key : position + 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -3.4028234663852886e+38f;
    float l = 0.0f;

    // Walk the key range with running pointers: a modulo (ring) or an extra
    // multiply (capacity) per key costs more than the dequantisation it feeds.
    const uint8_t* kp = nullptr;
    const uint8_t* vp = nullptr;
    const uint16_t* krow = nullptr;
    const uint16_t* vrow = nullptr;
    int64_t param = 0;
    int64_t slot = 0;
    if (Global) {
        const int64_t row = static_cast<int64_t>(kvh) * capacity + begin;
        kp = k_packed + row * (head_dim / 2) + group * 16 + group_offset / 2;
        vp = v_packed + row * (head_dim / 2) + group * 16 + group_offset / 2;
        param = row * groups + group;
    } else {
        slot = begin % ring;
        const int64_t base = (static_cast<int64_t>(kvh) * ring + slot) * head_dim + d0;
        krow = k_swa + base;
        vrow = v_swa + base;
    }

    for (int64_t p = begin; p < end; ++p) {
        float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (Global) {
            const float ks = f16_to_f32(k_scale[param]);
            const float ko = f16_to_f32(k_offset[param]);
            const float vs = f16_to_f32(v_scale[param]);
            const float vo = f16_to_f32(v_offset[param]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < dims) {
                    const uint8_t kb = kp[j >> 1];
                    const uint8_t vb = vp[j >> 1];
                    const int kc = (j & 1) ? (kb >> 4) : (kb & 0x0Fu);
                    const int vc = (j & 1) ? (vb >> 4) : (vb & 0x0Fu);
                    kreg[j] = (static_cast<float>(kc) + ko) * ks;
                    vreg[j] = (static_cast<float>(vc) + vo) * vs;
                }
            }
            kp += head_dim / 2;
            vp += head_dim / 2;
            param += groups;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < dims) {
                    kreg[j] = bf16_to_f32(krow[j]);
                    vreg[j] = bf16_to_f32(vrow[j]);
                }
            }
            krow += head_dim;
            vrow += head_dim;
            if (++slot == ring) {
                slot = 0;
                krow -= ring * head_dim;
                vrow -= ring * head_dim;
            }
        }
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot += qreg[j] * kreg[j];
        dot = wave_sum_f32(dot);
        const float score = dot * inv_scale;
        // The rescale branch is the common case for the other path: with
        // expf(0) == 1.0f both forms are the same float operations, but this way
        // one expf and the rescale of the accumulator are skipped whenever the
        // running maximum does not move.
        if (score > m) {
            const float alpha = expf(m - score);
            m = score;
            l = l * alpha + 1.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = acc[j] * alpha + vreg[j];
        } else {
            const float p_weight = expf(score - m);
            l += p_weight;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = acc[j] + p_weight * vreg[j];
        }
    }

    if (lane == 0) {
        s_m[wave] = m;
        s_l[wave] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) s_acc[wave][lane][j] = acc[j];
    __syncthreads();

    if (wave != 0) return;
    float m_all = s_m[0];
#pragma unroll
    for (int w = 1; w < kAttnSplits; ++w) m_all = fmaxf(m_all, s_m[w]);
    float l_all = 0.0f;
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kAttnSplits; ++w) {
        const float weight = expf(s_m[w] - m_all);
        l_all += s_l[w] * weight;
#pragma unroll
        for (int j = 0; j < 4; ++j) total[j] += s_acc[w][lane][j] * weight;
    }
    const float inv_l = 1.0f / l_all;
    float* dst = out + (t * q_heads + qh) * head_dim + d0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < dims) dst[j] = total[j] * inv_l;
    }
}

// Two Q heads per block: they share the same KV head and the same causal key
// range, so the packed K/V load and INT4 dequantisation is done once and reused
// for both heads. Each head keeps its own online-softmax state and merge order,
// so the result is bit-identical to the one-head kernel.
template <int Heads, bool Global, bool DevicePosition>
__global__ void attention_kernel_n(const float* __restrict__ q,
                                    const uint16_t* __restrict__ k_swa,
                                    const uint16_t* __restrict__ v_swa,
                                    const uint8_t* __restrict__ k_packed,
                                    const uint8_t* __restrict__ v_packed,
                                    const uint16_t* __restrict__ k_scale,
                                    const uint16_t* __restrict__ k_offset,
                                    const uint16_t* __restrict__ v_scale,
                                    const uint16_t* __restrict__ v_offset, int q_heads,
                                    int kv_heads, int head_dim, int window, int ring,
                                    int64_t capacity, int64_t start_position,
                                    const int64_t* __restrict__ position_dev, int64_t tokens,
                                    float* __restrict__ out) {
    (void)tokens;
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    __shared__ float s_m[Heads][kAttnSplits];
    __shared__ float s_l[Heads][kAttnSplits];
    __shared__ float s_acc[Heads][kAttnSplits][32][4];

    const int64_t t = blockIdx.x;
    const int qh0 = blockIdx.y * Heads;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int dims = head_dim / 32;
    const int d0 = lane * dims;
    const int64_t position = start + t;
    const int kvh = qh0 / (q_heads / kv_heads);
    const float inv_scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    float qreg[Heads][4];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const float* qrow = q + (t * q_heads + qh0 + h) * head_dim;
#pragma unroll
        for (int j = 0; j < 4; ++j) qreg[h][j] = j < dims ? qrow[d0 + j] : 0.0f;
    }

    const int64_t first = Global ? 0 : (position - window + 1 > 0 ? position - window + 1 : 0);
    const int groups = head_dim / 32;
    const int group = d0 / 32;
    const int group_offset = d0 % 32;

    const int64_t keys = position - first + 1;
    const int64_t chunk = (keys + kAttnSplits - 1) / kAttnSplits;
    const int64_t begin = first + wave * chunk;
    const int64_t last_key = first + (wave + 1) * chunk;
    const int64_t end = last_key < position + 1 ? last_key : position + 1;

    float acc[Heads][4] = {};
    float m[Heads];
    float l[Heads];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        m[h] = -3.4028234663852886e+38f;
        l[h] = 0.0f;
    }

    const uint8_t* kp = nullptr;
    const uint8_t* vp = nullptr;
    const uint16_t* krow = nullptr;
    const uint16_t* vrow = nullptr;
    int64_t param = 0;
    int64_t slot = 0;
    if (Global) {
        const int64_t row = static_cast<int64_t>(kvh) * capacity + begin;
        kp = k_packed + row * (head_dim / 2) + group * 16 + group_offset / 2;
        vp = v_packed + row * (head_dim / 2) + group * 16 + group_offset / 2;
        param = row * groups + group;
    } else {
        slot = begin % ring;
        const int64_t base = (static_cast<int64_t>(kvh) * ring + slot) * head_dim + d0;
        krow = k_swa + base;
        vrow = v_swa + base;
    }

    for (int64_t p = begin; p < end; ++p) {
        float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (Global) {
            const float ks = f16_to_f32(k_scale[param]);
            const float ko = f16_to_f32(k_offset[param]);
            const float vs = f16_to_f32(v_scale[param]);
            const float vo = f16_to_f32(v_offset[param]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < dims) {
                    const uint8_t kb = kp[j >> 1];
                    const uint8_t vb = vp[j >> 1];
                    const int kc = (j & 1) ? (kb >> 4) : (kb & 0x0Fu);
                    const int vc = (j & 1) ? (vb >> 4) : (vb & 0x0Fu);
                    kreg[j] = (static_cast<float>(kc) + ko) * ks;
                    vreg[j] = (static_cast<float>(vc) + vo) * vs;
                }
            }
            kp += head_dim / 2;
            vp += head_dim / 2;
            param += groups;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < dims) {
                    kreg[j] = bf16_to_f32(krow[j]);
                    vreg[j] = bf16_to_f32(vrow[j]);
                }
            }
            krow += head_dim;
            vrow += head_dim;
            if (++slot == ring) {
                slot = 0;
                krow -= ring * head_dim;
                vrow -= ring * head_dim;
            }
        }
        float dot[Heads] = {};
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dot[h] += qreg[h][j] * kreg[j];
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) dot[h] = wave_sum_f32(dot[h]);
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            const float score = dot[h] * inv_scale;
            if (score > m[h]) {
                const float alpha = expf(m[h] - score);
                m[h] = score;
                l[h] = l[h] * alpha + 1.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[h][j] = acc[h][j] * alpha + vreg[j];
            } else {
                const float p_weight = expf(score - m[h]);
                l[h] += p_weight;
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[h][j] = acc[h][j] + p_weight * vreg[j];
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            s_m[h][wave] = m[h];
            s_l[h][wave] = l[h];
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s_acc[h][wave][lane][j] = acc[h][j];
    }
    __syncthreads();

    if (wave != 0) return;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        float m_all = s_m[h][0];
#pragma unroll
        for (int w = 1; w < kAttnSplits; ++w) m_all = fmaxf(m_all, s_m[h][w]);
        float l_all = 0.0f;
        float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < kAttnSplits; ++w) {
            const float weight = expf(s_m[h][w] - m_all);
            l_all += s_l[h][w] * weight;
#pragma unroll
            for (int j = 0; j < 4; ++j) total[j] += s_acc[h][w][lane][j] * weight;
        }
        const float inv_l = 1.0f / l_all;
        float* dst = out + (t * q_heads + qh0 + h) * head_dim + d0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < dims) dst[j] = total[j] * inv_l;
        }
    }
}

// A dot product is already broadcast across a wave. Evaluate the online
// softmax once per (key, head) in each 16-lane row. Prefix maxima give the
// exact previous maximum for each key. The value and denominator updates
// still run serially, in the same order as in one-token attention.
struct SoftmaxWeights {
    float previous;
    float current;
};

template <int Keys, int Heads>
__device__ __forceinline__ SoftmaxWeights attention_weights(
    const float (&dots)[Keys][Heads], float (&maximum)[Heads], float inv_scale, int lane) {
    static_assert(Keys > 0 && Heads > 0 && Keys * Heads <= 16);
    static_assert(((Keys * Heads) & (Keys * Heads - 1)) == 0);
    constexpr int group = Keys * Heads;
    const int slot = lane % group;
    float dot = 0.0f;
    float before = 0.0f;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        before = slot / Keys == h ? maximum[h] : before;
#pragma unroll
        for (int i = 0; i < Keys; ++i)
            dot = slot == h * Keys + i ? dots[i][h] : dot;
    }
    const float score = dot * inv_scale;
    float high = fmaxf(before, score);
    if constexpr (Keys > 1) {
#pragma unroll
        for (int offset = 1; offset < Keys; offset *= 2)
            high = fmaxf(high, __shfl_up(high, offset, Keys));
        const float prev = __shfl_up(high, 1, Keys);
        if (slot % Keys != 0) before = prev;
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h)
        maximum[h] = __shfl(high, h * Keys + Keys - 1, group);
    const float diff = score - before;
    const float factor = expf(-fabsf(diff));
    return {diff > 0.0f ? factor : 1.0f, diff > 0.0f ? 1.0f : factor};
}

// Head dimension 128, with the same split boundaries and online softmax
// as attention_kernel and attention_kernel_n. Issue several independent
// KV loads and dot products before advancing the recurrence in key order.
// A single decode row needs more independent work per wave. Prefill
// instead shares each key and value between neighbouring heads.
template <int Heads, bool Global>
__global__ void attention_vectors(const float* __restrict__ q,
                                  const uint16_t* __restrict__ k_swa,
                                  const uint16_t* __restrict__ v_swa,
                                  const uint8_t* __restrict__ k_packed,
                                  const uint8_t* __restrict__ v_packed,
                                  const uint16_t* __restrict__ k_scale,
                                  const uint16_t* __restrict__ k_offset,
                                  const uint16_t* __restrict__ v_scale,
                                  const uint16_t* __restrict__ v_offset, int q_heads,
                                  int kv_heads, int window, int ring, int64_t capacity,
                                  int64_t start_position, const int64_t* __restrict__ position_dev,
                                  float* __restrict__ out) {
    constexpr int Unroll = Heads == 1 ? 16 : Heads == 8 ? 2 : 4;
    const int64_t start = position_dev ? *position_dev : start_position;
    __shared__ float s_m[Heads][kAttnSplits];
    __shared__ float s_l[Heads][kAttnSplits];
    __shared__ float s_acc[Heads][kAttnSplits][32][4];

    const int64_t t = blockIdx.x;
    const int qh0 = blockIdx.y * Heads;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    constexpr int head_dim = 128, dims = 4;
    const int d0 = lane * dims;
    const int64_t position = start + t;
    const int kvh = qh0 / (q_heads / kv_heads);
    const float inv_scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    float qreg[Heads][4];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        const float* qrow = q + (t * q_heads + qh0 + h) * head_dim;
#pragma unroll
        for (int j = 0; j < 4; ++j) qreg[h][j] = qrow[d0 + j];
    }

    const int64_t first = Global || position < window ? 0 : position - window + 1;
    const int group = d0 / 32;

    const int64_t keys = position - first + 1;
    const int64_t chunk = (keys + kAttnSplits - 1) / kAttnSplits;
    const int64_t begin = first + wave * chunk;
    const int64_t last_key = first + (wave + 1) * chunk;
    const int64_t end = last_key < position + 1 ? last_key : position + 1;

    float acc[Heads][4] = {};
    float m[Heads];
    float l[Heads];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        m[h] = -3.4028234663852886e+38f;
        l[h] = 0.0f;
    }

    const int64_t base = static_cast<int64_t>(kvh) * (Global ? capacity : ring);
    int64_t slot = Global ? begin : begin % ring;
    for (int64_t p = begin; p < end;) {
        auto batch = [&]<int Count>() {
            float k[Count][4], v[Count][4];
#pragma unroll
            for (int i = 0; i < Count; ++i) {
                const int64_t row = base + slot;
                if constexpr (Global) {
                    int64_t param = row * 4 + group;
                    float ks = f16_to_f32(k_scale[param]), ko = f16_to_f32(k_offset[param]);
                    float vs = f16_to_f32(v_scale[param]), vo = f16_to_f32(v_offset[param]);
                    uint16_t kb, vb;
                    __builtin_memcpy(&kb, k_packed + row * 64 + lane * 2, 2);
                    __builtin_memcpy(&vb, v_packed + row * 64 + lane * 2, 2);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        k[i][j] = (static_cast<float>(kb >> (j * 4) & 15) + ko) * ks;
                        v[i][j] = (static_cast<float>(vb >> (j * 4) & 15) + vo) * vs;
                    }
                } else {
                    ushort4 kb, vb;
                    __builtin_memcpy(&kb, k_swa + row * 128 + d0, 8);
                    __builtin_memcpy(&vb, v_swa + row * 128 + d0, 8);
                    k[i][0] = bf16_to_f32(kb.x);
                    k[i][1] = bf16_to_f32(kb.y);
                    k[i][2] = bf16_to_f32(kb.z);
                    k[i][3] = bf16_to_f32(kb.w);
                    v[i][0] = bf16_to_f32(vb.x);
                    v[i][1] = bf16_to_f32(vb.y);
                    v[i][2] = bf16_to_f32(vb.z);
                    v[i][3] = bf16_to_f32(vb.w);
                }
                ++slot;
                if (!Global && slot == ring) slot = 0;
            }
            float dot[Count][Heads]{};
#pragma unroll
            for (int i = 0; i < Count; ++i) {
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][h] += qreg[h][j] * k[i][j];
                    dot[i][h] = uka::rdna::xor_sum32(dot[i][h]);
                }
            }
            if constexpr (Heads == 8) {
                // Two keys for each of eight heads fill a DPP row.
                const auto weights = attention_weights(dot, m, inv_scale, lane);
#pragma unroll
                for (int i = 0; i < Count; ++i) {
#pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        const int src = h * Count + i;
                        const float a = __shfl(weights.previous, src, 16);
                        const float b = __shfl(weights.current, src, 16);
                        if (a != 1.0f) {
                            l[h] = l[h] * a + 1.0f;
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[h][j] = acc[h][j] * a + v[i][j];
                        } else {
                            l[h] += b;
#pragma unroll
                            for (int j = 0; j < 4; ++j) acc[h][j] += b * v[i][j];
                        }
                    }
                }
                return;
            }
#pragma unroll
            for (int i = 0; i < Count; ++i) {
#pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    const float score = dot[i][h] * inv_scale;
                    if constexpr (Heads == 1) {
                        // One expf as before. A factor of one preserves each
                        // unscaled term, avoiding a branch for every key.
                        bool update = score > m[h];
                        float e = expf(update ? m[h] - score : score - m[h]);
                        m[h] = update ? score : m[h];
                        float a = update ? e : 1.0f, b = update ? 1.0f : e;
                        l[h] = l[h] * a + b;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[h][j] = acc[h][j] * a + b * v[i][j];
                    } else if (score > m[h]) {
                        const float alpha = expf(m[h] - score);
                        m[h] = score;
                        l[h] = l[h] * alpha + 1.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[h][j] = acc[h][j] * alpha + v[i][j];
                    } else {
                        const float pw = expf(score - m[h]);
                        l[h] += pw;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[h][j] = acc[h][j] + pw * v[i][j];
                    }
                }
            }
        };
        if (end - p >= Unroll) {
            batch.template operator()<Unroll>();
            p += Unroll;
        } else {
            batch.template operator()<1>();
            ++p;
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            s_m[h][wave] = m[h];
            s_l[h][wave] = l[h];
        }
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s_acc[h][wave][lane][j] = acc[h][j];
    }
    __syncthreads();

    if (wave != 0) return;
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        float m_all = s_m[h][0];
#pragma unroll
        for (int w = 1; w < kAttnSplits; ++w) m_all = fmaxf(m_all, s_m[h][w]);
        float l_all = 0.0f;
        float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < kAttnSplits; ++w) {
            const float weight = expf(s_m[h][w] - m_all);
            l_all += s_l[h][w] * weight;
#pragma unroll
            for (int j = 0; j < 4; ++j) total[j] += s_acc[h][w][lane][j] * weight;
        }
        const float inv_l = 1.0f / l_all;
        float* dst = out + (t * q_heads + qh0 + h) * head_dim + d0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j] = total[j] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// Global-layer fast paths: INT4 gs32 KV, head_dim 128.
//
// Both kernels read the same packed KV layout as the scalar reference above and
// dequantise `(code + offset) * scale` in FP32 (split-K) or FP16 (WMMA), so no
// KV row is ever skipped or approximated away; only the order of the online
// softmax reductions changes.
// ---------------------------------------------------------------------------
constexpr int kSplitKvMinCapacity = 8192;
constexpr int kSplitKvMaxSplits = 128;
constexpr int kSplitKvRows = 16;
constexpr int kWmmaPrefillTileKV = 32;
constexpr int kWmmaPrefillMinKeys = 2048;
constexpr int kGlimmerHeadDim = 128;

// Grid-level Split-KV decode / verify attention (FlashDecoding).
// One block per (key split, KV head, query row); the block runs one wave per Q
// head of the GQA group and shares the dequantised K/V tile in LDS. Stage 2
// merges the partial (max, sum, accumulator) triples with the same online
// softmax algebra as the in-block merge of attention_kernel_n.
template <bool DevicePosition, bool EightLane = false, bool Packed = false>
__global__ void attention_global_splitk_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_packed,
    const uint8_t* __restrict__ v_packed, const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ k_offset, const uint16_t* __restrict__ v_scale,
    const uint16_t* __restrict__ v_offset, int q_heads, int kv_heads, int64_t capacity,
    int64_t start_position, const int64_t* __restrict__ position_dev, int tokens,
    bool independent_rows,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l) {
    constexpr int kTile = Packed ? 32 : 16;
    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    const int gqa = q_heads / kv_heads;
    const int split = static_cast<int>(blockIdx.x);
    const int splits = static_cast<int>(gridDim.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int tok = static_cast<int>(blockIdx.z);
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int qh = kvh * gqa + wave;
    const int64_t position = start + tok;
    // Verification must reproduce separate decode calls. Using the end
    // of the entire block here would change the softmax reduction tree
    // for earlier rows when the queries cross a split boundary.
    const int64_t total = independent_rows ? position + 1 : start + tokens;
    const int64_t chunk = (total + splits - 1) / splits;
    const int64_t t_beg = static_cast<int64_t>(split) * chunk;
    int64_t t_end = t_beg + chunk;
    if (t_end > total) t_end = total;
    if (t_end > position + 1) t_end = position + 1;

    const size_t ml_idx = (static_cast<size_t>(split) * tokens + tok) * q_heads + qh;
    if (t_beg >= t_end) {
        if (lane == 0) {
            part_m[ml_idx] = -3.4028234663852886e+38f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ float s_k[kTile][kGlimmerHeadDim];
    __shared__ float s_v[kTile][kGlimmerHeadDim];

    const int dims = kGlimmerHeadDim / 32;
    const int d0 = lane * dims;
    const float* qrow = q + (static_cast<size_t>(tok) * q_heads + qh) * kGlimmerHeadDim;
    const float inv_scale = 1.0f / sqrtf(static_cast<float>(kGlimmerHeadDim));
    float qreg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qreg[j] = qrow[d0 + j];

    // Each octet owns one key. Its lanes take the four float4 fragments
    // formerly owned by lanes i, i+8, i+16 and i+24 of the full wave.
    const int col = (lane & 7) * 4;
    float4 query[4];
    if constexpr (EightLane) {
#pragma unroll
        for (int f = 0; f < 4; ++f)
            query[f] = *reinterpret_cast<const float4*>(qrow + col + 32 * f);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -3.4028234663852886e+38f;
    float l = 0.0f;

    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int64_t kv_row0 = static_cast<int64_t>(kvh) * capacity;

    for (int64_t s0 = t_beg; s0 < t_end; s0 += kTile) {
        const int n = static_cast<int>(t_end - s0 < kTile ? t_end - s0 : kTile);
        // 4 nibbles (2 packed bytes) per thread per matrix; 32 threads cover one
        // 64-byte packed row, so the loads stay coalesced.
        for (int i = tid * 4; i < n * kGlimmerHeadDim; i += threads * 4) {
            const int row = i >> 7;
            const int d = i & (kGlimmerHeadDim - 1);
            const int64_t krow = kv_row0 + s0 + row;
            const int param = static_cast<int>(krow * 4 + (d >> 5));
            const float ks = f16_to_f32(k_scale[param]);
            const float ko = f16_to_f32(k_offset[param]);
            const float vs = f16_to_f32(v_scale[param]);
            const float vo = f16_to_f32(v_offset[param]);
            const uint16_t kb = *reinterpret_cast<const uint16_t*>(
                k_packed + krow * (kGlimmerHeadDim / 2) + (d >> 1));
            const uint16_t vb = *reinterpret_cast<const uint16_t*>(
                v_packed + krow * (kGlimmerHeadDim / 2) + (d >> 1));
            float4 kout;
            float4 vout;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kc = (kb >> (4 * j)) & 0x0Fu;
                const int vc = (vb >> (4 * j)) & 0x0Fu;
                const float kf = (static_cast<float>(kc) + ko) * ks;
                const float vf = (static_cast<float>(vc) + vo) * vs;
                if (j == 0) { kout.x = kf; vout.x = vf; }
                else if (j == 1) { kout.y = kf; vout.y = vf; }
                else if (j == 2) { kout.z = kf; vout.z = vf; }
                else { kout.w = kf; vout.w = vf; }
            }
            *reinterpret_cast<float4*>(&s_k[row][d]) = kout;
            *reinterpret_cast<float4*>(&s_v[row][d]) = vout;
        }
        __syncthreads();

        // Branchless online-softmax update. With e = expf(-|score - m|) both
        // the rescale factor and the new weight come out of one expf, and the
        // compare becomes a select, so the body has no control flow and the
        // next row's LDS reads and dot product can be issued while this row's
        // softmax chain is still in flight. The float operations are the same
        // ones the branchy form performs (p == 1.0f makes the multiply by p
        // exact), so the result is unchanged.
#define UKA_SPLITK_ROW(r)                                                                          \
    {                                                                                              \
        const float4 kreg = *reinterpret_cast<const float4*>(&s_k[r][d0]);                         \
        const float4 vreg = *reinterpret_cast<const float4*>(&s_v[r][d0]);                         \
        float dot = qreg[0] * kreg.x + qreg[1] * kreg.y + qreg[2] * kreg.z + qreg[3] * kreg.w;     \
        dot = Packed ? uka::rdna::xor_sum32(dot) : wave_sum_f32(dot);                              \
        const float score = dot * inv_scale;                                                       \
        const float diff = score - m;                                                              \
        const float e = expf(-fabsf(diff));                                                        \
        const bool up = diff > 0.0f;                                                               \
        const float alpha = up ? e : 1.0f;                                                         \
        const float p_weight = up ? 1.0f : e;                                                      \
        m = up ? score : m;                                                                        \
        l = l * alpha + p_weight;                                                                  \
        acc[0] = acc[0] * alpha + p_weight * vreg.x;                                               \
        acc[1] = acc[1] * alpha + p_weight * vreg.y;                                               \
        acc[2] = acc[2] * alpha + p_weight * vreg.z;                                               \
        acc[3] = acc[3] * alpha + p_weight * vreg.w;                                               \
    }

        if constexpr (Packed) {
            // One wave for each of 16 query heads. Group eight keys from
            // a full 32-key tile. Never pad a partial split.
            if (n == kTile) {
                float maximum[1] = {m};
#pragma unroll 1
                for (int r = 0; r < kTile; r += 8) {
                    float4 values[8];
                    float dots[8][1];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 k = *reinterpret_cast<const float4*>(&s_k[r + i][d0]);
                        values[i] = *reinterpret_cast<const float4*>(&s_v[r + i][d0]);
                        const float dot = qreg[0] * k.x + qreg[1] * k.y +
                                          qreg[2] * k.z + qreg[3] * k.w;
                        dots[i][0] = uka::rdna::xor_sum32(dot);
                    }
                    const auto weights = attention_weights(dots, maximum, inv_scale, lane);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float a = __shfl(weights.previous, i, 8);
                        const float b = __shfl(weights.current, i, 8);
                        l = l * a + b;
                        acc[0] = acc[0] * a + b * values[i].x;
                        acc[1] = acc[1] * a + b * values[i].y;
                        acc[2] = acc[2] * a + b * values[i].z;
                        acc[3] = acc[3] * a + b * values[i].w;
                    }
                }
                m = maximum[0];
            } else {
                for (int r = 0; r < n; ++r) UKA_SPLITK_ROW(r)
            }
        } else if constexpr (EightLane) {
            // Process complete quartets only. The last 0..3 keys use the
            // original wave-wide update, with no padded reads or weights.
            int r = 0;
            for (; r + 4 <= n; r += 4) {
                const int key = lane >> 3;
                float dots[4];
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const float4 k = *reinterpret_cast<const float4*>(&s_k[r + key][col + 32 * f]);
                    const float4 x = query[f];
                    dots[f] = x.x * k.x + x.y * k.y + x.z * k.z + x.w * k.w;
                }
                // Reproduce wave_sum_f32's XOR 16,8 steps locally, then 4,2,1.
                float dot = (dots[0] + dots[2]) + (dots[1] + dots[3]);
#pragma unroll
                for (int delta = 4; delta > 0; delta >>= 1) dot += __shfl_xor(dot, delta, 8);
                const float score = dot * inv_scale;

                // Exclusive prefix max over the four keys gives each octet
                // the running max immediately before its sequential update.
                float prefix = fmaxf(m, score);
                prefix = fmaxf(prefix, __shfl_up(prefix, 8, 32));
                prefix = fmaxf(prefix, __shfl_up(prefix, 16, 32));
                const float prev = __shfl_up(prefix, 8, 32);
                const float diff = score - (key == 0 ? m : prev);
                const float e = expf(-fabsf(diff));
                const float scale = diff > 0.0f ? e : 1.0f;
                const float weight = diff > 0.0f ? 1.0f : e;
                m = __shfl(prefix, 24, 32);

                // Keep V distributed across all 32 lanes and accumulate in
                // key order to preserve rounding, including every rescale.
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float alpha = __shfl(scale, j * 8, 32);
                    const float p = __shfl(weight, j * 8, 32);
                    const float4 v = *reinterpret_cast<const float4*>(&s_v[r + j][d0]);
                    l = l * alpha + p;
                    acc[0] = acc[0] * alpha + p * v.x;
                    acc[1] = acc[1] * alpha + p * v.y;
                    acc[2] = acc[2] * alpha + p * v.z;
                    acc[3] = acc[3] * alpha + p * v.w;
                }
            }
            for (; r < n; ++r) UKA_SPLITK_ROW(r)
        } else if (n == kTile) {
#pragma unroll 4
            for (int r = 0; r < kTile; ++r) UKA_SPLITK_ROW(r)
        } else {
            for (int r = 0; r < n; ++r) UKA_SPLITK_ROW(r)
        }
#undef UKA_SPLITK_ROW
        __syncthreads();
    }

    float* po = part_o + ml_idx * kGlimmerHeadDim + d0;
#pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = acc[j];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

// Stage 2: merge the per-split partials for every (row, Q head).
__global__ void attention_global_splitk_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, int tokens, int q_heads, int splits,
    float* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int d0 = static_cast<int>(threadIdx.x) * 4;
    float m_all = -3.4028234663852886e+38f;
    for (int s = 0; s < splits; ++s) {
        const size_t idx = (static_cast<size_t>(s) * tokens + tok) * q_heads + qh;
        m_all = fmaxf(m_all, part_m[idx]);
    }
    float l_all = 0.0f;
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < splits; ++s) {
        const size_t idx = (static_cast<size_t>(s) * tokens + tok) * q_heads + qh;
        const float ls = part_l[idx];
        if (ls <= 0.0f) continue;
        const float weight = expf(part_m[idx] - m_all);
        l_all += ls * weight;
        const float* po = part_o + idx * kGlimmerHeadDim + d0;
#pragma unroll
        for (int j = 0; j < 4; ++j) total[j] += po[j] * weight;
    }
    const float inv_l = l_all > 0.0f ? 1.0f / l_all : 0.0f;
    float* dst = out + (static_cast<size_t>(tok) * q_heads + qh) * kGlimmerHeadDim + d0;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = total[j] * inv_l;
}

// WMMA FlashAttention-2 prefill for the global layers.
// A block owns 4 Q heads x 16 query rows (64 rows) of one KV head and walks the
// causal key range in 32-key tiles: Q*K^T and P*V run on the RDNA FP16 WMMA
// tiles, the online softmax stays in FP32 (no M x L score buffer is kept).
// Q and K/V are cast to FP16 for the tensor cores; the reference scalar kernel
// remains the gate for the prefill quality checks.
template <bool DevicePosition>
__global__ void attention_global_wmma_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_packed,
    const uint8_t* __restrict__ v_packed, const uint16_t* __restrict__ k_scale,
    const uint16_t* __restrict__ k_offset, const uint16_t* __restrict__ v_scale,
    const uint16_t* __restrict__ v_offset, int q_heads, int kv_heads, int64_t capacity,
    int64_t start_position, const int64_t* __restrict__ position_dev, int64_t tokens,
    float* __restrict__ out) {
    constexpr int kHead = kGlimmerHeadDim;
    constexpr int kTileKV = kWmmaPrefillTileKV;
    constexpr int kPad = 8;
    __shared__ _Float16 s_Q[64][kHead + kPad];
    __shared__ _Float16 s_KV[kTileKV][kHead + kPad];
    __shared__ float s_S[64][kTileKV];
    __shared__ _Float16 s_P[64][kTileKV];
    __shared__ float s_m[64];
    __shared__ float s_l[64];
    __shared__ float s_alpha[64];

    const int64_t start = resolve_position<DevicePosition>(start_position, position_dev);
    const int qh0 = static_cast<int>(blockIdx.x) * 4;
    const int q0 = static_cast<int>(blockIdx.y) * 16;
    const int gqa = q_heads / kv_heads;
    const int kvh = qh0 / gqa;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 1;
    const int wave_k = wave & 1;
    const float inv_scale = 1.0f / sqrtf(static_cast<float>(kHead));

    // Q into LDS, pre-scaled by 1/sqrt(head_dim) and rounded to FP16.
    for (int idx = tid; idx < 64 * (kHead / 4); idx += 256) {
        const int r = idx / (kHead / 4);
        const int c4 = (idx % (kHead / 4)) * 4;
        const int gt = q0 + (r & 15);
        const int qh = qh0 + (r >> 4);
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gt < tokens) {
            qv = *reinterpret_cast<const float4*>(
                q + (static_cast<size_t>(gt) * q_heads + qh) * kHead + c4);
            qv.x *= inv_scale;
            qv.y *= inv_scale;
            qv.z *= inv_scale;
            qv.w *= inv_scale;
        }
        s_Q[r][c4 + 0] = static_cast<_Float16>(qv.x);
        s_Q[r][c4 + 1] = static_cast<_Float16>(qv.y);
        s_Q[r][c4 + 2] = static_cast<_Float16>(qv.z);
        s_Q[r][c4 + 3] = static_cast<_Float16>(qv.w);
    }
    if (tid < 64) {
        s_m[tid] = -3.4028234663852886e+38f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float8 o[4];
    const float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = zero8;

    const int n_q_valid = static_cast<int>(tokens - q0 < 16 ? tokens - q0 : 16);
    const int max_kv = static_cast<int>(start + q0 + n_q_valid);
    const int wn_kv = wave_k * 16 + (lane & 15);
    (void)wn_kv;

    const int64_t kv_row0 = static_cast<int64_t>(kvh) * capacity;
    const uint8_t* kp_base = k_packed + kv_row0 * (kHead / 2);
    const uint8_t* vp_base = v_packed + kv_row0 * (kHead / 2);
    const uint16_t* ks_base = k_scale + kv_row0 * 4;
    const uint16_t* ko_base = k_offset + kv_row0 * 4;
    const uint16_t* vs_base = v_scale + kv_row0 * 4;
    const uint16_t* vo_base = v_offset + kv_row0 * 4;

    for (int kv0 = 0; kv0 < max_kv; kv0 += kTileKV) {
        // A. dequantise K[kv0 .. kv0+31] into s_KV: one thread per 16 dims.
        for (int idx = tid; idx < kTileKV * 8; idx += 256) {
            const int r = idx >> 3;
            const int hg = idx & 7;
            const int ks_pos = kv0 + r;
            if (ks_pos < max_kv) {
                const int param = (kv0 + r) * 4 + (hg >> 1);
                const float s = f16_to_f32(ks_base[param]);
                const float o = f16_to_f32(ko_base[param]);
                const uint2 raw = *reinterpret_cast<const uint2*>(kp_base +
                                                                 static_cast<size_t>(ks_pos) * (kHead / 2) +
                                                                 hg * 8);
                half8 h0;
                half8 h1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0[j] = static_cast<_Float16>((static_cast<float>((raw.x >> (4 * j)) & 0x0Fu) + o) * s);
                    h1[j] = static_cast<_Float16>((static_cast<float>((raw.y >> (4 * j)) & 0x0Fu) + o) * s);
                }
                *reinterpret_cast<half8*>(&s_KV[r][hg * 16]) = h0;
                *reinterpret_cast<half8*>(&s_KV[r][hg * 16 + 8]) = h1;
            } else {
                *reinterpret_cast<uint4*>(&s_KV[r][hg * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // B. S = Q * K^T over the full head_dim.
        float8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < kHead; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_Q[wave_m * 16 + (lane & 15)][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_KV[wn_kv][kh]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, s_acc);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_Q[wave_m * 16 + (lane & 15)][ks]);
            const half16 b0 = load_h16(&s_KV[wn_kv][ks]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, s_acc);
#endif
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int sr = ((lane >> 4) << 3) + i;
#else
            const int sr = i * 2 + (lane >> 4);
#endif
            s_S[wave_m * 16 + sr][wave_k * 16 + (lane & 15)] = s_acc[i];
        }
        __syncthreads();

        // C. FP32 online softmax, 4 threads per row (8 columns each).
        {
            const int r = tid >> 2;
            const int sub = tid & 3;
            const int c0 = sub << 3;
            const int t_loc = r & 15;
            const int q_pos = static_cast<int>(start) + q0 + t_loc;
            float sc[8];
            float local_max = -3.4028234663852886e+38f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_pos = kv0 + c0 + i;
                if (t_loc < n_q_valid && k_pos <= q_pos && k_pos < max_kv) {
                    const float v = s_S[r][c0 + i];
                    sc[i] = v;
                    local_max = fmaxf(local_max, v);
                } else {
                    sc[i] = -3.4028234663852886e+38f;
                }
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
            const float m_old = s_m[r];
            const float row_max = fmaxf(m_old, local_max);
            const float alpha =
                (row_max > -1e29f && m_old > -1e29f) ? __expf(m_old - row_max) : 0.0f;
            float local_sum = 0.0f;
            half8 pv;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = (sc[i] > -1e29f) ? __expf(sc[i] - row_max) : 0.0f;
                local_sum += p;
                pv[i] = static_cast<_Float16>(p);
            }
            *reinterpret_cast<half8*>(&s_P[r][c0]) = pv;
            local_sum += __shfl_xor(local_sum, 1, 32);
            local_sum += __shfl_xor(local_sum, 2, 32);
            if (sub == 0) {
                s_m[r] = row_max;
                s_l[r] = s_l[r] * alpha + local_sum;
                s_alpha[r] = alpha;
            }
        }
        // V for the same tile (reuses s_KV after the softmax consumed S).
        for (int idx = tid; idx < kTileKV * 8; idx += 256) {
            const int r = idx >> 3;
            const int hg = idx & 7;
            const int ks_pos = kv0 + r;
            if (ks_pos < max_kv) {
                const int param = (kv0 + r) * 4 + (hg >> 1);
                const float s = f16_to_f32(vs_base[param]);
                const float o = f16_to_f32(vo_base[param]);
                const uint2 raw = *reinterpret_cast<const uint2*>(vp_base +
                                                                 static_cast<size_t>(ks_pos) * (kHead / 2) +
                                                                 hg * 8);
                half8 h0;
                half8 h1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h0[j] = static_cast<_Float16>((static_cast<float>((raw.x >> (4 * j)) & 0x0Fu) + o) * s);
                    h1[j] = static_cast<_Float16>((static_cast<float>((raw.y >> (4 * j)) & 0x0Fu) + o) * s);
                }
                *reinterpret_cast<half8*>(&s_KV[r][hg * 16]) = h0;
                *reinterpret_cast<half8*>(&s_KV[r][hg * 16 + 8]) = h1;
            } else {
                *reinterpret_cast<uint4*>(&s_KV[r][hg * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // D. Rescale O by alpha, then O += P * V with WMMA.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r_loc = wave_m * 16 + ((lane >> 4) << 3) + i;
#else
            const int r_loc = wave_m * 16 + i * 2 + (lane >> 4);
#endif
            const float al = s_alpha[r_loc];
            o[0][i] *= al;
            o[1][i] *= al;
            o[2][i] *= al;
            o[3][i] *= al;
        }
#pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            const int k_step = pk * 16;
            (void)k_step;
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = k_step + ((lane >> 4) << 3);
            const half8 p_vec = *reinterpret_cast<const half8*>(&s_P[wave_m * 16 + (lane & 15)][kh]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d_col = wave_k * 64 + dt * 16 + (lane & 15);
                half8 v_vec;
#pragma unroll
                for (int i = 0; i < 8; ++i) v_vec[i] = s_KV[kh + i][d_col];
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p_vec, v_vec, o[dt]);
            }
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 p_vec = load_h16(&s_P[wave_m * 16 + (lane & 15)][k_step]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d_col = wave_k * 64 + dt * 16 + (lane & 15);
                half16 v_vec;
#pragma unroll
                for (int i = 0; i < 16; ++i) v_vec[i] = s_KV[k_step + i][d_col];
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_vec, v_vec, o[dt]);
            }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int r_loc = wave_m * 16 + ((lane >> 4) << 3) + i;
#else
        const int r_loc = wave_m * 16 + i * 2 + (lane >> 4);
#endif
        const int gt = q0 + (r_loc & 15);
        const int qh = qh0 + (r_loc >> 4);
        if (gt < tokens) {
            const float inv_l = s_l[r_loc] > 0.0f ? 1.0f / s_l[r_loc] : 0.0f;
            float* out_row = out + (static_cast<size_t>(gt) * q_heads + qh) * kHead;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d_col = wave_k * 64 + dt * 16 + (lane & 15);
                out_row[d_col] = o[dt][i] * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------

// Expand one global layer's quantized K and V once per prompt block.
// K stores 16 keys x 16 channels per fragment. V stores the transpose.
// Consecutive half8 vectors are the operands of lanes 0..31 on gfx12.
__global__ void expand_global_fragments(
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ scale,
    const uint16_t* __restrict__ offset, int64_t capacity, int keys, bool transpose,
    half8* __restrict__ dst) {
    constexpr int head = 128, tile = 32;
    __shared__ _Float16 transposed[tile][head + 8];
    const int t = threadIdx.x, r = t / 8, g = t % 8;
    const int pos = blockIdx.x * tile + r;
    auto* block = dst + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * (tile * head / 8);
    half8 lo{}, hi{};
    if (pos < keys) {
        const int64_t row = blockIdx.y * capacity + pos;
        const auto param = row * 4 + g / 2;
        const float s = f16_to_f32(scale[param]);
        const float o = f16_to_f32(offset[param]);
        const uint2 pair = reinterpret_cast<const uint2*>(packed)[row * 8 + g];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo[i] = static_cast<_Float16>((static_cast<float>((pair.x >> (i * 4)) & 15) + o) * s);
            hi[i] = static_cast<_Float16>((static_cast<float>((pair.y >> (i * 4)) & 15) + o) * s);
        }
    }
    if (!transpose) {
        const int k = (g * 2 + r / 16) * 32 + r % 16;
        block[k] = lo;
        block[k + 16] = hi;
        return;
    }
    __builtin_memcpy(&transposed[r][g * 16], &lo, sizeof(lo));
    __builtin_memcpy(&transposed[r][g * 16 + 8], &hi, sizeof(hi));
    __syncthreads();
    // V[16 keys, 16 channels] transposed into two groups of eight keys.
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        int c = t / 32 * 16 + t % 16;
        int first = part * 16 + (t % 32 / 16) * 8;
        half8 value;
#pragma unroll
        for (int i = 0; i < 8; ++i) value[i] = transposed[first + i][c];
        block[part * 256 + t] = value;
    }
}

// One wave processes both halves of each 32-key tile and all 128
// output channels. The score and probability matrices stay in registers.
__global__ void attend_wave(const float* __restrict__ q, const half8* __restrict__ kr,
                            const half8* __restrict__ vr, int q_heads, int kv_heads, int keys,
                            int start, float* __restrict__ out) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int qh = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int q0 = blockIdx.y * 16;
    const int lane = threadIdx.x % 32;
    const int side = lane / 16;
    const int token = q0 + lane % 16;
    const int kvh = qh / (q_heads / kv_heads);
    const float inv_scale = 1.0f / sqrtf(128.0f);
    const float* query = q + (size_t(token) * q_heads + qh) * 128;
    half8 qa[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            qa[i][j] = static_cast<_Float16>(query[i * 16 + side * 8 + j] * inv_scale);
        }
    }
    float m = -3.4028234663852886e+38f, l = 0.0f;
    float8 o[8]{};
    const int max_kv = start + q0 + 16;
    const size_t offset = size_t(kvh) * ((keys + 31) / 32) * 512;
    for (int kv0 = 0; kv0 < max_kv; kv0 += 32) {
        const size_t tile = offset + size_t(kv0) * 16 + lane;
        // Swap K and Q: lane % 16 owns a token, with eight adjacent
        // scores for each half-tile. Pairwise sums below exactly match
        // the original (0+1)+(2+3) reduction over groups of eight.
        float8 score[2]{};
#pragma unroll
        for (int k = 0; k < 8; k++) {
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const half8 key = kr[tile + (k * 2 + p) * 32];
                score[p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key, qa[k], score[p]);
            }
        }
        float maximum[2] = {-3.4028234663852886e+38f, -3.4028234663852886e+38f};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (kv0 + 16 * p + side * 8 + i > start + token)
                    score[p][i] = -3.4028234663852886e+38f;
                maximum[p] = fmaxf(maximum[p], score[p][i]);
            }
            maximum[p] = fmaxf(maximum[p], __shfl_xor(maximum[p], 16, 32));
        }
        const float next = fmaxf(m, fmaxf(maximum[0], maximum[1]));
        const float alpha = next > -1e29f && m > -1e29f ? __expf(m - next) : 0.0f;
        // Round probabilities to the same FP16 fragments as the LDS path.
        half8 prob[2];
        float sum[2]{};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float s = score[p][i];
                const float v = s > -1e29f ? __expf(s - next) : 0.0f;
                sum[p] += v;
                prob[p][i] = static_cast<_Float16>(v);
            }
            sum[p] += __shfl_xor(sum[p], 16, 32);
        }
        l = l * alpha + (sum[0] + sum[1]);
        m = next;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Distribute the scale for the accumulator row from the
            // corresponding query lane, including rows 8 through 15.
            const float high = __shfl_xor(alpha, 8, 32);
            const float factor = __uint_as_float(
                __builtin_amdgcn_permlane16(0, __float_as_uint(side ? high : alpha),
                                            i * 0x11111111u, i * 0x11111111u, false, false));
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j][i] *= factor;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half8 v = vr[tile + (p * 8 + j) * 32];
                o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(prob[p], v, o[j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int t = side * 8 + i;
        float length = __shfl(l, t, 32);
        const float inv = length > 0.0f ? 1.0f / length : 0.0f;
        float* dst = out + (size_t(q0 + t) * q_heads + qh) * 128;
#pragma unroll
        for (int dt = 0; dt < 8; dt++)
            dst[dt * 16 + lane % 16] = o[dt][i] * inv;
    }
#else
    (void)q;
    (void)kr;
    (void)vr;
    (void)q_heads;
    (void)kv_heads;
    (void)keys;
    (void)start;
    (void)out;
#endif
}

// One wave computes a 16-query by 16-key score tile. Keep the pre-scaled
// query in registers and stream the packed K/V tiles without LDS expansion.
__global__ __launch_bounds__(256) void attend_fragments(
    const float* __restrict__ q, const half8* __restrict__ kr,
    const half8* __restrict__ vr, int q_heads, int kv_heads, int keys, int start,
    float* __restrict__ out) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int kHead = 128, kTileKV = 32, n_q_valid = 16;
    const int qh0 = static_cast<int>(blockIdx.x) * 4;
    const int q0 = static_cast<int>(blockIdx.y) * 16;
    const int kvh = qh0 / (q_heads / kv_heads);
    const int tid = threadIdx.x, lane = tid % 32;
    const int wave_m = tid / 64, wave_k = tid / 32 % 2;
    const int gt0 = q0 + lane % 16;
    const float inv_scale = 1.0f / sqrtf(static_cast<float>(kHead));
    const float* query = q + (size_t(gt0) * q_heads + qh0 + wave_m) * kHead;
    half8 qa[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qa[i][j] = static_cast<_Float16>(query[i * 16 + lane / 16 * 8 + j] * inv_scale);
        }
    }

    __shared__ float s_S[64][kTileKV];
    __shared__ _Float16 s_P[64][kTileKV];
    __shared__ float s_alpha[64];
    float m = -3.4028234663852886e+38f, l = 0.0f;
    __shared__ float s_l[64];
    float8 o[4]{};
    const int max_kv = start + q0 + n_q_valid;
    const size_t offset = size_t(kvh) * ((keys + 31) / 32) * 512;
    for (int kv0 = 0; kv0 < max_kv; kv0 += kTileKV) {
        const size_t tile = offset + size_t(kv0) * 16 + lane;
        float8 s_acc{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const half8 b = kr[tile + (k * 2 + wave_k) * 32];
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa[k], b, s_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            s_S[wave_m * 16 + lane / 16 * 8 + i][wave_k * 16 + lane % 16] = s_acc[i];
        __syncthreads();

        // C. FP32 online softmax, 4 threads per row (8 columns each).
        {
            const int r = tid >> 2;
            const int sub = tid & 3;
            const int c0 = sub << 3;
            const int t_loc = r & 15;
            const int q_pos = static_cast<int>(start) + q0 + t_loc;
            float sc[8];
            float local_max = -3.4028234663852886e+38f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_pos = kv0 + c0 + i;
                if (t_loc < n_q_valid && k_pos <= q_pos && k_pos < max_kv) {
                    const float v = s_S[r][c0 + i];
                    sc[i] = v;
                    local_max = fmaxf(local_max, v);
                } else {
                    sc[i] = -3.4028234663852886e+38f;
                }
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
            const float m_old = m;
            const float row_max = fmaxf(m_old, local_max);
            const float alpha =
                (row_max > -1e29f && m_old > -1e29f) ? __expf(m_old - row_max) : 0.0f;
            float local_sum = 0.0f;
            half8 pv;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = (sc[i] > -1e29f) ? __expf(sc[i] - row_max) : 0.0f;
                local_sum += p;
                pv[i] = static_cast<_Float16>(p);
            }
            *reinterpret_cast<half8*>(&s_P[r][c0]) = pv;
            local_sum += __shfl_xor(local_sum, 1, 32);
            local_sum += __shfl_xor(local_sum, 2, 32);
            m = row_max;
            l = l * alpha + local_sum;
            if (sub == 0) {
                s_l[r] = l;
                s_alpha[r] = alpha;
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wave_m * 16 + lane / 16 * 8 + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j][i] *= s_alpha[r];
        }
#pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            const int kh = pk * 16 + lane / 16 * 8;
            const half8 p = *reinterpret_cast<const half8*>(&s_P[wave_m * 16 + lane % 16][kh]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const size_t loc = tile + (pk * 8 + wave_k * 4 + dt) * 32;
                const half8 v = kv0 + pk * 16 < max_kv ? vr[loc] : half8{};
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p, v, o[dt]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = wave_m * 16 + lane / 16 * 8 + i;
        const int gt = q0 + (r & 15);
        const float inv_l = s_l[r] > 0.0f ? 1.0f / s_l[r] : 0.0f;
        float* dest = out + (size_t(gt) * q_heads + qh0 + wave_m) * kHead;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt)
            dest[wave_k * 64 + dt * 16 + lane % 16] = o[dt][i] * inv_l;
    }
#else
    (void)q; (void)kr; (void)vr; (void)q_heads; (void)kv_heads;
    (void)keys; (void)start; (void)out;
#endif
}

// Verify support: a block forward writes every row it attends to, so the rows a
// speculative round ends up rejecting have to be undone. The ring keeps a slack
// of `slack_rows` slots behind the visibility window, which guarantees that the
// rows of one block occupy distinct slots, so saving the slots of the block
// before the write and restoring the rejected ones is exact.
// ---------------------------------------------------------------------------
// grid(rows, kv_heads): restore rows [first_row, rows) of the block.
__global__ void swa_rows_restore_kernel(uint16_t* __restrict__ k, uint16_t* __restrict__ v,
                                        const uint16_t* __restrict__ k_save,
                                        const uint16_t* __restrict__ v_save, int head_dim, int ring,
                                        int64_t start_position, int rows, int first_row,
                                        const spec::State* state = nullptr) {
    if (state) {
        first_row = state->committed;
        start_position = state->start;
    }
    const int row = static_cast<int>(blockIdx.x);
    if (row < first_row || row >= rows) return;
    const int h = static_cast<int>(blockIdx.y);
    const int64_t slot = (start_position + row) % ring;
    const int64_t dst = (static_cast<int64_t>(h) * ring + slot) * head_dim;
    const int64_t src = (static_cast<int64_t>(h) * rows + row) * head_dim;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += static_cast<int>(blockDim.x)) {
        k[dst + d] = k_save[src + d];
        v[dst + d] = v_save[src + d];
    }
}

__global__ void global_rows_restore_kernel(uint8_t* __restrict__ k_packed,
                                           uint8_t* __restrict__ v_packed,
                                           uint16_t* __restrict__ k_scale,
                                           uint16_t* __restrict__ k_offset,
                                           uint16_t* __restrict__ v_scale,
                                           uint16_t* __restrict__ v_offset,
                                           const uint8_t* __restrict__ k_save,
                                           const uint8_t* __restrict__ v_save,
                                           const uint16_t* __restrict__ k_scale_save,
                                           const uint16_t* __restrict__ k_offset_save,
                                           const uint16_t* __restrict__ v_scale_save,
                                           const uint16_t* __restrict__ v_offset_save, int head_dim,
                                           int groups, int64_t capacity, int64_t start_position,
                                           int rows, int first_row,
                                           const spec::State* state = nullptr) {
    if (state) {
        first_row = state->committed;
        start_position = state->start;
    }
    const int row = static_cast<int>(blockIdx.x);
    if (row < first_row || row >= rows) return;
    const int h = static_cast<int>(blockIdx.y);
    const int64_t position = start_position + row;
    const int64_t bp = (static_cast<int64_t>(h) * capacity + position) * (head_dim / 2);
    const int64_t bq = (static_cast<int64_t>(h) * capacity + position) * groups;
    const int64_t sp = (static_cast<int64_t>(h) * rows + row) * (head_dim / 2);
    const int64_t sq = (static_cast<int64_t>(h) * rows + row) * groups;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim / 2; d += static_cast<int>(blockDim.x)) {
        k_packed[bp + d] = k_save[sp + d];
        v_packed[bp + d] = v_save[sp + d];
    }
    for (int g = static_cast<int>(threadIdx.x); g < groups; g += static_cast<int>(blockDim.x)) {
        k_scale[bq + g] = k_scale_save[sq + g];
        k_offset[bq + g] = k_offset_save[sq + g];
        v_scale[bq + g] = v_scale_save[sq + g];
        v_offset[bq + g] = v_offset_save[sq + g];
    }
}

// grid(rows, kv_heads): save the slots the block is about to overwrite.
__global__ void swa_rows_save_kernel(uint16_t* __restrict__ k_save, uint16_t* __restrict__ v_save,
                                     const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                     int head_dim, int ring, int64_t start_position, int rows, const int64_t* position_dev) {
    if (position_dev) start_position = *position_dev;
    const int row = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int64_t slot = (start_position + row) % ring;
    const int64_t src = (static_cast<int64_t>(h) * ring + slot) * head_dim;
    const int64_t dst = (static_cast<int64_t>(h) * rows + row) * head_dim;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += static_cast<int>(blockDim.x)) {
        k_save[dst + d] = k[src + d];
        v_save[dst + d] = v[src + d];
    }
}

__global__ void global_rows_save_kernel(uint8_t* __restrict__ k_save, uint8_t* __restrict__ v_save,
                                        uint16_t* __restrict__ k_scale_save,
                                        uint16_t* __restrict__ k_offset_save,
                                        uint16_t* __restrict__ v_scale_save,
                                        uint16_t* __restrict__ v_offset_save,
                                        const uint8_t* __restrict__ k_packed,
                                        const uint8_t* __restrict__ v_packed,
                                        const uint16_t* __restrict__ k_scale,
                                        const uint16_t* __restrict__ k_offset,
                                        const uint16_t* __restrict__ v_scale,
                                        const uint16_t* __restrict__ v_offset, int head_dim,
                                        int groups, int64_t capacity, int64_t start_position,
                                        int rows, const int64_t* position_dev) {
    if (position_dev) start_position = *position_dev;
    const int row = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int64_t position = start_position + row;
    const int64_t bp = (static_cast<int64_t>(h) * capacity + position) * (head_dim / 2);
    const int64_t bq = (static_cast<int64_t>(h) * capacity + position) * groups;
    const int64_t sp = (static_cast<int64_t>(h) * rows + row) * (head_dim / 2);
    const int64_t sq = (static_cast<int64_t>(h) * rows + row) * groups;
    for (int d = static_cast<int>(threadIdx.x); d < head_dim / 2; d += static_cast<int>(blockDim.x)) {
        k_save[sp + d] = k_packed[bp + d];
        v_save[sp + d] = v_packed[bp + d];
    }
    for (int g = static_cast<int>(threadIdx.x); g < groups; g += static_cast<int>(blockDim.x)) {
        k_scale_save[sq + g] = k_scale[bq + g];
        k_offset_save[sq + g] = k_offset[bq + g];
        v_scale_save[sq + g] = v_scale[bq + g];
        v_offset_save[sq + g] = v_offset[bq + g];
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
bool hip_ok(hipError_t code, std::string& error, const char* what) {
    if (code == hipSuccess) return true;
    error = std::string(what) + ": " + hipGetErrorString(code);
    return false;
}

void* device_alloc(size_t bytes, std::string& error, const char* what) {
    void* ptr = nullptr;
    if (bytes == 0) return nullptr;
    if (!hip_ok(hipMalloc(&ptr, bytes), error, what)) return nullptr;
    return ptr;
}

template <typename T>
T* device_alloc(size_t bytes, std::string& error, const char* what) {
    return static_cast<T*>(device_alloc(bytes, error, what));
}

template <typename T>
void device_free(T*& ptr) {
    if (ptr != nullptr) {
        (void)hipFree(static_cast<void*>(ptr));
        ptr = nullptr;
    }
}

bool upload(void* dst, const void* src, size_t bytes, std::string& error, const char* what) {
    return hip_ok(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), error, what);
}

struct GpuMatrix {
    int64_t rows = 0;
    int64_t cols = 0;
    void* packed = nullptr;
    void* scale = nullptr;
    void* offset = nullptr;
    bool bf16 = false;
    bool coded = false;
    MatrixView view() const {
        return MatrixView{rows, cols, packed, scale, offset,
                          bf16 && !coded ? static_cast<const uint16_t*>(packed) : nullptr,
                          coded ? static_cast<const uint32_t*>(packed) : nullptr};
    }
    void release() {
        device_free(packed);
        device_free(scale);
        device_free(offset);
    }
};

bool upload_matrix_impl(GpuMatrix& dst, const FractionalMatrix& src, std::string& error) {
    dst.rows = src.rows;
    dst.cols = src.cols;
    dst.packed = device_alloc(src.packed.size(), error, "matrix packed");
    if (dst.packed == nullptr) return false;
    dst.scale = device_alloc(src.scale_bits.size() * sizeof(uint16_t), error, "matrix scale");
    if (dst.scale == nullptr) return false;
    dst.offset = device_alloc(src.offset_bits.size() * sizeof(uint16_t), error, "matrix offset");
    if (dst.offset == nullptr) return false;
    return upload(dst.packed, src.packed.data(), src.packed.size(), error, "upload packed") &&
           upload(dst.scale, src.scale_bits.data(), src.scale_bits.size() * sizeof(uint16_t), error,
                  "upload scale") &&
           upload(dst.offset, src.offset_bits.data(), src.offset_bits.size() * sizeof(uint16_t),
                  error, "upload offset");
}

bool upload_vector(void*& dst, std::span<const float> src, std::string& error, const char* what) {
    dst = device_alloc(src.size_bytes(), error, what);
    if (dst == nullptr) return false;
    return upload(dst, src.data(), src.size_bytes(), error, what);
}

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// A thread can change device between model loads. The 4-bit matrix
// instructions exist only on gfx12, so never reuse another GPU's choice.
enum class GemmTarget { Generic, Gfx12, Gfx1151 };

GemmTarget gemm_target() {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return GemmTarget::Generic;
    static thread_local int cached_device = -1;
    static thread_local GemmTarget target = GemmTarget::Generic;
    if (device != cached_device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) return GemmTarget::Generic;
        if (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0)
            target = GemmTarget::Gfx12;
        else if (std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0)
            target = GemmTarget::Gfx1151;
        else
            target = GemmTarget::Generic;
        cached_device = device;
    }
    return target;
}

void w4a8_wmma_gemm(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
                    int64_t tokens, float* out) {
    const int64_t rows = matrix.rows;
    const int64_t cols = matrix.cols;
    const int64_t groups = cols / 256;
    const int64_t tiles = ceil_div(tokens, 16);
    const auto packed = static_cast<const uint8_t*>(matrix.packed);
    const auto scale = static_cast<const uint16_t*>(matrix.scale);
    const auto offset = static_cast<const uint16_t*>(matrix.offset);
    const int cols_i = static_cast<int>(cols);
    const int rows_i = static_cast<int>(rows);
    const int tokens_i = static_cast<int>(tokens);

    if (tokens % 128 == 0 && rows % 64 == 0 && cols % 512 == 0) {
        dim3 grid(static_cast<unsigned>(rows / 64), static_cast<unsigned>(tokens / 128));
        w4a8_wmma_pair_kernel<<<grid, 512, 0, stream>>>(
            packed, scale, offset, activation.codes_hi, activation.codes_lo,
            activation.group_sums, activation.scale_bits, rows_i, cols_i, out);
        return;
    }

    // Token tiles drive M, weight tiles drive N; both stay at one 16x16 tile per
    // wave so a workgroup never holds more than two accumulator chains. Long
    // batches keep 8 token tiles per workgroup and repeat the block over tokens
    // (grid.y) instead of growing it: a 16-wave block with only 16 staged weight
    // rows spends most of its time on barriers.
    // Groups staged per barrier: more contiguous weight bytes per row keeps the
    // DRAM bursts full, but the double buffer has to stay inside the LDS budget
    // and the group count has to divide evenly (no ragged reads).
    auto pick_grp = [&](int nt) {
        const int budget = nt <= 2 ? 4 : nt <= 4 ? 2 : 1;
        for (int grp = budget; grp > 1; --grp) {
            if (groups % grp == 0) return grp;
        }
        return 1;
    };

    auto launch = [&](auto tag_m, auto tag_n) {
        const int mt_v = decltype(tag_m)::value;
        const int nt_v = decltype(tag_n)::value;
        const int grp = pick_grp(nt_v);
        auto go = [&](auto tag_g) {
            const int grp_v = decltype(tag_g)::value;
            const int threads = mt_v * nt_v * 32;
            const int stage_rows = nt_v * 16;
            const size_t shared =
                2 * static_cast<size_t>(stage_rows) * (grp_v * kWmmaGroupBytes + 8) +
                static_cast<size_t>(mt_v * 16) * (groups + 1) * sizeof(int32_t);
            const dim3 grid(static_cast<unsigned>(ceil_div(rows, nt_v * 16)),
                            static_cast<unsigned>(ceil_div(tokens, mt_v * 16)));
            w4a8_wmma_gemm_kernel<mt_v, nt_v, grp_v><<<grid, threads, shared, stream>>>(
                packed, scale, offset, activation.codes_hi, activation.codes_lo,
                activation.group_sums, activation.scale_bits, rows_i, cols_i, tokens_i, out);
        };
        if (grp == 4) go(std::integral_constant<int, 4>{});
        else if (grp == 2) go(std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, 1>{});
    };

    if (tiles <= 1) {
        launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
    } else if (tiles <= 2) {
        launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    } else if (tokens >= 128) {
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    } else {
        launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------
struct LayerCache {
    bool global = false;
    void* k = nullptr;
    void* v = nullptr;
    void* k_packed = nullptr;
    void* v_packed = nullptr;
    void* k_scale = nullptr;
    void* k_offset = nullptr;
    void* v_scale = nullptr;
    void* v_offset = nullptr;
};

struct Cache {
    // A server may free a cache and construct another at the same address.
    // Graph arguments must not then point into the old device allocations.
    inline static std::atomic<uint64_t> next_id{1};
    const uint64_t identity = next_id.fetch_add(1, std::memory_order_relaxed);
    GlimmerConfig config;
    int64_t capacity = 0;
    std::vector<LayerCache> layers;
    // Per-split partials of the global-layer FlashDecoding path
    // ([splits][rows][q_heads][head_dim] accumulator plus max/sum).
    float* split_o = nullptr;
    float* split_m = nullptr;
    float* split_l = nullptr;
    size_t bytes = 0;
};

Cache* create_cache(const GlimmerConfig& config, int64_t capacity, std::string& error) {
    if (!config.validate(error)) return nullptr;
    if (config.head_dim % 32 != 0 || config.head_dim > 128) {
        error = "head_dim must be a multiple of 32 and at most 128";
        return nullptr;
    }
    if (config.attn_width() % 256 != 0 || config.kv_width() % 32 != 0) {
        error = "attention widths are not representable by the W4A8 kernels";
        return nullptr;
    }
    if (capacity <= 0) {
        error = "KV cache capacity must be positive";
        return nullptr;
    }
    auto cache = std::make_unique<Cache>();
    cache->config = config;
    cache->capacity = capacity;
    cache->layers.resize(static_cast<size_t>(config.layers));
    const int64_t groups = config.head_dim / config.global_kv_group;
    for (int64_t i = 0; i < config.layers; ++i) {
        LayerCache& layer = cache->layers[static_cast<size_t>(i)];
        layer.global = config.global_layer(i);
        if (layer.global) {
            const size_t packed = static_cast<size_t>(config.kv_heads * capacity * (config.head_dim / 2));
            const size_t params = static_cast<size_t>(config.kv_heads * capacity * groups);
            layer.k_packed = device_alloc(packed, error, "global k packed");
            layer.v_packed = device_alloc(packed, error, "global v packed");
            layer.k_scale = device_alloc(params * sizeof(uint16_t), error, "global k scale");
            layer.k_offset = device_alloc(params * sizeof(uint16_t), error, "global k offset");
            layer.v_scale = device_alloc(params * sizeof(uint16_t), error, "global v scale");
            layer.v_offset = device_alloc(params * sizeof(uint16_t), error, "global v offset");
            if (layer.v_offset == nullptr) {
                destroy_cache(cache.release());
                return nullptr;
            }
            (void)hipMemset(layer.k_packed, 0, packed);
            (void)hipMemset(layer.v_packed, 0, packed);
            (void)hipMemset(layer.k_scale, 0, params * sizeof(uint16_t));
            (void)hipMemset(layer.k_offset, 0, params * sizeof(uint16_t));
            (void)hipMemset(layer.v_scale, 0, params * sizeof(uint16_t));
            (void)hipMemset(layer.v_offset, 0, params * sizeof(uint16_t));
            cache->bytes += packed * 2 + params * sizeof(uint16_t) * 4;
        } else {
            const size_t elements =
                static_cast<size_t>(config.kv_heads * config.ring_slots() * config.head_dim);
            layer.k = device_alloc(elements * sizeof(uint16_t), error, "swa k");
            layer.v = device_alloc(elements * sizeof(uint16_t), error, "swa v");
            if (layer.v == nullptr) {
                destroy_cache(cache.release());
                return nullptr;
            }
            (void)hipMemset(layer.k, 0, elements * sizeof(uint16_t));
            (void)hipMemset(layer.v, 0, elements * sizeof(uint16_t));
            cache->bytes += elements * sizeof(uint16_t) * 2;
        }
    }
    if (config.head_dim == kGlimmerHeadDim) {
        const size_t slots = static_cast<size_t>(kSplitKvMaxSplits) * kSplitKvRows * config.q_heads;
        cache->split_o = static_cast<float*>(device_alloc(
            slots * static_cast<size_t>(config.head_dim) * sizeof(float), error, "split-kv partials"));
        if (cache->split_o != nullptr) {
            cache->split_m = static_cast<float*>(device_alloc(slots * sizeof(float), error, "split-kv max"));
            cache->split_l = static_cast<float*>(device_alloc(slots * sizeof(float), error, "split-kv sum"));
        }
    }
    return cache.release();
}

void destroy_cache(Cache* cache) {
    if (cache == nullptr) return;
    for (LayerCache& layer : cache->layers) {
        device_free(layer.k);
        device_free(layer.v);
        device_free(layer.k_packed);
        device_free(layer.v_packed);
        device_free(layer.k_scale);
        device_free(layer.k_offset);
        device_free(layer.v_scale);
        device_free(layer.v_offset);
    }
    device_free(cache->split_o);
    device_free(cache->split_m);
    device_free(cache->split_l);
    delete cache;
}

size_t cache_bytes(const Cache& cache) { return cache.bytes; }

int64_t cache_capacity(const Cache& cache) { return cache.capacity; }

// ---------------------------------------------------------------------------
// Primitive launches
// ---------------------------------------------------------------------------
void quantize_activations(hipStream_t stream, const float* x, int64_t tokens, int64_t cols,
                          ActivationView out) {
    if (tokens <= 0 || cols <= 0 || cols % 256 != 0) return;
    quantize_amax_kernel<<<static_cast<unsigned>(tokens), kQuantThreads, 0, stream>>>(
        x, static_cast<int>(cols), out.scale_bits);
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(cols / 256));
    quantize_tokens_kernel<<<grid, 32, 0, stream>>>(x, static_cast<int>(cols), out.scale_bits,
                                                   out.codes, out.group_sums, out.codes_hi,
                                                   out.codes_lo);
}

void quantize_activations_fused_test(hipStream_t stream, const float* x, int64_t tokens,
                                     int64_t cols, ActivationView out) {
    if (tokens <= 0 || cols <= 0 || cols % 256 != 0) return;
    quantize_fused_test_kernel<<<static_cast<unsigned>(tokens), kNormThreads, 0, stream>>>(
        x, static_cast<int>(cols), out.scale_bits, out.codes, out.group_sums, out.codes_hi,
        out.codes_lo);
}

void w4a8_gemv(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
               float* out) {
    const int64_t shared = matrix.cols + (matrix.cols / 256) * static_cast<int64_t>(sizeof(int32_t));
    w4a8_gemv_kernel<<<static_cast<unsigned>(ceil_div(matrix.rows, kGemvRowsPerBlock)), kGemvThreads,
                       static_cast<size_t>(shared), stream>>>(
        static_cast<const uint8_t*>(matrix.packed), static_cast<const uint16_t*>(matrix.scale),
        static_cast<const uint16_t*>(matrix.offset), activation.codes, activation.group_sums,
        activation.scale_bits, static_cast<int>(matrix.rows), static_cast<int>(matrix.cols), out);
}

void w4a8_gemv_multi(hipStream_t stream, const MatrixView& m0, const MatrixView& m1,
                     const MatrixView& m2, const MatrixView& m3,
                     const ActivationView& activation, float* out0, float* out1, float* out2,
                     float* out3) {
    const int cols = static_cast<int>(m0.cols);
    const int64_t shared = cols + (cols / 256) * static_cast<int64_t>(sizeof(int32_t));
    const int total = static_cast<int>(m0.rows + m1.rows + m2.rows + m3.rows);
    const GemvMat a{static_cast<const uint8_t*>(m0.packed),
                    static_cast<const uint16_t*>(m0.scale),
                    static_cast<const uint16_t*>(m0.offset), out0, static_cast<int>(m0.rows)};
    const GemvMat b{static_cast<const uint8_t*>(m1.packed),
                    static_cast<const uint16_t*>(m1.scale),
                    static_cast<const uint16_t*>(m1.offset), out1, static_cast<int>(m1.rows)};
    const GemvMat c{static_cast<const uint8_t*>(m2.packed),
                    static_cast<const uint16_t*>(m2.scale),
                    static_cast<const uint16_t*>(m2.offset), out2, static_cast<int>(m2.rows)};
    const GemvMat d{static_cast<const uint8_t*>(m3.packed),
                    static_cast<const uint16_t*>(m3.scale),
                    static_cast<const uint16_t*>(m3.offset), out3, static_cast<int>(m3.rows)};
    w4a8_gemv_multi_kernel<<<static_cast<unsigned>(ceil_div(total, kGemvRowsPerBlock)),
                             kGemvThreads, static_cast<size_t>(shared), stream>>>(
        a, b, c, d, activation.codes, activation.group_sums, activation.scale_bits, cols);
}

void w4a8_gemm(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
               int64_t tokens, float* out) {
    if (tokens <= 0) return;
    const auto target = gemm_target();
    if (activation.codes_hi != nullptr && activation.codes_lo != nullptr &&
        matrix.rows % 16 == 0 && target == GemmTarget::Gfx12) {
        w4a8_wmma_gemm(stream, matrix, activation, tokens, out);
        return;
    }
#if !defined(UKA_GLIMMER_NATIVE)
    // The direct runtime admits wave32 HSACO. Omit the two wave64
    // specializations entirely, using the generic INT4 path on gfx1151.
    if (matrix.rows % 32 == 0 && target == GemmTarget::Gfx1151) {
        if (tokens <= 16) {
            w4a8_wave64_kernel<1><<<matrix.rows / 32, 128, 0, stream>>>(
                matrix, activation, tokens, out);
        } else {
            const dim3 tiles(matrix.rows / 32, ceil_div(tokens, 32));
            w4a8_wave64_kernel<2><<<tiles, 128, 0, stream>>>(matrix, activation, tokens, out);
        }
        return;
    }
#endif
    const dim3 grid(static_cast<unsigned>(ceil_div(matrix.rows, kGemmRows)),
                    static_cast<unsigned>(ceil_div(tokens, kGemmTokens)));
    w4a8_gemm_kernel<<<grid, kGemmThreads, 0, stream>>>(
        static_cast<const uint8_t*>(matrix.packed), static_cast<const uint16_t*>(matrix.scale),
        static_cast<const uint16_t*>(matrix.offset), activation.codes, activation.group_sums,
        activation.scale_bits, static_cast<int>(matrix.rows), static_cast<int>(matrix.cols),
        static_cast<int>(tokens), out);
}

void w4a8_matmul(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
                 int64_t tokens, float* out) {
    if (tokens <= 0) return;
    if (tokens == 1) {
        w4a8_gemv(stream, matrix, activation, out);
    } else {
        w4a8_gemm(stream, matrix, activation, tokens, out);
    }
}

void rmsnorm(hipStream_t stream, const float* x, const float* weight, int64_t rows, int64_t cols,
             float eps, float post_scale, float* out) {
    if (rows <= 0) return;
    rmsnorm_kernel<<<static_cast<unsigned>(rows), kNormThreads, 0, stream>>>(
        x, weight, static_cast<int>(cols), eps, post_scale, out);
}

void apply_rope(hipStream_t stream, float* values, int64_t rows, int64_t heads, int64_t head_dim,
                int64_t start_position, int64_t theta, const int64_t* position_dev) {
    if (rows <= 0) return;
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(heads));
    if (position_dev != nullptr) {
        rope_kernel<true><<<grid, 32, 0, stream>>>(values, rows, heads,
                                                   static_cast<int>(head_dim), start_position,
                                                   position_dev, static_cast<float>(theta));
    } else {
        rope_kernel<false><<<grid, 32, 0, stream>>>(values, rows, heads,
                                                    static_cast<int>(head_dim), start_position,
                                                    nullptr, static_cast<float>(theta));
    }
}

bool check_pclq_memory(const GlimmerWeights& weights, int64_t capacity, bool draft,
                       bool r9700, std::string& error) {
    if (weights.pclq_cache.empty() && weights.bf16_head.empty()) return true;
    if (capacity <= 0 || capacity > 1048576) {
        error = "invalid PCLQ context length";
        return false;
    }
    // Include runtime, scratch and SWA ring in the base, then global KV,
    // BF16 replacement overhead and optional assistant weights and KV.
    size_t free_bytes = 0, total_bytes = 0;
    const size_t gib = (weights.pclq_dense ? 28 : 18) +
                       (weights.bf16_head.empty() ? 0 : 4) + (draft ? 3 : 0);
    const size_t reserve = (gib << 30) + (13ull * 320 + (draft ? 32768 : 0)) * capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess || reserve > free_bytes ||
        (r9700 && total_bytes - free_bytes + reserve > (31ull << 30))) {
        error = "insufficient VRAM for PCLQ model and context";
        return false;
    }
    return true;
}

__global__ void bf16_lookup_kernel(const uint16_t* weights, const int32_t* ids, int cols, float* out) {
    for (int k = threadIdx.x; k < cols; k += blockDim.x)
        out[blockIdx.x * cols + k] = __uint_as_float(unsigned(weights[size_t(ids[blockIdx.x]) * cols + k]) << 16);
}

// One wave per vocabulary row. Keep the reduction order independent of verify width.
__global__ void bf16_head_kernel(const uint16_t* weights, const float* x, int cols, float* out) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    for (int k = lane; k < cols; k += 32)
        sum = fmaf(__uint_as_float(unsigned(weights[size_t(row) * cols + k]) << 16),
                   x[blockIdx.y * cols + k], sum);
    for (int d = 16; d; d /= 2) sum += __shfl_down(sum, d, 32);
    if (!lane) out[blockIdx.y * gridDim.x * 8 + row] = sum;
}

// Independent accumulators share the vocabulary weight load. Each
// follows the single-token lane order, including the final shuffle tree.
template <int Rows>
__global__ void bf16_head_batch_kernel(const uint16_t* weights, const float* x, int cols,
                                      float* out) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float sum[Rows] = {};
#pragma unroll 4
    for (int k = lane; k < cols; k += 32) {
        float w = __uint_as_float(unsigned(weights[size_t(row) * cols + k]) << 16);
#pragma unroll
        for (int t = 0; t < Rows; ++t) sum[t] = fmaf(w, x[t * cols + k], sum[t]);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) {
#pragma unroll
        for (int t = 0; t < Rows; ++t) sum[t] += __shfl_down(sum[t], d, 32);
    }
    if (!lane) {
#pragma unroll
        for (int t = 0; t < Rows; ++t) out[t * gridDim.x * 8 + row] = sum[t];
    }
}

#include "glimmer_bf16_head.hpp"

void bf16_head(hipStream_t stream, MatrixView head, const float* x, int64_t count, float* out,
               float* tmp) {
    if (count <= 0) return;
    if (head.bf16_codes)
        return packed_head(stream, head, x, static_cast<int>(count), out, tmp);

    auto batch = [&]<int Rows>() {
        bf16_head_batch_kernel<Rows><<<head.rows / 8, 256, 0, stream>>>(head.bf16, x, head.cols, out);
    };
    switch (count) {
    case 2: return batch.operator()<2>();
    case 3: return batch.operator()<3>();
    case 4: return batch.operator()<4>();
    case 7: return batch.operator()<7>();
    case 8: return batch.operator()<8>();
    case 15: return batch.operator()<15>();
    case 16: return batch.operator()<16>();
    default:
        bf16_head_kernel<<<dim3(head.rows / 8, count), 256, 0, stream>>>(head.bf16, x, head.cols, out);
    }
}

void embedding_lookup(hipStream_t stream, const MatrixView& embed, const int32_t* tokens,
                      int64_t count, float* out) {
    if (count <= 0) return;
    if (embed.bf16) {
        bf16_lookup_kernel<<<count, 256, 0, stream>>>(embed.bf16, tokens, embed.cols, out);
        return;
    }
    embedding_lookup_kernel<<<static_cast<unsigned>(count), kNormThreads, 0, stream>>>(
        static_cast<const uint8_t*>(embed.packed), static_cast<const uint16_t*>(embed.scale),
        static_cast<const uint16_t*>(embed.offset), tokens, static_cast<int>(embed.cols),
        static_cast<int>(embed.cols / 256), out);
}

void kv_store(hipStream_t stream, Cache& cache, int64_t layer_index, int64_t start_position,
              int64_t tokens, const float* k, const float* v, const int64_t* position_dev) {
    if (tokens <= 0) return;
    const GlimmerConfig& cfg = cache.config;
    LayerCache& layer = cache.layers[static_cast<size_t>(layer_index)];
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(cfg.kv_heads));
    if (layer.global) {
        if (position_dev != nullptr) {
            kv_store_global_kernel<true><<<grid, 128, 0, stream>>>(
                static_cast<uint8_t*>(layer.k_packed), static_cast<uint8_t*>(layer.v_packed),
                static_cast<uint16_t*>(layer.k_scale), static_cast<uint16_t*>(layer.k_offset),
                static_cast<uint16_t*>(layer.v_scale), static_cast<uint16_t*>(layer.v_offset), k, v,
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim), cache.capacity,
                start_position, position_dev, tokens);
        } else {
            kv_store_global_kernel<false><<<grid, 128, 0, stream>>>(
                static_cast<uint8_t*>(layer.k_packed), static_cast<uint8_t*>(layer.v_packed),
                static_cast<uint16_t*>(layer.k_scale), static_cast<uint16_t*>(layer.k_offset),
                static_cast<uint16_t*>(layer.v_scale), static_cast<uint16_t*>(layer.v_offset), k, v,
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim), cache.capacity,
                start_position, nullptr, tokens);
        }
    } else {
        if (position_dev != nullptr) {
            kv_store_swa_kernel<true><<<grid, 128, 0, stream>>>(
                static_cast<uint16_t*>(layer.k), static_cast<uint16_t*>(layer.v), k, v,
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim),
                static_cast<int>(cfg.ring_slots()), start_position, position_dev, tokens);
        } else {
            kv_store_swa_kernel<false><<<grid, 128, 0, stream>>>(
                static_cast<uint16_t*>(layer.k), static_cast<uint16_t*>(layer.v), k, v,
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim),
                static_cast<int>(cfg.ring_slots()), start_position, nullptr, tokens);
        }
    }
}

// The long-context global-layer kernels are selected at run time; setting
// UKA_GLIMMER_ATTN_FAST=0 keeps the scalar kernels for an A/B comparison.
bool attention_fast_enabled() {
    const char* value = std::getenv("UKA_GLIMMER_ATTN_FAST");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

// Eight-lane Split-KV is the default from 128K of capacity up. That is the one
// length where the end-to-end A/B measured a gain (+3.75% at 128K, against
// +1.95% at 32K and noise below it), and every check so far put its token ids
// bit for bit on the wave-wide path. UKA_GLIMMER_GLOBAL_8LANE=0|1 still forces
// the choice either way.
constexpr int64_t kEightLaneMinCapacity = 131072;

bool eight_lane_default(int64_t capacity) {
    const char* value = std::getenv("UKA_GLIMMER_GLOBAL_8LANE");
    if (value != nullptr) return std::strcmp(value, "1") == 0;
    return capacity >= kEightLaneMinCapacity;
}

// Number of KV splits for the decode path. The default scales with the context
// so every CU gets work; UKA_GLIMMER_ATTN_SPLITS overrides it for tuning.
int split_kv_count(int64_t capacity) {
    const char* value = std::getenv("UKA_GLIMMER_ATTN_SPLITS");
    if (value != nullptr) {
        const int parsed = std::atoi(value);
        if (parsed > 0) {
            return parsed < kSplitKvMaxSplits ? parsed : kSplitKvMaxSplits;
        }
    }
    if (capacity >= 524288) return kSplitKvMaxSplits;
    if (capacity >= 131072) return 64;
    return 32;
}

static void attention_impl(hipStream_t stream, Cache& cache, int64_t layer_index, const float* q,
                           int64_t start_position, int64_t tokens, float* out,
                           const int64_t* position_dev, bool independent_rows, bool pclq) {
    if (tokens <= 0) return;
    const bool decode = tokens == 1 || independent_rows;
    const GlimmerConfig& cfg = cache.config;
    LayerCache& layer = cache.layers[static_cast<size_t>(layer_index)];
    const int gqa = cfg.q_heads / cfg.kv_heads;
    // Long-context global layers take the grid-level Split-KV path for decode and
    // verify, and the WMMA tiled path for block prefill. Short contexts and every
    // non-canonical shape stay on the scalar kernels so the strict-lossless gate
    // is untouched.
    if (layer.global && cfg.head_dim == kGlimmerHeadDim && cfg.q_heads % cfg.kv_heads == 0 &&
        attention_fast_enabled()) {
        const bool split_ready = cache.split_o != nullptr && cache.split_m != nullptr &&
                                 cache.split_l != nullptr && gqa > 0 && gqa <= 32 &&
                                 cache.capacity >= kSplitKvMinCapacity;
        if (tokens <= kSplitKvRows && split_ready) {
            const int splits = split_kv_count(cache.capacity);
            const dim3 sgrid(static_cast<unsigned>(splits), static_cast<unsigned>(cfg.kv_heads),
                             static_cast<unsigned>(tokens));
            const unsigned threads = static_cast<unsigned>(gqa * 32);
#define UKA_ATTN_SPLITK(TAG, OCTET, DEVPOS, PACKED)                                                 \
    attention_global_splitk_kernel<TAG, OCTET, PACKED><<<sgrid, threads, 0, stream>>>(              \
        q, static_cast<const uint8_t*>(layer.k_packed),                                             \
        static_cast<const uint8_t*>(layer.v_packed),                                                \
        static_cast<const uint16_t*>(layer.k_scale),                                                \
        static_cast<const uint16_t*>(layer.k_offset),                                               \
        static_cast<const uint16_t*>(layer.v_scale),                                                \
        static_cast<const uint16_t*>(layer.v_offset), static_cast<int>(cfg.q_heads),                \
        static_cast<int>(cfg.kv_heads), cache.capacity, start_position, DEVPOS,                     \
        static_cast<int>(tokens), independent_rows, cache.split_o, cache.split_m, cache.split_l)
            const bool octet = decode && cfg.global_kv_group == 32 &&
                               eight_lane_default(cache.capacity);
            const bool packed = pclq && decode && gqa == 16 && cfg.global_kv_group == 32 &&
                                cache.capacity < kEightLaneMinCapacity &&
                                gemm_target() == GemmTarget::Gfx12;
            if (octet) {
                if (position_dev != nullptr) {
                    UKA_ATTN_SPLITK(true, true, position_dev, false);
                } else {
                    UKA_ATTN_SPLITK(false, true, nullptr, false);
                }
            } else if (packed) {
                if (position_dev != nullptr) {
                    UKA_ATTN_SPLITK(true, false, position_dev, true);
                } else {
                    UKA_ATTN_SPLITK(false, false, nullptr, true);
                }
            } else if (position_dev != nullptr) {
                UKA_ATTN_SPLITK(true, false, position_dev, false);
            } else {
                UKA_ATTN_SPLITK(false, false, nullptr, false);
            }
#undef UKA_ATTN_SPLITK
            const dim3 mgrid(static_cast<unsigned>(tokens), static_cast<unsigned>(cfg.q_heads));
            attention_global_splitk_merge_kernel<<<mgrid, static_cast<unsigned>(cfg.head_dim / 4),
                                                  0, stream>>>(
                cache.split_o, cache.split_m, cache.split_l, static_cast<int>(tokens),
                static_cast<int>(cfg.q_heads), splits, out);
            return;
        }
        if (tokens >= 32 && start_position + tokens >= kWmmaPrefillMinKeys &&
            cfg.q_heads % 4 == 0 && gqa % 4 == 0) {
            const dim3 wgrid(static_cast<unsigned>(cfg.q_heads / 4),
                             static_cast<unsigned>(ceil_div(tokens, 16)));
#define UKA_ATTN_WMMA(TAG, DEVPOS)                                                                 \
    attention_global_wmma_kernel<TAG><<<wgrid, 256, 0, stream>>>(                                  \
        q, static_cast<const uint8_t*>(layer.k_packed),                                             \
        static_cast<const uint8_t*>(layer.v_packed),                                                \
        static_cast<const uint16_t*>(layer.k_scale),                                                \
        static_cast<const uint16_t*>(layer.k_offset),                                               \
        static_cast<const uint16_t*>(layer.v_scale),                                                \
        static_cast<const uint16_t*>(layer.v_offset), static_cast<int>(cfg.q_heads),                \
        static_cast<int>(cfg.kv_heads), cache.capacity, start_position, DEVPOS, tokens, out)
            if (position_dev != nullptr) {
                UKA_ATTN_WMMA(true, position_dev);
            } else {
                UKA_ATTN_WMMA(false, nullptr);
            }
#undef UKA_ATTN_WMMA
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(cfg.q_heads));
    const bool heads4 = !decode && cfg.q_heads % 4 == 0 &&
                        (cfg.q_heads / cfg.kv_heads) % 4 == 0;
    const bool heads2 = !decode && cfg.q_heads % 2 == 0 &&
                        (cfg.q_heads / cfg.kv_heads) % 2 == 0;
    if (cfg.head_dim == kGlimmerHeadDim && (!layer.global || cfg.global_kv_group == 32) &&
        (decode || (tokens >= 32 && heads4)) && attention_fast_enabled()) {
        auto launch = [&]<int Heads, bool Global>() {
            const dim3 blocks(static_cast<unsigned>(tokens),
                              static_cast<unsigned>(cfg.q_heads / Heads));
            attention_vectors<Heads, Global><<<blocks, kAttnSplits * 32, 0, stream>>>(
                q, static_cast<const uint16_t*>(layer.k), static_cast<const uint16_t*>(layer.v),
                static_cast<const uint8_t*>(layer.k_packed),
                static_cast<const uint8_t*>(layer.v_packed),
                static_cast<const uint16_t*>(layer.k_scale),
                static_cast<const uint16_t*>(layer.k_offset),
                static_cast<const uint16_t*>(layer.v_scale),
                static_cast<const uint16_t*>(layer.v_offset), static_cast<int>(cfg.q_heads),
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.sliding_window),
                static_cast<int>(cfg.ring_slots()), cache.capacity, start_position, position_dev, out);
        };
        if (layer.global) {
            if (decode) launch.template operator()<1, true>();
            else launch.template operator()<4, true>();
        } else {
            if (decode) launch.template operator()<1, false>();
            else if (pclq && tokens >= 512 && gqa == 16 && gemm_target() == GemmTarget::Gfx12)
                launch.template operator()<8, false>();
            else launch.template operator()<4, false>();
        }
        return;
    }
#define UKA_ATTN_N_GLOBAL(HEADS, GLOBAL, HAS_POS, DEVPOS, GRID)                                        \
    attention_kernel_n<HEADS, GLOBAL, HAS_POS><<<GRID, kAttnSplits * 32, 0, stream>>>(          \
        q, nullptr, nullptr, static_cast<const uint8_t*>(layer.k_packed),                      \
        static_cast<const uint8_t*>(layer.v_packed),                                           \
        static_cast<const uint16_t*>(layer.k_scale),                                           \
        static_cast<const uint16_t*>(layer.k_offset),                                          \
        static_cast<const uint16_t*>(layer.v_scale),                                           \
        static_cast<const uint16_t*>(layer.v_offset), static_cast<int>(cfg.q_heads),           \
        static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim),                        \
        static_cast<int>(cfg.sliding_window), static_cast<int>(cfg.ring_slots()),              \
        cache.capacity, start_position, DEVPOS, tokens, out)
#define UKA_ATTN_N_SWA(HEADS, GLOBAL, HAS_POS, DEVPOS, GRID)                                            \
    attention_kernel_n<HEADS, GLOBAL, HAS_POS><<<GRID, kAttnSplits * 32, 0, stream>>>(          \
        q, static_cast<const uint16_t*>(layer.k), static_cast<const uint16_t*>(layer.v),        \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                                  \
        static_cast<int>(cfg.q_heads), static_cast<int>(cfg.kv_heads),                         \
        static_cast<int>(cfg.head_dim), static_cast<int>(cfg.sliding_window),                  \
        static_cast<int>(cfg.ring_slots()), cache.capacity, start_position, DEVPOS, tokens, out)
#define UKA_ATTN_N_DISPATCH(HEADS, GRID)                                                       \
    do {                                                                                       \
        if (layer.global) {                                                                    \
            if (position_dev != nullptr) {                                                     \
                UKA_ATTN_N_GLOBAL(HEADS, true, true, position_dev, GRID);                            \
            } else {                                                                           \
                UKA_ATTN_N_GLOBAL(HEADS, true, false, nullptr, GRID);                                 \
            }                                                                                  \
        } else {                                                                               \
            if (position_dev != nullptr) {                                                     \
                UKA_ATTN_N_SWA(HEADS, false, true, position_dev, GRID);                              \
            } else {                                                                           \
                UKA_ATTN_N_SWA(HEADS, false, false, nullptr, GRID);                                   \
            }                                                                                  \
        }                                                                                      \
    } while (0)

    if (heads4) {
        const dim3 grid4(static_cast<unsigned>(tokens), static_cast<unsigned>(cfg.q_heads / 4));
        UKA_ATTN_N_DISPATCH(4, grid4);
        return;
    }
    if (heads2) {
        const dim3 grid2(static_cast<unsigned>(tokens), static_cast<unsigned>(cfg.q_heads / 2));
        UKA_ATTN_N_DISPATCH(2, grid2);
        return;
    }
#undef UKA_ATTN_N_DISPATCH
#undef UKA_ATTN_N_SWA
#undef UKA_ATTN_N_GLOBAL
    if (layer.global) {
        if (position_dev != nullptr) {
            attention_kernel<true, true><<<grid, kAttnSplits * 32, 0, stream>>>(
                q, nullptr, nullptr, static_cast<const uint8_t*>(layer.k_packed),
                static_cast<const uint8_t*>(layer.v_packed),
                static_cast<const uint16_t*>(layer.k_scale),
                static_cast<const uint16_t*>(layer.k_offset),
                static_cast<const uint16_t*>(layer.v_scale),
                static_cast<const uint16_t*>(layer.v_offset), static_cast<int>(cfg.q_heads),
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim),
                static_cast<int>(cfg.sliding_window), static_cast<int>(cfg.ring_slots()),
                cache.capacity, start_position, position_dev, tokens, out);
        } else {
            attention_kernel<true, false><<<grid, kAttnSplits * 32, 0, stream>>>(
                q, nullptr, nullptr, static_cast<const uint8_t*>(layer.k_packed),
                static_cast<const uint8_t*>(layer.v_packed),
                static_cast<const uint16_t*>(layer.k_scale),
                static_cast<const uint16_t*>(layer.k_offset),
                static_cast<const uint16_t*>(layer.v_scale),
                static_cast<const uint16_t*>(layer.v_offset), static_cast<int>(cfg.q_heads),
                static_cast<int>(cfg.kv_heads), static_cast<int>(cfg.head_dim),
                static_cast<int>(cfg.sliding_window), static_cast<int>(cfg.ring_slots()),
                cache.capacity, start_position, nullptr, tokens, out);
        }
    } else {
        if (position_dev != nullptr) {
            attention_kernel<false, true><<<grid, kAttnSplits * 32, 0, stream>>>(
                q, static_cast<const uint16_t*>(layer.k), static_cast<const uint16_t*>(layer.v),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                static_cast<int>(cfg.q_heads), static_cast<int>(cfg.kv_heads),
                static_cast<int>(cfg.head_dim), static_cast<int>(cfg.sliding_window),
                static_cast<int>(cfg.ring_slots()), cache.capacity, start_position, position_dev,
                tokens, out);
        } else {
            attention_kernel<false, false><<<grid, kAttnSplits * 32, 0, stream>>>(
                q, static_cast<const uint16_t*>(layer.k), static_cast<const uint16_t*>(layer.v),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                static_cast<int>(cfg.q_heads), static_cast<int>(cfg.kv_heads),
                static_cast<int>(cfg.head_dim), static_cast<int>(cfg.sliding_window),
                static_cast<int>(cfg.ring_slots()), cache.capacity, start_position, nullptr,
                tokens, out);
        }
    }
}

void attention(hipStream_t stream, Cache& cache, int64_t layer_index, const float* q,
               int64_t start_position, int64_t tokens, float* out,
               const int64_t* position_dev) {
    attention_impl(stream, cache, layer_index, q, start_position, tokens, out, position_dev,
                   false, false);
}

void detail::pclq_attention(hipStream_t stream, Cache& cache, int64_t layer_index,
                            const float* q, int64_t start, int64_t count, float* out,
                            const int64_t* position_dev) {
    attention_impl(stream, cache, layer_index, q, start, count, out, position_dev, false, true);
}

void detail::verify_attention(hipStream_t stream, Cache& cache, int64_t layer_index,
                              const float* q, int64_t start, int64_t count, float* out) {
    if (count <= kSplitKvRows) {
        attention_impl(stream, cache, layer_index, q, start, count, out, nullptr, true, true);
        return;
    }
    // A caller may verify more rows than fit in the Split-KV workspace.
    const int64_t stride = cache.config.attn_width();
    for (int64_t t = 0; t < count; ++t)
        attention(stream, cache, layer_index, q + t * stride, start + t, 1, out + t * stride);
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
struct LayerWeights {
    GpuMatrix q_proj;
    GpuMatrix k_proj;
    GpuMatrix v_proj;
    GpuMatrix gate_proj;
    GpuMatrix o_proj;
    GpuMatrix ffn_gate;
    GpuMatrix ffn_up;
    GpuMatrix ffn_down;
    void* input_norm = nullptr;
    void* post_attention_norm = nullptr;
    void* pre_feedforward_norm = nullptr;
    void* post_feedforward_norm = nullptr;
};

struct Model {
    std::shared_ptr<Pclq> pclq;
    GlimmerConfig config;
    GpuMatrix embed;
    GpuMatrix lm_head;
    void* final_norm = nullptr;
    std::vector<LayerWeights> layers;

    // Scratch (grown on demand).
    int64_t max_tokens = 0;
    int64_t max_logit_rows = 0;
    int32_t* tokens_dev = nullptr;
    // Device scalar read by the kernels when they run inside a captured graph.
    int64_t* position_dev = nullptr;
    float* x = nullptr;
    float* normed = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* gate = nullptr;
    float* attn = nullptr;
    float* proj = nullptr;
    float* ffn = nullptr;
    float* ffn_up = nullptr;
    float* down = nullptr;
    int8_t* act_codes = nullptr;
    int8_t* act_hi = nullptr;
    int8_t* act_lo = nullptr;
    int32_t* act_sums = nullptr;
    uint16_t* act_scale = nullptr;
    float* logits_dev = nullptr;
    // Verify scratch: the pre-write snapshot of the block rows and the tap rows.
    // The snapshot is per layer so that a verify block can be rolled back after
    // its logits are known (the accept length is only known then).
    int64_t max_block = 0;
    int64_t max_tap = 0;
    float* tap_dev = nullptr;
    std::vector<uint16_t*> swa_k_save;
    std::vector<uint16_t*> swa_v_save;
    std::vector<uint8_t*> global_k_save;
    std::vector<uint8_t*> global_v_save;
    std::vector<uint16_t*> global_param_save;
    // Set by the last forward that staged its rows.
    bool staged = false;
    int64_t staged_start = 0;
    int64_t staged_count = 0;
    // Plain M=1 decode graph (see forward_decode). The captured kernel arguments
    // point at the scratch buffers above, so any scratch reallocation has to
    // destroy the graph as well.
    hipGraphExec_t decode_graph_exec = nullptr;
    hipGraph_t decode_graph = nullptr;
    hipStream_t decode_stream = nullptr;
    uint64_t decode_cache = 0;
    std::array<hipGraphExec_t, 3> verify_exec{};
    uint64_t verify_cache = 0;
    std::vector<int64_t> verify_taps;
    size_t bytes = 0;
};

namespace {

void release_verify_graph(Model& model) {
    for (auto& exec : model.verify_exec) {
        if (exec) (void)hipGraphExecDestroy(exec);
        exec = nullptr;
    }
    model.verify_cache = 0;
    model.verify_taps.clear();
}

void release_decode_graph(Model& model) {
    if (model.decode_graph_exec != nullptr) {
        (void)hipGraphExecDestroy(model.decode_graph_exec);
        model.decode_graph_exec = nullptr;
    }
    if (model.decode_graph != nullptr) {
        (void)hipGraphDestroy(model.decode_graph);
        model.decode_graph = nullptr;
    }
    if (model.decode_stream != nullptr) {
        if (!model.pclq) (void)hipStreamDestroy(model.decode_stream);
        model.decode_stream = nullptr;
    }
    model.decode_cache = 0;
}

void release_model_scratch(Model& model) {
    release_verify_graph(model);
    release_decode_graph(model);
    device_free(model.tokens_dev);
    device_free(model.position_dev);
    device_free(model.x);
    device_free(model.normed);
    device_free(model.q);
    device_free(model.k);
    device_free(model.v);
    device_free(model.gate);
    device_free(model.attn);
    device_free(model.proj);
    device_free(model.ffn);
    device_free(model.ffn_up);
    device_free(model.down);
    device_free(model.act_codes);
    device_free(model.act_hi);
    device_free(model.act_lo);
    device_free(model.act_sums);
    device_free(model.act_scale);
    device_free(model.logits_dev);
    device_free(model.tap_dev);
    for (uint16_t*& ptr : model.swa_k_save) device_free(ptr);
    for (uint16_t*& ptr : model.swa_v_save) device_free(ptr);
    for (uint8_t*& ptr : model.global_k_save) device_free(ptr);
    for (uint8_t*& ptr : model.global_v_save) device_free(ptr);
    for (uint16_t*& ptr : model.global_param_save) device_free(ptr);
    model.swa_k_save.clear();
    model.swa_v_save.clear();
    model.global_k_save.clear();
    model.global_v_save.clear();
    model.global_param_save.clear();
    model.staged = false;
    model.max_tokens = 0;
    model.max_logit_rows = 0;
    model.max_block = 0;
    model.max_tap = 0;
}

bool ensure_verify_scratch(Model& model, int64_t rows, int64_t taps, std::string& error) {
    const GlimmerConfig& cfg = model.config;
    if (rows <= model.max_block && taps <= model.max_tap) return true;
    release_verify_graph(model);
    const int64_t block = std::max(rows, model.max_block);
    // At least one row so the pointer is non-null even without tap layers.
    const int64_t tap_count = std::max<int64_t>(1, std::max(taps, model.max_tap));
    const int64_t groups = cfg.head_dim / cfg.global_kv_group;
    device_free(model.tap_dev);
    for (uint16_t*& ptr : model.swa_k_save) device_free(ptr);
    for (uint16_t*& ptr : model.swa_v_save) device_free(ptr);
    for (uint8_t*& ptr : model.global_k_save) device_free(ptr);
    for (uint8_t*& ptr : model.global_v_save) device_free(ptr);
    for (uint16_t*& ptr : model.global_param_save) device_free(ptr);
    model.swa_k_save.assign(static_cast<size_t>(cfg.layers), nullptr);
    model.swa_v_save.assign(static_cast<size_t>(cfg.layers), nullptr);
    model.global_k_save.assign(static_cast<size_t>(cfg.layers), nullptr);
    model.global_v_save.assign(static_cast<size_t>(cfg.layers), nullptr);
    model.global_param_save.assign(static_cast<size_t>(cfg.layers), nullptr);
    model.max_block = 0;
    model.max_tap = 0;
    model.staged = false;
    const size_t swa = static_cast<size_t>(block * cfg.kv_width());
    const size_t packed = static_cast<size_t>(block * cfg.kv_heads * (cfg.head_dim / 2));
    const size_t params = static_cast<size_t>(block * cfg.kv_heads * groups);
    model.tap_dev = device_alloc<float>(static_cast<size_t>(block * tap_count * cfg.hidden) *
                                            sizeof(float),
                                        error, "tap rows");
    for (int64_t l = 0; l < cfg.layers; ++l) {
        if (cfg.global_layer(l)) {
            model.global_k_save[static_cast<size_t>(l)] =
                device_alloc<uint8_t>(packed, error, "global k save");
            model.global_v_save[static_cast<size_t>(l)] =
                device_alloc<uint8_t>(packed, error, "global v save");
            model.global_param_save[static_cast<size_t>(l)] =
                device_alloc<uint16_t>(params * 4 * sizeof(uint16_t), error, "global param save");
            if (model.global_k_save[static_cast<size_t>(l)] == nullptr ||
                model.global_v_save[static_cast<size_t>(l)] == nullptr ||
                model.global_param_save[static_cast<size_t>(l)] == nullptr) {
                release_model_scratch(model);
                return false;
            }
        } else {
            model.swa_k_save[static_cast<size_t>(l)] =
                device_alloc<uint16_t>(swa * sizeof(uint16_t), error, "swa k save");
            model.swa_v_save[static_cast<size_t>(l)] =
                device_alloc<uint16_t>(swa * sizeof(uint16_t), error, "swa v save");
            if (model.swa_k_save[static_cast<size_t>(l)] == nullptr ||
                model.swa_v_save[static_cast<size_t>(l)] == nullptr) {
                release_model_scratch(model);
                return false;
            }
        }
    }
    if (model.tap_dev == nullptr) {
        release_model_scratch(model);
        return false;
    }
    model.max_block = block;
    model.max_tap = tap_count;
    return true;
}

bool ensure_scratch(Model& model, int64_t tokens, int64_t logit_rows, std::string& error) {
    const GlimmerConfig& cfg = model.config;
    if (tokens > model.max_tokens) {
        release_model_scratch(model);
        const size_t t = static_cast<size_t>(tokens);
        const int64_t max_cols = std::max({cfg.hidden, cfg.attn_width(), cfg.intermediate});
        auto alloc = [&](void** dst, size_t bytes, const char* what) {
            *dst = device_alloc(bytes, error, what);
            return *dst != nullptr;
        };
        if (!alloc(reinterpret_cast<void**>(&model.tokens_dev), t * sizeof(int32_t), "tokens") ||
            !alloc(reinterpret_cast<void**>(&model.position_dev), sizeof(int64_t), "position") ||
            !alloc(reinterpret_cast<void**>(&model.x), t * cfg.hidden * sizeof(float), "x") ||
            !alloc(reinterpret_cast<void**>(&model.normed), t * cfg.hidden * sizeof(float), "normed") ||
            !alloc(reinterpret_cast<void**>(&model.q), t * cfg.attn_width() * sizeof(float), "q") ||
            !alloc(reinterpret_cast<void**>(&model.k), t * cfg.kv_width() * sizeof(float), "k") ||
            !alloc(reinterpret_cast<void**>(&model.v), t * cfg.kv_width() * sizeof(float), "v") ||
            !alloc(reinterpret_cast<void**>(&model.gate), t * cfg.attn_width() * sizeof(float), "gate") ||
            !alloc(reinterpret_cast<void**>(&model.attn), t * cfg.attn_width() * sizeof(float), "attn") ||
            !alloc(reinterpret_cast<void**>(&model.proj), t * cfg.hidden * sizeof(float), "proj") ||
            !alloc(reinterpret_cast<void**>(&model.ffn), t * cfg.intermediate * sizeof(float), "ffn") ||
            !alloc(reinterpret_cast<void**>(&model.ffn_up), t * cfg.intermediate * sizeof(float), "ffn_up") ||
            !alloc(reinterpret_cast<void**>(&model.down), t * cfg.hidden * sizeof(float), "down") ||
            !alloc(reinterpret_cast<void**>(&model.act_codes), t * max_cols, "act codes") ||
            !alloc(reinterpret_cast<void**>(&model.act_hi), t * (max_cols / 2), "act hi") ||
            !alloc(reinterpret_cast<void**>(&model.act_lo), t * (max_cols / 2), "act lo") ||
            !alloc(reinterpret_cast<void**>(&model.act_sums), t * (max_cols / 256) * sizeof(int32_t),
                   "act sums") ||
            !alloc(reinterpret_cast<void**>(&model.act_scale), t * sizeof(uint16_t), "act scale")) {
            release_model_scratch(model);
            return false;
        }
        model.max_tokens = tokens;
    }
    if (model.position_dev == nullptr) {
        model.position_dev = device_alloc<int64_t>(sizeof(int64_t), error, "position");
        if (model.position_dev == nullptr) return false;
    }
    if (logit_rows > model.max_logit_rows) {
        release_verify_graph(model);
        release_decode_graph(model);
        device_free(model.logits_dev);
        model.logits_dev = device_alloc<float>(static_cast<size_t>(logit_rows * cfg.vocab) * sizeof(float),
                                        error, "logits");
        if (model.logits_dev == nullptr) {
            model.max_logit_rows = 0;
            return false;
        }
        model.max_logit_rows = logit_rows;
    }
    return true;
}

} // namespace

Model* create_model(const GlimmerWeights& weights, std::string& error) {
    if (!weights.validate(error)) return nullptr;
    auto model = std::make_unique<Model>();
    model->config = weights.config;
    const GlimmerConfig& cfg = weights.config;

    auto upload_boundary = [&](GpuMatrix& dst, const FractionalMatrix& q4,
                               const std::vector<uint16_t>& bits) {
        if (bits.empty()) return upload_matrix_impl(dst, q4, error);
        dst.rows = weights.config.vocab;
        dst.cols = weights.config.hidden;
        dst.bf16 = true;
        const size_t bytes = bits.size() * sizeof(uint16_t);
        dst.packed = device_alloc(bytes, error, "BF16 boundary");
        return dst.packed && upload(dst.packed, bits.data(), bytes, error, "BF16 boundary");
    };
    if (!upload_boundary(model->embed, weights.embed_tokens, weights.bf16_embed) ||
        !upload_boundary(model->lm_head, weights.lm_head, weights.bf16_head) ||
        !upload_vector(model->final_norm, weights.final_norm, error, "final norm")) {
        destroy_model(model.release());
        return nullptr;
    }

    // Repack only the output projection. Keep the input embedding randomly
    // addressable, and discard the original device copy only after success.
    size_t head_bytes = weights.bf16_head.size() * sizeof(uint16_t);
    if (model->lm_head.bf16 && !weights.pclq_dense &&
        gemm_target() == GemmTarget::Gfx12) {
        auto& head = model->lm_head;
        uint32_t* packed = nullptr;
        size_t bytes = 0;
        if (!detail::pack_bf16_head(head.view().bf16, static_cast<int>(head.rows),
                                    static_cast<int>(head.cols), packed, bytes, error)) {
            destroy_model(model.release());
            return nullptr;
        }
        if (packed) {
            device_free(head.packed);
            head.packed = packed;
            head.coded = true;
            head_bytes = bytes;
        }
    }

    size_t pclq_bytes = 0;
    if (!weights.pclq_cache.empty()) {
#ifdef UKA_PCLQ
        model->pclq = load_pclq(weights.pclq_cache, weights.pclq_dense, pclq_bytes, error);
#else
        error = "configure UKA_PCLQ_KIT to enable the PCLQ decoder";
#endif
        if (!model->pclq) {
            destroy_model(model.release());
            return nullptr;
        }
    }
    model->layers.resize(static_cast<size_t>(cfg.layers));
    for (int64_t i = 0; i < cfg.layers; ++i) {
        const GlimmerLayerWeights& src = weights.layers[static_cast<size_t>(i)];
        LayerWeights& dst = model->layers[static_cast<size_t>(i)];
        if (!model->pclq && (!upload_matrix_impl(dst.q_proj, src.q_proj, error) ||
            !upload_matrix_impl(dst.k_proj, src.k_proj, error) ||
            !upload_matrix_impl(dst.v_proj, src.v_proj, error) ||
            !upload_matrix_impl(dst.gate_proj, src.gate_proj, error) ||
            !upload_matrix_impl(dst.o_proj, src.o_proj, error) ||
            !upload_matrix_impl(dst.ffn_gate, src.ffn_gate, error) ||
            !upload_matrix_impl(dst.ffn_up, src.ffn_up, error) ||
            !upload_matrix_impl(dst.ffn_down, src.ffn_down, error))) {
            destroy_model(model.release());
            return nullptr;
        }
        if (!upload_vector(dst.input_norm, src.input_norm, error, "input norm") ||
            !upload_vector(dst.post_attention_norm, src.post_attention_norm, error, "post attn norm") ||
            !upload_vector(dst.pre_feedforward_norm, src.pre_feedforward_norm, error, "pre ffn norm") ||
            !upload_vector(dst.post_feedforward_norm, src.post_feedforward_norm, error,
                           "post ffn norm")) {
            destroy_model(model.release());
            return nullptr;
        }
    }
    size_t total = weights.embed_tokens.packed.size() +
                   weights.embed_tokens.scale_bits.size() * sizeof(uint16_t) +
                   weights.embed_tokens.offset_bits.size() * sizeof(uint16_t) +
                   weights.lm_head.packed.size() +
                   weights.lm_head.scale_bits.size() * sizeof(uint16_t) +
                   weights.lm_head.offset_bits.size() * sizeof(uint16_t) +
                   cfg.hidden * sizeof(float);
    const size_t boundary_bytes = total;
    for (const GlimmerLayerWeights& layer : weights.layers) {
        for (const FractionalMatrix* matrix : {&layer.q_proj, &layer.k_proj, &layer.v_proj,
                                               &layer.gate_proj, &layer.o_proj, &layer.ffn_gate,
                                               &layer.ffn_up, &layer.ffn_down}) {
            total += matrix->packed.size() + (matrix->scale_bits.size() +
                                              matrix->offset_bits.size()) *
                                                 sizeof(uint16_t);
        }
        total += 4 * cfg.hidden * sizeof(float);
    }
    if (cfg.layers == 52 && cfg.hidden == 6656 && cfg.intermediate == 19968) {
        const size_t projections = pclq_bytes + total - boundary_bytes -
                                   4 * cfg.hidden * cfg.layers * sizeof(float);
        std::printf("resident projection bytes=%zu\n", projections);
    }
    model->bytes = total + pclq_bytes + 2 * weights.bf16_embed.size() + head_bytes;
    return model.release();
}

void destroy_model(Model* model) {
    if (model == nullptr) return;
    model->embed.release();
    model->lm_head.release();
    device_free(model->final_norm);
    for (LayerWeights& layer : model->layers) {
        layer.q_proj.release();
        layer.k_proj.release();
        layer.v_proj.release();
        layer.gate_proj.release();
        layer.o_proj.release();
        layer.ffn_gate.release();
        layer.ffn_up.release();
        layer.ffn_down.release();
        device_free(layer.input_norm);
        device_free(layer.post_attention_norm);
        device_free(layer.pre_feedforward_norm);
        device_free(layer.post_feedforward_norm);
    }
    release_model_scratch(*model);
    delete model;
}

size_t model_bytes(const Model& model) { return model.bytes; }

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
// Use the FFN workspaces for packed K and V until the following matmul.
// Only fixed-position prefill can use the host position. A captured decode
// may read a new position on every replay.
void detail::pclq_residual(hipStream_t stream, int rows, const float* x, const float* post_weight,
                           const float* next_weight, float* residual, float* next,
                           float post_eps, float next_eps) {
    pclq_residual_kernel<<<rows, 256, 0, stream>>>(x, post_weight, next_weight, residual, next,
                                                   post_eps, next_eps);
}

void detail::pclq_qk(hipStream_t stream, int rows, float* q, float* k, const float* v, bool global,
                     bool kv_only, float eps, float q_scale, float theta, int64_t start,
                     const int64_t* position_dev, int ring, uint16_t* k_cache, uint16_t* v_cache,
                     uint16_t* k_save, uint16_t* v_save) {
    constexpr int waves = 4;
    const int q_rows = kv_only ? 0 : 32 * rows;
    const int blocks = (q_rows + 2 * rows + waves - 1) / waves;
    auto run = [&]<bool Global>() {
        pclq_qk_kernel<Global><<<blocks, waves * 32, 0, stream>>>(
            q, k, v, q_rows, rows, eps, q_scale, theta, start, position_dev, ring,
            k_cache, v_cache, k_save, v_save);
    };
    if (global) run.template operator()<true>();
    else run.template operator()<false>();
}

bool detail::packed_attention(hipStream_t stream, const Cache& cache, int64_t layer_index,
                              const float* q, int64_t start, int64_t count, float* out,
                              std::span<float> key_tmp, std::span<float> value_tmp, bool pclq) {
    if (layer_index < 0 || size_t(layer_index) >= cache.layers.size() ||
        start < 0 || count > cache.capacity - start) {
        return false;
    }
    const auto& cfg = cache.config;
    const auto& layer = cache.layers[static_cast<size_t>(layer_index)];
    const int64_t capacity = cache.capacity;
    const int64_t keys = start + count;
    if (!layer.global || count < 128 || count % 16 || start % 16 ||
        keys < kWmmaPrefillMinKeys || keys > INT32_MAX - 31 ||
        cfg.head_dim != kGlimmerHeadDim || cfg.global_kv_group != 32 ||
        cfg.q_heads % cfg.kv_heads || (cfg.q_heads / cfg.kv_heads) % 4) {
        return false;
    }
    const int tiles = static_cast<int>((keys + 31) / 32);
    const size_t floats = size_t(tiles) * 16 * cfg.kv_width();
    if (floats > key_tmp.size() || floats > value_tmp.size() ||
        !attention_fast_enabled() || gemm_target() != GemmTarget::Gfx12) {
        return false;
    }
    const dim3 grid(tiles, static_cast<unsigned>(cfg.kv_heads));
    auto* k = reinterpret_cast<half8*>(key_tmp.data());
    auto* v = reinterpret_cast<half8*>(value_tmp.data());
    expand_global_fragments<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(layer.k_packed), static_cast<const uint16_t*>(layer.k_scale),
        static_cast<const uint16_t*>(layer.k_offset), capacity, static_cast<int>(keys), false, k);
    expand_global_fragments<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(layer.v_packed), static_cast<const uint16_t*>(layer.v_scale),
        static_cast<const uint16_t*>(layer.v_offset), capacity, static_cast<int>(keys), true, v);
    const dim3 rows(static_cast<unsigned>(cfg.q_heads / 4), static_cast<unsigned>(count / 16));
    if (pclq && cfg.q_heads == 32 && cfg.kv_heads == 2) {
        attend_wave<<<rows, 128, 0, stream>>>(
            q, k, v, static_cast<int>(cfg.q_heads), static_cast<int>(cfg.kv_heads),
            static_cast<int>(keys), static_cast<int>(start), out);
        return true;
    }
    attend_fragments<<<rows, 256, 0, stream>>>(
        q, k, v, static_cast<int>(cfg.q_heads), static_cast<int>(cfg.kv_heads),
        static_cast<int>(keys), static_cast<int>(start), out);
    return true;
}

namespace {

// Runs the layer stack for a batch that has already been validated, uploaded and
// made resident. The kernels read the token ids from `tokens_dev` and the start
// position from `position_dev`, so this body can be captured into a HIP graph
// and replayed with new scalars.
bool forward_chunk_body(Model& model, Cache& cache, int64_t count, int64_t start_position,
                        int64_t logit_rows, bool emit_logits, const VerifyOptions& opts,
                        hipStream_t stream, std::string& error) {
    const GlimmerConfig& cfg = model.config;
    const int64_t commit = opts.commit_rows == 0 ? count : opts.commit_rows;
    const int64_t tap_count = static_cast<int64_t>(opts.tap_layers.size());

    const int64_t hidden = cfg.hidden;
    const int64_t aw = cfg.attn_width();
    const int64_t inter = cfg.intermediate;
    ActivationView act{model.act_codes, model.act_sums, model.act_scale, model.act_hi,
                       model.act_lo};

    // Each staged query uses its own partition of the decode reduction.
    // The KV ring has slack for all rows of the verification block.
    const bool verify = model.pclq && opts.keep_rollback_staging && count > 1;
    const bool wide = count == 1 || verify;
    // Both Wave32 targets preserve the original 256-lane RMS reduction
    // and the Q/K pairings. PCLQ needs the normalized values, not W4A8 codes.
    const bool paired = model.pclq && hidden == 6656 && cfg.q_heads == 32 &&
                        cfg.kv_heads == 2 && cfg.head_dim == 128 &&
                        (gemm_target() == GemmTarget::Gfx12 || gemm_target() == GemmTarget::Gfx1151);
    embedding_lookup(stream, model.embed.view(), model.tokens_dev, count, model.x);
    rmsnorm(stream, model.x, nullptr, count, hidden, cfg.rms_norm_eps, 1.0f, model.normed);

    for (int64_t i = 0; i < cfg.layers; ++i) {
        const LayerWeights& layer = model.layers[static_cast<size_t>(i)];
        const bool global = cfg.global_layer(i);
        // Intermediate chunks publish no logits. Once the last layer's
        // cache is complete, only taps or rollback can observe further work.
        const bool kv_only = count > 1 && i + 1 == cfg.layers && !emit_logits &&
                             !tap_count && commit == count && !opts.keep_rollback_staging;

        // The previous layer produces both the residual and the next
        // normalized input. PCLQ does not consume W4A8 activation codes.
        if (!paired || i == 0) {
            launch_rmsnorm_quantize(stream, count, wide, model.normed,
                                    static_cast<const float*>(layer.input_norm),
                                    static_cast<int>(hidden), cfg.rms_norm_eps, 1.0f, model.x,
                                    act.scale_bits, act.codes, act.group_sums, act.codes_hi,
                                    act.codes_lo);
        }
        {
#ifdef UKA_PCLQ
            if (model.pclq) {
                project_qkvg(*model.pclq, 8 * i, model.x, model.q, model.k, model.v,
                             model.gate, count, kv_only);
            } else
#endif
            if (count == 1) {
                w4a8_gemv_multi(stream, layer.q_proj.view(), layer.k_proj.view(),
                                layer.v_proj.view(), layer.gate_proj.view(), act, model.q,
                                model.k, model.v, model.gate);
            } else {
                if (!kv_only) {
                    w4a8_matmul(stream, layer.q_proj.view(), act, count, model.q);
                }
                w4a8_matmul(stream, layer.k_proj.view(), act, count, model.k);
                w4a8_matmul(stream, layer.v_proj.view(), act, count, model.v);
                if (!kv_only) {
                    w4a8_matmul(stream, layer.gate_proj.view(), act, count, model.gate);
                }
            }
        }

        const int64_t q_rows = kv_only ? 0 : count * cfg.q_heads;
        const int64_t qk_blocks = q_rows + count * cfg.kv_heads;
        LayerCache& lc = cache.layers[static_cast<size_t>(i)];
        const int64_t groups = cfg.head_dim / cfg.global_kv_group;
        const bool undo = commit < count;
        const bool stage = undo || opts.keep_rollback_staging;
        if (paired) {
            const size_t layer_id = static_cast<size_t>(i);
            detail::pclq_qk(stream, static_cast<int>(count), model.q, model.k, model.v, global,
                            kv_only, cfg.rms_norm_eps, cfg.qk_scale, static_cast<float>(cfg.rope_theta),
                            start_position, model.position_dev, static_cast<int>(cfg.ring_slots()),
                            static_cast<uint16_t*>(lc.k), static_cast<uint16_t*>(lc.v),
                            !global && stage ? model.swa_k_save[layer_id] : nullptr,
                            !global && stage ? model.swa_v_save[layer_id] : nullptr);
        } else {
            qk_rmsnorm_kernel<<<static_cast<unsigned>(qk_blocks), kNormThreads, 0, stream>>>(
                model.q, model.k, q_rows, count * cfg.kv_heads,
                static_cast<int>(cfg.head_dim), cfg.rms_norm_eps, cfg.qk_scale, 1.0f);
            if (!global) {
                if (model.position_dev != nullptr) {
                    qk_rope_kernel<true><<<static_cast<unsigned>(qk_blocks), 32, 0, stream>>>(
                        model.q, model.k, q_rows, count * cfg.kv_heads, cfg.q_heads,
                        cfg.kv_heads, static_cast<int>(cfg.head_dim), start_position,
                        model.position_dev, static_cast<float>(cfg.rope_theta));
                } else {
                    qk_rope_kernel<false><<<static_cast<unsigned>(qk_blocks), 32, 0, stream>>>(
                        model.q, model.k, q_rows, count * cfg.kv_heads, cfg.q_heads,
                        cfg.kv_heads, static_cast<int>(cfg.head_dim), start_position, nullptr,
                        static_cast<float>(cfg.rope_theta));
                }
            }
        }
        if (stage && (global || !paired)) {
            const dim3 save_grid(static_cast<unsigned>(count), static_cast<unsigned>(cfg.kv_heads));
            if (lc.global) {
                uint16_t* params = model.global_param_save[static_cast<size_t>(i)];
                const int64_t stride = count * cfg.kv_heads * groups;
                global_rows_save_kernel<<<save_grid, 128, 0, stream>>>(
                    model.global_k_save[static_cast<size_t>(i)],
                    model.global_v_save[static_cast<size_t>(i)], params, params + stride,
                    params + 2 * stride, params + 3 * stride,
                    static_cast<const uint8_t*>(lc.k_packed),
                    static_cast<const uint8_t*>(lc.v_packed),
                    static_cast<const uint16_t*>(lc.k_scale),
                    static_cast<const uint16_t*>(lc.k_offset),
                    static_cast<const uint16_t*>(lc.v_scale),
                    static_cast<const uint16_t*>(lc.v_offset), static_cast<int>(cfg.head_dim),
                    static_cast<int>(groups), cache.capacity, start_position, count, model.position_dev);
            } else {
                swa_rows_save_kernel<<<save_grid, 128, 0, stream>>>(
                    model.swa_k_save[static_cast<size_t>(i)],
                    model.swa_v_save[static_cast<size_t>(i)], static_cast<const uint16_t*>(lc.k),
                    static_cast<const uint16_t*>(lc.v), static_cast<int>(cfg.head_dim),
                    static_cast<int>(cfg.ring_slots()), start_position, count, model.position_dev);
            }
        }
        if (global || !paired) {
            kv_store(stream, cache, i, start_position, count, model.k, model.v, model.position_dev);
        }
        if (kv_only) break;
        const size_t slots = static_cast<size_t>(count * inter);
        if (verify) {
            if (count <= kSplitKvRows)
                attention_impl(stream, cache, i, model.q, start_position, count, model.attn,
                               model.position_dev, true, true);
            else
                detail::verify_attention(stream, cache, i, model.q, start_position, count, model.attn);
        } else if (!global || count < 128 ||
            !detail::packed_attention(stream, cache, i, model.q, start_position, count, model.attn,
                                      {model.ffn, slots}, {model.ffn_up, slots},
                                      model.pclq != nullptr)) {
            if (model.pclq)
                detail::pclq_attention(stream, cache, i, model.q, start_position, count, model.attn,
                                       model.position_dev);
            else
                attention(stream, cache, i, model.q, start_position, count, model.attn,
                          model.position_dev);
        }
        if (undo) {
            const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(cfg.kv_heads));
            if (lc.global) {
                uint16_t* params = model.global_param_save[static_cast<size_t>(i)];
                const int64_t stride = count * cfg.kv_heads * groups;
                global_rows_restore_kernel<<<grid, 128, 0, stream>>>(
                    static_cast<uint8_t*>(lc.k_packed), static_cast<uint8_t*>(lc.v_packed),
                    static_cast<uint16_t*>(lc.k_scale), static_cast<uint16_t*>(lc.k_offset),
                    static_cast<uint16_t*>(lc.v_scale), static_cast<uint16_t*>(lc.v_offset),
                    model.global_k_save[static_cast<size_t>(i)],
                    model.global_v_save[static_cast<size_t>(i)], params, params + stride,
                    params + 2 * stride, params + 3 * stride, static_cast<int>(cfg.head_dim),
                    static_cast<int>(groups), cache.capacity, start_position,
                    static_cast<int>(count), static_cast<int>(commit));
            } else {
                swa_rows_restore_kernel<<<grid, 128, 0, stream>>>(
                    static_cast<uint16_t*>(lc.k), static_cast<uint16_t*>(lc.v),
                    model.swa_k_save[static_cast<size_t>(i)],
                    model.swa_v_save[static_cast<size_t>(i)], static_cast<int>(cfg.head_dim),
                    static_cast<int>(cfg.ring_slots()), start_position, static_cast<int>(count),
                    static_cast<int>(commit));
            }
        }

#ifdef UKA_PCLQ
        if (!model.pclq || !project_gated(*model.pclq, 8 * i + 4, model.attn, model.gate,
                                           model.proj, count))
#endif
        {
            launch_gating_quantize(stream, count, wide, model.attn, model.gate,
                                   static_cast<int>(aw), act.scale_bits, act.codes, act.group_sums,
                                   act.codes_hi, act.codes_lo);
#ifdef UKA_PCLQ
            if (model.pclq) project(*model.pclq, 8 * i + 4, model.attn, model.proj, count);
            else
#endif
                w4a8_matmul(stream, layer.o_proj.view(), act, count, model.proj);
        }
        if (paired) {
            detail::pclq_residual(
                stream, static_cast<int>(count), model.proj,
                static_cast<const float*>(layer.post_attention_norm),
                static_cast<const float*>(layer.pre_feedforward_norm), model.normed, model.x,
                cfg.post_norm_eps, cfg.post_norm_eps);
        } else {
            launch_rmsnorm_add(stream, count, wide, model.proj,
                               static_cast<const float*>(layer.post_attention_norm),
                               static_cast<int>(hidden), cfg.post_norm_eps, 1.0f, model.normed);
            launch_rmsnorm_quantize(stream, count, wide, model.normed,
                                    static_cast<const float*>(layer.pre_feedforward_norm),
                                    static_cast<int>(hidden), cfg.post_norm_eps, 1.0f, model.x,
                                    act.scale_bits, act.codes, act.group_sums, act.codes_hi,
                                    act.codes_lo);
        }
        {
#ifdef UKA_PCLQ
            if (model.pclq) {
                project_gate_up(*model.pclq, 8 * i + 5, model.x, model.ffn, model.ffn_up, count);
            } else
#endif
            {
                w4a8_matmul(stream, layer.ffn_gate.view(), act, count, model.ffn);
                w4a8_matmul(stream, layer.ffn_up.view(), act, count, model.ffn_up);
            }
#ifdef UKA_PCLQ
            if (!model.pclq || !project_gated(*model.pclq, 8 * i + 7, model.ffn, model.ffn_up,
                                               model.down, count))
#endif
            {
                launch_swiglu_quantize(stream, count, wide, model.ffn, model.ffn_up,
                                       static_cast<int>(inter), act.scale_bits, act.codes,
                                       act.group_sums, act.codes_hi, act.codes_lo);
#ifdef UKA_PCLQ
                if (model.pclq) project(*model.pclq, 8 * i + 7, model.ffn, model.down, count);
                else
#endif
                    w4a8_matmul(stream, layer.ffn_down.view(), act, count, model.down);
            }
        }
        if (paired && i + 1 < cfg.layers) {
            const auto& next = model.layers[static_cast<size_t>(i + 1)];
            detail::pclq_residual(
                stream, static_cast<int>(count), model.down,
                static_cast<const float*>(layer.post_feedforward_norm),
                static_cast<const float*>(next.input_norm), model.normed, model.x,
                cfg.post_norm_eps, cfg.rms_norm_eps);
        } else {
            launch_rmsnorm_add(stream, count, wide, model.down,
                               static_cast<const float*>(layer.post_feedforward_norm),
                               static_cast<int>(hidden), cfg.post_norm_eps, 1.0f, model.normed);
        }
        for (int64_t t = 0; t < tap_count; ++t) {
            if (opts.tap_layers[static_cast<size_t>(t)] != i) continue;
            // The host buffer is [token][tap][hidden], so the device copy is strided.
            if (!hip_ok(hipMemcpy2DAsync(model.tap_dev + t * hidden,
                                         static_cast<size_t>(tap_count * hidden) * sizeof(float),
                                         model.normed, static_cast<size_t>(hidden) * sizeof(float),
                                         static_cast<size_t>(hidden) * sizeof(float),
                                         static_cast<size_t>(count), hipMemcpyDeviceToDevice,
                                         stream),
                        error, "tap copy")) {
                return false;
            }
        }
    }

    if (!emit_logits) return true;

    const int64_t logit_offset = count - logit_rows;
    {
        launch_rmsnorm_quantize(stream, logit_rows, logit_rows == 1 || verify,
                                model.normed + logit_offset * hidden,
                                static_cast<const float*>(model.final_norm),
                                static_cast<int>(hidden), cfg.rms_norm_eps, 1.0f,
                                model.x + logit_offset * hidden, act.scale_bits, act.codes,
                                act.group_sums, act.codes_hi, act.codes_lo);
    }
    if (model.lm_head.bf16)
        bf16_head(stream, model.lm_head.view(), model.x + logit_offset * hidden, logit_rows,
                   model.logits_dev, model.proj);
    else w4a8_matmul(stream, model.lm_head.view(), act, logit_rows, model.logits_dev);
    const int64_t logit_count = logit_rows * cfg.vocab;
    finalize_logits_kernel<<<static_cast<unsigned>(ceil_div(logit_count, 256)), 256, 0, stream>>>(
        model.logits_dev, logit_count, cfg.output_multiplier, cfg.logit_softcap);
    if (!opts.greedy_ids.empty()) {
        // The input ids and FFN workspaces are dead after the layer stack.
        candidates::argmax(stream, model.logits_dev, logit_rows, cfg.vocab, model.ffn, model.tokens_dev);
    }
    return true;
}

} // namespace

bool supports_greedy_verify(const Model& model) {
    return model.pclq && model.config.vocab == 202048 && model.config.intermediate >= 1024 &&
           (gemm_target() == GemmTarget::Gfx12 || gemm_target() == GemmTarget::Gfx1151);
}

bool forward_chunk(Model& model, Cache& cache, std::span<const int32_t> tokens,
                   int64_t start_position, int64_t logit_tokens, std::span<float> logits,
                   const VerifyOptions& opts, std::string& error) {
    const GlimmerConfig& cfg = model.config;
    const int64_t count = static_cast<int64_t>(tokens.size());
    if (count <= 0) {
        error = "empty token batch";
        return false;
    }
    if (start_position < 0 || start_position + count > cache.capacity) {
        error = "position range exceeds the KV cache capacity";
        return false;
    }
    if (cache.config.hidden != cfg.hidden || cache.layers.size() != model.layers.size()) {
        error = "KV cache does not match the model";
        return false;
    }
    const bool emit_logits = logit_tokens >= 0;
    const int64_t logit_rows = !emit_logits ? 0 : (logit_tokens == 0 ? count : logit_tokens);
    if (logit_rows > count) {
        error = "logit_tokens exceeds the token batch";
        return false;
    }
    if (!opts.greedy_ids.empty()) {
        if (!supports_greedy_verify(model) || !opts.keep_rollback_staging ||
            !logits.empty() || logit_rows != count || opts.greedy_ids.size() != tokens.size()) {
            error = "greedy verification needs one id per staged row and an empty logits buffer";
            return false;
        }
    } else if (emit_logits) {
        if (logits.size() != static_cast<size_t>(logit_rows * cfg.vocab)) {
            error = "logits buffer size mismatch";
            return false;
        }
    } else if (!logits.empty()) {
        error = "logits must be empty when the lm_head is skipped";
        return false;
    }
    if (count > cfg.slack_rows) {
        error = "token batch exceeds the KV ring slack";
        return false;
    }
    const int64_t commit = opts.commit_rows == 0 ? count : opts.commit_rows;
    if (commit <= 0 || commit > count) {
        error = "commit_rows must be in [1, tokens]";
        return false;
    }
    const int64_t tap_count = static_cast<int64_t>(opts.tap_layers.size());
    if (opts.tap_rows.size() != static_cast<size_t>(count * tap_count * cfg.hidden)) {
        error = "tap rows buffer size mismatch";
        return false;
    }
    for (int64_t layer : opts.tap_layers) {
        if (layer < 0 || layer >= cfg.layers) {
            error = "tap layer out of range";
            return false;
        }
    }
    for (int32_t token : tokens) {
        if (token < 0 || token >= cfg.vocab) {
            error = "token id out of range";
            return false;
        }
    }
    if (!ensure_scratch(model, std::max(count, logit_rows), logit_rows, error)) return false;
    if (!ensure_verify_scratch(model, count, tap_count, error)) return false;

    hipStream_t stream = nullptr;
    if (model.pclq) stream = hipStreamPerThread;
    else if (!hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), error, "stream create")) {
        return false;
    }
    struct StreamGuard {
        hipStream_t stream;
        ~StreamGuard() { if (stream != hipStreamPerThread) (void)hipStreamDestroy(stream); }
    } guard{stream};

    if (!upload(model.tokens_dev, tokens.data(), tokens.size_bytes(), error, "upload tokens") ||
        !upload(model.position_dev, &start_position, sizeof(start_position), error,
                "upload position")) {
        return false;
    }
    const char* enabled = std::getenv("UKA_GLIMMER_GRAPH");
    const bool use_graph = !opts.greedy_ids.empty() && (count == 4 || count == 8 || count == 16) && commit == count &&
                           (!enabled || std::strcmp(enabled, "0"));
    if (use_graph) {
        if (model.verify_cache != cache.identity ||
            !std::equal(opts.tap_layers.begin(), opts.tap_layers.end(),
                        model.verify_taps.begin(), model.verify_taps.end())) {
            release_verify_graph(model);
        }
        auto& exec = model.verify_exec[count == 4 ? 0 : count == 8 ? 1 : 2];
        if (!exec) {
            hipGraph_t graph = nullptr;
            if (!hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
                        error, "verify capture begin")) return false;
            bool ok = forward_chunk_body(model, cache, count, start_position, logit_rows, true,
                                         opts, stream, error);
            if (!hip_ok(hipStreamEndCapture(stream, &graph), error, "verify capture end") || !ok) {
                if (graph) (void)hipGraphDestroy(graph);
                return false;
            }
            ok = hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                        error, "verify instantiate");
            (void)hipGraphDestroy(graph);
            if (!ok) return false;
            model.verify_cache = cache.identity;
            model.verify_taps.assign(opts.tap_layers.begin(), opts.tap_layers.end());
        }
        if (!hip_ok(hipGraphLaunch(exec, stream), error, "verify graph")) return false;
    } else if (!forward_chunk_body(model, cache, count, start_position, logit_rows, emit_logits,
                                   opts, stream, error)) return false;
    if (tap_count && !hip_ok(hipMemcpyAsync(opts.tap_rows.data(), model.tap_dev,
                       opts.tap_rows.size_bytes(), hipMemcpyDeviceToHost, stream),
                       error, "download taps")) return false;
    model.staged = opts.keep_rollback_staging;
    model.staged_start = start_position;
    model.staged_count = count;
    if (!opts.greedy_ids.empty()) {
        if (!hip_ok(hipMemcpyAsync(opts.greedy_ids.data(), model.tokens_dev,
                                   opts.greedy_ids.size_bytes(), hipMemcpyDeviceToHost, stream),
                    error, "download verified ids")) return false;
    } else if (emit_logits) {
        if (!hip_ok(hipMemcpyAsync(logits.data(), model.logits_dev, logits.size_bytes(),
                                   hipMemcpyDeviceToHost, stream),
                    error, "download logits")) {
            return false;
        }
    }
    if (!hip_ok(hipStreamSynchronize(stream), error, "stream sync")) return false;
    return true;
}

bool forward(Model& model, Cache& cache, std::span<const int32_t> tokens, int64_t start_position,
             int64_t logit_tokens, std::span<float> logits, std::string& error) {
    // A chunk larger than the ring slack would overwrite keys that its own first
    // rows still attend to, so prefill is split into ring-safe chunks.
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t slack = cache.config.slack_rows;
    const int64_t vocab = cache.config.vocab;
    for (int64_t offset = 0; offset < count; offset += slack) {
        const int64_t rows = std::min(slack, count - offset);
        const int64_t tail = count - offset - rows;
        int64_t chunk_logits = 0;
        if (logit_tokens < 0) {
            chunk_logits = -1;
        } else if (logit_tokens == 0) {
            chunk_logits = rows;
        } else {
            chunk_logits = tail == 0 ? logit_tokens : 0;
        }
        std::span<float> view;
        if (chunk_logits > 0) {
            // `logits` holds exactly the rows the caller asked for: all rows when
            // logit_tokens == 0, otherwise only the trailing rows of the batch.
            const int64_t skip = logit_tokens == 0 ? offset : 0;
            view = logits.subspan(static_cast<size_t>(skip * vocab),
                                  static_cast<size_t>(chunk_logits * vocab));
        }
        if (!forward_chunk(model, cache,
                           tokens.subspan(static_cast<size_t>(offset), static_cast<size_t>(rows)),
                           start_position + offset, chunk_logits, view, VerifyOptions{}, error)) {
            return false;
        }
    }
    return true;
}

bool forward_verify(Model& model, Cache& cache, std::span<const int32_t> tokens,
                    int64_t start_position, int64_t logit_tokens, std::span<float> logits,
                    const VerifyOptions& opts, std::string& error) {
    if (static_cast<int64_t>(tokens.size()) > cache.config.slack_rows) {
        error = "a verify block must fit in the KV ring slack";
        return false;
    }
    return forward_chunk(model, cache, tokens, start_position, logit_tokens, logits, opts, error);
}

namespace {

bool decode_graph_enabled() {
    const char* value = std::getenv("UKA_GLIMMER_GRAPH");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

} // namespace

bool forward_decode(Model& model, Cache& cache, int32_t token, int64_t position,
                    std::span<float> logits, std::string& error) {
    const GlimmerConfig& cfg = model.config;
    if (!decode_graph_enabled()) {
        return forward(model, cache, std::span<const int32_t>(&token, 1), position, 1, logits,
                       error);
    }
    if (logits.size() != static_cast<size_t>(cfg.vocab)) {
        error = "logits buffer size mismatch";
        return false;
    }
    if (position < 0 || position + 1 > cache.capacity) {
        error = "position range exceeds the KV cache capacity";
        return false;
    }
    if (cache.config.hidden != cfg.hidden || cache.layers.size() != model.layers.size()) {
        error = "KV cache does not match the model";
        return false;
    }
    // Capture needs the final scratch layout, so allocate before capturing. A
    // growth invalidates the captured graph (its arguments point at the old
    // buffers); release_model_scratch already destroys it in that case.
    if (!ensure_scratch(model, 1, 1, error)) return false;
    if (!ensure_verify_scratch(model, 1, 0, error)) return false;

    if (model.decode_graph_exec == nullptr || model.decode_cache != cache.identity) {
        release_decode_graph(model);
        if (model.pclq) model.decode_stream = hipStreamPerThread;
        else if (!hip_ok(hipStreamCreateWithFlags(&model.decode_stream, hipStreamNonBlocking), error,
                    "graph stream create")) {
            return false;
        }
        if (!hip_ok(hipStreamBeginCapture(model.decode_stream, hipStreamCaptureModeThreadLocal),
                    error, "graph capture begin")) {
            release_decode_graph(model);
            return false;
        }
        if (!forward_chunk_body(model, cache, 1, position, 1, true, VerifyOptions{},
                                model.decode_stream, error)) {
            hipGraph_t abandoned = nullptr;
            (void)hipStreamEndCapture(model.decode_stream, &abandoned);
            if (abandoned != nullptr) (void)hipGraphDestroy(abandoned);
            release_decode_graph(model);
            return false;
        }
        if (!hip_ok(hipStreamEndCapture(model.decode_stream, &model.decode_graph), error,
                    "graph capture end")) {
            release_decode_graph(model);
            return false;
        }
        if (!hip_ok(hipGraphInstantiate(&model.decode_graph_exec, model.decode_graph, nullptr,
                                        nullptr, 0),
                    error, "graph instantiate")) {
            release_decode_graph(model);
            return false;
        }
        model.decode_cache = cache.identity;
        model.staged = false;
    }

    // The two scalars are the only host inputs of a replay. They are copied on
    // the graph stream, so the graph launch is ordered after them.
    if (!hip_ok(hipMemcpyAsync(model.tokens_dev, &token, sizeof(token), hipMemcpyHostToDevice,
                               model.decode_stream),
                error, "graph token copy") ||
        !hip_ok(hipMemcpyAsync(model.position_dev, &position, sizeof(position),
                               hipMemcpyHostToDevice, model.decode_stream),
                error, "graph position copy") ||
        !hip_ok(hipGraphLaunch(model.decode_graph_exec, model.decode_stream), error,
                "graph launch") ||
        !hip_ok(hipMemcpyAsync(logits.data(), model.logits_dev, logits.size_bytes(),
                               hipMemcpyDeviceToHost, model.decode_stream),
                error, "graph logits copy") ||
        !hip_ok(hipStreamSynchronize(model.decode_stream), error, "graph sync")) {
        return false;
    }
    return true;
}

namespace {
void enqueue_restore(Model& model, Cache& cache, int64_t count, int64_t start,
                     int64_t first, const spec::State* state, hipStream_t stream) {
    const GlimmerConfig& cfg = model.config;
    const int64_t groups = cfg.head_dim / cfg.global_kv_group;
    const dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(cfg.kv_heads));
    for (int64_t i = 0; i < cfg.layers; ++i) {
        LayerCache& lc = cache.layers[static_cast<size_t>(i)];
        if (lc.global) {
            uint16_t* params = model.global_param_save[static_cast<size_t>(i)];
            const int64_t stride = count * cfg.kv_heads * groups;
            global_rows_restore_kernel<<<grid, 128, 0, stream>>>(
                static_cast<uint8_t*>(lc.k_packed), static_cast<uint8_t*>(lc.v_packed),
                static_cast<uint16_t*>(lc.k_scale), static_cast<uint16_t*>(lc.k_offset),
                static_cast<uint16_t*>(lc.v_scale), static_cast<uint16_t*>(lc.v_offset),
                model.global_k_save[static_cast<size_t>(i)],
                model.global_v_save[static_cast<size_t>(i)], params, params + stride,
                params + 2 * stride, params + 3 * stride, static_cast<int>(cfg.head_dim),
                static_cast<int>(groups), cache.capacity, start,
                static_cast<int>(count), static_cast<int>(first), state);
        } else {
            swa_rows_restore_kernel<<<grid, 128, 0, stream>>>(
                static_cast<uint16_t*>(lc.k), static_cast<uint16_t*>(lc.v),
                model.swa_k_save[static_cast<size_t>(i)],
                model.swa_v_save[static_cast<size_t>(i)], static_cast<int>(cfg.head_dim),
                static_cast<int>(cfg.ring_slots()), start, static_cast<int>(count),
                static_cast<int>(first), state);
        }
    }
}
} // namespace

namespace spec {
namespace {
__global__ void stage_input(State* state, int32_t* ids, int64_t* position, int n) {
    const int i = threadIdx.x;
    if (i == 0) {
        state->start = state->position;
        state->tokens[0] = state->anchor;
        *position = state->position;
        ids[0] = state->anchor;
    } else if (i <= n) {
        // Still enqueue a safe verify if the selector flagged a bad input.
        // The step fails without emitting any tokens.
        ids[i] = state->route.error ? 0 : state->tokens[i];
    }
}

__global__ void commit_step(Buffers buf, int n, const int32_t* predictions) {
    State& s = *buf.state;
    s.advance(n, predictions, buf.eos, buf.nends, buf.ids);
    if (buf.trace && !s.route.error) {
        Record& r = buf.trace[s.rounds - 1];
        r.position = s.start;
        r.width = n;
        r.committed = s.committed;
        for (int i = 0; i <= n; ++i) {
            r.input[i] = s.tokens[i];
            r.target[i] = predictions[i];
        }
    }
}
} // namespace

bool prepare(Model& model, std::span<const int64_t> layers, float*& residuals,
             std::string& error) {
    // Host-controlled verification can use device argmax on gfx1151.
    // The device-controlled speculation loop still requires gfx1201.
    if (gemm_target() != GemmTarget::Gfx12 || !supports_greedy_verify(model) ||
        model.config.slack_rows < 16 || model.config.hidden != 6656 ||
        model.lm_head.bf16 != model.embed.bf16 ||
        layers.empty() || layers.size() > static_cast<size_t>(model.config.layers) ||
        std::any_of(layers.begin(), layers.end(),
                    [&](auto i) { return i < 0 || i >= model.config.layers; })) {
        error = "GPU speculation requires Glimmer PCLQ with greedy verify on gfx1201";
        return false;
    }
    if (!ensure_scratch(model, 16, 16, error) ||
        !ensure_verify_scratch(model, 16, layers.size(), error)) return false;
    model.staged = false;
    residuals = model.tap_dev;
    return true;
}

bool verify(Model& model, Cache& cache, std::span<const int64_t> layers,
            int n, Buffers buf, std::string& error) {
    const auto stream = hipStreamPerThread;
    const int count = n + 1;
    stage_input<<<1, 32, 0, stream>>>(buf.state, model.tokens_dev, model.position_dev, n);
    VerifyOptions opts;
    opts.keep_rollback_staging = n > 0;
    opts.tap_layers = layers;
    opts.greedy_ids = std::span<int32_t>(model.tokens_dev, count);
    if (!forward_chunk_body(model, cache, count, 0, count, true, opts, stream, error)) return false;
    commit_step<<<1, 1, 0, stream>>>(buf, n, model.tokens_dev);
    if (n > 0) enqueue_restore(model, cache, count, 0, 0, buf.state, stream);
    return hip_ok(hipGetLastError(), error, "GPU verify step");
}
} // namespace spec

bool rollback_verify(Model& model, Cache& cache, int64_t keep, std::string& error) {
    if (!model.staged) {
        error = "no verify block is staged for rollback";
        return false;
    }
    const int64_t count = model.staged_count;
    if (keep < model.staged_start || keep > model.staged_start + count) {
        error = "rollback position is outside the staged block";
        return false;
    }
    const int64_t first = keep - model.staged_start;
    if (first >= count) return true;
    hipStream_t stream = nullptr;
    if (model.pclq) stream = hipStreamPerThread;
    else if (!hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), error, "stream create")) {
        return false;
    }
    struct StreamGuard {
        hipStream_t stream;
        ~StreamGuard() { if (stream != hipStreamPerThread) (void)hipStreamDestroy(stream); }
    } guard{stream};
    enqueue_restore(model, cache, count, model.staged_start, first, nullptr, stream);
    if (!hip_ok(hipStreamSynchronize(stream), error, "rollback sync")) return false;
    model.staged_count = first;
    return true;
}

MatrixView model_embedding(const Model& model) {
    return model.embed.view();
}

MatrixView model_lm_head(const Model& model) {
    return model.lm_head.view();
}

// ---------------------------------------------------------------------------
// Public device-memory helpers
// ---------------------------------------------------------------------------
void* alloc_device(size_t bytes, std::string& error, const char* what) {
    return device_alloc(bytes, error, what);
}

void free_device(void* ptr) {
    if (ptr != nullptr) (void)hipFree(ptr);
}

bool copy_to_device(void* dst, const void* src, size_t bytes, std::string& error, const char* what) {
    return upload(dst, src, bytes, error, what);
}

bool copy_to_host(void* dst, const void* src, size_t bytes, std::string& error, const char* what) {
    return hip_ok(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), error, what);
}

void synchronize() { (void)hipDeviceSynchronize(); }

bool upload_matrix(UploadedMatrix& dst, const FractionalMatrix& src, std::string& error) {
    GpuMatrix matrix;
    if (!upload_matrix_impl(matrix, src, error)) {
        matrix.release();
        return false;
    }
    dst.view = matrix.view();
    dst.packed = matrix.packed;
    dst.scale = matrix.scale;
    dst.offset = matrix.offset;
    return true;
}

void free_matrix(UploadedMatrix& matrix) {
    free_device(matrix.packed);
    free_device(matrix.scale);
    free_device(matrix.offset);
    matrix = UploadedMatrix{};
}

} // namespace uka::glimmer::gpu
