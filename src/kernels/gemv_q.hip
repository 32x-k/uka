#include "uka/kernels.hpp"
#include "uka/quant.hpp"
#include "uka/rdna4_cache_hint.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace uka::kernels {

namespace {

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float4 load_x4_f32(const float* x, int idx) {
    return *reinterpret_cast<const float4*>(x + idx);
}

__device__ __forceinline__ float4 load_x4_fp16(const __half* x, int idx) {
    const uint2 raw = *reinterpret_cast<const uint2*>(x + idx);
    const __half* h = reinterpret_cast<const __half*>(&raw);
    return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
}

// Ultra-fast 4-block-parallel 128-bit (uint4) vectorized Q4_K dot product (Wave32):
// 8 lanes per Q4_K block -> each lane loads ONE uint4 (16 bytes = 32 4-bit weights) from blk.qs[128]!
// 32 lanes = 4 blocks in parallel per iteration!
// lane = blk_sub * 8 + q16 (blk_sub in 0..3, q16 in 0..7):
//   p = q16 >> 1 (0..3: selects 64-elem chunk)
//   h = (q16 & 1) << 4 (0 or 16: first or second 16 bytes inside the 32-byte chunk)
template <int Rows, typename X4Loader>
__device__ __forceinline__ void accumulate_q4_k_vec_w32(
    const BlockQ4_K* __restrict__ row,
    X4Loader load_x4,
    int n_blocks,
    int lane, float (&acc)[Rows]) {
    const int blk_sub = lane >> 3;         // 0..3 (4 blocks in parallel)
    const int q16     = lane & 7;          // 0..7 (8 x 16B = 128B qs)
    const int p       = q16 >> 1;          // 0..3 (chunk of 64 elems)
    const int h       = (q16 & 1) << 4;    // 0 or 16
    const int x0_rel  = (p << 6) + h;
    const int x1_rel  = x0_rel + 32;

    for (int b = blk_sub; b < n_blocks; b += 4) {
        const BlockQ4_K& blk = row[b];
        const float d    = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
        get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);

        // Single 128-bit load (16 bytes = 32 nibbles)
        const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(blk.qs) + q16);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};

        const int base_k = b << 8;
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t q4 = words[w];
                const float4 x0 = load_x4(t, base_k + x0_rel + (w << 2));
                const float4 x1 = load_x4(t, base_k + x1_rel + (w << 2));

                s0 = fmaf(float((q4 >>  0) & 0x0Fu), x0.x, s0);
                s0 = fmaf(float((q4 >>  8) & 0x0Fu), x0.y, s0);
                s0 = fmaf(float((q4 >> 16) & 0x0Fu), x0.z, s0);
                s0 = fmaf(float((q4 >> 24) & 0x0Fu), x0.w, s0);

                s1 = fmaf(float((q4 >>  4) & 0x0Fu), x1.x, s1);
                s1 = fmaf(float((q4 >> 12) & 0x0Fu), x1.y, s1);
                s1 = fmaf(float((q4 >> 20) & 0x0Fu), x1.z, s1);
                s1 = fmaf(float((q4 >> 28) & 0x0Fu), x1.w, s1);

                sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                sx1 += (x1.x + x1.y) + (x1.z + x1.w);
            }

            acc[t] = fmaf(d * float(sc0), s0, fmaf(-dmin * float(m0), sx0, acc[t]));
            acc[t] = fmaf(d * float(sc1), s1, fmaf(-dmin * float(m1), sx1, acc[t]));
        }
    }
}

template <typename X4Loader>
__device__ __forceinline__ float dot_q4_k_vec_w32(
    const BlockQ4_K* row, X4Loader load_x4, int n_blocks, int lane) {
    float acc[1]{};
    accumulate_q4_k_vec_w32(row, [&](int, int index) { return load_x4(index); },
                             n_blocks, lane, acc);
    return wave32_sum(acc[0]);
}

// Vectorized Q5_1 dot product (Wave32):
// 8 blocks in parallel per Wave32 (4 lanes per block, each lane loads 1 uint32_t = 4 lo/hi nibble pairs + 2 float4s)!
template <typename X4Loader>
__device__ __forceinline__ float dot_q5_1_vec_w32(
    const BlockQ5_1* __restrict__ row,
    X4Loader load_x4,
    int n_blocks,
    int lane) {
    const int sub = lane >> 2;      // 0..7 (block offset)
    const int q4  = lane & 3;       // 0..3 (4 bytes of qs[16])
    const int off = q4 << 2;        // 0, 4, 8, 12

    float acc = 0.0f;
    for (int b = sub; b < n_blocks; b += 8) {
        const BlockQ5_1& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const float m = fp16_bits_to_f32(blk.m);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
        const uint32_t qs4 = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint32_t*>(blk.qs) + q4);

        const int base_k = b << 5;
        const float4 x0 = load_x4(base_k + off);
        const float4 x1 = load_x4(base_k + 16 + off);

        const uint32_t h0 = qh >> off;
        const uint32_t h1 = qh >> (16 + off);

        float s = 0.0f;
        s = fmaf(float(((qs4 >>  0) & 0x0Fu) | (((h0 >> 0) & 1u) << 4)), x0.x, s);
        s = fmaf(float(((qs4 >>  8) & 0x0Fu) | (((h0 >> 1) & 1u) << 4)), x0.y, s);
        s = fmaf(float(((qs4 >> 16) & 0x0Fu) | (((h0 >> 2) & 1u) << 4)), x0.z, s);
        s = fmaf(float(((qs4 >> 24) & 0x0Fu) | (((h0 >> 3) & 1u) << 4)), x0.w, s);

        s = fmaf(float(((qs4 >>  4) & 0x0Fu) | (((h1 >> 0) & 1u) << 4)), x1.x, s);
        s = fmaf(float(((qs4 >> 12) & 0x0Fu) | (((h1 >> 1) & 1u) << 4)), x1.y, s);
        s = fmaf(float(((qs4 >> 20) & 0x0Fu) | (((h1 >> 2) & 1u) << 4)), x1.z, s);
        s = fmaf(float(((qs4 >> 28) & 0x0Fu) | (((h1 >> 3) & 1u) << 4)), x1.w, s);

        const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
        acc = fmaf(d, s, fmaf(m, sx, acc));
    }
    return wave32_sum(acc);
}

// Vectorized Q8_0 dot product (Wave32):
// 8 blocks in parallel per Wave32 (4 lanes per block, each lane loads 8 int8s via 2 unaligned uint32s + 2 float4s)!
template <int Rows>
__device__ __forceinline__ void accumulate_q8_0_w32(
    const BlockQ8_0* __restrict__ row,
    const float* x,
    int n_blocks,
    int lane, int K, int wave, int waves, float (&acc)[Rows]) {
    const int sub = lane >> 2;      // 0..7 (block offset)
    const int q8  = (lane & 3) << 3;// 0, 8, 16, 24

    for (int b = wave * 8 + sub; b < n_blocks; b += waves * 8) {
        const BlockQ8_0& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const uint2 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint2*>(blk.qs + q8));
        const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
        const int base_k = b << 5;
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const float4 x0 = load_x4_f32(x + size_t(t) * K, base_k + q8);
            const float4 x1 = load_x4_f32(x + size_t(t) * K, base_k + q8 + 4);

            // Load 8 signed bytes via two 16-bit-aligned int16/byte reads (BlockQ8_0 is 34B = 2-byte aligned)
            float s = 0.0f;
            s = fmaf(float(qp[0]), x0.x, s);
            s = fmaf(float(qp[1]), x0.y, s);
            s = fmaf(float(qp[2]), x0.z, s);
            s = fmaf(float(qp[3]), x0.w, s);
            s = fmaf(float(qp[4]), x1.x, s);
            s = fmaf(float(qp[5]), x1.y, s);
            s = fmaf(float(qp[6]), x1.z, s);
            s = fmaf(float(qp[7]), x1.w, s);
            acc[t] = fmaf(d, s, acc[t]);
        }
    }
}

// Correctness-first scalar Q6_K dot product (Wave32). The packed layout is
// ql[128] + qh[64] + int8 scales[16] + fp16 super-scale per 256 values.
template <int Rows>
__device__ __forceinline__ void accumulate_q6_k_w32(
    const uint8_t* __restrict__ row,
    const float* __restrict__ x,
    int n_blocks,
    int lane, int K, float (&acc)[Rows]) {
    constexpr int kBlockBytes = 210;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + size_t(b) * kBlockBytes;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
        const uint16_t dbits = uint16_t(blk[208]) | (uint16_t(blk[209]) << 8);
        const float d = fp16_bits_to_f32(dbits);
        for (int j = lane; j < 256; j += 32) {
            const int half = j >> 7;
            const int rem = j & 127;
            const int part = rem >> 5;
            const int l = rem & 31;
            const uint8_t qlo = ql[half * 64 + l + ((part & 1) ? 32 : 0)];
            const uint8_t qhi = qh[half * 32 + l];
            const int q6 = ((part < 2) ? int(qlo & 0x0F) : int(qlo >> 4)) |
                           (int((qhi >> (2 * part)) & 3) << 4);
            const int is = half * 8 + (l >> 4) + 2 * part;
            const float w = d * float(scales[is]) * float(q6 - 32);
            #pragma unroll
            for (int t = 0; t < Rows; ++t)
                acc[t] = fmaf(w, x[size_t(t) * K + b * 256 + j], acc[t]);
        }
    }
}

__global__ void gemv_q6_k_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= N) return;
    const int n_blocks = K >> 8;
    const uint8_t* row_ptr = W + size_t(row) * size_t(n_blocks) * 210;
    float acc[1]{};
    accumulate_q6_k_w32(row_ptr, x, n_blocks, lane, K, acc);
    const float sum = wave32_sum(acc[0]);
    if (lane == 0) y[row] = sum;
}

constexpr int kWavesPerBlock = 4;

__global__ void gemv_q8_0_kernel(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kWavesPerBlock + wave_id;
    if (row >= N) return;

    const int n_blocks = K >> 5;
    const BlockQ8_0* row_ptr = W + static_cast<size_t>(row) * n_blocks;
    float acc[1]{};
    accumulate_q8_0_w32(row_ptr, x, n_blocks, lane, K, 0, 1, acc);
    const float sum = wave32_sum(acc[0]);
    if (lane == 0) y[row] = sum;
}

__global__ void gemv_q8_0_small_n_kernel(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int n_blocks = K >> 5;
    const BlockQ8_0* row_ptr = W + static_cast<size_t>(row) * n_blocks;
    float acc[1]{};
    accumulate_q8_0_w32(row_ptr, x, n_blocks, lane, K, wave, 8, acc);
    const float sum = wave32_sum(acc[0]);
    if (lane == 0) s_wave[wave] = sum;
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_wave[lane] : 0.0f;
        v = wave32_sum(v);
        if (lane == 0) y[row] = v;
    }
}

__global__ void gemv_q4_k_kernel(
    const BlockQ4_K* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kWavesPerBlock + wave_id;
    if (row >= N) return;

    const int n_blocks = K >> 8;
    const BlockQ4_K* row_ptr = W + static_cast<size_t>(row) * n_blocks;
    float sum = dot_q4_k_vec_w32(row_ptr, [x](int i) { return load_x4_f32(x, i); }, n_blocks, lane);
    if (lane == 0) y[row] = sum;
}

__global__ void gemv_q5_1_kernel(
    const BlockQ5_1* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kWavesPerBlock + wave_id;
    if (row >= N) return;

    const int n_blocks = K >> 5;
    const BlockQ5_1* row_ptr = W + static_cast<size_t>(row) * n_blocks;
    float sum = dot_q5_1_vec_w32(row_ptr, [x](int i) { return load_x4_f32(x, i); }, n_blocks, lane);
    if (lane == 0) y[row] = sum;
}

__global__ void cold_moe_gate_up_silu_q4k_kernel(
    const BlockQ4_K* __restrict__ W_gate_exps,
    const BlockQ4_K* __restrict__ W_up_exps,
    const __half* __restrict__ x_fp16,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ inter,
    int H,
    int FFN,
    int k_cold) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kWavesPerBlock + wave_id;
    const int e_slot  = blockIdx.y;
    if (row >= FFN || e_slot >= k_cold) return;

    const int eid = expert_ids[e_slot];
    const int n_blocks = H >> 8;
    const size_t exp_stride = static_cast<size_t>(FFN) * n_blocks;
    const size_t row_off = static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(row) * n_blocks;

    auto lx4 = [x_fp16](int i) { return load_x4_fp16(x_fp16, i); };
    float g = dot_q4_k_vec_w32(W_gate_exps + row_off, lx4, n_blocks, lane);
    float u = dot_q4_k_vec_w32(W_up_exps   + row_off, lx4, n_blocks, lane);
    if (lane == 0) {
        inter[static_cast<size_t>(e_slot) * FFN + row] = silu_f32(g) * u;
    }
}

__global__ void cold_moe_down_reduce_q51_kernel(
    const BlockQ5_1* __restrict__ W_down_exps,
    const float* __restrict__ inter,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    __half* __restrict__ out_fp16,
    int H,
    int FFN,
    int k_cold) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * kWavesPerBlock + wave_id;
    if (row >= H) return;

    const int n_blocks = FFN >> 5;
    const size_t exp_stride = static_cast<size_t>(H) * n_blocks;

    float total = 0.0f;
    for (int e_slot = 0; e_slot < k_cold; ++e_slot) {
        const int eid = expert_ids[e_slot];
        const float w = expert_weights[e_slot];
        const size_t row_off = static_cast<size_t>(eid) * exp_stride + static_cast<size_t>(row) * n_blocks;
        const float* inp = inter + static_cast<size_t>(e_slot) * FFN;
        float dot = dot_q5_1_vec_w32(W_down_exps + row_off, [inp](int i) { return load_x4_f32(inp, i); }, n_blocks, lane);
        total = fmaf(w, dot, total);
    }

    if (lane == 0) {
        out_fp16[row] = __float2half(total);
    }
}

// ---- Uka-native repacked Q8 layout (16B-aligned qs_plane + separate fp16 scale_plane) ----
// Memory layout of dst_uka_q8:
//   [0 .. N*K)            : int8_t qs_plane[N, K] (16-byte aligned!)
//   [N*K .. N*K + N*K/16) : uint16_t scale_plane[N, K/32] (fp16)

__global__ void repack_q8_0_to_uka_q8_kernel(
    const BlockQ8_0* __restrict__ src,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_sc,
    int N,
    int K) {
    const int nb = K >> 5;
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t total_blks = static_cast<size_t>(N) * nb;
    if (blk_idx >= total_blks) return;

    const BlockQ8_0& blk = src[blk_idx];
    dst_qs[blk_idx * 32 + lane] = blk.qs[lane];
    if (lane == 0) dst_sc[blk_idx] = blk.d;
}

// Ultra-fast ZERO-QUANTIZE 16-block-parallel 128-bit coalesced UKA_Q8 GEMV (FP32 x)!
// All 32 lanes read one contiguous 512-byte 16B-aligned chunk of W_qs in a single vector load!
template <int Rows>
__device__ __forceinline__ void accumulate_uka_q8_w32(
    const int8_t* __restrict__ w_qs_row,
    const uint16_t* __restrict__ w_sc_row,
    const float* __restrict__ x,
    int nb, int lane, int K, float (&acc)[Rows], int wave = 0, int waves = 1) {
    const int blk_sub = lane >> 1;      // 0..15 (16 blocks in parallel!)
    const int half_b  = (lane & 1) << 4;// 0 or 16
    for (int b = wave * 16 + blk_sub; b < nb; b += waves * 16) {
        const int base_k = (b << 5) + half_b;
        const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base_k));
        const float d   = fp16_bits_to_f32(w_sc_row[b]);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const float4 x0 = load_x4_f32(x + size_t(t) * K, base_k + 0);
            const float4 x1 = load_x4_f32(x + size_t(t) * K, base_k + 4);
            const float4 x2 = load_x4_f32(x + size_t(t) * K, base_k + 8);
            const float4 x3 = load_x4_f32(x + size_t(t) * K, base_k + 12);
            float s = 0.0f;
            s = fmaf(float(q[ 0]), x0.x, s); s = fmaf(float(q[ 1]), x0.y, s);
            s = fmaf(float(q[ 2]), x0.z, s); s = fmaf(float(q[ 3]), x0.w, s);
            s = fmaf(float(q[ 4]), x1.x, s); s = fmaf(float(q[ 5]), x1.y, s);
            s = fmaf(float(q[ 6]), x1.z, s); s = fmaf(float(q[ 7]), x1.w, s);
            s = fmaf(float(q[ 8]), x2.x, s); s = fmaf(float(q[ 9]), x2.y, s);
            s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
            s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s);
            s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
            acc[t] = fmaf(d, s, acc[t]);
        }
    }
}

__device__ __forceinline__ float dot_uka_q8_f32_w32(
    const int8_t* w_qs_row, const uint16_t* w_sc_row, const float* x, int nb, int lane) {
    float acc[1]{};
    accumulate_uka_q8_w32(w_qs_row, w_sc_row, x, nb, lane, nb * 32, acc);
    return wave32_sum(acc[0]);
}

template <TensorType Type, int Rows, bool SplitK = false>
__global__ __launch_bounds__(256) void gemv_quant_batch_kernel(const void* __restrict__ W, const float* __restrict__ x,
                                         float* __restrict__ y, int N, int K) {
    const int wave = threadIdx.x >> 5;
    const int row = SplitK ? blockIdx.x : blockIdx.x * kWavesPerBlock + wave;
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    float acc[Rows]{};
    if constexpr (Type == TensorType::Q4_K) {
        const int blocks = K / 256;
        accumulate_q4_k_vec_w32(static_cast<const BlockQ4_K*>(W) + size_t(row) * blocks,
                                 [=](int t, int index) { return load_x4_f32(x + size_t(t) * K, index); },
                                 blocks, lane, acc);
    } else if constexpr (Type == TensorType::Q6_K) {
        const int blocks = K / 256;
        accumulate_q6_k_w32(static_cast<const uint8_t*>(W) + size_t(row) * blocks * 210,
                            x, blocks, lane, K, acc);
    } else if constexpr (Type == TensorType::Q8_0) {
        const int blocks = K / 32;
        accumulate_q8_0_w32(static_cast<const BlockQ8_0*>(W) + size_t(row) * blocks,
                            x, blocks, lane, K, SplitK ? wave : 0, SplitK ? 8 : 1, acc);
    } else {
        const auto* qs = static_cast<const int8_t*>(W);
        const auto* scales = reinterpret_cast<const uint16_t*>(qs + size_t(N) * K);
        accumulate_uka_q8_w32(qs + size_t(row) * K, scales + size_t(row) * (K / 32),
                              x, K / 32, lane, K, acc, SplitK ? wave : 0, SplitK ? 8 : 1);
    }
    if constexpr (SplitK) {
        __shared__ float partial[Rows][8];
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const float sum = wave32_sum(acc[t]);
            if (lane == 0) partial[t][wave] = sum;
        }
        __syncthreads();
        for (int t = wave; t < Rows; t += 8) {
            const float sum = wave32_sum(lane < 8 ? partial[t][lane] : 0.0f);
            if (lane == 0) y[size_t(t) * N + row] = sum;
        }
    } else {
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const float sum = wave32_sum(acc[t]);
            if (lane == 0) y[size_t(t) * N + row] = sum;
        }
    }
}

__global__ void gemv_uka_q8_f32_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    const int row  = blockIdx.x * kWavesPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int nb = K >> 5;
    float s = dot_uka_q8_f32_w32(W_qs + static_cast<size_t>(row) * K,
                                 W_sc + static_cast<size_t>(row) * nb, x, nb, lane);
    if (lane == 0) y[row] = s;
}

// Row-blocked large-N UKA_Q8 GEMV. Each wave still accumulates every row in
// the same b-order and uses the same wave reduction as gemv_uka_q8_f32_kernel;
// row blocking only reuses the activation vector loads across independent rows.
template <int RROWS>
__global__ void gemv_uka_q8_f32_rows_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * kWavesPerBlock + wave) * RROWS;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;
    float acc[RROWS];
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) acc[r] = 0.0f;
    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const float4 x0 = load_x4_f32(x, base_k + 0);
        const float4 x1 = load_x4_f32(x, base_k + 4);
        const float4 x2 = load_x4_f32(x, base_k + 8);
        const float4 x3 = load_x4_f32(x, base_k + 12);
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
            const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
            const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base_k));
            const float d   = fp16_bits_to_f32(w_sc_row[b]);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            float s = 0.0f;
            s = fmaf(float(q[ 0]), x0.x, s); s = fmaf(float(q[ 1]), x0.y, s);
            s = fmaf(float(q[ 2]), x0.z, s); s = fmaf(float(q[ 3]), x0.w, s);
            s = fmaf(float(q[ 4]), x1.x, s); s = fmaf(float(q[ 5]), x1.y, s);
            s = fmaf(float(q[ 6]), x1.z, s); s = fmaf(float(q[ 7]), x1.w, s);
            s = fmaf(float(q[ 8]), x2.x, s); s = fmaf(float(q[ 9]), x2.y, s);
            s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
            s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s);
            s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
            acc[r] = fmaf(d, s, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) {
        const float v = wave32_sum(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < N) y[row] = v;
    }
}

__global__ void gemv_uka_q8_f32_small_n_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int nb = K >> 5;
    const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
    const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;
    float acc = 0.0f;
    // Issue the two 4KiB split-K slices for the common K=8192 case back-to-back.
    // The FMA chain itself remains in the original order (bit-identical), but
    // both memory transactions are in flight before the dependent reduction.
    for (int b = wave * 16 + blk_sub; b < nb; b += 256) {
        const int b1 = b + 128;
        const int base0 = (b << 5) + half_b;
        const uint4 raw0 = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base0));
        const float d0   = fp16_bits_to_f32(w_sc_row[b]);
        const float4 xa0 = load_x4_f32(x, base0 + 0);
        const float4 xa1 = load_x4_f32(x, base0 + 4);
        const float4 xa2 = load_x4_f32(x, base0 + 8);
        const float4 xa3 = load_x4_f32(x, base0 + 12);
        const bool has1 = b1 < nb;
        const int base1 = (b1 << 5) + half_b;
        uint4 raw1 = raw0;
        float d1 = 0.0f;
        float4 xb0 = xa0, xb1 = xa1, xb2 = xa2, xb3 = xa3;
        if (has1) {
            raw1 = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base1));
            d1   = fp16_bits_to_f32(w_sc_row[b1]);
            xb0 = load_x4_f32(x, base1 + 0);
            xb1 = load_x4_f32(x, base1 + 4);
            xb2 = load_x4_f32(x, base1 + 8);
            xb3 = load_x4_f32(x, base1 + 12);
        }
        const int8_t* q0 = reinterpret_cast<const int8_t*>(&raw0);
        float s0 = 0.0f;
        s0 = fmaf(float(q0[ 0]), xa0.x, s0); s0 = fmaf(float(q0[ 1]), xa0.y, s0);
        s0 = fmaf(float(q0[ 2]), xa0.z, s0); s0 = fmaf(float(q0[ 3]), xa0.w, s0);
        s0 = fmaf(float(q0[ 4]), xa1.x, s0); s0 = fmaf(float(q0[ 5]), xa1.y, s0);
        s0 = fmaf(float(q0[ 6]), xa1.z, s0); s0 = fmaf(float(q0[ 7]), xa1.w, s0);
        s0 = fmaf(float(q0[ 8]), xa2.x, s0); s0 = fmaf(float(q0[ 9]), xa2.y, s0);
        s0 = fmaf(float(q0[10]), xa2.z, s0); s0 = fmaf(float(q0[11]), xa2.w, s0);
        s0 = fmaf(float(q0[12]), xa3.x, s0); s0 = fmaf(float(q0[13]), xa3.y, s0);
        s0 = fmaf(float(q0[14]), xa3.z, s0); s0 = fmaf(float(q0[15]), xa3.w, s0);
        acc = fmaf(d0, s0, acc);
        if (has1) {
            const int8_t* q1 = reinterpret_cast<const int8_t*>(&raw1);
            float s1 = 0.0f;
            s1 = fmaf(float(q1[ 0]), xb0.x, s1); s1 = fmaf(float(q1[ 1]), xb0.y, s1);
            s1 = fmaf(float(q1[ 2]), xb0.z, s1); s1 = fmaf(float(q1[ 3]), xb0.w, s1);
            s1 = fmaf(float(q1[ 4]), xb1.x, s1); s1 = fmaf(float(q1[ 5]), xb1.y, s1);
            s1 = fmaf(float(q1[ 6]), xb1.z, s1); s1 = fmaf(float(q1[ 7]), xb1.w, s1);
            s1 = fmaf(float(q1[ 8]), xb2.x, s1); s1 = fmaf(float(q1[ 9]), xb2.y, s1);
            s1 = fmaf(float(q1[10]), xb2.z, s1); s1 = fmaf(float(q1[11]), xb2.w, s1);
            s1 = fmaf(float(q1[12]), xb3.x, s1); s1 = fmaf(float(q1[13]), xb3.y, s1);
            s1 = fmaf(float(q1[14]), xb3.z, s1); s1 = fmaf(float(q1[15]), xb3.w, s1);
            acc = fmaf(d1, s1, acc);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
        if (lane == 0) y[row] = v;
    }
}


// Two rows per wave reuse every activation vector load for two independent
// rows. The per-row FMA and reduction order is identical to the one-row
// kernel above; only independent row work is interleaved.
template <int RROWS>
__global__ void gemv_uka_q8_f32_small_n_rows_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    __shared__ float s_wave[RROWS][8];
    const int row0 = blockIdx.x * RROWS;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row0 >= N) return;

    const int nb = K >> 5;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;
    float acc[RROWS];
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) acc[r] = 0.0f;
    for (int b = wave * 16 + blk_sub; b < nb; b += 128) {
        const int base_k = (b << 5) + half_b;
        const float4 x0 = load_x4_f32(x, base_k + 0);
        const float4 x1 = load_x4_f32(x, base_k + 4);
        const float4 x2 = load_x4_f32(x, base_k + 8);
        const float4 x3 = load_x4_f32(x, base_k + 12);
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
            const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
            const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base_k));
            const float d   = fp16_bits_to_f32(w_sc_row[b]);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            float s = 0.0f;
            s = fmaf(float(q[ 0]), x0.x, s); s = fmaf(float(q[ 1]), x0.y, s);
            s = fmaf(float(q[ 2]), x0.z, s); s = fmaf(float(q[ 3]), x0.w, s);
            s = fmaf(float(q[ 4]), x1.x, s); s = fmaf(float(q[ 5]), x1.y, s);
            s = fmaf(float(q[ 6]), x1.z, s); s = fmaf(float(q[ 7]), x1.w, s);
            s = fmaf(float(q[ 8]), x2.x, s); s = fmaf(float(q[ 9]), x2.y, s);
            s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
            s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s);
            s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
            acc[r] = fmaf(d, s, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) acc[r] = wave32_sum(acc[r]);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) s_wave[r][wave] = acc[r];
    }
    __syncthreads();
    if (wave == 0) {
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            float v = wave32_sum((lane < 8) ? s_wave[r][lane] : 0.0f);
            const int row = row0 + r;
            if (lane == 0 && row < N) y[row] = v;
        }
    }
}

} // namespace

void launch_repack_q8_0_to_uka_q8(const void* src_q8_0, void* dst_uka_q8, int N, int K, hipStream_t stream) {
    const size_t total_blks = static_cast<size_t>(N) * (K >> 5);
    int8_t* dst_qs = static_cast<int8_t*>(dst_uka_q8);
    uint16_t* dst_sc = reinterpret_cast<uint16_t*>(dst_qs + static_cast<size_t>(N) * K);
    dim3 block(4 * 32);
    dim3 grid(static_cast<unsigned int>((total_blks + 3) / 4));
    hipLaunchKernelGGL(repack_q8_0_to_uka_q8_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ8_0*>(src_q8_0), dst_qs, dst_sc, N, K);
}

void launch_gemv_uka_q8(const void* W_uka_q8, const float* x, int8_t* /*x_q_scratch*/, float* /*x_d_scratch*/, float* y, int N, int K, hipStream_t stream) {
    const int8_t* W_qs = static_cast<const int8_t*>(W_uka_q8);
    const uint16_t* W_sc = reinterpret_cast<const uint16_t*>(W_qs + static_cast<size_t>(N) * K);
    if (N <= 512 && K >= 2048) {
        if (N >= 128) {
            hipLaunchKernelGGL(gemv_uka_q8_f32_small_n_rows_kernel<4>, dim3((N + 3) / 4), dim3(256), 0, stream,
                               W_qs, W_sc, x, y, N, K);
        } else {
            hipLaunchKernelGGL(gemv_uka_q8_f32_small_n_kernel, dim3(N), dim3(256), 0, stream,
                               W_qs, W_sc, x, y, N, K);
        }
        return;
    }
    dim3 block(kWavesPerBlock * 32);
    if (N >= 512) {
        constexpr int RROWS = 2;
        dim3 grid_rows((N + kWavesPerBlock * RROWS - 1) / (kWavesPerBlock * RROWS));
        hipLaunchKernelGGL(gemv_uka_q8_f32_rows_kernel<RROWS>, grid_rows, block, 0, stream,
                           W_qs, W_sc, x, y, N, K);
        return;
    }
    dim3 grid((N + kWavesPerBlock - 1) / kWavesPerBlock);
    hipLaunchKernelGGL(gemv_uka_q8_f32_kernel, grid, block, 0, stream,
                       W_qs, W_sc, x, y, N, K);
}

void launch_gemv_q8_0(const void* W_q8_0, const float* x, float* y, int N, int K, hipStream_t stream) {
    if (N <= 512 && K >= 2048) {
        hipLaunchKernelGGL(gemv_q8_0_small_n_kernel, dim3(N), dim3(256), 0, stream,
                           static_cast<const BlockQ8_0*>(W_q8_0), x, y, N, K);
        return;
    }
    dim3 block(kWavesPerBlock * 32);
    dim3 grid((N + kWavesPerBlock - 1) / kWavesPerBlock);
    hipLaunchKernelGGL(gemv_q8_0_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ8_0*>(W_q8_0), x, y, N, K);
}

bool launch_gemv_quant_batch(TensorType type, const void* W, const float* x, float* y,
                             int N, int K, int T, hipStream_t stream, bool allow_split_k) {
    if (T < 2 || T > 16) return false;
    if (type != TensorType::Q4_K && type != TensorType::Q6_K &&
        type != TensorType::UKA_Q8 && type != TensorType::Q8_0) return false;
    const bool split_k = allow_split_k && N <= 512 && K >= 2048;
    const dim3 block(kWavesPerBlock * 32);
    const dim3 grid((N + kWavesPerBlock - 1) / kWavesPerBlock);
    auto launch = [&]<int Rows>() {
        if (type == TensorType::Q4_K)
            gemv_quant_batch_kernel<TensorType::Q4_K, Rows><<<grid, block, 0, stream>>>(W, x, y, N, K);
        else if (type == TensorType::Q6_K)
            gemv_quant_batch_kernel<TensorType::Q6_K, Rows><<<grid, block, 0, stream>>>(W, x, y, N, K);
        else if (type == TensorType::Q8_0) {
            if (split_k)
                gemv_quant_batch_kernel<TensorType::Q8_0, Rows, true><<<N, 256, 0, stream>>>(W, x, y, N, K);
            else
                gemv_quant_batch_kernel<TensorType::Q8_0, Rows><<<grid, block, 0, stream>>>(W, x, y, N, K);
        } else if (split_k)
            gemv_quant_batch_kernel<TensorType::UKA_Q8, Rows, true><<<N, 256, 0, stream>>>(W, x, y, N, K);
        else
            gemv_quant_batch_kernel<TensorType::UKA_Q8, Rows><<<grid, block, 0, stream>>>(W, x, y, N, K);
    };
    switch (T) {
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
        case 9: launch.template operator()<9>(); break;
        case 10: launch.template operator()<10>(); break;
        case 11: launch.template operator()<11>(); break;
        case 12: launch.template operator()<12>(); break;
        case 13: launch.template operator()<13>(); break;
        case 14: launch.template operator()<14>(); break;
        case 15: launch.template operator()<15>(); break;
        case 16: launch.template operator()<16>(); break;
    }
    return true;
}

void launch_gemv_q4_k(const void* W_q4_k, const float* x, float* y, int N, int K, hipStream_t stream) {
    dim3 block(kWavesPerBlock * 32);
    dim3 grid((N + kWavesPerBlock - 1) / kWavesPerBlock);
    hipLaunchKernelGGL(gemv_q4_k_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ4_K*>(W_q4_k), x, y, N, K);
}


void launch_gemv_q6_k(const void* W_q6_k, const float* x, float* y, int N, int K, hipStream_t stream) {
    dim3 block(kWavesPerBlock * 32);
    dim3 grid((N + kWavesPerBlock - 1) / kWavesPerBlock);
    hipLaunchKernelGGL(gemv_q6_k_kernel, grid, block, 0, stream,
                       static_cast<const uint8_t*>(W_q6_k), x, y, N, K);
}

void launch_gemv_q5_1(const void* W_q5_1, const float* x, float* y, int N, int K, hipStream_t stream) {
    dim3 block(kWavesPerBlock * 32);
    dim3 grid((N + kWavesPerBlock - 1) / kWavesPerBlock);
    hipLaunchKernelGGL(gemv_q5_1_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ5_1*>(W_q5_1), x, y, N, K);
}

void launch_fused_cold_moe_q4k_q51(
    const void* W_gate_exps_q4k,
    const void* W_up_exps_q4k,
    const void* W_down_exps_q51,
    const __half* x_fp16,
    const int32_t* expert_ids,
    const float* expert_weights,
    float* inter_buf,
    __half* out_fp16,
    int H,
    int FFN,
    int k_cold,
    hipStream_t stream) {
    if (k_cold <= 0) return;

    dim3 block(kWavesPerBlock * 32);
    dim3 grid1((FFN + kWavesPerBlock - 1) / kWavesPerBlock, k_cold);
    hipLaunchKernelGGL(cold_moe_gate_up_silu_q4k_kernel, grid1, block, 0, stream,
                       static_cast<const BlockQ4_K*>(W_gate_exps_q4k),
                       static_cast<const BlockQ4_K*>(W_up_exps_q4k),
                       x_fp16, expert_ids, inter_buf, H, FFN, k_cold);

    dim3 grid2((H + kWavesPerBlock - 1) / kWavesPerBlock);
    hipLaunchKernelGGL(cold_moe_down_reduce_q51_kernel, grid2, block, 0, stream,
                       static_cast<const BlockQ5_1*>(W_down_exps_q51),
                       inter_buf, expert_ids, expert_weights, out_fp16, H, FFN, k_cold);
}

} // namespace uka::kernels
