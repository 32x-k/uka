#include "reduce_tile.cuh"
#include "qsa_topk.cuh"
#include "uka/qwen4_kernels.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/q6k.hpp"
#include "uka/moe_quant.hpp"
#include "uka/rdna4_cache_hint.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdlib>

namespace uka::kernels {

namespace {

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8,  32));
    v = fmaxf(v, __shfl_xor(v, 4,  32));
    v = fmaxf(v, __shfl_xor(v, 2,  32));
    v = fmaxf(v, __shfl_xor(v, 1,  32));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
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

template <typename XLoader>
__device__ __forceinline__ float dot_q4_k_w32(const BlockQ4_K* __restrict__ row, XLoader lx, int nb, int lane) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);
        const int base_k = b * 256;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
            get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
            const uint8_t qb = blk.qs[p * 32 + lane];
            const float w0 = d * float(sc0) * float(qb & 0x0F) - dmin * float(m0);
            const float w1 = d * float(sc1) * float(qb >> 4)   - dmin * float(m1);
            acc = fmaf(w0, lx(base_k + p * 64 + lane), acc);
            acc = fmaf(w1, lx(base_k + p * 64 + 32 + lane), acc);
        }
    }
    return wave32_sum(acc);
}

__device__ __forceinline__ float4 load_x4_f32_op(const float* x, int idx) {
    return *reinterpret_cast<const float4*>(x + idx);
}

__device__ __forceinline__ float4 load_x4_fp16_op(const __half* x, int idx) {
    const uint2 raw = *reinterpret_cast<const uint2*>(x + idx);
    const __half* h = reinterpret_cast<const __half*>(&raw);
    return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
}

template <bool Streaming = true, typename X4Loader>
__device__ __forceinline__ float dot_q4_k_vec_w32(const BlockQ4_K* __restrict__ row, X4Loader lx4, int nb, int lane) {
    const int blk_sub = lane >> 3;
    const int q16     = lane & 7;
    const int p       = q16 >> 1;
    const int h       = (q16 & 1) << 4;
    const int x0_rel  = (p << 6) + h;
    const int x1_rel  = x0_rel + 32;
    float acc = 0.0f;
    for (int b = blk_sub; b < nb; b += 4) {
        const BlockQ4_K& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
        get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
        const auto* packed = reinterpret_cast<const uint4*>(blk.qs) + q16;
        const uint4 raw = Streaming ? UKA_RDNA4_WEIGHT_LOAD(packed) : *packed;
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        const int base_k = b << 8;
        float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q4 = words[w];
            const float4 x0 = lx4(base_k + x0_rel + (w << 2));
            const float4 x1 = lx4(base_k + x1_rel + (w << 2));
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
        acc = fmaf(d * float(sc0), s0, fmaf(-dmin * float(m0), sx0, acc));
        acc = fmaf(d * float(sc1), s1, fmaf(-dmin * float(m1), sx1, acc));
    }
    return wave32_sum(acc);
}

template <typename X4Loader>
__device__ __forceinline__ float dot_q5_1_vec_w32(const BlockQ5_1* __restrict__ row, X4Loader lx4, int nb, int lane) {
    const int sub = lane >> 2;
    const int q4  = lane & 3;
    const int off = q4 << 2;
    float acc = 0.0f;
    for (int b = sub; b < nb; b += 8) {
        const BlockQ5_1& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const float m = fp16_bits_to_f32(blk.m);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
        const uint32_t qs4 = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint32_t*>(blk.qs) + q4);
        const int base_k = b << 5;
        const float4 x0 = lx4(base_k + off);
        const float4 x1 = lx4(base_k + 16 + off);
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

template <typename X4Loader>
__device__ __forceinline__ float dot_q8_0_vec_w32(const BlockQ8_0* __restrict__ row, X4Loader lx4, int nb, int lane) {
    const int sub = lane >> 2;
    const int q8  = (lane & 3) << 3;
    float acc = 0.0f;
    for (int b = sub; b < nb; b += 8) {
        const BlockQ8_0& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const uint2 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint2*>(blk.qs + q8));
        const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
        const int base_k = b << 5;
        const float4 x0 = lx4(base_k + q8);
        const float4 x1 = lx4(base_k + q8 + 4);
        float s = 0.0f;
        s = fmaf(float(qp[0]), x0.x, s);
        s = fmaf(float(qp[1]), x0.y, s);
        s = fmaf(float(qp[2]), x0.z, s);
        s = fmaf(float(qp[3]), x0.w, s);
        s = fmaf(float(qp[4]), x1.x, s);
        s = fmaf(float(qp[5]), x1.y, s);
        s = fmaf(float(qp[6]), x1.z, s);
        s = fmaf(float(qp[7]), x1.w, s);
        acc = fmaf(d, s, acc);
    }
    return wave32_sum(acc);
}

__device__ __forceinline__ float2 q5_k_weight_pair(
    const BlockQ5_K& blk, int lane, int p, uint8_t qh_byte, float d, float dmin) {
    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
    get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
    const uint8_t qb = blk.qs[p * 32 + lane];
    const uint32_t hi0 = ((qh_byte >> (2 * p))     & 1u) << 4;
    const uint32_t hi1 = ((qh_byte >> (2 * p + 1)) & 1u) << 4;
    return make_float2(d * float(sc0) * float((qb & 0x0F) | hi0) - dmin * float(m0),
                       d * float(sc1) * float((qb >> 4)   | hi1) - dmin * float(m1));
}

template <int Rows, typename XLoader>
__device__ __forceinline__ void accumulate_q5_k_w32(const BlockQ5_K* __restrict__ row, XLoader lx, int nb, int lane, float (&acc)[Rows]) {
    for (int b = 0; b < nb; ++b) {
        const BlockQ5_K& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const float dmin = fp16_bits_to_f32(blk.dmin);
        const int base_k = b * 256;
        const uint8_t qh_byte = blk.qh[lane];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 w = q5_k_weight_pair(blk, lane, p, qh_byte, d, dmin);
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                acc[t] = fmaf(w.x, lx(t, base_k + p * 64 + lane), acc[t]);
                acc[t] = fmaf(w.y, lx(t, base_k + p * 64 + 32 + lane), acc[t]);
            }
        }
    }
}

template <typename XLoader>
__device__ __forceinline__ float dot_q5_k_w32(const BlockQ5_K* row, XLoader lx, int nb, int lane) {
    float acc[1]{};
    accumulate_q5_k_w32(row, [=](int, int k) { return lx(k); }, nb, lane, acc);
    return wave32_sum(acc[0]);
}

template <int Rows, typename XLoader>
__device__ __forceinline__ void accumulate_iq4_xs_w32(
    const BlockIQ4_XS* __restrict__ row, XLoader lx, int nb, int lane, float (&acc)[Rows]) {
    const int j = lane & 15;
    const bool hi = lane >= 16;
    for (int b = 0; b < nb; ++b) {
        const BlockIQ4_XS& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const uint32_t sh = uint32_t(blk.scales_h[0]) | (uint32_t(blk.scales_h[1]) << 8);
        const int base_k = b * 256;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t sl = blk.scales_l[ib >> 1];
            const uint32_t ls = ((sl >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4);
            const float dl = d * (float(ls) - 32.0f);
            const uint8_t qb = blk.qs[ib * 16 + j];
            const uint32_t code = hi ? (qb >> 4) : (qb & 0x0Fu);
            const float w = dl * float(kIQ4NLValues[code]);
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                acc[t] = fmaf(w, lx(t, base_k + ib * 32 + lane), acc[t]);
            }
        }
    }
}

template <typename XLoader>
__device__ __forceinline__ float dot_iq4_xs_w32(const BlockIQ4_XS* row, XLoader lx, int nb, int lane) {
    float acc[1]{};
    accumulate_iq4_xs_w32(row, [=](int, int k) { return lx(k); }, nb, lane, acc);
    return wave32_sum(acc[0]);
}

template <typename XLoader>
__device__ __forceinline__ float dot_q8_0_w32(const BlockQ8_0* __restrict__ row, XLoader lx, int nb, int lane) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_0& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        acc = fmaf(d * float(blk.qs[lane]), lx(b * 32 + lane), acc);
    }
    return wave32_sum(acc);
}

template <typename XLoader>
__device__ __forceinline__ float dot_q5_1_w32(const BlockQ5_1* __restrict__ row, XLoader lx, int nb, int lane) {
    float acc = 0.0f;
    const int nibble_idx = lane & 15;
    const int is_hi = lane >> 4;
    for (int b = 0; b < nb; ++b) {
        const BlockQ5_1& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const float m = fp16_bits_to_f32(blk.m);
        const uint32_t qh = uint32_t(blk.qh[0]) | (uint32_t(blk.qh[1]) << 8) |
                            (uint32_t(blk.qh[2]) << 16) | (uint32_t(blk.qh[3]) << 24);
        const uint8_t qb = blk.qs[nibble_idx];
        const uint32_t lo4 = is_hi ? (qb >> 4) : (qb & 0x0F);
        const uint32_t hi1 = ((qh >> lane) & 1u) << 4;
        const float w = d * float(lo4 | hi1) + m;
        acc = fmaf(w, lx(b * 32 + lane), acc);
    }
    return wave32_sum(acc);
}

constexpr int kWaves = 4;

// Vectorized float4 F32 GEMV with Split-K for small N.
__global__ void gemv_f32_small_n_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int K4 = K >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    // Router-scale rows have exactly two 256-thread slices; issue both loads
    // before the dependent FMA chain while preserving the chain order exactly.
    for (int k = tid; k < K4; k += 512) {
        const int k1 = k + 256;
        const float4 wv0 = UKA_RDNA4_WEIGHT_LOAD(r4 + k);
        const float4 xv0 = x4[k];
        const bool has1 = k1 < K4;
        float4 wv1 = wv0, xv1 = xv0;
        if (has1) {
            wv1 = UKA_RDNA4_WEIGHT_LOAD(r4 + k1);
            xv1 = x4[k1];
        }
        acc = fmaf(wv0.x, xv0.x, acc);
        acc = fmaf(wv0.y, xv0.y, acc);
        acc = fmaf(wv0.z, xv0.z, acc);
        acc = fmaf(wv0.w, xv0.w, acc);
        if (has1) {
            acc = fmaf(wv1.x, xv1.x, acc);
            acc = fmaf(wv1.y, xv1.y, acc);
            acc = fmaf(wv1.z, xv1.z, acc);
            acc = fmaf(wv1.w, xv1.w, acc);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_wave[lane] : 0.0f;
        v = wave32_sum(v);
        if (lane == 0) y[row] = v;
    }
}

// Row-blocked F32 small-N GEMV. Activation vector loads are reused across
// independent rows; every row keeps the exact k-order and reduction tree of
// gemv_f32_small_n_kernel.
template <int RROWS>
__global__ void gemv_f32_small_n_rows_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    __shared__ float s_wave[RROWS][8];
    const int row0 = blockIdx.x * RROWS;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row0 >= N) return;
    const int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[RROWS];
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) acc[r] = 0.0f;
    for (int k = tid; k < K4; k += 256) {
        const float4 xv = x4[k];
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const float4* r4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
            const float4 wv = UKA_RDNA4_WEIGHT_LOAD(r4 + k);
            acc[r] = fmaf(wv.x, xv.x, acc[r]);
            acc[r] = fmaf(wv.y, xv.y, acc[r]);
            acc[r] = fmaf(wv.z, xv.z, acc[r]);
            acc[r] = fmaf(wv.w, xv.w, acc[r]);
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
            float v = (lane < 8) ? s_wave[r][lane] : 0.0f;
            v = wave32_sum(v);
            const int row = row0 + r;
            if (lane == 0 && row < N) y[row] = v;
        }
    }
}


// BF16 storage of values that were previously expanded to F32.  These
// variants deliberately reproduce the float4 k-order and wave/block reduction
// trees of the corresponding F32 GEMV kernels; only the weight storage width
// changes, so decode remains bit-exact while weight traffic halves.
struct BF16PairF4 { float4 a, b; };
__device__ __forceinline__ BF16PairF4 load_bf16_pair_f4(const uint16_t* __restrict__ w) {
    const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w));
    return {{bf16_bits_to_f32(uint16_t(raw.x)), bf16_bits_to_f32(uint16_t(raw.x >> 16)),
             bf16_bits_to_f32(uint16_t(raw.y)), bf16_bits_to_f32(uint16_t(raw.y >> 16))},
            {bf16_bits_to_f32(uint16_t(raw.z)), bf16_bits_to_f32(uint16_t(raw.z >> 16)),
             bf16_bits_to_f32(uint16_t(raw.w)), bf16_bits_to_f32(uint16_t(raw.w >> 16))}};
}

__global__ void gemv_bf16_exact_small_n_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;
    const int K4 = K >> 2;
    const uint16_t* r = W + static_cast<size_t>(row) * K;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int base = 0; base < K4; base += 512) {
        const int k0 = base + tid;
        const int k1 = k0 + 256;
        const auto pair = load_bf16_pair_f4(r + 4 * (base + 2 * tid));
        const float4 xv0 = x4[k0];
        const float4 xv1 = x4[k1];
        acc = fmaf(pair.a.x, xv0.x, acc);
        acc = fmaf(pair.a.y, xv0.y, acc);
        acc = fmaf(pair.a.z, xv0.z, acc);
        acc = fmaf(pair.a.w, xv0.w, acc);
        acc = fmaf(pair.b.x, xv1.x, acc);
        acc = fmaf(pair.b.y, xv1.y, acc);
        acc = fmaf(pair.b.z, xv1.z, acc);
        acc = fmaf(pair.b.w, xv1.w, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_wave[lane] : 0.0f;
        v = wave32_sum(v);
        if (lane == 0) y[row] = v;
    }
}

template <int RROWS>
__global__ void gemv_bf16_exact_small_n_rows_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    __shared__ float s_wave[RROWS][8];
    const int row0 = blockIdx.x * RROWS;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row0 >= N) return;
    const int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[RROWS];
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) acc[r] = 0.0f;
    for (int base = 0; base < K4; base += 512) {
        const int k0 = base + tid;
        const int k1 = k0 + 256;
        const float4 xv0 = x4[k0];
        const float4 xv1 = x4[k1];
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const uint16_t* wr = W + static_cast<size_t>(row) * K;
            const auto pair = load_bf16_pair_f4(wr + 4 * (base + 2 * tid));
            acc[r] = fmaf(pair.a.x, xv0.x, acc[r]);
            acc[r] = fmaf(pair.a.y, xv0.y, acc[r]);
            acc[r] = fmaf(pair.a.z, xv0.z, acc[r]);
            acc[r] = fmaf(pair.a.w, xv0.w, acc[r]);
            acc[r] = fmaf(pair.b.x, xv1.x, acc[r]);
            acc[r] = fmaf(pair.b.y, xv1.y, acc[r]);
            acc[r] = fmaf(pair.b.z, xv1.z, acc[r]);
            acc[r] = fmaf(pair.b.w, xv1.w, acc[r]);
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
            float v = (lane < 8) ? s_wave[r][lane] : 0.0f;
            v = wave32_sum(v);
            const int row = row0 + r;
            if (lane == 0 && row < N) y[row] = v;
        }
    }
}

__device__ __forceinline__ float bf16_exact_dot(const uint16_t* W, const float* x, int row, int K) {
    const int lane = threadIdx.x & 31;
    const int K4 = K >> 2;
    const uint16_t* r = W + static_cast<size_t>(row) * K;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int base = 0; base < K4; base += 64) {
        const int k0 = base + lane;
        const int k1 = k0 + 32;
        const auto pair = load_bf16_pair_f4(r + 4 * (base + 2 * lane));
        const float4 xv0 = x4[k0];
        const float4 xv1 = x4[k1];
        acc = fmaf(pair.a.x, xv0.x, acc);
        acc = fmaf(pair.a.y, xv0.y, acc);
        acc = fmaf(pair.a.z, xv0.z, acc);
        acc = fmaf(pair.a.w, xv0.w, acc);
        acc = fmaf(pair.b.x, xv1.x, acc);
        acc = fmaf(pair.b.y, xv1.y, acc);
        acc = fmaf(pair.b.z, xv1.z, acc);
        acc = fmaf(pair.b.w, xv1.w, acc);
    }
    return wave32_sum(acc);
}

__global__ void gemv_bf16_exact_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (row >= N) return;
    const float acc = bf16_exact_dot(W, x, row, K);
    if ((threadIdx.x & 31) == 0) y[row] = acc;
}

// One wave per stream, all four waves at the same hidden coordinate.
__global__ void mix_hc_decode_kernel(const uint16_t* W, const float* lo, const float* xn,
                                     float* gate, float* mixed) {
    constexpr int H = 2048;
    __shared__ float weights[4];
    const int stream = threadIdx.x / 32;
    const int row = stream * H + blockIdx.x;
    const float dot = bf16_exact_dot(W, lo, row, 256);
    if ((threadIdx.x & 31) == 0) {
        const float w = sigmoid_f(dot);
        weights[stream] = w;
        gate[row] = xn[row] * w;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // GR contracts each multiply-add. Summing rounded gate values differs.
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sum = fmaf(xn[i * H + blockIdx.x], weights[i], sum);
        mixed[blockIdx.x] = sum * 0.25f;
    }
}

__global__ void hc_down_silu_inject_bf16_kernel(const uint16_t* __restrict__ Wd,
                                                const uint16_t* __restrict__ Wi,
                                                const float* __restrict__ x,
                                                float* __restrict__ lo,
                                                float* __restrict__ inject,
                                                int nd, int ni, int K, float inv_hc) {
    __shared__ float s_wave[4][8];
    constexpr int RROWS = 4;
    const int row0 = blockIdx.x * RROWS;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[RROWS] = {};
    for (int base = 0; base < K4; base += 512) {
        const int k0 = base + tid, k1 = k0 + 256;
        const float4 xv0 = x4[k0], xv1 = x4[k1];
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            const int row = row0 + r;
            const bool inj = row >= nd;
            if (row >= nd + ni) continue;
            const int rr = inj ? row - nd : row;
            const uint16_t* wr = (inj ? Wi : Wd) + static_cast<size_t>(rr) * K;
            const auto pair = load_bf16_pair_f4(wr + 4 * (base + 2 * tid));
            acc[r] = fmaf(pair.a.x, xv0.x, acc[r]);
            acc[r] = fmaf(pair.a.y, xv0.y, acc[r]);
            acc[r] = fmaf(pair.a.z, xv0.z, acc[r]);
            acc[r] = fmaf(pair.a.w, xv0.w, acc[r]);
            acc[r] = fmaf(pair.b.x, xv1.x, acc[r]);
            acc[r] = fmaf(pair.b.y, xv1.y, acc[r]);
            acc[r] = fmaf(pair.b.z, xv1.z, acc[r]);
            acc[r] = fmaf(pair.b.w, xv1.w, acc[r]);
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
            float v = lane < 8 ? s_wave[r][lane] : 0.0f;
            v = wave32_sum(v);
            const int row = row0 + r;
            if (lane == 0 && row < nd + ni) {
                if (row < nd) lo[row] = silu_f(v * inv_hc);
                else inject[row - nd] = v;
            }
        }
    }
}

// One loaded weight pair feeds every token. The packed BF16 layout fixes
// the per-lane chain and the reduction geometry to those of the decode GEMV.
template <int Tokens, bool Small>
__global__ void gemv_bf16_exact_batch_kernel(const uint16_t* W, const uint16_t* Wi,
                                             const float* x, float* y, float* inject,
                                             int N, int ni, int K, int T, float inv_hc) {
    const size_t first = size_t(blockIdx.y) * Tokens;
    x += first * K;
    y += first * N;
    if (inject) inject += first * ni;
    if constexpr (Tokens == 2) T = 2; // exact two-row dispatch, no tail tile
    else T -= int(first);
    constexpr int stride = Small ? 256 : 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = Small ? blockIdx.x : blockIdx.x * kWaves + wave;
    if (row >= N + ni) return;
    const bool is_inject = row >= N;
    const auto* w = (is_inject ? Wi : W) + size_t(is_inject ? row - N : row) * K;
    const int worker = Small ? tid : lane;
    float acc[Tokens]{};
    for (int base = 0; base < K / 4; base += 2 * stride) {
        const auto pair = load_bf16_pair_f4(w + 4 * (base + 2 * worker));
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= T) continue;
            const auto* x4 = reinterpret_cast<const float4*>(x + size_t(t) * K);
            const float4 a = x4[base + worker];
            const float4 b = x4[base + worker + stride];
            float v = fmaf(pair.a.x, a.x, acc[t]);
            v = fmaf(pair.a.y, a.y, v);
            v = fmaf(pair.a.z, a.z, v);
            v = fmaf(pair.a.w, a.w, v);
            v = fmaf(pair.b.x, b.x, v);
            v = fmaf(pair.b.y, b.y, v);
            v = fmaf(pair.b.z, b.z, v);
            acc[t] = fmaf(pair.b.w, b.w, v);
        }
    }
    __shared__ float sums[Small ? Tokens : 1][8];
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t] = wave32_sum(acc[t]);
        if constexpr (Small) {
            if (lane == 0) sums[t][wave] = acc[t];
        }
    }
    if constexpr (Small) __syncthreads();
    if (Small && wave != 0) return;
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (t >= T) continue;
        float v = acc[t];
        if constexpr (Small) v = wave32_sum(lane < 8 ? sums[t][lane] : 0.0f);
        if (lane == 0) {
            if (is_inject) inject[size_t(t) * ni + row - N] = v;
            else y[size_t(t) * N + row] = Wi ? silu_f(v * inv_hc) : v;
        }
    }
}

// Full prefill tiles only. The mirror interleaves two K fragments per
// worker. Keep that pairing, including the second reduction for HC down.
template<bool Small>
__global__ void gemv_bf16_prefill_kernel(const uint16_t* W, const uint16_t* Wi,
        const float4* x, float* y, float* inject, int N, int ni, int K, float inv_hc) {
    constexpr int R = 4, M = 8;
    constexpr int stride = Small ? 256 : 32;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int worker = Small ? threadIdx.x : lane;
    const int row = R * (Small ? blockIdx.x : blockIdx.x * kWaves + wave);
    const int first = blockIdx.y * M;
    const bool extra = row >= N;
    const int start = extra ? row - N : row;
    const auto* w = (extra ? Wi : W) + size_t(start) * K;
    float acc[R][M]{};
    for (int base = 0; base < K / 4; base += 2 * stride) {
        BF16PairF4 pair[R];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            pair[r] = load_bf16_pair_f4(w + r * K + 4 * (base + 2 * worker));
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const auto* input = x + size_t(first + m) * (K / 4) + base + worker;
            const float4 a = input[0], b = input[stride];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float v = fmaf(pair[r].a.x, a.x, acc[r][m]);
                v = fmaf(pair[r].a.y, a.y, v);
                v = fmaf(pair[r].a.z, a.z, v);
                v = fmaf(pair[r].a.w, a.w, v);
                v = fmaf(pair[r].b.x, b.x, v);
                v = fmaf(pair[r].b.y, b.y, v);
                v = fmaf(pair[r].b.z, b.z, v);
                acc[r][m] = fmaf(pair[r].b.w, b.w, v);
            }
        }
    }
    float result = reduce_4x8_tile(acc);
    if constexpr (Small) {
        // Transpose the eight wave partials. Each thread completes one
        // output in the same 4,2,1 order as wave32_sum with eight values.
        __shared__ float partial[8][32];
        partial[wave][lane] = result;
        __syncthreads();
        if (wave) return;
        float sums[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sums[i] = (partial[i][lane] + 0.f) + (partial[i + 4][lane] + 0.f);
        result = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    }
    const int t = first + lane / R;
    const int r = start + lane % R;
    if (extra) inject[size_t(t) * ni + r] = result;
    else y[size_t(t) * N + r] = Wi ? silu_f(result * inv_hc) : result;
}

// Compute two logical waves per physical wave. Keep the 256-thread
// kernel's per-lane FMA order and wave-sum pairing for the router.
__global__ void gemv_f32_router_kernel(const float* __restrict__ W,
                                      const float* __restrict__ x, float* __restrict__ y) {
    constexpr int input_vectors = 2560 / 4;
    __shared__ float sums[4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const float4* weights = reinterpret_cast<const float4*>(W) + blockIdx.x * input_vectors;
    const float4* input = reinterpret_cast<const float4*>(x);
    float lo = 0.0f;
    float hi = 0.0f;
    #pragma unroll
    for (int k = tid; k < input_vectors; k += 256) {
        const float4 a = weights[k];
        const float4 b = input[k];
        lo = fmaf(a.x, b.x, lo);
        lo = fmaf(a.y, b.y, lo);
        lo = fmaf(a.z, b.z, lo);
        lo = fmaf(a.w, b.w, lo);
    }
    #pragma unroll
    for (int k = tid + 128; k < input_vectors; k += 256) {
        const float4 a = weights[k];
        const float4 b = input[k];
        hi = fmaf(a.x, b.x, hi);
        hi = fmaf(a.y, b.y, hi);
        hi = fmaf(a.z, b.z, hi);
        hi = fmaf(a.w, b.w, hi);
    }
    lo = wave32_sum(lo);
    hi = wave32_sum(hi);
    if (lane == 0) sums[wave] = lo + hi;
    __syncthreads();
    if (tid == 0) y[blockIdx.x] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
}

__global__ void gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int k = lane; k < K4; k += 32) {
        const float4 wv = UKA_RDNA4_WEIGHT_LOAD(r4 + k);
        const float4 xv = x4[k];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) y[row] = acc;
}

template <int Waves, int Unroll, int FixedK = 0>
__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int row = blockIdx.x * Waves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if constexpr (Waves > 1) {
        if (row >= N) return;
    }
    const int width = FixedK ? FixedK : K;
    const uint16_t* r = W + static_cast<size_t>(row) * width;
    float acc = 0.0f;
    #pragma unroll Unroll
    for (int k = lane; k < width; k += 32) acc = fmaf(bf16_bits_to_f32(r[k]), x[k], acc);
    acc = wave32_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Batched variants for EXL3 verify: one block computes its row's dot product
// for ALL T inputs, reading W once. Per (row, t) accumulation order is
// identical to the single-vector kernels, so results are bit-identical.
// Each wave covers R consecutive rows so the shared x reads are amortized
// across rows (the per-lane K residue class and fma order of every row's dot
// product are unchanged — bitwise identical to R=1).
constexpr int kBatchRows = 4;
template <int Rows, int R = 1>
__global__ void gemv_f32_batch_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K, int count) {
    if constexpr (Rows == 8) {
        x += size_t(blockIdx.y) * 8 * K;
        y += size_t(blockIdx.y) * 8 * N;
    }
    const int T = Rows ? Rows : count;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * (kWaves * R) + (threadIdx.x >> 5) * R;
    const int m = min(R, N - r0);
    if (m <= 0) return;
    const int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[R][Rows ? Rows : 16];
    const float4* r4[R];
    for (int rr = 0; rr < R; ++rr) {
        r4[rr] = reinterpret_cast<const float4*>(W + static_cast<size_t>(min(r0 + rr, N - 1)) * K);
        for (int t = 0; t < T; ++t) acc[rr][t] = 0.0f;
    }
    for (int k = lane; k < K4; k += 32) {
        float4 wv[R];
        for (int rr = 0; rr < R; ++rr)
            wv[rr] = r4[rr][k]; // clamped pointer: dead rows re-read row N-1
        for (int t = 0; t < T; ++t) {
            const float4 xv = x4[size_t(t) * K4 + k];
            for (int rr = 0; rr < R; ++rr) {
                acc[rr][t] = fmaf(wv[rr].x, xv.x, acc[rr][t]);
                acc[rr][t] = fmaf(wv[rr].y, xv.y, acc[rr][t]);
                acc[rr][t] = fmaf(wv[rr].z, xv.z, acc[rr][t]);
                acc[rr][t] = fmaf(wv[rr].w, xv.w, acc[rr][t]);
            }
        }
    }
    for (int rr = 0; rr < m; ++rr) {
        for (int t = 0; t < T; ++t) {
            const float v = wave32_sum(acc[rr][t]);
            if (lane == 0) y[size_t(t) * N + r0 + rr] = v;
        }
    }
}

template <int Rows>
__global__ void gemv_f32_small_n_batch_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K, int count) {
    if constexpr (Rows == 8) {
        x += size_t(blockIdx.y) * 8 * K;
        y += size_t(blockIdx.y) * 8 * N;
    }
    const int T = Rows ? Rows : count;
    __shared__ float s_wave[Rows ? Rows : 16][8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int K4 = K >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[Rows ? Rows : 16];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int k = tid; k < K4; k += 256) {
        const float4 wv = UKA_RDNA4_WEIGHT_LOAD(r4 + k);
        for (int t = 0; t < T; ++t) {
            const float4 xv = x4[size_t(t) * K4 + k];
            acc[t] = fmaf(wv.x, xv.x, acc[t]);
            acc[t] = fmaf(wv.y, xv.y, acc[t]);
            acc[t] = fmaf(wv.z, xv.z, acc[t]);
            acc[t] = fmaf(wv.w, xv.w, acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        const float a = wave32_sum(acc[t]);
        if (lane == 0) s_wave[t][wave] = a;
    }
    __syncthreads();
    for (int t = wave; t < T; t += 8) {
        const float sum = wave32_sum(lane < 8 ? s_wave[t][lane] : 0.0f);
        if (lane == 0) y[size_t(t) * N + row] = sum;
    }
}

// Narrow-N note: an LDS x-staging variant and a TG=2 wave split were both
// measured slower here — the kernel is wave-count-limited (N/kWaves blocks)
// and the extra staging/sync traffic outweighs the x reuse.
template <int Rows, int R = 1, int TG = 1>
__global__ void gemv_bf16_batch_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K, int count) {
    const int T = Rows ? Rows : count;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int r_local = wave / TG, tg = wave % TG;
    const int t0 = (T * tg) / TG, t1 = (T * (tg + 1)) / TG;
    const int r0 = blockIdx.x * (kWaves / TG * R) + r_local * R;
    const int m = min(R, N - r0);
    if (m <= 0) return;
    float acc[R][Rows ? Rows : 16];
    const uint16_t* rp[R];
    for (int rr = 0; rr < R; ++rr) {
        rp[rr] = W + static_cast<size_t>(min(r0 + rr, N - 1)) * K;
        for (int t = 0; t < T; ++t) acc[rr][t] = 0.0f;
    }
    for (int k = lane; k < K; k += 32) {
        float w[R];
        for (int rr = 0; rr < R; ++rr)
            w[rr] = bf16_bits_to_f32(rp[rr][k]); // clamped: dead rows re-read N-1
        for (int t = t0; t < t1; ++t) {
            const float xv = x[size_t(t) * K + k];
            for (int rr = 0; rr < R; ++rr)
                acc[rr][t] = fmaf(w[rr], xv, acc[rr][t]);
        }
    }
    for (int rr = 0; rr < m; ++rr) {
        for (int t = t0; t < t1; ++t) {
            const float v = wave32_sum(acc[rr][t]);
            if (lane == 0) y[size_t(t) * N + r0 + rr] = v;
        }
    }
}

__global__ void gemv_q5_k_kernel(const BlockQ5_K* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int nb = K >> 8;
    float s = dot_q5_k_w32(W + static_cast<size_t>(row) * nb, [x](int i) { return x[i]; }, nb, lane);
    if (lane == 0) y[row] = s;
}

template <int Rows>
__global__ void gemv_q5_k_batch_kernel(const BlockQ5_K* __restrict__ W,
                                       const float* __restrict__ x, float* __restrict__ y,
                                       int N, int K) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int blocks = K / 256;
    float acc[Rows]{};
    accumulate_q5_k_w32(W + size_t(row) * blocks,
                        [=](int t, int k) { return x[size_t(t) * K + k]; }, blocks, lane, acc);
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        const float sum = wave32_sum(acc[t]);
        if (lane == 0) y[size_t(t) * N + row] = sum;
    }
}

// ---- Embedding -> R[hc, H] ----
__global__ void embed_q8_0_to_hc_kernel(const BlockQ8_0* __restrict__ emb, int32_t tok, float* __restrict__ R, int H, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const int nb = H >> 5;
    const BlockQ8_0& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 5)];
    const float val = fp16_bits_to_f32(blk.d) * float(blk.qs[idx & 31]);
    for (int c = 0; c < hc; ++c) {
        R[static_cast<size_t>(c) * H + idx] = val;
    }
}

__device__ __forceinline__ float dequant_q5k_at(const BlockQ5_K& blk, int idx) {
    const int sub = (idx >> 5) & 7;
    const int j = idx & 31;
    uint8_t sc, mn;
    get_scale_min_k4(sub, blk.scales, sc, mn);
    const uint8_t qb = blk.qs[(sub >> 1) * 32 + j];
    const uint32_t code4 = (sub & 1) ? (qb >> 4) : (qb & 0x0Fu);
    const uint32_t hi = ((blk.qh[j] >> sub) & 1u) << 4;
    return fp16_bits_to_f32(blk.d) * float(sc) * float(code4 | hi) - fp16_bits_to_f32(blk.dmin) * float(mn);
}

__global__ void embed_q5_k_to_hc_kernel(const BlockQ5_K* __restrict__ emb, int32_t tok, float* __restrict__ R, int H, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const int nb = H >> 8;
    const BlockQ5_K& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 8)];
    const float val = dequant_q5k_at(blk, idx & 255);
    for (int c = 0; c < hc; ++c) {
        R[static_cast<size_t>(c) * H + idx] = val;
    }
}

// ---- Grouped RMSNorm (256 threads per row) ----
__global__ void rms_norm_grouped_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ y,
    int n_cols,
    int n_groups,
    float eps) {
    __shared__ float s_part[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* in = x + static_cast<size_t>(row) * n_cols;
    const float* ga = gamma ? (gamma + static_cast<size_t>(row % n_groups) * n_cols) : nullptr;
    float* out = y + static_cast<size_t>(row) * n_cols;

    float sum = 0.0f;
    for (int c = tid; c < n_cols; c += 256) {
        float v = in[c];
        sum = fmaf(v, v, sum);
    }
    sum = wave32_sum(sum);
    if (lane == 0) s_part[wave] = sum;
    __syncthreads();

    float total = (lane < 8) ? s_part[lane] : 0.0f;
    total = wave32_sum(total);
    const float scale = rsqrtf(total / float(n_cols) + eps);

    for (int c = tid; c < n_cols; c += 256) {
        float v = in[c] * scale;
        out[c] = ga ? (v * ga[c]) : v;
    }
}

// ---- Hyper-Connections ----
__global__ void gr_down_silu_kernel(float* __restrict__ lo, int hc_lr, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc_lr) return;
    const float x = lo[i] * inv_hc;
    lo[i] = silu_f(x);
}

template <bool PublishFP16>
__global__ void gr_pre_gated_kernel(const float* __restrict__ xn, float* __restrict__ gate,
                                    float* __restrict__ mixed, int H, int hc,
                                    __half* __restrict__ mixed16, __half* __restrict__ mapped16) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t i = static_cast<size_t>(c) * H + d;
        const float w = sigmoid_f(gate[i]);
        const float p = xn[i] * w;
        gate[i] = p;
        sum += p;
    }
    const float output = sum / float(hc);
    mixed[d] = output;
    if constexpr (PublishFP16) {
        const __half rounded = __float2half(output);
        mixed16[d] = rounded;
        if (mapped16) mapped16[d] = rounded;
    }
}

__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int H, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * hc) return;
    const int c = idx / H;
    const int d = idx % H;
    const float w = 2.0f * sigmoid_f(inj[c] / float(hc));
    R[idx] = fmaf(bo[d], w, R[idx]);
}

// ---- PLE (Layer 1) ----
__global__ void ple_gate_kernel(const float* __restrict__ key, const float* __restrict__ query, float* __restrict__ g, int H, float inv_sqrt_H) {
    __shared__ float s_part[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    for (int d = tid; d < H; d += 256) {
        acc += key[static_cast<size_t>(row) * H + d] * query[static_cast<size_t>(row) * H + d];
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    __syncthreads();
    float total = (lane < 8) ? s_part[lane] : 0.0f;
    total = wave32_sum(total);
    if (tid == 0) {
        const float s = total * inv_sqrt_H;
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        g[row] = sigmoid_f(sign * mag);
    }
}

__global__ void ple_mul_gate_kernel(const float* __restrict__ val, const float* __restrict__ g, float* __restrict__ gated, int H, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * hc) return;
    gated[i] = val[i % H] * g[i / H];
}

// Fused per-token PLE step for EXL3 verify — replaces the 6-kernel sequence
// (norm_query -> gate -> mul_gate -> norm_conv -> conv_residual -> advance)
// with identical per-op math, so results are bit-exact. One block per token
// because R/history mutation must stay sequential across tokens.
__global__ void ple_token_step_kernel(
    float* __restrict__ R,           // [T][hc_dim] inout
    const float* __restrict__ key,   // [T][hc_dim] already normed
    const float* __restrict__ val,   // [T][H]
    const float* __restrict__ gam_q, // [hc_dim]
    const float* __restrict__ gam_c, // [hc_dim]
    const float* __restrict__ conv_w,// [hc_dim*4]
    float* __restrict__ hist,        // [hc_dim*9] global, mutated
    float* __restrict__ gated_out,   // [T][hc_dim]
    float* __restrict__ norm_out,    // [T][hc_dim]
    int H, int hc, float eps, float inv_sqrt_H) {
    __shared__ float s_part[8];
    __shared__ float s_g[8];
    __shared__ float s_scale[8];
    const int t = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int hc_dim = H * hc;
    R         += size_t(t) * hc_dim;
    key       += size_t(t) * hc_dim;
    val       += size_t(t) * H;
    gated_out += size_t(t) * hc_dim;
    norm_out  += size_t(t) * hc_dim;

    // 1) norm_query scales (qry is not materialized; recomputed inline below)
    for (int r = 0; r < hc; ++r) {
        const float* in = R + size_t(r) * H;
        float sum = 0.0f;
        for (int c = tid; c < H; c += 256) { const float v = in[c]; sum = fmaf(v, v, sum); }
        sum = wave32_sum(sum);
        if (lane == 0) s_part[wave] = sum;
        __syncthreads();
        if (wave == 0) {
            float total = (lane < 8) ? s_part[lane] : 0.0f;
            total = wave32_sum(total);
            if (lane == 0) s_scale[r] = rsqrtf(total / float(H) + eps);
        }
        __syncthreads();
    }
    // 2) gate per channel: g[r] = sigmoid(sign * sqrt(|sum key*qry| / H))
    for (int r = 0; r < hc; ++r) {
        const float* krow = key  + size_t(r) * H;
        const float* rrow = R    + size_t(r) * H;
        const float* qg   = gam_q + size_t(r) * H;
        const float sc = s_scale[r];
        float acc = 0.0f;
        for (int c = tid; c < H; c += 256) {
            const float qry = (rrow[c] * sc) * qg[c];
            acc += krow[c] * qry;
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_part[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float total = (lane < 8) ? s_part[lane] : 0.0f;
            total = wave32_sum(total);
            if (lane == 0) {
                const float s = total * inv_sqrt_H;
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                s_g[r] = sigmoid_f(sign * mag);
            }
        }
        __syncthreads();
    }
    // 3) mul_gate
    for (int c = tid; c < hc_dim; c += 256) {
        gated_out[c] = val[c % H] * s_g[c / H];
    }
    __syncthreads();
    // 4) norm_conv -> norm_out
    for (int r = 0; r < hc; ++r) {
        const float* in = gated_out + size_t(r) * H;
        float sum = 0.0f;
        for (int c = tid; c < H; c += 256) { const float v = in[c]; sum = fmaf(v, v, sum); }
        sum = wave32_sum(sum);
        if (lane == 0) s_part[wave] = sum;
        __syncthreads();
        if (wave == 0) {
            float total = (lane < 8) ? s_part[lane] : 0.0f;
            total = wave32_sum(total);
            if (lane == 0) s_scale[r] = rsqrtf(total / float(H) + eps);
        }
        __syncthreads();
        const float sc = s_scale[r];
        float* out = norm_out + size_t(r) * H;
        const float* ga = gam_c + size_t(r) * H;
        for (int c = tid; c < H; c += 256) {
            out[c] = (in[c] * sc) * ga[c];
        }
        __syncthreads();
    }
    // 5) conv residual (reads history before advance)
    for (int c = tid; c < hc_dim; c += 256) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = (k == 3) ? norm_out[c] : hist[static_cast<size_t>(c) * 9 + 3 * k];
            sum += x * conv_w[static_cast<size_t>(c) * 4 + k];
        }
        R[c] = R[c] + (gated_out[c] + silu_f(sum));
    }
    __syncthreads();
    // 6) history advance
    for (int c = tid; c < hc_dim; c += 256) {
        float* col = hist + static_cast<size_t>(c) * 9;
        #pragma unroll
        for (int r = 0; r < 8; ++r) col[r] = col[r + 1];
        col[8] = norm_out[c];
    }
}

__global__ void ple_dilated_conv_residual_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ norm,
    const float* __restrict__ hist, // [hc_dim, 9]
    const float* __restrict__ w,    // [hc_dim, 4]
    int hc_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = (k == 3) ? norm[c] : hist[static_cast<size_t>(c) * 9 + 3 * k];
        sum += x * w[static_cast<size_t>(c) * 4 + k];
    }
    R[c] = R[c] + (gated[c] + silu_f(sum));
}

__global__ void ple_history_advance_kernel(float* __restrict__ hist, const float* __restrict__ norm, int hc_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* col = hist + static_cast<size_t>(c) * 9;
    #pragma unroll
    for (int r = 0; r < 8; ++r) col[r] = col[r + 1];
    col[8] = norm[c];
}

// ---- GDN (Gated DeltaNet) ----
__global__ void gdn_conv_silu_kernel(
    const float* __restrict__ hist_in,
    float* __restrict__ hist_out,
    const float* __restrict__ qkv,
    const float* __restrict__ w,
    float* __restrict__ h_out,
    int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* hin = hist_in + static_cast<size_t>(c) * 3;
    const float v0 = hin[0], v1 = hin[1], v2 = hin[2], v3 = qkv[c];
    const float* wc = w + static_cast<size_t>(c) * 4;
    const float sum = v0 * wc[0] + v1 * wc[1] + v2 * wc[2] + v3 * wc[3];
    h_out[c] = silu_f(sum);
    float* hout = hist_out + static_cast<size_t>(c) * 3;
    hout[0] = v1; hout[1] = v2; hout[2] = v3;
}

__global__ void gdn_l2_norm_kernel(float* __restrict__ data, int S, float eps) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x; // 0..31, S=128 -> 4 elems/lane
    float* r = data + static_cast<size_t>(row) * S;
    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = r[i * 32 + lane];
        acc = fmaf(v[i], v[i], acc);
    }
    acc = wave32_sum(acc);
    const float inv = rsqrtf(acc + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i * 32 + lane] = v[i] * inv;
    }
}

// Fused GDN step + output RMSNorm + sigmoid(z) gate
// Grid: (n_v_heads), Block: 128 threads (4 waves) -> each thread owns 1 column of S=128!
// Actually for coalesced state[i, h, col], 1 wave per 4 cols or 1 block per head with 4 waves:
__global__ void gdn_step_kernel(
    const float* __restrict__ state_in, // [S, n_v_heads, S]
    float* __restrict__ state_out,      // [S, n_v_heads, S]
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ o_out, // [n_v_heads, S]
    int h_k,
    int h_v) {
    constexpr int S = 128;
    constexpr int COLS = 4;
    const int head = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.y * COLS + wave;
    const int qh   = head % h_k;

    // Coalesced state layout: state[(head * S + col) * S + i] -> 32 lanes read 128B contiguous!
    const float* s_in  = state_in  + (static_cast<size_t>(head) * S + col) * S;
    float*       s_out = state_out + (static_cast<size_t>(head) * S + col) * S;
    float s_sh[4], k_r[4], q_r[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s_sh[r] = s_in[i];
        k_r[r]  = k[qh * S + i];
        q_r[r]  = q[qh * S + i];
    }

    const float g_val = expf(gate[head]);
    float kv = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) kv = fmaf(s_sh[r], k_r[r], kv);
    kv = wave32_sum(kv);

    const float delta = fmaf(-g_val, kv, v[head * S + col]) * beta[head];
    float att = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_sh[r] = fmaf(k_r[r], delta, g_val * s_sh[r]);
        att = fmaf(s_sh[r], q_r[r], att);
    }
    att = wave32_sum(att);
    if (lane == 0) {
        o_out[head * S + col] = att * rsqrtf(float(S));
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s_out[i] = s_sh[r];
    }
}

// One wave owns a state column throughout the accepted path.
__global__ void gdn_commit_state_kernel(
    TreeSpec tree, int accepted, const float* state_in, float* state_out,
    const float* k, const float* v, const float* gate, const float* beta,
    int h_k, int h_v, size_t stride) {
    constexpr int S = 128;
    const int head = blockIdx.x;
    const int col = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int qh = head % h_k;
    const size_t base = (size_t(head) * S + col) * S + lane;
    float state[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) state[r] = state_in[base + r * 32];

    for (int step = 0; step < accepted; ++step) {
        const int node = tree.path_indices[step];
        const size_t hv_offset = size_t(node) * h_v + head;
        const float decay = expf(gate[hv_offset]);
        const float* key = k + size_t(node) * stride + qh * S + lane;
        float keys[4], kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            keys[r] = key[r * 32];
            kv = fmaf(state[r], keys[r], kv);
        }
        kv = wave32_sum(kv);
        const float value = v[size_t(node) * stride + head * S + col];
        const float delta = fmaf(-decay, kv, value) * beta[hv_offset];
        #pragma unroll
        for (int r = 0; r < 4; ++r) state[r] = fmaf(keys[r], delta, decay * state[r]);
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) state_out[base + r * 32] = state[r];
}

__global__ void gdn_commit_history_kernel(
    TreeSpec tree, int accepted, float* history, const float* raw_qkv, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    // Three accepted rows fully replace the previous convolution window.
    #pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int node = tree.path_indices[accepted - 3 + tap];
        history[size_t(c) * 3 + tap] = raw_qkv[size_t(node) * channels + c];
    }
}

__global__ void gdn_out_norm_sigmoid_kernel(
    const float* __restrict__ o,
    const float* __restrict__ z,
    const float* __restrict__ gamma,
    float* __restrict__ y,
    int S,
    float eps) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x; // 0..31, S=128 -> 4 elems/lane
    const float* oh = o + static_cast<size_t>(head) * S;
    const float* zh = z + static_cast<size_t>(head) * S;
    float* yh = y + static_cast<size_t>(head) * S;

    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = oh[i * 32 + lane];
        acc = fmaf(v[i], v[i], acc);
    }
    acc = wave32_sum(acc);
    const float inv = rsqrtf(acc / float(S) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 32 + lane;
        yh[idx] = (v[i] * inv * gamma[idx]) * sigmoid_f(zh[idx]);
    }
}

// ---- Tree-verify single-pass variants --------------------------------------
// Each kernel runs the SAME per-token math as its single-node counterpart for
// every tree node in one launch. Recurrent inputs (conv window / GDN state)
// come from the staged per-node slot of parent[n] (parents always precede
// children in node order, and the same thread/wave owns the same channel/
// column slice across node iterations, so the sequential in-block loop is
// bit-identical to N sequential launches).

__global__ void gdn_conv_silu_tree_kernel(
    const float* __restrict__ hist_base, // [C,3] committed
    float* __restrict__ hist_stag,       // [N][C,3]
    const float* __restrict__ qkv,       // [N][C]
    const float* __restrict__ w,         // [C,4]
    float* __restrict__ h_out,           // [N][C]
    const int32_t* __restrict__ parent,  // [N]
    int C, int N) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* wc = w + static_cast<size_t>(c) * 4;
    for (int n = 0; n < N; ++n) {
        // Loop-carried dependency through hist_stag: parent must be visible to
        // children in the SAME thread — force compiler ordering (same-thread
        // store->load ordering is only guaranteed in program order).
        asm volatile("" ::: "memory");
        const int par = parent[n];
        const float* hin = (par < 0 ? hist_base
                                    : hist_stag + static_cast<size_t>(par) * C * 3)
                           + static_cast<size_t>(c) * 3;
        const float v0 = hin[0], v1 = hin[1], v2 = hin[2], v3 = qkv[static_cast<size_t>(n) * C + c];
        const float sum = v0 * wc[0] + v1 * wc[1] + v2 * wc[2] + v3 * wc[3];
        h_out[static_cast<size_t>(n) * C + c] = silu_f(sum);
        float* hout = hist_stag + (static_cast<size_t>(n) * C + c) * 3;
        hout[0] = v1; hout[1] = v2; hout[2] = v3;
        asm volatile("" ::: "memory");
    }
}

__global__ void gdn_l2_norm_tree_kernel(float* __restrict__ data, int C, int S, float eps) {
    const int row  = blockIdx.x;
    const int node = blockIdx.y;
    const int lane = threadIdx.x;
    float* r = data + static_cast<size_t>(node) * C + row * S;
    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = r[i * 32 + lane];
        acc = fmaf(v[i], v[i], acc);
    }
    acc = wave32_sum(acc);
    const float inv = rsqrtf(acc + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i * 32 + lane] = v[i] * inv;
    }
}

// Grid (n_v_heads, S/4): each block owns a (head, col) slice for every node,
// so the node loop's parent-state reads hit values this same block staged.
// q/k/v keep explicit per-node strides (q and k share the expanded buffer).
__global__ void gdn_step_tree_kernel(
    const float* __restrict__ state_base, // [S,h_v,S] committed
    float* __restrict__ state_stag,       // [N][S,h_v,S]
    const float* __restrict__ q,          // [N] stride q_str
    const float* __restrict__ k,          // [N] stride k_str
    const float* __restrict__ v,          // [N] stride v_str
    const float* __restrict__ gate,       // [N][h_v]
    const float* __restrict__ beta,       // [N][h_v]
    float* __restrict__ o_out,            // [N][h_v*S]
    const int32_t* __restrict__ parent,
    size_t q_str, size_t k_str, size_t v_str,
    int h_k, int h_v, int N) {
    constexpr int S = 128;
    const int head = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.y * 4 + wave;
    const int qh   = head % h_k;
    const size_t st_elems = static_cast<size_t>(S) * h_v * S;
    const size_t sl_off   = (static_cast<size_t>(head) * S + col) * S;
    for (int n = 0; n < N; ++n) {
        asm volatile("" ::: "memory");
        const int par = parent[n];
        const float* s_in  = (par < 0 ? state_base : state_stag + static_cast<size_t>(par) * st_elems) + sl_off;
        float*       s_out = state_stag + static_cast<size_t>(n) * st_elems + sl_off;
        const float* q_n   = q    + static_cast<size_t>(n) * q_str;
        const float* k_n   = k    + static_cast<size_t>(n) * k_str;
        const float* v_n   = v    + static_cast<size_t>(n) * v_str;
        const float* gt_n  = gate + static_cast<size_t>(n) * h_v;
        const float* bt_n  = beta + static_cast<size_t>(n) * h_v;
        float s_sh[4], k_r[4], q_r[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            s_sh[r] = s_in[i];
            k_r[r]  = k_n[qh * S + i];
            q_r[r]  = q_n[qh * S + i];
        }
        const float g_val = expf(gt_n[head]);
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) kv = fmaf(s_sh[r], k_r[r], kv);
        kv = wave32_sum(kv);
        const float delta = fmaf(-g_val, kv, v_n[head * S + col]) * bt_n[head];
        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_sh[r] = fmaf(k_r[r], delta, g_val * s_sh[r]);
            att = fmaf(s_sh[r], q_r[r], att);
        }
        att = wave32_sum(att);
        if (lane == 0) {
            o_out[static_cast<size_t>(n) * h_v * S + head * S + col] = att * rsqrtf(float(S));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            s_out[i] = s_sh[r];
        }
        asm volatile("" ::: "memory");
    }
}

__global__ void gdn_out_norm_sigmoid_tree_kernel(
    const float* __restrict__ o,   // [N][h_v*S]
    const float* __restrict__ z,   // [N][h_v*S]
    const float* __restrict__ gamma,
    float* __restrict__ y,         // [N][h_v*S]
    int S, int h_v, float eps) {
    const int head = blockIdx.x;
    const int node = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t off = (static_cast<size_t>(node) * h_v + head) * S;
    const float* oh = o + off;
    const float* zh = z + off;
    float* yh = y + off;
    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = oh[i * 32 + lane];
        acc = fmaf(v[i], v[i], acc);
    }
    acc = wave32_sum(acc);
    const float inv = rsqrtf(acc / float(S) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 32 + lane;
        yh[idx] = (v[i] * inv * gamma[idx]) * sigmoid_f(zh[idx]);
    }
}

// Fused tree verify prep: gdn_verify_prep_kernel adapted to the tree layout.
// Row blocks (one 8-row strip per block, one 128-channel row per wave) loop
// nodes in topological order — node n reads its parent's staged conv window
// written earlier in the same thread's loop (same-channel ownership + asm
// barriers, identical to gdn_conv_silu_tree_kernel). The conv sum keeps the
// plain v*w expression so the contraction is bit-identical to the unfused
// kernels; L2 normalization for q/k rows matches gdn_l2_norm_tree_kernel;
// h is written straight into the expanded [N][3*h_v*S] layout (replaces
// expand_qk_batch + the v-row memcpy2d). Blocks past row_blocks run the fused
// alpha/beta F32 GEMV (bit-identical to gdn_fused_ab_gate_batch_kernel) into
// the persisted per-layer gate/beta buffers and zero done_ctr for
// gdn_tree_step_norm_kernel.
__global__ void gdn_tree_verify_prep_kernel(
    const float* __restrict__ conv_base, // [C,3] committed window
    float* __restrict__ conv_stag,       // [N][C,3]
    const float* __restrict__ qkv,       // [N][C]
    const float* __restrict__ conv_w,    // [C,4]
    float* __restrict__ h_expanded,      // [N][3*h_v*S]
    const int32_t* __restrict__ parent,  // [N]
    const float* __restrict__ W_alpha,   // [h_v,H]
    const float* __restrict__ W_beta,    // [h_v,H]
    const float* __restrict__ x_ab,      // [N][H]
    const float* __restrict__ dt_bias,   // [h_v]
    const float* __restrict__ ssm_a,     // [h_v]
    float* __restrict__ gate_out,        // [N][h_v]
    float* __restrict__ beta_out,        // [N][h_v]
    unsigned* __restrict__ done_ctr,     // [h_v]
    int row_blocks,
    int N, int C, int h_k, int h_v, int H, float eps) {
    constexpr int S = 128;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (static_cast<int>(blockIdx.x) < row_blocks) {
        const int row = blockIdx.x * 8 + wave;
        if (row * S >= C) return;
        const int c0 = row * S;
        const bool normed = row < 2 * h_k;
        const int rep = h_v / h_k;
        const int nwr = (row < 2 * h_k) ? rep : 1;
        const int e_row = (row < h_k) ? row * rep
                        : (row < 2 * h_k) ? h_v + (row - h_k) * rep
                                          : 2 * h_v + (row - 2 * h_k);
        const size_t exp_pitch = static_cast<size_t>(3) * h_v * S;
        for (int n = 0; n < N; ++n) {
            asm volatile("" ::: "memory");
            const int par = parent[n];
            const float* hbase = (par < 0 ? conv_base
                                          : conv_stag + static_cast<size_t>(par) * C * 3);
            float hv[4];
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = c0 + i * 32 + lane;
                const float* hs = hbase + static_cast<size_t>(c) * 3;
                const float v0 = hs[0], v1 = hs[1], v2 = hs[2];
                const float* wc = conv_w + static_cast<size_t>(c) * 4;
                const float x = qkv[static_cast<size_t>(n) * C + c];
                const float sum = v0 * wc[0] + v1 * wc[1] + v2 * wc[2] + x * wc[3];
                hv[i] = silu_f(sum);
                float* hout = conv_stag + (static_cast<size_t>(n) * C + c) * 3;
                hout[0] = v1; hout[1] = v2; hout[2] = x;
                acc = fmaf(hv[i], hv[i], acc);
            }
            const float inv = normed ? rsqrtf(wave32_sum(acc) + eps) : 1.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = i * 32 + lane;
                const float out = hv[i] * inv;
                const size_t base = static_cast<size_t>(n) * exp_pitch +
                                    static_cast<size_t>(e_row) * S + d;
                #pragma unroll
                for (int j = 0; j < nwr; ++j) h_expanded[base + static_cast<size_t>(j) * S] = out;
            }
            asm volatile("" ::: "memory");
        }
        return;
    }

    // ---- gate/beta GEMV + step-kernel counter reset ----
    const int ab = static_cast<int>(blockIdx.x) - row_blocks;
    if (ab == 0 && tid < h_v) done_ctr[tid] = 0;
    const int t    = ab / h_v;
    const int head = ab % h_v;
    if (t >= N) return;
    __shared__ float s_a[8], s_b[8];
    const int H4 = H >> 2;
    const float4* wa4 = reinterpret_cast<const float4*>(W_alpha + static_cast<size_t>(head) * H);
    const float4* wb4 = reinterpret_cast<const float4*>(W_beta  + static_cast<size_t>(head) * H);
    const float4* x4  = reinterpret_cast<const float4*>(x_ab + static_cast<size_t>(t) * H);

    float aa = 0.0f, bb = 0.0f;
    for (int k = tid; k < H4; k += 256) {
        const float4 xv = x4[k];
        const float4 av = wa4[k];
        const float4 bv = wb4[k];
        aa = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, aa))));
        bb = fmaf(bv.x, xv.x, fmaf(bv.y, xv.y, fmaf(bv.z, xv.z, fmaf(bv.w, xv.w, bb))));
    }
    aa = wave32_sum(aa);
    bb = wave32_sum(bb);
    if (lane == 0) { s_a[wave] = aa; s_b[wave] = bb; }
    __syncthreads();
    if (wave == 0) {
        float ta = wave32_sum((lane < 8) ? s_a[lane] : 0.0f);
        float tb = wave32_sum((lane < 8) ? s_b[lane] : 0.0f);
        if (lane == 0) {
            beta_out[size_t(t) * h_v + head] = sigmoid_f(tb);
            const float val = ta + dt_bias[head];
            const float sp = (val > 20.0f) ? val : log1pf(expf(val));
            gate_out[size_t(t) * h_v + head] = sp * ssm_a[head];
        }
    }
}

// Fused tree GDN step + output RMSNorm + sigmoid(z) gate: the same
// node-looping staged-state scan as gdn_step_tree_kernel, followed by the
// threadfence+ticket handoff from gdn_verify_step_norm_kernel — the last
// block per v-head applies the gdn_out_norm_sigmoid_tree_kernel math to all
// N rows in place (bit-identical). done_ctr[head] must start at 0 (reset by
// gdn_tree_verify_prep_kernel).
__global__ void gdn_tree_step_norm_kernel(
    const float* __restrict__ state_base, // [S,h_v,S] committed
    float* __restrict__ state_stag,       // [N][S,h_v,S]
    const float* __restrict__ q,          // [N] stride q_str
    const float* __restrict__ k,          // [N] stride k_str
    const float* __restrict__ v,          // [N] stride v_str
    size_t q_str, size_t k_str, size_t v_str,
    int qk_heads,
    const float* __restrict__ gate,       // [N][h_v]
    const float* __restrict__ beta,       // [N][h_v]
    const float* __restrict__ z,          // [N][h_v*S]
    const float* __restrict__ gamma,      // [S]
    float* __restrict__ y_out,            // [N][h_v*S]
    unsigned* __restrict__ done_ctr,      // [h_v]
    const int32_t* __restrict__ parent,
    int h_k, int h_v, int N, float eps, __half* __restrict__ y_fp16) {
    constexpr int S = 128;
    const int head = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.y * 4 + wave;
    const int qh   = head % qk_heads;
    const size_t st_elems = static_cast<size_t>(S) * h_v * S;
    const size_t sl_off   = (static_cast<size_t>(head) * S + col) * S;
    for (int n = 0; n < N; ++n) {
        asm volatile("" ::: "memory");
        const int par = parent[n];
        const float* s_in  = (par < 0 ? state_base : state_stag + static_cast<size_t>(par) * st_elems) + sl_off;
        float*       s_out = state_stag + static_cast<size_t>(n) * st_elems + sl_off;
        const float* q_n   = q    + static_cast<size_t>(n) * q_str;
        const float* k_n   = k    + static_cast<size_t>(n) * k_str;
        const float* v_n   = v    + static_cast<size_t>(n) * v_str;
        const float* gt_n  = gate + static_cast<size_t>(n) * h_v;
        const float* bt_n  = beta + static_cast<size_t>(n) * h_v;
        float s_sh[4], k_r[4], q_r[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            s_sh[r] = s_in[i];
            k_r[r]  = k_n[qh * S + i];
            q_r[r]  = q_n[qh * S + i];
        }
        const float g_val = expf(gt_n[head]);
        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) kv = fmaf(s_sh[r], k_r[r], kv);
        kv = wave32_sum(kv);
        const float delta = (v_n[head * S + col] - g_val * kv) * bt_n[head];
        float att = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_sh[r] = fmaf(k_r[r], delta, g_val * s_sh[r]);
            att = fmaf(s_sh[r], q_r[r], att);
        }
        att = wave32_sum(att);
        if (lane == 0) {
            y_out[static_cast<size_t>(n) * h_v * S + head * S + col] = att * rsqrtf(float(S));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            s_out[i] = s_sh[r];
        }
        asm volatile("" ::: "memory");
    }

    // Handoff: release this block's writes, then the last block of this head
    // normalizes all N rows in place (same math as
    // gdn_out_norm_sigmoid_tree_kernel: 4 elems/lane + wave32_sum).
    __threadfence();
    __syncthreads();
    __shared__ unsigned s_last;
    if (threadIdx.x == 0) s_last = (atomicAdd(done_ctr + head, 1u) == gridDim.y - 1) ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int n = wave; n < N; n += 4) {
        const size_t off = (static_cast<size_t>(n) * h_v + head) * S;
        float* oh = y_out + off;
        const float* zh = z + off;
        float vv[4];
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vv[i] = oh[i * 32 + lane];
            acc = fmaf(vv[i], vv[i], acc);
        }
        const float inv = rsqrtf(wave32_sum(acc) / float(S) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            const float out = (vv[i] * inv * gamma[idx]) * sigmoid_f(zh[idx]);
            if (y_fp16) y_fp16[off + idx] = __float2half(out);
            else oh[idx] = out;
        }
    }
}

// ---- QSA (Qwen Sparse Attention) ----
__device__ __forceinline__ void rms_norm_and_neox_rope_row(
    const float* in_row,
    const float* gamma,
    __half* out_fp16,
    int head_dim,
    int n_rot,
    int pos,
    float freq_base,
    float eps,
    int lane) {
    // head_dim = 256 -> 8 elems per lane in Wave32
    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        vals[i] = (c < head_dim) ? in_row[c] : 0.0f;
        sq = fmaf(vals[i], vals[i], sq);
    }
    sq = wave32_sum(sq);
    const float inv = rsqrtf(sq / float(head_dim) + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < head_dim) vals[i] = vals[i] * inv * gamma[c];
    }

    // NEOX partial RoPE on first n_rot=64 dims:
    // lane (0..31) holds vals[0] = dim[lane] and vals[1] = dim[32 + lane]!
    const int half = n_rot >> 1; // 32
    if (lane < half) {
        const float inv_freq = powf(freq_base, -2.0f * float(lane) / float(n_rot));
        const float ang = float(pos) * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = vals[0];
        const float x1 = vals[1];
        vals[0] = x0 * c - x1 * s;
        vals[1] = x0 * s + x1 * c;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < head_dim) out_fp16[c] = __float2half(vals[i]);
    }
}

__global__ void qsa_q_norm_rope_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm,
    __half* __restrict__ q_out_fp16,
    int head_dim,
    int n_rot,
    const int32_t* __restrict__ pos_ptr,
    float freq_base,
    float eps) {
    const int pos = *pos_ptr;
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const float* in_row = q_full + static_cast<size_t>(h) * (2 * head_dim);
    __half* out_row = q_out_fp16 + static_cast<size_t>(h) * head_dim;
    rms_norm_and_neox_rope_row(in_row, q_norm, out_row, head_dim, n_rot, pos, freq_base, eps, lane);
}

__global__ void qsa_k_norm_rope_append_kernel(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int head_dim,
    int n_rot,
    const int32_t* __restrict__ pos_ptr,
    int max_seq,
    float freq_base,
    float eps) {
    const int pos = *pos_ptr;
    const int kvh = blockIdx.x;
    const int lane = threadIdx.x;
    const float* k_in = k_raw + static_cast<size_t>(kvh) * head_dim;
    const float* v_in = v_raw + static_cast<size_t>(kvh) * head_dim;
    __half* k_dst = k_cache + (static_cast<size_t>(kvh) * max_seq + pos) * head_dim;
    __half* v_dst = v_cache + (static_cast<size_t>(kvh) * max_seq + pos) * head_dim;

    rms_norm_and_neox_rope_row(k_in, k_norm, k_dst, head_dim, n_rot, pos, freq_base, eps, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < head_dim) v_dst[c] = __float2half(v_in[c]);
    }
}

__global__ void qsa_k_norm_rope_append_slot_kernel(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_scratch,
    __half* __restrict__ v_scratch,
    int head_dim,
    int n_rot,
    const int32_t* __restrict__ rope_pos_ptr,
    const int32_t* __restrict__ scratch_pos_ptr,
    int scratch_slots,
    float freq_base,
    float eps) {
    const int rope_pos = *rope_pos_ptr;
    const int slot = *scratch_pos_ptr;
    if (slot < 0 || slot >= scratch_slots) return;
    const int kvh = blockIdx.x;
    const int lane = threadIdx.x;
    const float* k_in = k_raw + static_cast<size_t>(kvh) * head_dim;
    const float* v_in = v_raw + static_cast<size_t>(kvh) * head_dim;
    __half* k_dst = k_scratch + (static_cast<size_t>(kvh) * scratch_slots + slot) * head_dim;
    __half* v_dst = v_scratch + (static_cast<size_t>(kvh) * scratch_slots + slot) * head_dim;

    rms_norm_and_neox_rope_row(k_in, k_norm, k_dst, head_dim, n_rot, rope_pos, freq_base, eps, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < head_dim) v_dst[c] = __float2half(v_in[c]);
    }
}

__global__ void qsa_kv_commit_rows_kernel(
    const __half* __restrict__ k_scratch,
    const __half* __restrict__ v_scratch,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int scratch_pos,
    int committed_pos,
    int head_dim,
    int scratch_slots,
    int max_seq) {
    const int kvh = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int spos = scratch_pos + row;
    const int dpos = committed_pos + row;
    if (spos < 0 || spos >= scratch_slots || dpos < 0 || dpos >= max_seq) return;
    const size_t src = (static_cast<size_t>(kvh) * scratch_slots + spos) * head_dim;
    const size_t dst = (static_cast<size_t>(kvh) * max_seq + dpos) * head_dim;
    for (int c = lane; c < head_dim; c += 32) {
        k_cache[dst + c] = k_scratch[src + c];
        v_cache[dst + c] = v_scratch[src + c];
    }
}

// GQA-Fused FlashDecoding + sigmoid(q_gate) on R9700
// Grid: (n_kv), Block: gqa_ratio * 32 threads (384 threads for 24/2)
// 32-Split 8-KV-Tiled FlashDecoding on R9700: Grid (n_kv, 32) = 64 blocks (100% CU saturation!)
__global__ void qsa_decode_splitk_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_o, // [kQsaDecodeSplits, n_head, head_dim]
    float* __restrict__ part_m, // [kQsaDecodeSplits, n_head]
    float* __restrict__ part_l, // [kQsaDecodeSplits, n_head]
    int n_head,
    int n_kv,
    int head_dim,
    const int32_t* __restrict__ pos_ptr,
    int max_seq,
    float scale) {
    constexpr int kTileKV = 8;
    const int seq_len = (*pos_ptr) + 1;
    const int kvh     = blockIdx.x;
    const int split   = blockIdx.y;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gqa     = n_head / n_kv;
    const int qh      = kvh * gqa + wave;

    const int chunk = (seq_len + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int t_beg = split * chunk;
    const int t_end = min(seq_len, t_beg + chunk);

    const size_t ml_idx = static_cast<size_t>(split) * n_head + qh;
    float* po_ptr = part_o + ml_idx * head_dim + lane * 8;

    if (t_beg >= t_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];

    const __half* q_ptr  = q_fp16 + static_cast<size_t>(qh) * head_dim;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * head_dim;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * head_dim;

    float q_reg[8], o_reg[8];
    const int vec_off = lane * 8;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __half2float(q_h[i]) * scale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x;

    for (int s0 = t_beg; s0 < t_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, t_end - s0);
        for (int idx = tid; idx < n_kv_tile * 64; idx += blockDim.x) {
            const int is_v  = idx & 1;
            const int v_idx = idx >> 1;
            const int ti    = v_idx >> 5;
            const int c     = v_idx & 31;
            if (is_v == 0) {
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(s0 + ti) * head_dim) + c);
            } else {
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(s0 + ti) * head_dim) + c);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);

            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) po_ptr[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}


// FP16 KV sparse FlashDecoding. The logical position stream follows the exact
// same tile-list order as the INT8 sparse kernel; only the K/V element type and
// dot implementation differ. Dense FP16 decode remains on the separate kernel
// above, bit-for-bit unchanged.
template<bool DynamicTiles>
__global__ void qsa_decode_splitk_fp16_sparse_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head, int n_kv, int head_dim, const int32_t* __restrict__ pos_ptr,
    int max_seq, float scale, const int32_t* __restrict__ tile_ids, int active) {
    constexpr int kTileKV = 8;
    const int seq_len = (*pos_ptr) + 1;
    const int kvh     = blockIdx.x;
    const int split   = blockIdx.y;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gqa     = n_head / n_kv;
    const int qh      = kvh * gqa + wave;

    if constexpr (DynamicTiles) active = min((seq_len + 31) / 32, 40 + active);
    const int length = active * 32;
    const int chunk = (length + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int s_beg = split * chunk;
    const int s_end = min(length, s_beg + chunk);

    const size_t ml_idx = static_cast<size_t>(split) * n_head + qh;
    float* po_ptr = part_o + ml_idx * head_dim + lane * 8;
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];
    const __half* q_ptr  = q_fp16 + static_cast<size_t>(qh) * head_dim;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * head_dim;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * head_dim;

    float q_reg[8], o_reg[8];
    const int vec_off = lane * 8;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __half2float(q_h[i]) * scale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x;
    for (int s0 = s_beg; s0 < s_end;) {
        const int pos0 = tile_ids[s0 >> 5] * 32 + (s0 & 31);
        int step = min(kTileKV, s_end - s0);
        step = min(step, 32 - (s0 & 31));
        s0 += step;
        const int n_kv_tile = min(step, seq_len - pos0);
        if (n_kv_tile <= 0) continue;
        for (int idx = tid; idx < n_kv_tile * 64; idx += int(blockDim.x)) {
            const int is_v  = idx & 1;
            const int v_idx = idx >> 1;
            const int ti    = v_idx >> 5;
            const int c     = v_idx & 31;
            const size_t pos = static_cast<size_t>(pos0 + ti);
            if (is_v == 0) {
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + pos * head_dim) + c);
            } else {
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + pos * head_dim) + c);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) po_ptr[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

__global__ void qsa_decode_splitk_merge_gated_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ q_full,
    float* __restrict__ out_f32,
    int n_head,
    int head_dim) {
    const int qh   = blockIdx.x;
    const int lane = threadIdx.x; // 0..31, 8 elems/lane = 256
    const int vec_off = lane * 8;

    float m_max = -1e30f;
    for (int s = 0; s < kQsaDecodeSplits; ++s) {
        const float ms = part_m[static_cast<size_t>(s) * n_head + qh];
        if (ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < kQsaDecodeSplits; ++s) {
        const size_t idx = static_cast<size_t>(s) * n_head + qh;
        const float ls = part_l[idx];
        if (ls <= 0.0f) continue;
        const float w = expf(part_m[idx] - m_max);
        l_tot += ls * w;
        const float* po = part_o + idx * head_dim + vec_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[i] = fmaf(w, po[i], o_acc[i]);
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float* gate_ptr = q_full + static_cast<size_t>(qh) * (2 * head_dim) + head_dim + vec_off;
    float* out_ptr = out_f32 + static_cast<size_t>(qh) * head_dim + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_ptr[i] = (o_acc[i] * inv_l) * sigmoid_f(gate_ptr[i]);
    }
}

// ---- MoE Router Top-10 (512 experts, 1 Wave32) ----
__global__ void router_top10_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_expert, int k, int32_t* __restrict__ mirror) {
    const int lane = threadIdx.x; // 0..31
    float vals[16];
    float mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = lane + i * 32;
        vals[i] = (idx < n_expert) ? logits[idx] : -1e30f;
        mx = fmaxf(mx, vals[i]);
    }
    mx = wave32_max(mx);

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = lane + i * 32;
        vals[i] = (idx < n_expert) ? expf(vals[i] - mx) : 0.0f;
        sum += vals[i];
    }
    sum = wave32_sum(sum);
    const float inv_sum = 1.0f / sum;
    #pragma unroll
    for (int i = 0; i < 16; ++i) vals[i] *= inv_sum;

    uint32_t picked = 0;
    float sel_w = 0.0f;
    float sel_sum = 0.0f;

    for (int rank = 0; rank < k; ++rank) {
        float best = -1e30f;
        int best_e = 1 << 20;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (((picked >> i) & 1u) == 0 && vals[i] > best) {
                best = vals[i];
                best_e = lane + i * 32;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(best, mask, 32);
            int oe   = __shfl_xor(best_e, mask, 32);
            if (ov > best || (ov == best && oe < best_e)) {
                best = ov;
                best_e = oe;
            }
        }
        if ((best_e & 31) == lane) {
            picked |= (1u << (best_e >> 5));
            ids[rank] = best_e;
            if (mirror) mirror[rank] = best_e;
            sel_sum += best;
        }
        if (rank == lane) sel_w = best;
    }

    sel_sum = fmaxf(wave32_sum(sel_sum), 6.103515625e-5f);
    if (lane < k) weights[lane] = sel_w / sel_sum;
}


// Fused multi-row router score + top-K pick for the production 512x2560 F32 router.
// Structural design adapted from TensorFold R9700 patches
// (https://github.com/jayleaton/qwen4-35b-a3b-tensorfold, R9700 HIP patches
// 0005/0006/0007 by Jay Leaton on top of https://github.com/ashhart/TensorFold
// commit c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0, adding
// zig/kernels/hip/exl3/router16.hpp and router_select.hpp; Apache-2.0). The
// arithmetic here is rewritten for uka's F32 activations and reproduces
// gemv_f32_router_kernel followed by
// router_top10_batch_kernel bit for bit, including reduction grouping and ties.
template <int Rows>
__global__ void router16_fused_kernel(const float* __restrict__ W,
                                      const float* __restrict__ x,
                                      float* __restrict__ logits,
                                      int32_t* __restrict__ ids_all,
                                      float* __restrict__ weights_all,
                                      unsigned* __restrict__ done_ctr,
                                      int k) {
    constexpr int input_vectors = 2560 / 4;
    constexpr int n_expert = 512;
    __shared__ float sums[Rows][4];
    __shared__ unsigned is_last;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const float4* weights = reinterpret_cast<const float4*>(W) + row * input_vectors;
    const float4* input = reinterpret_cast<const float4*>(x);

    float lo[Rows], hi[Rows];
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        lo[t] = 0.0f;
        hi[t] = 0.0f;
    }

    #pragma unroll
    for (int k0 = tid; k0 < input_vectors; k0 += 256) {
        const float4 wv = weights[k0];
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const float4 xv = input[t * input_vectors + k0];
            lo[t] = fmaf(wv.x, xv.x, lo[t]);
            lo[t] = fmaf(wv.y, xv.y, lo[t]);
            lo[t] = fmaf(wv.z, xv.z, lo[t]);
            lo[t] = fmaf(wv.w, xv.w, lo[t]);
        }
    }
    #pragma unroll
    for (int k0 = tid + 128; k0 < input_vectors; k0 += 256) {
        const float4 wv = weights[k0];
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const float4 xv = input[t * input_vectors + k0];
            hi[t] = fmaf(wv.x, xv.x, hi[t]);
            hi[t] = fmaf(wv.y, xv.y, hi[t]);
            hi[t] = fmaf(wv.z, xv.z, hi[t]);
            hi[t] = fmaf(wv.w, xv.w, hi[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        lo[t] = wave32_sum(lo[t]);
        hi[t] = wave32_sum(hi[t]);
        if (lane == 0) sums[t][wave] = lo[t] + hi[t];
    }
    __syncthreads();
    if (tid < Rows) {
        logits[size_t(tid) * n_expert + row] =
            (sums[tid][0] + sums[tid][2]) + (sums[tid][1] + sums[tid][3]);
    }

    // Ticket handoff adapted from TensorFold's last-block fused pick. Every
    // block releases its logits before incrementing; the final block self-clears
    // the counter so replayed HIP Graphs need no host-side reset.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned prev = atomicAdd(done_ctr, 1u);
        is_last = (prev == gridDim.x - 1) ? 1u : 0u;
        if (is_last) *done_ctr = 0u;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    for (int t = wave; t < Rows; t += 4) {
        const float* row_logits = logits + size_t(t) * n_expert;
        int32_t* ids = ids_all + size_t(t) * k;
        float* out_w = weights_all + size_t(t) * k;
        float vals[16];
        float mx = -1e30f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = lane + i * 32;
            vals[i] = row_logits[idx];
            mx = fmaxf(mx, vals[i]);
        }
        mx = wave32_max(mx);

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = expf(vals[i] - mx);
            sum += vals[i];
        }
        const float inv_sum = 1.0f / wave32_sum(sum);
        #pragma unroll
        for (int i = 0; i < 16; ++i) vals[i] *= inv_sum;

        uint32_t picked = 0;
        float sel_w = 0.0f;
        float sel_sum = 0.0f;
        for (int rank = 0; rank < k; ++rank) {
            float best = -1e30f;
            int best_e = 1 << 20;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (((picked >> i) & 1u) == 0 && vals[i] > best) {
                    best = vals[i];
                    best_e = lane + i * 32;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor(best, mask, 32);
                const int oe = __shfl_xor(best_e, mask, 32);
                if (ov > best || (ov == best && oe < best_e)) {
                    best = ov;
                    best_e = oe;
                }
            }
            if ((best_e & 31) == lane) {
                picked |= (1u << (best_e >> 5));
                ids[rank] = best_e;
                sel_sum += best;
            }
            if (rank == lane) sel_w = best;
        }
        sel_sum = fmaxf(wave32_sum(sel_sum), 6.103515625e-5f);
        if (lane < k) out_w[lane] = sel_w / sel_sum;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu_f(g[i]) * u[i];
}

// Same math as swiglu_kernel plus a fp16 copy — lets the caller skip a
// separate f32_to_fp16 launch; bitwise identical outputs.
__global__ void swiglu_fp16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                   float* __restrict__ out, __half* __restrict__ out16, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = silu_f(g[i]) * u[i];
        out[i] = v;
        out16[i] = __float2half(v);
    }
}

__global__ void shared_gate_scale_kernel(const float* __restrict__ x, const float* __restrict__ wg, float* __restrict__ sh, int H) {
    __shared__ float s_part[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) dot = fmaf(x[i], wg[i], dot);
    dot = wave32_sum(dot);
    if (lane == 0) s_part[wave] = dot;
    __syncthreads();
    float total = (lane < 8) ? s_part[lane] : 0.0f;
    total = wave32_sum(total);
    const float sc = sigmoid_f(total);
    for (int i = tid; i < H; i += 256) sh[i] *= sc;
}

__global__ void f32_to_fp16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Generic Fused Hot-MoE on R9700 (by-value HotExpertsArgs in kernarg/SGPRs, zero LDS for max wave occupancy!)
constexpr int kMoEWaves = 4;

template <TensorType GateT, TensorType UpT>
__global__ void hot_moe_stage1_kernel(
    HotExpertsArgs args,
    const __half* __restrict__ x_fp16,
    float* __restrict__ inter,
    int H,
    int FFN,
    int k_hot) {
    const int row = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.y;
    if (row >= FFN || e >= k_hot) return;

    const int nb = H >> 8;
    auto lx  = [x_fp16](int i) { return __half2float(x_fp16[i]); };
    auto lx4 = [x_fp16](int i) { return load_x4_fp16_op(x_fp16, i); };
    float g = 0.0f, u = 0.0f;
    if constexpr (GateT == TensorType::Q4_K) {
        g = dot_q4_k_vec_w32(static_cast<const BlockQ4_K*>(args.gate[e]) + static_cast<size_t>(row) * nb, lx4, nb, lane);
    } else if constexpr (GateT == TensorType::Q5_K) {
        g = dot_q5_k_w32(static_cast<const BlockQ5_K*>(args.gate[e]) + static_cast<size_t>(row) * nb, lx, nb, lane);
    } else if constexpr (GateT == TensorType::IQ4_XS) {
        g = dot_iq4_xs_w32(static_cast<const BlockIQ4_XS*>(args.gate[e]) + static_cast<size_t>(row) * nb, lx, nb, lane);
    } else {
        const uint8_t* q6 = static_cast<const uint8_t*>(args.gate[e]) + static_cast<size_t>(row) * nb * kQ6KBlockBytes;
        g = wave32_sum(dot_q6_k_lane(q6, lx, nb, lane));
    }
    if constexpr (UpT == TensorType::Q4_K) {
        u = dot_q4_k_vec_w32(static_cast<const BlockQ4_K*>(args.up[e]) + static_cast<size_t>(row) * nb, lx4, nb, lane);
    } else if constexpr (UpT == TensorType::Q5_K) {
        u = dot_q5_k_w32(static_cast<const BlockQ5_K*>(args.up[e]) + static_cast<size_t>(row) * nb, lx, nb, lane);
    } else if constexpr (UpT == TensorType::IQ4_XS) {
        u = dot_iq4_xs_w32(static_cast<const BlockIQ4_XS*>(args.up[e]) + static_cast<size_t>(row) * nb, lx, nb, lane);
    } else {
        const uint8_t* q6 = static_cast<const uint8_t*>(args.up[e]) + static_cast<size_t>(row) * nb * kQ6KBlockBytes;
        u = wave32_sum(dot_q6_k_lane(q6, lx, nb, lane));
    }
    if (lane == 0) inter[static_cast<size_t>(e) * FFN + row] = silu_f(g) * u;
}

template <TensorType DownT>
__global__ void hot_moe_stage2_kernel(
    HotExpertsArgs args,
    const float* __restrict__ inter,
    __half* __restrict__ out_fp16,
    int H,
    int FFN,
    int k_hot) {
    const int row = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= H) return;

    float total = 0.0f;
    for (int e = 0; e < k_hot; ++e) {
        const float* inp = inter + static_cast<size_t>(e) * FFN;
        auto lx  = [inp](int i) { return inp[i]; };
        auto lx4 = [inp](int i) { return load_x4_f32_op(inp, i); };
        float d = 0.0f;
        if constexpr (DownT == TensorType::Q5_1) {
            const int nb = FFN >> 5;
            d = dot_q5_1_vec_w32(static_cast<const BlockQ5_1*>(args.down[e]) + static_cast<size_t>(row) * nb, lx4, nb, lane);
        } else if constexpr (DownT == TensorType::Q8_0) {
            const int nb = FFN >> 5;
            d = dot_q8_0_vec_w32(static_cast<const BlockQ8_0*>(args.down[e]) + static_cast<size_t>(row) * nb, lx4, nb, lane);
        } else if constexpr (DownT == TensorType::Q4_K) {
            const int nb = FFN >> 8;
            d = dot_q4_k_vec_w32(static_cast<const BlockQ4_K*>(args.down[e]) + static_cast<size_t>(row) * nb, lx4, nb, lane);
        } else if constexpr (DownT == TensorType::Q5_K) {
            const int nb = FFN >> 8;
            d = dot_q5_k_w32(static_cast<const BlockQ5_K*>(args.down[e]) + static_cast<size_t>(row) * nb, lx, nb, lane);
        } else {
            const int nb = FFN >> 8;
            const uint8_t* q6 = static_cast<const uint8_t*>(args.down[e]) + static_cast<size_t>(row) * nb * kQ6KBlockBytes;
            d = wave32_sum(dot_q6_k_lane(q6, lx, nb, lane));
        }
        total = fmaf(args.w[e], d, total);
    }
    if (lane == 0) out_fp16[row] = __float2half(total);
}

// Generic Cold-MoE on 8060S UMA (by-value ColdExpertsArgs, zero LDS for max wave occupancy!)
template <TensorType GateT, TensorType UpT>
__global__ void cold_moe_generic_stage1_kernel(
    const void* __restrict__ W_gate,
    const void* __restrict__ W_up,
    const __half* __restrict__ x_fp16,
    ColdExpertsArgs args,
    float* __restrict__ inter,
    int H,
    int FFN,
    int k_cold) {
    const int row = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.y;
    if (row >= FFN || e >= k_cold) return;

    const int eid = args.ids[e];
    const int nb = H >> 8;
    const size_t row_off = (static_cast<size_t>(eid) * FFN + row) * nb;
    auto lx  = [x_fp16](int i) { return __half2float(x_fp16[i]); };
    auto lx4 = [x_fp16](int i) { return load_x4_fp16_op(x_fp16, i); };
    float g = 0.0f, u = 0.0f;
    if constexpr (GateT == TensorType::Q4_K) {
        g = dot_q4_k_vec_w32(static_cast<const BlockQ4_K*>(W_gate) + row_off, lx4, nb, lane);
    } else if constexpr (GateT == TensorType::Q5_K) {
        g = dot_q5_k_w32(static_cast<const BlockQ5_K*>(W_gate) + row_off, lx, nb, lane);
    } else if constexpr (GateT == TensorType::IQ4_XS) {
        g = dot_iq4_xs_w32(static_cast<const BlockIQ4_XS*>(W_gate) + row_off, lx, nb, lane);
    } else {
        g = wave32_sum(dot_q6_k_lane(static_cast<const uint8_t*>(W_gate) + row_off * kQ6KBlockBytes, lx, nb, lane));
    }
    if constexpr (UpT == TensorType::Q4_K) {
        u = dot_q4_k_vec_w32(static_cast<const BlockQ4_K*>(W_up) + row_off, lx4, nb, lane);
    } else if constexpr (UpT == TensorType::Q5_K) {
        u = dot_q5_k_w32(static_cast<const BlockQ5_K*>(W_up) + row_off, lx, nb, lane);
    } else if constexpr (UpT == TensorType::IQ4_XS) {
        u = dot_iq4_xs_w32(static_cast<const BlockIQ4_XS*>(W_up) + row_off, lx, nb, lane);
    } else {
        u = wave32_sum(dot_q6_k_lane(static_cast<const uint8_t*>(W_up) + row_off * kQ6KBlockBytes, lx, nb, lane));
    }
    if (lane == 0) inter[static_cast<size_t>(e) * FFN + row] = silu_f(g) * u;
}

template <TensorType DownT>
__global__ void cold_moe_generic_stage2_kernel(
    const void* __restrict__ W_down,
    const float* __restrict__ inter,
    ColdExpertsArgs args,
    __half* __restrict__ out_fp16,
    int H,
    int FFN,
    int k_cold) {
    const int row = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= H) return;

    float total = 0.0f;
    for (int e = 0; e < k_cold; ++e) {
        const int eid = args.ids[e];
        const float* inp = inter + static_cast<size_t>(e) * FFN;
        auto lx  = [inp](int i) { return inp[i]; };
        auto lx4 = [inp](int i) { return load_x4_f32_op(inp, i); };
        float d = 0.0f;
        if constexpr (DownT == TensorType::Q5_1) {
            const int nb = FFN >> 5;
            d = dot_q5_1_vec_w32(static_cast<const BlockQ5_1*>(W_down) + (static_cast<size_t>(eid) * H + row) * nb, lx4, nb, lane);
        } else if constexpr (DownT == TensorType::Q8_0) {
            const int nb = FFN >> 5;
            d = dot_q8_0_vec_w32(static_cast<const BlockQ8_0*>(W_down) + (static_cast<size_t>(eid) * H + row) * nb, lx4, nb, lane);
        } else if constexpr (DownT == TensorType::Q4_K) {
            const int nb = FFN >> 8;
            d = dot_q4_k_vec_w32(static_cast<const BlockQ4_K*>(W_down) + (static_cast<size_t>(eid) * H + row) * nb, lx4, nb, lane);
        } else if constexpr (DownT == TensorType::Q5_K) {
            const int nb = FFN >> 8;
            d = dot_q5_k_w32(static_cast<const BlockQ5_K*>(W_down) + (static_cast<size_t>(eid) * H + row) * nb, lx, nb, lane);
        } else {
            const int nb = FFN >> 8;
            const uint8_t* q6 = static_cast<const uint8_t*>(W_down) + (static_cast<size_t>(eid) * H + row) * nb * kQ6KBlockBytes;
            d = wave32_sum(dot_q6_k_lane(q6, lx, nb, lane));
        }
        total = fmaf(args.w[e], d, total);
    }
    if (lane == 0) out_fp16[row] = __float2half(total);
}

// ---- Fused kernels to eliminate inter-kernel barrier / wave-drain tail latency ----

// 1. Fused Q8_0 Pair GEMV (e.g. attn_qkv + attn_gate in 1 launch)
__global__ void gemv_q8_0_pair_kernel(
    const BlockQ8_0* __restrict__ W0, float* __restrict__ y0, int N0,
    const BlockQ8_0* __restrict__ W1, float* __restrict__ y1, int N1,
    const float* __restrict__ x, int K) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    auto lx4 = [x](int i) { return load_x4_f32_op(x, i); };
    if (row < N0) {
        float s = dot_q8_0_vec_w32(W0 + static_cast<size_t>(row) * nb, lx4, nb, lane);
        if (lane == 0) y0[row] = s;
    } else {
        const int r1 = row - N0;
        if (r1 < N1) {
            float s = dot_q8_0_vec_w32(W1 + static_cast<size_t>(r1) * nb, lx4, nb, lane);
            if (lane == 0) y1[r1] = s;
        }
    }
}

// 3. Fused GDN alpha + beta + softplus*a + sigmoid (1 launch instead of 3!)
// Grid: (n_v_heads), Block: 256 threads (8 waves per head)
// Batched variant for EXL3 verify: blockIdx.y selects the token row; each
// (head, t) dot product accumulates in the same order as the single-token
// kernel, so results are bit-identical.
__global__ void gdn_fused_ab_gate_batch_kernel(
    const float* __restrict__ W_alpha,
    const float* __restrict__ W_beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ x,
    float* __restrict__ beta_out,
    float* __restrict__ gate_out,
    int H, int n_v_heads) {
    __shared__ float s_a[8], s_b[8];
    const int head = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;
    const float4* wa4 = reinterpret_cast<const float4*>(W_alpha + static_cast<size_t>(head) * H);
    const float4* wb4 = reinterpret_cast<const float4*>(W_beta  + static_cast<size_t>(head) * H);
    const float4* x4  = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * H);

    float aa = 0.0f, bb = 0.0f;
    for (int k = tid; k < H4; k += 256) {
        const float4 xv = x4[k];
        const float4 av = wa4[k];
        const float4 bv = wb4[k];
        aa = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, aa))));
        bb = fmaf(bv.x, xv.x, fmaf(bv.y, xv.y, fmaf(bv.z, xv.z, fmaf(bv.w, xv.w, bb))));
    }
    aa = wave32_sum(aa);
    bb = wave32_sum(bb);
    if (lane == 0) { s_a[wave] = aa; s_b[wave] = bb; }
    __syncthreads();
    if (wave == 0) {
        float ta = wave32_sum((lane < 8) ? s_a[lane] : 0.0f);
        float tb = wave32_sum((lane < 8) ? s_b[lane] : 0.0f);
        if (lane == 0) {
            beta_out[size_t(t) * n_v_heads + head] = sigmoid_f(tb);
            const float val = ta + dt_bias[head];
            const float sp = (val > 20.0f) ? val : log1pf(expf(val));
            gate_out[size_t(t) * n_v_heads + head] = sp * ssm_a[head];
        }
    }
}

__global__ void gdn_fused_ab_gate_kernel(
    const float* __restrict__ W_alpha,
    const float* __restrict__ W_beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ x,
    float* __restrict__ beta_out,
    float* __restrict__ gate_out,
    int H) {
    __shared__ float s_a[8], s_b[8];
    const int head = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;
    const float4* wa4 = reinterpret_cast<const float4*>(W_alpha + static_cast<size_t>(head) * H);
    const float4* wb4 = reinterpret_cast<const float4*>(W_beta  + static_cast<size_t>(head) * H);
    const float4* x4  = reinterpret_cast<const float4*>(x);

    float aa = 0.0f, bb = 0.0f;
    for (int k = tid; k < H4; k += 256) {
        const float4 xv = x4[k];
        const float4 av = wa4[k];
        const float4 bv = wb4[k];
        aa = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, aa))));
        bb = fmaf(bv.x, xv.x, fmaf(bv.y, xv.y, fmaf(bv.z, xv.z, fmaf(bv.w, xv.w, bb))));
    }
    aa = wave32_sum(aa);
    bb = wave32_sum(bb);
    if (lane == 0) { s_a[wave] = aa; s_b[wave] = bb; }
    __syncthreads();
    if (wave == 0) {
        float ta = wave32_sum((lane < 8) ? s_a[lane] : 0.0f);
        float tb = wave32_sum((lane < 8) ? s_b[lane] : 0.0f);
        if (lane == 0) {
            beta_out[head] = sigmoid_f(tb);
            const float val = ta + dt_bias[head];
            const float sp = (val > 20.0f) ? val : log1pf(expf(val));
            gate_out[head] = sp * ssm_a[head];
        }
    }
}

// 4. Fused MoE combine + Hyper-Connection residual write (1 launch instead of 2!)
__global__ void moe_combine_and_gr_write_kernel(
    const float* __restrict__ sh,
    const __half* __restrict__ hot,
    const __half* __restrict__ cold,
    int has_hot,
    int has_cold,
    const float* __restrict__ inject,
    float* __restrict__ R,
    int H,
    int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    float v = sh[d];
    if (has_hot)  v += __half2float(hot[d]);
    if (has_cold) v += __half2float(cold[d]);
    const float inv_hc = 1.0f / float(hc);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            const float w = 2.0f * sigmoid_f(inject[c] * inv_hc);
            R[static_cast<size_t>(c) * H + d] = fmaf(v, w, R[static_cast<size_t>(c) * H + d]);
        }
    }
}

// 5. Fused HC down (Q8_0, N=320, K=10240) + scale(1/hc) + SiLU in 1 launch (8 waves/row Split-K)
__global__ void hc_down_silu_q8_0_kernel(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ xn,
    float* __restrict__ lo_out,
    int hc_lr,
    int hc_dim,
    float inv_hc) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= hc_lr) return;

    const int nb = hc_dim >> 5;
    const BlockQ8_0* row_ptr = W + static_cast<size_t>(row) * nb;
    const int sub = lane >> 2;
    const int q8  = (lane & 3) << 3;
    float acc = 0.0f;
    for (int b = wave * 8 + sub; b < nb; b += 64) {
        const BlockQ8_0& blk = row_ptr[b];
        const float d = fp16_bits_to_f32(blk.d);
        const uint2 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint2*>(blk.qs + q8));
        const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
        const int base_k = b << 5;
        const float4 x0 = load_x4_f32_op(xn, base_k + q8);
        const float4 x1 = load_x4_f32_op(xn, base_k + q8 + 4);
        float s = 0.0f;
        s = fmaf(float(qp[0]), x0.x, s);
        s = fmaf(float(qp[1]), x0.y, s);
        s = fmaf(float(qp[2]), x0.z, s);
        s = fmaf(float(qp[3]), x0.w, s);
        s = fmaf(float(qp[4]), x1.x, s);
        s = fmaf(float(qp[5]), x1.y, s);
        s = fmaf(float(qp[6]), x1.z, s);
        s = fmaf(float(qp[7]), x1.w, s);
        acc = fmaf(d, s, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
        if (lane == 0) lo_out[row] = silu_f(v * inv_hc);
    }
}

// 6. Fused HC up (Q8_0, K=320=10 blocks) + sigmoid + pre-gated sum -> ZERO d_gate_hc VRAM traffic!
// 1 Wave32 per output channel d in [0..H-1], computes all 4 HC streams c=0..3 in registers!
__global__ void hc_up_pre_gated_q8_0_kernel(
    const BlockQ8_0* __restrict__ W_up,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    int H,
    int hc,
    int hc_lr) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d       = blockIdx.x * kWaves + wave_id;
    if (d >= H) return;

    const int nb = hc_lr >> 5; // 10 blocks for hc_lr = 320
    auto lx4 = [lo](int i) { return load_x4_f32_op(lo, i); };

    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            const size_t row = static_cast<size_t>(c) * H + d;
            float g = dot_q8_0_vec_w32(W_up + row * nb, lx4, nb, lane);
            if (lane == 0) {
                sum = fmaf(xn[row], sigmoid_f(g), sum);
            }
        }
    }
    if (lane == 0) mixed_out[d] = sum / float(hc);
}

// 7. Fused QSA Q+K+V Q8_0 triple GEMV (1 launch instead of 3!)
__global__ void gemv_q8_0_triple_kernel(
    const BlockQ8_0* __restrict__ W0, float* __restrict__ y0, int N0,
    const BlockQ8_0* __restrict__ W1, float* __restrict__ y1, int N1,
    const BlockQ8_0* __restrict__ W2, float* __restrict__ y2, int N2,
    const float* __restrict__ x, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 5;
    auto lx4 = [x](int i) { return load_x4_f32_op(x, i); };
    if (row < N0) {
        float s = dot_q8_0_vec_w32(W0 + static_cast<size_t>(row) * nb, lx4, nb, lane);
        if (lane == 0) y0[row] = s;
    } else if (row < N0 + N1) {
        const int r1 = row - N0;
        float s = dot_q8_0_vec_w32(W1 + static_cast<size_t>(r1) * nb, lx4, nb, lane);
        if (lane == 0) y1[r1] = s;
    } else {
        const int r2 = row - N0 - N1;
        if (r2 < N2) {
            float s = dot_q8_0_vec_w32(W2 + static_cast<size_t>(r2) * nb, lx4, nb, lane);
            if (lane == 0) y2[r2] = s;
        }
    }
}

// Fast single-block GPU argmax over vocab logits (256 threads).
// Optional GPU-resident token histogram applies the repeat penalty in exactly the same
// order as the host sampler: ban mask first, then per-occurrence penalty.
__global__ void argmax_f32_kernel(const float* __restrict__ logits, int n, int32_t* __restrict__ out_id,
                                    const uint8_t* __restrict__ ban_mask, float ban_penalty,
                                    const uint32_t* __restrict__ tok_hist, float repeat_penalty) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float best = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float v = logits[i];
        if (ban_mask && ban_mask[i]) v += ban_penalty;
        if (tok_hist) {
            for (uint32_t c = tok_hist[i]; c; --c)
                v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
        }
        if (v > best) { best = v; best_i = i; }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor(best, mask, 32);
        int32_t oi = __shfl_xor(best_i, mask, 32);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wave] = best; s_idx[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        int32_t idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(v, mask, 32);
            int32_t oi = __shfl_xor(idx, mask, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) *out_id = idx;
    }
}

// Repeat-penalty + ban-mask logits transform (out-of-place): identical order to the host
// sampler — ban penalty first, then repeat penalty applied once per window occurrence.
__global__ void apply_logit_bias_kernel(const float* __restrict__ in, float* __restrict__ out, int n,
                                        const uint8_t* __restrict__ ban_mask, float ban_penalty,
                                        const uint32_t* __restrict__ tok_hist, float repeat_penalty) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    if (ban_mask && ban_mask[i]) v += ban_penalty;
    if (tok_hist) {
        for (uint32_t c = tok_hist[i]; c; --c)
            v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
    }
    out[i] = v;
}

// Sliding-window token histogram maintenance: ops[] holds (token_id, delta) int32 pairs
// (+1 on window entry, -1 on window eviction). Negative deltas wrap mod 2^32 which is
// exact while the true count stays >= 0 (guaranteed by the host-side window tracking).
__global__ void hist_apply_ops_kernel(uint32_t* __restrict__ hist,
                                      const int32_t* __restrict__ ops, int n_ops) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ops) return;
    const int32_t tok = ops[2 * i];
    if (tok >= 0) atomicAdd(&hist[tok], static_cast<uint32_t>(ops[2 * i + 1]));
}

// ==================== Sorting-free GPU Top-K / Top-P Sampler ====================
// 248K-vocab categorical sampling with zero host copies and no full vocab sort:
//   pass 1: multi-block max reduction (sortable-key atomicMax + packed argmax fallback)
//   pass 2: level-1 (count, mass) histogram over scaled drop d = (M - x) / T in [0, R)
//   pass 3: single-block prefix scan -> top-K mass S_K -> top-p boundary band
//   pass 4: level-2 (count, mass) histogram restricted to the boundary band
//   pass 5: single-block sub-bin scan -> refined threshold tau_d (+ top-K count cap)
//   pass 6: masked Gumbel-Max argmax over { d < tau_d } -> single int32 token id
// Elements with d >= R = 48 have relative probability < exp(-48) ~ 1e-21 (unsampleable),
// so truncating the histogram range changes the distribution by < ~1e-16 total variation.

constexpr int   kSampleB1      = 4096;  // level-1 histogram bins
constexpr int   kSampleB2      = 2048;  // level-2 refinement bins over the boundary band
constexpr float kSampleR       = 48.0f; // scaled-drop cutoff in units of temperature
constexpr int   kSampleBlocks  = 128;
constexpr int   kSampleThreads = 256;

__device__ __forceinline__ uint32_t f32_sortable_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float sortable_key_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t mix_u64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct GpuSampleWs {
    uint32_t key_max;               // atomicMax sortable float key of the max logit
    uint32_t pad0;
    uint64_t argmax_slot;           // packed (key << 32) | (V-1-i): plain argmax fallback
    uint64_t pick_slot;             // packed (key << 32) | (V-1-i): Gumbel-Max winner
    float    tau_d;                 // final sampled-set threshold in scaled-drop units
    float    band_lo, band_hi;      // level-2 refinement band in scaled-drop units
    float    m_pre;                 // reconstructed exp-mass strictly below band_lo
    float    n_cap;                 // max elements allowed inside band (top-K cap) or 1e30
    float    target;                // top_p * S_K exp-mass target
    float    w2;                    // level-2 sub-bin width
    float    pad1[3];
    uint32_t cnt1[kSampleB1];       // count-only histograms: bin mass is reconstructed as
    uint32_t cnt2[kSampleB2];       //   cnt * exp(-(bin_center)) (<=0.6% rel err L1, ~3e-6 L2)
};

GpuSampleWs* g_gpu_sample_ws = nullptr;

__global__ void gpu_sample_stats_kernel(const float* __restrict__ logits, int n, GpuSampleWs* __restrict__ ws) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float best = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * kSampleThreads + tid; i < n; i += gridDim.x * kSampleThreads) {
        const float v = logits[i];
        if (v > best) { best = v; best_i = i; }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor(best, mask, 32);
        const int32_t oi = __shfl_xor(best_i, mask, 32);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wave] = best; s_idx[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        int32_t idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor(v, mask, 32);
            const int32_t oi = __shfl_xor(idx, mask, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            const uint32_t k = f32_sortable_key(v);
            atomicMax(&ws->key_max, k);
            atomicMax(&ws->argmax_slot, (uint64_t(k) << 32) | uint32_t(n - 1 - idx));
        }
    }
}

// Wave-aggregated u32 atomicAdd: one atomic per distinct bin per wave (32x fewer atomics
// on pathological tie distributions where a whole wave hits the same bin).
__device__ __forceinline__ void wave_add_count(uint32_t* __restrict__ cnt, int b) {
    const unsigned long long act = __activemask();
    const unsigned long long grp = __match_any_sync(act, b);
    const int lane = threadIdx.x & 31;
    if ((act & grp) && lane == (__ffsll(grp) - 1)) atomicAdd(&cnt[b], uint32_t(__popcll(grp)));
}

__global__ void gpu_sample_hist1_kernel(const float* __restrict__ logits, int n, float inv_T, GpuSampleWs* __restrict__ ws) {
    const float M = sortable_key_f32(ws->key_max);
    const float scale = float(kSampleB1) / kSampleR;
    for (int i = blockIdx.x * kSampleThreads + threadIdx.x; i < n; i += gridDim.x * kSampleThreads) {
        const float d = (M - logits[i]) * inv_T;
        if (d >= 0.0f && d < kSampleR) {
            const int b = min(kSampleB1 - 1, int(d * scale));
            wave_add_count(ws->cnt1, b);
        }
    }
}

// Single-block prefix-scan over cnt1 to locate the top-p boundary band.
// Bin exp-mass is reconstructed as cnt * exp(-(bin_center)) on the fly (no float atomics).
__global__ void gpu_sample_scan1_kernel(GpuSampleWs* __restrict__ ws, int top_k, float top_p) {
    constexpr int T = 512;
    constexpr int CH = kSampleB1 / T; // 8 bins per thread, contiguous
    const float w1 = kSampleR / float(kSampleB1);
    __shared__ float s_mass[16];
    __shared__ uint32_t s_cnt[16];
    __shared__ int s_bK, s_bP;
    __shared__ float s_m_bK;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int base = tid * CH;

    uint32_t c[CH];
    float mt = 0.0f;
    uint32_t ct = 0;
    #pragma unroll
    for (int j = 0; j < CH; ++j) {
        c[j] = ws->cnt1[base + j];
        ct += c[j];
        mt += float(c[j]) * __expf(-(float(base + j) + 0.5f) * w1);
    }

    // Inclusive wave scan of (ct, mt), then exclusive scan of the 16 wave sums.
    float mrun = mt;
    uint32_t crun = ct;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float om = __shfl_up(mrun, m, 32);
        const uint32_t oc = __shfl_up(crun, m, 32);
        if (lane >= m) { mrun += om; crun += oc; }
    }
    if (lane == 31) { s_mass[wave] = mrun; s_cnt[wave] = crun; }
    __syncthreads();
    if (wave == 0) {
        float mw = (lane < 16) ? s_mass[lane] : 0.0f;
        uint32_t cw = (lane < 16) ? s_cnt[lane] : 0u;
        float mi = mw;
        uint32_t ci = cw;
        #pragma unroll
        for (int m = 1; m < 16; m <<= 1) {
            const float om = __shfl_up(mi, m, 32);
            const uint32_t oc = __shfl_up(ci, m, 32);
            if (lane >= m) { mi += om; ci += oc; }
        }
        if (lane < 16) { s_mass[lane] = mi - mw; s_cnt[lane] = ci - cw; } // exclusive wave base
    }
    __syncthreads();
    const float m_excl = s_mass[wave] + (mrun - mt);
    const uint32_t c_excl = s_cnt[wave] + (crun - ct);

    if (tid == 0) { s_bK = kSampleB1; s_bP = kSampleB1; s_m_bK = 0.0f; }
    __syncthreads();

    {   // bK = first bin whose inclusive cumulative count reaches top_k
        uint32_t cum = c_excl;
        #pragma unroll
        for (int j = 0; j < CH; ++j) {
            cum += c[j];
            if (cum >= uint32_t(top_k)) atomicMin(&s_bK, base + j);
        }
    }
    __syncthreads();
    if (s_bK >= base && s_bK < base + CH) {
        float m = m_excl;
        for (int j = 0; j <= s_bK - base; ++j) m += float(c[j]) * __expf(-(float(base + j) + 0.5f) * w1);
        s_m_bK = m; // S_K = exp-mass over the top-K prefix (whole boundary bin included)
    }
    __syncthreads();
    const float target = top_p * s_m_bK;

    {   // bP = first bin whose inclusive cumulative exp-mass reaches target
        float cum = m_excl;
        #pragma unroll
        for (int j = 0; j < CH; ++j) {
            cum += float(c[j]) * __expf(-(float(base + j) + 0.5f) * w1);
            if (cum >= target) atomicMin(&s_bP, base + j);
        }
    }
    __syncthreads();

    if (tid == 0) {
        ws->target = target;
        ws->tau_d  = kSampleR; // default: everything inside the histogram range
        ws->w2     = w1 / float(kSampleB2);
        if (s_bP >= kSampleB1) {
            ws->band_lo = kSampleR;
            ws->band_hi = kSampleR; // empty band -> keep default tau_d
        } else {
            ws->band_lo = float(s_bP) * w1;
            ws->band_hi = float(s_bP + 1) * w1;
        }
    }
    // The thread owning bin s_bP writes the mass below it and the intra-band top-K cap.
    if (s_bP >= base && s_bP < base + CH) {
        float m = m_excl;
        uint32_t cc = c_excl;
        for (int j = 0; j < s_bP - base; ++j) {
            m += float(c[j]) * __expf(-(float(base + j) + 0.5f) * w1);
            cc += c[j];
        }
        ws->m_pre = m;
        ws->n_cap = (s_bP == s_bK) ? float(int(top_k) - int(cc)) : 1e30f;
    }
}

__global__ void gpu_sample_hist2_kernel(const float* __restrict__ logits, int n, float inv_T, GpuSampleWs* __restrict__ ws) {
    const float M = sortable_key_f32(ws->key_max);
    const float lo = ws->band_lo;
    const float hi = ws->band_hi;
    const float inv_w2 = 1.0f / ws->w2;
    for (int i = blockIdx.x * kSampleThreads + threadIdx.x; i < n; i += gridDim.x * kSampleThreads) {
        const float d = (M - logits[i]) * inv_T;
        if (d >= lo && d < hi) {
            const int b = min(kSampleB2 - 1, int((d - lo) * inv_w2));
            wave_add_count(ws->cnt2, b);
        }
    }
}

// Single-block prefix-scan over cnt2 to refine tau_d inside the boundary band.
__global__ void gpu_sample_scan2_kernel(GpuSampleWs* __restrict__ ws) {
    constexpr int T = 256;
    constexpr int CH = kSampleB2 / T; // 8 bins per thread, contiguous
    __shared__ float s_mass[8];
    __shared__ uint32_t s_cnt[8];
    __shared__ int s_sm, s_sc;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int base = tid * CH;
    const float lo = ws->band_lo;
    const float w2 = ws->w2;
    const float m_pre = ws->m_pre;
    const float n_cap = ws->n_cap;
    const float target = ws->target;

    uint32_t c[CH];
    float mt = 0.0f;
    uint32_t ct = 0;
    #pragma unroll
    for (int j = 0; j < CH; ++j) {
        c[j] = ws->cnt2[base + j];
        ct += c[j];
        mt += float(c[j]) * __expf(-(lo + (float(base + j) + 0.5f) * w2));
    }

    float mrun = mt;
    uint32_t crun = ct;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float om = __shfl_up(mrun, m, 32);
        const uint32_t oc = __shfl_up(crun, m, 32);
        if (lane >= m) { mrun += om; crun += oc; }
    }
    if (lane == 31) { s_mass[wave] = mrun; s_cnt[wave] = crun; }
    __syncthreads();
    if (wave == 0) {
        float mw = (lane < 8) ? s_mass[lane] : 0.0f;
        uint32_t cw = (lane < 8) ? s_cnt[lane] : 0u;
        float mi = mw;
        uint32_t ci = cw;
        #pragma unroll
        for (int m = 1; m < 8; m <<= 1) {
            const float om = __shfl_up(mi, m, 32);
            const uint32_t oc = __shfl_up(ci, m, 32);
            if (lane >= m) { mi += om; ci += oc; }
        }
        if (lane < 8) { s_mass[lane] = mi - mw; s_cnt[lane] = ci - cw; }
    }
    __syncthreads();
    const float m_excl = s_mass[wave] + (mrun - mt);
    const uint32_t c_excl = s_cnt[wave] + (crun - ct);

    if (tid == 0) { s_sm = kSampleB2; s_sc = kSampleB2; }
    __syncthreads();

    {   // s_sm = first sub-bin where mass below band + cumulative reaches target
        float cum = m_excl;
        #pragma unroll
        for (int j = 0; j < CH; ++j) {
            cum += float(c[j]) * __expf(-(lo + (float(base + j) + 0.5f) * w2));
            if (m_pre + cum >= target) atomicMin(&s_sm, base + j);
        }
    }
    {   // s_sc = sub-bin containing the top-K boundary element (cap only when band == bK)
        uint32_t cum = c_excl;
        #pragma unroll
        for (int j = 0; j < CH; ++j) {
            cum += c[j];
            if (float(cum) >= n_cap) atomicMin(&s_sc, base + j);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int s = min(s_sm, s_sc);
        ws->tau_d = (s < kSampleB2) ? fminf(lo + float(s + 1) * w2, ws->band_hi) : ws->band_hi;
    }
}

// Masked Gumbel-Max: exact categorical sample from { d < tau_d } with prob ~ exp(-d).
__global__ void gpu_sample_pick_kernel(const float* __restrict__ logits, int n, float inv_T,
                                       uint64_t seed, GpuSampleWs* __restrict__ ws) {
    const float M = sortable_key_f32(ws->key_max);
    const float tau = ws->tau_d;
    __shared__ unsigned long long s_pack[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    unsigned long long best = 0;
    for (int i = blockIdx.x * kSampleThreads + tid; i < n; i += gridDim.x * kSampleThreads) {
        const float d = (M - logits[i]) * inv_T;
        if (d >= 0.0f && d < tau) {
            const uint64_t h = mix_u64(seed + uint64_t(i) * 0x9E3779B97F4A7C15ULL);
            const double u = double(h >> 11) * 0x1p-53 + 0x1p-54; // in (0, 1)
            const float g = float(-log(-log(u)));                 // standard Gumbel
            const float score = g - d;                            // == (x - M)/T + g
            const unsigned long long pack =
                (static_cast<unsigned long long>(f32_sortable_key(score)) << 32) | uint32_t(n - 1 - i);
            if (pack > best) best = pack;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        best = max(best, __shfl_xor(best, mask, 32));
    }
    if (lane == 0) s_pack[wave] = best;
    __syncthreads();
    if (wave == 0) {
        unsigned long long v = (lane < 8) ? s_pack[lane] : 0;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            v = max(v, __shfl_xor(v, mask, 32));
        }
        if (lane == 0) atomicMax(&ws->pick_slot, v);
    }
}

__global__ void gpu_sample_finalize_kernel(GpuSampleWs* __restrict__ ws, int n, int32_t* __restrict__ out) {
    if (threadIdx.x == 0) {
        uint64_t s = ws->pick_slot;
        if (!s) s = ws->argmax_slot; // unreachable in practice; kept as a safe fallback
        *out = s ? (n - 1 - int32_t(s & 0xFFFFFFFFu)) : 0;
    }
}

} // namespace

void launch_gemv_q5_k(const void* W_q5_k, const float* x, float* y, int N, int K, hipStream_t stream) {
    dim3 block(kWaves * 32);
    dim3 grid((N + kWaves - 1) / kWaves);
    hipLaunchKernelGGL(gemv_q5_k_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ5_K*>(W_q5_k), x, y, N, K);
}

static int8_t* g_uka_x_q = nullptr;
static float*  g_uka_x_d = nullptr;

void set_uka_q8_x_scratch(int8_t* x_q, float* x_d) {
    g_uka_x_q = x_q;
    g_uka_x_d = x_d;
}

bool launch_gemv_quant_batch(TensorType type, const void* W, const float* x, float* y,
                             int N, int K, int T, hipStream_t stream, bool allow_split_k);

void launch_gemv_batch(TensorType type, const void* W, const float* x, float* y, int N, int K, int T, hipStream_t stream, bool allow_split_k) {
    dim3 block(kWaves * 32);
    if (T <= 1) { launch_gemv(type, W, x, y, N, K, stream); return; }
    if (type == TensorType::F32 && K % 4 == 0 && T > 16 && T % 8 == 0) {
        if (N <= 512)
            hipLaunchKernelGGL(gemv_f32_small_n_batch_kernel<8>, dim3(N, T / 8), dim3(256),
                               0, stream, static_cast<const float*>(W), x, y, N, K, 8);
        else
            hipLaunchKernelGGL((gemv_f32_batch_kernel<8, 4>), dim3((N + 15) / 16, T / 8), block,
                               0, stream, static_cast<const float*>(W), x, y, N, K, 8);
        return;
    }
    if (T > 16) {
        for (int t = 0; t < T; ++t)
            launch_gemv(type, W, x + size_t(t) * K, y + size_t(t) * N, N, K, stream);
        return;
    }
    if (launch_gemv_quant_batch(type, W, x, y, N, K, T, stream, allow_split_k)) return;
    auto launch = [&]<int Rows>() {
        // Wide-N launches amortize shared x reads across kBatchRows rows/wave;
        // narrow N keeps one row per wave to preserve block parallelism.
        constexpr bool wide_ok = Rows && Rows <= 8;
        auto launch_r = [&]<int R, int TG = 1>() {
            dim3 grid((N * TG + kWaves * R - 1) / (kWaves * R));
            switch (type) {
                case TensorType::F32:
                    gemv_f32_batch_kernel<Rows, R><<<grid, block, 0, stream>>>(static_cast<const float*>(W), x, y, N, K, T);
                    break;
                case TensorType::BF16:
                    gemv_bf16_batch_kernel<Rows, R, TG><<<grid, block, 0, stream>>>(static_cast<const uint16_t*>(W), x, y, N, K, T);
                    break;
                default:
                    break;
            }
        };
        switch (type) {
            case TensorType::Q5_K:
                if constexpr (Rows > 0) {
                    const dim3 grid((N + kWaves - 1) / kWaves);
                    gemv_q5_k_batch_kernel<Rows><<<grid, block, 0, stream>>>(
                        static_cast<const BlockQ5_K*>(W), x, y, N, K);
                }
                break;
            case TensorType::F32:
                if (N <= 512 && (K & 3) == 0) {
                    hipLaunchKernelGGL(gemv_f32_small_n_batch_kernel<Rows>, dim3(N), dim3(256), 0, stream, static_cast<const float*>(W), x, y, N, K, T);
                } else if constexpr (wide_ok) {
                    if (N >= 2048) launch_r.template operator()<kBatchRows>();
                    else launch_r.template operator()<1>();
                } else {
                    launch_r.template operator()<1>();
                }
                break;
            case TensorType::BF16:
                if constexpr (wide_ok) {
                    if (N >= 2048) launch_r.template operator()<kBatchRows>();
                    else launch_r.template operator()<1>();
                } else {
                    launch_r.template operator()<1>();
                }
                break;
            default: // other types: per-row fallback keeps identical results
                for (int t = 0; t < T; ++t)
                    launch_gemv(type, W, x + size_t(t) * K, y + size_t(t) * N, N, K, stream);
                break;
        }
    };
    switch (T) {
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        case 7: return launch.template operator()<7>();
        case 8: return launch.template operator()<8>();
        case 9: return launch.template operator()<9>();
        case 10: return launch.template operator()<10>();
        case 11: return launch.template operator()<11>();
        case 12: return launch.template operator()<12>();
        case 13: return launch.template operator()<13>();
        case 14: return launch.template operator()<14>();
        case 15: return launch.template operator()<15>();
        case 16: return launch.template operator()<16>();
        default: return launch.template operator()<0>();
    }
}

void launch_hc_down_silu_inject_bf16(const void* Wd, const void* Wi, const float* x,
                                     float* lo, float* inject, int nd, int ni, int K, int hc,
                                     hipStream_t stream) {
    hipLaunchKernelGGL(hc_down_silu_inject_bf16_kernel, dim3((nd + ni + 3) / 4), dim3(256), 0, stream,
                       static_cast<const uint16_t*>(Wd), static_cast<const uint16_t*>(Wi), x, lo, inject,
                       nd, ni, K, 1.0f / float(hc));
}

void launch_gemv_bf16_exact_batch(const void* W, const void* Wi, const float* x,
                                  float* y, float* inject, int N, int ni, int K, int hc,
                                  int T, hipStream_t stream) {
    // Fused HC down/inject uses the 256-thread packing for both matrices.
    const bool small = Wi || N <= 512;
    if (T >= 32 && T % 8 == 0 && N % 16 == 0 && ni % 4 == 0) {
        auto tiled = [&]<bool Small>() {
            const int grid = Small ? (N + ni) / 4 : N / (4 * kWaves);
            hipLaunchKernelGGL(gemv_bf16_prefill_kernel<Small>, dim3(grid, T / 8),
                               dim3(Small ? 256 : kWaves * 32), 0, stream,
                               static_cast<const uint16_t*>(W), static_cast<const uint16_t*>(Wi),
                               reinterpret_cast<const float4*>(x), y, inject, N, ni, K, 1.f / float(hc));
        };
        if (small) tiled.template operator()<true>();
        else tiled.template operator()<false>();
        return;
    }
    auto launch = [&]<int Tokens, bool Small>(int rows, const float* input, float* output, float* inj) {
        const int grid = Small ? N + ni : (N + kWaves - 1) / kWaves;
        hipLaunchKernelGGL((gemv_bf16_exact_batch_kernel<Tokens, Small>),
                           dim3(grid, (rows + Tokens - 1) / Tokens), dim3(Small ? 256 : kWaves * 32), 0, stream,
                           static_cast<const uint16_t*>(W), static_cast<const uint16_t*>(Wi),
                           input, output, inj, N, ni, K, rows, 1.0f / float(hc));
    };
    if (T == 2) {
        if (small) launch.template operator()<2, true>(T, x, y, inject);
        else launch.template operator()<2, false>(T, x, y, inject);
    } else if (small) {
        if (T <= 4) launch.template operator()<4, true>(T, x, y, inject);
        else launch.template operator()<8, true>(T, x, y, inject);
    } else {
        if (T <= 4) launch.template operator()<4, false>(T, x, y, inject);
        else launch.template operator()<8, false>(T, x, y, inject);
    }
}

void launch_mix_hc_decode(const void* W, const float* lo, const float* xn,
                          float* gate, float* mixed, hipStream_t stream) {
    hipLaunchKernelGGL(mix_hc_decode_kernel, dim3(2048), dim3(128), 0, stream,
                       static_cast<const uint16_t*>(W), lo, xn, gate, mixed);
}

void launch_gemv_bf16_exact(const void* W, const float* x, float* y, int N, int K, hipStream_t stream) {
    if (N <= 512 && (K & 3) == 0) {
        if (N >= 128) {
            hipLaunchKernelGGL(gemv_bf16_exact_small_n_rows_kernel<4>, dim3((N + 3) / 4), dim3(256), 0, stream,
                               static_cast<const uint16_t*>(W), x, y, N, K);
        } else {
            hipLaunchKernelGGL(gemv_bf16_exact_small_n_kernel, dim3(N), dim3(256), 0, stream,
                               static_cast<const uint16_t*>(W), x, y, N, K);
        }
    } else {
        dim3 block(kWaves * 32);
        dim3 grid((N + kWaves - 1) / kWaves);
        hipLaunchKernelGGL(gemv_bf16_exact_kernel, grid, block, 0, stream,
                           static_cast<const uint16_t*>(W), x, y, N, K);
    }
}

void launch_gemv(TensorType type, const void* W, const float* x, float* y, int N, int K, hipStream_t stream) {
    dim3 block(kWaves * 32);
    dim3 grid((N + kWaves - 1) / kWaves);
    switch (type) {
        case TensorType::UKA_Q8:
            launch_gemv_uka_q8(W, x, g_uka_x_q, g_uka_x_d, y, N, K, stream);
            break;
        case TensorType::F32:
            if (N == 512 && K == 2560) {
                hipLaunchKernelGGL(gemv_f32_router_kernel, dim3(N), dim3(128), 0, stream,
                                   static_cast<const float*>(W), x, y);
            } else if (N <= 512 && (K & 3) == 0) {
                if (N >= 128) {
                    hipLaunchKernelGGL(gemv_f32_small_n_rows_kernel<4>, dim3((N + 3) / 4), dim3(256), 0, stream,
                                       static_cast<const float*>(W), x, y, N, K);
                } else {
                    hipLaunchKernelGGL(gemv_f32_small_n_kernel, dim3(N), dim3(256), 0, stream, static_cast<const float*>(W), x, y, N, K);
                }
            } else {
                hipLaunchKernelGGL(gemv_f32_kernel, grid, block, 0, stream, static_cast<const float*>(W), x, y, N, K);
            }
            break;
        case TensorType::BF16:
            if (N > 0 && N <= 512 && K >= 1024) {
                // One row per block exposes more parallelism. Unroll to overlap
                // loads while keeping each lane's FMA and reduction order.
                hipLaunchKernelGGL((gemv_bf16_kernel<1, 16>), dim3(N), dim3(32), 0, stream,
                                   static_cast<const uint16_t*>(W), x, y, N, K);
            } else if (N == 10240 && K == 320) {
                hipLaunchKernelGGL((gemv_bf16_kernel<kWaves, 10, 320>), grid, block, 0, stream,
                                   static_cast<const uint16_t*>(W), x, y, N, K);
            } else if (N == 10240 && K == 2560) {
                hipLaunchKernelGGL((gemv_bf16_kernel<kWaves, 20, 2560>), grid, block, 0, stream,
                                   static_cast<const uint16_t*>(W), x, y, N, K);
            } else {
                hipLaunchKernelGGL((gemv_bf16_kernel<kWaves, 1>), grid, block, 0, stream,
                                   static_cast<const uint16_t*>(W), x, y, N, K);
            }
            break;
        case TensorType::Q8_0:
            launch_gemv_q8_0(W, x, y, N, K, stream);
            break;
        case TensorType::Q4_K:
            launch_gemv_q4_k(W, x, y, N, K, stream);
            break;
        case TensorType::Q5_1:
            launch_gemv_q5_1(W, x, y, N, K, stream);
            break;
        case TensorType::Q6_K:
            launch_gemv_q6_k(W, x, y, N, K, stream);
            break;
        case TensorType::Q5_K:
            launch_gemv_q5_k(W, x, y, N, K, stream);
            break;
        default:
            break;
    }
}

void launch_embed_q8_0_to_hc(const void* token_embd_q8_0, int32_t token_id, float* R_out, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q8_0_to_hc_kernel, dim3((H + 255) / 256), dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(token_embd_q8_0), token_id, R_out, H, hc);
}

void launch_embed_q5_k_to_hc(const void* token_embd_q5_k, int32_t token_id, float* R_out, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q5_k_to_hc_kernel, dim3((H + 255) / 256), dim3(256), 0, stream,
                       static_cast<const BlockQ5_K*>(token_embd_q5_k), token_id, R_out, H, hc);
}

void launch_rms_norm_grouped(const float* x, const float* gamma, float* y, int n_cols, int n_rows, int n_groups, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rms_norm_grouped_kernel, dim3(n_rows), dim3(256), 0, stream, x, gamma, y, n_cols, n_groups, eps);
}

void launch_gr_down_silu(float* lo, int hc_lr, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(gr_down_silu_kernel, dim3((hc_lr + 255) / 256), dim3(256), 0, stream, lo, hc_lr, 1.0f / float(hc));
}

void launch_gr_pre_gated(const float* xn, float* gate, float* mixed, int H, int hc, hipStream_t stream,
                         __half* mixed16, __half* mapped16) {
    if (mixed16) {
        gr_pre_gated_kernel<true><<<dim3((H + 255) / 256), dim3(256), 0, stream>>>(
            xn, gate, mixed, H, hc, mixed16, mapped16);
    } else {
        gr_pre_gated_kernel<false><<<dim3((H + 255) / 256), dim3(256), 0, stream>>>(
            xn, gate, mixed, H, hc, nullptr, nullptr);
    }
}

void launch_gr_write(float* R, const float* block_out, const float* inject, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(gr_write_kernel, dim3((H * hc + 255) / 256), dim3(256), 0, stream, R, block_out, inject, H, hc);
}

void launch_ple_gate(const float* key, const float* query, float* g, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(ple_gate_kernel, dim3(hc), dim3(256), 0, stream, key, query, g, H, 1.0f / std::sqrt(float(H)));
}

void launch_ple_mul_gate(const float* value, const float* g, float* gated, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(ple_mul_gate_kernel, dim3((H * hc + 255) / 256), dim3(256), 0, stream, value, g, gated, H, hc);
}

void launch_ple_token_step(float* R, const float* key, const float* val,
                           const float* gam_q, const float* gam_c, const float* conv_w,
                           float* hist, float* gated_out, float* norm_out,
                           int T, int H, int hc, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(ple_token_step_kernel, dim3(T), dim3(256), 0, stream,
                       R, key, val, gam_q, gam_c, conv_w, hist, gated_out, norm_out,
                       H, hc, eps, 1.0f / std::sqrt(float(H)));
}

void launch_ple_dilated_conv_residual(float* R_inout, const float* gated, const float* normalized, const float* history, const float* conv_w, int hc_dim, hipStream_t stream) {
    hipLaunchKernelGGL(ple_dilated_conv_residual_kernel, dim3((hc_dim + 255) / 256), dim3(256), 0, stream,
                       R_inout, gated, normalized, history, conv_w, hc_dim);
}

void launch_ple_history_advance(float* history, const float* normalized, int hc_dim, hipStream_t stream) {
    hipLaunchKernelGGL(ple_history_advance_kernel, dim3((hc_dim + 255) / 256), dim3(256), 0, stream, history, normalized, hc_dim);
}

void launch_gdn_conv_silu_l2(const float* conv_in, float* conv_out, const float* qkv, const float* conv_w, float* h_out, int C, int n_k_heads, int head_dim, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(gdn_conv_silu_kernel, dim3((C + 255) / 256), dim3(256), 0, stream, conv_in, conv_out, qkv, conv_w, h_out, C);
    hipLaunchKernelGGL(gdn_l2_norm_kernel, dim3(2 * n_k_heads), dim3(32), 0, stream, h_out, head_dim, eps);
}

void launch_gdn_step_out_norm(
    const float* state_in, float* state_out, const float* q, const float* k, const float* v,
    const float* gate, const float* beta, const float* z, const float* ssm_norm,
    float* y_out, int n_k_heads, int n_v_heads, int S, float eps, hipStream_t stream) {
    // Reuse y_out as temporary o_out before in-place out-norm? No, o_out and y_out can alias safely since each head is independent in stage 2!
    dim3 grid(n_v_heads, S / 4);
    dim3 block(4 * 32);
    hipLaunchKernelGGL(gdn_step_kernel, grid, block, 0, stream, state_in, state_out, q, k, v, gate, beta, y_out, n_k_heads, n_v_heads);
    hipLaunchKernelGGL(gdn_out_norm_sigmoid_kernel, dim3(n_v_heads), dim3(32), 0, stream, y_out, z, ssm_norm, y_out, S, eps);
}

void launch_gdn_commit_replay(
    const TreeSpec& tree, int accepted, const float* state_in, float* state_out,
    const float* history_in, float* history_out, const float* raw_qkv, const float* conv_w,
    const float* verified_qkv, const float* gate, const float* beta,
    const float* z, const float* norm, float* conv_scratch, float* y_scratch,
    int channels, int h_k, int h_v, int head_dim, float eps, bool expanded, hipStream_t stream) {
    const int key_heads = expanded ? h_v : h_k;
    const size_t key_width = size_t(key_heads) * head_dim;
    const size_t stride = expanded ? 3 * key_width : size_t(channels);
    // The two-node EXL3 commit regressed on gfx1201 in the P2-C measurements.
    if (accepted >= 3 && head_dim == 128) {
        hipLaunchKernelGGL(gdn_commit_history_kernel, dim3((channels + 255) / 256), dim3(256), 0, stream,
                           tree, accepted, history_out, raw_qkv, channels);
        hipLaunchKernelGGL(gdn_commit_state_kernel, dim3(h_v, head_dim / 4), dim3(128), 0, stream,
                           tree, accepted, state_in, state_out, verified_qkv + key_width,
                           verified_qkv + 2 * key_width, gate, beta, key_heads, h_v, stride);
        return;
    }

    for (int step = 0; step < accepted; ++step) {
        const int node = tree.path_indices[step];
        launch_gdn_conv_silu_l2(step ? history_out : history_in, history_out,
                               raw_qkv + size_t(node) * channels, conv_w, conv_scratch,
                               channels, h_k, head_dim, eps, stream);
        const float* row = verified_qkv + size_t(node) * stride;
        launch_gdn_step_out_norm(step ? state_out : state_in, state_out,
                                 row, row + key_width, row + 2 * key_width,
                                 gate + size_t(node) * h_v, beta + size_t(node) * h_v,
                                 z, norm, y_scratch, key_heads, h_v, head_dim, eps, stream);
    }
}

void launch_qsa_q_norm_rope(const float* q_full, const float* q_norm, __half* q_out_fp16, int n_head, int head_dim, int n_rot, const int32_t* pos_ptr, float freq_base, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_q_norm_rope_kernel, dim3(n_head), dim3(32), 0, stream,
                       q_full, q_norm, q_out_fp16, head_dim, n_rot, pos_ptr, freq_base, eps);
}

void launch_qsa_k_norm_rope_append(const float* k_raw, const float* v_raw, const float* k_norm, __half* k_cache, __half* v_cache, int n_kv, int head_dim, int n_rot, const int32_t* pos_ptr, int max_seq, float freq_base, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_k_norm_rope_append_kernel, dim3(n_kv), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_cache, v_cache, head_dim, n_rot, pos_ptr, max_seq, freq_base, eps);
}

void launch_qsa_k_norm_rope_append_slot(
    const float* k_raw, const float* v_raw, const float* k_norm,
    __half* k_scratch, __half* v_scratch,
    int n_kv, int head_dim, int n_rot,
    const int32_t* rope_pos_ptr, const int32_t* scratch_pos_ptr,
    int scratch_slots, float freq_base, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_k_norm_rope_append_slot_kernel, dim3(n_kv), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_scratch, v_scratch, head_dim, n_rot,
                       rope_pos_ptr, scratch_pos_ptr, scratch_slots, freq_base, eps);
}

void launch_qsa_kv_commit_rows(
    const __half* k_scratch, const __half* v_scratch,
    __half* k_cache, __half* v_cache,
    int scratch_pos, int committed_pos, int rows,
    int n_kv, int head_dim, int scratch_slots, int max_seq,
    hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(qsa_kv_commit_rows_kernel, dim3(n_kv, rows), dim3(32), 0, stream,
                       k_scratch, v_scratch, k_cache, v_cache,
                       scratch_pos, committed_pos, head_dim, scratch_slots, max_seq);
}

void launch_qsa_decode_attn_gated(
    const __half* q_fp16, const float* q_full, const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_ptr, int max_seq, float scale, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    hipLaunchKernelGGL(qsa_decode_splitk_kernel, dim3(n_kv, kQsaDecodeSplits), dim3(gqa * 32), 0, stream,
                       q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, head_dim, pos_ptr, max_seq, scale);
    hipLaunchKernelGGL(qsa_decode_splitk_merge_gated_kernel, dim3(n_head), dim3(32), 0, stream,
                       part_o, part_m, part_l, q_full, out_f32, n_head, head_dim);
}

void launch_router_top10(const float* logits, int32_t* ids_out, float* weights_out, int n_expert, int k, hipStream_t stream) {
    hipLaunchKernelGGL(router_top10_kernel, dim3(1), dim3(32), 0, stream, logits, ids_out, weights_out, n_expert, k, nullptr);
}

void launch_router_top10_mirror(const float* logits, int32_t* ids_out, float* weights_out, int32_t* mirror_out,
                                int n_expert, int k, hipStream_t stream) {
    hipLaunchKernelGGL(router_top10_kernel, dim3(1), dim3(32), 0, stream, logits, ids_out, weights_out, n_expert, k, mirror_out);
}


void launch_router16_fused(const float* W, const float* x, float* logits,
                           int32_t* ids_out, float* weights_out, unsigned* done_ctr,
                           int T, int k, hipStream_t stream) {
    auto launch = [&]<int Rows>() {
        hipLaunchKernelGGL(router16_fused_kernel<Rows>, dim3(512), dim3(128), 0, stream,
                           W, x, logits, ids_out, weights_out, done_ctr, k);
    };
    switch (T) {
        case 1: return launch.template operator()<1>();
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        case 7: return launch.template operator()<7>();
        case 8: return launch.template operator()<8>();
        default: break;
    }
}

void launch_swiglu(const float* gate, const float* up, float* out, int n, hipStream_t stream) {
    hipLaunchKernelGGL(swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, gate, up, out, n);
}
void launch_swiglu_fp16(const float* gate, const float* up, float* out, __half* out16, int n, hipStream_t stream) {
    hipLaunchKernelGGL(swiglu_fp16_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, gate, up, out, out16, n);
}

void launch_shared_gate_scale(const float* x, const float* w_ginp_f32, float* shared_inout, int H, hipStream_t stream) {
    hipLaunchKernelGGL(shared_gate_scale_kernel, dim3(1), dim3(256), 0, stream, x, w_ginp_f32, shared_inout, H);
}

void launch_f32_to_fp16(const float* src, __half* dst, int n, hipStream_t stream) {
    hipLaunchKernelGGL(f32_to_fp16_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, src, dst, n);
}

void launch_gemv_q8_0_pair(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const float* x, int K, hipStream_t stream) {
    dim3 block(kWaves * 32);
    dim3 grid((N0 + N1 + kWaves - 1) / kWaves);
    hipLaunchKernelGGL(gemv_q8_0_pair_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ8_0*>(W0), y0, N0,
                       static_cast<const BlockQ8_0*>(W1), y1, N1, x, K);
}

void launch_gdn_fused_ab_gate(
    const float* W_alpha, const float* W_beta,
    const float* dt_bias, const float* ssm_a,
    const float* x, float* beta_out, float* gate_out,
    int n_v_heads, int H, hipStream_t stream) {
    hipLaunchKernelGGL(gdn_fused_ab_gate_kernel, dim3(n_v_heads), dim3(256), 0, stream,
                       W_alpha, W_beta, dt_bias, ssm_a, x, beta_out, gate_out, H);
}

void launch_gdn_fused_ab_gate_batch(
    const float* W_alpha, const float* W_beta,
    const float* dt_bias, const float* ssm_a,
    const float* x, float* beta_out, float* gate_out,
    int n_v_heads, int H, int T, hipStream_t stream) {
    hipLaunchKernelGGL(gdn_fused_ab_gate_batch_kernel, dim3(n_v_heads, T), dim3(256), 0, stream,
                       W_alpha, W_beta, dt_bias, ssm_a, x, beta_out, gate_out, H, n_v_heads);
}

void launch_moe_combine_and_gr_write(
    const float* shared_f32, const __half* hot_fp16, const __half* cold_fp16,
    bool has_hot, bool has_cold, const float* inject, float* R_inout,
    int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(moe_combine_and_gr_write_kernel, dim3((H + 255) / 256), dim3(256), 0, stream,
                       shared_f32, hot_fp16, cold_fp16, has_hot ? 1 : 0, has_cold ? 1 : 0,
                       inject, R_inout, H, hc);
}

// Batched for EXL3 verify: blockIdx.y selects the token; flags[t] bit0=has_hot,
// bit1=has_cold. Per-token math identical to the single-token kernel.
__global__ void moe_combine_and_gr_write_batch_kernel(
    const float* __restrict__ sh,
    const __half* __restrict__ hot,
    const __half* __restrict__ cold,
    const int* __restrict__ flags,
    const float* __restrict__ inject,
    float* __restrict__ R,
    int H,
    int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const int t = blockIdx.y;
    const int fl = flags ? flags[t] : 1;
    float v = sh[size_t(t) * H + d];
    if (fl & 1) v += __half2float(hot[size_t(t) * H + d]);
    if (fl & 2) v += __half2float(cold[size_t(t) * H + d]);
    const float inv_hc = 1.0f / float(hc);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            const float w = 2.0f * sigmoid_f(inject[size_t(t) * hc + c] * inv_hc);
            R[size_t(t) * hc * H + static_cast<size_t>(c) * H + d] =
                fmaf(v, w, R[size_t(t) * hc * H + static_cast<size_t>(c) * H + d]);
        }
    }
}

void launch_moe_combine_and_gr_write_batch(
    const float* shared_f32, const __half* hot_fp16, const __half* cold_fp16,
    const int* flags, const float* inject, float* R_inout,
    int T, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(moe_combine_and_gr_write_batch_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       shared_f32, hot_fp16, cold_fp16, flags, inject, R_inout, H, hc);
}

void launch_hc_down_silu_q8_0(const void* W_down_q8_0, const float* xn, float* lo_out, int hc_lr, int hc_dim, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(hc_down_silu_q8_0_kernel, dim3(hc_lr), dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(W_down_q8_0), xn, lo_out, hc_lr, hc_dim, 1.0f / float(hc));
}

void launch_hc_up_pre_gated_q8_0(const void* W_up_q8_0, const float* lo, const float* xn, float* mixed_out, int H, int hc, int hc_lr, hipStream_t stream) {
    dim3 block(kWaves * 32);
    dim3 grid((H + kWaves - 1) / kWaves);
    hipLaunchKernelGGL(hc_up_pre_gated_q8_0_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ8_0*>(W_up_q8_0), lo, xn, mixed_out, H, hc, hc_lr);
}

void launch_gemv_q8_0_triple(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const void* W2, float* y2, int N2,
    const float* x, int K, hipStream_t stream) {
    dim3 block(kWaves * 32);
    dim3 grid((N0 + N1 + N2 + kWaves - 1) / kWaves);
    hipLaunchKernelGGL(gemv_q8_0_triple_kernel, grid, block, 0, stream,
                       static_cast<const BlockQ8_0*>(W0), y0, N0,
                       static_cast<const BlockQ8_0*>(W1), y1, N1,
                       static_cast<const BlockQ8_0*>(W2), y2, N2, x, K);
}

void launch_argmax_f32(const float* logits, int n, int32_t* out_id, hipStream_t stream,
                       const uint8_t* ban_mask, float ban_penalty,
                       const uint32_t* tok_hist, float repeat_penalty) {
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(1), dim3(256), 0, stream,
                       logits, n, out_id, ban_mask, ban_penalty, tok_hist, repeat_penalty);
}

void launch_apply_logit_bias(const float* in, float* out, int n,
                             const uint8_t* ban_mask, float ban_penalty,
                             const uint32_t* tok_hist, float repeat_penalty, hipStream_t stream) {
    hipLaunchKernelGGL(apply_logit_bias_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       in, out, n, ban_mask, ban_penalty, tok_hist, repeat_penalty);
}

void launch_hist_apply_ops(uint32_t* hist, const int32_t* ops, int n_ops, hipStream_t stream) {
    if (!hist || !ops || n_ops <= 0) return;
    hipLaunchKernelGGL(hist_apply_ops_kernel, dim3((n_ops + 255) / 256), dim3(256), 0, stream,
                       hist, ops, n_ops);
}

// Fast multi-block argmax reusing the sampler workspace (same semantics as
// argmax_f32_kernel: max value, lowest index on ties). ~10x faster on 248K vocab.
void launch_gpu_argmax_fast(const float* logits, int32_t* out_token, int vocab, hipStream_t stream) {
    if (!logits || !out_token || vocab <= 0) return;
    if (!g_gpu_sample_ws) {
        void* p = nullptr;
        if (hipMalloc(&p, sizeof(GpuSampleWs)) != hipSuccess) {
            hipLaunchKernelGGL(argmax_f32_kernel, dim3(1), dim3(256), 0, stream,
                               logits, vocab, out_token, nullptr, 0.0f, nullptr, 1.0f);
            return;
        }
        g_gpu_sample_ws = static_cast<GpuSampleWs*>(p);
    }
    hipMemsetAsync(g_gpu_sample_ws, 0, sizeof(GpuSampleWs), stream);
    hipLaunchKernelGGL(gpu_sample_stats_kernel, dim3(kSampleBlocks), dim3(kSampleThreads), 0, stream,
                       logits, vocab, g_gpu_sample_ws);
    hipLaunchKernelGGL(gpu_sample_finalize_kernel, dim3(1), dim3(32), 0, stream,
                       g_gpu_sample_ws, vocab, out_token);
}

void launch_gpu_sample_top_kp(const float* logits, int32_t* out_token, int vocab,
                              float temperature, int top_k, float top_p,
                              uint64_t seed, hipStream_t stream) {
    if (!logits || !out_token || vocab <= 0) return;
    if (!g_gpu_sample_ws) {
        void* p = nullptr;
        if (hipMalloc(&p, sizeof(GpuSampleWs)) != hipSuccess) { // ~48 KB persistent scratch
            // Degenerate fallback: greedy argmax only (still fully on-device)
            hipLaunchKernelGGL(argmax_f32_kernel, dim3(1), dim3(256), 0, stream, logits, vocab, out_token, nullptr, 0.0f, nullptr, 1.0f);
            return;
        }
        g_gpu_sample_ws = static_cast<GpuSampleWs*>(p);
    }
    const float inv_T = 1.0f / (temperature > 1e-4f ? temperature : 1e-4f);
    const int K = top_k > 0 ? (top_k < vocab ? top_k : vocab) : (vocab < 256 ? vocab : 256);
    const float P = top_p < 0.01f ? 0.01f : (top_p > 1.0f ? 1.0f : top_p);
    GpuSampleWs* ws = g_gpu_sample_ws;
    hipMemsetAsync(ws, 0, sizeof(GpuSampleWs), stream);
    hipLaunchKernelGGL(gpu_sample_stats_kernel, dim3(kSampleBlocks), dim3(kSampleThreads), 0, stream,
                       logits, vocab, ws);
    hipLaunchKernelGGL(gpu_sample_hist1_kernel, dim3(kSampleBlocks), dim3(kSampleThreads), 0, stream,
                       logits, vocab, inv_T, ws);
    hipLaunchKernelGGL(gpu_sample_scan1_kernel, dim3(1), dim3(512), 0, stream, ws, K, P);
    hipLaunchKernelGGL(gpu_sample_hist2_kernel, dim3(kSampleBlocks), dim3(kSampleThreads), 0, stream,
                       logits, vocab, inv_T, ws);
    hipLaunchKernelGGL(gpu_sample_scan2_kernel, dim3(1), dim3(256), 0, stream, ws);
    hipLaunchKernelGGL(gpu_sample_pick_kernel, dim3(kSampleBlocks), dim3(kSampleThreads), 0, stream,
                       logits, vocab, inv_T, seed, ws);
    hipLaunchKernelGGL(gpu_sample_finalize_kernel, dim3(1), dim3(32), 0, stream, ws, vocab, out_token);
}

template <TensorType GateT, TensorType UpT>
inline bool try_launch_hot_moe_stage1(
    TensorType gate_type, TensorType up_type, const HotExpertsArgs& args,
    const __half* x_fp16, float* inter, dim3 grid, dim3 block, int H, int FFN, int k_hot, hipStream_t stream) {
    if (gate_type != GateT || up_type != UpT) return false;
    hipLaunchKernelGGL((hot_moe_stage1_kernel<GateT, UpT>), grid, block, 0, stream,
                       args, x_fp16, inter, H, FFN, k_hot);
    return true;
}

inline void launch_hot_moe_stage1_dispatch(
    TensorType gate_type, TensorType up_type, const HotExpertsArgs& args,
    const __half* x_fp16, float* inter, dim3 grid, dim3 block, int H, int FFN, int k_hot, hipStream_t stream) {
    const bool launched =
        try_launch_hot_moe_stage1<TensorType::IQ4_XS, TensorType::IQ4_XS>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q4_K, TensorType::Q4_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q4_K, TensorType::Q5_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q4_K, TensorType::Q6_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q5_K, TensorType::Q4_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q5_K, TensorType::Q5_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q5_K, TensorType::Q6_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q6_K, TensorType::Q4_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q6_K, TensorType::Q5_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage1<TensorType::Q6_K, TensorType::Q6_K>(gate_type, up_type, args, x_fp16, inter, grid, block, H, FFN, k_hot, stream);
    (void)launched;
}

template <TensorType DownT>
inline bool try_launch_hot_moe_stage2(
    TensorType down_type, const HotExpertsArgs& args, const float* inter,
    __half* out_fp16, dim3 grid, dim3 block, int H, int FFN, int k_hot, hipStream_t stream) {
    if (down_type != DownT) return false;
    hipLaunchKernelGGL((hot_moe_stage2_kernel<DownT>), grid, block, 0, stream,
                       args, inter, out_fp16, H, FFN, k_hot);
    return true;
}

inline void launch_hot_moe_stage2_dispatch(
    TensorType down_type, const HotExpertsArgs& args, const float* inter,
    __half* out_fp16, dim3 grid, dim3 block, int H, int FFN, int k_hot, hipStream_t stream) {
    const bool launched =
        try_launch_hot_moe_stage2<TensorType::Q5_1>(down_type, args, inter, out_fp16, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage2<TensorType::Q8_0>(down_type, args, inter, out_fp16, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage2<TensorType::Q4_K>(down_type, args, inter, out_fp16, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage2<TensorType::Q5_K>(down_type, args, inter, out_fp16, grid, block, H, FFN, k_hot, stream) ||
        try_launch_hot_moe_stage2<TensorType::Q6_K>(down_type, args, inter, out_fp16, grid, block, H, FFN, k_hot, stream);
    (void)launched;
}

template <TensorType GateT, TensorType UpT>
inline bool try_launch_cold_moe_stage1(
    TensorType gate_type, TensorType up_type, const void* W_gate, const void* W_up,
    const __half* x_fp16, const ColdExpertsArgs& args, float* inter,
    dim3 grid, dim3 block, int H, int FFN, int k_cold, hipStream_t stream) {
    if (gate_type != GateT || up_type != UpT) return false;
    hipLaunchKernelGGL((cold_moe_generic_stage1_kernel<GateT, UpT>), grid, block, 0, stream,
                       W_gate, W_up, x_fp16, args, inter, H, FFN, k_cold);
    return true;
}

inline void launch_cold_moe_stage1_dispatch(
    TensorType gate_type, TensorType up_type, const void* W_gate, const void* W_up,
    const __half* x_fp16, const ColdExpertsArgs& args, float* inter,
    dim3 grid, dim3 block, int H, int FFN, int k_cold, hipStream_t stream) {
    const bool launched =
        try_launch_cold_moe_stage1<TensorType::IQ4_XS, TensorType::IQ4_XS>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q4_K, TensorType::Q4_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q4_K, TensorType::Q5_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q4_K, TensorType::Q6_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q5_K, TensorType::Q4_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q5_K, TensorType::Q5_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q5_K, TensorType::Q6_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q6_K, TensorType::Q4_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q6_K, TensorType::Q5_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage1<TensorType::Q6_K, TensorType::Q6_K>(gate_type, up_type, W_gate, W_up, x_fp16, args, inter, grid, block, H, FFN, k_cold, stream);
    (void)launched;
}

template <TensorType DownT>
inline bool try_launch_cold_moe_stage2(
    TensorType down_type, const void* W_down, const float* inter, const ColdExpertsArgs& args,
    __half* out_fp16, dim3 grid, dim3 block, int H, int FFN, int k_cold, hipStream_t stream) {
    if (down_type != DownT) return false;
    hipLaunchKernelGGL((cold_moe_generic_stage2_kernel<DownT>), grid, block, 0, stream,
                       W_down, inter, args, out_fp16, H, FFN, k_cold);
    return true;
}

inline void launch_cold_moe_stage2_dispatch(
    TensorType down_type, const void* W_down, const float* inter, const ColdExpertsArgs& args,
    __half* out_fp16, dim3 grid, dim3 block, int H, int FFN, int k_cold, hipStream_t stream) {
    const bool launched =
        try_launch_cold_moe_stage2<TensorType::Q5_1>(down_type, W_down, inter, args, out_fp16, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage2<TensorType::Q8_0>(down_type, W_down, inter, args, out_fp16, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage2<TensorType::Q4_K>(down_type, W_down, inter, args, out_fp16, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage2<TensorType::Q5_K>(down_type, W_down, inter, args, out_fp16, grid, block, H, FFN, k_cold, stream) ||
        try_launch_cold_moe_stage2<TensorType::Q6_K>(down_type, W_down, inter, args, out_fp16, grid, block, H, FFN, k_cold, stream);
    (void)launched;
}

void launch_fused_experts_r9700(
    TensorType gate_type,
    TensorType up_type,
    TensorType down_type,
    const HotExpertsArgs& args,
    const __half* x_fp16_vram,
    float* inter_buf,
    __half* out_fp16,
    int H, int FFN, int k_hot, hipStream_t stream) {
    if (k_hot <= 0) return;
    dim3 block(kMoEWaves * 32);
    dim3 grid1((FFN + kMoEWaves - 1) / kMoEWaves, k_hot);
    launch_hot_moe_stage1_dispatch(gate_type, up_type, args, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream);

    dim3 grid2((H + kMoEWaves - 1) / kMoEWaves);
    launch_hot_moe_stage2_dispatch(down_type, args, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream);
}

void launch_fused_cold_moe_generic(
    TensorType gate_type, const void* W_gate_exps,
    TensorType up_type,   const void* W_up_exps,
    TensorType down_type, const void* W_down_exps,
    const __half* x_fp16, const ColdExpertsArgs& args,
    float* inter_buf, __half* out_fp16, int H, int FFN, int k_cold, hipStream_t stream) {
    if (k_cold <= 0) return;
    dim3 block(kMoEWaves * 32);
    dim3 grid1((FFN + kMoEWaves - 1) / kMoEWaves, k_cold);
    launch_cold_moe_stage1_dispatch(gate_type, up_type, W_gate_exps, W_up_exps, x_fp16, args, inter_buf, grid1, block, H, FFN, k_cold, stream);

    dim3 grid2((H + kMoEWaves - 1) / kMoEWaves);
    launch_cold_moe_stage2_dispatch(down_type, W_down_exps, inter_buf, args, out_fp16, grid2, block, H, FFN, k_cold, stream);
}

// ============================================================================
// BlockQ8_1 + Hardware v_dot4_i32_iu8 (sudot4) Ultra-Fast Decode Kernels
// ============================================================================

namespace {

__global__ void quantize_q8_1_kernel(const float* __restrict__ x, BlockQ8_1* __restrict__ out, int nb) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * 4 + wave;
    if (b >= nb) return;

    const float v = x[(b << 5) + lane];
    const float amax = wave32_max(fabsf(v));
    const float sum  = wave32_sum(v);
    const float d     = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    out[b].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        out[b].d = d;
        out[b].s = sum;
    }
}

__device__ __forceinline__ float dot_q8_0_q8_1_w32(
    const BlockQ8_0* __restrict__ row,
    const BlockQ8_1* __restrict__ x_q8,
    int nb,
    int lane) {
    const int sub = lane >> 2;       // 0..7 (8 blocks in parallel)
    const int q8  = (lane & 3) << 3; // 0, 8, 16, 24
    float acc = 0.0f;
    for (int b = sub; b < nb; b += 8) {
        const BlockQ8_0& wb = row[b];
        const BlockQ8_1& xb = x_q8[b];
        const uint2 w2 = *reinterpret_cast<const uint2*>(wb.qs + q8);
        const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + q8);
        int32_t isum = 0;
        isum = __builtin_amdgcn_sudot4(true, w2.x, true, x2.x, isum, false);
        isum = __builtin_amdgcn_sudot4(true, w2.y, true, x2.y, isum, false);
        acc = fmaf(fp16_bits_to_f32(wb.d) * xb.d, float(isum), acc);
    }
    return wave32_sum(acc);
}

struct Q4KQ8DotBlock {
    uint4 raw;
    float d, dmin;
    uint8_t sc0, m0, sc1, m1;
};

template <bool Streaming>
__device__ __forceinline__ Q4KQ8DotBlock load_q4_k_q8_dot_block(const BlockQ4_K& blk, int lane) {
    Q4KQ8DotBlock result;
    result.d = fp16_bits_to_f32(blk.d);
    result.dmin = fp16_bits_to_f32(blk.dmin);
    const int q16 = lane & 7;
    const int p = q16 >> 1;
    get_scale_min_k4(2 * p, blk.scales, result.sc0, result.m0);
    get_scale_min_k4(2 * p + 1, blk.scales, result.sc1, result.m1);
    const auto* packed = reinterpret_cast<const uint4*>(blk.qs) + q16;
    result.raw = Streaming ? UKA_RDNA4_WEIGHT_LOAD(packed) : *packed;
    return result;
}

__device__ __forceinline__ float accumulate_q4_k_q8_dot_block(
    const Q4KQ8DotBlock& block, const BlockQ8_1* x, int lane, float acc) {
    const int q16 = lane & 7;
    const int p = q16 >> 1;
    const int h = (q16 & 1) << 4;
    const BlockQ8_1& xb0 = x[p * 2];
    const BlockQ8_1& xb1 = x[p * 2 + 1];
    const uint4 x0  = *reinterpret_cast<const uint4*>(xb0.qs + h);
    const uint4 x1  = *reinterpret_cast<const uint4*>(xb1.qs + h);

    int32_t is0 = 0, is1 = 0;
    is0 = __builtin_amdgcn_sudot4(false, block.raw.x & 0x0F0F0F0Fu, true, x0.x, is0, false);
    is0 = __builtin_amdgcn_sudot4(false, block.raw.y & 0x0F0F0F0Fu, true, x0.y, is0, false);
    is0 = __builtin_amdgcn_sudot4(false, block.raw.z & 0x0F0F0F0Fu, true, x0.z, is0, false);
    is0 = __builtin_amdgcn_sudot4(false, block.raw.w & 0x0F0F0F0Fu, true, x0.w, is0, false);

    is1 = __builtin_amdgcn_sudot4(false, (block.raw.x >> 4) & 0x0F0F0F0Fu, true, x1.x, is1, false);
    is1 = __builtin_amdgcn_sudot4(false, (block.raw.y >> 4) & 0x0F0F0F0Fu, true, x1.y, is1, false);
    is1 = __builtin_amdgcn_sudot4(false, (block.raw.z >> 4) & 0x0F0F0F0Fu, true, x1.z, is1, false);
    is1 = __builtin_amdgcn_sudot4(false, (block.raw.w >> 4) & 0x0F0F0F0Fu, true, x1.w, is1, false);

    acc = fmaf(block.d * float(block.sc0) * xb0.d, float(is0), acc);
    acc = fmaf(block.d * float(block.sc1) * xb1.d, float(is1), acc);
    if (h == 0) {
        acc = fmaf(-block.dmin * float(block.m0), xb0.s, acc);
        acc = fmaf(-block.dmin * float(block.m1), xb1.s, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_q4_k_q8_1_w32(
    const BlockQ4_K* __restrict__ row,
    const BlockQ8_1* __restrict__ x_q8,
    int nb,
    int lane) {
    float acc = 0.0f;
    for (int b = lane >> 3; b < nb; b += 4) {
        const auto block = load_q4_k_q8_dot_block<true>(row[b], lane);
        acc = accumulate_q4_k_q8_dot_block(block, x_q8 + (b << 3), lane, acc);
    }
    return wave32_sum(acc);
}

__global__ void hc_down_silu_inject_q8_0_kernel(
    const BlockQ8_0* __restrict__ W_down,
    const float* __restrict__ W_inj,
    const float* __restrict__ xn_f32,
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    int hc_lr, int hc_dim, int hc, float inv_hc) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (row < hc_lr) {
        const int nb = hc_dim >> 5;
        const BlockQ8_0* row_ptr = W_down + static_cast<size_t>(row) * nb;
        const int sub = lane >> 2;
        const int q8  = (lane & 3) << 3;
        float acc = 0.0f;
        for (int b = wave * 8 + sub; b < nb; b += 64) {
            const BlockQ8_0& blk = row_ptr[b];
            const float d = fp16_bits_to_f32(blk.d);
            const uint2 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint2*>(blk.qs + q8));
            const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
            const int base_k = b << 5;
            const float4 x0 = load_x4_f32_op(xn_f32, base_k + q8);
            const float4 x1 = load_x4_f32_op(xn_f32, base_k + q8 + 4);
            float s = 0.0f;
            s = fmaf(float(qp[0]), x0.x, s); s = fmaf(float(qp[1]), x0.y, s);
            s = fmaf(float(qp[2]), x0.z, s); s = fmaf(float(qp[3]), x0.w, s);
            s = fmaf(float(qp[4]), x1.x, s); s = fmaf(float(qp[5]), x1.y, s);
            s = fmaf(float(qp[6]), x1.z, s); s = fmaf(float(qp[7]), x1.w, s);
            acc = fmaf(d, s, acc);
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_wave[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
            if (lane == 0) lo_out[row] = silu_f(v * inv_hc);
        }
    } else {
        const int c = row - hc_lr;
        if (c >= hc) return;
        const int K4 = hc_dim >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(W_inj + static_cast<size_t>(c) * hc_dim);
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        float acc = 0.0f;
        for (int k = tid; k < K4; k += 256) {
            const float4 wv = UKA_RDNA4_WEIGHT_LOAD(r4 + k);
            const float4 xv = x4[k];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_wave[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
            if (lane == 0) inj_out[c] = v;
        }
    }
}

__global__ void shared_gate_up_swiglu_q8_1_kernel(
    const BlockQ8_0* __restrict__ W_gate,
    const BlockQ8_0* __restrict__ W_up,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int FFN, int H) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= FFN) return;
    const int nb = H >> 5;
    float g = dot_q8_0_q8_1_w32(W_gate + static_cast<size_t>(row) * nb, x_q8, nb, lane);
    float u = dot_q8_0_q8_1_w32(W_up   + static_cast<size_t>(row) * nb, x_q8, nb, lane);
    if (lane == 0) out[row] = silu_f(g) * u;
}

__global__ void hot_moe_stage1_q4k_q8_1_kernel(
    HotExpertsArgs args,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ inter,
    int H, int FFN, int k_hot) {
    const int row  = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.y;
    if (row >= FFN || e >= k_hot) return;
    const int nb = H >> 8;
    const size_t off = static_cast<size_t>(row) * nb;
    float g = dot_q4_k_q8_1_w32(static_cast<const BlockQ4_K*>(args.gate[e]) + off, x_q8, nb, lane);
    float u = dot_q4_k_q8_1_w32(static_cast<const BlockQ4_K*>(args.up[e])   + off, x_q8, nb, lane);
    if (lane == 0) inter[static_cast<size_t>(e) * FFN + row] = silu_f(g) * u;
}


// Device-dispatched all-hot MoE. Unlike the host-dispatched kernels above,
// router selection is read on device and the selected expert is mapped through
// the resident hot-slot table. Arithmetic order per expert row is unchanged.
__device__ __forceinline__ size_t moe_row_bytes(TensorType t, int K) {
    if (t == TensorType::Q4_K)   return size_t(K >> 8) * sizeof(BlockQ4_K);
    if (t == TensorType::Q5_K)   return size_t(K >> 8) * sizeof(BlockQ5_K);
    if (t == TensorType::IQ4_XS) return size_t(K >> 8) * sizeof(BlockIQ4_XS);
    if (t == TensorType::Q5_1)   return size_t(K >> 5) * sizeof(BlockQ5_1);
    if (t == TensorType::Q8_0)   return size_t(K >> 5) * sizeof(BlockQ8_0);
    return size_t(K >> 8) * kQ6KBlockBytes;
}

template <TensorType T>
__device__ __forceinline__ const uint8_t* moe_row_ptr(
    const uint8_t* base, size_t expert_stride, int slot, int row, int K) {
    return base + size_t(slot) * expert_stride + size_t(row) * moe_row_bytes(T, K);
}

template <TensorType GateT, TensorType UpT>
__global__ void hot_moe_device_stage1_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    size_t gate_stride,
    size_t up_stride,
    const int32_t* __restrict__ hot_slot,
    const int32_t* __restrict__ router_ids,
    const __half* __restrict__ x_fp16,
    float* __restrict__ inter,
    int H,
    int FFN,
    int k_hot, int expert_count) {
    const int row = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.y;
    if (row >= FFN || e >= k_hot) return;

    const size_t token = blockIdx.z;
    const int eid = router_ids[token * k_hot + e];
    if (expert_count && static_cast<unsigned>(eid) >= static_cast<unsigned>(expert_count)) return;
    const int slot = hot_slot ? hot_slot[eid] : eid;
    const int nb = H >> 8;
    x_fp16 += token * H;
    auto lx  = [x_fp16](int i) { return __half2float(x_fp16[i]); };
    auto lx4 = [x_fp16](int i) { return load_x4_fp16_op(x_fp16, i); };
    const uint8_t* gp = moe_row_ptr<GateT>(W_gate, gate_stride, slot, row, H);
    const uint8_t* up = moe_row_ptr<UpT>(W_up, up_stride, slot, row, H);
    float g = 0.0f, u = 0.0f;
    if constexpr (GateT == TensorType::Q4_K) {
        g = dot_q4_k_vec_w32(reinterpret_cast<const BlockQ4_K*>(gp), lx4, nb, lane);
    } else if constexpr (GateT == TensorType::Q5_K) {
        g = dot_q5_k_w32(reinterpret_cast<const BlockQ5_K*>(gp), lx, nb, lane);
    } else if constexpr (GateT == TensorType::IQ4_XS) {
        g = dot_iq4_xs_w32(reinterpret_cast<const BlockIQ4_XS*>(gp), lx, nb, lane);
    } else if constexpr (GateT == TensorType::Q8_0) {
        g = dot_q8_0_vec_w32(reinterpret_cast<const BlockQ8_0*>(gp), lx4, H >> 5, lane);
    } else {
        g = wave32_sum(dot_q6_k_lane(gp, lx, nb, lane));
    }
    if constexpr (UpT == TensorType::Q4_K) {
        u = dot_q4_k_vec_w32(reinterpret_cast<const BlockQ4_K*>(up), lx4, nb, lane);
    } else if constexpr (UpT == TensorType::Q5_K) {
        u = dot_q5_k_w32(reinterpret_cast<const BlockQ5_K*>(up), lx, nb, lane);
    } else if constexpr (UpT == TensorType::IQ4_XS) {
        u = dot_iq4_xs_w32(reinterpret_cast<const BlockIQ4_XS*>(up), lx, nb, lane);
    } else if constexpr (UpT == TensorType::Q8_0) {
        u = dot_q8_0_vec_w32(reinterpret_cast<const BlockQ8_0*>(up), lx4, H >> 5, lane);
    } else {
        u = wave32_sum(dot_q6_k_lane(up, lx, nb, lane));
    }
    if (lane == 0) inter[(token * k_hot + e) * FFN + row] = silu_f(g) * u;
}

__global__ void hot_moe_device_stage1_q4k_q8_1_kernel(
    const BlockQ4_K* __restrict__ W_gate,
    const BlockQ4_K* __restrict__ W_up,
    size_t gate_stride,
    size_t up_stride,
    const int32_t* __restrict__ hot_slot,
    const int32_t* __restrict__ router_ids,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ inter,
    int H,
    int FFN,
    int k_hot, int expert_count) {
    const int row  = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.y;
    if (row >= FFN || e >= k_hot) return;
    const size_t token = blockIdx.z;
    const int eid = router_ids[token * k_hot + e];
    if (expert_count && static_cast<unsigned>(eid) >= static_cast<unsigned>(expert_count)) return;
    const int slot = hot_slot ? hot_slot[eid] : eid;
    const int nb = H >> 8;
    const uint8_t* gp = moe_row_ptr<TensorType::Q4_K>(reinterpret_cast<const uint8_t*>(W_gate), gate_stride, slot, row, H);
    const uint8_t* up = moe_row_ptr<TensorType::Q4_K>(reinterpret_cast<const uint8_t*>(W_up), up_stride, slot, row, H);
    x_q8 += token * (H / 32);
    float g = dot_q4_k_q8_1_w32(reinterpret_cast<const BlockQ4_K*>(gp), x_q8, nb, lane);
    float u = dot_q4_k_q8_1_w32(reinterpret_cast<const BlockQ4_K*>(up), x_q8, nb, lane);
    if (lane == 0) inter[(token * k_hot + e) * FFN + row] = silu_f(g) * u;
}

template <TensorType DownT>
__global__ void hot_moe_device_stage2_kernel(
    const uint8_t* __restrict__ W_down,
    size_t down_stride,
    const int32_t* __restrict__ hot_slot,
    const int32_t* __restrict__ router_ids,
    const float* __restrict__ router_w,
    const float* __restrict__ inter,
    __half* __restrict__ out_fp16,
    int H,
    int FFN,
    int k_hot, int expert_count) {
    const int row = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= H) return;

    const size_t token = blockIdx.z;
    router_ids += token * k_hot;
    router_w += token * k_hot;
    inter += token * k_hot * FFN;
    float total = 0.0f;
    for (int e = 0; e < k_hot; ++e) {
        const int eid = router_ids[e];
        if (expert_count && static_cast<unsigned>(eid) >= static_cast<unsigned>(expert_count)) continue;
        const int slot = hot_slot ? hot_slot[eid] : eid;
        const float* inp = inter + static_cast<size_t>(e) * FFN;
        auto lx  = [inp](int i) { return inp[i]; };
        auto lx4 = [inp](int i) { return load_x4_f32_op(inp, i); };
        const uint8_t* dp = moe_row_ptr<DownT>(W_down, down_stride, slot, row, FFN);
        float d = 0.0f;
        if constexpr (DownT == TensorType::Q5_1) {
            d = dot_q5_1_vec_w32(reinterpret_cast<const BlockQ5_1*>(dp), lx4, FFN >> 5, lane);
        } else if constexpr (DownT == TensorType::Q8_0) {
            d = dot_q8_0_vec_w32(reinterpret_cast<const BlockQ8_0*>(dp), lx4, FFN >> 5, lane);
        } else if constexpr (DownT == TensorType::Q4_K) {
            d = dot_q4_k_vec_w32(reinterpret_cast<const BlockQ4_K*>(dp), lx4, FFN >> 8, lane);
        } else if constexpr (DownT == TensorType::Q5_K) {
            d = dot_q5_k_w32(reinterpret_cast<const BlockQ5_K*>(dp), lx, FFN >> 8, lane);
        } else if constexpr (DownT == TensorType::IQ4_XS) {
            d = dot_iq4_xs_w32(reinterpret_cast<const BlockIQ4_XS*>(dp), lx, FFN >> 8, lane);
        } else {
            d = wave32_sum(dot_q6_k_lane(dp, lx, FFN >> 8, lane));
        }
        total = fmaf(router_w[e], d, total);
    }
    if (lane == 0) out_fp16[token * H + row] = __float2half(total);
}

constexpr int kGroupedHidden = 2048;
constexpr int kGroupedFfn = 512;
constexpr int kGroupedGateWaves = 8;
constexpr int kGroupedDownWaves = 16;
constexpr int kGroupedSlots = RoutedMoeGroups::slots;

__global__ void group_routed_moe(const int32_t* ids, RoutedMoeGroups* groups, int pairs) {
    __shared__ int unique;
    __shared__ int32_t routes[RoutedMoeGroups::max_rows * kGroupedSlots];
    const int expert = threadIdx.x;
    if (expert == 0) unique = 0;
    if (expert < pairs) routes[expert] = ids[expert];
    __syncthreads();

    int group = -1;
    int count = 0;
    for (int p = 0; p < pairs; ++p) {
        if (routes[p] == expert) {
            if (count == 0) {
                group = atomicAdd(&unique, 1);
                groups->groups[group].expert = expert;
            }
            groups->groups[group].pairs[count++] = p;
        }
    }
    if (count) groups->groups[group].count = count;
    __syncthreads();
    if (expert == 0) groups->count = unique;
}

// Each workgroup owns one output tile of an expert. The packed weights for
// that tile are fetched once, then used for every routed activation in LDS.
template <int Columns, int Waves>
__device__ __forceinline__ void stage_moe_weights(
    uint8_t* tile, const uint8_t* weights, TensorType type, size_t stride, int expert) {
    const int bytes = moe_row_bytes(type, Columns);
    const auto* source = weights + size_t(expert) * stride +
                         size_t(blockIdx.x) * Waves * bytes;
    auto* target = reinterpret_cast<uint4*>(tile);
    const auto* packed = reinterpret_cast<const uint4*>(source);
    for (int chunk = threadIdx.x; chunk < Waves * bytes / int(sizeof(uint4)); chunk += blockDim.x) {
        target[chunk] = UKA_RDNA4_WEIGHT_LOAD(packed + chunk);
    }
}

template <int Columns, typename XLoader, typename X4Loader>
__device__ __forceinline__ float grouped_moe_dot(
    const uint8_t* weights, TensorType type, XLoader lx, X4Loader lx4, int lane) {
    constexpr int blocks = Columns / 256;
    if (type == TensorType::Q4_K) {
        return dot_q4_k_vec_w32<false>(reinterpret_cast<const BlockQ4_K*>(weights), lx4, blocks, lane);
    }
    if (type == TensorType::IQ4_XS) {
        return dot_iq4_xs_w32(reinterpret_cast<const BlockIQ4_XS*>(weights), lx, blocks, lane);
    }
    if (type == TensorType::Q5_K) {
        return dot_q5_k_w32(reinterpret_cast<const BlockQ5_K*>(weights), lx, blocks, lane);
    }
    return wave32_sum(dot_q6_k_lane(weights, lx, blocks, lane));
}

__global__ void grouped_routed_gate_up(
    const uint8_t* gate, const uint8_t* up, TensorType gate_type, TensorType up_type,
    size_t gate_stride, size_t up_stride, const BlockQ8_1* x_q8, const __half* x_fp16,
    const RoutedMoeGroups* groups, float* inter) {
    if (blockIdx.y >= static_cast<unsigned>(groups->count)) return;
    const auto& group = groups->groups[blockIdx.y];
    constexpr int tile_bytes = kGroupedGateWaves * kGroupedHidden / 256 * kQ6KBlockBytes;
    __shared__ __align__(16) uint8_t gate_tile[tile_bytes];
    __shared__ __align__(16) uint8_t up_tile[tile_bytes];
    stage_moe_weights<kGroupedHidden, kGroupedGateWaves>(gate_tile, gate, gate_type, gate_stride, group.expert);
    stage_moe_weights<kGroupedHidden, kGroupedGateWaves>(up_tile, up, up_type, up_stride, group.expert);
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kGroupedGateWaves + wave;
    const auto* gp = gate_tile + wave * moe_row_bytes(gate_type, kGroupedHidden);
    const auto* uptr = up_tile + wave * moe_row_bytes(up_type, kGroupedHidden);
    if (gate_type == TensorType::Q4_K && up_type == TensorType::Q4_K) {
        const int b = lane >> 3;
        const auto* gblocks = reinterpret_cast<const BlockQ4_K*>(gp) + b;
        const auto* ublocks = reinterpret_cast<const BlockQ4_K*>(uptr) + b;
        const auto g0 = load_q4_k_q8_dot_block<false>(gblocks[0], lane);
        const auto g1 = load_q4_k_q8_dot_block<false>(gblocks[4], lane);
        const auto u0 = load_q4_k_q8_dot_block<false>(ublocks[0], lane);
        const auto u1 = load_q4_k_q8_dot_block<false>(ublocks[4], lane);
        for (int i = 0; i < group.count; ++i) {
            const int pair = group.pairs[i];
            const auto* x = x_q8 + (pair / kGroupedSlots) * (kGroupedHidden / 32) + b * 8;
            float g = accumulate_q4_k_q8_dot_block(g0, x, lane, 0.0f);
            float u = accumulate_q4_k_q8_dot_block(u0, x, lane, 0.0f);
            g = wave32_sum(accumulate_q4_k_q8_dot_block(g1, x + 32, lane, g));
            u = wave32_sum(accumulate_q4_k_q8_dot_block(u1, x + 32, lane, u));
            if (!lane) inter[pair * kGroupedFfn + row] = silu_f(g) * u;
        }
        return;
    }
    // Reuse each unpacked weight across independent FP32 row accumulators.
    if (gate_type == up_type && (gate_type == TensorType::Q5_K || gate_type == TensorType::IQ4_XS)
        && group.count >= 2) {
        auto project = [&]<TensorType Type, int Rows>() {
            constexpr int blocks = kGroupedHidden / 256;
            for (int i = 0; i < group.count; i += Rows) {
                int pair[Rows];
                const __half* x[Rows];
                #pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    // Pad the last chunk with a valid input row and suppress its extra stores.
                    pair[t] = group.pairs[min(i + t, group.count - 1)];
                    x[t] = x_fp16 + (pair[t] / kGroupedSlots) * kGroupedHidden;
                }
                auto load = [&](int t, int j) { return __half2float(x[t][j]); };
                float g[Rows]{};
                float u[Rows]{};
                if constexpr (Type == TensorType::Q5_K) {
                    accumulate_q5_k_w32(reinterpret_cast<const BlockQ5_K*>(gp), load, blocks, lane, g);
                    accumulate_q5_k_w32(reinterpret_cast<const BlockQ5_K*>(uptr), load, blocks, lane, u);
                } else {
                    accumulate_iq4_xs_w32(reinterpret_cast<const BlockIQ4_XS*>(gp), load, blocks, lane, g);
                    accumulate_iq4_xs_w32(reinterpret_cast<const BlockIQ4_XS*>(uptr), load, blocks, lane, u);
                }
                #pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    const float gs = wave32_sum(g[t]);
                    const float us = wave32_sum(u[t]);
                    if (!lane && i + t < group.count)
                        inter[pair[t] * kGroupedFfn + row] = silu_f(gs) * us;
                }
            }
        };
        auto dispatch = [&]<TensorType Type>() {
            if (group.count <= 2) project.template operator()<Type, 2>();
            else project.template operator()<Type, 4>();
        };
        if (gate_type == TensorType::Q5_K) dispatch.template operator()<TensorType::Q5_K>();
        else dispatch.template operator()<TensorType::IQ4_XS>();
        return;
    }
    for (int i = 0; i < group.count; ++i) {
        const int pair = group.pairs[i];
        const auto* x = x_fp16 + (pair / kGroupedSlots) * kGroupedHidden;
        auto lx = [x](int j) { return __half2float(x[j]); };
        auto lx4 = [x](int j) { return load_x4_fp16_op(x, j); };
        const float g = grouped_moe_dot<kGroupedHidden>(gp, gate_type, lx, lx4, lane);
        const float u = grouped_moe_dot<kGroupedHidden>(uptr, up_type, lx, lx4, lane);
        if (!lane) inter[pair * kGroupedFfn + row] = silu_f(g) * u;
    }
}

template <TensorType Type>
__global__ void grouped_routed_down(
    const uint8_t* down, size_t stride,
    const RoutedMoeGroups* groups, const float* inter, float* down_rows) {
    if (blockIdx.y >= static_cast<unsigned>(groups->count)) return;
    const auto& group = groups->groups[blockIdx.y];
    __shared__ __align__(16) uint8_t tile[kGroupedDownWaves * kGroupedFfn / 256 * kQ6KBlockBytes];
    stage_moe_weights<kGroupedFfn, kGroupedDownWaves>(tile, down, Type, stride, group.expert);
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kGroupedDownWaves + wave;
    const auto* dp = tile + wave * moe_row_bytes(Type, kGroupedFfn);
    // These formats share decode's lane-strided FMA order. Keep the decoded
    // lane weights in registers so repeated routes also reuse dequantization.
    float lane_weights[kGroupedFfn / 32];
    if constexpr (Type == TensorType::Q5_K) {
        const auto* blocks = reinterpret_cast<const BlockQ5_K*>(dp);
        #pragma unroll
        for (int b = 0; b < kGroupedFfn / 256; ++b) {
            const BlockQ5_K& blk = blocks[b];
            const float d = fp16_bits_to_f32(blk.d);
            const float dmin = fp16_bits_to_f32(blk.dmin);
            const uint8_t high = blk.qh[lane];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 w = q5_k_weight_pair(blk, lane, p, high, d, dmin);
                lane_weights[b * 8 + p * 2] = w.x;
                lane_weights[b * 8 + p * 2 + 1] = w.y;
            }
        }
    } else if constexpr (Type == TensorType::Q6_K) {
        #pragma unroll
        for (int j = 0; j < kGroupedFfn / 32; ++j) {
            lane_weights[j] = q6k_weight_at(dp + (j / 8) * kQ6KBlockBytes, (j % 8) * 32 + lane);
        }
    }
    for (int i = 0; i < group.count; ++i) {
        const int pair = group.pairs[i];
        const auto* x = inter + pair * kGroupedFfn;
        float value;
        if constexpr (Type == TensorType::Q5_K || Type == TensorType::Q6_K) {
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < kGroupedFfn / 32; ++j) {
                acc = fmaf(lane_weights[j], x[j * 32 + lane], acc);
            }
            value = wave32_sum(acc);
        } else {
            auto lx = [x](int j) { return x[j]; };
            auto lx4 = [x](int j) { return load_x4_f32_op(x, j); };
            value = grouped_moe_dot<kGroupedFfn>(dp, Type, lx, lx4, lane);
        }
        if (!lane) down_rows[pair * kGroupedHidden + row] = value;
    }
}

__global__ void reduce_grouped_routed_moe(
    const int32_t* ids, const float* weights, const float* down_rows, __half* out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = blockIdx.y * kGroupedSlots;
    float total = 0.0f;
    // Preserve the decode kernel's router-slot FMA order and final FP16 rounding.
    for (int p = first; p < first + kGroupedSlots; ++p) {
        if (static_cast<unsigned>(ids[p]) < RoutedMoeGroups::experts) {
            total = fmaf(weights[p], down_rows[p * kGroupedHidden + row], total);
        }
    }
    out[blockIdx.y * kGroupedHidden + row] = __float2half(total);
}

__global__ void cold_moe_stage1_q4k_q8_1_kernel(
    const BlockQ4_K* __restrict__ W_gate,
    const BlockQ4_K* __restrict__ W_up,
    const BlockQ8_1* __restrict__ x_q8,
    ColdExpertsArgs args,
    float* __restrict__ inter,
    int H, int FFN, int k_cold) {
    const int row  = blockIdx.x * kMoEWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.y;
    if (row >= FFN || e >= k_cold) return;
    const int eid = args.ids[e];
    const int nb  = H >> 8;
    const size_t off = (static_cast<size_t>(eid) * FFN + row) * nb;
    float g = dot_q4_k_q8_1_w32(W_gate + off, x_q8, nb, lane);
    float u = dot_q4_k_q8_1_w32(W_up   + off, x_q8, nb, lane);
    if (lane == 0) inter[static_cast<size_t>(e) * FFN + row] = silu_f(g) * u;
}

} // namespace

void launch_quantize_q8_1(const float* x, BlockQ8_1* x_q8, int K, hipStream_t stream) {
    const int nb = K >> 5;
    hipLaunchKernelGGL(quantize_q8_1_kernel, dim3((nb + 3) / 4), dim3(128), 0, stream, x, x_q8, nb);
}

void launch_hc_down_silu_inject_q8_0(
    const void* W_down_q8_0, const float* W_inject_f32,
    const float* xn_f32, float* lo_out, float* inject_out,
    int hc_lr, int hc_dim, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(hc_down_silu_inject_q8_0_kernel, dim3(hc_lr + hc), dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(W_down_q8_0), W_inject_f32, xn_f32,
                       lo_out, inject_out, hc_lr, hc_dim, hc, 1.0f / float(hc));
}

void launch_shared_gate_up_swiglu_q8_1(
    const void* W_gate_q8_0, const void* W_up_q8_0,
    const BlockQ8_1* x_q8, float* out, int FFN, int H, hipStream_t stream) {
    hipLaunchKernelGGL(shared_gate_up_swiglu_q8_1_kernel, dim3((FFN + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       static_cast<const BlockQ8_0*>(W_gate_q8_0), static_cast<const BlockQ8_0*>(W_up_q8_0),
                       x_q8, out, FFN, H);
}

void launch_fused_experts_r9700_q8_1(
    TensorType gate_type, TensorType up_type, TensorType down_type,
    const HotExpertsArgs& args, const BlockQ8_1* x_q8_vram, const __half* x_fp16_vram,
    float* inter_buf, __half* out_fp16, int H, int FFN, int k_hot, hipStream_t stream) {
    if (k_hot <= 0) return;
    if (gate_type != TensorType::Q4_K || up_type != TensorType::Q4_K) {
        launch_fused_experts_r9700(gate_type, up_type, down_type, args, x_fp16_vram, inter_buf, out_fp16, H, FFN, k_hot, stream);
        return;
    }
    dim3 block(kMoEWaves * 32);
    dim3 grid1((FFN + kMoEWaves - 1) / kMoEWaves, k_hot);
    hipLaunchKernelGGL(hot_moe_stage1_q4k_q8_1_kernel, grid1, block, 0, stream,
                       args, x_q8_vram, inter_buf, H, FFN, k_hot);

    dim3 grid2((H + kMoEWaves - 1) / kMoEWaves);
    launch_hot_moe_stage2_dispatch(down_type, args, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream);
}

namespace {

template <TensorType GateT, TensorType UpT>
inline bool try_launch_hot_moe_device_stage1(
    TensorType gate_type, TensorType up_type,
    const void* W_gate, const void* W_up, size_t gate_stride, size_t up_stride,
    const int32_t* hot_slot, const int32_t* router_ids, const __half* x_fp16,
    float* inter, dim3 grid, dim3 block, int H, int FFN, int k_hot, hipStream_t stream, int expert_count) {
    if (gate_type != GateT || up_type != UpT) return false;
    hipLaunchKernelGGL((hot_moe_device_stage1_kernel<GateT, UpT>), grid, block, 0, stream,
                       static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
                       gate_stride, up_stride, hot_slot, router_ids, x_fp16, inter, H, FFN, k_hot, expert_count);
    return true;
}

template <TensorType DownT>
inline bool try_launch_hot_moe_device_stage2(
    TensorType down_type, const void* W_down, size_t down_stride,
    const int32_t* hot_slot, const int32_t* router_ids, const float* router_w,
    const float* inter, __half* out_fp16, dim3 grid, dim3 block,
    int H, int FFN, int k_hot, hipStream_t stream, int expert_count) {
    if (down_type != DownT) return false;
    hipLaunchKernelGGL((hot_moe_device_stage2_kernel<DownT>), grid, block, 0, stream,
                       static_cast<const uint8_t*>(W_down), down_stride,
                       hot_slot, router_ids, router_w, inter, out_fp16, H, FFN, k_hot, expert_count);
    return true;
}

} // namespace

bool supports_grouped_routed_moe(TensorType gate, TensorType up, TensorType down,
                                 int H, int FFN, int slots, int experts) {
    const auto supported = [](TensorType type) {
        return type == TensorType::Q4_K || type == TensorType::IQ4_XS || type == TensorType::Q6_K ||
               type == TensorType::Q5_K;
    };
    if ((gate == TensorType::Q5_K || up == TensorType::Q5_K) && gate != up) return false;
    return H == kGroupedHidden && FFN == kGroupedFfn && slots == kGroupedSlots &&
           experts == RoutedMoeGroups::experts && supported(gate) && supported(up) && supported(down);
}

void launch_grouped_routed_moe(
    TensorType gate_type, TensorType up_type, TensorType down_type,
    const void* gate, const void* up, const void* down,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int32_t* ids, const float* weights, const BlockQ8_1* x_q8,
    const __half* x_fp16, RoutedMoeGroups* groups, float* inter,
    float* down_rows, __half* out, int rows, hipStream_t stream) {
    const int pairs = rows * kGroupedSlots;
    hipLaunchKernelGGL(group_routed_moe, dim3(1), dim3(RoutedMoeGroups::experts), 0, stream,
                       ids, groups, pairs);
    hipLaunchKernelGGL(grouped_routed_gate_up, dim3(kGroupedFfn / kGroupedGateWaves, pairs),
                       dim3(kGroupedGateWaves * 32), 0, stream,
                       static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
                       gate_type, up_type, gate_stride, up_stride, x_q8, x_fp16, groups, inter);
    const auto launch_down = [&](auto type) {
        hipLaunchKernelGGL((grouped_routed_down<decltype(type)::value>),
                           dim3(kGroupedHidden / kGroupedDownWaves, pairs),
                           dim3(kGroupedDownWaves * 32), 0, stream,
                           static_cast<const uint8_t*>(down), down_stride, groups, inter, down_rows);
    };
    switch (down_type) {
        case TensorType::Q4_K: launch_down(std::integral_constant<TensorType, TensorType::Q4_K>{}); break;
        case TensorType::IQ4_XS: launch_down(std::integral_constant<TensorType, TensorType::IQ4_XS>{}); break;
        case TensorType::Q5_K: launch_down(std::integral_constant<TensorType, TensorType::Q5_K>{}); break;
        case TensorType::Q6_K: launch_down(std::integral_constant<TensorType, TensorType::Q6_K>{}); break;
        default: return;
    }
    hipLaunchKernelGGL(reduce_grouped_routed_moe, dim3(kGroupedHidden / 256, rows), dim3(256), 0, stream,
                       ids, weights, down_rows, out);
}

void launch_fused_experts_r9700_device(
    TensorType gate_type, TensorType up_type, TensorType down_type,
    const void* hot_gate_base, const void* hot_up_base, const void* hot_down_base,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int32_t* hot_slot, const int32_t* router_ids, const float* router_w,
    const BlockQ8_1* x_q8_vram, const __half* x_fp16_vram,
    float* inter_buf, __half* out_fp16,
    int H, int FFN, int k_hot, hipStream_t stream, int rows, int expert_count) {
    if (k_hot <= 0) return;
    dim3 block(kMoEWaves * 32);
    dim3 grid1((FFN + kMoEWaves - 1) / kMoEWaves, k_hot, rows);
    if (gate_type == TensorType::Q4_K && up_type == TensorType::Q4_K) {
        hipLaunchKernelGGL(hot_moe_device_stage1_q4k_q8_1_kernel, grid1, block, 0, stream,
                           static_cast<const BlockQ4_K*>(hot_gate_base), static_cast<const BlockQ4_K*>(hot_up_base),
                           gate_stride, up_stride, hot_slot, router_ids, x_q8_vram, inter_buf, H, FFN, k_hot, expert_count);
    } else {
        const bool launched =
            try_launch_hot_moe_device_stage1<TensorType::IQ4_XS, TensorType::IQ4_XS>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q4_K, TensorType::IQ4_XS>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q4_K, TensorType::Q6_K>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::IQ4_XS, TensorType::Q4_K>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::IQ4_XS, TensorType::Q6_K>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q6_K, TensorType::Q4_K>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q6_K, TensorType::IQ4_XS>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q6_K, TensorType::Q6_K>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q5_K, TensorType::Q5_K>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count) ||
            try_launch_hot_moe_device_stage1<TensorType::Q8_0, TensorType::Q8_0>(gate_type, up_type, hot_gate_base, hot_up_base, gate_stride, up_stride, hot_slot, router_ids, x_fp16_vram, inter_buf, grid1, block, H, FFN, k_hot, stream, expert_count);
        (void)launched;
    }

    dim3 grid2((H + kMoEWaves - 1) / kMoEWaves, 1, rows);
    const bool launched2 =
        try_launch_hot_moe_device_stage2<TensorType::IQ4_XS>(down_type, hot_down_base, down_stride, hot_slot, router_ids, router_w, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream, expert_count) ||
        try_launch_hot_moe_device_stage2<TensorType::Q5_K>(down_type, hot_down_base, down_stride, hot_slot, router_ids, router_w, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream, expert_count) ||
        try_launch_hot_moe_device_stage2<TensorType::Q6_K>(down_type, hot_down_base, down_stride, hot_slot, router_ids, router_w, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream, expert_count) ||
        try_launch_hot_moe_device_stage2<TensorType::Q5_1>(down_type, hot_down_base, down_stride, hot_slot, router_ids, router_w, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream, expert_count) ||
        try_launch_hot_moe_device_stage2<TensorType::Q8_0>(down_type, hot_down_base, down_stride, hot_slot, router_ids, router_w, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream, expert_count) ||
        try_launch_hot_moe_device_stage2<TensorType::Q4_K>(down_type, hot_down_base, down_stride, hot_slot, router_ids, router_w, inter_buf, out_fp16, grid2, block, H, FFN, k_hot, stream, expert_count);
    (void)launched2;
}

void launch_fused_cold_moe_generic_q8_1(
    TensorType gate_type, const void* W_gate_exps,
    TensorType up_type,   const void* W_up_exps,
    TensorType down_type, const void* W_down_exps,
    const BlockQ8_1* x_q8, const __half* x_fp16,
    const ColdExpertsArgs& args, float* inter_buf, __half* out_fp16,
    int H, int FFN, int k_cold, hipStream_t stream) {
    if (k_cold <= 0) return;
    if (gate_type != TensorType::Q4_K || up_type != TensorType::Q4_K) {
        launch_fused_cold_moe_generic(gate_type, W_gate_exps, up_type, W_up_exps, down_type, W_down_exps,
                                      x_fp16, args, inter_buf, out_fp16, H, FFN, k_cold, stream);
        return;
    }
    dim3 block(kMoEWaves * 32);
    dim3 grid1((FFN + kMoEWaves - 1) / kMoEWaves, k_cold);
    hipLaunchKernelGGL(cold_moe_stage1_q4k_q8_1_kernel, grid1, block, 0, stream,
                       static_cast<const BlockQ4_K*>(W_gate_exps), static_cast<const BlockQ4_K*>(W_up_exps),
                       x_q8, args, inter_buf, H, FFN, k_cold);

    dim3 grid2((H + kMoEWaves - 1) / kMoEWaves);
    launch_cold_moe_stage2_dispatch(down_type, W_down_exps, inter_buf, args, out_fp16, grid2, block, H, FFN, k_cold, stream);
}

// ============================================================================
// 16B-Aligned Coalesced UKA_Q8 Fused Decode Kernels (512B contiguous wave load!)
// ============================================================================

namespace {

__device__ __forceinline__ float dot_uka_q8_f32_op(
    const int8_t* __restrict__ w_qs_row,
    const uint16_t* __restrict__ w_sc_row,
    const float* __restrict__ x,
    int nb, int lane) {
    const int blk_sub = lane >> 1;       // 0..15 (16 blocks in parallel)
    const int half_b  = (lane & 1) << 4; // 0 or 16
    float acc = 0.0f;
    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base_k));
        const float d   = fp16_bits_to_f32(w_sc_row[b]);
        const float4 x0 = load_x4_f32_op(x, base_k + 0);
        const float4 x1 = load_x4_f32_op(x, base_k + 4);
        const float4 x2 = load_x4_f32_op(x, base_k + 8);
        const float4 x3 = load_x4_f32_op(x, base_k + 12);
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
        acc = fmaf(d, s, acc);
    }
    return wave32_sum(acc);
}

__global__ void gemv_uka_q8_pair_kernel(
    const int8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_sc, float* __restrict__ y0, int N0,
    const int8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_sc, float* __restrict__ y1, int N1,
    const float* __restrict__ x, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 5;
    if (row < N0) {
        float s = dot_uka_q8_f32_op(W0_qs + static_cast<size_t>(row) * K, W0_sc + static_cast<size_t>(row) * nb, x, nb, lane);
        if (lane == 0) y0[row] = s;
    } else {
        const int r1 = row - N0;
        if (r1 < N1) {
            float s = dot_uka_q8_f32_op(W1_qs + static_cast<size_t>(r1) * K, W1_sc + static_cast<size_t>(r1) * nb, x, nb, lane);
            if (lane == 0) y1[r1] = s;
        }
    }
}

__global__ void gemv_uka_q8_triple_kernel(
    const int8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_sc, float* __restrict__ y0, int N0,
    const int8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_sc, float* __restrict__ y1, int N1,
    const int8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_sc, float* __restrict__ y2, int N2,
    const float* __restrict__ x, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 5;
    if (row < N0) {
        float s = dot_uka_q8_f32_op(W0_qs + static_cast<size_t>(row) * K, W0_sc + static_cast<size_t>(row) * nb, x, nb, lane);
        if (lane == 0) y0[row] = s;
    } else if (row < N0 + N1) {
        const int r1 = row - N0;
        float s = dot_uka_q8_f32_op(W1_qs + static_cast<size_t>(r1) * K, W1_sc + static_cast<size_t>(r1) * nb, x, nb, lane);
        if (lane == 0) y1[r1] = s;
    } else {
        const int r2 = row - N0 - N1;
        if (r2 < N2) {
            float s = dot_uka_q8_f32_op(W2_qs + static_cast<size_t>(r2) * K, W2_sc + static_cast<size_t>(r2) * nb, x, nb, lane);
            if (lane == 0) y2[r2] = s;
        }
    }
}

__global__ void hc_down_silu_inject_uka_q8_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ W_inj,
    const float* __restrict__ xn_f32,
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    int hc_lr, int hc_dim, int hc, float inv_hc) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (row < hc_lr) {
        const int nb = hc_dim >> 5;
        const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * hc_dim;
        const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
        const int blk_sub = lane >> 1;
        const int half_b  = (lane & 1) << 4;
        float acc = 0.0f;
        for (int b = wave * 16 + blk_sub; b < nb; b += 128) {
            const int base_k = (b << 5) + half_b;
            const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base_k));
            const float d   = fp16_bits_to_f32(w_sc_row[b]);
            const float4 x0 = load_x4_f32_op(xn_f32, base_k + 0);
            const float4 x1 = load_x4_f32_op(xn_f32, base_k + 4);
            const float4 x2 = load_x4_f32_op(xn_f32, base_k + 8);
            const float4 x3 = load_x4_f32_op(xn_f32, base_k + 12);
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
            acc = fmaf(d, s, acc);
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_wave[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
            if (lane == 0) lo_out[row] = silu_f(v * inv_hc);
        }
    } else if (W_inj != nullptr) {
        const int c = row - hc_lr;
        if (c >= hc) return;
        const int K4 = hc_dim >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(W_inj + static_cast<size_t>(c) * hc_dim);
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        float acc = 0.0f;
        for (int k = tid; k < K4; k += 256) {
            const float4 wv = UKA_RDNA4_WEIGHT_LOAD(r4 + k);
            const float4 xv = x4[k];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_wave[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
            if (lane == 0) inj_out[c] = v;
        }
    }
}

__global__ void hc_up_pre_gated_uka_q8_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    int H, int hc, int hc_lr) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d       = blockIdx.x * kWaves + wave_id;
    if (d >= H) return;
    const int nb = hc_lr >> 5;
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            const size_t row = static_cast<size_t>(c) * H + d;
            float g = dot_uka_q8_f32_op(W_qs + row * hc_lr, W_sc + row * nb, lo, nb, lane);
            if (lane == 0) sum = fmaf(xn[row], sigmoid_f(g), sum);
        }
    }
    if (lane == 0) mixed_out[d] = sum / float(hc);
}

__global__ void shared_gate_up_swiglu_uka_q8_kernel(
    const int8_t* __restrict__ Wg_qs, const uint16_t* __restrict__ Wg_sc,
    const int8_t* __restrict__ Wu_qs, const uint16_t* __restrict__ Wu_sc,
    const float* __restrict__ x, float* __restrict__ out, int FFN, int H) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= FFN) return;
    const int nb = H >> 5;
    float g = dot_uka_q8_f32_op(Wg_qs + static_cast<size_t>(row) * H, Wg_sc + static_cast<size_t>(row) * nb, x, nb, lane);
    float u = dot_uka_q8_f32_op(Wu_qs + static_cast<size_t>(row) * H, Wu_sc + static_cast<size_t>(row) * nb, x, nb, lane);
    if (lane == 0) out[row] = silu_f(g) * u;
}

} // namespace

void launch_gemv_uka_q8_pair(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const float* x, int K, hipStream_t stream) {
    const int8_t* w0q = static_cast<const int8_t*>(W0);
    const uint16_t* w0s = reinterpret_cast<const uint16_t*>(w0q + static_cast<size_t>(N0) * K);
    const int8_t* w1q = static_cast<const int8_t*>(W1);
    const uint16_t* w1s = reinterpret_cast<const uint16_t*>(w1q + static_cast<size_t>(N1) * K);
    const int total = N0 + N1;
    hipLaunchKernelGGL(gemv_uka_q8_pair_kernel, dim3((total + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       w0q, w0s, y0, N0, w1q, w1s, y1, N1, x, K);
}

void launch_gemv_uka_q8_triple(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const void* W2, float* y2, int N2,
    const float* x, int K, hipStream_t stream) {
    const int8_t* w0q = static_cast<const int8_t*>(W0);
    const uint16_t* w0s = reinterpret_cast<const uint16_t*>(w0q + static_cast<size_t>(N0) * K);
    const int8_t* w1q = static_cast<const int8_t*>(W1);
    const uint16_t* w1s = reinterpret_cast<const uint16_t*>(w1q + static_cast<size_t>(N1) * K);
    const int8_t* w2q = static_cast<const int8_t*>(W2);
    const uint16_t* w2s = reinterpret_cast<const uint16_t*>(w2q + static_cast<size_t>(N2) * K);
    const int total = N0 + N1 + N2;
    hipLaunchKernelGGL(gemv_uka_q8_triple_kernel, dim3((total + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       w0q, w0s, y0, N0, w1q, w1s, y1, N1, w2q, w2s, y2, N2, x, K);
}

void launch_hc_down_silu_inject_uka_q8(
    const void* W_down_uka_q8, const float* W_inject_f32,
    const float* xn_f32, float* lo_out, float* inject_out,
    int hc_lr, int hc_dim, int hc, hipStream_t stream) {
    const int8_t* wq = static_cast<const int8_t*>(W_down_uka_q8);
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(hc_lr) * hc_dim);
    hipLaunchKernelGGL(hc_down_silu_inject_uka_q8_kernel, dim3(hc_lr + hc), dim3(256), 0, stream,
                       wq, ws, W_inject_f32, xn_f32, lo_out, inject_out, hc_lr, hc_dim, hc, 1.0f / float(hc));
}

void launch_hc_down_silu_uka_q8(
    const void* W_down_uka_q8, const float* xn_f32, float* lo_out,
    int hc_lr, int hc_dim, int hc, hipStream_t stream) {
    const int8_t* wq = static_cast<const int8_t*>(W_down_uka_q8);
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(hc_lr) * hc_dim);
    hipLaunchKernelGGL(hc_down_silu_inject_uka_q8_kernel, dim3(hc_lr), dim3(256), 0, stream,
                       wq, ws, nullptr, xn_f32, lo_out, nullptr, hc_lr, hc_dim, 0, 1.0f / float(hc));
}

void launch_hc_up_pre_gated_uka_q8(
    const void* W_up_uka_q8, const float* lo, const float* xn, float* mixed_out,
    int H, int hc, int hc_lr, hipStream_t stream) {
    const int8_t* wq = static_cast<const int8_t*>(W_up_uka_q8);
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(H) * hc * hc_lr);
    hipLaunchKernelGGL(hc_up_pre_gated_uka_q8_kernel, dim3((H + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       wq, ws, lo, xn, mixed_out, H, hc, hc_lr);
}

void launch_shared_gate_up_swiglu_uka_q8(
    const void* W_gate_uka_q8, const void* W_up_uka_q8,
    const float* x, float* out, int FFN, int H, hipStream_t stream) {
    const int8_t* wgq = static_cast<const int8_t*>(W_gate_uka_q8);
    const uint16_t* wgs = reinterpret_cast<const uint16_t*>(wgq + static_cast<size_t>(FFN) * H);
    const int8_t* wuq = static_cast<const int8_t*>(W_up_uka_q8);
    const uint16_t* wus = reinterpret_cast<const uint16_t*>(wuq + static_cast<size_t>(FFN) * H);
    hipLaunchKernelGGL(shared_gate_up_swiglu_uka_q8_kernel, dim3((FFN + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       wgq, wgs, wuq, wus, x, out, FFN, H);
}

namespace {

__global__ void qsa_k_norm_rope_append_q8_kernel(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ k_q8,
    __half* __restrict__ k_sc,
    int8_t* __restrict__ v_q8,
    __half* __restrict__ v_sc,
    int n_kv, int hd, int n_rot, const int32_t* __restrict__ pos_ptr, int max_seq, float freq_base, float eps) {
    const int kvh  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (kvh >= n_kv) return;
    const int pos = *pos_ptr;
    const float* kin = k_raw + static_cast<size_t>(kvh) * hd;
    const float* vin = v_raw + static_cast<size_t>(kvh) * hd;

    // 1. RMSNorm + NeoX RoPE on K (hd = 256, 8 blocks of 32)
    float kv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float x = kin[b * 32 + lane];
        kv[b] = x;
        sq = fmaf(x, x, sq);
    }
    const float inv_rms = rsqrtf(wave32_sum(sq) / float(hd) + eps);
    #pragma unroll
    for (int b = 0; b < 8; ++b) kv[b] *= inv_rms * k_norm[b * 32 + lane];

    // NeoX RoPE on first n_rot dims (n_rot = 64 -> half = 32 -> blocks 0 and 1!)
    if (n_rot == 64) {
        const float theta = float(pos) * powf(freq_base, -2.0f * float(lane) / float(n_rot));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = kv[0], x1 = kv[1];
        kv[0] = x0 * c - x1 * s;
        kv[1] = x1 * c + x0 * s;
    }

    const size_t row_idx = static_cast<size_t>(kvh) * max_seq + pos;
    int8_t* kq_dst = k_q8 + row_idx * hd;
    __half* ks_dst = k_sc + row_idx * 8;
    int8_t* vq_dst = v_q8 + row_idx * hd;
    __half* vs_dst = v_sc + row_idx * 8;

    // 2. Per-32-element block symmetric INT8 quantization (1 wave = 32 lanes = 1 exact block!)
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float ka = wave32_max(fabsf(kv[b]));
        const float kd = ka / 127.0f;
        const __half kd_h = __float2half(kd);
        const float kdf = __half2float(kd_h);
        const float kinv = (kdf > 0.0f) ? (1.0f / kdf) : 0.0f;
        int kq = __float2int_rn(kv[b] * kinv);
        kq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, kq)));
        if (lane == 0) ks_dst[b] = kd_h;

        const float vv = vin[b * 32 + lane];
        const float va = wave32_max(fabsf(vv));
        const float vd = va / 127.0f;
        const __half vd_h = __float2half(vd);
        const float vdf = __half2float(vd_h);
        const float vinv = (vdf > 0.0f) ? (1.0f / vdf) : 0.0f;
        int vq = __float2int_rn(vv * vinv);
        vq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, vq)));
        if (lane == 0) vs_dst[b] = vd_h;
    }
}

// One wave normalizes the new key and extends the partially filled four-token pool.
// One wave owns one absolute four-position pool, including partial
// pools on either side of a checkpoint. Round to FP16 after every update.
__global__ void prefill_pool_keys(const float* raw, const float* norm, __half* cache,
                                  const int32_t* positions, int count, int stride, int n_rot,
                                  float base, float eps) {
    __shared__ __half key[128];
    const int lane = threadIdx.x;
    const int start = positions[0];
    const int pool = (start & ~3) + int(blockIdx.x) * 4;
    for (int pos = max(pool, start); pos < min(pool + 4, start + count); ++pos) {
        rms_norm_and_neox_rope_row(raw + size_t(pos - start) * stride, norm, key,
                                   128, n_rot, pos, base, eps, lane);
        __half* row = cache + size_t(pos >> 2) * 128;
        const int previous = pos & 3;
        for (int c = lane; c < 128; c += 32) {
            const float sum = previous ? previous * __half2float(row[c]) : 0.0f;
            row[c] = __float2half((sum + __half2float(key[c])) / (previous + 1));
        }
    }
}

__global__ void decode_pool_key(const float* raw, const float* norm, __half* cache,
                                const int32_t* pos_ptr, int n_rot, float base, float eps) {
    __shared__ __half key[128];
    const int lane = threadIdx.x;
    const int pos = *pos_ptr;
    rms_norm_and_neox_rope_row(raw, norm, key, 128, n_rot, pos, base, eps, lane);
    __half* row = cache + size_t(pos >> 2) * 128;
    const int previous = pos & 3;
    for (int c = lane; c < 128; c += 32) {
        const float sum = previous ? previous * __half2float(row[c]) : 0.0f;
        row[c] = __float2half((sum + __half2float(key[c])) / (previous + 1));
    }
}

// One wave per pooled key. Match prefill's max over keys of summed positive head scores.
__global__ void decode_tile_scores(const __half* query, const __half* cache, float* scores,
                                   const int32_t* pos_ptr, int top_k) {
    const int n_tiles = pos_ptr ? *pos_ptr / 32 + 1 : gridDim.x + 40;
    if (n_tiles <= 40 + top_k) return;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float keys[8];
    for (int tile = blockIdx.x + 8; tile < n_tiles - 32; tile += gridDim.x) {
        const __half* key = cache + (size_t(tile) * 8 + wave) * 128;
        float score = 0;
        for (int h = 0; h < 4; ++h) {
            float dot = 0;
            for (int c = lane; c < 128; c += 32)
                dot = fmaf(__half2float(query[h * 128 + c]), __half2float(key[c]), dot);
            score += fmaxf(0, wave32_sum(dot));
        }
        if (!lane) keys[wave] = score;
        __syncthreads();
        if (threadIdx.x == 0) {
            float best = keys[0];
            for (int k = 1; k < 8; ++k) best = fmaxf(best, keys[k]);
            scores[tile] = best;
        }
        if (size_t(tile) + size_t(gridDim.x) < size_t(n_tiles - 32)) __syncthreads();
    }
}


// Twindex append: exact pooled key -> position-dependent shared mean + residual code.
// One block per pooled row. tx<32 rotates the rotary half (pairs c,c+32 in the
// first n_rot=64 dimensions); the non-rotary tail is copied unchanged.
template<bool Staged>
__global__ void qsa_twx_append_kernel(const __half* __restrict__ exact_keys,
                                      float* __restrict__ mean_rows,
                                      __half* __restrict__ codes,
                                      const float* __restrict__ mean,
                                      const float* __restrict__ proj_a,
                                      int row0, float freq_base,
                                      const int32_t* __restrict__ pos_ptr) {
    __shared__ float s_mean[128];
    const int tx = threadIdx.x;
    const int row = pos_ptr ? (*pos_ptr >> 2) : (row0 + blockIdx.x);
    if (tx < 32) {
        const float inv_freq = powf(freq_base, -2.0f * float(tx) / 64.0f);
        float sn, cs;
        sincosf(float(row * 4) * inv_freq, &sn, &cs);
        const float m0 = mean[tx];
        const float m1 = mean[tx + 32];
        s_mean[tx] = m0 * cs - m1 * sn;
        s_mean[tx + 32] = m0 * sn + m1 * cs;
    }
    if (tx < 64) s_mean[64 + tx] = mean[64 + tx];
    __syncthreads();
    const __half* key = exact_keys + size_t(row) * 128;
    const size_t out = Staged ? blockIdx.x : row;
    float* mean_out = mean_rows + out * 128;
    if (tx < 128) mean_out[tx] = s_mean[tx];
    if (tx < 64) {
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < 128; ++d)
            acc = fmaf(__half2float(key[d]) - s_mean[d], proj_a[tx * 128 + d], acc);
        codes[out * 64 + tx] = __float2half(acc);
    }
}

// Project the four post-RoPE indexer queries into the Twindex synthesis metric:
// q_tilde[h,p] = sum_d q[h,d] B[d,p], with proj_bt stored as [p,d].
__global__ void qsa_twx_query_kernel(const __half* __restrict__ query,
                                     const float* __restrict__ proj_bt,
                                     float* __restrict__ q_proj) {
    const int h = threadIdx.y;
    // Independent projections, preserving the ordered 128-term dot.
    const int p = threadIdx.x;
    float acc = 0.0f;
    #pragma unroll
    for (int d = 0; d < 128; ++d)
        acc = fmaf(__half2float(query[h * 128 + d]), proj_bt[p * 128 + d], acc);
    q_proj[h * 64 + p] = acc;
}

// Twindex coarse scores. This mirrors decode_tile_scores' tiling and reduction
// shape exactly: one wave per pooled key, eight pooled keys per 32-token tile,
// and tile scores are the maximum per-key summed positive head dot.
__global__ void qsa_twx_tile_scores_kernel(const __half* __restrict__ query,
                                           const float* __restrict__ q_proj,
                                           const float* __restrict__ mean_rows,
                                           const __half* __restrict__ codes,
                                           float* __restrict__ scores,
                                           const int32_t* __restrict__ pos_ptr,
                                           int top_k) {
    const int n_tiles = pos_ptr ? *pos_ptr / 32 + 1 : gridDim.x + 40;
    if (n_tiles <= 40 + top_k) return;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float keys[8];
    for (int tile = blockIdx.x + 8; tile < n_tiles - 32; tile += gridDim.x) {
        const int key_row = tile * 8 + wave;
        const float* mean_key = mean_rows + size_t(key_row) * 128;
        const __half* code = codes + size_t(key_row) * 64;
        // Reuse one lane's six key components across all query heads.
        float m[4], z[2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) m[i] = mean_key[lane + i * 32];
        #pragma unroll
        for (int i = 0; i < 2; ++i) z[i] = __half2float(code[lane + i * 32]);
        float score = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                dot = fmaf(__half2float(query[h * 128 + lane + i * 32]), m[i], dot);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                dot = fmaf(q_proj[h * 64 + lane + i * 32], z[i], dot);
            score += fmaxf(0.0f, wave32_sum(dot));
        }
        if (!lane) keys[wave] = score;
        __syncthreads();
        if (threadIdx.x == 0) {
            float best = keys[0];
            #pragma unroll
            for (int k = 1; k < 8; ++k) best = fmaxf(best, keys[k]);
            scores[tile] = best;
        }
        if (size_t(tile) + size_t(gridDim.x) < size_t(n_tiles - 32)) __syncthreads();
    }
}

__device__ __forceinline__ void bitonic_sort_i32_asc(int32_t* s, int n, int tid);

// Decode breaks equal scores by wave, then bit-reversed lane (the XOR
// reduction starts at offset 16), then the lane's ascending scan index.
__device__ __forceinline__ unsigned decode_tie_order(unsigned i) {
    return ((i & 224u) << 8) | ((__builtin_bitreverse32(i) >> 27) << 8) | (i >> 8);
}

// Each wave ranks one item at a time. The compacted array can arrive in
// any order because both the score and the original tie order are compared.
template<bool LowId = false>
__device__ __forceinline__ void rank_decode_tiles(
    const float* scores, const int* indices, int size, int count, int* selected) {
    const int lane = threadIdx.x % 32;
    for (int i = threadIdx.x / 32; i < size; i += 8) {
        const int id = indices ? indices[i] : i;
        const float score = scores[id];
        const unsigned order = LowId ? unsigned(id) : decode_tie_order(id);
        int rank = 0;
        for (int j = lane; j < size; j += 32) {
            const int other = indices ? indices[j] : j;
            const float value = scores[other];
            rank += value > score || (value == score && (LowId ? unsigned(other) : decode_tie_order(other)) < order);
        }
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1) rank += __shfl_xor(rank, delta, 32);
        if (!lane && rank < count) selected[rank] = id;
    }
}

// TWX scores are nonnegative. Find a prefix of the IEEE bits that keeps
// all top candidates and at most 256 items, refining only the cutoff bin.
// Fall back to the original reduction if a large tie straddles the cutoff.
template<bool LowId = false>
__device__ __forceinline__ bool compact_decode_tiles(
    const float* scores, int size, int count, int* selected) {
    __shared__ int hist[8][32], indices[256], used;
    const int tid = threadIdx.x, lane = tid % 32;
    unsigned cutoff = 0;
    int keep = size;
    #pragma unroll 1
    for (int shift = 30; shift >= 0 && keep > 256; shift -= 5) {
        hist[tid / 32][lane] = 0;
        __syncthreads();
        for (int i = tid; i < size; i += 256) {
            unsigned bits = __float_as_uint(scores[i]);
            if (bits >= cutoff) atomicAdd(&hist[tid / 32][min(31u, (bits - cutoff) >> shift)], 1);
        }
        __syncthreads();
        int bin = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bin += hist[w][lane];
        int suffix = bin;
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int v = __shfl_down(suffix, d, 32);
            if (lane + d < 32) suffix += v;
        }
        const int digit = __builtin_ctz(unsigned(__ballot(suffix >= count && suffix - bin < count)));
        cutoff += unsigned(digit) << shift;
        keep = __shfl(suffix, digit, 32);
        __syncthreads();
    }
    if (keep > 256) return false;
    if (!tid) used = 0;
    __syncthreads();
    for (int i = tid; i < size; i += 256)
        if (__float_as_uint(scores[i]) >= cutoff) indices[atomicAdd(&used, 1)] = i;
    __syncthreads();
    rank_decode_tiles<LowId>(scores, indices, keep, count, selected);
    return true;
}

// Select the compressed-score candidate tiles for Twindex stage two. Unlike the
// final sparse tile list this is a compact middle-only list (capacity 256).
// Tile granularity is deliberate: this engine's sparse attention budget is
// itself tile-granular, and rescoring all eight rows of a candidate tile makes
// the second stage exact for that tile.
template<bool Prefill = false>
__global__ void qsa_twx_select_candidates_kernel(float* __restrict__ scores,
                                                 int32_t* __restrict__ candidates,
                                                 int n_tiles, int cand_count,
                                                 const int32_t* __restrict__ pos_ptr) {
    if (pos_ptr) n_tiles = *pos_ptr / 32 + 1;
    const int end = n_tiles - 32;
    if (end <= 8 || cand_count <= 0) return;
    cand_count = min(cand_count, end - 8);
    __shared__ int32_t sel[256];
    // Lane ownership is fixed throughout selection. Keep rescans in
    // LDS for up to 256K context, retaining the legacy reduction ties.
    extern __shared__ float local_scores[];
    if (end <= 8192) {
        for (int i = 8 + threadIdx.x; i < end; i += blockDim.x) local_scores[i] = scores[i];
        if constexpr (!Prefill) {
            if (!pos_ptr) {
                __syncthreads();
                if (compact_decode_tiles(local_scores + 8, end - 8, cand_count, sel)) {
                    __syncthreads();
                    if (int(threadIdx.x) < cand_count) candidates[threadIdx.x] = 8 + sel[threadIdx.x];
                    return;
                }
            }
        }
        qsa_select_tiles_wave32<Prefill>(local_scores, 8, end, cand_count, -1.0f, sel);
    } else {
        qsa_select_tiles_wave32<Prefill>(scores, 8, end, cand_count, -1.0f, sel);
    }
    __syncthreads();
    if constexpr (Prefill) bitonic_sort_i32_asc(sel, cand_count, threadIdx.x);
    for (int i = threadIdx.x; i < cand_count; i += blockDim.x) candidates[i] = sel[i];
}

// Helper-only selection. Keep the full 1M score array in local memory.
// Refine the cutoff in parallel, retaining the original reduction on large ties.
template<bool Prefill>
__global__ void qsa_twx_helper_select_kernel(float* scores, int32_t* ids, int tiles, int count) {
    __shared__ int selected[256];
    const int tid = threadIdx.x;
    if (compact_decode_tiles<Prefill>(scores + 8, tiles - 40, count, selected)) {
        __syncthreads();
        if (tid < count) selected[tid] += 8;
    } else {
        __syncthreads();
        qsa_select_tiles_wave32<Prefill>(scores, 8, tiles - 32, count, -1.0f, selected);
    }
    __syncthreads();
    if constexpr (Prefill) bitonic_sort_i32_asc(selected, count, tid);
    if (tid < count) ids[tid] = selected[tid];
}

// Exact native-indexer rescoring of compressed candidates. One wave handles one
// candidate tile and scans its eight pooled 4-token rows.
__global__ void qsa_twx_rescore_candidates_kernel(const __half* __restrict__ query,
                                                  const __half* __restrict__ cache,
                                                  const int32_t* __restrict__ candidates,
                                                  float* __restrict__ exact_scores,
                                                  int cand_count) {
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int idx = blockIdx.x * 8 + wave;
    if (idx >= cand_count) return;
    const int tile = candidates[idx];
    float best = -1e30f;
    for (int kr = 0; kr < 8; ++kr) {
        const __half* key = cache + (size_t(tile) * 8 + kr) * 128;
        float sum = 0.0f;
        for (int h = 0; h < 4; ++h) {
            float dot = 0.0f;
            for (int c = lane; c < 128; c += 32)
                dot = fmaf(__half2float(query[h * 128 + c]), __half2float(key[c]), dot);
            sum += fmaxf(0.0f, wave32_sum(dot));
        }
        best = fmaxf(best, sum);
    }
    if (!lane) exact_scores[idx] = best;
}

// Final Twindex tile list: sink/local pinning matches the plain indexer path,
// while the middle Top-K is exact-rescored only inside the compressed candidate set.
template<bool Prefill = false>
__global__ void qsa_twx_select_final_kernel(float* __restrict__ exact_scores,
                                            const int32_t* __restrict__ candidates,
                                            int32_t* __restrict__ ids,
                                            int n_tiles, int top_k, int cand_count,
                                            const int32_t* __restrict__ pos_ptr) {
    if (pos_ptr) n_tiles = *pos_ptr / 32 + 1;
    const int tid = threadIdx.x;
    if (n_tiles <= 40 + top_k) {
        if (tid < n_tiles) ids[tid] = tid;
        return;
    }
    if (tid < 8) ids[tid] = tid;
    if (tid < 32) ids[8 + top_k + tid] = n_tiles - 32 + tid;
    __shared__ int32_t sel[kMaxSparseTiles];
    if (!Prefill && !pos_ptr && top_k <= cand_count && cand_count <= 256) {
        __shared__ float local[256];
        if (tid < cand_count) local[tid] = exact_scores[tid];
        __syncthreads();
        rank_decode_tiles(local, nullptr, cand_count, top_k, sel);
    } else {
        qsa_select_tiles_wave32<Prefill>(exact_scores, 0, cand_count, top_k, -1e30f, sel);
    }
    bitonic_sort_i32_asc(sel, top_k, tid);
    for (int i = tid; i < top_k; i += blockDim.x) ids[8 + i] = candidates[sel[i]];
}

// Ascending bitonic sort of s[0..n) in LDS (n <= 256). The caller must have all
// s[0..n) writes visible before entering; s[n..npad) is padded internally.
__device__ __forceinline__ void bitonic_sort_i32_asc(int32_t* s, int n, int tid) {
    int npad = 1;
    while (npad < n) npad <<= 1;
    for (int i = n + tid; i < npad; i += blockDim.x) s[i] = 0x7fffffff;
    __syncthreads();
    for (int size = 2; size <= npad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < npad; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = ((i & size) == 0);
                    const int32_t a = s[i], b = s[j];
                    if ((a > b) == up) { s[i] = b; s[j] = a; }
                }
            }
            __syncthreads();
        }
    }
}

template<bool WaveTopK>
__device__ __forceinline__ void decode_select_tiles_impl(float* scores, int32_t* ids, int n_tiles,
                                                         int top_k, int sort_asc) {
    const int tid = threadIdx.x;
    if (n_tiles <= 40 + top_k) {
        if (tid < n_tiles) ids[tid] = tid;
        return;
    }
    if (tid < 8) ids[tid] = tid;
    if (tid < 32) ids[8 + top_k + tid] = n_tiles - 32 + tid;
    __shared__ int winners[8];
    // Selected tile ids land in disjoint index ranges (sinks < middle < local
    // window), so sorting just the top-K middle segment makes the emitted list
    // fully ascending -> monotonic KV cache reads in the sparse split-K kernel.
    __shared__ int32_t s_sel[kMaxSparseTiles];
    if constexpr (WaveTopK) {
        qsa_select_tiles_wave32(scores, 8, n_tiles - 32, top_k, -1.0f, s_sel);
    } else {
        for (int k = 0; k < top_k; ++k) {
            int best = -1;
            float value = -1;
            for (int t = 8 + tid; t < n_tiles - 32; t += 256) {
                if (scores[t] > value) { best = t; value = scores[t]; }
            }
            for (int offset = 16; offset; offset >>= 1) {
                const float v = __shfl_down(value, offset, 32);
                const int t = __shfl_down(best, offset, 32);
                if (v > value) { best = t; value = v; }
            }
            if (!(tid & 31)) winners[tid / 32] = best;
            __syncthreads();
            if (!tid) {
                for (int w = 0; w < 8; ++w) {
                    const int t = winners[w];
                    if (t >= 0 && scores[t] > value) { best = t; value = scores[t]; }
                }
                s_sel[k] = (best >= 0) ? best : 0;
                if (best >= 0) scores[best] = -1;
            }
            __syncthreads();
        }
    }

    if (sort_asc) bitonic_sort_i32_asc(s_sel, top_k, tid);
    else if constexpr (WaveTopK) __syncthreads();
    for (int i = tid; i < top_k; i += 256) ids[8 + i] = s_sel[i];
}

template<bool WaveTopK>
__global__ void decode_select_tiles(float* scores, int32_t* ids, int n_tiles, int top_k, int sort_asc,
                                    const int32_t* pos_ptr) {
    if (pos_ptr) n_tiles = *pos_ptr / 32 + 1;
    decode_select_tiles_impl<WaveTopK>(scores, ids, n_tiles, top_k, sort_asc);
}

template<bool WaveTopK>
__global__ void decode_select_tiles_batched(float* scores, int score_stride, int32_t* ids, int ids_stride,
                                            const int32_t* pos_arr, int top_k, int sort_asc) {
    const int node = blockIdx.x;
    const int n_tiles = pos_arr[node] / 32 + 1;
    decode_select_tiles_impl<WaveTopK>(scores + size_t(node) * score_stride,
                                       ids + size_t(node) * ids_stride,
                                       n_tiles, top_k, sort_asc);
}

__global__ void decode_tile_scores_batched(const __half* queries, const __half* cache, float* scores,
                                           int score_stride, const int32_t* pos_arr, int N, int top_k) {
    int max_tiles = 0;
    for (int n = 0; n < N; ++n) max_tiles = max(max_tiles, pos_arr[n] / 32 + 1);
    if (max_tiles <= 40 + top_k) return;
    const int max_end = max_tiles - 32;
    if (int(blockIdx.x) + 8 >= max_end) return;

    extern __shared__ unsigned char batch_smem[];
    float* keys = reinterpret_cast<float*>(batch_smem);
    __half* s_query = reinterpret_cast<__half*>(batch_smem + size_t(N) * 8 * sizeof(float));
    const int tid = threadIdx.x;
    const int wave = tid / 32, lane = tid % 32;
    for (int i = tid; i < N * 4 * 128; i += int(blockDim.x)) s_query[i] = queries[i];
    __syncthreads();

    for (int tile = int(blockIdx.x) + 8; tile < max_end; tile += int(gridDim.x)) {
        const __half* key = cache + (size_t(tile) * 8 + wave) * 128;
        __half keyv[4];
        #pragma unroll
        for (int ci = 0; ci < 4; ++ci) keyv[ci] = key[lane + ci * 32];
        for (int n = 0; n < N; ++n) {
            const int n_tiles = pos_arr[n] / 32 + 1;
            if (tile >= n_tiles - 32) continue;
            const __half* query = s_query + n * 4 * 128;
            float score = 0;
            for (int h = 0; h < 4; ++h) {
                float dot = 0;
                #pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    const int c = lane + ci * 32;
                    dot = fmaf(__half2float(query[h * 128 + c]), __half2float(keyv[ci]), dot);
                }
                score += fmaxf(0, wave32_sum(dot));
            }
            if (!lane) keys[wave * N + n] = score;
        }
        __syncthreads();
        if (tid < N) {
            const int n_tiles = pos_arr[tid] / 32 + 1;
            if (tile < n_tiles - 32) {
                float best = keys[tid];
                #pragma unroll
                for (int w = 1; w < 8; ++w) best = fmaxf(best, keys[w * N + tid]);
                scores[size_t(tid) * score_stride + tile] = best;
            }
        }
        __syncthreads();
    }
}

template<bool Sparse, bool DynamicTiles = false>
__global__ void qsa_decode_splitk_q8_kernel(
    const __half* __restrict__ q_fp16,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head, int n_kv, int hd, const int32_t* __restrict__ pos_ptr, int max_seq, float scale, const int32_t* tile_ids, int active) {
    constexpr int kTileKV = 8;
    const int kvh   = blockIdx.x;
    const int split = blockIdx.y;
    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gqa   = n_head / n_kv;
    const int qh    = kvh * gqa + wave;
    const int seq_len = (*pos_ptr) + 1;

    if constexpr (DynamicTiles) active = min((seq_len + 31) / 32, 40 + active);
    const int length = Sparse ? active * 32 : seq_len;
    const int chunk = (length + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int s_beg = split * chunk;
    const int s_end = min(length, s_beg + chunk);

    const size_t ml_idx = static_cast<size_t>(split) * n_head + qh;
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ int8_t s_k[kTileKV][256];
    __shared__ int8_t s_v[kTileKV][256];
    __shared__ float  s_ks[kTileKV][8];
    __shared__ float  s_vs[kTileKV][8];

    const __half* q_ptr  = q_fp16 + static_cast<size_t>(qh) * hd;
    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;

    float qf[8], o_reg[8];
    const int vec_off = lane * 8;
    const int blk     = lane >> 2; // 4 lanes = 32 elements = 1 exact Q8 block!
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    float q_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = __half2float(q_h[i]) * scale;
        q_amax = fmaxf(q_amax, fabsf(qf[i]));
        o_reg[i] = 0.0f;
    }
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
    const float q_d   = q_amax * (1.0f / 127.0f);
    const float q_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    auto pack4_i8 = [&](float a, float b, float c, float d) -> int32_t {
        uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * q_inv)))));
        uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * q_inv)))));
        uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * q_inv)))));
        uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * q_inv)))));
        return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };
    const int32_t q_i0 = pack4_i8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q_i1 = pack4_i8(qf[4], qf[5], qf[6], qf[7]);

    float m = -1e30f, l = 0.0f;
    const int tid = threadIdx.x; // 0..383

    // Zero-dequant raw INT8 global->LDS copy + hardware v_dot4_i32_i8 (sdot4) Q*K!
    for (int s0 = s_beg; s0 < s_end;) {
        const int pos0 = Sparse ? tile_ids[s0 >> 5] * 32 + (s0 & 31) : s0;
        int step = min(kTileKV, s_end - s0);
        if constexpr (Sparse) step = min(step, 32 - (s0 & 31));
        s0 += step;
        const int n_kv_tile = min(step, seq_len - pos0);
        if (n_kv_tile <= 0) continue;
        for (int idx = tid; idx < n_kv_tile * 32; idx += int(blockDim.x)) {
            const int is_v = idx & 1;
            const int v_idx = idx >> 1;
            const int ti = v_idx >> 4;
            const int c16 = (v_idx & 15) << 4;
            const size_t pos = static_cast<size_t>(pos0 + ti);
            if (is_v == 0) {
                *reinterpret_cast<uint4*>(&s_k[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(kq_base + pos * hd + c16));
                if ((c16 & 31) == 0) s_ks[ti][c16 >> 5] = __half2float(ks_base[pos * 8 + (c16 >> 5)]);
            } else {
                *reinterpret_cast<uint4*>(&s_v[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(vq_base + pos * hd + c16));
                if ((c16 & 31) == 0) s_vs[ti][c16 >> 5] = __half2float(vs_base[pos * 8 + (c16 >> 5)]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_k[ti][vec_off]);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_v[ti][vec_off]);
            int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0, true, static_cast<int32_t>(k_u2.x), 0, false);
            dot_i = __builtin_amdgcn_sudot4(true, q_i1, true, static_cast<int32_t>(k_u2.y), dot_i, false);
            const float score = wave32_sum(float(dot_i) * (q_d * s_ks[ti][blk]));
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            const float pv = p * s_vs[ti][blk];
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(pv, float(v_i8[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    float* po_ptr = part_o + ml_idx * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) po_ptr[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

// ---- Tree-verify single-pass QSA -------------------------------------------
// One launch covers every tree node: the batched append writes each node's
// transformed K/V into a per-node ancestor table (same math as the ring
// append), and the attention kernel gathers committed rows below base_pos
// plus that node's ancestors via anc_map[node][pos - base_pos] — producing
// the identical byte stream the DFS re-append scratch ring provided, so the
// split partials and merged outputs are bit-identical to the per-node decode
// kernel sequence it replaces.

__global__ void qsa_q_norm_rope_tree_kernel(
    const float* __restrict__ q_full,   // [N][n_head, 2*hd]
    const float* __restrict__ q_norm,
    __half* __restrict__ q_out_fp16,    // [N][n_head, hd]
    int n_head, int head_dim, int n_rot,
    const int32_t* __restrict__ pos_arr, // [N]
    float freq_base, float eps) {
    const int pos = pos_arr[blockIdx.y];
    const int h   = blockIdx.x;
    const int lane = threadIdx.x;
    const float* in_row = q_full + (static_cast<size_t>(blockIdx.y) * n_head + h) * (2 * head_dim);
    __half* out_row = q_out_fp16 + (static_cast<size_t>(blockIdx.y) * n_head + h) * head_dim;
    rms_norm_and_neox_rope_row(in_row, q_norm, out_row, head_dim, n_rot, pos, freq_base, eps, lane);
}

__global__ void qsa_k_norm_rope_append_tree_kernel(
    const float* __restrict__ k_raw,  // [N][n_kv, hd]
    const float* __restrict__ v_raw,  // [N][n_kv, hd]
    const float* __restrict__ k_norm,
    __half* __restrict__ anc_k,       // [N][n_kv, hd]
    __half* __restrict__ anc_v,       // [N][n_kv, hd]
    int n_kv, int head_dim, int n_rot,
    const int32_t* __restrict__ pos_arr, // [N]
    float freq_base, float eps) {
    const int node = blockIdx.y;
    const int pos  = pos_arr[node];
    const int kvh  = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t src = (static_cast<size_t>(node) * n_kv + kvh) * head_dim;
    const float* k_in = k_raw + src;
    const float* v_in = v_raw + src;
    __half* k_dst = anc_k + src;
    __half* v_dst = anc_v + src;
    rms_norm_and_neox_rope_row(k_in, k_norm, k_dst, head_dim, n_rot, pos, freq_base, eps, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < head_dim) v_dst[c] = __float2half(v_in[c]);
    }
}

__global__ void qsa_k_norm_rope_append_tree_q8_kernel(
    const float* __restrict__ k_raw,  // [N][n_kv, hd]
    const float* __restrict__ v_raw,  // [N][n_kv, hd]
    const float* __restrict__ k_norm,
    int8_t* __restrict__ anc_k,       // [N][n_kv, hd]
    __half* __restrict__ anc_ks,      // [N][n_kv, hd/32]
    int8_t* __restrict__ anc_v,       // [N][n_kv, hd]
    __half* __restrict__ anc_vs,      // [N][n_kv, hd/32]
    int n_kv, int hd, int n_rot,
    const int32_t* __restrict__ pos_arr, // [N]
    float freq_base, float eps) {
    const int node = blockIdx.y;
    const int pos  = pos_arr[node];
    const int kvh  = blockIdx.x;
    const int lane = threadIdx.x;
    const float* kin = k_raw + (static_cast<size_t>(node) * n_kv + kvh) * hd;
    const float* vin = v_raw + (static_cast<size_t>(node) * n_kv + kvh) * hd;

    float kv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float x = kin[b * 32 + lane];
        kv[b] = x;
        sq = fmaf(x, x, sq);
    }
    const float inv_rms = rsqrtf(wave32_sum(sq) / float(hd) + eps);
    #pragma unroll
    for (int b = 0; b < 8; ++b) kv[b] *= inv_rms * k_norm[b * 32 + lane];

    if (n_rot == 64) {
        const float theta = float(pos) * powf(freq_base, -2.0f * float(lane) / float(n_rot));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = kv[0], x1 = kv[1];
        kv[0] = x0 * c - x1 * s;
        kv[1] = x1 * c + x0 * s;
    }

    const size_t row = static_cast<size_t>(node) * n_kv + kvh;
    int8_t* kq_dst = anc_k + row * hd;
    __half* ks_dst = anc_ks + row * 8;
    int8_t* vq_dst = anc_v + row * hd;
    __half* vs_dst = anc_vs + row * 8;

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float ka = wave32_max(fabsf(kv[b]));
        const float kd = ka / 127.0f;
        const __half kd_h = __float2half(kd);
        const float kdf = __half2float(kd_h);
        const float kinv = (kdf > 0.0f) ? (1.0f / kdf) : 0.0f;
        int kq = __float2int_rn(kv[b] * kinv);
        kq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, kq)));
        if (lane == 0) ks_dst[b] = kd_h;

        const float vv = vin[b * 32 + lane];
        const float va = wave32_max(fabsf(vv));
        const float vd = va / 127.0f;
        const __half vd_h = __float2half(vd);
        const float vdf = __half2float(vd_h);
        const float vinv = (vdf > 0.0f) ? (1.0f / vdf) : 0.0f;
        int vq = __float2int_rn(vv * vinv);
        vq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, vq)));
        if (lane == 0) vs_dst[b] = vd_h;
    }
}

// FP16 KV: grid (n_kv, N, kQsaDecodeSplits).
__global__ void qsa_tree_attn_kernel(
    const __half* __restrict__ q_fp16,   // [N][n_head, hd]
    const __half* __restrict__ k_cache,  // committed ring
    const __half* __restrict__ v_cache,
    const __half* __restrict__ anc_k,    // [N][n_kv, hd]
    const __half* __restrict__ anc_v,    // [N][n_kv, hd]
    const int32_t* __restrict__ anc_map, // [N][anc_stride] node at depth d
    int anc_stride, int base_pos,
    float* __restrict__ part_o,          // [N][splits, n_head, hd]
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head, int n_kv, int head_dim,
    const int32_t* __restrict__ pos_arr, // [N]
    int max_seq, float scale) {
    if (base_pos < 0) base_pos = pos_arr[0];
    constexpr int kTileKV = 8;
    const int node    = blockIdx.y;
    const int seq_len = pos_arr[node] + 1;
    const int kvh     = blockIdx.x;
    const int split   = blockIdx.z;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gqa     = n_head / n_kv;
    const int qh      = kvh * gqa + wave;

    const int chunk = (seq_len + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int t_beg = split * chunk;
    const int t_end = min(seq_len, t_beg + chunk);

    const size_t ml_idx = (static_cast<size_t>(node) * kQsaDecodeSplits + split) * n_head + qh;
    float* po_ptr = part_o + ml_idx * head_dim + lane * 8;

    if (t_beg >= t_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(node) * n_head + qh) * head_dim;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * head_dim;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * head_dim;
    const int32_t* anc_row = anc_map + static_cast<size_t>(node) * anc_stride;

    float q_reg[8], o_reg[8];
    const int vec_off = lane * 8;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __half2float(q_h[i]) * scale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x;

    for (int s0 = t_beg; s0 < t_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, t_end - s0);
        for (int idx = tid; idx < n_kv_tile * 64; idx += blockDim.x) {
            const int is_v  = idx & 1;
            const int v_idx = idx >> 1;
            const int ti    = v_idx >> 5;
            const int c     = v_idx & 31;
            const int p     = s0 + ti;
            if (is_v == 0) {
                const __half* src = (p < base_pos)
                    ? k_base + static_cast<size_t>(p) * head_dim
                    : anc_k + (static_cast<size_t>(anc_row[p - base_pos]) * n_kv + kvh) * head_dim;
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(src) + c);
            } else {
                const __half* src = (p < base_pos)
                    ? v_base + static_cast<size_t>(p) * head_dim
                    : anc_v + (static_cast<size_t>(anc_row[p - base_pos]) * n_kv + kvh) * head_dim;
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(src) + c);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);

            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) po_ptr[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

// INT8 KV: grid (n_kv, N, kQsaDecodeSplits).
__global__ void qsa_tree_attn_q8_kernel(
    const __half* __restrict__ q_fp16,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    const int8_t* __restrict__ anc_k,   // [N][n_kv, hd]
    const __half* __restrict__ anc_ks,  // [N][n_kv, hd/32]
    const int8_t* __restrict__ anc_v,
    const __half* __restrict__ anc_vs,
    const int32_t* __restrict__ anc_map,
    int anc_stride, int base_pos,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head, int n_kv, int hd,
    const int32_t* __restrict__ pos_arr,
    int max_seq, float scale) {
    if (base_pos < 0) base_pos = pos_arr[0];
    constexpr int kTileKV = 8;
    const int node    = blockIdx.y;
    const int kvh     = blockIdx.x;
    const int split   = blockIdx.z;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gqa     = n_head / n_kv;
    const int qh      = kvh * gqa + wave;
    const int seq_len = pos_arr[node] + 1;

    const int length = seq_len;
    const int chunk = (length + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int s_beg = split * chunk;
    const int s_end = min(length, s_beg + chunk);

    const size_t ml_idx = (static_cast<size_t>(node) * kQsaDecodeSplits + split) * n_head + qh;
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ int8_t s_k[kTileKV][256];
    __shared__ int8_t s_v[kTileKV][256];
    __shared__ float  s_ks[kTileKV][8];
    __shared__ float  s_vs[kTileKV][8];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(node) * n_head + qh) * hd;
    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int32_t* anc_row = anc_map + static_cast<size_t>(node) * anc_stride;

    float qf[8], o_reg[8];
    const int vec_off = lane * 8;
    const int blk     = lane >> 2;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    float q_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = __half2float(q_h[i]) * scale;
        q_amax = fmaxf(q_amax, fabsf(qf[i]));
        o_reg[i] = 0.0f;
    }
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
    const float q_d   = q_amax * (1.0f / 127.0f);
    const float q_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    auto pack4_i8 = [&](float a, float b, float c, float d) -> int32_t {
        uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * q_inv)))));
        uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * q_inv)))));
        uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * q_inv)))));
        uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * q_inv)))));
        return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };
    const int32_t q_i0 = pack4_i8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q_i1 = pack4_i8(qf[4], qf[5], qf[6], qf[7]);

    float m = -1e30f, l = 0.0f;
    const int tid = threadIdx.x;

    for (int s0 = s_beg; s0 < s_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, s_end - s0);
        for (int idx = tid; idx < n_kv_tile * 32; idx += int(blockDim.x)) {
            const int is_v = idx & 1;
            const int v_idx = idx >> 1;
            const int ti = v_idx >> 4;
            const int c16 = (v_idx & 15) << 4;
            const size_t p = static_cast<size_t>(s0 + ti);
            const int8_t* src;
            const __half* srcs;
            if (p < static_cast<size_t>(base_pos)) {
                if (is_v == 0) {
                    src  = kq_base + p * hd;
                    srcs = ks_base + p * 8;
                } else {
                    src  = vq_base + p * hd;
                    srcs = vs_base + p * 8;
                }
            } else {
                const size_t arow = static_cast<size_t>(anc_row[p - base_pos]) * n_kv + kvh;
                if (is_v == 0) {
                    src  = anc_k  + arow * hd;
                    srcs = anc_ks + arow * 8;
                } else {
                    src  = anc_v  + arow * hd;
                    srcs = anc_vs + arow * 8;
                }
            }
            if (is_v == 0) {
                *reinterpret_cast<uint4*>(&s_k[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(src + c16));
                if ((c16 & 31) == 0) s_ks[ti][c16 >> 5] = __half2float(srcs[c16 >> 5]);
            } else {
                *reinterpret_cast<uint4*>(&s_v[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(src + c16));
                if ((c16 & 31) == 0) s_vs[ti][c16 >> 5] = __half2float(srcs[c16 >> 5]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_k[ti][vec_off]);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_v[ti][vec_off]);
            int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0, true, static_cast<int32_t>(k_u2.x), 0, false);
            dot_i = __builtin_amdgcn_sudot4(true, q_i1, true, static_cast<int32_t>(k_u2.y), dot_i, false);
            const float score = wave32_sum(float(dot_i) * (q_d * s_ks[ti][blk]));
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            const float pv = p * s_vs[ti][blk];
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(pv, float(v_i8[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    float* po_ptr = part_o + ml_idx * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) po_ptr[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

// INT8 KV sparse tree attention: grid (n_kv, N, kQsaDecodeSplits).
// The logical position stream exactly matches the single-token sparse decode
// kernel (tile-list order, tile-boundary chunks, ascending positions). Only the
// physical KV source is tree-aware: committed rows below base_pos come from the
// ring, while rows on the node's ancestor path come from the per-node table.
__global__ void qsa_tree_attn_q8_sparse_kernel(
    const __half* __restrict__ q_fp16,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    const int8_t* __restrict__ anc_k,
    const __half* __restrict__ anc_ks,
    const int8_t* __restrict__ anc_v,
    const __half* __restrict__ anc_vs,
    const int32_t* __restrict__ anc_map,
    int anc_stride, int base_pos,
    const int32_t* __restrict__ tile_ids,  // [N][kMaxSparseTiles]
    int tile_stride, int top_k_tiles, int sparse_threshold,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head, int n_kv, int hd,
    const int32_t* __restrict__ pos_arr,
    int max_seq, float scale) {
    if (base_pos < 0) base_pos = pos_arr[0];
    constexpr int kTileKV = 8;
    const int node    = blockIdx.y;
    const int kvh     = blockIdx.x;
    const int split   = blockIdx.z;
    const int wave    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gqa     = n_head / n_kv;
    const int qh      = kvh * gqa + wave;
    const int seq_len = pos_arr[node] + 1;
    const int n_tiles = pos_arr[node] / 32 + 1;
    const bool sparse = seq_len > sparse_threshold;
    const int active  = min(n_tiles, 40 + top_k_tiles);

    const int length = sparse ? active * 32 : seq_len;
    const int chunk = (length + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int s_beg = split * chunk;
    const int s_end = min(length, s_beg + chunk);

    const size_t ml_idx = (static_cast<size_t>(node) * kQsaDecodeSplits + split) * n_head + qh;
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ int8_t s_k[kTileKV][256];
    __shared__ int8_t s_v[kTileKV][256];
    __shared__ float  s_ks[kTileKV][8];
    __shared__ float  s_vs[kTileKV][8];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(node) * n_head + qh) * hd;
    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int32_t* anc_row = anc_map + static_cast<size_t>(node) * anc_stride;
    const int32_t* tiles = tile_ids + static_cast<size_t>(node) * tile_stride;

    float qf[8], o_reg[8];
    const int vec_off = lane * 8;
    const int blk     = lane >> 2;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    float q_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = __half2float(q_h[i]) * scale;
        q_amax = fmaxf(q_amax, fabsf(qf[i]));
        o_reg[i] = 0.0f;
    }
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
    const float q_d   = q_amax * (1.0f / 127.0f);
    const float q_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    auto pack4_i8 = [&](float a, float b, float c, float d) -> int32_t {
        uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * q_inv)))));
        uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * q_inv)))));
        uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * q_inv)))));
        uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * q_inv)))));
        return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };
    const int32_t q_i0 = pack4_i8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q_i1 = pack4_i8(qf[4], qf[5], qf[6], qf[7]);

    float m = -1e30f, l = 0.0f;
    const int tid = threadIdx.x;

    for (int s0 = s_beg; s0 < s_end;) {
        const int pos0 = sparse ? tiles[s0 >> 5] * 32 + (s0 & 31) : s0;
        int step = min(kTileKV, s_end - s0);
        if (sparse) step = min(step, 32 - (s0 & 31));
        s0 += step;
        const int n_kv_tile = min(step, seq_len - pos0);
        if (n_kv_tile <= 0) continue;
        for (int idx = tid; idx < n_kv_tile * 32; idx += int(blockDim.x)) {
            const int is_v = idx & 1;
            const int v_idx = idx >> 1;
            const int ti = v_idx >> 4;
            const int c16 = (v_idx & 15) << 4;
            const size_t p = static_cast<size_t>(pos0 + ti);
            const int8_t* src;
            const __half* srcs;
            if (p < static_cast<size_t>(base_pos)) {
                if (is_v == 0) {
                    src  = kq_base + p * hd;
                    srcs = ks_base + p * 8;
                } else {
                    src  = vq_base + p * hd;
                    srcs = vs_base + p * 8;
                }
            } else {
                const size_t arow = static_cast<size_t>(anc_row[p - base_pos]) * n_kv + kvh;
                if (is_v == 0) {
                    src  = anc_k  + arow * hd;
                    srcs = anc_ks + arow * 8;
                } else {
                    src  = anc_v  + arow * hd;
                    srcs = anc_vs + arow * 8;
                }
            }
            if (is_v == 0) {
                *reinterpret_cast<uint4*>(&s_k[ti][c16]) = *reinterpret_cast<const uint4*>(src + c16);
                if ((c16 & 31) == 0) s_ks[ti][c16 >> 5] = __half2float(srcs[c16 >> 5]);
            } else {
                *reinterpret_cast<uint4*>(&s_v[ti][c16]) = *reinterpret_cast<const uint4*>(src + c16);
                if ((c16 & 31) == 0) s_vs[ti][c16 >> 5] = __half2float(srcs[c16 >> 5]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_k[ti][vec_off]);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_v[ti][vec_off]);
            int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0, true, static_cast<int32_t>(k_u2.x), 0, false);
            dot_i = __builtin_amdgcn_sudot4(true, q_i1, true, static_cast<int32_t>(k_u2.y), dot_i, false);
            const float score = wave32_sum(float(dot_i) * (q_d * s_ks[ti][blk]));
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            const float pv = p * s_vs[ti][blk];
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(pv, float(v_i8[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    float* po_ptr = part_o + ml_idx * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) po_ptr[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

// Indexer tree query rows. q_node_stride is 5*128 for fused [q|k] rows and
// 4*128 for split q-only rows; the K row is consumed only by pool commits.
__global__ void qsa_tree_idx_q_norm_rope_kernel(
    const float* __restrict__ qk_raw,
    const float* __restrict__ q_norm,
    __half* __restrict__ q_out_fp16,
    int q_node_stride, int n_rot, const int32_t* __restrict__ pos_arr,
    float freq_base, float eps) {
    const int node = blockIdx.y;
    const int h    = blockIdx.x;
    const int lane = threadIdx.x;
    const int pos  = pos_arr[node];
    const float* in_row = qk_raw + static_cast<size_t>(node) * q_node_stride + size_t(h) * 128;
    __half* out_row = q_out_fp16 + (static_cast<size_t>(node) * 4 + h) * 128;
    rms_norm_and_neox_rope_row(in_row, q_norm, out_row, 128, n_rot, pos, freq_base, eps, lane);
}

__global__ void qsa_tree_merge_gated_kernel(
    const float* __restrict__ part_o,   // [N][splits, n_head, hd]
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ q_full,   // [N][n_head, 2*hd]
    float* __restrict__ out_f32,        // [N][n_head, hd]
    int n_head, int head_dim) {
    const int node = blockIdx.y;
    const int qh   = blockIdx.x;
    const int lane = threadIdx.x;
    const int vec_off = lane * 8;
    const size_t base = static_cast<size_t>(node) * kQsaDecodeSplits * n_head + qh;

    float m_max = -1e30f;
    for (int s = 0; s < kQsaDecodeSplits; ++s) {
        const float ms = part_m[base + static_cast<size_t>(s) * n_head];
        if (ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < kQsaDecodeSplits; ++s) {
        const size_t idx = base + static_cast<size_t>(s) * n_head;
        const float ls = part_l[idx];
        if (ls <= 0.0f) continue;
        const float w = expf(part_m[idx] - m_max);
        l_tot += ls * w;
        const float* po = part_o + idx * head_dim + vec_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[i] = fmaf(w, po[i], o_acc[i]);
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float* gate_ptr = q_full + (static_cast<size_t>(node) * n_head + qh) * (2 * head_dim) + head_dim + vec_off;
    float* out_ptr = out_f32 + (static_cast<size_t>(node) * n_head + qh) * head_dim + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_ptr[i] = (o_acc[i] * inv_l) * sigmoid_f(gate_ptr[i]);
    }
}

} // namespace

void launch_qsa_k_norm_rope_append_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    int n_kv, int head_dim, int n_rot, const int32_t* pos_ptr,
    int max_seq, float freq_base, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_k_norm_rope_append_q8_kernel, dim3(n_kv), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_q8, k_sc, v_q8, v_sc, n_kv, head_dim, n_rot, pos_ptr, max_seq, freq_base, eps);
}

void launch_qsa_prefill_pool_keys(const float* raw, const float* norm, __half* cache,
                                  const int32_t* positions, int count, int stride, int n_rot,
                                  float base, float eps, hipStream_t stream) {
    prefill_pool_keys<<<(count + 6) / 4, 32, 0, stream>>>(
        raw, norm, cache, positions, count, stride, n_rot, base, eps);
}

void launch_qsa_decode_pool_key(const float* raw, const float* norm, __half* cache,
                                const int32_t* pos, int n_rot, float base, float eps, hipStream_t stream) {
    decode_pool_key<<<1, 32, 0, stream>>>(raw, norm, cache, pos, n_rot, base, eps);
}

// ---- Tree single-pass launchers --------------------------------------------
void launch_gdn_conv_silu_l2_tree(const float* conv_base, float* conv_stag, const float* qkv,
                                  const float* conv_w, float* h_out, const int32_t* parent,
                                  int C, int n_k_heads, int head_dim, float eps, int N, hipStream_t stream) {
    gdn_conv_silu_tree_kernel<<<dim3((C + 255) / 256), dim3(256), 0, stream>>>(
        conv_base, conv_stag, qkv, conv_w, h_out, parent, C, N);
    gdn_l2_norm_tree_kernel<<<dim3(2 * n_k_heads, N), dim3(32), 0, stream>>>(h_out, C, head_dim, eps);
}

void launch_gdn_step_out_norm_tree(
    const float* state_base, float* state_stag, const float* q, const float* k, const float* v,
    size_t q_str, size_t k_str, size_t v_str,
    const float* gate, const float* beta, const float* z, const float* ssm_norm,
    float* y_out, const int32_t* parent, int n_k_heads, int n_v_heads, int S, float eps,
    int N, hipStream_t stream) {
    gdn_step_tree_kernel<<<dim3(n_v_heads, S / 4), dim3(4 * 32), 0, stream>>>(
        state_base, state_stag, q, k, v, gate, beta, y_out, parent, q_str, k_str, v_str,
        n_k_heads, n_v_heads, N);
    gdn_out_norm_sigmoid_tree_kernel<<<dim3(n_v_heads, N), dim3(32), 0, stream>>>(
        y_out, z, ssm_norm, y_out, S, n_v_heads, eps);
}

void launch_gdn_tree_verify_prep(
    const float* conv_base, float* conv_stag, const float* qkv,
    const float* conv_w, float* h_expanded, const int32_t* parent,
    const float* W_alpha, const float* W_beta, const float* x_ab, int H,
    const float* dt_bias, const float* ssm_a,
    float* gate_out, float* beta_out, unsigned* done_ctr,
    int N, int C, int n_k_heads, int n_v_heads, float eps, hipStream_t stream) {
    const int row_blocks = (C / 128 + 7) / 8;
    const int ab_blocks  = N * n_v_heads;
    gdn_tree_verify_prep_kernel<<<dim3(row_blocks + ab_blocks), dim3(256), 0, stream>>>(
        conv_base, conv_stag, qkv, conv_w, h_expanded, parent,
        W_alpha, W_beta, x_ab, dt_bias, ssm_a, gate_out, beta_out, done_ctr,
        row_blocks, N, C, n_k_heads, n_v_heads, H, eps);
}

void launch_gdn_tree_step_norm(
    const float* state_base, float* state_stag, const float* q, const float* k, const float* v,
    size_t q_str, size_t k_str, size_t v_str,
    int qk_heads,
    const float* gate, const float* beta, const float* z, const float* ssm_norm,
    float* y_out, unsigned* done_ctr, const int32_t* parent,
    int n_k_heads, int n_v_heads, int S, float eps, int N, hipStream_t stream, __half* y_fp16) {
    gdn_tree_step_norm_kernel<<<dim3(n_v_heads, S / 4), dim3(4 * 32), 0, stream>>>(
        state_base, state_stag, q, k, v, q_str, k_str, v_str, qk_heads,
        gate, beta, z, ssm_norm, y_out, done_ctr, parent, n_k_heads, n_v_heads, N, eps, y_fp16);
}

void launch_qsa_q_norm_rope_tree(const float* q_full, const float* q_norm, __half* q_out_fp16,
                                 int n_head, int head_dim, int n_rot, const int32_t* pos_arr,
                                 float freq_base, float eps, int N, hipStream_t stream) {
    qsa_q_norm_rope_tree_kernel<<<dim3(n_head, N), dim3(32), 0, stream>>>(
        q_full, q_norm, q_out_fp16, n_head, head_dim, n_rot, pos_arr, freq_base, eps);
}

void launch_qsa_k_norm_rope_append_tree(const float* k_raw, const float* v_raw, const float* k_norm,
                                      __half* anc_k, __half* anc_v,
                                      int n_kv, int head_dim, int n_rot, const int32_t* pos_arr,
                                      float freq_base, float eps, int N, hipStream_t stream) {
    qsa_k_norm_rope_append_tree_kernel<<<dim3(n_kv, N), dim3(32), 0, stream>>>(
        k_raw, v_raw, k_norm, anc_k, anc_v, n_kv, head_dim, n_rot, pos_arr, freq_base, eps);
}

void launch_qsa_k_norm_rope_append_tree_q8(const float* k_raw, const float* v_raw, const float* k_norm,
                                         int8_t* anc_k, __half* anc_ks, int8_t* anc_v, __half* anc_vs,
                                         int n_kv, int head_dim, int n_rot, const int32_t* pos_arr,
                                         float freq_base, float eps, int N, hipStream_t stream) {
    qsa_k_norm_rope_append_tree_q8_kernel<<<dim3(n_kv, N), dim3(32), 0, stream>>>(
        k_raw, v_raw, k_norm, anc_k, anc_ks, anc_v, anc_vs, n_kv, head_dim, n_rot, pos_arr, freq_base, eps);
}

void launch_qsa_tree_attn(const __half* q_fp16, const float* q_full,
                          const __half* k_cache, const __half* v_cache,
                          const __half* anc_k, const __half* anc_v,
                          const int32_t* anc_map, int anc_stride, int base_pos,
                          float* part_o, float* part_m, float* part_l, float* out_f32,
                          int n_head, int n_kv, int head_dim, const int32_t* pos_arr,
                          int max_seq, float scale, int N, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    qsa_tree_attn_kernel<<<dim3(n_kv, N, kQsaDecodeSplits), dim3(gqa * 32), 0, stream>>>(
        q_fp16, k_cache, v_cache, anc_k, anc_v, anc_map, anc_stride, base_pos,
        part_o, part_m, part_l, n_head, n_kv, head_dim, pos_arr, max_seq, scale);
    qsa_tree_merge_gated_kernel<<<dim3(n_head, N), dim3(32), 0, stream>>>(
        part_o, part_m, part_l, q_full, out_f32, n_head, head_dim);
}

void launch_qsa_tree_attn_q8(const __half* q_fp16, const float* q_full,
                             const int8_t* k_q8, const __half* k_sc,
                             const int8_t* v_q8, const __half* v_sc,
                             const int8_t* anc_k, const __half* anc_ks,
                             const int8_t* anc_v, const __half* anc_vs,
                             const int32_t* anc_map, int anc_stride, int base_pos,
                             float* part_o, float* part_m, float* part_l, float* out_f32,
                             int n_head, int n_kv, int head_dim, const int32_t* pos_arr,
                             int max_seq, float scale, int N, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    qsa_tree_attn_q8_kernel<<<dim3(n_kv, N, kQsaDecodeSplits), dim3(gqa * 32), 0, stream>>>(
        q_fp16, k_q8, k_sc, v_q8, v_sc, anc_k, anc_ks, anc_v, anc_vs, anc_map, anc_stride, base_pos,
        part_o, part_m, part_l, n_head, n_kv, head_dim, pos_arr, max_seq, scale);
    qsa_tree_merge_gated_kernel<<<dim3(n_head, N), dim3(32), 0, stream>>>(
        part_o, part_m, part_l, q_full, out_f32, n_head, head_dim);
}

void launch_qsa_tree_attn_q8_sparse(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc,
    const int8_t* v_q8, const __half* v_sc,
    const int8_t* anc_k, const __half* anc_ks,
    const int8_t* anc_v, const __half* anc_vs,
    const int32_t* anc_map, int anc_stride, int base_pos,
    const int32_t* tile_ids, int tile_stride, int top_k_tiles, int sparse_threshold,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_arr,
    int max_seq, float scale, int N, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    qsa_tree_attn_q8_sparse_kernel<<<dim3(n_kv, N, kQsaDecodeSplits), dim3(gqa * 32), 0, stream>>>(
        q_fp16, k_q8, k_sc, v_q8, v_sc, anc_k, anc_ks, anc_v, anc_vs, anc_map, anc_stride, base_pos,
        tile_ids, tile_stride, top_k_tiles, sparse_threshold,
        part_o, part_m, part_l, n_head, n_kv, head_dim, pos_arr, max_seq, scale);
    qsa_tree_merge_gated_kernel<<<dim3(n_head, N), dim3(32), 0, stream>>>(
        part_o, part_m, part_l, q_full, out_f32, n_head, head_dim);
}

void launch_qsa_tree_idx_q_norm_rope(
    const float* qk_raw, const float* q_norm, __half* q_out_fp16,
    int q_node_stride, int n_rot, const int32_t* pos_arr, float freq_base, float eps,
    int N, hipStream_t stream) {
    qsa_tree_idx_q_norm_rope_kernel<<<dim3(4, N), dim3(32), 0, stream>>>(
        qk_raw, q_norm, q_out_fp16, q_node_stride, n_rot, pos_arr, freq_base, eps);
}



void launch_qsa_decode_attn_gated_sparse(
    const __half* q_fp16, const float* q_full,
    const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_ptr,
    int max_seq, float scale, hipStream_t stream,
    const int32_t* tile_ids, int n_active_tiles, int dynamic_top_k) {
    const int gqa = n_head / n_kv;
    if (dynamic_top_k >= 0) {
        qsa_decode_splitk_fp16_sparse_kernel<true><<<dim3(n_kv, kQsaDecodeSplits), gqa * 32, 0, stream>>>(
            q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, head_dim,
            pos_ptr, max_seq, scale, tile_ids, dynamic_top_k);
    } else {
        qsa_decode_splitk_fp16_sparse_kernel<false><<<dim3(n_kv, kQsaDecodeSplits), gqa * 32, 0, stream>>>(
            q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, head_dim,
            pos_ptr, max_seq, scale, tile_ids, n_active_tiles);
    }
    hipLaunchKernelGGL(qsa_decode_splitk_merge_gated_kernel, dim3(n_head), dim3(32), 0, stream,
                       part_o, part_m, part_l, q_full, out_f32, n_head, head_dim);
}

void launch_qsa_twx_helper_select(float* scores, int32_t* ids, int tiles, int count,
                                  bool prefill, hipStream_t stream) {
    if (prefill)
        qsa_twx_helper_select_kernel<true><<<1, 256, 0, stream>>>(scores, ids, tiles, count);
    else
        qsa_twx_helper_select_kernel<false><<<1, 256, 0, stream>>>(scores, ids, tiles, count);
}

void launch_qsa_twx_select_candidates(float* scores, int32_t* candidates, int n_tiles,
                                      int cand_count, hipStream_t stream, const int32_t* pos_ptr) {
    const size_t bytes = size_t(std::min(n_tiles, 8192)) * sizeof(float);
    qsa_twx_select_candidates_kernel<<<1, 256, bytes, stream>>>(scores, candidates, n_tiles, cand_count, pos_ptr);
}

void launch_qsa_twx_rescore_candidates(const __half* query, const __half* cache,
                                       const int32_t* candidates, float* exact_scores,
                                       int cand_count, hipStream_t stream) {
    if (cand_count > 0)
        qsa_twx_rescore_candidates_kernel<<<(cand_count + 7) / 8, 256, 0, stream>>>(
            query, cache, candidates, exact_scores, cand_count);
}

void launch_qsa_twx_prefill_select(const __half* query, const __half* cache,
                                    float* scores, int32_t* candidates, float* exact_scores,
                                    int32_t* ids, int tiles, int top_k, int count, hipStream_t stream, bool selected) {
    const size_t bytes = tiles - 32 <= 8192 ? size_t(tiles) * sizeof(float) : 0;
    if (!selected)
        qsa_twx_select_candidates_kernel<true><<<1, 256, bytes, stream>>>(
            scores, candidates, tiles, count, nullptr);
    launch_qsa_twx_rescore_candidates(query, cache, candidates, exact_scores, count, stream);
    qsa_twx_select_final_kernel<true><<<1, 256, 0, stream>>>(
        exact_scores, candidates, ids, tiles, top_k, count, nullptr);
}

void launch_qsa_twx_select_final(float* exact_scores, const int32_t* candidates, int32_t* ids,
                                 int n_tiles, int top_k, int cand_count,
                                 hipStream_t stream, const int32_t* pos_ptr) {
    qsa_twx_select_final_kernel<<<1, 256, 0, stream>>>(
        exact_scores, candidates, ids, n_tiles, top_k, cand_count, pos_ptr);
}

void launch_qsa_twx_append(const __half* exact_keys, float* mean_rows, __half* codes,
                           const float* mean, const float* proj_a,
                           int row0, int rows, float freq_base, hipStream_t stream,
                           const int32_t* pos_ptr) {
    if (rows <= 0) return;
    qsa_twx_append_kernel<false><<<rows, 128, 0, stream>>>(exact_keys, mean_rows, codes, mean, proj_a, row0, freq_base, pos_ptr);
}

void launch_qsa_twx_stage(const __half* exact_keys, float* mean_rows, __half* codes,
                           const float* mean, const float* proj_a,
                           int row0, int rows, float freq_base, hipStream_t stream,
                           const int32_t* pos_ptr) {
    if (rows <= 0) return;
    qsa_twx_append_kernel<true><<<rows, 128, 0, stream>>>(exact_keys, mean_rows, codes, mean, proj_a, row0, freq_base, pos_ptr);
}

void launch_qsa_twx_query(const __half* query, const float* proj_bt,
                          float* q_proj, hipStream_t stream) {
    qsa_twx_query_kernel<<<1, dim3(64, 4), 0, stream>>>(query, proj_bt, q_proj);
}

void launch_qsa_twx_tile_scores(const __half* query, const float* q_proj,
                                const float* mean_rows, const __half* codes,
                                float* scores, int n_tiles, const int32_t* pos_ptr, int top_k,
                                hipStream_t stream) {
    if (n_tiles > 40 + top_k) {
        const int blocks = pos_ptr ? std::min(n_tiles - 40, 256) : n_tiles - 40;
        qsa_twx_tile_scores_kernel<<<blocks, 256, 0, stream>>>(
            query, q_proj, mean_rows, codes, scores, pos_ptr, top_k);
    }
}

void launch_qsa_decode_select_tiles_only(float* scores, int32_t* ids, int n_tiles, int top_k,
                                         hipStream_t stream, const int32_t* pos_ptr) {
    static const int sort_asc = (std::getenv("UKA_NO_SPARSE_REORDER") == nullptr);
    static const bool wave_topk = std::getenv("UKA_QSA_LEGACY_TOPK") == nullptr;
    if (wave_topk)
        decode_select_tiles<true><<<1, 256, 0, stream>>>(scores, ids, n_tiles, top_k, sort_asc, pos_ptr);
    else
        decode_select_tiles<false><<<1, 256, 0, stream>>>(scores, ids, n_tiles, top_k, sort_asc, pos_ptr);
}

void launch_qsa_decode_tile_scores_only(const __half* query, const __half* cache, float* scores,
                                        int n_tiles, int top_k, hipStream_t stream,
                                        const int32_t* pos_ptr) {
    if (n_tiles > 40 + top_k) {
        const int blocks = pos_ptr ? std::min(n_tiles - 40, 256) : n_tiles - 40;
        decode_tile_scores<<<blocks, 256, 0, stream>>>(query, cache, scores, pos_ptr, top_k);
    }
}

void launch_qsa_decode_select(const __half* query, const __half* cache, float* scores,
                              int32_t* ids, int n_tiles, int top_k, hipStream_t stream,
                              const int32_t* pos_ptr) {
    // UKA_NO_SPARSE_REORDER=1 disables the ascending tile-id reorder for A/B.
    static const int sort_asc = (std::getenv("UKA_NO_SPARSE_REORDER") == nullptr);
    if (n_tiles > 40 + top_k) {
        const int blocks = pos_ptr ? std::min(n_tiles - 40, 256) : n_tiles - 40;
        decode_tile_scores<<<blocks, 256, 0, stream>>>(query, cache, scores, pos_ptr, top_k);
    }
    static const bool wave_topk = std::getenv("UKA_QSA_LEGACY_TOPK") == nullptr;
    if (wave_topk)
        decode_select_tiles<true><<<1, 256, 0, stream>>>(scores, ids, n_tiles, top_k, sort_asc, pos_ptr);
    else
        decode_select_tiles<false><<<1, 256, 0, stream>>>(scores, ids, n_tiles, top_k, sort_asc, pos_ptr);
}

void launch_qsa_decode_select_batched(const __half* queries, const __half* cache,
                                      float* scores, int score_stride,
                                      int32_t* ids, int ids_stride,
                                      const int32_t* pos_arr, int N, int top_k,
                                      hipStream_t stream) {
    static const int sort_asc = (std::getenv("UKA_NO_SPARSE_REORDER") == nullptr);
    static const bool wave_topk = std::getenv("UKA_QSA_LEGACY_TOPK") == nullptr;
    const size_t smem = size_t(N) * (8 * sizeof(float) + 4 * 128 * sizeof(__half));
    decode_tile_scores_batched<<<256, 256, smem, stream>>>(
        queries, cache, scores, score_stride, pos_arr, N, top_k);
    if (wave_topk)
        decode_select_tiles_batched<true><<<N, 256, 0, stream>>>(
            scores, score_stride, ids, ids_stride, pos_arr, top_k, sort_asc);
    else
        decode_select_tiles_batched<false><<<N, 256, 0, stream>>>(
            scores, score_stride, ids, ids_stride, pos_arr, top_k, sort_asc);
}

void launch_qsa_decode_attn_gated_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_ptr,
    int max_seq, float scale, hipStream_t stream, const int32_t* tile_ids, int n_active_tiles, int dynamic_top_k) {
    const int gqa = n_head / n_kv;
    auto launch = [&]<bool Sparse, bool DynamicTiles = false>() {
        qsa_decode_splitk_q8_kernel<Sparse, DynamicTiles><<<dim3(n_kv, kQsaDecodeSplits), gqa * 32, 0, stream>>>(
            q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, n_head, n_kv, head_dim,
            pos_ptr, max_seq, scale, tile_ids, DynamicTiles ? dynamic_top_k : n_active_tiles);
    };
    if (dynamic_top_k >= 0) launch.template operator()<true, true>();
    else if (tile_ids) launch.template operator()<true>();
    else launch.template operator()<false>();
    hipLaunchKernelGGL(qsa_decode_splitk_merge_gated_kernel, dim3(n_head), dim3(32), 0, stream,
                       part_o, part_m, part_l, q_full, out_f32, n_head, head_dim);
}


} // namespace uka::kernels
