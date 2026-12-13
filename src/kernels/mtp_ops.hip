#include "uka/mtp.hpp"
#include "../mtp_q4.hpp"
#include "uka/quant.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>

namespace uka::kernels {

namespace {

constexpr int kWaves = 4;

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Vectorized 128-bit BF16 GEMV (8 BF16s per uint4 load!)
__global__ void gemv_bf16_vec_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < K8; i += 32) {
        const uint4 wv = w8[i];
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xa.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xa.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xa.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xa.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xb.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xb.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xb.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xb.w, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void gemv_bf16_small_n_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K) {
    __shared__ float s_wave[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int i = tid; i < K8; i += 256) {
        const uint4 wv = w8[i];
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xa.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xa.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xa.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xa.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xb.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xb.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xb.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xb.w, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float v = wave32_sum((lane < 8) ? s_wave[lane] : 0.0f);
        if (lane == 0) y[row] = v;
    }
}

__global__ void rms_norm_single_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ y,
    int n_cols, float eps) {
    __shared__ float s_part[8];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float sq = 0.0f;
    for (int i = tid; i < n_cols; i += 256) {
        const float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0) s_part[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf(wave32_sum((lane < 8) ? s_part[lane] : 0.0f) / float(n_cols) + eps);
    for (int i = tid; i < n_cols; i += 256) {
        y[i] = x[i] * inv * gamma[i];
    }
}

__global__ void add_streams_broadcast_kernel(
    const float* __restrict__ h2,
    const float* __restrict__ e2,
    float* __restrict__ R_out,
    int H, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const float ev = e2[d];
    for (int c = 0; c < hc; ++c) {
        const size_t off = static_cast<size_t>(c) * H + d;
        R_out[off] = h2[off] + ev;
    }
}

// Q2_0 dot product (Wave32): 1 block = 64 elements in 18 bytes (2B fp16 d + 16B qs).
// 2 blocks in parallel per Wave32? Even better: 4 blocks in parallel (8 lanes/block -> 2 bytes = 8 elems/lane)!
__device__ __forceinline__ float dot_q2_0_w32(
    const BlockQ2_0* __restrict__ row,
    const float* __restrict__ x,
    int nb, int lane) {
    const int blk_sub = lane >> 3;      // 0..3 (4 blocks in parallel)
    const int q2_idx  = lane & 7;       // 0..7 (2 bytes = 8 elems per lane)
    const int byte0   = q2_idx << 1;    // 0, 2, 4, ..., 14
    const int k_rel   = q2_idx << 3;    // 0, 8, 16, ..., 56

    float acc = 0.0f;
    for (int b = blk_sub; b < nb; b += 4) {
        const BlockQ2_0& blk = row[b];
        const float d = fp16_bits_to_f32(blk.d);
        const uint8_t b0 = blk.qs[byte0];
        const uint8_t b1 = blk.qs[byte0 + 1];
        const int base_k = (b << 6) + k_rel;
        const float4 x0 = *reinterpret_cast<const float4*>(x + base_k);
        const float4 x1 = *reinterpret_cast<const float4*>(x + base_k + 4);
        float s = 0.0f;
        s = fmaf(float(int((b0 >> 0) & 3) - 1), x0.x, s);
        s = fmaf(float(int((b0 >> 2) & 3) - 1), x0.y, s);
        s = fmaf(float(int((b0 >> 4) & 3) - 1), x0.z, s);
        s = fmaf(float(int((b0 >> 6) & 3) - 1), x0.w, s);
        s = fmaf(float(int((b1 >> 0) & 3) - 1), x1.x, s);
        s = fmaf(float(int((b1 >> 2) & 3) - 1), x1.y, s);
        s = fmaf(float(int((b1 >> 4) & 3) - 1), x1.z, s);
        s = fmaf(float(int((b1 >> 6) & 3) - 1), x1.w, s);
        acc = fmaf(d, s, acc);
    }
    return wave32_sum(acc);
}

__global__ void mtp_moe_q2_0_stage1_kernel(
    const BlockQ2_0* __restrict__ W_gate_up, // [512, 2*FFN, H/64]
    const float* __restrict__ x,
    const int32_t* __restrict__ router_ids,
    float* __restrict__ inter,
    int H, int FFN, int k_used) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.y;
    if (row >= FFN || e >= k_used) return;

    const int eid = router_ids[e];
    const int nb  = H >> 6; // 2560 / 64 = 40
    const size_t exp_base = static_cast<size_t>(eid) * (2 * FFN) * nb;
    const BlockQ2_0* g_row = W_gate_up + exp_base + static_cast<size_t>(row) * nb;
    const BlockQ2_0* u_row = W_gate_up + exp_base + static_cast<size_t>(FFN + row) * nb;

    float g = dot_q2_0_w32(g_row, x, nb, lane);
    float u = dot_q2_0_w32(u_row, x, nb, lane);
    if (lane == 0) inter[static_cast<size_t>(e) * FFN + row] = silu_f(g) * u;
}

__global__ void mtp_moe_q2_0_stage2_kernel(
    const BlockQ2_0* __restrict__ W_down, // [512, H, FFN/64]
    const float* __restrict__ inter,
    const int32_t* __restrict__ router_ids,
    const float* __restrict__ router_w,
    float* __restrict__ out_accum_add,
    int H, int FFN, int k_used) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= H) return;

    const int nb = FFN >> 6; // 640 / 64 = 10
    float total = 0.0f;
    for (int e = 0; e < k_used; ++e) {
        const int eid = router_ids[e];
        const float w = router_w[e];
        const BlockQ2_0* d_row = W_down + (static_cast<size_t>(eid) * H + row) * nb;
        float d = dot_q2_0_w32(d_row, inter + static_cast<size_t>(e) * FFN, nb, lane);
        total = fmaf(w, d, total);
    }
    if (lane == 0) out_accum_add[row] += total;
}

__global__ void argmax_f32_batch_kernel(
    const float* __restrict__ logits,
    int T, int vocab, int32_t* __restrict__ out_ids,
    const uint8_t* __restrict__ ban_mask, float ban_penalty) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (t >= T) return;

    const float* row = logits + static_cast<size_t>(t) * vocab;
    float best = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        float v = row[i];
        if (ban_mask && ban_mask[i]) v += ban_penalty;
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
        float bv = (lane < 8) ? s_val[lane] : -1e30f;
        int32_t bi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(bv, mask, 32);
            int32_t oi = __shfl_xor(bi, mask, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[t] = bi;
    }
}

__global__ void shared_gate_scale_bf16_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ wg,
    float* __restrict__ sh,
    int H) {
    __shared__ float s_part[8];
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) dot = fmaf(x[i], bf16_to_f32(wg[i]), dot);
    dot = wave32_sum(dot);
    if (lane == 0) s_part[wave] = dot;
    __syncthreads();
    const float sc = sigmoid_f(wave32_sum((lane < 8) ? s_part[lane] : 0.0f));
    for (int i = tid; i < H; i += 256) sh[i] *= sc;
}

__global__ void gemm_bf16_t4_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const float4* x0 = reinterpret_cast<const float4*>(X + static_cast<size_t>(0) * K);
    const float4* x1 = reinterpret_cast<const float4*>(X + static_cast<size_t>(1) * K);
    const float4* x2 = reinterpret_cast<const float4*>(X + static_cast<size_t>(2) * K);
    const float4* x3 = reinterpret_cast<const float4*>(X + static_cast<size_t>(3) * K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = lane; i < K8; i += 32) {
        const uint4 wv = w8[i];
        const float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
        const float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
        const float w4 = bf16_to_f32(wv.z & 0xFFFFu), w5 = bf16_to_f32(wv.z >> 16);
        const float w6 = bf16_to_f32(wv.w & 0xFFFFu), w7 = bf16_to_f32(wv.w >> 16);
        auto dot8 = [&](const float4* xp) {
            const float4 xa = xp[i * 2 + 0], xb = xp[i * 2 + 1];
            float s = 0.0f;
            s = fmaf(w0, xa.x, s); s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
            s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
            return s;
        };
        a0 += dot8(x0); a1 += dot8(x1); a2 += dot8(x2); a3 += dot8(x3);
    }
    a0 = wave32_sum(a0); a1 = wave32_sum(a1); a2 = wave32_sum(a2); a3 = wave32_sum(a3);
    if (lane == 0) {
        Y[static_cast<size_t>(0) * N + row] = a0;
        Y[static_cast<size_t>(1) * N + row] = a1;
        Y[static_cast<size_t>(2) * N + row] = a2;
        Y[static_cast<size_t>(3) * N + row] = a3;
    }
}

__global__ void embed_q8_0_devtok_kernel(
    const BlockQ8_0* __restrict__ emb,
    const int32_t* __restrict__ tok_ptr,
    float* __restrict__ out,
    int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const int32_t tok = *tok_ptr;
    const int nb = H >> 5;
    const BlockQ8_0& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 5)];
    out[idx] = fp16_bits_to_f32(blk.d) * float(blk.qs[idx & 31]);
}

__global__ void embed_q8_0_batch_kernel(
    const BlockQ8_0* __restrict__ emb,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int T, int H) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= H) return;
    const int32_t tok = tok_ids[t];
    const int nb = H >> 5;
    const BlockQ8_0& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 5)];
    out[static_cast<size_t>(t) * H + idx] = fp16_bits_to_f32(blk.d) * float(blk.qs[idx & 31]);
}

__global__ void add_streams_broadcast_batch_kernel(
    const float* __restrict__ h2,
    const float* __restrict__ e2,
    float* __restrict__ R_out,
    int T, int H, int hc) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float ev = e2[static_cast<size_t>(t) * H + d];
    const size_t base = static_cast<size_t>(t) * hc * H;
    for (int c = 0; c < hc; ++c) {
        R_out[base + static_cast<size_t>(c) * H + d] = h2[base + static_cast<size_t>(c) * H + d] + ev;
    }
}

__global__ void gemm_bf16_batch_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0   = blockIdx.y * 8;
    if (row >= N || t0 >= T) return;
    const int m = min(8, T - t0);
    const int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K8; i += 32) {
        const uint4 wv = w8[i];
        const float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
        const float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
        const float w4 = bf16_to_f32(wv.z & 0xFFFFu), w5 = bf16_to_f32(wv.z >> 16);
        const float w6 = bf16_to_f32(wv.w & 0xFFFFu), w7 = bf16_to_f32(wv.w >> 16);
        for (int ti = 0; ti < m; ++ti) {
            const float4* xp = reinterpret_cast<const float4*>(X + static_cast<size_t>(t0 + ti) * K);
            const float4 xa = xp[i * 2 + 0], xb = xp[i * 2 + 1];
            float s = acc[ti];
            s = fmaf(w0, xa.x, s); s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
            s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
            acc[ti] = s;
        }
    }
    for (int ti = 0; ti < m; ++ti) {
        float v = wave32_sum(acc[ti]);
        if (lane == 0) Y[static_cast<size_t>(t0 + ti) * N + row] = v;
    }
}

using Q4 = mtp_q4::Block;

// Four lanes share a 32-value block. The packed bytes are only 2-byte aligned.
__device__ __forceinline__ float dot_q4(const Q4* row, const float* x, int blocks) {
    const int lane = threadIdx.x & 31;
    const int i = (lane & 3) * 4;
    float sum = 0;
    for (int b = lane >> 2; b < blocks; b += 8) {
        uint32_t q;
        __builtin_memcpy(&q, row[b].qs + i, sizeof(q));
        const float* a = x + b * 32 + i;
        float v = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v = fmaf(float(int((q >> (8*j)) & 15) - 8), a[j], v);
            v = fmaf(float(int((q >> (8*j+4)) & 15) - 8), a[j+16], v);
        }
        sum = fmaf(fp16_bits_to_f32(row[b].d), v, sum);
    }
    return wave32_sum(sum);
}

__global__ void mtp_q4_head(const Q4* w, const float* x, float* y, int rows, int blocks) {
    const int r = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float v = dot_q4(w + size_t(r) * blocks, x, blocks);
    if (!(threadIdx.x & 31)) y[r] = v;
}

__global__ void mtp_q4_gate_up(const Q4* gate, const Q4* up, const float* x,
                               const int32_t* ids, float* inter, int H, int F, int experts) {
    const int r = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int e = blockIdx.y;
    if (r >= F || unsigned(ids[e]) >= unsigned(experts)) return;
    const size_t off = (size_t(ids[e]) * F + r) * (H / 32);
    const float g = dot_q4(gate + off, x, H / 32);
    const float u = dot_q4(up + off, x, H / 32);
    if (!(threadIdx.x & 31)) inter[e * F + r] = silu_f(g) * u;
}

__global__ void mtp_q4_down(const Q4* down, const float* inter, const int32_t* ids,
                            const float* weights, __half* out, int H, int F, int used, int experts) {
    const int r = blockIdx.x * kWaves + (threadIdx.x >> 5);
    if (r >= H) return;
    float total = 0;
    for (int e = 0; e < used; ++e) {
        if (unsigned(ids[e]) >= unsigned(experts)) continue;
        const size_t off = (size_t(ids[e]) * H + r) * (F / 32);
        total = fmaf(weights[e], dot_q4(down + off, inter + e * F, F / 32), total);
    }
    if (!(threadIdx.x & 31)) out[r] = __float2half(total);
}

} // namespace

void launch_mtp_head_q4(const void* weights, const float* x, float* logits,
                        int rows, int H, hipStream_t stream) {
    mtp_q4_head<<<(rows+kWaves-1)/kWaves, kWaves*32, 0, stream>>>(
        static_cast<const Q4*>(weights), x, logits, rows, H / 32);
}

void launch_mtp_moe_q4(const void* gate, const void* up, const void* down,
                       const float* x, const int32_t* ids, const float* weights,
                       float* inter, __half* out, int H, int FFN, int used, int experts,
                       hipStream_t stream) {
    mtp_q4_gate_up<<<dim3((FFN+kWaves-1)/kWaves, used), kWaves*32, 0, stream>>>(
        static_cast<const Q4*>(gate), static_cast<const Q4*>(up), x, ids, inter, H, FFN, experts);
    mtp_q4_down<<<(H+kWaves-1)/kWaves, kWaves*32, 0, stream>>>(
        static_cast<const Q4*>(down), inter, ids, weights, out, H, FFN, used, experts);
}

void launch_gemv_bf16_vec(const uint16_t* W_bf16, const float* x, float* y, int N, int K, hipStream_t stream) {
    if (N <= 512 && K >= 2048) {
        hipLaunchKernelGGL(gemv_bf16_small_n_kernel, dim3(N), dim3(256), 0, stream, W_bf16, x, y, N, K);
        return;
    }
    hipLaunchKernelGGL(gemv_bf16_vec_kernel, dim3((N + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       W_bf16, x, y, N, K);
}

void launch_gemm_bf16_t4(const uint16_t* W_bf16, const float* X, float* Y, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(gemm_bf16_t4_kernel, dim3((N + kWaves - 1) / kWaves), dim3(kWaves * 32), 0, stream,
                       W_bf16, X, Y, N, K);
}

void launch_gemm_bf16_batch(const uint16_t* W_bf16, const float* X, float* Y, int T, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(gemm_bf16_batch_kernel, dim3((N + kWaves - 1) / kWaves, (T + 7) / 8), dim3(kWaves * 32), 0, stream,
                       W_bf16, X, Y, T, N, K);
}

void launch_embed_q8_0_devtok(const void* token_embd_q8_0, const int32_t* tok_ptr, float* out_H, int H, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q8_0_devtok_kernel, dim3((H + 255) / 256), dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(token_embd_q8_0), tok_ptr, out_H, H);
}

void launch_embed_q8_0_batch(const void* token_embd_q8_0, const int32_t* tok_ids, float* out_TH, int T, int H, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q8_0_batch_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(token_embd_q8_0), tok_ids, out_TH, T, H);
}

void launch_add_streams_broadcast_batch(const float* h2, const float* e2, float* R_out, int T, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(add_streams_broadcast_batch_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       h2, e2, R_out, T, H, hc);
}

void launch_rms_norm_single(const float* x, const float* gamma, float* y, int n_cols, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(rms_norm_single_kernel, dim3(1), dim3(256), 0, stream, x, gamma, y, n_cols, eps);
}

void launch_add_streams_broadcast(const float* h2, const float* e2, float* R_out, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(add_streams_broadcast_kernel, dim3((H + 255) / 256), dim3(256), 0, stream, h2, e2, R_out, H, hc);
}

void launch_mtp_moe_q2_0(
    const void* W_gate_up_q2_0, const void* W_down_q2_0,
    const float* x, const int32_t* router_ids, const float* router_w,
    float* inter_buf, float* out_accum_add, int H, int FFN, int k_used, hipStream_t stream) {
    dim3 block(kWaves * 32);
    hipLaunchKernelGGL(mtp_moe_q2_0_stage1_kernel, dim3((FFN + kWaves - 1) / kWaves, k_used), block, 0, stream,
                       static_cast<const BlockQ2_0*>(W_gate_up_q2_0), x, router_ids, inter_buf, H, FFN, k_used);
    hipLaunchKernelGGL(mtp_moe_q2_0_stage2_kernel, dim3((H + kWaves - 1) / kWaves), block, 0, stream,
                       static_cast<const BlockQ2_0*>(W_down_q2_0), inter_buf, router_ids, router_w, out_accum_add, H, FFN, k_used);
}

namespace {
__global__ void top1_prob_f32_kernel(const float* __restrict__ logits, int n, const int32_t* __restrict__ argmax_id,
                                     float* __restrict__ out_prob) {
    __shared__ float s_part[32];
    const int tid = threadIdx.x;
    const float m = logits[*argmax_id];
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) sum += __expf(logits[i] - m);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    if ((tid & 31) == 0) s_part[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = tid < static_cast<int>(blockDim.x >> 5) ? s_part[tid] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
        if (tid == 0) *out_prob = 1.0f / v;
    }
}
} // namespace

void launch_top1_prob_f32(const float* logits, int n, const int32_t* argmax_id, float* out_prob, hipStream_t stream) {
    hipLaunchKernelGGL(top1_prob_f32_kernel, dim3(1), dim3(1024), 0, stream, logits, n, argmax_id, out_prob);
}

void launch_argmax_f32_batch(const float* logits, int T, int vocab, int32_t* out_ids, hipStream_t stream,
                             const uint8_t* ban_mask, float ban_penalty) {
    hipLaunchKernelGGL(argmax_f32_batch_kernel, dim3(T), dim3(256), 0, stream, logits, T, vocab, out_ids, ban_mask, ban_penalty);
}

void launch_shared_gate_scale_bf16(const float* x, const uint16_t* w_bf16, float* sh, int H, hipStream_t stream) {
    hipLaunchKernelGGL(shared_gate_scale_bf16_kernel, dim3(1), dim3(256), 0, stream, x, w_bf16, sh, H);
}

namespace {

__global__ void mtp_eh_concat_batch_kernel(
    const float* __restrict__ e_norm,
    const float* __restrict__ h_norm,
    float* __restrict__ out,
    int T, int H, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = 2 * H;
    const int total = T * hc * width;
    if (idx >= total) return;
    const int t = idx / (hc * width);
    const int rem = idx - t * hc * width;
    const int c = rem / width;
    const int j = rem - c * width;
    out[idx] = (j < H)
        ? e_norm[static_cast<size_t>(t) * H + j]
        : h_norm[(static_cast<size_t>(t) * hc + c) * H + (j - H)];
}

} // namespace

void launch_mtp_eh_concat_batch(const float* e_norm, const float* h_norm, float* out,
                                int T, int H, int hc, hipStream_t stream) {
    const int total = T * hc * 2 * H;
    hipLaunchKernelGGL(mtp_eh_concat_batch_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       e_norm, h_norm, out, T, H, hc);
}

} // namespace uka::kernels
