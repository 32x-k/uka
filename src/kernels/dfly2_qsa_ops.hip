// DFly2 drafter QSA12 kernels (P6) — see include/uka/dfly2_kernels.hpp.
// Device twins of the host reference (dfly2_qsa_attention_ref in
// src/dfly2_loader.cpp); verified against it by uka-dfly2-forward-test's
// CPU oracle. GPU execution is NOT yet exercised end-to-end.

#include "uka/dfly2_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>

namespace uka::kernels {

namespace {

__device__ __forceinline__ float dfly2_wave32_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return v;
}

__device__ __forceinline__ float dfly2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// RMSNorm one head row (hd <= 256, 32 lanes x <=8 elems) + NeoX partial RoPE
// into shared scratch, then out as fp16. Shared layout: s_row[hd] f32.
__device__ __forceinline__ void dfly2_norm_rope_head(
    const float* __restrict__ in_row,
    const float* __restrict__ gamma,
    float* __restrict__ s_row,
    __half* __restrict__ out_fp16,
    int hd, int n_rot, int pos, float freq_base, float eps, int lane) {
    float vals[8];
    const int vec = hd >> 5;
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        vals[i] = (i < vec && c < hd) ? in_row[c] : 0.0f;
        sq = fmaf(vals[i], vals[i], sq);
    }
    sq = dfly2_wave32_sum(sq);
    const float inv = rsqrtf(sq / float(hd) + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (i < vec && c < hd) s_row[c] = vals[i] * inv * gamma[c];
    }
    __syncwarp();
    const int half = n_rot >> 1;
    if (lane < half) {
        const float inv_freq = powf(freq_base, -2.0f * float(lane) / float(n_rot));
        const float ang = float(pos) * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = s_row[lane], x1 = s_row[lane + half];
        s_row[lane]        = x0 * c - x1 * s;
        s_row[lane + half] = x0 * s + x1 * c;
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (i < vec && c < hd) out_fp16[c] = __float2half(s_row[c]);
    }
}

// One wave32 block per (row, head): heads [0, n_q) -> Q (norm+rope) + gate
// copy; heads [n_q, n_q+n_kv) -> K (norm+rope) + V copy.
__global__ void dfly2_qkv_prepare_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    __half* __restrict__ q_gated,
    __half* __restrict__ blk_k,
    __half* __restrict__ blk_v,
    const int32_t* __restrict__ pos,
    int n_q, int n_kv, int hd, int n_rot,
    float freq_base, float eps) {
    __shared__ float s_row[256];
    const int r    = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const int p    = pos[r];
    if (h < n_q) {
        const float* in = q_full + (size_t(r) * n_q + h) * (2 * hd);
        __half* out = q_gated + (size_t(r) * n_q + h) * (2 * hd);
        dfly2_norm_rope_head(in, q_norm, s_row, out, hd, n_rot, p, freq_base, eps, lane);
        const int vec = hd >> 5;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i * 32 + lane;
            if (i < vec && c < hd) out[hd + c] = __float2half(in[hd + c]);  // raw gate
        }
    } else {
        const int kvh = h - n_q;
        const float* kin = k_raw + (size_t(r) * n_kv + kvh) * hd;
        const float* vin = v_raw + (size_t(r) * n_kv + kvh) * hd;
        __half* kout = blk_k + (size_t(r) * n_kv + kvh) * hd;
        __half* vout = blk_v + (size_t(r) * n_kv + kvh) * hd;
        dfly2_norm_rope_head(kin, k_norm, s_row, kout, hd, n_rot, p, freq_base, eps, lane);
        const int vec = hd >> 5;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i * 32 + lane;
            if (i < vec && c < hd) vout[c] = __float2half(vin[c]);
        }
    }
}

// One wave32 block per (row, q_head): online softmax over the expanded
// context list then visible block rows — same two-segment order as
// dfly2_qsa_attention_ref (single-pass online == two-pass result).
__global__ void dfly2_qsa_attn_kernel(
    const __half* __restrict__ q_gated,
    const __half* __restrict__ blk_k,
    const __half* __restrict__ blk_v,
    const __half* __restrict__ ctx_k,
    const __half* __restrict__ ctx_v,
    const int32_t* __restrict__ ctx_pos,
    int n_ctx, int ctx_len,
    float* __restrict__ out,
    int B, int n_q, int n_kv, int hd,
    int64_t ctx_head_stride, int64_t ctx_seq_stride,
    int causal_block) {
    const int row  = blockIdx.x / n_q;
    const int qh   = blockIdx.x % n_q;
    const int kvh  = qh / (n_q / n_kv);
    const int lane = threadIdx.x;
    const int vec  = hd >> 5;
    const int vec_off = lane * vec;
    const float scale = 1.0f / sqrtf(float(hd));

    const __half* qg = q_gated + (size_t(row) * n_q + qh) * (2 * hd);
    float q[8], g[8], o[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = vec_off + i;
        q[i] = (i < vec && c < hd) ? __half2float(qg[c]) * scale : 0.0f;
        g[i] = (i < vec && c < hd) ? __half2float(qg[hd + c]) : 0.0f;
        o[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    auto attend = [&](const __half* kp, const __half* vp) {
        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < vec) qk = fmaf(q[i], __half2float(kp[vec_off + i]), qk);
        qk = dfly2_wave32_sum(qk);
        const float mn    = fmaxf(m, qk);
        const float alpha = expf(m - mn);
        const float p     = expf(qk - mn);
        l = l * alpha + p;
        m = mn;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < vec) o[i] = fmaf(p, __half2float(vp[vec_off + i]), o[i] * alpha);
    };

    for (int i = 0; i < n_ctx; ++i) {
        const int32_t pos = ctx_pos[i];
        if (pos < 0 || pos >= ctx_len) continue;
        attend(ctx_k + int64_t(kvh) * ctx_head_stride + int64_t(pos) * ctx_seq_stride,
               ctx_v + int64_t(kvh) * ctx_head_stride + int64_t(pos) * ctx_seq_stride);
    }
    const int blk_hi = causal_block ? row : B - 1;
    for (int j = 0; j <= blk_hi; ++j) {
        attend(blk_k + (size_t(j) * n_kv + kvh) * hd,
               blk_v + (size_t(j) * n_kv + kvh) * hd);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (size_t(row) * n_q + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < vec && vec_off + i < hd) op[i] = o[i] * inv_l * dfly2_sigmoid(g[i]);
}

} // namespace

void launch_dfly2_qkv_prepare(
    const float* q_full, const float* k_raw, const float* v_raw,
    const float* q_norm, const float* k_norm,
    __half* q_gated, __half* blk_k, __half* blk_v,
    const int32_t* pos, int B, int n_q, int n_kv, int hd, int n_rot,
    float freq_base, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_qkv_prepare_kernel, dim3(B, n_q + n_kv), dim3(32),
                       0, stream, q_full, k_raw, v_raw, q_norm, k_norm,
                       q_gated, blk_k, blk_v, pos, n_q, n_kv, hd, n_rot,
                       freq_base, eps);
}

void launch_dfly2_qsa_attn(
    const __half* q_gated, const __half* blk_k, const __half* blk_v,
    const __half* ctx_k, const __half* ctx_v,
    const int32_t* ctx_pos, int n_ctx, int ctx_len,
    float* out, int B, int n_q, int n_kv, int hd,
    int64_t ctx_head_stride, int64_t ctx_seq_stride,
    int causal_block, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_qsa_attn_kernel, dim3(B * n_q), dim3(32), 0, stream,
                       q_gated, blk_k, blk_v, ctx_k, ctx_v, ctx_pos, n_ctx,
                       ctx_len, out, B, n_q, n_kv, hd, ctx_head_stride,
                       ctx_seq_stride, causal_block);
}

} // namespace uka::kernels
