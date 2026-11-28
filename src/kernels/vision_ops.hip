#include "uka/vision.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace uka::kernels {

namespace {

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float kC = 0.7978845608028654f; // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(kC * (x + 0.044715f * x * x * x)));
}

// Grid: (rows), Block: (256)
__global__ void vision_layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int D, float eps) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= rows) return;

    const float* xr = x + static_cast<size_t>(row) * D;
    float* yr       = y + static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (int c = tid; c < D; c += 256) sum += xr[c];
    sum = wave32_sum(sum);
    if (lane == 0) s_sum[wave] = sum;
    __syncthreads();
    const float mean = wave32_sum((lane < 8) ? s_sum[lane] : 0.0f) / float(D);

    float var = 0.0f;
    for (int c = tid; c < D; c += 256) {
        const float d = xr[c] - mean;
        var = fmaf(d, d, var);
    }
    var = wave32_sum(var);
    if (lane == 0) s_sq[wave] = var;
    __syncthreads();
    const float inv_std = rsqrtf(wave32_sum((lane < 8) ? s_sq[lane] : 0.0f) / float(D) + eps);

    for (int c = tid; c < D; c += 256) {
        yr[c] = fmaf((xr[c] - mean) * inv_std, w[c], b[c]);
    }
}

// Grid: ((rows * D + 255) / 256), Block: (256)
__global__ void vision_bias_add_kernel(
    float* __restrict__ y,
    const float* __restrict__ b,
    const float* __restrict__ residual,
    int rows, int D) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * D) return;
    const int c = idx % D;
    float v = y[idx] + b[c];
    if (residual) v += residual[idx];
    y[idx] = v;
}

// Grid: (rows), Block: (256) — applies GELU(x + b) and pads [D_in .. D_out) with 0.0f!
__global__ void vision_gelu_bias_kernel(
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows, int D_in, int D_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * D_in;
    float* yr       = y + static_cast<size_t>(row) * D_out;
    for (int c = tid; c < D_out; c += 256) {
        yr[c] = (c < D_in) ? gelu_tanh(xr[c] + b[c]) : 0.0f;
    }
}

// Step 1: Split QKV [N, 3*D] + bias -> Q, K (with Qwen3-VL 2D Vision RoPE), V [n_heads, N, head_dim]
// Grid: (n_heads, N), Block: (64) — threads 0..35 cover half_d = 36 pairs (j, j + 36)
__global__ void vision_qkv_rope_prep_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ qkv_bias,
    const int32_t* __restrict__ pos_yx, // [N, 2]
    float* __restrict__ Q_out,          // [n_heads, N, head_dim]
    float* __restrict__ K_out,          // [n_heads, N, head_dim]
    float* __restrict__ V_out,          // [n_heads, N, head_dim]
    int N, int n_heads, int head_dim, float rope_theta) {
    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int j   = threadIdx.x;
    const int half_d = head_dim >> 1; // 36
    const int qtr_d  = half_d >> 1;   // 18
    if (tok >= N || j >= half_d) return;

    const int D = n_heads * head_dim;
    const float* row = qkv + static_cast<size_t>(tok) * (3 * D);
    const int h_off = h * head_dim;

    const int pos_coord = (j < qtr_d) ? pos_yx[tok * 2 + 0] : pos_yx[tok * 2 + 1];
    const int freq_idx  = (j < qtr_d) ? j : (j - qtr_d);
    const float inv_f   = powf(rope_theta, -2.0f * float(freq_idx) / float(half_d));
    float s, c;
    sincosf(float(pos_coord) * inv_f, &s, &c);

    const float q0 = row[h_off + j]          + qkv_bias[h_off + j];
    const float q1 = row[h_off + j + half_d] + qkv_bias[h_off + j + half_d];
    const float k0 = row[D + h_off + j]          + qkv_bias[D + h_off + j];
    const float k1 = row[D + h_off + j + half_d] + qkv_bias[D + h_off + j + half_d];
    const float v0 = row[2 * D + h_off + j]          + qkv_bias[2 * D + h_off + j];
    const float v1 = row[2 * D + h_off + j + half_d] + qkv_bias[2 * D + h_off + j + half_d];

    const size_t dst = (static_cast<size_t>(h) * N + tok) * head_dim;
    Q_out[dst + j]          = q0 * c - q1 * s;
    Q_out[dst + j + half_d] = q1 * c + q0 * s;
    K_out[dst + j]          = k0 * c - k1 * s;
    K_out[dst + j + half_d] = k1 * c + k0 * s;
    V_out[dst + j]          = v0;
    V_out[dst + j + half_d] = v1;
}

// Step 2: Full Bidirectional Multi-Head Attention (head_dim = 72)
// Grid: (n_heads, N), Block: (32) — 1 wave per (head, query_token), 3 regs/lane cover 72 dims!
__global__ void vision_full_attn_kernel(
    const float* __restrict__ Q, // [n_heads, N, 72]
    const float* __restrict__ K, // [n_heads, N, 72]
    const float* __restrict__ V, // [n_heads, N, 72]
    float* __restrict__ out,     // [N, n_heads * 72]
    int N, int n_heads, int head_dim) {
    const int h    = blockIdx.x;
    const int qtok = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (qtok >= N) return;

    const float scale = rsqrtf(float(head_dim));
    const size_t h_base = static_cast<size_t>(h) * N * head_dim;
    const float* qp = Q + h_base + static_cast<size_t>(qtok) * head_dim;

    const float q0 = qp[lane] * scale;
    const float q1 = qp[lane + 32] * scale;
    const float q2 = (lane + 64 < head_dim) ? (qp[lane + 64] * scale) : 0.0f;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m = -1e30f;
    float l = 0.0f;

    for (int ktok = 0; ktok < N; ++ktok) {
        const float* kp = K + h_base + static_cast<size_t>(ktok) * head_dim;
        float dot = q0 * kp[lane] + q1 * kp[lane + 32];
        if (lane + 64 < head_dim) dot = fmaf(q2, kp[lane + 64], dot);
        const float score = wave32_sum(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p     = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const float* vp = V + h_base + static_cast<size_t>(ktok) * head_dim;
        o0 = fmaf(p, vp[lane],      o0 * alpha);
        o1 = fmaf(p, vp[lane + 32], o1 * alpha);
        if (lane + 64 < head_dim) o2 = fmaf(p, vp[lane + 64], o2 * alpha);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* dst = out + (static_cast<size_t>(qtok) * n_heads + h) * head_dim;
    dst[lane]      = o0 * inv_l;
    dst[lane + 32] = o1 * inv_l;
    if (lane + 64 < head_dim) dst[lane + 64] = o2 * inv_l;
}

// Overwrite R_hc[dst_row_start .. dst_row_start + n_rows - 1, hc, H] with visual embeddings replicated across hc streams
__global__ void embed_override_hc_kernel(
    const float* __restrict__ vis_embeds, // [n_rows, H]
    float* __restrict__ R_hc,             // [T, hc, H]
    int dst_row_start, int n_rows, int H, int hc) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = n_rows * H;
    if (idx >= total) return;
    const int r = idx / H;
    const int c = idx - r * H;
    const float v = vis_embeds[idx];
    float* dst = R_hc + static_cast<size_t>(dst_row_start + r) * hc * H;
    for (int s = 0; s < hc; ++s) {
        dst[static_cast<size_t>(s) * H + c] = v;
    }
}

struct VisionAttnScratch {
    float* d_qkv_buf = nullptr;
    size_t cap_elems = 0;
    bool ensure(size_t need_elems) {
        if (d_qkv_buf && cap_elems >= need_elems) return true;
        if (d_qkv_buf) { hipFree(d_qkv_buf); d_qkv_buf = nullptr; cap_elems = 0; }
        if (hipMalloc(&d_qkv_buf, need_elems * sizeof(float)) != hipSuccess) return false;
        cap_elems = need_elems;
        return true;
    }
};
VisionAttnScratch g_vis_attn_scratch;

} // namespace

void launch_vision_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int D, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(vision_layernorm_kernel, dim3(rows), dim3(256), 0, stream, x, w, b, y, rows, D, eps);
}

void launch_vision_bias_add(float* y, const float* b, const float* residual, int rows, int D, hipStream_t stream) {
    const int total = rows * D;
    hipLaunchKernelGGL(vision_bias_add_kernel, dim3((total + 255) / 256), dim3(256), 0, stream, y, b, residual, rows, D);
}

void launch_vision_gelu_bias(const float* x, const float* b, float* y, int rows, int D_in, int D_out, hipStream_t stream) {
    hipLaunchKernelGGL(vision_gelu_bias_kernel, dim3(rows), dim3(256), 0, stream, x, b, y, rows, D_in, D_out);
}

void launch_vision_qkv_rope_attn(
    const float* qkv, const float* qkv_bias, const int32_t* pos_yx, float* out,
    int N, int n_heads, int head_dim, float rope_theta, hipStream_t stream) {
    const size_t one = static_cast<size_t>(n_heads) * N * head_dim;
    if (!g_vis_attn_scratch.ensure(3 * one)) return;
    float* Q = g_vis_attn_scratch.d_qkv_buf;
    float* K = Q + one;
    float* V = K + one;
    hipLaunchKernelGGL(vision_qkv_rope_prep_kernel, dim3(n_heads, N), dim3(64), 0, stream,
                       qkv, qkv_bias, pos_yx, Q, K, V, N, n_heads, head_dim, rope_theta);
    hipLaunchKernelGGL(vision_full_attn_kernel, dim3(n_heads, N), dim3(32), 0, stream,
                       Q, K, V, out, N, n_heads, head_dim);
}

void launch_embed_override_hc(const float* vis_embeds, float* R_hc, int dst_row_start, int n_rows, int H, int hc, hipStream_t stream) {
    const int total = n_rows * H;
    hipLaunchKernelGGL(embed_override_hc_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       vis_embeds, R_hc, dst_row_start, n_rows, H, hc);
}

} // namespace uka::kernels
