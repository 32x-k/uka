#include "uka/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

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

// Stage 1 (GQA-Fused): 8060S UMA-Side Split-K FlashDecoding
// Grid: (n_splits, n_kv_heads)
// Block: gqa_ratio * 32 threads (for Qwen3.8-Flash-Next: 12 * 32 = 384 threads).
// Each token's K and V (head_dim=256 FP16 = 512 B each) are loaded ONCE via 128-bit
// vectorized loads into LDS and shared across all 12 Q heads in the KV group -> 12x less UMA traffic!
__global__ void uma_splitk_flash_decode_gqa_stage1(
    const __half* __restrict__ Q_fp16,
    const __half* __restrict__ K_cache_fp16,
    const __half* __restrict__ V_cache_fp16,
    float* __restrict__ split_out,  // [n_q_heads, n_splits, head_dim]
    float* __restrict__ split_lse,  // [n_q_heads, n_splits]
    float* __restrict__ split_max,  // [n_q_heads, n_splits]
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int kv_len,
    int n_splits,
    float scale) {
    const int split_idx = blockIdx.x;
    const int kvh       = blockIdx.y;
    const int wave_id   = threadIdx.x >> 5; // 0 .. gqa_ratio-1
    const int lane      = threadIdx.x & 31; // 0 .. 31
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int qh        = kvh * gqa_ratio + wave_id;

    const int tokens_per_split = (kv_len + n_splits - 1) / n_splits;
    const int t_begin = split_idx * tokens_per_split;
    const int t_end   = min(kv_len, t_begin + tokens_per_split);

    // LDS for one K vector + one V vector (up to 256 FP16 each = 1024 B total)
    __shared__ __half s_k[256];
    __shared__ __half s_v[256];

    const __half* q_ptr  = Q_fp16 + static_cast<size_t>(qh) * head_dim;
    const __half* k_base = K_cache_fp16 + static_cast<size_t>(kvh) * kv_len * head_dim;
    const __half* v_base = V_cache_fp16 + static_cast<size_t>(kvh) * kv_len * head_dim;

    // Load Q into registers: each lane holds 8 contiguous FP16 elements (head_dim=256 -> 32 lanes * 8 = 256)
    float q_reg[8];
    float o_reg[8];
    const int vec_offset = lane * 8;
    const uint4 q_raw = (vec_offset < head_dim)
        ? *reinterpret_cast<const uint4*>(q_ptr + vec_offset)
        : make_uint4(0, 0, 0, 0);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = (vec_offset + i < head_dim) ? (__half2float(q_h[i]) * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    // 128-bit load count for one K or V vector: head_dim / 8 (32 uint4s for head_dim=256)
    const int n_vec = head_dim >> 3;
    const int tid = threadIdx.x;

    for (int t = t_begin; t < t_end; ++t) {
        // First 32 threads load K[t] (512 B), next 32 threads load V[t] (512 B) in parallel
        if (tid < n_vec) {
            const uint4* k_src = reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(t) * head_dim);
            reinterpret_cast<uint4*>(s_k)[tid] = k_src[tid];
        } else if (tid >= 32 && tid < 32 + n_vec) {
            const int v_idx = tid - 32;
            const uint4* v_src = reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(t) * head_dim);
            reinterpret_cast<uint4*>(s_v)[v_idx] = v_src[v_idx];
        }
        __syncthreads();

        const uint4 k_raw = (vec_offset < head_dim)
            ? *reinterpret_cast<const uint4*>(s_k + vec_offset)
            : make_uint4(0, 0, 0, 0);
        const __half* k_h = reinterpret_cast<const __half*>(&k_raw);

        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
        }
        float score = wave32_sum(qk);

        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p     = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const uint4 v_raw = (vec_offset < head_dim)
            ? *reinterpret_cast<const uint4*>(s_v + vec_offset)
            : make_uint4(0, 0, 0, 0);
        const __half* v_h = reinterpret_cast<const __half*>(&v_raw);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    const size_t out_idx = (static_cast<size_t>(qh) * n_splits + split_idx) * head_dim + vec_offset;
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (vec_offset + i < head_dim) {
            split_out[out_idx + i] = o_reg[i] * inv_l;
        }
    }
    if (lane == 0) {
        const size_t meta_idx = static_cast<size_t>(qh) * n_splits + split_idx;
        split_max[meta_idx] = m;
        split_lse[meta_idx] = (l > 0.0f) ? __logf(l) : -1e30f;
    }
}

// Stage 2: Reduce n_splits on 8060S into a single FP16 [n_q_heads, head_dim] + (lse, max)
__global__ void uma_splitk_flash_decode_stage2(
    const float* __restrict__ split_out,
    const float* __restrict__ split_lse,
    const float* __restrict__ split_max,
    __half* __restrict__ final_out_fp16,
    float* __restrict__ final_lse,
    float* __restrict__ final_max,
    int head_dim,
    int n_splits) {
    const int qh = blockIdx.x;
    const int d  = threadIdx.x;
    if (d >= head_dim) return;

    const float* m_arr = split_max + static_cast<size_t>(qh) * n_splits;
    const float* l_arr = split_lse + static_cast<size_t>(qh) * n_splits;

    float g_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        g_max = fmaxf(g_max, m_arr[s]);
    }

    float g_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = l_arr[s];
        if (ls <= -1e20f) continue;
        const float w = __expf((m_arr[s] - g_max) + ls);
        g_sum += w;
        const size_t idx = (static_cast<size_t>(qh) * n_splits + s) * head_dim + d;
        acc = fmaf(w, split_out[idx], acc);
    }

    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    final_out_fp16[static_cast<size_t>(qh) * head_dim + d] = __float2half(acc * inv_sum);
    if (d == 0) {
        final_max[qh] = g_max;
        final_lse[qh] = (g_sum > 0.0f) ? __logf(g_sum) : -1e30f;
    }
}

// R9700-side Online Softmax Merge: combines Hot (VRAM) + Cold (8060S UMA) results in < 1 us.
__global__ void online_softmax_merge_kernel(
    __half* __restrict__ hot_out_fp16,
    const float* __restrict__ hot_lse,
    const float* __restrict__ hot_max,
    const __half* __restrict__ cold_out_fp16,
    const float* __restrict__ cold_lse,
    const float* __restrict__ cold_max,
    int head_dim) {
    const int qh = blockIdx.x;
    const int d  = threadIdx.x;
    if (d >= head_dim) return;

    const float mh = hot_max[qh];
    const float lh = hot_lse[qh];
    const float mc = cold_max[qh];
    const float lc = cold_lse[qh];

    const float m = fmaxf(mh, mc);
    const float wh = (lh > -1e20f) ? __expf((mh - m) + lh) : 0.0f;
    const float wc = (lc > -1e20f) ? __expf((mc - m) + lc) : 0.0f;
    const float inv = (wh + wc > 0.0f) ? (1.0f / (wh + wc)) : 0.0f;

    const size_t idx = static_cast<size_t>(qh) * head_dim + d;
    const float oh = __half2float(hot_out_fp16[idx]);
    const float oc = __half2float(cold_out_fp16[idx]);
    hot_out_fp16[idx] = __float2half((wh * oh + wc * oc) * inv);
}

} // namespace

void launch_uma_splitk_flash_decode(
    const __half* Q_fp16,
    const __half* K_cache_fp16,
    const __half* V_cache_fp16,
    float* split_out,
    float* split_lse,
    float* split_max,
    __half* final_out_fp16,
    float* final_lse,
    float* final_max,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int kv_len,
    int n_splits,
    float scale,
    hipStream_t stream) {
    const int gqa_ratio = n_q_heads / n_kv_heads;
    dim3 grid1(n_splits, n_kv_heads);
    dim3 block1(gqa_ratio * 32);
    hipLaunchKernelGGL(uma_splitk_flash_decode_gqa_stage1, grid1, block1, 0, stream,
                       Q_fp16, K_cache_fp16, V_cache_fp16,
                       split_out, split_lse, split_max,
                       n_q_heads, n_kv_heads, head_dim, kv_len, n_splits, scale);

    dim3 grid2(n_q_heads);
    dim3 block2(head_dim);
    hipLaunchKernelGGL(uma_splitk_flash_decode_stage2, grid2, block2, 0, stream,
                       split_out, split_lse, split_max,
                       final_out_fp16, final_lse, final_max,
                       head_dim, n_splits);
}

void launch_online_softmax_merge(
    __half* hot_out_fp16,
    const float* hot_lse,
    const float* hot_max,
    const __half* cold_out_fp16,
    const float* cold_lse,
    const float* cold_max,
    int n_q_heads,
    int head_dim,
    hipStream_t stream) {
    dim3 grid(n_q_heads);
    dim3 block(head_dim);
    hipLaunchKernelGGL(online_softmax_merge_kernel, grid, block, 0, stream,
                       hot_out_fp16, hot_lse, hot_max,
                       cold_out_fp16, cold_lse, cold_max, head_dim);
}

} // namespace uka::kernels
