#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace uka::kernels {

// Wave32 GEMV kernels tuned for gfx1201 (RDNA 4) & gfx1151 (RDNA 3.5)
// y[N] = W[N, K] * x[K]
void launch_gemv_q8_0(
    const void* W_q8_0,
    const float* x,
    float* y,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_q4_k(
    const void* W_q4_k,
    const float* x,
    float* y,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_q5_1(
    const void* W_q5_1,
    const float* x,
    float* y,
    int N,
    int K,
    hipStream_t stream);

// Uka-native repacked Q8 layout (16B aligned qs_plane + fp16 scale_plane) + RDNA4/3.5 sdot4 GEMV
void launch_repack_q8_0_to_uka_q8(
    const void* src_q8_0,
    void* dst_uka_q8,
    int N,
    int K,
    hipStream_t stream);

void launch_gemv_uka_q8(
    const void* W_uka_q8,
    const float* x,
    int8_t* x_q_scratch,  // [K] 16B aligned
    float* x_d_scratch,   // [K/32]
    float* y,
    int N,
    int K,
    hipStream_t stream);

// Fused Cold-MoE kernel for 8060S UMA zero-copy execution:
// Given k_cold selected experts (expert_ids[0..k_cold-1], router weights w[0..k_cold-1]),
// computes:
//   out_fp16[H] = sum_{e=0}^{k_cold-1} w[e] * (W_down[e] * (SiLU(W_gate[e] * x) * (W_up[e] * x)))
// directly from UMA-resident GGUF expert tensors, returning ONLY 1xH FP16 vector across OCuLink.
void launch_fused_cold_moe_q4k_q51(
    const void* W_gate_exps_q4k,   // [n_expert, FFN, H]
    const void* W_up_exps_q4k,     // [n_expert, FFN, H]
    const void* W_down_exps_q51,   // [n_expert, H, FFN]
    const __half* x_fp16,          // [H]
    const int32_t* expert_ids,     // [k_cold]
    const float* expert_weights,   // [k_cold]
    float* inter_buf,              // [k_cold, FFN] scratch on 8060S
    __half* out_fp16,              // [H] in shared pinned memory
    int H,
    int FFN,
    int k_cold,
    hipStream_t stream);

// 8060S UMA-Side Split-K FlashDecoding for long-context Cold KV (32K..256K):
// Eliminates OCuLink 7.2 GB/s KV streaming bottleneck by computing partial attention
// directly on 8060S UMA (~220 GB/s), returning only:
//   partial_out_fp16 [n_q_heads, head_dim] (~12 KB)
//   partial_lse_f32  [n_q_heads]           (96 B)
//   partial_max_f32  [n_q_heads]           (96 B)
void launch_uma_splitk_flash_decode(
    const __half* Q_fp16,          // [n_q_heads, head_dim]
    const __half* K_cache_fp16,    // [n_kv_heads, kv_len, head_dim] in UMA
    const __half* V_cache_fp16,    // [n_kv_heads, kv_len, head_dim] in UMA
    float* split_out,              // [n_q_heads, n_splits, head_dim] scratch
    float* split_lse,              // [n_q_heads, n_splits] scratch
    float* split_max,              // [n_q_heads, n_splits] scratch
    __half* final_out_fp16,        // [n_q_heads, head_dim] in shared pinned memory
    float* final_lse,              // [n_q_heads] in shared pinned memory
    float* final_max,              // [n_q_heads] in shared pinned memory
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int kv_len,
    int n_splits,
    float scale,
    hipStream_t stream);

// R9700-side Online Softmax Merge of Hot (VRAM) + Cold (8060S UMA) attention results.
void launch_online_softmax_merge(
    __half* hot_out_fp16,          // [n_q_heads, head_dim] in-place merged result
    const float* hot_lse,          // [n_q_heads]
    const float* hot_max,          // [n_q_heads]
    const __half* cold_out_fp16,   // [n_q_heads, head_dim] from shared pinned memory
    const float* cold_lse,         // [n_q_heads]
    const float* cold_max,         // [n_q_heads]
    int n_q_heads,
    int head_dim,
    hipStream_t stream);

} // namespace uka::kernels
