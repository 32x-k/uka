#pragma once
#include "uka/rope.hpp"
#include "uka/quant.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace uka::kernels {

// Register-tiled quantized GEMM for Prefill: Y[T, N] = X[T, K] * W[N, K]^T
// Reads each weight block ONCE and accumulates up to 8 tokens simultaneously in registers!
void launch_gemm(
    TensorType type,
    const void* W,
    const float* X,   // [T, K]
    float* Y,         // [T, N]
    int T,
    int N,
    int K,
    hipStream_t stream);

// gfx1201, EXL3 BF16 HC down [320, 10240], T >= 16.
void launch_flash_hc_down(const void* w, const float* x, float* y, int T, hipStream_t stream);

// gfx1201, EXL3 BF16 HC up [10240, 320] and four-stream gated read, T >= 16.
void launch_flash_hc_up_gr(const void* w, const float* lo, const float* xn, float* mixed,
                           int T, hipStream_t stream);

// MIX1 WMMA HC up [8192,256] and four-stream gated mix [T,2048].
void launch_mix_hc_up_gr(const float* w, const float* lo, const float* xn, float* mixed,
                         int T, hipStream_t stream);

// Batched token embedding (Q8_0) -> R[T, hc, H]
void launch_embed_q8_0_to_hc_batch(
    const void* token_embd_q8_0,
    const int32_t* token_ids_dev,
    float* R_out,
    int T,
    int H,
    int hc,
    hipStream_t stream);

void launch_embed_q5_k_to_hc_batch(
    const void* token_embd_q5_k,
    const int32_t* token_ids_dev,
    float* R_out,
    int T,
    int H,
    int hc,
    hipStream_t stream);

// Batched Hyper-Connection ops
void launch_gr_down_silu_batch(float* lo, int T, int hc_lr, int hc, hipStream_t stream);
void launch_gr_pre_gated_batch(const float* xn, float* gate, float* mixed, int T, int H, int hc, hipStream_t stream,
                               bool discard_gate = false);
void launch_gr_pre_gated_batch_fp16(const float* xn, float* gate, float* mixed, __half* mixed16, int T, int H, int hc, hipStream_t stream);
// Emit the same rounded activation into the shared helper mapping.
void launch_gr_pre_gated_batch_fp16(const float* xn, float* gate, float* mixed, __half* mixed16,
                                    __half* exchange, int T, int H, int hc, hipStream_t stream);
void launch_mix_gr_write_norm(float* residual, const float* bo, const float* inj, const float* gamma,
                              float* y, int T, float eps, hipStream_t stream);
void launch_gr_write_batch(float* R, const float* block_out, const float* inject, int T, int H, int hc, hipStream_t stream);

// Batched PLE (Layer 1)
void launch_ple_postops_batch(
    float* R_inout,      // [T, hc*H]
    float* key,          // [T, hc*H]
    float* qry,          // [T, hc*H]
    const float* val,    // [T, H]
    float* g,            // [T, hc]
    float* gated,        // [T, hc*H]
    float* norm_out,     // [T, hc*H]
    float* hist,         // [hc*H, 9] updated in-place
    const float* w_nk,
    const float* w_nq,
    const float* w_nc,
    const float* w_conv, // [hc*H, 4]
    int T,
    int H,
    int hc,
    float eps,
    hipStream_t stream);

// Fused Chunk-GDN: keeps state[head, col, 128] in REGISTERS across all T tokens!
// Eliminates T-1 full VRAM round-trips of the 108 MiB GDN state!
// conv_in/conv_out may alias (in-place) or be distinct parity-pool slots.
void launch_gdn_chunk_conv_silu_l2(
    const float* conv_in, // [C, 3] input window
    float* conv_out,      // [C, 3] receives the shifted window
    const float* qkv,    // [T, C]
    const float* conv_w, // [C, 4]
    float* h_out,        // [T, C]
    int T,
    int C,
    int n_k_heads,
    int S,
    float eps,
    hipStream_t stream);

void launch_gdn_chunk_alpha_beta_gate(
    const float* alpha,   // [T, h_v]
    const float* dt_bias, // [h_v]
    const float* ssm_a,   // [h_v]
    float* beta_inout,    // [T, h_v]
    float* gate_out,      // [T, h_v]
    int T,
    int h_v,
    hipStream_t stream);

// state_in/state_out may alias (in-place) or be distinct parity-pool slots;
// the running state is register-resident, so only the initial load / final
// store differ (zero-copy base -> scratch commit and replay).
void launch_gdn_chunk_step_out_norm(
    const float* state_in,// [h_v, S, S] coalesced layout input state
    float* state_out,     // [h_v, S, S] receives the state after T tokens
    const float* h_all,   // [T, C] (q:0..2048, k:2048..4096, v:4096..10240)
    const float* gate,    // [T, h_v]
    const float* beta,    // [T, h_v]
    const float* z,       // [T, h_v*S]
    const float* ssm_norm,// [S]
    float* y_out,         // [T, h_v*S]
    int T,
    int C,
    int h_k,
    int h_v,
    int S,
    float eps,
    hipStream_t stream);

// MIX1 prefill only, S=128 and contiguous value-head groups. Returns
// false without launching if the chunk or QKV workspace cannot fit WY.
// On gfx1201, attention may supply T * h_v * 128 idle floats for
// packed Q and K. Otherwise leave it null for the shared-memory sweep.
bool launch_mix_gdn_wy(float* state, const float* h, const float* gate, const float* beta,
                       const float* z, const float* norm, float* y, float* dead_qkv,
                       int T, int C, int h_k, int h_v, float eps, hipStream_t stream, float* attention = nullptr);

// ---- Fused GDN Verify (T <= kMaxVerifyT, S == 128) ----
// One launch replacing gdn_chunk_conv_silu_par + gdn_chunk_conv_save_state +
// gdn_chunk_l2_norm + gdn_chunk_alpha_beta_gate + the 4 rollback-snapshot D2D
// copies (bit-identical outputs). h is emitted in packed [T,C] (GGUF) and/or
// expanded [T,3*h_v*S] (EXL3) layout directly.
//   alpha_in/beta_in: element-wise gate/beta preprocessing from precomputed
//     [T,h_v] GEMM logits (GGUF path; may both be nullptr).
//   W_alpha/W_beta/x_ab: fused F32 alpha+beta GEMV mode, one 256-thread block
//     per (t, head) (EXL3 path; W_alpha != nullptr selects this mode).
//   done_ctr[h_v] is zeroed for launch_gdn_verify_step_norm.
//   exl3_conv: conv-sum operand order matching gdn_conv_silu_kernel (single-
//     token, EXL3 path); false matches gdn_chunk_conv_silu_par_kernel (GGUF).
void launch_gdn_verify_prep(
    const float* conv_in,       // [C,3] input window (parity base)
    float* conv_out,            // [C,3] receives the shifted window (parity scratch)
    const float* qkv,           // [T,C]
    const float* conv_w,        // [C,4]
    float* qkv_save,            // [T,C] raw qkv copy for rollback (or nullptr)
    float* h_packed,            // [T,C] packed h_out (or nullptr)
    float* h_expanded,          // [T,3*h_v*S] expanded h_out (or nullptr)
    const float* alpha_in,      // [T,h_v] (or nullptr)
    const float* beta_in,       // [T,h_v] (or nullptr)
    const float* W_alpha,       // [h_v,H] (or nullptr)
    const float* W_beta,        // [h_v,H]
    const float* x_ab,          // [T,H]
    int H,
    const float* dt_bias,       // [h_v]
    const float* ssm_a,         // [h_v]
    float* gate_out,            // [T,h_v]
    float* beta_out,            // [T,h_v]
    unsigned* done_ctr,         // [h_v]
    int T,
    int C,
    int h_k,
    int h_v,
    float eps,
    bool exl3_conv,
    hipStream_t stream, bool mix_prefill = false);

// Register-resident GDN verify scan + fused output RMSNorm/sigmoid(z) gate in
// ONE launch (replaces gdn_chunk_step_kernel + gdn_chunk_out_norm_sigmoid).
// The last block per v-head normalizes the [T,S] rows in place after a
// threadfence+ticket handoff (bit-identical). q/k/v are row bases with the
// given t-stride. Q/K heads are interleaved by default (h % qk_heads).
// Pass the number of contiguous value heads per group for packed EXL3 Q/K.
// Requires S == 128 and done_ctr[h_v] zeroed beforehand (verify_prep does it).
void launch_gdn_verify_step_norm(
    const float* state_in,      // [h_v,S,S] input state (parity base)
    float* state_out,           // [h_v,S,S] receives the state after T tokens
    const float* q,             // [T,stride]
    const float* k,             // [T,stride]
    const float* v,             // [T,stride]
    size_t stride,
    int qk_heads,
    const float* gate,          // [T,h_v]
    const float* beta,          // [T,h_v]
    const float* z,             // [T,h_v*S]
    const float* ssm_norm,      // [S]
    float* y_out,               // [T,h_v*S]
    unsigned* done_ctr,         // [h_v]
    int T,
    int h_v,
    int S,
    float eps,
    hipStream_t stream, int qk_group_size = 0);

// Batched QSA (Causal FlashAttention + RoPE + Gate)
void launch_qsa_k_norm_rope_append_batch(
    const float* k_raw,  // [T, n_kv*hd]
    const float* v_raw,  // [T, n_kv*hd]
    const float* k_norm, // [hd]
    __half* k_cache,     // [n_kv, max_seq, hd]
    __half* v_cache,     // [n_kv, max_seq, hd]
    int T,
    int n_kv,
    int hd,
    int n_rot,
    int pos0,
    int max_seq,
    RopeParams rope,
    float eps,
    hipStream_t stream);

void launch_qsa_q_norm_rope_batch(
    const float* q_full, // [T, n_head*2*hd]
    const float* q_norm, // [hd]
    __half* q_out_fp16,  // [T, n_head*hd]
    int T,
    int n_head,
    int hd,
    int n_rot,
    int pos0,
    RopeParams rope,
    float eps,
    hipStream_t stream);

// Pack selected full tiles followed by [chunk_start, length) for each KV head.
// chunk_start is rounded down to 32 so the unaligned prefix stays visible.
void launch_qsa_prefill_gather(const __half* k, const __half* v, __half* sk, __half* sv,
                               const int32_t* ids, int selected, int kv, int stride,
                               int chunk_start, int length, hipStream_t stream);

void launch_qsa_prefill_attn_gated(
    const __half* q_fp16,  // [T, n_head*hd]
    const float* q_full,   // [T, n_head*2*hd]
    const __half* k_cache, // [n_kv, max_seq, hd]
    const __half* v_cache, // [n_kv, max_seq, hd]
    float* out_f32,        // [T, n_head*hd]
    int T,
    int n_head,
    int n_kv,
    int hd,
    int pos0,
    int max_seq,
    float scale,
    hipStream_t stream, bool mix = false);

// MIX HD=256, GQA divisible by four. Window is a positive multiple of 32.
// Stage buffers hold kv * window * 256 halves each, m/l hold T * heads floats.
void launch_qsa_prefill_windowed(const __half* q, const float* full, const __half* k, const __half* v,
                                 float* out, __half* stage_k, __half* stage_v, float* m, float* l,
                                 int T, int heads, int kv, int pos, int stride, int window, hipStream_t stream);

// Device-pos0 variants of QSA batch kernels (for HIP Graph capture of speculative verify!)
void launch_qsa_k_norm_rope_append_batch_devpos(
    const float* k_raw, const float* v_raw, const float* k_norm,
    __half* k_cache, __half* v_cache,
    int T, int n_kv, int hd, int n_rot, const int32_t* pos0_ptr, int max_seq,
    RopeParams rope, float eps, hipStream_t stream);

void launch_qsa_q_norm_rope_batch_devpos(
    const float* q_full, const float* q_norm, __half* q_out_fp16,
    int T, int n_head, int hd, int n_rot, const int32_t* pos0_ptr,
    RopeParams rope, float eps, hipStream_t stream);

constexpr int kVerifyQsaSplits = 32;

void launch_qsa_prefill_decode_order(
    const __half* q_fp16, const float* q_full, const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int T, int n_head, int n_kv, int hd, const int32_t* pos0_ptr, int max_seq,
    float scale, hipStream_t stream);

void launch_qsa_verify_attn_gated_splitk_devpos(
    const __half* q_fp16, const float* q_full,
    const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, const int32_t* pos0_ptr, int max_seq,
    float scale, hipStream_t stream);

// Per-32-block INT8 KV Cache variants for Prefill & Speculative Verify (--kv-int8)
void launch_qsa_k_norm_rope_append_batch_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    int T, int n_kv, int hd, int n_rot, int pos0, int max_seq,
    RopeParams rope, float eps, hipStream_t stream);

void launch_qsa_k_norm_rope_append_batch_devpos_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    int T, int n_kv, int hd, int n_rot, const int32_t* pos0_ptr, int max_seq,
    RopeParams rope, float eps, hipStream_t stream);

void launch_qsa_prefill_attn_gated_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq,
    float scale, hipStream_t stream);

// QSA Sparse Indexer + Tile-Sparse FlashAttention-2 (128K Prefill acceleration)
constexpr int kMaxSparseTiles = 128;

void launch_qsa_idx_k_norm_rope_pool_batch(
    const float* k_raw, const float* k_norm, __half* idx_k_cache,
    int T, int hd, int n_rot, int pos0, RopeParams rope, float eps, hipStream_t stream);

void launch_qsa_idx_q_norm_rope_batch(
    const float* q_raw, const float* q_norm, __half* idx_q_fp16,
    int T, int n_idx_head, int hd, int n_rot, int pos0, RopeParams rope, float eps, hipStream_t stream,
    const int32_t* pos_ptr = nullptr);

void launch_qsa_idx_select_tiles(
    const __half* idx_q_fp16, const __half* idx_k_cache,
    int32_t* tile_ids, int32_t* tile_cnt,
    int T, int pos0, int top_k_tiles, int sink_tiles, int local_tiles,
    int max_tiles_per_q, hipStream_t stream);

void launch_qsa_prefill_attn_gated_q8_sparse(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    const int32_t* tile_ids, const int32_t* tile_cnt, int max_tiles_per_q,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq,
    float scale, hipStream_t stream);

void launch_qsa_verify_attn_gated_splitk_devpos_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    float* part_o, float* part_m, float* part_l,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, const int32_t* pos0_ptr, int max_seq,
    float scale, hipStream_t stream);

// Batched MoE Router + Shared + Grouped Experts
void launch_router_top10_batch(
    const float* logits, // [T, n_expert]
    int32_t* ids_out,    // [T, k]
    float* weights_out,  // [T, k]
    int T,
    int n_expert,
    int k,
    hipStream_t stream);

void launch_shared_gate_scale_batch(
    const float* x,       // [T, H]
    const float* w_ginp,  // [H]
    float* shared_inout,  // [T, H]
    int T,
    int H,
    hipStream_t stream);

struct MoeWmmaTask {
    int32_t g;   // expert index in [0..n_active)
    int32_t p0;  // start pair index
    int32_t m;   // number of pairs in this tile (1..64)
};

// Packed task: TWO experts share one 64-row CTA (expert0 -> rows 0..31, expert1 -> rows 32..63).
// Used to fill WMMA M-tiles for small groups / remainder tiles that would otherwise idle rows.
struct MoeWmmaPairTask {
    int32_t g0, p0, m0;  // expert0: rows 0..31 (m0 in 1..32)
    int32_t g1, p1, m1;  // expert1: rows 32..63 (m1 in 1..32)
};


// GPU test hooks for the K-quant Stage 2 WMMA implementation.
void launch_test_dequant_q6k_8(
    const void* w_ptr, size_t blk_idx, __half* out, hipStream_t stream);
void launch_test_grouped_moe_stage2_wmma_k(
    TensorType down_type,
    const void* const* down_ptrs,
    const MoeWmmaTask* tasks,
    const int32_t* pair_tok_idx,
    const float* pair_weights,
    const float* inter_buf,
    const int32_t* pair_router_slot,
    float* slot_scratch,
    float* out_accum_f32,
    int n_tasks, int H, int FFN, int n_tokens, int top_k, hipStream_t stream);
void launch_test_grouped_moe_stage2_scalar(
    TensorType down_type,
    const void* const* down_ptrs,
    const int32_t* group_offsets,
    const int32_t* pair_tok_idx,
    const float* pair_weights,
    const float* inter_buf,
    float* out_accum_f32,
    int n_active, int H, int FFN, hipStream_t stream);

// Grouped Batched MoE Expert execution (used on BOTH R9700 Hot and 8060S Cold UMA!):
// Processes `n_active` unique experts, each with its own contiguous slice [offsets[g]..offsets[g+1])
// of routed (token_idx, router_weight) pairs!
// Large groups (>= wmma_min_m tokens) run on native RDNA 4/3.5 32x64x32 FP16 WMMA Tensor Cores;
// small groups (< wmma_min_m tokens) run on bandwidth-optimal zero-LDS register-tiled kernels.
void launch_grouped_moe_experts(
    TensorType gate_type, const void* const* gate_ptrs, // [n_active]
    TensorType up_type,   const void* const* up_ptrs,   // [n_active]
    TensorType down_type, const void* const* down_ptrs, // [n_active]
    const int32_t* group_offsets, // [n_active + 1]
    const int32_t* pair_tok_idx,  // [total_pairs]
    const float*   pair_weights,  // [total_pairs]
    const MoeWmmaTask* wmma_tasks,// [n_wmma_tasks] (groups with >= wmma_min_m tokens, tiled by 64)
    int n_wmma_tasks,
    const MoeWmmaPairTask* pair_tasks, // [n_pair_tasks] (two <=32-row slices packed per CTA; may be null)
    int n_pair_tasks,
    int wmma_min_m,
    const __half*  X_fp16,        // [T, H]
    float*         inter_buf,     // [total_pairs, FFN]
    float*         out_accum_f32, // [T, H] (zeroed before call, atomicAdd accumulated)
    int n_active,
    int H,
    int FFN,
    hipStream_t stream,
    const int32_t* pair_router_slot = nullptr,
    float*         slot_scratch = nullptr,
    int            n_tokens = 0,
    int            top_k = 0);

void launch_add_fp32_to_fp32(float* dst, const float* src, int n, hipStream_t stream);
void launch_f32_to_fp16_batch(const float* src, __half* dst, int n, hipStream_t stream);
void launch_f32_to_q8_32_batch(const float* src, int8_t* dst_q, __half* dst_sc, int n, hipStream_t stream);
void launch_q8_32_add_to_fp32(float* dst, const int8_t* src_q, const __half* src_sc, int n, hipStream_t stream);

// Fused Speculative Verify kernels for T in {2, 3, 4, 6, 8} (zero-gate-traffic + fused pair/triple!)
void launch_hc_down_silu_inject_uka_q8_tN(
    const void* W_down_uka_q8, const float* W_inject_f32,
    const float* xn_f32, float* lo_out, float* inject_out,
    int T, int hc_lr, int hc_dim, int hc, hipStream_t stream);

void launch_hc_up_pre_gated_uka_q8_tN(
    const void* W_up_uka_q8, const float* lo, const float* xn, float* mixed_out,
    int T, int H, int hc, int hc_lr, hipStream_t stream);

void launch_gemm_uka_q8_pair_tN(
    const void* W0, float* Y0, int N0,
    const void* W1, float* Y1, int N1,
    const float* X, int T, int K, hipStream_t stream);

void launch_gemm_uka_q8_triple_tN(
    const void* W0, float* Y0, int N0,
    const void* W1, float* Y1, int N1,
    const void* W2, float* Y2, int N2,
    const float* X, int T, int K, hipStream_t stream);

void launch_shared_gate_up_swiglu_uka_q8_exact_tN(
    const void* W_gate_uka_q8, const void* W_up_uka_q8,
    const float* X, float* out, int T, int FFN, int H, hipStream_t stream);

void launch_shared_gate_up_swiglu_uka_q8_tN(
    const void* W_gate_uka_q8, const void* W_up_uka_q8,
    const float* X, float* out, int T, int FFN, int H, hipStream_t stream);

// Ultra-fast T<=4 Grouped MoE using BlockQ8_1 + hardware sudot4 (half register pressure = 2x occupancy!)
void launch_grouped_moe_experts_t4_q8_1(
    TensorType gate_type, const void* const* gate_ptrs,
    TensorType up_type,   const void* const* up_ptrs,
    TensorType down_type, const void* const* down_ptrs,
    const int32_t* group_offsets, const int32_t* pair_tok_idx, const float* pair_weights,
    const BlockQ8_1* X_q8_1, const __half* X_fp16,
    float* inter_buf, float* out_accum_f32,
    int n_active, int H, int FFN, hipStream_t stream);

} // namespace uka::kernels
