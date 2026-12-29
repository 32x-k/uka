#pragma once
#include "uka/rope.hpp"
#include "uka/quant.hpp"
#include "uka/common_sampling.hpp"
#include "uka/tree_spec.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace uka { struct Exl3M1Route; }

namespace uka::kernels {

// Set per-device scratch buffer for UKA_Q8 dynamic x quantization (max K=10240 -> 12 KB)
void set_uka_q8_x_scratch(int8_t* x_q, float* x_d);

// Generic quantized GEMV dispatcher: y[N] = W[N, K] * x[K]
// Supports F32, BF16, Q8_0, Q4_K, Q5_1, Q5_K, Q6_K, UKA_Q8
// MIX1 BF16 pair layout, 4 streams, H=2048, rank=256.
void launch_mix_hc_decode(const void* W, const float* lo, const float* xn,
                          float* gate, float* mixed, hipStream_t stream);
// Flash-Next M=1 mixer, BF16 10240 -> 320 -> 10240 with F32 injection.
void launch_flash_hc_decode(const void* down, const void* up, const float* inject_w,
                            const float* xn, float* lo, float* gate, float* inject,
                            float* mixed, __half* mixed16, hipStream_t stream);
void launch_flash_router(const float* W, const float* x, float* logits,
                         const __half* mixed16, __half* mapped16, hipStream_t stream);
void launch_gemv_bf16_exact(const void* W, const float* x, float* y, int N, int K, hipStream_t stream);
// Wi and inject are optional. When present, Y receives SiLU(down / hc).
void launch_gemv_bf16_exact_batch(const void* W, const void* Wi, const float* x,
                                  float* y, float* inject, int N, int ni, int K, int hc,
                                  int T, hipStream_t stream);
void launch_gemv(
    TensorType type,
    const void* W,
    const float* x,
    float* y,
    int N,
    int K,
    hipStream_t stream);

// Batched GEMV: y[t*N + n] = W[N, K] * x[t*K + k].
// F32, BF16, Q4_K, Q5_K, Q6_K, Q8_0 and UKA_Q8 reuse weights for 2–16
// inputs. Q8 projections can force a wave-local sum to match fused QKV.
void launch_gemv_batch(
    TensorType type,
    const void* W,
    const float* x,
    float* y,
    int N,
    int K,
    int T,
    hipStream_t stream, bool allow_split_k = true);

// Dequantize one Q8_0 row from token_embd and replicate to R[hc, H]
void launch_embed_q8_0_to_hc(
    const void* token_embd_q8_0,
    int32_t token_id,
    float* R_out,
    int H,
    int hc,
    hipStream_t stream);

void launch_embed_q5_k_to_hc(
    const void* token_embd_q5_k,
    int32_t token_id,
    float* R_out,
    int H,
    int hc,
    hipStream_t stream);

// Grouped RMSNorm: for row r in [0..n_rows-1], gamma row is (r % n_groups)
void launch_rms_norm_grouped(
    const float* x,
    const float* gamma,
    float* y,
    int n_cols,
    int n_rows,
    int n_groups,
    float eps,
    hipStream_t stream);

// Hyper-Connection ops
void launch_gr_down_silu(float* lo, int hc_lr, int hc, hipStream_t stream);
void launch_gr_pre_gated(const float* xn, float* gate, float* mixed, int H, int hc, hipStream_t stream,
                         __half* mixed16 = nullptr, __half* mapped16 = nullptr);
void launch_gr_write(float* R, const float* block_out, const float* inject, int H, int hc, hipStream_t stream);

// PLE (Layer 1) post-ops
void launch_ple_gate(const float* key, const float* query, float* g, int H, int hc, hipStream_t stream);
void launch_ple_mul_gate(const float* value, const float* g, float* gated, int H, int hc, hipStream_t stream);
// Fused per-token PLE step (bit-exact vs the 6-kernel sequence). One launch per token.
void launch_ple_token_step(float* R, const float* key, const float* val,
                           const float* gam_q, const float* gam_c, const float* conv_w,
                           float* hist, float* gated_out, float* norm_out,
                           int T, int H, int hc, float eps, hipStream_t stream);
void launch_ple_dilated_conv_residual(
    float* R_inout,
    const float* gated,
    const float* normalized,
    const float* history, // [hc*H, 9]
    const float* conv_w,  // [hc*H, 4] F32
    int hc_dim,
    hipStream_t stream);
void launch_ple_history_advance(float* history, const float* normalized, int hc_dim, hipStream_t stream);

// GDN (Gated DeltaNet) ops
// conv_in/conv_out may alias (in-place update) or point at distinct parity-pool
// slots (immutable base -> scratch, zero-copy commit/rollback).
void launch_gdn_conv_silu_l2(
    const float* conv_in,  // [C, 3]
    float* conv_out,       // [C, 3]
    const float* qkv,      // [C]
    const float* conv_w,   // [C, 4]
    float* h_out,          // [C] (q: 0..2048, k: 2048..4096, v: 4096..10240)
    int C,
    int n_k_heads,
    int head_dim,
    float eps,
    hipStream_t stream);

// Fused GDN recurrence + output RMSNorm + sigmoid(z) gate
// state_in/state_out may alias (in-place) or be distinct parity-pool slots.
// Commit the accepted prefix of tree.path_indices. State and history may alias
// their corresponding inputs. The temporary buffers are used by short replay.
void launch_gdn_commit_replay(
    const TreeSpec& tree, int accepted, const float* state_in, float* state_out,
    const float* history_in, float* history_out, const float* raw_qkv, const float* conv_w,
    const float* verified_qkv, const float* gate, const float* beta,
    const float* z, const float* norm, float* conv_scratch, float* y_scratch,
    int channels, int h_k, int h_v, int head_dim, float eps, bool expanded, hipStream_t stream);

void launch_gdn_step_out_norm(
    const float* state_in, // [S, n_v_heads, S]
    float* state_out,      // [S, n_v_heads, S]
    const float* q,        // [n_k_heads, S]
    const float* k,        // [n_k_heads, S]
    const float* v,        // [n_v_heads, S]
    const float* gate,     // [n_v_heads]
    const float* beta,     // [n_v_heads]
    const float* z,        // [n_v_heads, S]
    const float* ssm_norm, // [S]
    float* y_out,          // [n_v_heads, S]
    int n_k_heads,
    int n_v_heads,
    int S,
    float eps,
    hipStream_t stream);

// QSA (Qwen Sparse Attention) ops (reads *pos_ptr on device so full layer is HIP-Graph capturable!)
void launch_qsa_q_norm_rope(
    const float* q_full,   // [n_head, 2 * head_dim]
    const float* q_norm,   // [head_dim]
    __half* q_out_fp16,    // [n_head, head_dim]
    int n_head,
    int head_dim,
    int n_rot,
    const int32_t* pos_ptr,
    RopeParams rope,
    float eps,
    hipStream_t stream);

void launch_qsa_k_norm_rope_append(
    const float* k_raw,    // [n_kv, head_dim]
    const float* v_raw,    // [n_kv, head_dim]
    const float* k_norm,   // [head_dim]
    __half* k_cache,       // [n_kv, max_seq, head_dim]
    __half* v_cache,       // [n_kv, max_seq, head_dim]
    int n_kv,
    int head_dim,
    int n_rot,
    const int32_t* pos_ptr,
    int max_seq,
    RopeParams rope,
    float eps,
    hipStream_t stream);

// Speculative-decode building blocks for remote KV.  The append variant
// separates the logical RoPE position from the physical scratch row; the
// commit kernel copies accepted scratch rows into the committed cache without
// ever letting rejected rows alias committed positions.
void launch_qsa_k_norm_rope_append_slot(
    const float* k_raw, const float* v_raw, const float* k_norm,
    __half* k_scratch, __half* v_scratch,
    int n_kv, int head_dim, int n_rot,
    const int32_t* rope_pos_ptr, const int32_t* scratch_pos_ptr,
    int scratch_slots, RopeParams rope, float eps, hipStream_t stream);

void launch_qsa_kv_commit_rows(
    const __half* k_scratch, const __half* v_scratch,
    __half* k_cache, __half* v_cache,
    int scratch_pos, int committed_pos, int rows,
    int n_kv, int head_dim, int scratch_slots, int max_seq,
    hipStream_t stream);

// Single-GPU Split-K (32-split, 8-KV-tiled) GQA-Fused FlashDecoding + sigmoid(q_gate) on R9700
constexpr int kQsaDecodeSplits = 32;
void launch_qsa_decode_attn_gated(
    const __half* q_fp16,  // [n_head, head_dim]
    const float* q_full,   // [n_head, 2 * head_dim] (second half = gate)
    const __half* k_cache, // [n_kv, max_seq, head_dim]
    const __half* v_cache, // [n_kv, max_seq, head_dim]
    float* part_o,         // [kQsaDecodeSplits, n_head, head_dim]
    float* part_m,         // [kQsaDecodeSplits, n_head]
    float* part_l,         // [kQsaDecodeSplits, n_head]
    float* out_f32,        // [n_head, head_dim]
    int n_head,
    int n_kv,
    int head_dim,
    const int32_t* pos_ptr,
    int max_seq,
    float scale,
    hipStream_t stream);

// Per-32-block INT8 KV Cache variants (--kv-int8: 47% less VRAM & nearly 2x less 128K KV bandwidth!)
void launch_qsa_k_norm_rope_append_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    int n_kv, int head_dim, int n_rot, const int32_t* pos_ptr,
    int max_seq, RopeParams rope, float eps, hipStream_t stream);

void launch_qsa_prefill_pool_keys(const float* raw, const float* norm, __half* cache,
                                  const int32_t* positions, int count, int stride, int n_rot,
                                  RopeParams rope, float eps, hipStream_t stream);
void launch_qsa_decode_pool_key(const float* raw, const float* norm, __half* cache,
                                const int32_t* pos, int n_rot, RopeParams rope, float eps, hipStream_t stream);

// The list contains min(n_tiles, 8 + top_k + 32) distinct physical tile IDs.
void launch_qsa_decode_tile_scores_only(const __half* query, const __half* cache, float* scores,
                                        int n_tiles, int top_k, hipStream_t stream,
                                        const int32_t* pos_ptr = nullptr);
void launch_qsa_decode_select(const __half* query, const __half* cache, float* scores,
                              int32_t* ids, int n_tiles, int top_k, hipStream_t stream,
                              const int32_t* pos_ptr = nullptr);

void launch_qsa_decode_select_batched(const __half* queries, const __half* cache,
                                      float* scores, int score_stride,
                                      int32_t* ids, int ids_stride,
                                      const int32_t* pos_arr, int N, int top_k,
                                      hipStream_t stream);

// Consecutive positions for linear verification, using decode's exact Q8 split order.
void launch_qsa_decode_batch_q8(
    const float* k_raw, const float* v_raw, const float* q_full,
    const float* k_norm, const float* q_norm, __half* q_fp16,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int rows, int n_head, int n_kv, int head_dim, int n_rot, const int32_t* positions,
    int max_seq, RopeParams rope, float eps, float scale, hipStream_t stream);

void launch_qsa_decode_attn_gated_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_ptr,
    int max_seq, float scale, hipStream_t stream, const int32_t* tile_ids = nullptr,
    int n_active_tiles = 0, int dynamic_top_k = -1);

// ---- Tree-verify single-pass ops -------------------------------------------
// One launch covers all N nodes with the same per-token math as the
// single-node kernels; recurrent inputs come from the staged slot of
// parent[n] (GDN) or the per-node ancestor KV table + anc_map (QSA).

void launch_gdn_conv_silu_l2_tree(
    const float* conv_base, float* conv_stag, const float* qkv,
    const float* conv_w, float* h_out, const int32_t* parent,
    int C, int n_k_heads, int head_dim, float eps, int N, hipStream_t stream);

void launch_gdn_step_out_norm_tree(
    const float* state_base, float* state_stag, const float* q, const float* k, const float* v,
    size_t q_str, size_t k_str, size_t v_str,
    const float* gate, const float* beta, const float* z, const float* ssm_norm,
    float* y_out, const int32_t* parent, int n_k_heads, int n_v_heads, int S, float eps,
    int N, hipStream_t stream, const int32_t* leaf_mask = nullptr);

// Fused variants (UKA_GDN_DECODE_FUSE=1): one launch each replaces
// {ab_gate_batch, conv_silu_l2_tree, expand_qk, v-row memcpy2d} and
// {step_tree, out_norm_sigmoid_tree}. Outputs are bit-identical; gate/beta
// are written straight into the persisted per-layer buffers, so the two
// gate/beta save memcpys are folded away as well.
void launch_gdn_tree_verify_prep(
    const float* conv_base, float* conv_stag, const float* qkv,
    const float* conv_w, float* h_expanded, const int32_t* parent,
    const float* W_alpha, const float* W_beta, const float* x_ab, int H,
    const float* dt_bias, const float* ssm_a,
    float* gate_out, float* beta_out, unsigned* done_ctr,
    int N, int C, int n_k_heads, int n_v_heads, float eps, hipStream_t stream);

// With y_fp16, y_out is scratch and the normalized rows go directly to y_fp16.
void launch_gdn_tree_step_norm(
    const float* state_base, float* state_stag, const float* q, const float* k, const float* v,
    size_t q_str, size_t k_str, size_t v_str,
    int qk_heads,
    const float* gate, const float* beta, const float* z, const float* ssm_norm,
    float* y_out, unsigned* done_ctr, const int32_t* parent,
    int n_k_heads, int n_v_heads, int S, float eps, int N, hipStream_t stream,
    __half* y_fp16 = nullptr, const int32_t* leaf_mask = nullptr);

void launch_qsa_q_norm_rope_tree(
    const float* q_full, const float* q_norm, __half* q_out_fp16,
    int n_head, int head_dim, int n_rot, const int32_t* pos_arr,
    RopeParams rope, float eps, int N, hipStream_t stream);

void launch_qsa_k_norm_rope_append_tree(
    const float* k_raw, const float* v_raw, const float* k_norm,
    __half* anc_k, __half* anc_v,
    int n_kv, int head_dim, int n_rot, const int32_t* pos_arr,
    RopeParams rope, float eps, int N, hipStream_t stream);

void launch_qsa_k_norm_rope_append_tree_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* anc_k, __half* anc_ks, int8_t* anc_v, __half* anc_vs,
    int n_kv, int head_dim, int n_rot, const int32_t* pos_arr,
    RopeParams rope, float eps, int N, hipStream_t stream);

void launch_qsa_tree_attn(
    const __half* q_fp16, const float* q_full,
    const __half* k_cache, const __half* v_cache,
    const __half* anc_k, const __half* anc_v,
    const int32_t* anc_map, int anc_stride, int base_pos,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_arr,
    int max_seq, float scale, int N, hipStream_t stream);

void launch_qsa_tree_attn_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc,
    const int8_t* v_q8, const __half* v_sc,
    const int8_t* anc_k, const __half* anc_ks,
    const int8_t* anc_v, const __half* anc_vs,
    const int32_t* anc_map, int anc_stride, int base_pos,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_arr,
    int max_seq, float scale, int N, hipStream_t stream);

// Sparse-indexer tree attention. tile_ids is [N][tile_stride] and follows the
// same sink/top-K/local ordering as single-token sparse decode.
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
    int max_seq, float scale, int N, hipStream_t stream);

// Twindex low-rank indexer support. The append kernel consumes the exact pooled
// indexer key row, writes the position-dependent shared mean row (fp32) and the
// fp16 residual code row. rows are absolute pooled 4-token rows starting at row0.
void launch_qsa_twx_append(const __half* exact_keys, float* mean_rows, __half* codes,
                           const float* mean, const float* proj_a,
                           int row0, int rows, RopeParams rope, hipStream_t stream,
                           const int32_t* pos_ptr = nullptr);
void launch_qsa_twx_stage(const __half* exact_keys, float* mean_rows, __half* codes,
                           const float* mean, const float* proj_a,
                           int row0, int rows, RopeParams rope, hipStream_t stream,
                           const int32_t* pos_ptr);
void launch_qsa_twx_helper_select(float* scores, int32_t* ids, int tiles, int count,
                                  bool prefill, hipStream_t stream);
void launch_qsa_twx_query(const __half* query, const float* proj_bt,
                          float* q_proj, hipStream_t stream);
void launch_qsa_twx_tile_scores(const __half* query, const float* q_proj,
                                const float* mean_rows, const __half* codes,
                                float* scores, int n_tiles, const int32_t* pos_ptr, int top_k,
                                hipStream_t stream);
void launch_qsa_decode_select_tiles_only(float* scores, int32_t* ids, int n_tiles, int top_k,
                                         hipStream_t stream, const int32_t* pos_ptr = nullptr);
// Requires tiles > 40 + top_k and top_k <= count <= min(tiles - 40, 256).
void launch_qsa_twx_prefill_select(const __half* query, const __half* cache,
                                    float* scores, int32_t* candidates, float* exact_scores,
                                    int32_t* ids, int tiles, int top_k, int count, hipStream_t stream, bool selected = false);

void launch_qsa_twx_select_candidates(float* scores, int32_t* candidates, int n_tiles,
                                      int cand_count, hipStream_t stream,
                                      const int32_t* pos_ptr = nullptr);
void launch_qsa_twx_rescore_candidates(const __half* query, const __half* cache,
                                       const int32_t* candidates, float* exact_scores,
                                       int cand_count, hipStream_t stream);
void launch_qsa_twx_select_final(float* exact_scores, const int32_t* candidates, int32_t* ids,
                                 int n_tiles, int top_k, int cand_count,
                                 hipStream_t stream, const int32_t* pos_ptr = nullptr);
void launch_qsa_decode_attn_gated_sparse(
    const __half* q_fp16, const float* q_full,
    const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int n_head, int n_kv, int head_dim, const int32_t* pos_ptr,
    int max_seq, float scale, hipStream_t stream,
    const int32_t* tile_ids, int n_active_tiles, int dynamic_top_k = -1);

// Tree indexer Q normalization. q_node_stride is 5*128 for fused [q|k] rows
// and 4*128 for split q-only rows; writes [N][4,128].
void launch_qsa_tree_idx_q_norm_rope(
    const float* qk_raw, const float* q_norm, __half* q_out_fp16,
    int q_node_stride, int n_rot, const int32_t* pos_arr, RopeParams rope, float eps,
    int N, hipStream_t stream);

// MoE ops
void launch_router_top10(
    const float* logits,   // [512]
    int32_t* ids_out,      // [10]
    float* weights_out,    // [10]
    int n_expert,
    int k,
    hipStream_t stream);

void launch_router_top10_m1(const float* logits, int32_t* ids, float* weights,
                            int n_expert, int k, const Exl3M1Route& route, hipStream_t stream);

void launch_router_top10_mirror(
    const float* logits,
    int32_t* ids_out,
    float* weights_out,
    int32_t* mirror_out,
    int n_expert,
    int k,
    hipStream_t stream);


// Fused multi-row 512x2560 F32 router score + top-K pick for tree verify.
// supported T values are 1..8; logits is [T,512] and may be consumed by tests.
void launch_router16_fused(
    const float* W,
    const float* x,
    float* logits,
    int32_t* ids_out,
    float* weights_out,
    unsigned* done_ctr,
    int T,
    int k,
    hipStream_t stream);

void launch_swiglu(const float* gate, const float* up, float* out, int n, hipStream_t stream);
void launch_shared_gate_scale(const float* x, const float* w_ginp_f32, float* shared_inout, int H, hipStream_t stream);
void launch_f32_to_fp16(const float* src, __half* dst, int n, hipStream_t stream);

// Fused kernels to eliminate wave drain / barrier tail latency across 48 layers:
// 1. Fused Q8_0 pair GEMV: y0 = W0*x (N0), y1 = W1*x (N1) in a single launch (reads x once!)
void launch_gemv_q8_0_pair(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const float* x, int K, hipStream_t stream);

// 2. Fused GDN alpha + beta + dt_bias + ssm_a -> beta_out, gate_out (all F32, 1 launch instead of 3!)
void launch_gdn_fused_ab_gate(
    const float* W_alpha, const float* W_beta,
    const float* dt_bias, const float* ssm_a,
    const float* x, float* beta_out, float* gate_out,
    int n_v_heads, int H, hipStream_t stream);
void launch_gdn_fused_ab_gate_batch(
    const float* W_alpha, const float* W_beta,
    const float* dt_bias, const float* ssm_a,
    const float* x, float* beta_out, float* gate_out,
    int n_v_heads, int H, int T, hipStream_t stream);

// 4. Fused MoE combine + Hyper-Connection residual write: R += 2*sigmoid(inject/hc) * (sh + hot + cold)
void launch_moe_combine_and_gr_write_batch(
    const float* shared_f32,
    const __half* hot_fp16,
    const __half* cold_fp16,
    const int* flags,
    const float* inject,
    float* R_inout,
    int T, int H, int hc, hipStream_t stream);
void launch_moe_combine_and_gr_write(
    const float* shared_f32,
    const __half* hot_fp16,
    const __half* cold_fp16,
    bool has_hot,
    bool has_cold,
    const float* inject,
    float* R_inout,
    int H,
    int hc,
    hipStream_t stream);

// 5. Fused HC down + scale(1/hc) + SiLU (Q8_0, N=320, K=10240 -> 1 launch instead of 2!)
void launch_hc_down_silu_q8_0(
    const void* W_down_q8_0,
    const float* xn,
    float* lo_out,
    int hc_lr,
    int hc_dim,
    int hc,
    hipStream_t stream);

// 6. Fused HC up + sigmoid + pre-gated sum (Q8_0, K=320 -> ZERO d_gate_hc VRAM traffic, 1 launch instead of 2!)
void launch_hc_up_pre_gated_q8_0(
    const void* W_up_q8_0,
    const float* lo,
    const float* xn,
    float* mixed_out,
    int H,
    int hc,
    int hc_lr,
    hipStream_t stream);

// 7. Fused QSA Q+K+V Q8_0 triple GEMV (1 launch instead of 3!)
void launch_gemv_q8_0_triple(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const void* W2, float* y2, int N2,
    const float* x, int K, hipStream_t stream);

void launch_gemv_uka_q8_pair(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const float* x, int K, hipStream_t stream);

void launch_gemv_uka_q8_triple(
    const void* W0, float* y0, int N0,
    const void* W1, float* y1, int N1,
    const void* W2, float* y2, int N2,
    const float* x, int K, hipStream_t stream);

void launch_hc_down_silu_inject_uka_q8(
    const void* W_down_uka_q8,
    const float* W_inject_f32,
    const float* xn_f32,
    float* lo_out,
    float* inject_out,
    int hc_lr,
    int hc_dim,
    int hc,
    hipStream_t stream);

void launch_hc_down_silu_uka_q8(
    const void* W_down_uka_q8,
    const float* xn_f32,
    float* lo_out,
    int hc_lr,
    int hc_dim,
    int hc,
    hipStream_t stream);

void launch_hc_up_pre_gated_uka_q8(
    const void* W_up_uka_q8,
    const float* lo,
    const float* xn,
    float* mixed_out,
    int H,
    int hc,
    int hc_lr,
    hipStream_t stream);

void launch_shared_gate_up_swiglu_uka_q8(
    const void* W_gate_uka_q8,
    const void* W_up_uka_q8,
    const float* x,
    float* out,
    int FFN,
    int H,
    hipStream_t stream);

// Fast GPU argmax over vocab logits
void launch_argmax_f32(const float* logits, int n, int32_t* out_id, hipStream_t stream,
                       const uint8_t* ban_mask = nullptr, float ban_penalty = 0.0f,
                       const uint32_t* tok_hist = nullptr, float repeat_penalty = 1.0f);

// Out-of-place repeat-penalty + ban-mask logits transform (host-sampler-identical order).
void launch_apply_logit_bias(const float* in, float* out, int n,
                             const uint8_t* ban_mask, float ban_penalty,
                             const uint32_t* tok_hist, float repeat_penalty, hipStream_t stream);

// Apply (token_id, delta) int32 op pairs to the GPU-resident sliding-window token
// histogram used for repeat-penalty sampling (atomic, order-insensitive).
// One or two (id, delta) pairs passed from host memory as kernel arguments.
void launch_hist_apply_pair(uint32_t* hist, const int32_t* host_ops, int n, hipStream_t stream);
void launch_hist_apply_ops(uint32_t* hist, const int32_t* ops, int n_ops, hipStream_t stream);

// Fast multi-block argmax (same max-value / lowest-index-tie semantics as
// launch_argmax_f32) reusing the sampler workspace — no ban/hist params; apply
// launch_apply_logit_bias first when penalties are needed.
void launch_gpu_argmax_fast(const float* logits, int32_t* out_token, int vocab, hipStream_t stream);

// scratch contains 2*vocab candidates. bits is one raw mt19937_64 draw.
bool launch_gpu_sample(const float* logits, int32_t* out, int vocab, SamplingParams params,
                       uint64_t bits, const uint32_t* counts, sampling::Candidate* scratch,
                       hipStream_t stream);
void launch_gpu_sample_top_kp(const float* logits, int32_t* out_token, int vocab,
                              float temperature, int top_k, float top_p,
                              uint64_t seed, hipStream_t stream);

// Also expose Q5_K GEMV + Hot-MoE on R9700 (supports Q4_K/Q5_K gate/up + Q5_1/Q4_K down)
void launch_gemv_q5_k(const void* W_q5_k, const float* x, float* y, int N, int K, hipStream_t stream);

struct HotExpertsArgs {
    const void* gate[16];
    const void* up[16];
    const void* down[16];
    float       w[16];
};

struct ColdExpertsArgs {
    int32_t ids[16];
    float   w[16];
};

void launch_fused_experts_r9700(
    TensorType gate_type,
    TensorType up_type,
    TensorType down_type,
    const HotExpertsArgs& args,
    const __half* x_fp16_vram,
    float* inter_buf,
    __half* out_fp16,
    int H,
    int FFN,
    int k_hot,
    hipStream_t stream);

void launch_fused_cold_moe_generic(
    TensorType gate_type, const void* W_gate_exps,
    TensorType up_type,   const void* W_up_exps,
    TensorType down_type, const void* W_down_exps,
    const __half* x_fp16,
    const ColdExpertsArgs& args,
    float* inter_buf,
    __half* out_fp16,
    int H,
    int FFN,
    int k_cold,
    hipStream_t stream);

// ---- Ultra-fast BlockQ8_1 + Hardware v_dot4_i32_iu8 (sudot4) Decode Kernels ----
// Quantizes activation x ONCE per shared input vector; all downstream Q8_0 / Q4_K GEMVs use hardware 4-way int8 dot!
void launch_quantize_q8_1(const float* x, BlockQ8_1* x_q8, int K, hipStream_t stream);

// Fuses hc_down (Q8_0 x F32 -> SiLU) AND hc_inject (F32) in 1 single launch (0 quantize overhead)!
void launch_hc_down_silu_inject_q8_0(
    const void* W_down_q8_0,
    const float* W_inject_f32,
    const float* xn_f32,
    float* lo_out,
    float* inject_out,
    int hc_lr,
    int hc_dim,
    int hc,
    hipStream_t stream);

void launch_shared_gate_up_swiglu_q8_1(
    const void* W_gate_q8_0,
    const void* W_up_q8_0,
    const BlockQ8_1* x_q8,
    float* out,
    int FFN,
    int H,
    hipStream_t stream);

void launch_fused_experts_r9700_q8_1(
    TensorType gate_type,
    TensorType up_type,
    TensorType down_type,
    const HotExpertsArgs& args,
    const BlockQ8_1* x_q8_vram,
    const __half* x_fp16_vram,
    float* inter_buf,
    __half* out_fp16,
    int H,
    int FFN,
    int k_hot,
    hipStream_t stream);

// Scratch for up to 16 rows, each routing to 8 distinct experts.
struct RoutedMoeGroups {
    static constexpr int max_rows = 16;
    static constexpr int slots = 8;
    static constexpr int experts = 256;
    struct Group {
        int expert;
        int count;
        int pairs[max_rows];
    };
    int count;
    Group groups[max_rows * slots];
};

bool supports_grouped_routed_moe(TensorType gate, TensorType up, TensorType down,
                                 int H, int FFN, int slots, int experts);
void launch_grouped_routed_moe(
    TensorType gate_type, TensorType up_type, TensorType down_type,
    const void* gate, const void* up, const void* down,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const int32_t* ids, const float* weights, const BlockQ8_1* x_q8,
    const __half* x_fp16, RoutedMoeGroups* groups, float* inter,
    float* down_rows, __half* out, int rows, hipStream_t stream);

// Device-dispatched all-hot MoE: router ids/weights and the hot-slot table stay
// on device, so decode does not need a per-layer host synchronization.
void launch_fused_experts_r9700_device(
    TensorType gate_type,
    TensorType up_type,
    TensorType down_type,
    const void* hot_gate_base,
    const void* hot_up_base,
    const void* hot_down_base,
    size_t gate_stride,
    size_t up_stride,
    size_t down_stride,
    const int32_t* hot_slot,
    const int32_t* router_ids,
    const float* router_w,
    const BlockQ8_1* x_q8_vram,
    const __half* x_fp16_vram,
    float* inter_buf,
    __half* out_fp16,
    int H,
    int FFN,
    int k_hot,
    hipStream_t stream, int rows = 1, int expert_count = 0);

void launch_fused_cold_moe_generic_q8_1(
    TensorType gate_type, const void* W_gate_exps,
    TensorType up_type,   const void* W_up_exps,
    TensorType down_type, const void* W_down_exps,
    const BlockQ8_1* x_q8,
    const __half* x_fp16,
    const ColdExpertsArgs& args,
    float* inter_buf,
    __half* out_fp16,
    int H,
    int FFN,
    int k_cold,
    hipStream_t stream);

void launch_hc_down_silu_inject_bf16(const void* Wd, const void* Wi, const float* x,
                                     float* lo, float* inject, int nd, int ni, int K, int hc,
                                     hipStream_t stream);

} // namespace uka::kernels
