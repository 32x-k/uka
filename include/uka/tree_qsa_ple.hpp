#pragma once
#include "uka/rope.hpp"
#include "uka/tree_spec.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace uka::kernels {

// ===========================================================================
// TreeSpec-aware PLE (Qwen3.8 layer-2 Per-Layer Embedding) + QSA tree verify.
//
// Both halves operate purely on the ancestor path of each node — committed
// state plus strict ancestors — so sibling branches can never leak into each
// other's activations, attention, or conv windows.
//
// PLE semantics are identical to the linear path (compute_ple_host +
// launch_ple_postops_batch / ple_dilated_conv_residual):
//   * 3-gram context: (tok(i), tok 1-back, tok 2-back) resolved along the
//     ancestor path; below the root it falls back to the committed
//     ple_prev[2] token history (oldest first) with the same EOS cutoff.
//   * Dilated 4-tap conv over the [hc_dim, 9] norm history: taps at distances
//     9, 6, 3 (committed hist columns or ancestor nodes) + current node norm.
// ===========================================================================

// Resolve the PLE 3-gram token context of every tree node along its ancestor
// path (host-side; the PLE embedding table itself stays host-resident exactly
// like the linear compute_ple_host path).
//
//   ctx[i][0] = t.tokens[i]                    (never cut)
//   ctx[i][1] = token 1 step above i           (parent, else ple_prev[1])
//   ctx[i][2] = token 2 steps above i          (grandparent, else committed)
// A negative or ==eos context token cuts the n-gram: that entry and every
// deeper one become `eos`, matching the serial cutoff rule.
// `committed` provides tokens at committed distances 1..2 below the root:
// committed[0] = ple_prev[1] (newest), committed[1] = ple_prev[0].
void tree_ple_contexts(const TreeSpec& t, const int32_t committed[2],
                       int32_t eos, int32_t* ctx /*out, [N][3]*/);

// Fused per-node PLE post-ops over the draft tree (two device launches):
//   key_n = rms(key) * gam_k, qry = rms(R_pre) * gam_q  (per hc group of H)
//   g     = sigmoid(sign*sqrt(|key_n . qry| * rsqrt(H)))   [N, hc]
//   gated = val[c % H] * g[c / H]; norm = rms(gated) * gam_c [N, hc_dim]
//   R[node][c] += gated + silu(w0*tap9 + w1*tap6 + w2*tap3 + w3*norm)
// where tap{9,6,3} are the node's ancestor-path norms at those distances, or
// the committed `hist` column when the path is shorter than the distance.
// `hist` is read-only; the committed update happens only in
// launch_tree_ple_commit after acceptance is known.
void launch_tree_ple_postops(const TreeSpec& t,
                             float* R,          // [N, hc_dim] inout
                             const float* key,  // [N, hc_dim] raw (pre-norm)
                             const float* val,  // [N, H]
                             const float* gam_k,  // [hc_dim]
                             const float* gam_q,  // [hc_dim]
                             const float* gam_c,  // [hc_dim]
                             const float* conv_w, // [hc_dim, 4]
                             const float* hist,   // [hc_dim, 9] read-only
                             float* gated,      // [N, hc_dim] out
                             float* norm,       // [N, hc_dim] out
                             int H, int hc, float eps, hipStream_t st);

// Dilated PLE conv residual over already-computed per-node gated/norm rows.
// This is the conv half of launch_tree_ple_postops and reads the committed
// history directly by ancestor depth, avoiding any per-node staging copies.
void launch_tree_ple_conv(const TreeSpec& t,
                          float* R,          // [N, hc_dim] inout
                          const float* gated,  // [N, hc_dim]
                          const float* norm,   // [N, hc_dim]
                          const float* hist,   // [hc_dim, 9] read-only
                          const float* conv_w, // [hc_dim, 4]
                          int hc_dim, hipStream_t st);

// Device-resident positions and ancestor paths can change between graph replays.
void launch_tree_ple_conv(const int32_t* positions, const int32_t* ancestors, int stride,
                          float* R, const float* gated, const float* norm,
                          const float* hist, const float* conv_w,
                          int nodes, int hc_dim, hipStream_t st);

// Accepted-path commit: replays the 9-column hist advance for the accepted
// nodes t.path_indices[0 .. n_keep-1] in path order (shift + col[8] = norm of
// that node). When ple_prev != nullptr it is the device-resident int32 pair
// [old, newest], updated in place with each accepted token.
void launch_tree_ple_commit(const TreeSpec& t, int n_keep,
                            const float* norm,  // [N, hc_dim]
                            float* hist,        // [hc_dim, 9] inout
                            int32_t* ple_prev,  // dev [2], nullable
                            int hc_dim, hipStream_t st);

// ===========================================================================
// QSA tree verify: depth-based RoPE + per-node tentative KV + ancestor-only
// attention + accepted-path compact commit. The committed prefix cache
// [0, pos0) is strictly read-only during verify.
// ===========================================================================

// Per-node Q RMSNorm + NeoX RoPE at position_ids[i] = base_pos + depth[i].
void launch_tree_qsa_q_norm_rope(const TreeSpec& t,
                                 const float* q_full,  // [N, n_head, 2*hd]
                                 const float* q_norm,  // [hd]
                                 __half* q_fp16,       // [N, n_head, hd]
                                 int n_head, int hd, int n_rot,
                                 RopeParams rope, float eps, hipStream_t st);

// Per-node K RMSNorm + RoPE + V store into the tentative buffers
// k_tent/v_tent [n_kv, N, hd] (FP16 or per-32-block INT8 + FP16 scales
// [n_kv, N, hd/32]).
void launch_tree_qsa_k_norm_rope_append(const TreeSpec& t,
                                        const float* k_raw,  // [N, n_kv, hd]
                                        const float* v_raw,  // [N, n_kv, hd]
                                        const float* k_norm, // [hd]
                                        __half* k_tent, __half* v_tent,
                                        int n_kv, int hd, int n_rot,
                                        RopeParams rope, float eps, hipStream_t st);

void launch_tree_qsa_k_norm_rope_append_q8(const TreeSpec& t,
                                           const float* k_raw, const float* v_raw,
                                           const float* k_norm,
                                           int8_t* k_q8, __half* k_sc,
                                           int8_t* v_q8, __half* v_sc,
                                           int n_kv, int hd, int n_rot,
                                           RopeParams rope, float eps, hipStream_t st);

// Ancestor-only tree attention: node i attends the committed prefix
// [0, pos0) plus tentative nodes j with bit j of ancestor_mask[i] (which is
// self-inclusive). Output is gated by sigmoid(q_full second half).
void launch_tree_qsa_attn_gated(const TreeSpec& t,
                                const __half* q_fp16,  // [N, n_head, hd]
                                const float* q_full,   // [N, n_head, 2*hd]
                                const __half* k_cache, // [n_kv, max_seq, hd] RO prefix
                                const __half* v_cache,
                                const __half* k_tent,  // [n_kv, N, hd]
                                const __half* v_tent,
                                float* out_f32,        // [N, n_head, hd]
                                int n_head, int n_kv, int hd,
                                int pos0, int max_seq, float scale,
                                hipStream_t st);

void launch_tree_qsa_attn_gated_q8(const TreeSpec& t,
                                   const __half* q_fp16, const float* q_full,
                                   const int8_t* k_q8, const __half* k_sc,
                                   const int8_t* v_q8, const __half* v_sc,
                                   const int8_t* k_tent_q8, const __half* k_tent_sc,
                                   const int8_t* v_tent_q8, const __half* v_tent_sc,
                                   float* out_f32,
                                   int n_head, int n_kv, int hd,
                                   int pos0, int max_seq, float scale,
                                   hipStream_t st);

// Accepted-path compact commit: tentative rows of nodes
// t.path_indices[0 .. n_keep-1] are copied into committed cache rows
// [pos0, pos0 + n_keep) in order (accepted rank r -> position pos0 + r).
void launch_tree_qsa_commit_kv(const TreeSpec& t, int n_keep,
                               const __half* k_tent, const __half* v_tent,
                               __half* k_cache, __half* v_cache,
                               int n_kv, int hd, int pos0, int max_seq,
                               hipStream_t st);

void launch_tree_qsa_commit_kv_q8(const TreeSpec& t, int n_keep,
                                  const int8_t* k_tent_q8, const __half* k_tent_sc,
                                  const int8_t* v_tent_q8, const __half* v_tent_sc,
                                  int8_t* k_q8, __half* k_sc,
                                  int8_t* v_q8, __half* v_sc,
                                  int n_kv, int hd, int pos0, int max_seq,
                                  hipStream_t st);

} // namespace uka::kernels
