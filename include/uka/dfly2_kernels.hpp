#pragma once
// DFly2 drafter HIP kernels (P6) — device counterparts of the host reference
// path in src/dfly2_draft.cpp + src/dfly2_loader.cpp (dfly2_qsa_attention_ref).
//
// Semantics mirror scripts/dfly2_student_proto.py: gated QSA12 attention over
// [paired-layer committed KV @ sparse index positions] + the draft block's own
// K/V rows. The launchers here assume the QSA geometry constraints of the
// target (hd % 32 == 0, hd <= 256 so each wave32 lane owns <= 8 dims).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace uka::kernels {

// Block QKV prepare for one draft block: for each (row, head) — RMSNorm +
// NeoX partial RoPE (pairs (i, i + n_rot/2) on the first n_rot dims) written
// as fp16; the gate half of q_gated is the raw q_proj output (un-normed).
void launch_dfly2_qkv_prepare(
    const float*    q_full,    // [B, n_q, 2*hd] f32 (Q ∥ gate)
    const float*    k_raw,     // [B, n_kv, hd]
    const float*    v_raw,     // [B, n_kv, hd]
    const float*    q_norm,    // [hd]
    const float*    k_norm,    // [hd]
    __half*         q_gated,   // [B, n_q, 2*hd] fp16 out
    __half*         blk_k,     // [B, n_kv, hd] fp16 out
    __half*         blk_v,     // [B, n_kv, hd] fp16 out
    const int32_t*  pos,       // [B] absolute row positions (device)
    int B, int n_q, int n_kv, int hd, int n_rot,
    float freq_base, float eps, hipStream_t stream);

// Gated sparse block attention — device twin of dfly2_qsa_attention_ref:
// online softmax over the expanded sparse context positions followed by the
// visible block rows (causal or bidirectional), sigmoid gate applied at the
// end. One thread block per (block_row, q_head); wave32.
void launch_dfly2_qsa_attn(
    const __half*  q_gated,    // [B, n_q, 2*hd]  Q ∥ gate
    const __half*  blk_k,      // [B, n_kv, hd]
    const __half*  blk_v,      // [B, n_kv, hd]
    const __half*  ctx_k,      // [n_kv, seq_cap, hd]  committed fp16
    const __half*  ctx_v,      // [n_kv, seq_cap, hd]
    const int32_t* ctx_pos,    // expanded sparse positions [n_ctx]
    int n_ctx, int ctx_len,
    float* out,                // [B, n_q, hd]
    int B, int n_q, int n_kv, int hd,
    int64_t ctx_head_stride, int64_t ctx_seq_stride,
    int causal_block, hipStream_t stream);

} // namespace uka::kernels
