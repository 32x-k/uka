#pragma once
// DFly2 drafter HIP kernels (P6) — device counterparts of the host reference
// path in src/dfly2_draft.cpp + src/dfly2_loader.cpp (dfly2_qsa_attention_ref).
//
// Semantics mirror scripts/dfly2_student_proto.py: gated QSA12 attention over
// [paired-layer committed KV @ sparse index positions] + the draft block's own
// K/V rows. The launchers here assume the QSA geometry constraints of the
// target (hd % 32 == 0, hd <= 256 so each wave32 lane owns <= 8 dims).

#include "uka/rope.hpp"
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
    RopeParams rope, float eps, hipStream_t stream);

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

// ---------------------------------------------------------------------------
// Full student forward — small fp32 primitives driven by
// launch_dfly2_student_forward (device twin of dfly2_draft_forward).
// ---------------------------------------------------------------------------

// y[n] = W[n,:] . x — one block per output row, fp32 weights/activations.
void launch_dfly2_gemv(const float* w, const float* x, float* y,
                       int64_t n, int64_t k, hipStream_t stream);

// y = x ./ rms(x) * gamma (one block).
void launch_dfly2_rmsnorm(const float* x, const float* gamma, float* y,
                          int n, float eps, hipStream_t stream);

// y += x elementwise.
void launch_dfly2_axpy(float* y, const float* x, int64_t n, hipStream_t stream);

// h[r,:] += v[:] broadcast (tap fusion adds one vector to all block rows).
void launch_dfly2_add_bcast(float* h, const float* v, int rows, int64_t cols,
                            hipStream_t stream);

// h[r,:] = emb[toks[r],:] — block input gather.
void launch_dfly2_embed_rows(const float* emb, const int32_t* toks, float* h,
                             int rows, int64_t cols, hipStream_t stream);

// u[i] *= silu(g[i]) = g[i]*sigmoid(g[i]).
void launch_dfly2_swiglu(const float* g, float* u, int64_t n, hipStream_t stream);

// toks[r] = argmax(logits[r,:]), probs[r] = softmax mass at the argmax.
void launch_dfly2_argmax_prob(const float* logits, int rows, int64_t vocab,
                              int32_t* toks, float* probs, hipStream_t stream);

// Per-layer device weight pointers (fp32 staging of the checkpoint).
struct Dfly2DevLayer {
    const float *input_norm, *post_attn_norm, *q_norm, *k_norm;
    const float *q_proj, *k_proj, *v_proj, *o_proj;
    const float *gate_proj, *up_proj, *down_proj;
};

// Device-resident checkpoint (all f32). Null optional tensors when the
// checkpoint lacks the group — the driver skips the corresponding fusion.
struct Dfly2DevWeights {
    const float *token_embd;   // [V, H]
    const float *lm_head;      // [V, H]
    const float *fc;           // [H, 5H] tap fusion
    const float *hidden_norm;  // [H]
    const float *eh_proj;      // [H, 2H]
    const float *eh_e_norm;    // [H]
    const float *eh_h_norm;    // [H]
    const float *final_norm;   // [H]
    const float *corr_gate;    // [H, 2H]
    const float *corr_up;      // [H, 2H]
    const float *corr_down;    // [H, H]
    const float *corr_h_norm;  // [H]
    const float *corr_e_norm;  // [H]
    Dfly2DevLayer layers[8];
    int n_layers;
};

// Committed paired-layer KV on device (zero-copy view into the engine's
// k_cache_/v_cache_) + the expanded context positions for this layer.
struct Dfly2DevCtx {
    const __half* k;              // [n_kv, seq_cap, hd] committed fp16
    const __half* v;
    int64_t head_stride, seq_stride;
    int len;                      // committed rows
    const int32_t* pos;           // expanded sparse+local positions [n_pos]
    int n_pos;
};

// Scalars needed by the forward (subset of Dfly2Config, kept POD so the
// launcher stays callable without the loader header).
struct Dfly2FwdGeom {
    int hidden, inter, head_dim, n_q, n_kv, block_rows, vocab;
    int rope_dim;
    RopeParams rope{10000000.f};
    float rms_eps;
    uint32_t mask_token_id;
    int causal_block;
    int has_tap_fusion, has_mtp_fusion, has_hidden_correction;
};

// Scratch workspace, sized for B<=16 block rows (see dfly2_draft_gpu.cpp).
struct Dfly2DevScratch {
    float *h;         // [B, H]
    float *xn;        // [H]
    float *cat;       // [2H]
    float *tmp;       // [max(qo, qi, ko, H)]
    float *qf;        // [B, n_q*2*hd]
    float *kr, *vr;   // [B, n_kv*hd]
    __half *q_gated;  // [B, n_q*2*hd]
    __half *blk_k, *blk_v;  // [B, n_kv*hd]
    float *attn;      // [B, n_q*hd]
    float *mlp_a, *mlp_b;   // [I]
    float *hn;        // [B, H]
    float *e_prev;    // [H]
    float *logits;    // [B-1, V]
    int32_t *row_tok; // [B]
    int32_t *pos_dev; // [B]
    int32_t *out_tok; // [B-1]
    float   *out_prob;// [B-1]
};

// Runs the whole student block-parallel forward on device and writes the
// per-slot argmax tokens / top-1 probs into s.out_tok/out_prob (device).
// anchor_hidden_dev / taps_dev may be null (fusion skipped / zero input).
bool launch_dfly2_student_forward(const Dfly2DevWeights& w,
                                  const Dfly2DevCtx* ctx, int n_pairs,
                                  const Dfly2FwdGeom& g,
                                  int32_t anchor_tok, int anchor_pos,
                                  const float* anchor_hidden_dev,
                                  const float* taps_dev,
                                  Dfly2DevScratch& s, hipStream_t stream);

} // namespace uka::kernels
