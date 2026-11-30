#pragma once
// DFly2 QSA12 Sparse Attention — schema + host reference implementation (P5).
//
// The DFly2 student's attention block reuses the *committed* K/V of its paired
// target QSA layer directly (KV Share — the student has no context K/V
// projection of its own) and the sparse tile selection made by the target's
// learned indexer at the block anchor position (Index Share). On top of the
// selected context it attends to the draft block's own rows (anchor + mask
// rows, K/V produced by the student's k/v_proj).
//
// GQA layout is QSA-compatible ("QSA12" = the 24Q/2KV = 12:1 GQA ratio of the
// Qwen3.8-Flash-Next target): n_q query heads map onto n_kv committed KV
// heads, kv_head = q_head / (n_q / n_kv). Attention is gated exactly like the
// target QSA layers: the q_proj output packs [Q | g] per head (2*hd floats),
// and the head output is scaled elementwise by sigmoid(g).
//
// Context addressing contract (matches the engine's committed caches):
//   k/v cache: fp16 [n_kv][seq_cap][hd] per paired layer, positions already
//              RMSNorm'd + NeoX-RoPE'd by the target — the student only reads.
//   sparse index: tile ids chosen by the target indexer (sink + topk + local).
//              A tile covers positions t*tile_size .. t*tile_size+tile_size-1;
//              positions > anchor_pos or >= kv_len are dropped (no future
//              context may leak into the draft block — design doc §5).
//
// Future HIP kernel (src/kernels/dfly2_qsa_ops.hip, P6) — one thread block per
// (block_row, q_head), online softmax over the expanded context list then the
// visible block rows, reusing the split-K accumulation shape of
// qsa_decode_splitk_q8_kernel:
//   void launch_dfly2_qsa_attn(
//       const __half*  q_gated,    // [B, n_q, 2*hd]  Q ∥ gate
//       const __half*  blk_k,      // [B, n_kv, hd]
//       const __half*  blk_v,      // [B, n_kv, hd]
//       const __half*  ctx_k,      // [n_kv, seq_cap, hd]  committed fp16
//       const __half*  ctx_v,      // [n_kv, seq_cap, hd]
//       const int32_t* ctx_pos,    // expanded sparse positions [n_ctx]
//       int n_ctx, int ctx_len,
//       float* out,                // [B, n_q, hd]
//       int B, int n_q, int n_kv, int hd,
//       int64_t ctx_head_stride, int64_t ctx_seq_stride,
//       int causal_block, hipStream_t stream);
// An INT8-cache variant takes (const int8_t* q8, const __half* scales) pairs
// mirroring k_cache_q8_/k_scale_q8_ for --kv-int8 targets.
//
// This header is pure host C++ (no HIP types) so the reference path and its
// unit test compile everywhere.

#include <cstdint>
#include <vector>

namespace uka {

// View over one paired layer's committed KV cache ([n_kv][seq_cap][hd] fp16,
// i.e. the engine's k_cache_[l]/v_cache_[l] layout). Strides are in elements.
struct Dfly2QsaKvView {
    const uint16_t* k = nullptr;    // fp16 bits
    const uint16_t* v = nullptr;
    int     n_kv = 2;
    int     hd   = 256;
    int64_t head_stride = 0;        // kv-head plane step (= seq_cap * hd)
    int64_t seq_stride  = 0;        // position step (= hd for the packed layout)
    int     len = 0;                // committed positions
};

// Sparse tile selection for one draft block (Index Share): tile ids picked by
// the target indexer at the anchor position, in arbitrary order. `local_tiles`
// forces a local window union: the last local_tiles*tile_size positions <=
// anchor_pos are always visible (matching the trainer's `ctx_local` window —
// a no-op when the selection already covers them).
struct Dfly2SparseIndex {
    const int32_t* tile_ids = nullptr;
    int n_tiles     = 0;
    int tile_size   = 32;
    int anchor_pos  = 0;            // context positions must be <= anchor_pos
    int local_tiles = 0;            // forced local window, in tiles (0 = off)
};

// Expand `sel` into sorted, de-duplicated token positions bounded by
// min(anchor_pos, kv_len - 1). Writes at most `out_cap` entries; returns the
// count, or -1 when out_cap is too small (caller can always size the buffer
// n_tiles * tile_size).
int dfly2_expand_sparse_positions(const Dfly2SparseIndex& sel, int kv_len,
                                  int32_t* out_positions, int out_cap);

// Host reference for the gated sparse block attention.
//   q_gated   [B][n_q][2*hd] f32  — [:,:,:hd] = Q, [:,:,hd:] = sigmoid gate
//   blk_k/v   [B][n_kv][hd]  f32  — student block K/V (RoPE'd rows)
//   ctx                            committed paired-layer KV (fp16)
//   sel                            sparse context selection for the anchor
//   causal_block                   true: row r sees block rows 0..r;
//                                  false: all block rows (DFlash-style)
//   out       [B][n_q][hd] f32
// Requires n_q % n_kv == 0. Two-pass softmax, scale = 1/sqrt(hd).
bool dfly2_qsa_attention_ref(const float* q_gated, const float* blk_k,
                             const float* blk_v, int B, int n_q, int n_kv,
                             int hd, const Dfly2QsaKvView& ctx,
                             const Dfly2SparseIndex& sel, bool causal_block,
                             float* out);

} // namespace uka
