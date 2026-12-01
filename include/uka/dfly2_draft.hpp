#pragma once
// DFly2 block-parallel draft forward — host reference implementation (P5).
//
// Executes the checkpoint loaded by Dfly2Loader into a draft block of
// candidate tokens. The math mirrors scripts/dfly2_student_proto.py (the P0
// reference the checkpoint is trained against) and the design doc
// (docs/DFLY2_DISTILL_DESIGN.md §2/§5):
//
//   block rows  B = cfg.block_size: row 0 = E(anchor_token) at position
//               anchor_pos, rows 1..B-1 = E(mask_token_id) at anchor_pos + r.
//   tap fusion  (fc.weight present): h += hidden_norm(fc(taps)), taps = the
//               target's [5*H] captured hidden concat; nullptr acts as zeros
//               (fc(0)=0 -> RMSNorm(0)=0, an exact no-op).
//   MTP fusion  (mtp_fusion.eh_proj present + anchor_hidden given): the anchor
//               row gains eh_proj(e_norm(h0) ∥ h_norm(anchor_hidden)) — the
//               AngelSpec "slot0" fusion. The checkpoint format carries no
//               scalar gate, so the fused vector is added unscaled.
//   layers      x += attn(input_norm(x));  x += mlp(post_attn_norm(x)).
//               Attention = gated QSA12 over [paired-layer KV @ sparse index]
//               + block rows, handled by dfly2_qsa_attention_ref. The student
//               RoPEs only its own block Q/K (NeoX partial, rope_dim dims,
//               pairs (i, i + rope_dim/2), theta = rope_theta); context K is
//               already RoPE'd by the target (KV Share).
//   head        hn = final_norm(h); optional hidden_correction on hn with
//               e_prev[r] = E(block_token[r-1]) (zeros for r=0) — derived
//               inside the block, never a future ground-truth token;
//               logits = lm_head(hn[1..B-1]) -> one draft per candidate slot.
//
// Context contract (Index Share): ctx.kv[i] / ctx.index[i] belong to paired
// target layer cfg.paired_layers[i]. Dfly2SparseIndex::anchor_pos is clamped
// to the input anchor_pos so no context newer than the anchor can leak into
// the block (dfly2_expand_sparse_positions also bounds by kv_len - 1).
//
// Pure host C++ (no HIP types) so the forward and its unit test compile
// without a GPU toolchain; it is the oracle the dfly2_qsa_ops.hip kernels
// are validated against.

#include "uka/dfly2_loader.hpp"
#include "uka/dfly2_qsa.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace uka {

// Per-layer context views, indexed by student layer slot i (0..n_pairs-1)
// which maps to target QSA layer cfg.paired_layers[i].
struct Dfly2DraftContext {
    const Dfly2QsaKvView*  kv    = nullptr;  // [n_pairs] committed fp16 KV views
    const Dfly2SparseIndex* index = nullptr; // [n_pairs] indexer tile selections
    int n_pairs = 0;
};

struct Dfly2DraftInput {
    int32_t      anchor_token  = -1;      // block row 0 embedding id
    int          anchor_pos    = 0;       // absolute position of the anchor
    const float* anchor_hidden = nullptr; // [H] target final hidden (MTP slot0)
    const float* taps          = nullptr; // [5*H] target tap concat (tap fusion)
};

struct Dfly2DraftOutput {
    std::vector<int32_t> tokens;    // [B-1] argmax draft token per candidate slot
    std::vector<float>   top1_prob; // [B-1] softmax mass of the argmax
    std::vector<float>   logits;    // [B-1, vocab] when keep_logits
    int n_slots = 0;                // emitted draft count (B - 1)
};

// Runs the student forward over one draft block and emits the per-slot argmax
// drafts. Fails (returns false + err) on malformed inputs: no checkpoint, bad
// anchor, missing context views for paired layers, or context/pairing config
// mismatches. Deterministic: same inputs -> identical outputs.
bool dfly2_draft_forward(const Dfly2Checkpoint& ckpt,
                         const Dfly2DraftContext& ctx,
                         const Dfly2DraftInput& in,
                         Dfly2DraftOutput& out,
                         std::string& err,
                         bool keep_logits = false);

} // namespace uka
