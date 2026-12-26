#pragma once
#include "uka/gguf.hpp"
#include "uka/quant.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace uka {

// Private NextN weights including the optional gathered head, excluding KV.
uint64_t mix_mtp_weight_bytes(const GgufModel& draft);

namespace kernels {
struct LmhPart;

void launch_mtp_head_q4(const void* weights, const float* x, float* logits,
                        int rows, int H, hipStream_t stream);
void launch_mtp_moe_q4(const void* gate, const void* up, const void* down,
                       const float* x, const int32_t* ids, const float* weights,
                       float* inter, __half* out, int H, int FFN, int used, int experts,
                       hipStream_t stream);

// Vectorized BF16 GEMV: y[N] = W_bf16[N, K] * x[K]
void launch_gemv_bf16_vec(const uint16_t* W_bf16, const float* x, float* y, int N, int K, hipStream_t stream);

// Batched 4-stream BF16 GEMM (reads W_bf16 ONCE for all 4 HC streams!): Y[4, N] = X[4, K] * W_bf16[N, K]^T
void launch_gemm_bf16_t4(const uint16_t* W_bf16, const float* X, float* Y, int N, int K, hipStream_t stream);

// General batched BF16 GEMM (8-tok tiled): Y[T, N] = X[T, K] * W_bf16[N, K]^T
void launch_gemm_bf16_batch(const uint16_t* W_bf16, const float* X, float* Y, int T, int N, int K, hipStream_t stream);

// Batched Q8_0 token embedding: out[T, H]
void launch_embed_q8_0_batch(const void* token_embd_q8_0, const int32_t* tok_ids, float* out_TH, int T, int H, hipStream_t stream);

// Batched Q5_K token embedding: out[T, H]
void launch_embed_q5_k_batch(const void* token_embd_q5_k, const int32_t* tok_ids, float* out_TH, int T, int H, hipStream_t stream);

// Batched broadcast add: R_out[t, c, d] = h2[t, c, d] + e2[t, d]
void launch_add_streams_broadcast_batch(const float* h2, const float* e2, float* R_out, int T, int H, int hc, hipStream_t stream);

// Native NextN input combiner layout: for every token t and HC stream c,
// out[t, c, 0:H] = e_norm[t], out[t, c, H:2H] = h_norm[t, c].
void launch_mtp_eh_concat_batch(const float* e_norm, const float* h_norm, float* out,
                                int T, int H, int hc, hipStream_t stream);

// Device-token-ID Q8_0 embedding (for HIP Graph capture of MTP!)
void launch_embed_q8_0_devtok(const void* token_embd_q8_0, const int32_t* tok_ptr, float* out_H, int H, hipStream_t stream);

// Single-row RMSNorm (n_cols = 2560 or 10240)
void launch_rms_norm_single(const float* x, const float* gamma, float* y, int n_cols, float eps, hipStream_t stream);

// Broadcast add: R_out[c, d] = h2[c, d] + e2[d] for c in 0..hc-1, d in 0..H-1
void launch_add_streams_broadcast(const float* h2, const float* e2, float* R_out, int H, int hc, hipStream_t stream);

// MTP Resident Q2_0 MoE (512 experts in R9700 VRAM, fused gate_up_proj [512, 2*FFN, H] + down_proj [512, H, FFN])
void launch_mtp_moe_q2_0(
    const void* W_gate_up_q2_0,
    const void* W_down_q2_0,
    const float* x,
    const int32_t* router_ids,
    const float* router_w,
    float* inter_buf,
    float* out_accum_add, // adds routed experts into shared_out in-place!
    int H, int FFN, int k_used, hipStream_t stream);

// Batched GPU argmax: out_ids[t] = argmax(logits[t * vocab .. (t+1)*vocab])
void launch_argmax_f32_batch(const float* logits, int T, int vocab, int32_t* out_ids, hipStream_t stream,
                             const uint8_t* ban_mask = nullptr, float ban_penalty = 0.0f);

// Softmax mass of the argmax row: *out_prob = 1 / sum_i exp(logits[i] - logits[*argmax_id]).
void launch_top1_prob_f32(const float* logits, int n, const int32_t* argmax_id, float* out_prob, hipStream_t stream);

// Scaled BF16 shared expert gate: sh[d] *= sigmoid(dot(x, w_bf16))
void launch_shared_gate_scale_bf16(const float* x, const uint16_t* w_bf16, float* sh, int H, hipStream_t stream);

} // namespace kernels

// Self-contained R9700-resident MTP Speculative Drafter (loads mtp-q2_0.gguf directly!)
class MtpDrafter {
public:
    ~MtpDrafter();

    bool load(const std::string& gguf_path,
              const Qwen4ExpConfig& cfg,
              int max_seq,
              const void* main_token_embd_q8_0,
              TensorType main_token_embd_type,
              TensorType main_output_type,
              const void* main_output_ptr,
              int vocab_size,
              int primary_dev_id,
              std::string& err,
              // Stream the step graphs are captured on and later replayed on.
              // The native KFD shim binds captured nodes to their capture
              // stream, so a short-lived temporary stream must not be used.
              hipStream_t capture_stream = nullptr);

    // Optional target-owned embedding / LM-head kernels. A target whose
    // token_embd/output tensors are not GGUF-quantized (MIX1) supplies these
    // so the embedded NextN tail shares the exact target tables instead of
    // uploading a second copy. Must be set before load(); both are recorded
    // into the drafter's HIP graphs, so they may only enqueue stream work.
    struct TargetHooks {
        // ids: device int32 [T]; out: [T, H] f32 (one row per token, no HC broadcast).
        std::function<void(const int32_t* ids, float* out, int T, hipStream_t)> embed;
        // x: [H] f32 mixed hidden; logits: [vocab] f32.
        std::function<void(const float* x, float* logits, hipStream_t)> lm_head;
        explicit operator bool() const { return embed && lm_head; }
    };
    void set_target_hooks(TargetHooks hooks) { hooks_ = std::move(hooks); }

    // Draft-only gathered LM head: copy the drafter GGUF's own `output.weight`
    // rows for `token_ids` (sorted, unique) into VRAM and argmax over that
    // subset instead of the full target head. Drafts outside the subset are
    // never proposed; verification is unchanged, so output stays lossless.
    bool gather_draft_head(const std::vector<uint32_t>& token_ids, std::string& err);
    int draft_vocab() const { return gathered_rows_ ? gathered_rows_ : vocab_size_; }
    // Compute the softmax mass of every full step's draft (rebuilds the graphs).
    void enable_draft_prob(bool on, hipStream_t ps);
    // Softmax mass of the last full step's draft; valid after step(full=true)
    // returns with enable_draft_prob(true), otherwise 1.
    float last_draft_prob() const {
        return draft_prob_ && h_pinned_ ? reinterpret_cast<const float*>(h_pinned_)[3] : 1.0f;
    }

    void unload();
    void reset();
    const std::string& checkpoint_path() const { return gguf_path_; }
    bool checkpoint_kv(__half*& k, __half*& v, std::string& err) {
        if (!loaded_ || !complete_pending(err)) return false;
        k = k_cache_;
        v = v_cache_;
        return true;
    }
    void set_ban_mask(const uint8_t* ban_mask_dev, float ban_penalty, hipStream_t ps);

    bool failed() const { return failed_; }
    bool is_loaded() const { return loaded_; }

    // Run 1 MTP step at sequence position `pos`:
    //   - `tok`: input token ID at `pos`
    //   - `R_in_dev`: [4, 2560] hidden state on R9700 VRAM
    //   - `full == false`: only appends K/V to MTP's KV cache (fast sync on accepted/prompt tokens)
    //   - `full == true`: runs full MTP QSA + Q2_0 MoE + mixer + main LM head -> writes next draft token & out_R_dev!
    bool step(int32_t tok,
              const float* R_in_dev,
              int pos,
              bool full,
              int32_t* out_draft_tok, // host output when full == true
              float* out_R_dev,       // optional [4, 2560] output hidden state on GPU for chaining
              hipStream_t ps,
              std::string& err,
              // wait == false (KV-sync only) returns without a host sync; the
              // next step() call orders itself behind it before reusing the
              // pinned position/token slots.
              bool wait = true);

    // Fast 100%-exact batched prompt KV sync for T tokens at [pos0 .. pos0 + T - 1]
    bool prefill_kv_batch(const int32_t* tok_ids_host,
                          const float* R_in_dev, // [T, 4 * H] on R9700 VRAM
                          int pos0,
                          int T,
                          hipStream_t ps,
                          std::string& err);

private:
    struct Weight {
        void* ptr = nullptr;
        TensorType type = TensorType::F32;
        size_t nbytes = 0;
    };

    bool upload_mtp_tensor(const GgufModel& m, const std::string& name, void*& dst_ptr, bool add_one_f32, std::string& err);
    bool upload_weight(const GgufModel& m, const std::string& name, Weight& dst, bool add_one_f32, std::string& err, bool q4 = false);
    bool load_embedded_nextn(const GgufModel& m, const std::string& gguf_path, std::string& err);
    void record_step_native(bool full, hipStream_t ps);
    void record_draft_prob(int rows, hipStream_t ps);

    bool loaded_ = false;
    bool embedded_nextn_ = false;
    int primary_dev_id_ = 0;
    int max_seq_ = 0;
    int vocab_size_ = 0;
    Qwen4ExpConfig cfg_{};

    // Borrowed pointers from main model (R9700 VRAM)
    const void* main_embd_q8_0_ = nullptr;
    TensorType  main_embd_type_ = TensorType::Q8_0;
    TensorType  main_out_type_  = TensorType::Q8_0;
    const void* main_out_ptr_   = nullptr;
    const uint8_t* ban_mask_dev_ = nullptr;
    float ban_penalty_ = 0.0f;
    TargetHooks hooks_{};
    bool pending_ = false;
    bool failed_ = false;
    hipStream_t pending_stream_ = nullptr;
    bool complete_pending(std::string& err);
    bool check_async(hipError_t status, hipStream_t stream, std::string& err);
    std::string gguf_path_;
    hipStream_t capture_stream_ = nullptr;
    void* gathered_head_ = nullptr;      // [gathered_rows_, H] in gathered_type_
    TensorType gathered_type_ = TensorType::Q8_0;
    int gathered_rows_ = 0;
    std::vector<int32_t> gathered_ids_;  // row -> token ID (host; drafts are read on host)

    // MTP weights on R9700 VRAM (~889 MB total)
    void* w_pre_fc_norm_emb_  = nullptr; // F32 [2560] (+1)
    void* w_pre_fc_norm_hid_  = nullptr; // F32 [10240] (+1)
    void* w_fc_emb_           = nullptr; // BF16 [2560, 2560]
    void* w_fc_hid_           = nullptr; // BF16 [2560, 2560]

    void* w_attn_hc_norm_     = nullptr; // F32 [10240] (+1)
    void* w_attn_hc_down_     = nullptr; // BF16 [320, 10240]
    void* w_attn_hc_up_       = nullptr; // BF16 [10240, 320]
    void* w_attn_hc_inj_      = nullptr; // BF16 [4, 10240]

    void* w_q_proj_           = nullptr; // BF16 [12288, 2560]
    void* w_k_proj_           = nullptr; // BF16 [512, 2560]
    void* w_v_proj_           = nullptr; // BF16 [512, 2560]
    void* w_o_proj_           = nullptr; // BF16 [2560, 6144]
    void* w_q_norm_           = nullptr; // F32 [256] (+1)
    void* w_k_norm_           = nullptr; // F32 [256] (+1)

    void* w_mlp_hc_norm_      = nullptr; // F32 [10240] (+1)
    void* w_mlp_hc_down_      = nullptr; // BF16 [320, 10240]
    void* w_mlp_hc_up_        = nullptr; // BF16 [10240, 320]
    void* w_mlp_hc_inj_       = nullptr; // BF16 [4, 10240]

    void* w_router_           = nullptr; // BF16 [512, 2560]
    void* w_sh_gate_          = nullptr; // BF16 [640, 2560]
    void* w_sh_up_            = nullptr; // BF16 [640, 2560]
    void* w_sh_down_          = nullptr; // BF16 [2560, 640]
    void* w_sh_gate_inp_      = nullptr; // BF16 [2560]
    void* w_exp_gate_up_      = nullptr; // Q2_0 [512, 1280, 2560]
    void* w_exp_down_         = nullptr; // Q2_0 [512, 2560, 640]

    void* w_mixer_norm_       = nullptr; // F32 [10240] (+1)
    void* w_mixer_down_       = nullptr; // BF16 [320, 10240]
    void* w_mixer_up_         = nullptr; // BF16 [10240, 320]

    // Embedded blk.N NextN/MTP weights (original GGUF quantization, zero-copy
    // uploaded once; N = cfg.block_count, blk.40 for Qwen4-35B-A3B).
    Weight nw_eh_proj_, nw_enorm_, nw_hnorm_;
    Weight nw_head_norm_, nw_head_down_, nw_head_up_;
    Weight nw_attn_hc_norm_, nw_attn_hc_down_, nw_attn_hc_up_, nw_attn_hc_inj_;
    Weight nw_q_proj_, nw_k_proj_, nw_v_proj_, nw_o_proj_, nw_q_norm_, nw_k_norm_;
    Weight nw_ffn_hc_norm_, nw_ffn_hc_down_, nw_ffn_hc_up_, nw_ffn_hc_inj_;
    Weight nw_router_, nw_sh_gate_, nw_sh_up_, nw_sh_down_, nw_sh_gate_inp_;
    Weight nw_exp_gate_, nw_exp_up_, nw_exp_down_;
    size_t nw_exp_gate_stride_ = 0;
    size_t nw_exp_up_stride_   = 0;
    size_t nw_exp_down_stride_ = 0;
    int32_t* d_hot_identity_ = nullptr;
    BlockQ8_1* d_xq8_ = nullptr;
    __half* d_xfp16_ = nullptr;
    __half* d_hot_out16_ = nullptr;
    float* d_eh_in_ = nullptr; // [hc, 2 * H]

    // MTP KV Cache on R9700 VRAM ([2, max_seq, 256] FP16)
    __half* k_cache_ = nullptr;
    __half* v_cache_ = nullptr;

    // Scratch buffers on R9700 VRAM
    float*   d_emb_     = nullptr; // [2560]
    float*   d_en_      = nullptr; // [2560]
    float*   d_e2_      = nullptr; // [2560]
    float*   d_hn_      = nullptr; // [10240]
    float*   d_h2_      = nullptr; // [10240]
    float*   d_R_       = nullptr; // [10240]
    float*   d_xn_      = nullptr; // [10240]
    float*   d_lo_      = nullptr; // [320]
    float*   d_gate_hc_ = nullptr; // [10240]
    float*   d_mixed_   = nullptr; // [2560]
    float*   d_inj_     = nullptr; // [4]
    float*   d_qfull_   = nullptr; // [12288]
    __half*  d_qfp16_   = nullptr; // [6144]
    float*   d_kraw_    = nullptr; // [512]
    float*   d_vraw_    = nullptr; // [512]
    float*   d_attn_    = nullptr; // [6144]
    float*   d_part_o_  = nullptr; // [32 * 24 * 256]
    float*   d_part_m_  = nullptr; // [32 * 24]
    float*   d_part_l_  = nullptr; // [32 * 24]
    float*   d_bout_    = nullptr; // [2560]
    float*   d_rlogits_ = nullptr; // [512]
    int32_t* d_rids_    = nullptr; // [16]
    float*   d_rw_      = nullptr; // [16]
    float*   d_sh_g_    = nullptr; // [640]
    float*   d_sh_u_    = nullptr; // [640]
    float*   d_sh_out_  = nullptr; // [2560]
    float*   d_inter_   = nullptr; // [10 * 640]
    kernels::LmhPart* d_argmax_parts_ = nullptr;
    float*   d_logits_  = nullptr; // [vocab]
    float*   d_R_in_    = nullptr; // [10240] fixed input buffer for HIP Graph capture
    int32_t* h_pinned_  = nullptr; // pinned host [pos, tok, out_tok, draft prob (float bits)]
    int32_t* d_pinned_  = nullptr;
    bool draft_prob_ = false;
    hipGraphExec_t full_graph_ = nullptr;
    hipGraphExec_t sync_graph_ = nullptr;
    hipEvent_t     ev_done_    = nullptr;
    void record_step(bool full, hipStream_t ps);
    void build_graphs(hipStream_t ps);
    void destroy_graphs();

    std::vector<void*> vram_allocs_;
};

} // namespace uka
