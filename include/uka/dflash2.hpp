#pragma once
#include "uka/quant.hpp"
#include "uka/exl3.hpp"
#include "uka/dflash2_config.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace uka {

namespace kernels {

// 4-stream mean capture: dst[row, slot * H .. (slot+1)*H - 1] = 0.25 * sum_{c=0..3} R[row, c * H + d]
void launch_dflash2_stream_mean(
    const float* R_hc,       // [rows, 4 * H]
    float* captured,         // [rows, n_slots * H]
    int rows, int H, int slot_idx, int n_slots, hipStream_t stream);

// Batched token embedding rows for Q5_K GGUF tables: out[t] = embd[token_ids[t]].
void launch_embed_q5_k_batch(
    const void* token_embd_q5_k, const int32_t* token_ids,
    float* out_TH, int T, int H, hipStream_t stream);

// Write context K (RMSNorm + NeoX RoPE theta=10000) and V into FP16 ring buffer [n_kv, window, hd]
void launch_dflash2_context_kv_write(
    const float* k_in,       // [rows, n_kv * hd]
    const float* v_in,       // [rows, n_kv * hd]
    const float* k_norm,     // [hd]
    __half* ring_k,          // [n_kv, window, hd]
    __half* ring_v,          // [n_kv, window, hd]
    int rows, int start_pos, int n_kv, int hd, int window, float rope_theta, float eps, hipStream_t stream,
    int rope_start_pos = -1, int row_stride = 0);

void launch_dflash2_store_projected_kv(
    const float* k_in, const float* v_in, float* interleaved_out,
    int rows, int width, hipStream_t stream);

// 2-tap grouped dynamic depthwise conv (pre-attention / pre-MLP, group_size=16)
void launch_dflash2_conv_pre(
    const float* input,      // [B, H]
    const float* dynamic,    // [B, 640] (4 * (H/16))
    const float* base,       // [2, 2, H]
    float* output,           // [B, H]
    int B, int H, hipStream_t stream);

// Fused 2-tap dynamic conv (post) + residual + RMSNorm!
void launch_dflash2_conv_post_rms(
    const float* proj,       // [B, H]
    const float* dynamic,    // [B, 640]
    const float* base,       // [2, 2, H]
    const float* residual,   // [B, H]
    const float* norm_w,     // [H]
    float* res_out,          // [B, H] (updated hidden state)
    float* norm_out,         // [B, H] (RMSNorm(res_out) * norm_w)
    int B, int H, float eps, hipStream_t stream);

// Prepare Q/K/V for block rows B (Q/K RMSNorm + NeoX RoPE at *base_pos_ptr + r -> FP16)
void launch_dflash2_qkv_prepare(
    const float* q_in,       // [B, n_head * hd]
    const float* k_in,       // [B, n_kv * hd]
    const float* v_in,       // [B, n_kv * hd]
    const float* q_norm,     // [hd]
    const float* k_norm,     // [hd]
    __half* q_out,           // [B, n_head, hd]
    __half* k_blk,           // [B, n_kv, hd]
    __half* v_blk,           // [B, n_kv, hd]
    int B, const int32_t* base_pos_ptr, int n_head, int n_kv, int hd, float rope_theta, float eps, hipStream_t stream);

// Sliding Window Attention over [ring_KV (<=window), block_KV (B)], GQA, HD=128.
// When causal_block is true, block row r cannot attend to block keys from rows > r.
void launch_dflash2_attn(
    const __half* q_fp16,    // [B, n_head, hd]
    const __half* ring_k,    // [n_kv, window, hd]
    const __half* ring_v,    // [n_kv, window, hd]
    const __half* blk_k,     // [B, n_kv, hd]
    const __half* blk_v,     // [B, n_kv, hd]
    float* out_f32,          // [B, n_head, hd]
    int B, const int32_t* cache_len_ptr, int n_head, int n_kv, int hd, int window,
    bool causal_block, hipStream_t stream, float* split_scratch = nullptr,
    bool packed_ring = false);

inline constexpr int kDFlash2AttentionSplits = 16;
inline constexpr int kDFlash2AttentionPartial = 130; // 128 numerator values, max, sum

// Gather selected rows from a UKA_Q8 matrix [src_N, K] into a compact UKA_Q8 matrix [dst_N, K]
void launch_gather_uka_q8_rows(
    const void* src_uka_q8, int src_N,
    void* dst_uka_q8, int dst_N,
    const uint32_t* row_to_tok, int K, hipStream_t stream);

void launch_dflash2_q8_quantize(const float* input, int8_t* quant, float* scales,
                                int rows, int width, hipStream_t stream);

void launch_dflash2_q8_gemm(const void* weights, const int8_t* input, const float* input_scales,
                            float* output, int rows, int N, int K, hipStream_t stream);

void launch_dflash2_q8_head(const void* weights, const float* input, float* logits,
                            int8_t* q_input, float* q_scales, int rows, int vocab, int hidden,
                            hipStream_t stream);

// Top-16 per position [k, active_vocab] -> (cand_ids[k, 16], unary[k, 16]) + Rank-256 bilinear edges[k, 16, 16]
// Supports optional row_to_tok (for cjk64k gathered vocab) and ban_mask/ban_penalty!
void launch_dflash2_select(
    const float* logits,          // [k, active_vocab]
    const float* sel_hidden,      // [k, 256]
    const uint16_t* pred_cb_bf16, // [full_vocab, 256]
    const uint16_t* succ_cb_bf16, // [full_vocab, 256]
    uint32_t* part_ids,           // [k, 32, 16]
    float* part_vals,             // [k, 32, 16]
    uint32_t* out_cands,          // [k, 16]
    float* out_unary,             // [k, 16]
    float* out_edges,             // [k, 16, 16]
    int k, int active_vocab, int full_vocab, const uint32_t* anchor_id_ptr,
    const uint32_t* row_to_tok, const uint8_t* ban_mask, float ban_penalty, hipStream_t stream);

// Per-row logsumexp over (logit + ban_penalty * ban_mask) — the exact softmax
// normalizer so the top-16 unary logits become true marginal probabilities
// (tail mass rho = 1 - sum(probs) is retained implicitly).
void launch_dflash2_lse(
    const float* logits,          // [k, vocab]
    float* out_lse,               // [k]
    int k, int vocab,
    const uint8_t* ban_mask, float ban_penalty, hipStream_t stream, float* shard_scratch = nullptr);

// dst[r][:] = src[idx[r]][:] for r < n — accepted-path row compaction of the
// captured hidden states before commit_context (tree verify).
void launch_dflash2_gather(
    const float* src, const int32_t* idx, int n, int row_elems,
    float* dst, hipStream_t stream);

} // namespace kernels

// Self-contained R9700-resident DFlash2 Parallel Block-Diffusion Speculative Drafter
// Loads safetensors directly, quantizes linear weights to 16B-aligned UKA_Q8 (~780 MB total VRAM!)
class DFlash2Drafter {
public:
    // Legacy 125B checkpoint geometry. New checkpoints are driven by config.json;
    // these constants remain only as the no-config fallback and for legacy tests.
    static constexpr int kNumLayers      = 5;
    static constexpr int kHiddenSize     = 2560;
    static constexpr int kInterSize      = 7680;
    static constexpr int kNumQHeads      = 32;
    static constexpr int kNumKVHeads     = 8;
    static constexpr int kHeadDim        = 128;
    static constexpr int kSlidingWindow  = 2048;
    static constexpr int kSelectorRank   = 256;
    static constexpr int kMaxBlockRows   = 16;
    static constexpr uint32_t kMaskTokenId = 248077;
    static constexpr std::array<int, 5> kTargetLayers = {5, 15, 25, 35, 45};

    ~DFlash2Drafter();

    bool load(const std::string& dir_path,
              const void* main_token_embd,
              TensorType main_embd_type,
              TensorType main_output_type,
              const void* main_output_ptr,
              int vocab_size,
              int primary_dev_id,
              std::string& err,
              int target_hidden_size = 0);

    const DFlash2Config& config() const { return cfg_; }
    int num_layers() const { return cfg_.num_layers; }
    int hidden_size() const { return cfg_.hidden_size; }
    int target_hidden_size() const { return target_hidden_size_; }
    int tap_count() const { return cfg_.tap_count(); }
    int tap_width() const { return cfg_.tap_count() * target_hidden_size_; }
    int max_draft_tokens() const { return std::min(15, cfg_.max_draft_tokens()); }
    size_t ring_bytes_per_tensor() const {
        return static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.sliding_window * cfg_.head_dim * sizeof(__half);
    }

    void unload();
    void reset();
    void set_ban_mask(const uint8_t* ban_mask_dev, float ban_penalty) {
        if (ban_mask_dev_ != ban_mask_dev || ban_penalty_ != ban_penalty) {
            destroy_draft_graphs();
        }
        ban_mask_dev_ = ban_mask_dev;
        ban_penalty_  = ban_penalty;
    }
    bool has_gathered_vocab() const { return d_row_to_tok_ != nullptr; }
    bool configure_vocab_gather(const std::vector<uint32_t>& token_ids, hipStream_t ps, std::string& err);

    // EXL3 main-model binding: swaps the GGUF Q8_0 embed table + UKA_Q8 LM head for the
    // EXL3 BF16 embedding table + Trellis LM head. Call after load() when the main model
    // runs in --exl3 mode.
    bool bind_exl3_main(const uint16_t* embd_bf16, const Exl3Matrix& lm_head, std::string& err);

    bool is_loaded() const { return loaded_; }
    int sliding_window() const { return cfg_.sliding_window; }
    int kv_width() const { return cfg_.num_key_value_heads * cfg_.head_dim; }

    // Commit `rows` captured target hidden states [rows, 5 * 2560] at positions [start_pos .. start_pos + rows - 1]
    bool commit_context(const float* captured_dev, int rows, int start_pos, hipStream_t ps, std::string& err);

    // Context-KV optimization (default ON; UKA_NO_DFLASH_OPT=1 at load()
    // restores the legacy commit path bit-for-bit).
    // Only positions >= `win_floor` (typically prompt_end - kSlidingWindow) can
    // survive in the 2048-slot ring, so captures/commits below it are dead work
    // and are skipped. Positions already committed (ctx_next_ high-water mark,
    // cleared by reset()) are skipped too — re-writing them would produce the
    // identical bytes. Ring contents are numerically identical either way.
    bool opt_enabled() const { return opt_enabled_; }
    void set_opt_enabled(bool v) { opt_enabled_ = v; }
    int  committed_hi() const { return ctx_next_; }
    void set_committed_hi(int v) { ctx_next_ = v; }

    // Persistent context-state accessors used by the exact-prefix checkpoint.
    // The ring contents are immutable checkpoint inputs/outputs only; callers
    // must not mutate them during normal drafting.
    static constexpr size_t kRingElemsPerTensor =
        static_cast<size_t>(kNumKVHeads) * kSlidingWindow * kHeadDim;
    static constexpr size_t kRingBytesPerTensor = kRingElemsPerTensor * sizeof(__half);
    const __half* ring_k(int layer) const {
        return (layer >= 0 && layer < static_cast<int>(layers_.size())) ? layers_[layer].ring_k : nullptr;
    }
    const __half* ring_v(int layer) const {
        return (layer >= 0 && layer < static_cast<int>(layers_.size())) ? layers_[layer].ring_v : nullptr;
    }
    __half* ring_k(int layer) {
        return (layer >= 0 && layer < static_cast<int>(layers_.size())) ? layers_[layer].ring_k : nullptr;
    }
    __half* ring_v(int layer) {
        return (layer >= 0 && layer < static_cast<int>(layers_.size())) ? layers_[layer].ring_v : nullptr;
    }

    // Leading-row skip for a capture/commit range: rows[0..rows) at absolute
    // positions [start_pos, start_pos+rows); rows below win_floor are dead work.
    static int window_tail_skip(int rows, int start_pos, int win_floor);
    // Full commit planner: window floor + ring horizon (last 2048 of the range)
    // + committed high-water mark -> number of leading rows to skip.
    static int commit_skip_rows(int rows, int start_pos, int win_floor, int committed_hi,
                                int sliding_window = kSlidingWindow);

    // commit_context with an explicit window floor (dead writes below it are skipped).
    bool commit_window(const float* captured_dev, int rows, int start_pos, int win_floor,
                       hipStream_t ps, std::string& err);

    // Experimental opt-in A/B/C context hook: write rows to packed ring slots
    // starting at write_start_pos while applying RoPE for rope_start_pos.
    // Unlike commit_window this performs no sliding-window/high-water skipping.
    bool commit_context_remapped(const float* captured_dev, int rows,
                                 int write_start_pos, int rope_start_pos,
                                 hipStream_t ps, std::string& err);
    bool project_context_hidden(const float* captured_dev, int rows,
                                float* hidden_out_dev, hipStream_t ps, std::string& err);
    bool commit_context_remapped_hidden(const float* hidden_dev, int rows,
                                        int write_start_pos, int rope_start_pos,
                                        hipStream_t ps, std::string& err);
    bool project_context_kv(const float* hidden_dev, int rows, int start_pos, int capacity_rows,
                            float* kv_cache_dev, hipStream_t ps, std::string& err);
    bool commit_context_remapped_cached_kv(const float* kv_cache_dev, int source_start_pos, int rows,
                                           int capacity_rows, int write_start_pos, int rope_start_pos,
                                           hipStream_t ps, std::string& err);

    // Experimental packed-ring attention treats slots [0, window) as the full
    // context instead of deriving a contiguous absolute-position range.
    void set_packed_ring_mode(bool enabled) {
        if (packed_ring_mode_ != enabled) destroy_draft_graphs();
        packed_ring_mode_ = enabled;
    }
    bool packed_ring_mode() const { return packed_ring_mode_; }

    // Parallel block-diffusion draft: produces `k` (1..15) draft tokens given `anchor_id` at `base_pos`!
    //
    // draft_temp <= 0 (default): greedy lattice walk (argmax of unary+edge
    // scores) — the proposal is deterministic, q = point mass at each draft.
    // draft_temp > 0 with rng: each position is *sampled* from the tempered
    // candidate distribution q'_j ∝ exp(score_j / draft_temp). When the
    // out_q_* buffers are provided they receive the exact per-position
    // proposal support (16 candidate ids + tempered probabilities) so the
    // verifier can apply min(1, p/q') acceptance + norm(max(0, p-q'))
    // residual sampling — exact lossless stochastic speculative decoding.
    bool draft_block(int k,
                     int base_pos,
                     int32_t anchor_id,
                     std::vector<int32_t>& out_drafts,
                     std::vector<float>& out_confidences,
                     hipStream_t ps,
                     std::string& err,
                     float draft_temp = 0.0f,
                     std::mt19937_64* rng = nullptr,
                     double* out_q_probs = nullptr,   // optional [k][16]
                     int32_t* out_q_toks = nullptr);  // optional [k][16]

    bool pre_capture_per_N(int32_t anchor, hipStream_t stream, std::string& err,
                           std::span<const int> nodes, bool require_graphs);

    // Same single draft forward as draft_block, but returns the per-position
    // top-16 candidate ids + TRUE marginal probabilities (softmax over the
    // full vocab, ban-penalty aware; tail mass is implicit via probs sum < 1).
    // out_toks/out_probs are host arrays [k][16]. Requires full-vocab logits
    // (fails when a gathered cjk64k vocab is active).
    // Optional edges view [k][16][16] stays valid until the next draft forward.
    bool draft_marginals(int k,
                         int base_pos,
                         int32_t anchor_id,
                         int32_t* out_toks,   // [k][16]
                         float* out_probs,    // [k][16]
                         hipStream_t ps,
                         std::string& err,
                         const float** out_edges = nullptr);

    // Submit and collect a full-vocabulary draft on a caller-owned stream.
    // The caller must collect before reusing the drafter or writing its context.
    bool begin_draft_marginals(int k, int base_pos, int32_t anchor_id,
                               hipStream_t stream, std::string& err);
    bool finish_draft_marginals(int k, int32_t* out_toks, float* out_probs,
                                std::string& err, const float** out_edges);

    int tap_slot_for_layer(int layer_idx) const {
        return dflash2_tap_slot_for_layer(cfg_, layer_idx);
    }
    static int legacy_tap_slot_for_layer(int layer_idx) {
        const DFlash2Config legacy;
        return dflash2_tap_slot_for_layer(legacy, layer_idx);
    }

private:
    struct LayerWeights {
        float* input_norm = nullptr;      // F32 [2560]
        float* attn_conv_base = nullptr;  // F32 [2, 2, 2560]
        void*  attn_conv_proj = nullptr;  // UKA_Q8 [640, 2560]
        void*  q_proj = nullptr;          // UKA_Q8 [4096, 2560]
        void*  k_proj = nullptr;          // UKA_Q8 [1024, 2560]
        void*  v_proj = nullptr;          // UKA_Q8 [1024, 2560]
        float* q_norm = nullptr;          // F32 [128]
        float* k_norm = nullptr;          // F32 [128]
        void*  o_proj = nullptr;          // UKA_Q8 [2560, 4096]
        float* post_attn_norm = nullptr;  // F32 [2560]
        float* mlp_conv_base = nullptr;   // F32 [2, 2, 2560]
        void*  mlp_conv_proj = nullptr;   // UKA_Q8 [640, 2560]
        void*  gate_proj = nullptr;       // UKA_Q8 [7680, 2560]
        void*  up_proj = nullptr;         // UKA_Q8 [7680, 2560]
        void*  down_proj = nullptr;       // UKA_Q8 [2560, 7680]
        __half* ring_k = nullptr;         // FP16 [8, 2048, 128]
        __half* ring_v = nullptr;         // FP16 [8, 2048, 128]
    };

    DFlash2Config cfg_;
    bool loaded_ = false;
    bool opt_enabled_ = true;   // context-KV window/incremental optimization
    bool packed_ring_mode_ = false; // experimental packed-slot attention scan
    int  ctx_next_ = 0;         // high-water mark: positions < ctx_next_ committed
    int primary_dev_id_ = 0;
    int vocab_size_ = 248320;
    int target_hidden_size_ = kHiddenSize;
    float rms_eps_ = 1e-6f;
    float rope_theta_ = 10000.0f;

    const void* main_embd_q8_0_ = nullptr;
    TensorType  main_embd_type_ = TensorType::Q8_0;
    TensorType  main_out_type_  = TensorType::UKA_Q8;
    const void* main_out_ptr_   = nullptr;
    // EXL3 main-model bindings (set by bind_exl3_main; BF16 embed + Trellis LM head)
    const uint16_t* main_embd_bf16_ = nullptr;
    Exl3Matrix    main_out_exl3_{};
    __half*       d_lm_x_fp16_ = nullptr; // [16, 2560] fp16 LM-head input scratch
    __half*       d_lm_xr_     = nullptr; // [16, 2560] rotated-x scratch
    const void* active_out_ptr_ = nullptr;
    int         active_vocab_   = 248320;
    void*       gathered_out_   = nullptr; // optional UKA_Q8 [65536, 2560] (~165 MiB) for cjk64k
    uint32_t*   d_row_to_tok_   = nullptr; // optional [65536] row -> full vocab ID
    const uint8_t* ban_mask_dev_ = nullptr;
    float ban_penalty_ = 0.0f;

    void*     w_fc_ = nullptr;            // UKA_Q8 [2560, 12800]
    float*    w_hidden_norm_ = nullptr;   // F32 [2560]
    float*    w_final_norm_ = nullptr;    // F32 [2560]
    void*     w_sel_proj_ = nullptr;      // UKA_Q8 [256, 2560]
    uint16_t* w_pred_cb_ = nullptr;       // BF16 [vocab, 256]
    uint16_t* w_succ_cb_ = nullptr;       // BF16 [vocab, 256]
    std::vector<LayerWeights> layers_;

    // Context commit scratch (up to 512 rows per chunk)
    static constexpr int kCommitChunk = 512;
    float* d_c_proj_ = nullptr; // [512, 2560]
    float* d_c_hid_  = nullptr; // [512, 2560]
    float* d_c_k_    = nullptr; // [512, 1024]
    float* d_c_v_    = nullptr; // [512, 1024]

    // Draft block scratch (up to B = 16 rows)
    int32_t* d_blk_toks_ = nullptr; // [16]
    float* d_hid_[2]     = {nullptr, nullptr}; // [16, 2560]
    float* d_norm_       = nullptr; // [16, 2560]
    float* d_dyn_        = nullptr; // [16, 640]
    float* d_conv_       = nullptr; // [16, 2560]
    float* d_q_          = nullptr; // [16, 4096]
    float* d_k_          = nullptr; // [16, 1024]
    float* d_v_          = nullptr; // [16, 1024]
    __half* d_q_fp16_    = nullptr; // [16, 32, 128]
    __half* d_k_blk_     = nullptr; // [16, 8, 128]
    __half* d_v_blk_     = nullptr; // [16, 8, 128]
    int8_t* d_head_q_ = nullptr;
    float* d_head_scale_ = nullptr;
    float* d_attn_splits_ = nullptr;
    float* d_attn_out_   = nullptr; // [16, 4096]
    float* d_proj_       = nullptr; // [16, 2560]
    float* d_res_        = nullptr; // [16, 2560]
    float* d_gate_       = nullptr; // [16, 7680]
    float* d_up_         = nullptr; // [16, 7680]
    float* d_final_      = nullptr; // [16, 2560]
    float* d_logits_     = nullptr; // [15, vocab]
    float* d_sel_hid_    = nullptr; // [15, 256]
    uint32_t* d_part_ids_  = nullptr; // [15, 32, 16]
    float*    d_part_vals_ = nullptr; // [15, 32, 16]

    // Pinned host/device selector output buffer
    struct SelectorHostBuf {
        uint32_t cands[15 * 16];
        float    unary[15 * 16];
        float    edges[15 * 16 * 16];
        float    lse[16];               // per-position logsumexp (marginal normalizer)
        int32_t  blk_toks[16];
        int32_t  base_pos;
        uint32_t anchor_id;
    };
    SelectorHostBuf* h_sel_ = nullptr;
    SelectorHostBuf* d_sel_ = nullptr;
    hipEvent_t ev_done_ = nullptr;

    void destroy_draft_graphs();
    hipGraphExec_t draft_graphs_[16] = {}; // cached HIP Graphs per draft length k (1..15)
    // Shared draft forward (block embed -> 5-layer transformer -> LM head +
    // selector + LSE); leaves cands/unary/edges/lse in h_sel_.
    bool submit_draft_(int k, int base_pos, int32_t anchor_id, hipStream_t stream, std::string& err);
    bool wait_draft_(int k, std::string& err);
    bool run_draft_forward_(int k, int base_pos, int32_t anchor_id,
                            hipStream_t ps, std::string& err);

    std::vector<void*> vram_allocs_;
};

} // namespace uka
