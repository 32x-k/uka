#pragma once

#include "uka/ple_ng8.hpp"
#include "uka/dflash_online_retrieval.hpp"
#include <future>

#include "uka/batch_decode.hpp"
#include "uka/bandit_spec.hpp"
#include "uka/checkpoint_disk.hpp"
#include "uka/dflash2.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/dfly2_gpu.hpp"
#include "uka/dfly2_loader.hpp"
#include "uka/dforktree.hpp"
#include "uka/direct_reader.hpp"
#include "uka/tree_spec.hpp"
#include "uka/twx_loader.hpp"
#include "uka/gguf.hpp"
#include "uka/env_flags.hpp"
#include "uka/exl3.hpp"
#include "uka/hip_runtime.hpp"
#include "uka/kv_offload.hpp"
#include "uka/mtp.hpp"
#include "uka/mtp_policy.hpp"
#include "uka/ngram_branch.hpp"
#include "uka/prefill_cascade.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/suffix_tree.hpp"
#include "uka/targetrows_unispec.hpp"
#include "uka/tokenizer.hpp"
#include "uka/vision.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace uka::engine::hcp {
class Adapter;
class Tx;
}
#include "uka/hybridspec.hpp"
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace uka {

namespace kernels { struct RoutedMoeGroups; }

enum class TreeEvictSet;
namespace mix { class Runtime; struct Expert; }

class ToolCallLogitGuard;

struct SamplingParams {
    float    temperature    = 0.0f;  // 0.0 = greedy (fast GPU argmax)
    float    top_p          = 0.95f;
    int      top_k          = 40;
    float    repeat_penalty = 1.0f;  // > 1.0 penalizes recent tokens
    float    draft_temperature = -1.0f; // <0 = same as `temperature` (exact stochastic draft);
                                        //  0 = deterministic argmax drafts (q = point mass)
    uint64_t seed           = 0;     // 0 = std::random_device

    const ToolCallLogitGuard* tool_guard = nullptr; // owned by the serial server scheduler

    // Resolved draft-sampling temperature. Only consulted when temperature > 0;
    // the greedy path never reaches draft sampling.
    float draft_temp() const { return (draft_temperature >= 0.0f) ? draft_temperature : temperature; }
};

struct PrefixCacheObservation {
    // First prompt position at which the longest prior live/checkpoint prefix
    // stopped matching, including the first position beyond the end of that
    // prior prefix. -1 when the whole prompt is present in the prior state or
    // when no prior live/checkpoint state exists for comparison.
    int first_diff_pos = -1;
    // cold | prefix_mismatch | vision_bypass | identity_mismatch | none
    std::string miss_reason = "cold";
};

struct PrefixCacheRuntimeStats {
    int live_tokens = 0;
    size_t ram_slots = 0;
    size_t ram_bytes = 0;
    size_t ram_max_slots = 0;
    size_t ram_max_bytes = 0;
    uint64_t ram_hits = 0;
    size_t ram_protected_slots = 0;
    bool disk_enabled = false;
    size_t disk_entries = 0;
    uint64_t disk_bytes = 0;
    uint64_t disk_budget_bytes = 0;
};

struct DeviceTensor {
    Exl3Matrix matrix{};
    void* ptr = nullptr;
    TensorType type = TensorType::F32;
    size_t nbytes = 0;
    void* bf16_mirror = nullptr;
    size_t bf16_mirror_nbytes = 0;
};

struct KvOffloadLayer {
    std::unique_ptr<SharedBuffer> storage;
    __half* k = nullptr;
    __half* v = nullptr;
    __half* k_scratch = nullptr;
    __half* v_scratch = nullptr;
    KvOffloadLayout layout{};
};

struct LayerWeights {
    std::vector<Exl3Expert> exl3_experts;
    int exl3_gate_up_rate_x2 = 0;
    int exl3_down_rate_x2 = 0;
    bool exl3_mixed_format = false;
    Exl3Expert* m1_experts = nullptr;
    int32_t* m1_hot_slot = nullptr;
    bool m1_has_cold = false;
    bool is_qsa = false;
    mix::Expert* mix_experts = nullptr;

    // Hyper-Connections
    DeviceTensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    DeviceTensor hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject;

    // GDN (SSM)
    DeviceTensor attn_qkv, attn_gate, ssm_conv1d, ssm_alpha, ssm_beta, ssm_dt_bias, ssm_a, ssm_norm, ssm_out;

    // QSA (Full Attention) + Sparse Indexer
    DeviceTensor attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    bool has_indexer = false;
    DeviceTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // PLE (metadata-selected layer; exactly one in qwen4exp)
    bool has_ple = false;
    DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE Router & Shared Expert
    DeviceTensor ffn_gate_inp;
    DeviceTensor ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // MoE Routed Experts:
    //   Cold (full 512 experts): UMA-accessible pointer for 8060S zero-copy
    TensorType exp_gate_type = TensorType::Q4_K;
    TensorType exp_up_type   = TensorType::Q4_K;
    TensorType exp_down_type = TensorType::Q5_1;
    const void* cold_gate_base = nullptr;
    const void* cold_up_base   = nullptr;
    const void* cold_down_base = nullptr;
    size_t exp_gate_stride = 0;
    size_t exp_up_stride   = 0;
    size_t exp_down_stride = 0;

    //   Hot (VRAM-resident subset on R9700): hot_slot[eid] >= 0 if resident
    std::vector<int32_t> hot_slot;
    void* hot_gate_vram = nullptr;
    void* hot_up_vram   = nullptr;
    void* hot_down_vram = nullptr;
};

class UkaEngine {
public:
    UkaEngine() = default;
    ~UkaEngine();
    UkaEngine(const UkaEngine&) = delete;
    UkaEngine& operator=(const UkaEngine&) = delete;

    bool load(const std::string& model_dir, int max_seq, int hot_experts_per_layer, std::string& err, bool kv_int8 = false, bool hot_uniform = false, const std::string& exl3_dir = {},
              const std::string& native_head_path = {}, const std::string& ple_path = {},
              const std::string& twx_path = {}, uint64_t mtp_weight_bytes = 0);
    bool kv_offloaded() const { return kv_offload_; }
    // uka-hcp v3.3 accounting for this load. Empty when the contract lane is
    // off or was disabled by a fault, so callers can print it unconditionally.
    std::string hcp_summary() const;
    bool hcp_active() const;
    void unload();

    // Optional zero-overhead Expert Routing Profiler (--expert-trace <path>); no GPU syncs
    bool open_expert_trace(const std::string& path, std::string& err);
    void set_save_profile(bool enable) { save_profile_ = enable; }
    // Redirect the learned-counts sink (--save-profile PATH). The placement
    // input (profile_path_) is never a save target unless explicitly named here.
    void set_save_profile_path(const std::string& path) { profile_save_path_ = path; }
    void reset_state();

    // Run one token step and return greedy next token ID
    bool forward_token(int32_t token_id, int32_t& next_token, std::string& err, bool force_m1 = false);

    // Plain greedy EXL3, one token per distinct slot. Outputs are in request order.
    // Feed prompts through this API or copy committed state after prefill.
    // Slots start empty. Calls on one engine must be serialized by the caller.
    bool forward_batch_plain(const std::vector<BatchReq>& requests,
                             std::vector<int32_t>& next_tokens, std::string& err);
    bool reset_batch_slot(std::size_t slot, std::string& err);
    bool plain_batch_capable() const;
    // Copy the current legacy sequence state into a slot, replacing its contents.
    bool seed_batch_slot(std::size_t slot, std::string& err);

    // Batched prefill for prompt tokens (processes in chunks up to 2048 tokens using WMMA GEMM + grouped MoE)
    // Optional vis_injs injects VisionEncoder [N_vis, 2560] embeddings at <|image_pad|> spans!
    bool prefill_tokens(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err,
                        const std::vector<VisionInjection>* vis_injs = nullptr,
                        int fixed_prefix_pos = 0,
                        const std::vector<int>* branch_points = nullptr);

    // Pre-allocate the persistent prefill chunk scratch (call after all model parts are loaded,
    // incl. DFlash2). Optional — prefill allocates lazily on first use otherwise.
    bool warm_prefill_scratch(std::string& err);

    // Multi-turn Prefix-Cached Prefill: reuses exact KV + GDN + PLE + DFlash2 state if current state
    // is a strict prefix of full_prompt_ids; otherwise resets state and prefills from scratch.
    bool prefill_tokens_cached(const std::vector<int32_t>& full_prompt_ids, int32_t& next_token, int& out_cache_hit_tokens, std::string& err,
                               const std::vector<VisionInjection>* vis_injs = nullptr,
                               PrefixCacheObservation* observation = nullptr,
                               int fixed_prefix_pos = 0,
                               const std::vector<int>* branch_points = nullptr);

    // Chat branch points (absolute positions right after each assistant header)
    // passed to prefill are honored by the MIX1 prefill only: it ends a chunk at
    // every branch point, snapshots the last interior one, and returns to the
    // 64-row grid afterwards so cold and restored continuations stay bit-exact.
    // GGUF/EXL3 keep their existing chunking and ignore branch points.
    bool prefill_branch_points_supported() const;

    // Single-Sequence Checkpoint Cache: snapshot the full committed recurrent state
    // (QSA KV/indexer + GDN state/conv + PLE history + DFlash2 hidden/ring-KV +
    // token prefix/absolute position metadata) to RAM so a
    // later prompt sharing the prefix can restore via H2D instead of re-prefilling.
    // An empty `key` derives a content-addressed "auto:<hash>" key from the token
    // prefix. `next_token_hint` preserves the post-prefill prediction so an exact
    // prompt match can skip prefill entirely. RAM budget: UKA_PREFIX_CHECKPOINT_MAX_MB
    // or legacy UKA_CKPT_MAX_MB (default 8192) / UKA_PREFIX_CHECKPOINT_SLOTS or
    // legacy UKA_CKPT_MAX_SLOTS (default 32).
    // Entries are LRU-evicted with multiple-hit prefixes protected preferentially;
    // auto-keyed same-branch tail extensions compact their unproven ancestors.
    bool save_checkpoint(const std::string& key, std::string& err, int32_t next_token_hint = -1,
                         bool had_vision = false, bool continuation_safe = true,
                         bool fixed_prefix_boundary = false, bool decode_produced = false);

    // Apply UKA_PREFIX_CHECKPOINT_SLOTS / UKA_CKPT_MAX_SLOTS and checkpoint
    // MiB budget environment variables to the host-side store. Called by the
    // full model loader; CPU fixtures call it explicitly because they do not
    // run the GPU-backed load path.
    void configure_prefix_checkpoint_store_from_env() {
        const CheckpointStore::BudgetConfig budget = CheckpointStore::budget_from_env();
        ckpt_store_.set_max_bytes(budget.max_bytes);
        ckpt_store_.set_max_slots(budget.max_slots);
    }

    bool prepare_prefix_cache_identity(std::string& err);
    bool checkpoint_identity_ready() const;
    void init_prefix_disk();

    // Optional Vision Encoder (Qwen3-VL / Qwen3.8-Flash-Next mmproj GGUF -> UKA_Q8 on R9700 VRAM!)
    bool load_vision(const std::string& mmproj_gguf_path, std::string& err);
    bool has_vision() const { return vision_.is_loaded(); }
    VisionEncoder& vision() { return vision_; }

    // Configure sampling (temperature=0.0 uses fast GPU argmax; >0 uses top-k/top-p + lossless rejection sampling)
    void set_sampling(const SamplingParams& sp);
    const SamplingParams& sampling() const { return sampling_; }
    int cur_pos() const { return cur_pos_; }
    int max_seq() const { return max_seq_; }

    using PrefillProgressCallback = std::function<void(int processed_tokens, int total_tokens)>;
    void set_prefill_progress_callback(PrefillProgressCallback cb) { prefill_progress_cb_ = std::move(cb); }
    const char* backend_name() const { return exl3_ ? "exl3" : "gguf"; }
    double model_bpw() const;

    // Host-side cache occupancy snapshot for observability endpoints. This only
    // reads host bookkeeping; it performs no GPU synchronization or copies.
    PrefixCacheRuntimeStats cache_runtime_stats() const {
        PrefixCacheRuntimeStats stats;
        stats.live_tokens = cur_pos_;
        stats.ram_slots = ckpt_store_.size();
        stats.ram_bytes = ckpt_store_.total_bytes();
        stats.ram_max_slots = ckpt_store_.max_slots();
        stats.ram_max_bytes = ckpt_store_.max_bytes();
        stats.ram_hits = ckpt_store_.total_hits();
        stats.ram_protected_slots = ckpt_store_.protected_slots();
        stats.disk_enabled = ckpt_disk_enabled_;
        stats.disk_entries = ckpt_disk_.entry_count();
        stats.disk_bytes = ckpt_disk_.total_bytes();
        stats.disk_budget_bytes = ckpt_disk_.budget_bytes();
        return stats;
    }

    bool clear_runtime_cache(std::string& err);

    // Optional MTP Speculative Decoding (loads mtp-q2_0.gguf 100% into R9700 VRAM!)
    bool load_mtp(const std::string& mtp_gguf_path, int n_draft, std::string& err);

    // Load R9700-resident DFlash2 Parallel Block-Diffusion Speculative Drafter (100% lossless!)
    bool load_dflash2(const std::string& dflash2_dir, int n_draft, std::string& err, bool use_cjk64k = true);
    bool enable_suffix_draft(std::string& err);
    bool has_dflash2() const { return dflash2_.is_loaded(); }
    bool has_speculator() const { return mtp_.is_loaded() || dflash2_.is_loaded() || suffix_drafter_ || dfly2_ckpt_.loaded; }
    // Confidence-gated MTP draft depth, or nullptr when MTP runs at a fixed depth.
    const MtpConfidenceGate* mtp_policy() const { return mtp_.is_loaded() && mtp_adaptive_ ? &mtp_policy_ : nullptr; }

    // Enable DForkTree tree-structured speculative decoding on top of the
    // DFlash2 drafter (EXL3 model only, greedy decode). `nodes` is the total
    // node budget including the root anchor (default 8, clamped to <=kMaxVerifyT).
    bool set_tree_spec(int nodes, std::string& err);
    bool calibrate_tree_evict(const std::vector<int32_t>& context, std::string& err);
    bool tree_spec_enabled() const { return tree_spec_; }
    TreeEvictSet tree_evict_policy() const { return tree_evict_set_; }
    bool tree_evict_enabled() const { return tree_evict_; }
    // Accepted draft tokens that reached the path through a non-first-child
    // fork (i.e. tokens a linear chain of first children could not propose).
    int  tree_offspine_accepted() const { return tree_offspine_acc_; }
    int  tree_last_nodes() const { return tree_last_nodes_; }

    // Configure Chinese token filter (--ban-zh soft penalty -8.0, --ban-zh-hard -inf, --ban-zh-jis2013 JIS X 0213)
    bool configure_zh_filter(bool hard_ban, bool use_jis2013, std::string& err);

    // Optional DFly2 teacher export (--export-dfly2 <dir>): appends per-token
    // teacher records (final hidden, paired-QSA {15,31,47} KV, sparse-indexer
    // tile sets, top-64 logits + residual mass) to append-only NVMe shards.
    // Inactive by default — every hook is a single `if (dfly2_exporter_)` branch.
    bool enable_dfly2_export(const std::string& dir, std::string& err);
    bool dfly2_export_active() const { return dfly2_exporter_ != nullptr; }

    // Optional DFly2 native drafter checkpoint (--dfly2 <dir>): loads +
    // validates the trained student safetensors (shared-head tie/untied,
    // paired-QSA12 {15,31,47} sparse KV/index config) into a host-resident
    // weight map. When no GPU drafter (DFlash2/MTP) is loaded,
    // speculative_step runs the host-reference draft forward
    // (src/dfly2_draft.cpp — paired-layer KV/Index Share via D2H staging);
    // UKA_DFLY2_GPU=1 additionally stages weights on-device and runs the
    // zero-copy GPU forward (src/dfly2_draft_gpu.cpp + dfly2_qsa_ops.hip).
    bool load_dfly2(const std::string& dfly2_dir, std::string& err);
    bool has_dfly2() const { return dfly2_ckpt_.loaded; }
    const Dfly2Checkpoint& dfly2() const { return dfly2_ckpt_; }


    struct TeacherForcedMetrics {
        int rows = 0;
        int top1_agree = 0;
        int bitwise_equal_rows = 0;
        double max_abs = 0.0;
        double mean_abs = 0.0;
    };
    // Diagnostic teacher-forced logits comparison. Feeds the same fixed token
    // chain through serial decode and either linear batched verify or a chain
    // TreeSpec, then compares materialized logits row-by-row. Requires greedy
    // sampling and UKA_NO_FUSED_LMHEAD=1.
    bool teacher_forced_metrics(const std::vector<int32_t>& prompt_ids,
                                const std::vector<int32_t>& forced_tokens,
                                bool tree_mode, int width, int max_rows,
                                TeacherForcedMetrics& out, std::string& err);

    // Run 1 speculative decode round (MTP or DFlash2): drafts K tokens, verifies K+1 tokens in parallel on main model,
    // rolls back GDN/PLE state on partial rejection (100% lossless!), and returns 1..(K+1) accepted tokens.
    bool speculative_step(int32_t cur_tok, std::vector<int32_t>& out_tokens, int& out_n_draft, int& out_n_acc, std::string& err);

    const BpeTokenizer& tokenizer() const { return tok_; }
    const std::string* model_chat_template() const { return model_.metadata_string("tokenizer.chat_template"); }
    const Qwen4ExpConfig& config() const { return model_.config(); }
    const UkaRuntime& runtime() const { return rt_; }

private:
    friend struct MixE2eAccess;
    friend struct TreeVerifyTestAccess;
    std::unique_ptr<Exl3Checkpoint> exl3_;
    bool exl3_low_rates_only_ = true;
    bool exl3_mixed_format_ = false;
    std::vector<void*> exl3_pinned_;
    __half* exl3_input_ = nullptr;
    float* exl3_qk_ = nullptr;
    float* exl3_index_ = nullptr;
    Exl3Expert *exl3_hot_args_ = nullptr, *exl3_cold_args_ = nullptr;
    float* exl3_cold_out_ = nullptr;
    Exl3Expert* d_m1_hot_ = nullptr;
    float* d_m1_hot_w_ = nullptr;
    int* d_m1_hot_count_ = nullptr; // followed by combine flags
    int* s_m1_cold_count_ = nullptr;
    int32_t* s_m1_router_history_ = nullptr;
    hipGraphExec_t m1_hot_graph_ = nullptr, m1_cold_graph_ = nullptr;
    uint32_t* s_m1_graph_phase_ = nullptr;
    hipGraphExec_t m1_primary_decode_graph_[2] = {nullptr, nullptr};
    hipGraphExec_t m1_helper_decode_graph_[2] = {nullptr, nullptr};
    std::vector<hipEvent_t> m1_primary_publish_[2], m1_helper_publish_[2];
    bool m1_decode_capture_attempted_[2] = {false, false};
    bool m1_decode_graph_sparse_[2] = {false, false};
    bool m1_decode_graph_dflash_[2] = {false, false};
    // EXL3 parallel checkpoint loading state
    std::string exl3_dir_;
    int exl3_shards_total_ = 0;
    std::unordered_set<uintptr_t> exl3_advised_vmas_;
    std::thread exl3_prefetch_th_;
    std::thread exl3_alloc_th_;               // background pre-alloc of next layer's 8060S pinned buffer
    void* exl3_alloc_host_ = nullptr;
    void* exl3_alloc_dev_ = nullptr;
    size_t exl3_alloc_bytes_ = 0;
    uint8_t* exl3_hstage_[2] = {nullptr, nullptr}; // ping-pong pinned DMA staging
    hipEvent_t exl3_hstage_ev_[2] = {nullptr, nullptr};
    bool exl3_hstage_used_[2] = {false, false};
    void exl3_prefetch_files();
    void exl3_advise_shards();
    bool ensure_exl3_hstage(std::string& err);
    bool exl3_stage_upload(uint8_t* dev, size_t total,
                           const std::function<void(uint8_t*, size_t, size_t)>& fill, std::string& err);
    bool upload_exl3_tensor(const std::string& name, DeviceTensor& dst, std::string& err);
    bool upload_exl3_experts(int layer, int hot, int next_hot, std::string& err);
    // UKA_DIRECT_LOAD helpers: per-shard reader lookup (filename-keyed maps are
    // populated once, up front, so reads stay lock-free in pack threads).
    void init_exl3_direct_readers();
    const DirectReader* src_reader(const void* src, uint64_t& off) const;
    bool src_direct_copy(void* dst, const void* src, size_t n);
    const uint8_t* src_fetch(const void* src, size_t n);
    bool run_exl3_experts(int layer, std::string& err);
    bool run_exl3_m1_gpu(int layer, std::string& err, float* residual = nullptr);
    hipError_t record_exl3_m1_experts(bool cold);
    void project(const DeviceTensor& w, const float* x, float* y, int rows, int cols, hipStream_t stream);
    bool project_pair(const DeviceTensor& w0, const DeviceTensor& w1, const float* x,
                      float* y0, float* y1, int rows0, int rows1, int cols, hipStream_t stream, int tokens = 1, bool mix_prefill = false);
    bool project_triple(const DeviceTensor& w0, const DeviceTensor& w1, const DeviceTensor& w2,
                        const float* x, float* y0, float* y1, float* y2,
                        int rows0, int rows1, int rows2, int cols, hipStream_t stream, int tokens = 1, bool mix_prefill = false);
    bool upload_tensor(const std::string& name, DeviceTensor& dst, std::string& err);
    bool compute_ple_host(int32_t token_id, float* out_hidden, int32_t (&prev)[2], std::string& err);
    bool compute_ple_batch(std::span<const int32_t> tokens, float* output, std::string& err);
    PleNg8::Context ple_context(int32_t token, const int32_t (&prev)[2]) const;
    std::future<bool> ahead_of_use_lookup(std::vector<PleNg8::Context> contexts, float* output,
                                          std::string& err);
    // PLE table lookup for an explicit 3-gram context (no ple_prev_ mutation) —
    // shared by compute_ple_host and the tree verify's per-node contexts.
    bool open_mix(const std::string& path, const std::string& ple_path, const std::string& twx_path, std::string& err);
    bool upload_twx(std::string& err);
    bool upload_mix_tensor(const std::string& name, DeviceTensor& dst, std::string& err);
    bool upload_mix_experts(int layer, std::string& err);
    bool lookup_mix_ple(const int32_t ctx[3], float* output, std::string& err);
    bool prefill_mix(const std::vector<int32_t>& tokens, int32_t& next, std::string& err,
                     int fixed_prefix_pos, const std::vector<int>* branch_points);
    // hc < 0 broadcasts each row to every hyper-connection stream (trunk input).
    void embed_mix(const int32_t* ids, int32_t token, float* out, int batch, hipStream_t stream, int hc = -1);
    void record_mix_experts(int layer, const float* x, const int32_t* ids, const float* weights,
                            float* shared, int batch, hipStream_t stream, bool prefill = false);
    bool check_mix(std::string& err);
    bool alloc_kvoffload_layer(int layer, std::string& err);
    bool init_kvoffload_runtime(std::string& err);
    void free_kvoffload();
    void record_kvoffload_attention(int layer, int n_head, int n_kv, int head_dim,
                                    int active_tiles, int dynamic_top_k, hipStream_t ps,
                                    int twx_count, int twx_top_k);
    void compute_ple_ctx(const int32_t ctx[3], float* out_hidden);
    bool use_host_sampling() const { return sampling_.temperature > 0.0f || sampling_.repeat_penalty > 1.0f || sampling_.tool_guard; }
    int32_t sample_from_logits(const float* d_logits, int vocab_size, hipStream_t ps);
    // (q_toks, q_probs, q_n): the proposal distribution the drafter sampled
    // draft_tok from (DFlash2 tempered candidate lattice). q_n == 0 means a
    // deterministic drafter -> q = point mass at draft_tok.
    void sample_verify_step(const float* d_logits, int vocab_size, int32_t draft_tok,
                            const int32_t* q_toks, const double* q_probs, int q_n,
                            bool& out_accepted, int32_t& out_tok, hipStream_t ps);
    // GPU-resident repeat-penalty window tracking (mirrors the CPU sampler's last-128
    // token window over cached_tokens_ exactly, incl. per-occurrence penalty counts).
    static constexpr size_t kRepeatHistWindow = 128;
    static constexpr int    kHistOpCap = 8192; // staged (token, delta) pairs per flush
    void hist_note_appended(size_t first_idx, size_t count);
    void note_ngram_tokens(const int32_t* tokens, size_t count);
    void hist_flush(hipStream_t ps);
    void report_prefill_progress(int processed_tokens, int total_tokens) {
        if (prefill_progress_cb_) prefill_progress_cb_(processed_tokens, total_tokens);
    }

    PrefillProgressCallback prefill_progress_cb_;
    UkaRuntime rt_;
    GgufModel model_;
    PrefillWmma prefill_wmma_{};
    std::shared_ptr<mix::Runtime> mix_;
    std::optional<TwxModel> twx_model_;
    std::string mix_path_;
    std::string ple_path_;
    std::string twx_path_;
    bool twx_enabled_ = false;
    bool twx_sparse_prefill_ = false;
    GgufModel native_head_;
    BpeTokenizer tok_;

    int max_seq_ = 4096;
    int cur_pos_ = 0;
    int32_t ple_prev_[2] = {-1, -1};
    int hot_per_layer_ = 0;
    bool kv_int8_ = false;
    uint8_t* d_ban_mask_ = nullptr; // optional [vocab_size] 242 KB Chinese token ban mask on R9700 VRAM
    std::vector<uint8_t> h_ban_mask_; // host copy for host-side temperature sampling
    float ban_penalty_ = 0.0f;
    FILE* expert_trace_fp_ = nullptr; // optional --expert-trace CSV profiler (null = 0 overhead)
    bool save_profile_ = true;        // false during --bench-prefill to prevent synthetic prompt pollution

    // Sampling & Multi-turn Prefix Cache state
    SamplingParams sampling_;
    std::mt19937_64 rng_{0x554B4132303236ULL};
    float* h_sample_logits_ = nullptr; // pinned [vocab_size] staging for host sampling (allocated lazily)
    std::vector<int32_t> cached_tokens_; // exact token prefix currently resident in KV/GDN/PLE/DFlash2 (size == cur_pos_)
    uint32_t* d_tok_hist_ = nullptr;  // [vocab] sliding-window token counts on R9700 (~970 KiB)
    float*    d_pen_logits_ = nullptr;// [vocab] penalized-logits scratch for GPU sampling
    int32_t*  d_hist_ops_ = nullptr;  // [2 * kHistOpCap] staged (token, delta) ops on R9700
    std::vector<int32_t> hist_ops_;   // pending host-side histogram delta ops

    // Single-Sequence Checkpoint Cache: RAM-resident state snapshots. The store is
    // pure host logic (uka/checkpoint_cache.hpp); D2H/H2D moves through ckpt_stage_.
    CheckpointStore ckpt_store_;
    CheckpointDisk ckpt_disk_;
    bool ckpt_disk_enabled_ = false;
    bool ckpt_live_had_vision_ = false;
    uint64_t ckpt_placement_ = 0;
    std::string ckpt_dflash_file_;
    std::string ckpt_identity_;
    bool ckpt_identity_prepare_attempted_ = false;
    std::string ckpt_identity_error_;
    std::string native_head_path_;
    bool hot_uniform_ = false;
    bool ensure_prefix_cache_identity(std::string& err);
    bool disk_sampling_compatible() const;

    uint8_t* ckpt_stage_ = nullptr;                   // pinned DMA staging (lazy)
    static constexpr size_t kCkptStageBytes = 16u << 20;
    bool ensure_ckpt_stage(std::string& err);
    bool ckpt_d2h(uint8_t* dst_host, const void* src_dev, size_t bytes, hipStream_t ps, std::string& err);
    bool ckpt_h2d(void* dst_dev, const uint8_t* src_host, size_t bytes, hipStream_t ps, std::string& err);
    bool restore_checkpoint_state_(const SequenceCheckpoint& ck, std::string& err);
    int prefill_checkpoint_alignment() const;
    // `branch_pos` (> 0) is an interior chat branch point to snapshot as a
    // deliberate boundary once prefill reaches it (MIX1 only; 0 elsewhere).
    void maybe_save_aligned_prefill_checkpoint(int abs_end_pos, bool had_vision,
                                               int fixed_prefix_pos = 0, int branch_pos = 0,
                                               int stable_end = 0);

    // Global weights on R9700 VRAM
    DeviceTensor w_token_embd_;
    DeviceTensor w_out_hc_norm_, w_out_hc_down_, w_out_hc_up_;
    DeviceTensor w_output_;
    std::unique_ptr<PleNg8> ple_ng8_;
    const uint8_t* ple_table_host_ = nullptr; // IQ4_NL or Q8_0 table (RAM-resident copy or mmap)
    bool direct_load_ = false;              // UKA_DIRECT_LOAD=1 (opt-in)
    // Per-safetensors-shard O_DIRECT readers + warm-file policy (keyed by filename).
    std::unordered_map<std::string, std::unique_ptr<DirectReader>> exl3_readers_;
    std::unordered_map<std::string, bool> exl3_direct_use_;
    // Per-GGUF-shard O_DIRECT readers + warm-file policy (keyed by shard index).
    std::unordered_map<uint32_t, std::unique_ptr<DirectReader>> gguf_readers_;
    std::unordered_map<uint32_t, bool> gguf_direct_use_;
    void init_gguf_direct_readers();
    const DirectReader* gguf_reader(uint32_t shard_idx) const;
    uint8_t* exl3_src_bounce_ = nullptr;    // aligned bounce for converting readers
    size_t exl3_src_bounce_cap_ = 0;
    // UKA_LOAD_HASH=1: every uploaded weight region {ptr, bytes, on-device} —
    // hashed at end of load for mmap-vs-direct bit equality checks.
    struct HashRegion { const void* ptr; size_t bytes; bool device; };
    std::vector<HashRegion> load_hash_regions_;
    bool load_hash_ = false;
    void hash_loaded_weights();
    TensorType   ple_table_type_   = TensorType::IQ4_NL;
    int gdn_width_ = 10240;       // runtime GDN QKV width (2*QK+V channels)
    uint8_t* ple_table_ram_ = nullptr; // host-RAM copy of the PLE table (UKA_PLE_RAM_COPY != 0)

    std::vector<LayerWeights> layers_;
    std::vector<void*> vram_allocs_; // tracked for cleanup
    std::vector<void*> uma_registered_;
    std::vector<void*> uma_managed_;      // hipMallocManaged cold-expert copies for 8060S
    std::mutex uma_managed_mu_;
    SharedBuffer cold_experts_fallback_; // used only if file mmap cannot be hipHostRegistered directly
    void* repack_tmp_ = nullptr;
    size_t repack_tmp_cap_ = 0;
    size_t lt_io_bytes_ = 0; // UKA_LOAD_TIMING payload-byte accumulator (tensor upload paths)

    // Persistent recurrent & KV states on R9700 VRAM
    std::vector<float*> gdn_state_;      // per GDN layer: [128, 48, 128]
    std::vector<float*> gdn_conv_state_; // per GDN layer: [10240, 3]
    std::vector<__half*> k_cache_;       // per QSA layer: [2, max_seq, 256] (FP16 mode)
    std::vector<__half*> v_cache_;       // per QSA layer: [2, max_seq, 256] (FP16 mode)
    std::vector<int8_t*> k_cache_q8_;    // per QSA layer: [2, max_seq, 256] (--kv-int8 mode)
    std::vector<__half*> k_scale_q8_;    // per QSA layer: [2, max_seq, 8]
    std::vector<int8_t*> v_cache_q8_;    // per QSA layer: [2, max_seq, 256]
    std::vector<__half*> v_scale_q8_;    // per QSA layer: [2, max_seq, 8]
    bool decode_index_enabled_ = false;
    bool decode_index_valid_ = true;
    float* d_idx_raw_ = nullptr;
    float* d_idx_fused_ = nullptr;
    __half* d_idx_query_ = nullptr;
    float* d_twx_query_ = nullptr;
    float* d_twx_mean_ = nullptr;
    float* d_twx_proj_a_ = nullptr;
    float* d_twx_proj_bt_ = nullptr;
    float* d_idx_scores_ = nullptr;
    int32_t* d_idx_tiles_ = nullptr;
    float* d_idx_exact_scores_ = nullptr;
    int32_t* d_idx_exact_tiles_ = nullptr;
    float* d_twx_candidate_scores_ = nullptr;
    int32_t* d_twx_candidates_ = nullptr;
    int twx_m_blocks_ = 1280;
    int twx_min_seq_ = 4096;
    uint64_t twx_recall_hits_ = 0, twx_recall_total_ = 0;
    uint64_t twx_top1_hits_ = 0, twx_top1_total_ = 0;
    std::vector<__half*> idx_k_cache_;   // per QSA layer: [max_seq / 4, 128] (4-tok compressed indexer K)
    std::vector<__half*> twx_code_cache_;  // per QSA layer: [max_seq / 4, proj] Twindex low-rank codes
    std::vector<float*> twx_mean_cache_;   // per QSA layer: [max_seq / 4, 128] rotated shared mean

    // Opt-in 8060S UMA QSA KV offload (MIX1 FP16 only).  Cache storage is
    // coherent pinned memory so R9700 prefill/indexer and gfx1151 decode
    // attention can address the same rows without peer-access requirements.
    bool kv_offload_ = false;
    bool twx_helper_ = false;
    std::vector<void*> twx_helper_allocs_;
    SharedBuffer twx_exchange_;
    std::vector<__half*> twx_helper_keys_;
    int32_t* twx_helper_ids_ = nullptr;
    float* twx_helper_scores_ = nullptr;
    void append_twx(int layer, int qi, int first, int rows, hipStream_t ps,
                    const int32_t* position = nullptr, bool defer = false);
    bool helper_twx(int layer, int first, int rows, int tiles, int top_k, int count,
                    bool prefill, hipStream_t ps);
    std::shared_ptr<engine::hcp::Adapter> hcp_;
    // Packed-matrix proof collected while the tensors are uploaded; the
    // adapter is built after the last one so it sees the whole layout.
    struct HcpProof { int64_t rows, cols; int rate; uint64_t bytes, header; };
    std::vector<HcpProof> hcp_proofs_;
    // One call per plan phase, so the contract sees the same shapes the
    // kernels do; each is a no-op when the lane is off or faulted.
    void hcp_observe_decode(int pos);
    void hcp_observe_verify(int rows, int pos);
    void hcp_observe_prefill(int rows, int pos);
    std::unique_ptr<engine::hcp::Tx> hcp_open_verify(int rows, int pos);
    void hcp_note_verify(engine::hcp::Tx& tx, int n_keep, int n_acc);
    std::vector<std::unique_ptr<KvOffloadLayer>> kvoff_layers_;
    SharedBuffer kvoff_shared_;
    float* kvoff_qfull_ = nullptr;
    __half* kvoff_qfp16_ = nullptr;
    float* kvoff_kraw_ = nullptr;
    float* kvoff_vraw_ = nullptr;
    float* kvoff_attn_out_ = nullptr;
    float* kvoff_k_norms_ = nullptr;
    int32_t* kvoff_tiles_ = nullptr;
    int32_t* kvoff_pos_ = nullptr;
    float* kvoff_part_o_ = nullptr;
    float* kvoff_part_m_ = nullptr;
    float* kvoff_part_l_ = nullptr;
    hipEvent_t kvoff_ev_in_ = nullptr;
    hipEvent_t kvoff_ev_out_ = nullptr;
    hipError_t kvoff_error_ = hipSuccess;
    float* ple_hist_dev_ = nullptr;      // [10240, 9]

    // Scratch buffers on R9700 VRAM
    int8_t* d_x_q8_ = nullptr;      // [10240] 16B-aligned dynamic Q8 x for UKA_Q8 sdot4
    float*  d_x_d_  = nullptr;      // [320] block scales for UKA_Q8
    BlockQ8_1* d_x_q8_1_ = nullptr; // [320] dynamic BlockQ8_1 activation for hardware sudot4!
    float* d_R_ = nullptr;          // [4, 2560]
    float* d_xn_ = nullptr;         // [4, 2560]
    float* d_lo_ = nullptr;         // [320]
    float* d_gate_hc_ = nullptr;    // [4, 2560]
    float* d_mixed_ = nullptr;      // [2560]
    float* d_block_out_ = nullptr;  // [2560]
    float* d_inject_ = nullptr;     // [4]

    // GDN scratch
    float* d_qkv_ = nullptr;        // [10240]
    float* d_h_ = nullptr;          // [10240]
    float* d_z_ = nullptr;          // [6144]
    float* d_y_ = nullptr;          // [6144]
    float* d_alpha_ = nullptr;      // [48]
    float* d_beta_ = nullptr;       // [48]
    unsigned* d_gdn_decode_ctr_ = nullptr; // [h_v] fused decode completion counters
    float* d_gdn_gate_ = nullptr;   // [48]

    // QSA scratch
    float*  d_q_full_ = nullptr;    // [12288]
    __half* d_q_fp16_ = nullptr;    // [6144]
    float*  d_k_raw_ = nullptr;     // [512]
    float*  d_v_raw_ = nullptr;     // [512]
    float*  d_attn_out_ = nullptr;  // [6144]
    float*  d_qsa_part_o_ = nullptr;// [32 * 24 * 256]
    float*  d_qsa_part_m_ = nullptr;// [32 * 24]
    float*  d_qsa_part_l_ = nullptr;// [32 * 24]

    // PLE scratch
    float* d_ple_emb_ = nullptr;    // [2560]
    float* d_ple_key_ = nullptr;    // [10240]
    float* d_ple_qry_ = nullptr;    // [10240]
    float* d_ple_val_ = nullptr;    // [2560]
    float* d_ple_g_ = nullptr;      // [4]
    float* d_ple_gated_ = nullptr;  // [10240]
    float* d_ple_norm_ = nullptr;   // [10240]

    // MoE scratch (R9700 + Shared Zero-Copy + 8060S)
    float*  d_router_logits_ = nullptr; // [512]
    int32_t* d_router_ids_ = nullptr;    // [16] device-resident fast-route ids
    float*  d_router_w_ = nullptr;       // [16] device-resident fast-route weights
    int32_t* d_router_history_ = nullptr; // [layers * 16] device fast-route history
    int32_t* d_hot_slots_all_ = nullptr; // [layers * expert_count] all-hot placement table
    bool    device_moe_decode_ = false;  // all experts hot; zero-host-sync MoE dispatch
    __half* d_x_fp16_ = nullptr;        // [2560] VRAM-local FP16 copy for R9700 Hot Experts (zero OCuLink stall!)
    float*  d_sh_gate_ = nullptr;       // [640]
    float*  d_sh_up_ = nullptr;         // [640]
    float*  d_sh_out_ = nullptr;        // [2560]
    float*  d_hot_inter_ = nullptr;     // [10 * 640]
    __half* d_hot_out_ = nullptr;       // [2560]
    kernels::LmhPart* d_argmax_parts_ = nullptr;
    float*  d_logits_ = nullptr;        // [vocab]
    float*  d_dflash_cap_ = nullptr;    // [5 * 2560] decode-time DFlash2 hidden-state capture (EXL3 only)

    // 8060S scratch
    float*  h8060_inter_ = nullptr;     // [10 * 640] on 8060S

    // Single zero-copy coherent pinned buffer shared by R9700, 8060S, and CPU
    SharedBuffer shared_;
    void*    shared_dev0_ = nullptr;    // device pointer on R9700
    void*    shared_dev1_ = nullptr;    // device pointer on 8060S
    __half*    s_x_fp16_ = nullptr;     // [2560]
    BlockQ8_1* s_x_q8_1_ = nullptr;     // [80] (3.84 KB for 8060S Cold MoE sudot4!)
    __half*    s_cold_out_ = nullptr;   // [2560]
    uint32_t*  s_sync_flag_ = nullptr;  // GPU-to-GPU direct stream wait/write flag
    uint32_t   helper_sync_seq_ = 0;
    int32_t* s_router_ids_ = nullptr;   // [10]
    float*   s_router_w_ = nullptr;     // [10]
    int32_t* s_router_history_ = nullptr; // [layers * 16] per-layer fast-route ids
    int32_t* s_cold_ids_ = nullptr;     // [10]
    float*   s_cold_w_ = nullptr;       // [10]
    const void** s_hot_gate_ptrs_ = nullptr; // [10]
    const void** s_hot_up_ptrs_ = nullptr;   // [10]
    const void** s_hot_down_ptrs_ = nullptr; // [10]
    float*   s_hot_w_ = nullptr;        // [10]
    float*   s_ple_emb_host_ = nullptr; // [2560]
    int32_t* s_next_tok_ = nullptr;     // [1]
    int32_t* s_pos_ = nullptr;          // [1] device-readable position for HIP Graph capture

    // Frequency-based hot expert profile (48 * 512 counts)
    std::vector<uint64_t> expert_counts_;
    std::string profile_path_;       // placement input (read-only at runtime)
    std::string profile_sha256_;     // sha256 of the loaded profile file bytes
    std::string profile_save_path_;  // learned-counts output (mutable sink)
    void load_hot_profile(const std::string& path);
    void save_hot_profile() const;

    // HIP Graphs for zero-overhead R9700 dispatch (48 pre-MoE + 48 shared-expert + 1 LM head)
    std::vector<hipGraphExec_t> pre_graphs_;
    std::vector<hipGraphExec_t> shared_graphs_;
    std::vector<hipGraphExec_t> decode_layer_graphs_;
    hipGraphExec_t lm_graph_ = nullptr;
    hipGraphExec_t mix_token_graph_ = nullptr;
    int mix_token_graph_parity_ = -1;
    bool mix_single_ib_ = false;
    bool mix_input_busy_ = false;
    // Sparse QSA decode graphs (128K context): same layer-pre sequence as pre_graphs_ but with
    // the sparse indexer + tile-sparse split-K attention path captured. Dynamic per-step values
    // (pos0, n_tiles, tile-score grid, active tile count) are patched in place each token via
    // hipGraphExecKernelNodeSetParams -> zero rebuilds and zero per-step host-side launches.
    struct SparseGraphNodes {
        hipGraphNode_t rope = nullptr;   // qsa_idx_q_norm_rope_batch_kernel (kernelParams[7] = pos0)
        hipGraphNode_t scores = nullptr; // decode_tile_scores (gridDim.x = n_tiles - 40)
        hipGraphNode_t sel = nullptr;    // decode_select_tiles (kernelParams[2] = n_tiles)
        hipGraphNode_t splitk = nullptr; // qsa_decode_splitk_q8_kernel<true> (kernelParams[15] = active)
        hipKernelNodeParams rope_p{};
        hipKernelNodeParams scores_p{};
        hipKernelNodeParams sel_p{};
        hipKernelNodeParams splitk_p{};
        // Private copies of each node's kernelParams pointer array. The array returned by
        // hipGraphKernelNodeGetParams aliases node-owned storage which the graph frees at
        // hipGraphDestroy, so repointing entries must go through these copies instead.
        std::vector<void*> rope_args;
        std::vector<void*> scores_args;
        std::vector<void*> sel_args;
        std::vector<void*> splitk_args;
        int rope_pos0 = 0;
        int sel_ntiles = 0;
        int splitk_active = 0;
    };
    std::vector<hipGraphExec_t> pre_sparse_graphs_;
    std::vector<hipGraph_t>     pre_sparse_srcs_; // source graphs kept alive for node handles
    std::vector<SparseGraphNodes> pre_sparse_nodes_;
    hipEvent_t ev_primary_ = nullptr;
    hipEvent_t ev_helper_  = nullptr;
    hipEvent_t ev_ple_ready_ = nullptr;
    hipEvent_t ev_tree_build_ = nullptr;
    hipEvent_t ev_tree_hot_   = nullptr;
    hipEvent_t ev_tree_cold_  = nullptr;
    // EXL3 prefill GPU-MoE sync: router-done (host readback), gather-done
    // (primary->helper), cold-done (helper->primary). With the ASAP dual
    // micro-batch pipeline each micro-batch owns slot [mb] so a deferred
    // cold wait can overlap the other micro-batch's R9700 work; scat-done
    // (primary->helper) re-gates dev1's reuse of the pinned cold-out region.
    hipEvent_t pf_ev_router_[kMaxPrefillCascadeChunks] = {};
    hipEvent_t pf_ev_gather_[kMaxPrefillCascadeChunks] = {};
    hipEvent_t pf_ev_cold_[kMaxPrefillCascadeChunks]  = {};
    hipEvent_t pf_ev_cold2_[kMaxPrefillCascadeChunks] = {};
    hipEvent_t pf_ev_scat_[kMaxPrefillCascadeChunks]  = {};
    hipStream_t pf_cold_copy_stream_ = nullptr;
    hipEvent_t pf_ev_copy_ready_[kMaxPrefillCascadeChunks] = {};
    hipEvent_t pf_ev_copy_done_[kMaxPrefillCascadeChunks] = {};
    // Per-parity "cold dispatch complete" events: gate the host's rewrite of
    // the double-buffered pinned MoE metadata dev1 kernels read lazily.
    // Parity = micro-batch index under ASAP (one dispatch per mb per layer).
    hipEvent_t pf_ev_meta_[2 * kMaxPrefillCascadeChunks][2] = {};
    bool pf_p2p_ok_ = false;
    bool graphs_ready_ = false;
    void build_graphs();
    void destroy_graphs();
    bool find_sparse_graph_nodes(int l, hipGraph_t g);
    void update_sparse_graph_nodes(int l);
    // Owned sequence buffers. Legacy decode graphs and checkpoint entries
    // retain their own state, including both GDN commit banks.
    struct SessionSlot {
        struct Layer {
            float* gdn_state = nullptr;
            float* gdn_conv = nullptr;
            int8_t* key = nullptr;
            int8_t* value = nullptr;
            __half* key_scale = nullptr;
            __half* value_scale = nullptr;
            __half* index = nullptr;
        };
        std::vector<Layer> layers;
        std::vector<void*> allocations;
        float* ple_history = nullptr;
        int32_t ple_prev[2] = {-1, -1};
        int position = 0;
        bool needs_reset = false;
        bool index_valid = true;
    };
    struct PlainBatchScratch {
        std::vector<void*> allocations;
        SharedBuffer host;
        SharedBuffer cold_mapped;
        struct ColdRow {
            Exl3Expert* experts = nullptr;
            float* weights = nullptr;
            int* count = nullptr;
            __half* input = nullptr;
            __half* output = nullptr;
        };
        std::array<ColdRow, kPlainBatchSlots> cold_primary;
        std::array<ColdRow, kPlainBatchSlots> cold_helper;
        std::array<hipEvent_t, kPlainBatchSlots> route_ready{};
        int32_t* positions = nullptr;
        int32_t* predictions = nullptr;
        float* residual = nullptr;
        float* ple = nullptr;
        float* mixed = nullptr;
        float* inject = nullptr;
        __half* input = nullptr;
        __half* hot = nullptr;
        __half* cold = nullptr;
        int* flags = nullptr;
        float* gate = nullptr;
        float* up = nullptr;
        float* shared_out = nullptr;
        float* attention[3]{};
        float* ple_key = nullptr;
        float* ple_value = nullptr;
        float* norm = nullptr;
        float* low_rank = nullptr;
        float* gates = nullptr;
        float* block_out = nullptr;
        float* router = nullptr;
    };
    std::array<SessionSlot, kPlainBatchSlots> batch_slots_;
    PlainBatchScratch batch_;
    void free_plain_batch();
    bool ensure_plain_batch_cold(std::string& err);
    bool dispatch_batch_experts(int layer, int row, const float* mixed,
                                const __half* activation, std::string& err);
    bool ensure_batch_slot(SessionSlot& slot, std::string& err);
    bool ensure_plain_batch_scratch(std::string& err);
    bool supports_plain_batch() const;
    struct AttentionInputs {
        const float* mixed;
        float* query;
        float* key;
        float* value;
        const float* inject;
        const float* alpha = nullptr;
        const float* beta = nullptr;
    };
    void record_layer_pre(int l, hipStream_t ps, bool sparse = false, bool fused_m1 = false,
                          const SessionSlot* slot = nullptr, const int32_t* batch_pos = nullptr,
                          float* residual = nullptr, const float* ple = nullptr, const AttentionInputs* inputs = nullptr,
                          bool device_route = false);
    void record_attention_input(int l, hipStream_t ps, float* residual, const float* ple,
                                float* history, float* precomputed_key = nullptr, const float* precomputed_value = nullptr,
                                bool ple_only = false);
    void record_attention(int l, hipStream_t ps, bool sparse, bool fused_m1, const SessionSlot* slot,
                          const int32_t* position, const AttentionInputs* inputs, bool defer_projection);
    void record_ffn_input(int l, hipStream_t ps, float* residual, bool fused_m1, bool device_route = false);
    void record_router(int l, hipStream_t ps, bool fused_m1, bool published_fp16,
                       const float* logits = nullptr, bool device_route = false);
    void record_hc_batch(const DeviceTensor& norm, const DeviceTensor& down, const DeviceTensor& up,
                         const DeviceTensor& inject, int rows, hipStream_t ps);
    void project_mix_verify_rows(const DeviceTensor& w, const float* x, float* y,
                                 int tokens, int rows, int cols, hipStream_t ps, bool prefill = false);
    bool defer_mix_gr(int layer, bool prefill) const;
    void record_mix_verify_hc(const DeviceTensor& norm, const DeviceTensor& down, const DeviceTensor& up,
                              const DeviceTensor* inject, int T, hipStream_t ps, bool prefill = false, int offset = 0,
                              const float* block_out = nullptr, int packed_slot = -1);
    void record_mix_verify_layer(int l, int T, hipStream_t ps, const SessionSlot& slot,
                                 const int32_t* positions, int32_t* ids, float* weights, bool prefill, int offset);
    void record_final_hc(hipStream_t ps, const float* residual = nullptr);
    void record_layer_shared(int l, hipStream_t ps, bool reuse_m1_input = false);
    hipError_t record_m1_route(int layer);
    void record_m1_combine(float* residual = nullptr);
    bool forward_token_impl(int32_t token_id, int32_t& next_token, std::string& err,
                            bool force_m1, bool commit_dflash);
    void record_dflash_hidden_tap(int layer, hipStream_t ps);
    hipError_t record_m1_decode_helper(int parity);
    void destroy_m1_decode_graph_slot(int parity);
    void build_m1_decode_graphs(bool sparse);
    void destroy_m1_decode_graphs();
    void record_lm_head(hipStream_t ps);
    bool record_verify_head(const __half* input, __half* scratch, int tokens, int hidden,
                            int32_t* predictions, hipStream_t ps, std::string& err, bool tree = false);
    // Fused LM-head + exact argmax (greedy): skips the full logits write +
    // re-read. The predicates are pure functions of state that is either
    // static or triggers rebuild_lm_graphs() on change, so a captured graph
    // always agrees with the predicate at replay time.
    bool lmhead_decode_fused() const;
    bool lmhead_verify_fused() const;
    void rebuild_lm_graphs();
    void rebuild_mix_token_graph(hipStream_t ps);
    bool lmhead_ws_ready_       = false; // partial workspace reserved pre-capture
    bool lm_head_record_fused_  = false; // what record_lm_head emitted last
    bool verify_lm_record_fused_= false; // what record_verify_lm emitted last
    bool last_verify_fused_     = false; // set by verify_tokens_batch{,_exl3}

    // Speculative Decoding state (MTP and/or DFlash2, allocated only when load_mtp()/load_dflash2() is called)
    MtpDrafter mtp_;
    DFlash2Drafter dflash2_;

    // Opt-in Minimal Decisive A/B/C experiment (UKA_DFLASH_ABC). The default
    // Off path is byte-for-byte the normal DFlash2 flow; the modes below pack
    // selected target hidden taps into the draft ring and scan slots [0,2048).
    enum class DflashAbcMode { Off, A, BOrig, BVirt, BOnline, BOnlineOrig, BHierarchical, COrig, CVirt };
    struct DflashAbcSpan {
        int start = 0;
        int rows = 0;
    };
    DflashAbcMode abc_mode_ = DflashAbcMode::Off;
    int photon_cap_ = 0;
    int photon_min_score_ = 0;
    int abc_hist_len_ = 512;
    int abc_local_len_ = 1536;
    int abc_context_len_ = 2048;
    int abc_relevant_config_ = -1;
    int abc_random_config_ = -1;
    int abc_relevant_start_ = -1;
    int abc_random_start_ = -1;
    int abc_reserve_rows_ = 512;
    int abc_capacity_rows_ = 0;
    int abc_captured_hi_ = 0;
    int abc_row_elems_ = 0;
    bool abc_prompt_planned_ = false;
    float* abc_repo_ = nullptr; // [capacity, spec_tap_width] dense absolute-position rows
    float* abc_hidden_repo_ = nullptr;
    float* abc_kv_repo_ = nullptr;
    bool abc_hidden_cache_enabled_ = true;
    bool abc_kv_cache_enabled_ = true;
    int abc_projected_hi_ = 0;
    int abc_refresh_tokens_ = 1;
    int abc_last_build_pos_ = -1;
    int abc_built_hist_start_ = -1;
    bool abc_online_disabled_ = false;
    DflashOnlineRetrieval abc_online_;
    std::vector<uint8_t> abc_word_pieces_;
    int abc_rebuild_count_ = 0;
    int abc_reuse_count_ = 0;

    bool abc_active() const { return abc_mode_ != DflashAbcMode::Off && !abc_online_disabled_; }
    bool abc_is_online() const {
        return abc_mode_ == DflashAbcMode::BOnline || abc_mode_ == DflashAbcMode::BOnlineOrig ||
               abc_mode_ == DflashAbcMode::BHierarchical;
    }
    bool abc_configure_from_env(std::string& err);
    void abc_reset_sequence();
    bool abc_begin_prefill(const std::vector<int32_t>& token_ids, int pos0, std::string& err);
    bool abc_capture_rows(const float* captured_dev, int rows, int start_pos,
                          hipStream_t ps, std::string& err);
    bool abc_rebuild_context(int pos0, hipStream_t ps, std::string& err);
    bool abc_write_span(int source, int rows, int write, int rope, hipStream_t ps, std::string& err);
    bool abc_online_fallback(int pos, hipStream_t ps, std::string& err);
    int abc_draft_base_pos(int pos0) const;
    hipStream_t tree_draft_stream_ = nullptr;
    // Hidden-tap rows use the loaded DFlash2 checkpoint's configured tap count.
    // The DFly2-only fallback keeps the legacy five-slot 125B layout.
    int spec_tap_count() const { return dflash2_.is_loaded() ? dflash2_.tap_count() : 5; }
    int spec_tap_width(int target_hidden) const { return spec_tap_count() * target_hidden; }
    std::unique_ptr<SuffixDrafter> suffix_drafter_;
    NgramBranchIndex ngram_branch_;
    NgramBranchParams ngram_branch_params_;
    bool ngram_branch_enabled_ = false;
    uint64_t ngram_diag_total_steps_ = 0;
    uint64_t ngram_diag_fired_steps_ = 0;
    uint64_t ngram_diag_injected_nodes_ = 0;
    uint64_t ngram_diag_exclusive_accepted_ = 0;
    static constexpr int kSuffixDraftLimit = 7;
    // BanditSpec online (drafter, draft_len) controller for the DFlash2/Suffix
    // path (UKA_BANDIT_SPEC=0 restores the fixed heuristic policy). Learned arm
    // stats intentionally persist across reset_state(): the discounted EMA
    // re-adapts to a new content regime within ~20 steps, so re-measuring every
    // arm on each prompt reset is wasted exploration.
    BanditSpecController bandit_spec_;
    VisionEncoder vision_;
    int mtp_n_draft_ = 3;
    MtpConfidenceGate mtp_policy_{};
    bool mtp_adaptive_ = false;
    int dflash2_n_draft_ = 7;
    static constexpr int kMaxVerifyT = 16;
    bool verify_ready_ = false;
    std::vector<void*> verify_vram_allocs_;
    std::vector<float*> gdn_state_snap_;  // [n_layers] snapshot for exact GDN rollback
    std::vector<float*> gdn_conv_snap_;   // [n_layers]
    std::vector<float*> v_gdn_qkv_;       // [n_layers] saved [T, 10240] for state replay
    std::vector<float*> v_gdn_h_;         // [n_layers] saved [T, 10240]
    std::vector<float*> v_gdn_gate_;      // [n_layers] saved [T, 48]
    std::vector<float*> v_gdn_beta_;      // [n_layers] saved [T, 48]
    std::vector<float*> v_gdn_exp_;       // [n_layers] EXL3 only: saved expanded GDN rows [T, 3*V]
    float* ple_hist_snap_ = nullptr;      // [10240, 9]
    float* v_ple_norm_    = nullptr;      // [kMaxVerifyT, 10240]
    float* v_R_out_       = nullptr;      // [kMaxVerifyT, 10240]
    float* v_dflash_cap_  = nullptr;      // [kMaxVerifyT, 5 * 2560] tapped target hidden states for DFlash2
    float* mtp_R_chain_   = nullptr;      // [10240]
    float* v_logits_      = nullptr;      // [kMaxVerifyT, vocab]
    // Persistent tiny scratch for T <= kMaxVerifyT verification (0 malloc/free per step!)
    int32_t* vb_toks_ = nullptr;
    float *vb_R_ = nullptr, *vb_xn_ = nullptr, *vb_lo_ = nullptr, *vb_gate_hc_ = nullptr, *vb_mixed_ = nullptr;
    float *vb_bout_ = nullptr, *vb_inj_ = nullptr;
    float *vb_qkv_ = nullptr, *vb_h_ = nullptr, *vb_z_ = nullptr, *vb_y_ = nullptr;
    float *vb_alpha_ = nullptr, *vb_beta_ = nullptr, *vb_ggate_ = nullptr;
    float *vb_qfull_ = nullptr, *vb_kraw_ = nullptr, *vb_vraw_ = nullptr, *vb_attn_ = nullptr;
    float *vb_qsa_part_o_ = nullptr, *vb_qsa_part_m_ = nullptr, *vb_qsa_part_l_ = nullptr;
    __half *vb_qfp16_ = nullptr, *vb_xfp16_ = nullptr;
    BlockQ8_1* vb_xq8_1_ = nullptr;
    float *vb_ple_emb_ = nullptr, *vb_ple_key_ = nullptr, *vb_ple_qry_ = nullptr, *vb_ple_val_ = nullptr;
    float *vb_ple_g_ = nullptr, *vb_ple_gated_ = nullptr, *vb_ple_norm_ = nullptr;
    float *vb_rlogits_ = nullptr, *vb_sh_g_ = nullptr, *vb_sh_u_ = nullptr, *vb_sh_out_ = nullptr;
    kernels::RoutedMoeGroups* vb_routed_groups_ = nullptr;
    int32_t* vb_routed_ids_ = nullptr;
    float *vb_routed_weights_ = nullptr, *vb_routed_down_ = nullptr;
    float *vb_hot_inter_ = nullptr, *vb_hot_out_ = nullptr;
    unsigned* vb_gdn_ctr_ = nullptr;      // [h_v] done-counters for fused GDN verify step+norm
    unsigned* vb_router_ctr_ = nullptr;   // self-clearing ticket for fused tree router16
    bool gdn_vfuse_ = true;               // UKA_NO_GDN_VERIFY_FUSE=1 -> unfused fallback path
    struct VerifyHotMeta {
        const void* hgate[160];
        const void* hup[160];
        const void* hdown[160];
        int32_t     hoff[161];
        int32_t     htok[160];
        float       hw[160];
    };
    VerifyHotMeta* vb_hot_meta_ = nullptr;
    SharedBuffer v_shared_;
    void *vs_d0_ = nullptr, *vs_d1_ = nullptr;
    float *vc_inter_ = nullptr, *vc_out_f32_ = nullptr;
    // Pinned host pointers inside v_shared_ (fixed addresses for HIP Graph capture!)
    __half*    vs_x_fp16_    = nullptr;
    BlockQ8_1* vs_x_q8_1_    = nullptr;
    __half*    vs_cold_fp16_ = nullptr;
    int32_t* vs_rids_      = nullptr;
    int32_t* vs_verify_router_ids_ = nullptr;
    float* vs_verify_router_weights_ = nullptr;
    float*   vs_rw_        = nullptr;
    const void** vs_cgate_ = nullptr;
    const void** vs_cup_   = nullptr;
    const void** vs_cdown_ = nullptr;
    int32_t* vs_coff_      = nullptr;
    int32_t* vs_ctok_      = nullptr;
    float*   vs_cw_        = nullptr;
    VerifyHotMeta* vs_hot_meta_ = nullptr;
    float*   vs_ple_host_  = nullptr;
    int32_t* vs_preds_     = nullptr;
    int32_t* vs_pos0_      = nullptr;
    int32_t* vs_path_      = nullptr;   // accepted-path node indices (device view for gather)
    int32_t* vs_posids_    = nullptr;   // tree: per-node / commit absolute positions
    int32_t* vs_parent_    = nullptr;   // tree: parent index per node (GDN state staging)
    int32_t* vs_anc_path_  = nullptr;   // tree: [N][kMaxTreeNodes] node index at each path depth
    // Multi-T HIP Graphs for zero-overhead verification (MTP T=4, DFlash2 adaptive T=2,3,4,6,8,16)!
    // pre/sh exist in two parity variants: verify reads the committed base pool
    // slot and writes the other, so the captured GDN state pointers alternate
    // per step. [0] is the only variant captured when the pool is disabled.
    struct VerifyGraphSet {
        bool ready = false;
        std::vector<hipGraphExec_t> pre[2];
        std::vector<hipGraphExec_t> sh[2];
        hipGraphExec_t lm = nullptr;
        bool lm_fused = false; // lm graph captured with the fused argmax epilogue
    };
    VerifyGraphSet v_graphs_[kMaxVerifyT + 1];
    // Legacy (non-pooled) MIX1 partial-accept rollback, one graph per n_keep.
    struct RollbackGraphKey {
        const void* p[6] = {};
        RollbackGraphKey() = default;
        RollbackGraphKey(const void* a, const void* b, const void* c, const void* d, const void* e, const void* f)
            : p{a, b, c, d, e, f} {}
        bool operator==(const RollbackGraphKey& o) const {
            for (int i = 0; i < 6; ++i) if (p[i] != o.p[i]) return false;
            return true;
        }
    };
    struct RollbackGraph {
        hipGraphExec_t exec = nullptr;
        RollbackGraphKey key{};
        bool failed = false;
    };
    RollbackGraph rollback_graphs_[kMaxVerifyT + 1];
    bool rollback_graph_off_ = false; // UKA_NO_ROLLBACK_GRAPH=1
    struct TreeGraph {
        hipGraphExec_t exec = nullptr;
        bool capture_attempted = false;
        bool use_index = false;
    };
    TreeGraph tree_graphs_[kMaxVerifyT + 1][2];
    void destroy_tree_graphs();
    int dflash2_burst_streak_ = 0;

    // Parity State Pool (UKA_NO_PARITY_POOL=1 restores legacy snapshots).
    // gdn_state_[l]/gdn_state_snap_[l] and gdn_conv_state_[l]/gdn_conv_snap_[l]
    // form a 2-slot pool per GDN layer at zero extra VRAM: pool[gdn_parity_] is
    // the immutable committed base and verify writes pool[gdn_parity_ ^ 1].
    // Full accept flips gdn_parity_ (O(1), 0B copied); partial accept replays
    // the kept prefix base -> scratch on gdn_commit_stream_, overlapped with the
    // next DFlash2 draft on the primary stream. ev_gdn_commit_ is recorded on
    // the commit stream after the replay; GDN consumers on other streams call
    // gdn_commit_wait() first. Decode HIP Graphs bake the slot pointers captured
    // at decode_graphs_parity_.
    bool        parity_pool_ = false;
    int         gdn_parity_ = 0;
    int         decode_graphs_parity_ = 0;
    hipStream_t gdn_commit_stream_ = nullptr;
    hipEvent_t  ev_gdn_commit_ = nullptr; // recorded on commit stream after replay
    hipEvent_t  ev_gdn_pre_    = nullptr; // orders commit stream after the ps frontier
    float* gdn_state_base(int l) const { return gdn_parity_ ? gdn_state_snap_[l] : gdn_state_[l]; }
    float* gdn_state_stag(int l) const { return gdn_parity_ ? gdn_state_[l] : gdn_state_snap_[l]; }
    float* gdn_conv_base(int l)  const { return gdn_parity_ ? gdn_conv_snap_[l]  : gdn_conv_state_[l]; }
    float* gdn_conv_stag(int l)  const { return gdn_parity_ ? gdn_conv_state_[l]  : gdn_conv_snap_[l]; }
    // A failed submission may have partially modified KV and recurrent state.
    // Only unload/reload can reestablish a known-good execution context.
    bool gpu_failed_ = false;
    bool require_valid_state(std::string& err) const {
        if (!gpu_failed_ && !mtp_.failed()) return true;
        err = "GPU state invalid after failure; reload required";
        return false;
    }
    bool gpu_status(hipError_t status, std::string& err) {
        if (status == hipSuccess) return true;
        gpu_failed_ = true;
        err = std::string("GPU operation failed: ") + hipGetErrorString(status);
        return false;
    }
    bool gdn_commit_wait(hipStream_t ps, std::string& err) {
        return !ev_gdn_commit_ || gpu_status(hipStreamWaitEvent(ps, ev_gdn_commit_, 0), err);
    }
    hipError_t verify_copy_error_ = hipSuccess;
    void note_verify_copy(hipError_t status) {
        if (verify_copy_error_ == hipSuccess) verify_copy_error_ = status;
    }
    // Persistent prefill chunk scratch: allocated at first use (sized for the chunk cap),
    // reused across calls. At T=4096 the pinned exchange buffer + VRAM temporaries take
    // ~10 s to re-alloc, dominating compute when charged per request.
    struct PfScratch {
        int max_T = 0;
        bool has_dflash = false;
        std::vector<void*> vram;
        int32_t* toks = nullptr;
        float *R = nullptr, *xn = nullptr, *lo = nullptr, *gate_hc = nullptr, *mixed = nullptr;
        float *bout = nullptr, *inj = nullptr;
        float *qkv = nullptr, *h = nullptr, *z = nullptr, *y = nullptr;
        float *alpha = nullptr, *beta = nullptr, *ggate = nullptr;
        float *qfull = nullptr, *kraw = nullptr, *vraw = nullptr, *attn = nullptr;
        __half *qfp16 = nullptr, *xfp16 = nullptr;
        float *idx_q_raw = nullptr, *idx_k_raw = nullptr, *idx_qk_raw = nullptr;
        __half *idx_q_fp16 = nullptr;
        int32_t *idx_tile_ids = nullptr, *idx_tile_cnt = nullptr;
        float *ple_emb = nullptr, *ple_key = nullptr, *ple_qry = nullptr, *ple_val = nullptr;
        float *ple_g = nullptr, *ple_gated = nullptr, *ple_norm = nullptr;
        float *rlogits = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_out = nullptr;
        float *hot_inter = nullptr, *hot_out = nullptr, *hot_slot_scratch = nullptr;
        const void **hgate_p = nullptr, **hup_p = nullptr, **hdown_p = nullptr;
        int32_t *hoff = nullptr, *htok = nullptr, *hslot = nullptr;
        float *hw = nullptr;
        kernels::MoeWmmaTask* htasks = nullptr;
        float* dflash_cap = nullptr;
        SharedBuffer shared;
        hipEvent_t gguf_router_ready = nullptr;
        void *pfs_d0 = nullptr, *pfs_d1 = nullptr;
        float *c_inter = nullptr, *c_out_f32 = nullptr;
        // EXL3-only extras (allocated when exl3_ is set):
        __half *exl3_x = nullptr, *exl3_xr = nullptr; // fp16 GEMM input + rotated-x scratch
        __half *exl3_xr2 = nullptr;                 // second rotated-x scratch (fused gate+up stage)
        __half *exl3_hh = nullptr;                  // [max_pairs*FFN] hot-expert swiglu (down input)
        float  *exl3_hu = nullptr;                  // [max_pairs*FFN] hot-expert up output
        float  *exl3_qkexp = nullptr;               // [max_T*3*V] expanded GDN q/k + v rows
        float  *exl3_idx = nullptr;                 // [max_T*(idx_nh+1)*idx_hd] combined indexer proj
        __half *exl3_perm_x = nullptr;              // [max_pairs*H] GPU-gathered hot pair rows
        float  *exl3_perm_out = nullptr;            // [max_pairs*H] hot expert outputs for GPU scatter
        int32_t *moe_meta = nullptr;                // pair_src|pair_w|tok_list|tok_off|grp|path|tasks
        Exl3Expert *moe_exp = nullptr;              // [n_exp] compacted hot-expert table for grouped MoE
        int32_t *dev_hot = nullptr;                 // [n_exp] hot_slot mirror for device meta build
        Exl3Expert *dev_exp = nullptr;              // [n_exp] per-layer expert table mirror
        int32_t *moe_scratch = nullptr;             // ecnt|vc|srec|slot for device meta build
    };
    PfScratch pf_scr_;
    void free_prefill_cold_copy();
    void free_prefill_scratch();
    bool ensure_prefill_scratch(int max_T, std::string& err);
    bool prefill_tokens_exl3(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err,
                             int fixed_prefix_pos, int stable_end);
    bool init_verify_scratch(int graph_T, std::string& err);
    void build_verify_graphs(int T);
    void destroy_verify_graphs();
    void record_verify_layer_pre(int l, int T, hipStream_t ps, int parity);
    bool use_gguf_decode_order() const {
        return mix_ || (device_moe_decode_ && !kv_int8_ && w_token_embd_.type == TensorType::Q5_K &&
               !use_host_sampling() && !expert_trace_fp_);
    }
    // One layer's KV prefix is staged in primary VRAM for batched attention.
    static constexpr int kMixPrefillStagedContext = 16384;
    __half* vb_mix_k_stage_ = nullptr;
    __half* vb_mix_v_stage_ = nullptr;
    float* vb_mix_gdn_beta_ = nullptr;
    static constexpr int kMixPrefillRows = 1024;
    static constexpr int kMixQsaRows = 64;
    int verify_route_capacity() const;
    void record_verify_layer_decode_order(int layer, int rows, hipStream_t stream, int parity,
                                          bool prefill = false);
    void record_verify_layer_shared(int l, int T, hipStream_t ps);
    void record_verify_lm(int T, hipStream_t ps);
    void free_verify_scratch();
    bool verify_tokens_batch(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds, std::string& err,
                             bool prefill = false, bool output = true);
    bool verify_tokens_batch_exl3(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds, std::string& err);
    bool rollback_verified_state(int pos0, int n_keep, const int32_t ple_prev_snap[2], const std::vector<int32_t>& toks, hipStream_t ps, std::string& err);

    // ---- DFly2 native drafter checkpoint (--dfly2, host-side weight map) ----
    Dfly2Checkpoint dfly2_ckpt_;
    // Draft-time input capture (design doc §5 / forward contract):
    //   dfly2_d_anchor_hid_  [H]    — the target's final hidden (lm_head input)
    //      of the last committed token, retained from vb_mixed_[n_acc] after
    //      every verify accept; identical tensor to exported final_hidden.
    //   dfly2_d_anchor_taps_ [5H]   — the same row's 5-tap stream-mean capture
    //      (retained from v_dflash_cap_).
    //   dfly2_dec_tiles_            — indexer tile selection at the anchor,
    //      captured in forward_token and retained across the verify pass
    //      (batched verify runs dense QSA and computes no selection).
    //   Local window: unioned at expansion time (Dfly2SparseIndex::local_tiles).
    //   dfly2_anchor_valid_ = false means "use the decode buffers (d_mixed_ /
    //   d_dflash_cap_)" — cleared whenever a plain forward_token runs.
    float* dfly2_d_anchor_hid_  = nullptr;
    float* dfly2_d_anchor_taps_ = nullptr;
    bool   dfly2_anchor_valid_  = false;
    std::vector<float> dfly2_h_anchor_taps_;
    // GPU student forward (UKA_DFLY2_GPU=1, fp16 KV caches only): staged
    // weights + workspace; falls back to the host path when not staged.
    Dfly2GpuState dfly2_gpu_;
    bool dfly2_gpu_ready_ = false;

    // ---- DFly2 teacher export (--export-dfly2) ----
    std::unique_ptr<Dfly2ShardWriter> dfly2_exporter_;
    static constexpr int kDfly2Pairs = 3;
    static constexpr int kDfly2PairedLayers[kDfly2Pairs] = {15, 31, 47};
    static int dfly2_pair_slot(int layer) {
        for (int i = 0; i < kDfly2Pairs; ++i)
            if (kDfly2PairedLayers[i] == layer) return i;
        return -1;
    }
    // Per-paired-layer sparse tile staging. Prefill produces one tile set per
    // 16-token query group per micro-batch segment; decode produces one set per
    // step (d_idx_tiles_ is overwritten by every QSA layer, so paired-layer
    // captures are D2H'd between layers).
    struct Dfly2TileSeg {
        int row0 = 0;                    // chunk-local row the first group covers
        std::vector<int32_t> cnt;        // [ngroups]
        std::vector<int32_t> ids;        // [ngroups * kMaxSparseTiles]
    };
    std::vector<Dfly2TileSeg> dfly2_tile_segs_[kDfly2Pairs];
    int32_t dfly2_dec_tiles_[kDfly2Pairs][kernels::kMaxSparseTiles] = {};
    int     dfly2_dec_tile_cnt_[kDfly2Pairs] = {};
    float*  dfly2_logit_slab_ = nullptr;       // [kDfly2SlabT, vocab] device slab (lazy)
    static constexpr int kDfly2SlabT = 128;
    __half* dfly2_f16_a_ = nullptr;            // EXL3 GEMV input/scratch (lazy)
    __half* dfly2_f16_b_ = nullptr;
    std::vector<float>   dfly2_h_mixed_;       // host [slabT, H] final hidden
    std::vector<float>   dfly2_h_logits_;      // host [slabT, vocab]
    std::vector<uint16_t> dfly2_h_kv_;         // host [pairs,2,n_kv,rows,hd] fp16
    std::vector<int8_t>  dfly2_h_kv_q8_;       // int8 KV staging (--kv-int8)
    std::vector<__half>  dfly2_h_kv_sc_;       // per-32 fp16 scales (--kv-int8)
    std::vector<uint16_t> dfly2_rec_kv_;       // per-record kv assembly
    std::vector<uint16_t> dfly2_rec_hidden_;   // per-record fp16 hidden
    std::vector<int32_t>  dfly2_rec_sparse_;   // per-record var region
    std::vector<int32_t>  dfly2_rec_topk_;     // per-record top-64 ids
    std::vector<uint16_t> dfly2_rec_tlg_;      // per-record top-64 logits (fp16)
    bool dfly2_stage_prefill_tiles(int slot, int row0, const int32_t* dev_ids,
                                   const int32_t* dev_cnt, int ngroups,
                                   hipStream_t ps, std::string& err);
    // Writes records for tokens [pos0, pos0+T): runs the output HC over the
    // final b_R rows, a batched LM-head slab GEMM for top-64 + residual mass,
    // D2H of paired-layer KV rows, then appends via the writer.
    bool dfly2_export_range(int pos0, const int32_t* toks, int T, float* b_R,
                            hipStream_t ps, std::string& err);
    // Decode-path variant: records the token just processed at position `pos`
    // (d_mixed_ / d_logits_ must hold its final hidden + logits).
    bool dfly2_export_decoded_token(int32_t token_id, int pos, hipStream_t ps,
                                    std::string& err);
    // D2H paired-layer KV rows [p0, p0+rows) into `dst` laid out
    // [pair][kv][head][rows][hd] fp16 (INT8 cache is dequantized on host).
    bool dfly2_fetch_kv(int p0, int rows, uint16_t* dst, std::string& err);
    // Writes <dir>/shared_head.safetensors from the SAME token_embd/lm_head
    // weight source inference uses (GGUF mmap'd tensors / EXL3 checkpoint
    // views) and fills wc.shared_head so meta.json records the provenance.
    bool dfly2_export_shared_head(const std::string& dir, Dfly2ExportConfig& wc,
                                  std::string& err);

    // ---- DForkTree speculative path (EXL3 + DFlash2, greedy only) ----
    bool speculative_step_tree(int32_t cur_tok, std::vector<int32_t>& out_tokens, int& out_n_draft, int& out_n_acc, std::string& err);
    // DFly2 host-reference drafter (--dfly2, no GPU drafter loaded): stages
    // the paired QSA layers' committed KV + the last indexer tile selection
    // on host, runs dfly2_draft_forward for the draft block, and feeds the
    // standard verify/accept/rollback pipeline.
    bool speculative_step_dfly2(int32_t cur_tok, std::vector<int32_t>& out_tokens, int& out_n_draft, int& out_n_acc, std::string& err);
    bool ensure_tree_scratch(std::string& err);
    // Forward all spec.n_nodes tree rows through the target model; out_preds[i]
    // is the target argmax for the prefix ending at node i. No committed state
    // is touched — tentative KV / GDN rows live in tree scratch until
    // commit_tree_state replays the accepted path.
    bool verify_tree_exl3(const TreeSpec& spec, std::vector<int32_t>& out_preds, std::string& err);
    bool wait_tree_predictions(hipStream_t ps, std::string& err);
    // Commit nodes spec.path_indices[0..n_keep-1] (root first):
    // GDN state+conv (parity-pool OOC), QSA tentative KV, PLE hist + ple_prev_.
    bool commit_tree_state(const TreeSpec& spec, int n_keep, int pos0, hipStream_t ps, std::string& err);
    // ---- Expert-aware speculation (UKA_EXPERT_AWARE=1, tree-spec only) ----
    // Predicted 512-bit expert footprints steer DForkTree candidate selection
    // toward draft paths that reuse already-resident experts (EcoSpec-style
    // marginal union cost). Observed footprints come from the host-visible
    // router ids of decode / batch-verify / tree-verify passes; verify itself
    // is untouched — only draft-side scoring changes.
    bool expert_aware_ = false;
    TemporalRoutingTracker expert_tracker_;          // committed-token routing locality
    ExpertSet expert_pending_;                       // accumulates router ids while forward_token runs
    ExpertSet expert_step_union_;                    // union of footprints fetched by the last verify
    ExpertSet expert_global_;                        // union of all observed sets (unseen-token fallback)
    ExpertSet ea_node_sets_[kMaxVerifyT];            // per-verify-row observed footprint (all layers)
    std::unordered_map<int32_t, ExpertSet> tok_experts_; // token -> last observed footprint
    // Record the accepted prefix of a verify batch (row t <-> toks[t]) into
    // the tracker + predictor. The _idx variant takes arbitrary row indices
    // (tree-verify accepted nodes) alongside their tokens.
    void expert_note_accepted(const int32_t* toks, int n_keep);
    void expert_note_accepted_idx(const int32_t* rows, const int32_t* toks, int n);
    // Fold every row of ea_node_sets_ into expert_step_union_.
    void expert_refresh_step_union(int n_rows);
    // Expert ids priced as R9700-resident (hot in at least half of the MoE layers).
    ExpertSet hot_resident_mask() const;

    // ---- HybridSpec router-boundary adaptive verify (UKA_HYBRID_SPEC=1) ----
    // EXL3 linear verify only: after the layer-0 MoE router emits per-row
    // top-k ids, a device-side decide kernel picks the kept prefix length
    // (valid_rows <= T, always the contiguous prefix 0..valid_rows-1, >= 1
    // keeping the anchor). Pruned tail rows behave like never-drafted tokens —
    // prefix closure, tentative-state rollback and the bonus token are
    // unchanged; OFF leaves the verify path bit-identical.
    bool hybridspec_ = false;
    HybridSpecController hybridspec_ctl_;
    ExpertSet hs_row_sets_[kMaxVerifyT];   // per-row observed all-layer footprint
    int32_t* vs_hs_out_ = nullptr;         // pinned [valid_rows, l0_marginal_ms bits]

    // ---- TargetRows + UniSpec draft-side helpers (UKA_TARGETROWS=1 /
    // UKA_UNISPEC=1; both off by default and bit-identical when off) ----
    // Draft-side only: a retained target row reranks the DForkTree depth-1
    // candidates when the new root address matches exactly; UniSpec's
    // confidence-weighted n-grams steer suffix-draft confidences. Verify and
    // the accepted-token semantics are untouched.
    TargetRowsCache target_rows_;
    UniSpecScorer   unispec_;
    // Next-round root row slot: filled by a target top-K capture at the
    // (committed context + bonus) address; record() consumes it after the
    // acceptance walk. Until a capture path produces a row the cache stays
    // empty and depth-1 ranking is untouched.
    struct TrPendingRow {
        int32_t n = 0;
        int32_t toks[kTargetRowTopK] = {};
        float   probs[kTargetRowTopK] = {};
    };
    TrPendingRow tr_pending_row_;

    DForkTreeBuilder dfork_;
    bool tree_spec_  = false;
    int  tree_last_nodes_ = 0;
    int  tree_offspine_acc_ = 0;
    int  tree_nodes_ = 16;
    int  tree_diag_round_ = 0;
    bool tree_evict_ = false;
    TreeEvictSet tree_evict_set_{};
    bool tree_ready_ = false;
    // Tree verify runs the same per-token kernels as decode, applied per node
    // along its ancestor path, so tree preds are bit-identical to linear verify:
    // per-node staged GDN state + conv window, per-node staged PLE history, and
    // a per-node ancestor KV table gathered by anc_map (committed ring read
    // directly — no scratch-ring copy or DFS re-append).
    float* v_tree_gdn_ = nullptr;       // [N*st | N*cv] staged, shared across GDN layers
    float* v_ple_hist_ = nullptr;       // [kMaxVerifyT, hc_dim*9] staged per-node PLE hist
    __half* v_qsa_anc_k_  = nullptr;    // fp16 ancestor KV table [N, n_kv, hd]
    __half* v_qsa_anc_v_  = nullptr;
    int8_t* v_qsa_anc_k8_ = nullptr;    // q8 ancestor KV table + per-32 fp16 scales
    int8_t* v_qsa_anc_v8_ = nullptr;
    __half* v_qsa_anc_ks_ = nullptr;
    __half* v_qsa_anc_vs_ = nullptr;
    std::vector<float*> v_qsa_rk_;        // [n_layers] QSA only: raw K rows [N, n_kv*hd] for commit re-append
    std::vector<float*> v_qsa_rv_;        // [n_layers] QSA only: raw V rows [N, n_kv*hd]
    std::vector<float*> v_idx_qk_;        // [n_layers] fused [N,5*128] or split q/k indexer scratch
    float* v_idx_k_compact_ = nullptr;       // [verify_route_capacity,128] compact indexer K scratch
    bool verify_prefill_batch_ = false;
    __half* v_idx_q16_ = nullptr;         // [N, 4*128] normalized indexer queries
    float* v_idx_scores_ = nullptr;       // [N, ceil(max_seq/32)] per-node sparse tile scores
    int32_t* v_idx_tiles_ = nullptr;      // [N, kMaxSparseTiles] per-node sparse tile lists
    int32_t* vs_commit_pos_ = nullptr;    // commit-only pinned positions (vs_posids_ is rewritten by verify)
    float* v_tree_gather_ = nullptr;    // [kMaxVerifyT, 5*H] accepted-path capture gather

    template <typename T>
    T* dev0_ptr(T* host_p) const {
        auto off = reinterpret_cast<uintptr_t>(host_p) - reinterpret_cast<uintptr_t>(shared_.host_ptr);
        return reinterpret_cast<T*>(static_cast<uint8_t*>(shared_dev0_) + off);
    }
    template <typename T>
    T* dev1_ptr(T* host_p) const {
        auto off = reinterpret_cast<uintptr_t>(host_p) - reinterpret_cast<uintptr_t>(shared_.host_ptr);
        return reinterpret_cast<T*>(static_cast<uint8_t*>(shared_dev1_) + off);
    }
};

} // namespace uka
