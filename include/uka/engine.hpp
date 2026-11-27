#pragma once
#include "uka/gguf.hpp"
#include "uka/hip_runtime.hpp"
#include "uka/tokenizer.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace uka {

struct DeviceTensor {
    void* ptr = nullptr;
    TensorType type = TensorType::F32;
    size_t nbytes = 0;
};

struct LayerWeights {
    bool is_qsa = false;

    // Hyper-Connections
    DeviceTensor hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    DeviceTensor hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject;

    // GDN (SSM)
    DeviceTensor attn_qkv, attn_gate, ssm_conv1d, ssm_alpha, ssm_beta, ssm_dt_bias, ssm_a, ssm_norm, ssm_out;

    // QSA (Full Attention)
    DeviceTensor attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;

    // PLE (Layer 1 only)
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

    bool load(const std::string& model_dir, int max_seq, int hot_experts_per_layer, std::string& err);
    void unload();
    void reset_state();

    // Run one token step and return greedy next token ID
    bool forward_token(int32_t token_id, int32_t& next_token, std::string& err);

    // Batched prefill for prompt tokens (processes in chunks up to 64 tokens using tiled GEMM + grouped MoE)
    bool prefill_tokens(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err);

    const BpeTokenizer& tokenizer() const { return tok_; }
    const Qwen4ExpConfig& config() const { return model_.config(); }
    const UkaRuntime& runtime() const { return rt_; }

private:
    bool upload_tensor(const std::string& name, DeviceTensor& dst, std::string& err);
    void compute_ple_host(int32_t token_id, float* out_2560);

    UkaRuntime rt_;
    GgufModel model_;
    BpeTokenizer tok_;

    int max_seq_ = 4096;
    int cur_pos_ = 0;
    int32_t ple_prev_[2] = {-1, -1};
    int hot_per_layer_ = 0;

    // Global weights on R9700 VRAM
    DeviceTensor w_token_embd_;
    DeviceTensor w_out_hc_norm_, w_out_hc_down_, w_out_hc_up_;
    DeviceTensor w_output_;
    const uint8_t* ple_table_host_ = nullptr; // IQ4_NL mmap'd on host

    std::vector<LayerWeights> layers_;
    std::vector<void*> vram_allocs_; // tracked for cleanup
    std::vector<void*> uma_registered_;
    SharedBuffer cold_experts_fallback_; // used only if file mmap cannot be hipHostRegistered directly

    // Persistent recurrent & KV states on R9700 VRAM
    std::vector<float*> gdn_state_;      // per GDN layer: [128, 48, 128]
    std::vector<float*> gdn_conv_state_; // per GDN layer: [10240, 3]
    std::vector<__half*> k_cache_;       // per QSA layer: [2, max_seq, 256]
    std::vector<__half*> v_cache_;       // per QSA layer: [2, max_seq, 256]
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
    __half* d_x_fp16_ = nullptr;        // [2560] VRAM-local FP16 copy for R9700 Hot Experts (zero OCuLink stall!)
    float*  d_sh_gate_ = nullptr;       // [640]
    float*  d_sh_up_ = nullptr;         // [640]
    float*  d_sh_out_ = nullptr;        // [2560]
    float*  d_hot_inter_ = nullptr;     // [10 * 640]
    __half* d_hot_out_ = nullptr;       // [2560]
    float*  d_logits_ = nullptr;        // [vocab]

    // 8060S scratch
    float*  h8060_inter_ = nullptr;     // [10 * 640] on 8060S

    // Single zero-copy coherent pinned buffer shared by R9700, 8060S, and CPU
    SharedBuffer shared_;
    void*    shared_dev0_ = nullptr;    // device pointer on R9700
    void*    shared_dev1_ = nullptr;    // device pointer on 8060S
    __half*    s_x_fp16_ = nullptr;     // [2560]
    BlockQ8_1* s_x_q8_1_ = nullptr;     // [80] (3.84 KB for 8060S Cold MoE sudot4!)
    __half*    s_cold_out_ = nullptr;   // [2560]
    int32_t* s_router_ids_ = nullptr;   // [10]
    float*   s_router_w_ = nullptr;     // [10]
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
    std::string profile_path_;
    void load_hot_profile(const std::string& path);
    void save_hot_profile() const;

    // HIP Graphs for zero-overhead R9700 dispatch (48 pre-MoE + 48 shared-expert + 1 LM head)
    std::vector<hipGraphExec_t> pre_graphs_;
    std::vector<hipGraphExec_t> shared_graphs_;
    hipGraphExec_t lm_graph_ = nullptr;
    hipEvent_t ev_primary_ = nullptr;
    hipEvent_t ev_helper_  = nullptr;
    bool graphs_ready_ = false;
    void build_graphs();
    void destroy_graphs();
    void record_layer_pre(int l, hipStream_t ps);
    void record_layer_shared(int l, hipStream_t ps);
    void record_lm_head(hipStream_t ps);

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
