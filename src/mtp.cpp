#include "uka/mtp.hpp"
#include "uka/native_mtp.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace uka {

namespace {

template <typename T>
bool alloc_dev(T*& ptr, size_t count, std::vector<void*>& pool, std::string& err) {
    void* p = nullptr;
    hipError_t st = hipMalloc(&p, count * sizeof(T));
    if (st != hipSuccess) {
        err = std::string("MTP hipMalloc failed: ") + hipGetErrorString(st);
        return false;
    }
    ptr = static_cast<T*>(p);
    pool.push_back(p);
    return true;
}

} // namespace

MtpDrafter::~MtpDrafter() {
    unload();
}

void MtpDrafter::destroy_graphs() {
    if (full_graph_) { hipGraphExecDestroy(full_graph_); full_graph_ = nullptr; }
    if (sync_graph_) { hipGraphExecDestroy(sync_graph_); sync_graph_ = nullptr; }
    if (ev_done_)    { hipEventDestroy(ev_done_);        ev_done_    = nullptr; }
}

void MtpDrafter::unload() {
    destroy_graphs();
    if (loaded_ || !vram_allocs_.empty() || h_pinned_) {
        hipSetDevice(primary_dev_id_);
        for (void* p : vram_allocs_) hipFree(p);
        vram_allocs_.clear();
        if (h_pinned_) {
            hipHostFree(h_pinned_);
            h_pinned_ = nullptr;
            d_pinned_ = nullptr;
        }
    }
    loaded_ = false;
}

bool MtpDrafter::upload_mtp_tensor(const GgufModel& m, const std::string& name, void*& dst_ptr, bool add_one_f32, std::string& err) {
    const GgufTensor* t = m.find(name);
    if (!t) {
        err = "MTP missing tensor: " + name;
        return false;
    }
    void* p = nullptr;
    hipError_t st = hipMalloc(&p, t->nbytes);
    if (st != hipSuccess) {
        err = "MTP hipMalloc failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    if (add_one_f32 && t->type == TensorType::F32) {
        const size_t n = t->nbytes / sizeof(float);
        std::vector<float> tmp(n);
        const float* src = reinterpret_cast<const float*>(t->ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = src[i] + 1.0f; // GemmaRMSNorm 1 + w
        st = hipMemcpy(p, tmp.data(), t->nbytes, hipMemcpyHostToDevice);
    } else {
        st = hipMemcpy(p, t->ptr, t->nbytes, hipMemcpyHostToDevice);
    }
    if (st != hipSuccess) {
        hipFree(p);
        err = "MTP hipMemcpy failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    dst_ptr = p;
    vram_allocs_.push_back(p);
    return true;
}

bool MtpDrafter::upload_weight(const GgufModel& m, const std::string& name, Weight& dst, bool add_one_f32, std::string& err) {
    const GgufTensor* t = m.find(name);
    if (!t) {
        err = "embedded MTP missing tensor: " + name;
        return false;
    }
    void* p = nullptr;
    hipError_t st = hipMalloc(&p, t->nbytes);
    if (st != hipSuccess) {
        err = "embedded MTP hipMalloc failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    if (add_one_f32 && t->type == TensorType::F32) {
        const size_t n = t->nbytes / sizeof(float);
        std::vector<float> tmp(n);
        const float* src = reinterpret_cast<const float*>(t->ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = src[i] + 1.0f;
        st = hipMemcpy(p, tmp.data(), t->nbytes, hipMemcpyHostToDevice);
    } else {
        st = hipMemcpy(p, t->ptr, t->nbytes, hipMemcpyHostToDevice);
    }
    if (st != hipSuccess) {
        hipFree(p);
        err = "embedded MTP hipMemcpy failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    dst.ptr = p;
    dst.type = t->type;
    dst.nbytes = t->nbytes;
    vram_allocs_.push_back(p);
    return true;
}

bool MtpDrafter::load_embedded_nextn(const GgufModel& m, const std::string& gguf_path, std::string& err) {
    EmbeddedMtpAudit audit;
    if (!audit_embedded_mtp(m, audit, err)) {
        err = gguf_path + ": " + err;
        return false;
    }
    const Qwen4ExpConfig& mc = m.config();
    if (mc.embedding_length != cfg_.embedding_length || mc.hc_count != cfg_.hc_count ||
        mc.hc_low_rank != cfg_.hc_low_rank || mc.head_count != cfg_.head_count ||
        mc.head_count_kv != cfg_.head_count_kv || mc.key_length != cfg_.key_length ||
        mc.rope_dim != cfg_.rope_dim || mc.expert_count != cfg_.expert_count ||
        mc.expert_used_count != cfg_.expert_used_count ||
        mc.expert_ffn_length != cfg_.expert_ffn_length ||
        mc.shared_ffn_length != cfg_.shared_ffn_length) {
        err = "embedded MTP geometry does not match the target model";
        return false;
    }

    const uint32_t l = mc.block_count;
    const std::string p = "blk." + std::to_string(l) + ".";
    if (!upload_weight(m, p + "nextn.eh_proj.weight",      nw_eh_proj_,      false, err) ||
        !upload_weight(m, p + "nextn.enorm.weight",        nw_enorm_,        false, err) ||
        !upload_weight(m, p + "nextn.hnorm.weight",        nw_hnorm_,        false, err) ||
        !upload_weight(m, p + "nextn.hc_head_norm.weight", nw_head_norm_,    false, err) ||
        !upload_weight(m, p + "nextn.hc_head_down.weight", nw_head_down_,    false, err) ||
        !upload_weight(m, p + "nextn.hc_head_up.weight",   nw_head_up_,      false, err) ||

        !upload_weight(m, p + "hc_attn_norm.weight",       nw_attn_hc_norm_, false, err) ||
        !upload_weight(m, p + "hc_attn_down.weight",       nw_attn_hc_down_, false, err) ||
        !upload_weight(m, p + "hc_attn_up.weight",         nw_attn_hc_up_,   false, err) ||
        !upload_weight(m, p + "hc_attn_inject.weight",     nw_attn_hc_inj_,  false, err) ||
        !upload_weight(m, p + "attn_q.weight",             nw_q_proj_,       false, err) ||
        !upload_weight(m, p + "attn_k.weight",             nw_k_proj_,       false, err) ||
        !upload_weight(m, p + "attn_v.weight",             nw_v_proj_,       false, err) ||
        !upload_weight(m, p + "attn_output.weight",        nw_o_proj_,       false, err) ||
        !upload_weight(m, p + "attn_q_norm.weight",        nw_q_norm_,       false, err) ||
        !upload_weight(m, p + "attn_k_norm.weight",        nw_k_norm_,       false, err) ||

        !upload_weight(m, p + "hc_ffn_norm.weight",        nw_ffn_hc_norm_,  false, err) ||
        !upload_weight(m, p + "hc_ffn_down.weight",        nw_ffn_hc_down_,  false, err) ||
        !upload_weight(m, p + "hc_ffn_up.weight",          nw_ffn_hc_up_,    false, err) ||
        !upload_weight(m, p + "hc_ffn_inject.weight",      nw_ffn_hc_inj_,   false, err) ||
        !upload_weight(m, p + "ffn_gate_inp.weight",       nw_router_,       false, err) ||
        !upload_weight(m, p + "ffn_gate_inp_shexp.weight", nw_sh_gate_inp_,  false, err) ||
        !upload_weight(m, p + "ffn_gate_shexp.weight",     nw_sh_gate_,      false, err) ||
        !upload_weight(m, p + "ffn_up_shexp.weight",       nw_sh_up_,        false, err) ||
        !upload_weight(m, p + "ffn_down_shexp.weight",     nw_sh_down_,      false, err) ||
        !upload_weight(m, p + "ffn_gate_exps.weight",      nw_exp_gate_,     false, err) ||
        !upload_weight(m, p + "ffn_up_exps.weight",        nw_exp_up_,       false, err) ||
        !upload_weight(m, p + "ffn_down_exps.weight",      nw_exp_down_,     false, err)) {
        return false;
    }

    auto dense_supported = [](TensorType t) {
        return t == TensorType::F32 || t == TensorType::BF16 || t == TensorType::Q8_0 ||
               t == TensorType::Q4_K || t == TensorType::Q5_1 || t == TensorType::Q5_K ||
               t == TensorType::Q6_K;
    };
    for (const Weight* w : {&nw_eh_proj_, &nw_attn_hc_down_, &nw_attn_hc_up_, &nw_attn_hc_inj_,
                            &nw_q_proj_, &nw_k_proj_, &nw_v_proj_, &nw_o_proj_,
                            &nw_ffn_hc_down_, &nw_ffn_hc_up_, &nw_ffn_hc_inj_,
                            &nw_router_, &nw_sh_gate_, &nw_sh_up_, &nw_sh_down_,
                            &nw_head_down_, &nw_head_up_}) {
        if (!dense_supported(w->type)) {
            err = std::string("embedded MTP dense projection quantization is unsupported: ") + quant_spec(w->type).name;
            return false;
        }
    }
    if (nw_exp_gate_.type != nw_exp_up_.type ||
        !(nw_exp_gate_.type == TensorType::Q4_K || nw_exp_gate_.type == TensorType::Q5_K ||
          nw_exp_gate_.type == TensorType::Q6_K || nw_exp_gate_.type == TensorType::IQ4_XS)) {
        err = "embedded MTP routed gate/up quantization must be a supported matching pair";
        return false;
    }
    if (!(nw_exp_down_.type == TensorType::Q4_K || nw_exp_down_.type == TensorType::Q5_K ||
          nw_exp_down_.type == TensorType::Q6_K || nw_exp_down_.type == TensorType::IQ4_XS ||
          nw_exp_down_.type == TensorType::Q5_1 || nw_exp_down_.type == TensorType::Q8_0)) {
        err = "embedded MTP routed down quantization is unsupported";
        return false;
    }

    const uint64_t H = mc.embedding_length;
    const uint64_t FFN = mc.expert_ffn_length;
    nw_exp_gate_stride_ = tensor_nbytes(nw_exp_gate_.type, H, FFN);
    nw_exp_up_stride_   = tensor_nbytes(nw_exp_up_.type,   H, FFN);
    nw_exp_down_stride_ = tensor_nbytes(nw_exp_down_.type, FFN, H);
    embedded_nextn_ = true;
    std::fprintf(stderr, "[uka-mtp] Embedded NextN blk.%u: H=%u hc=%u experts=%u/%u logical tensors %.2f MiB%s\n",
                 audit.layer, audit.hidden, audit.hc_streams, audit.experts_per_token, audit.experts,
                 double(audit.logical_tensor_bytes) / (1024.0 * 1024.0),
                 audit.has_sparse_indexer ? " (indexer present; dense draft attention)" : "");
    return true;
}

bool MtpDrafter::load(
    const std::string& gguf_path,
    const Qwen4ExpConfig& cfg,
    int max_seq,
    const void* main_token_embd_q8_0,
    TensorType main_token_embd_type,
    TensorType main_output_type,
    const void* main_output_ptr,
    int vocab_size,
    int primary_dev_id,
    std::string& err) {
    unload();
    cfg_ = cfg;
    max_seq_ = max_seq;
    vocab_size_ = vocab_size;
    primary_dev_id_ = primary_dev_id;
    main_embd_q8_0_ = main_token_embd_q8_0;
    main_embd_type_ = main_token_embd_type;
    main_out_type_  = main_output_type;
    main_out_ptr_   = main_output_ptr;

    GgufModel m;
    if (!m.open(gguf_path, err)) return false;
    if (main_embd_type_ != TensorType::Q8_0 && main_embd_type_ != TensorType::Q5_K) {
        err = std::string("MTP requires a Q8_0 or Q5_K token embedding, got ") + quant_spec(main_embd_type_).name;
        return false;
    }

    hipSetDevice(primary_dev_id_);

    const std::string embedded_prefix = "blk." + std::to_string(m.config().block_count) + ".nextn.eh_proj.weight";
    embedded_nextn_ = false;
    if (m.find(embedded_prefix)) {
        if (!load_embedded_nextn(m, gguf_path, err)) {
            unload();
            return false;
        }
    } else if (!upload_mtp_tensor(m, "mtp.pre_fc_norm_embedding.weight", w_pre_fc_norm_emb_, true, err) ||
        !upload_mtp_tensor(m, "mtp.pre_fc_norm_hidden.weight",    w_pre_fc_norm_hid_, true, err) ||
        !upload_mtp_tensor(m, "mtp.fc_embedding.weight",          w_fc_emb_,          false, err) ||
        !upload_mtp_tensor(m, "mtp.fc_hidden.weight",             w_fc_hid_,          false, err) ||

        !upload_mtp_tensor(m, "mtp.layers.0.attn_hyper_connection.hc_norm.weight",               w_attn_hc_norm_, true, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", w_attn_hc_down_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",   w_attn_hc_up_,   false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",   w_attn_hc_inj_,  false, err) ||

        !upload_mtp_tensor(m, "mtp.layers.0.self_attn.q_proj.weight", w_q_proj_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.self_attn.k_proj.weight", w_k_proj_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.self_attn.v_proj.weight", w_v_proj_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.self_attn.o_proj.weight", w_o_proj_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.self_attn.q_norm.weight", w_q_norm_, true, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.self_attn.k_norm.weight", w_k_norm_, true, err) ||

        !upload_mtp_tensor(m, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",               w_mlp_hc_norm_, true, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", w_mlp_hc_down_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",   w_mlp_hc_up_,   false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",   w_mlp_hc_inj_,  false, err) ||

        !upload_mtp_tensor(m, "mtp.layers.0.mlp.gate.weight",                     w_router_,      false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp.shared_expert.gate_proj.weight",  w_sh_gate_,     false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp.shared_expert.up_proj.weight",    w_sh_up_,       false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp.shared_expert.down_proj.weight",  w_sh_down_,     false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp.shared_expert_gate.weight",       w_sh_gate_inp_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp.experts.gate_up_proj",            w_exp_gate_up_, false, err) ||
        !upload_mtp_tensor(m, "mtp.layers.0.mlp.experts.down_proj",               w_exp_down_,    false, err) ||

        !upload_mtp_tensor(m, "mtp.hyper_connection_mixer.hc_norm.weight",               w_mixer_norm_, true, err) ||
        !upload_mtp_tensor(m, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", w_mixer_down_, false, err) ||
        !upload_mtp_tensor(m, "mtp.hyper_connection_mixer.input_mix_weight_up.weight",   w_mixer_up_,   false, err)) {
        unload();
        return false;
    }

    if (!embedded_nextn_ && main_embd_type_ != TensorType::Q8_0) {
        err = "standalone MTP requires a Q8_0 target token embedding";
        unload();
        return false;
    }

    const int H      = static_cast<int>(cfg_.embedding_length);
    const int FFN    = static_cast<int>(cfg_.expert_ffn_length);
    const int hc     = static_cast<int>(cfg_.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg_.hc_low_rank);
    const int n_head = static_cast<int>(cfg_.head_count);
    const int n_kv   = static_cast<int>(cfg_.head_count_kv);
    const int hd     = static_cast<int>(cfg_.key_length);

    if (!alloc_dev(k_cache_, size_t(n_kv) * max_seq_ * hd, vram_allocs_, err) ||
        !alloc_dev(v_cache_, size_t(n_kv) * max_seq_ * hd, vram_allocs_, err) ||
        !alloc_dev(d_emb_, H, vram_allocs_, err) ||
        !alloc_dev(d_en_, H, vram_allocs_, err) ||
        !alloc_dev(d_e2_, H, vram_allocs_, err) ||
        !alloc_dev(d_hn_, hc_dim, vram_allocs_, err) ||
        !alloc_dev(d_h2_, hc_dim, vram_allocs_, err) ||
        !alloc_dev(d_R_, hc_dim, vram_allocs_, err) ||
        !alloc_dev(d_xn_, hc_dim, vram_allocs_, err) ||
        !alloc_dev(d_lo_, hc_lr, vram_allocs_, err) ||
        !alloc_dev(d_gate_hc_, hc_dim, vram_allocs_, err) ||
        !alloc_dev(d_mixed_, H, vram_allocs_, err) ||
        !alloc_dev(d_inj_, hc, vram_allocs_, err) ||
        !alloc_dev(d_qfull_, n_head * 2 * hd, vram_allocs_, err) ||
        !alloc_dev(d_qfp16_, n_head * hd, vram_allocs_, err) ||
        !alloc_dev(d_kraw_, n_kv * hd, vram_allocs_, err) ||
        !alloc_dev(d_vraw_, n_kv * hd, vram_allocs_, err) ||
        !alloc_dev(d_attn_, n_head * hd, vram_allocs_, err) ||
        !alloc_dev(d_part_o_, size_t(kernels::kQsaDecodeSplits) * n_head * hd, vram_allocs_, err) ||
        !alloc_dev(d_part_m_, size_t(kernels::kQsaDecodeSplits) * n_head, vram_allocs_, err) ||
        !alloc_dev(d_part_l_, size_t(kernels::kQsaDecodeSplits) * n_head, vram_allocs_, err) ||
        !alloc_dev(d_bout_, H, vram_allocs_, err) ||
        !alloc_dev(d_rlogits_, cfg_.expert_count, vram_allocs_, err) ||
        !alloc_dev(d_rids_, 16, vram_allocs_, err) ||
        !alloc_dev(d_rw_, 16, vram_allocs_, err) ||
        !alloc_dev(d_sh_g_, FFN, vram_allocs_, err) ||
        !alloc_dev(d_sh_u_, FFN, vram_allocs_, err) ||
        !alloc_dev(d_sh_out_, H, vram_allocs_, err) ||
        !alloc_dev(d_inter_, cfg_.expert_used_count * FFN, vram_allocs_, err) ||
        !alloc_dev(d_logits_, vocab_size_, vram_allocs_, err) ||
        !alloc_dev(d_R_in_, hc_dim, vram_allocs_, err)) {
        unload();
        return false;
    }

    if (embedded_nextn_) {
        if (!alloc_dev(d_eh_in_, size_t(hc) * 2 * H, vram_allocs_, err) ||
            !alloc_dev(d_xq8_, size_t(H / 32), vram_allocs_, err) ||
            !alloc_dev(d_xfp16_, H, vram_allocs_, err) ||
            !alloc_dev(d_hot_out16_, H, vram_allocs_, err) ||
            !alloc_dev(d_hot_identity_, cfg_.expert_count, vram_allocs_, err)) {
            unload();
            return false;
        }
        std::vector<int32_t> identity(cfg_.expert_count);
        for (uint32_t i = 0; i < cfg_.expert_count; ++i) identity[i] = static_cast<int32_t>(i);
        if (hipMemcpy(d_hot_identity_, identity.data(), identity.size() * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) {
            err = "embedded MTP hot-slot identity upload failed";
            unload();
            return false;
        }
    }

    if (hipHostMalloc(reinterpret_cast<void**>(&h_pinned_), 64, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        err = "MTP hipHostMalloc failed";
        unload();
        return false;
    }
    hipHostGetDevicePointer(reinterpret_cast<void**>(&d_pinned_), h_pinned_, 0);

    loaded_ = true;
    reset();
    hipStream_t tmp_s = nullptr;
    hipStreamCreate(&tmp_s);
    build_graphs(tmp_s);
    hipStreamDestroy(tmp_s);
    std::fprintf(stderr, "[uka-mtp] Loaded %s (%s, 100%% R9700 VRAM resident, HIP Graphs: %s)\n",
                 gguf_path.c_str(), embedded_nextn_ ? "embedded NextN" : "standalone Q2_0",
                 full_graph_ ? "ON" : "OFF");
    return true;
}

void MtpDrafter::reset() {
    if (!loaded_) return;
    hipSetDevice(primary_dev_id_);
    const size_t kv_bytes = size_t(cfg_.head_count_kv) * max_seq_ * cfg_.key_length * sizeof(__half);
    hipMemset(k_cache_, 0, kv_bytes);
    hipMemset(v_cache_, 0, kv_bytes);
}

void MtpDrafter::record_step_native(bool full, hipStream_t ps) {
    const int H      = static_cast<int>(cfg_.embedding_length);
    const int FFN    = static_cast<int>(cfg_.expert_ffn_length);
    const int hc     = static_cast<int>(cfg_.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg_.hc_low_rank);
    const int n_head = static_cast<int>(cfg_.head_count);
    const int n_kv   = static_cast<int>(cfg_.head_count_kv);
    const int hd     = static_cast<int>(cfg_.key_length);
    const int n_rot  = static_cast<int>(cfg_.rope_dim);
    const int n_exp  = static_cast<int>(cfg_.expert_count);
    const int k_used = static_cast<int>(cfg_.expert_used_count);
    const float eps  = cfg_.rms_eps;

    // 1. NextN combiner: per-stream hnorm(h), enorm(embedding), concat, then
    // the checkpoint's fused eh_proj. This is the exact qwen4exp semantics:
    // the combiner runs independently for every hyper-connection stream.
    if (main_embd_type_ == TensorType::Q5_K) {
        kernels::launch_embed_q5_k_batch(main_embd_q8_0_, d_pinned_ + 1, d_emb_, 1, H, ps);
    } else {
        kernels::launch_embed_q8_0_devtok(main_embd_q8_0_, d_pinned_ + 1, d_emb_, H, ps);
    }
    kernels::launch_rms_norm_single(d_emb_, static_cast<const float*>(nw_enorm_.ptr), d_en_, H, eps, ps);
    kernels::launch_rms_norm_grouped(d_R_in_, static_cast<const float*>(nw_hnorm_.ptr), d_hn_, H, hc, hc, eps, ps);
    kernels::launch_mtp_eh_concat_batch(d_en_, d_hn_, d_eh_in_, 1, H, hc, ps);
    kernels::launch_gemv_batch(nw_eh_proj_.type, nw_eh_proj_.ptr, d_eh_in_, d_R_, H, 2 * H, hc, ps);

    // 2. Draft block attention hyper-connection (trunk-style full-attention layer).
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(nw_attn_hc_norm_.ptr), d_xn_, H, hc, hc, eps, ps);
    kernels::launch_gemv(nw_attn_hc_down_.type, nw_attn_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, ps);
    kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
    kernels::launch_gemv(nw_attn_hc_up_.type, nw_attn_hc_up_.ptr, d_lo_, d_gate_hc_, hc_dim, hc_lr, ps);
    kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    kernels::launch_gemv(nw_attn_hc_inj_.type, nw_attn_hc_inj_.ptr, d_xn_, d_inj_, hc, hc_dim, ps);

    // 3. Append this draft position to the MTP block's dense KV cache.
    kernels::launch_gemv(nw_k_proj_.type, nw_k_proj_.ptr, d_mixed_, d_kraw_, n_kv * hd, H, ps);
    kernels::launch_gemv(nw_v_proj_.type, nw_v_proj_.ptr, d_mixed_, d_vraw_, n_kv * hd, H, ps);
    kernels::launch_qsa_k_norm_rope_append(d_kraw_, d_vraw_, static_cast<const float*>(nw_k_norm_.ptr),
                                           k_cache_, v_cache_, n_kv, hd, n_rot,
                                           d_pinned_, max_seq_, cfg_.rope_freq_base, eps, ps);
    if (!full) return;

    // 4. Dense full attention. The blk.40 indexer tensors are deliberately not
    // used: draft tokens are strictly verified, and dense attention is the
    // numerical superset used by the reference implementation.
    kernels::launch_gemv(nw_q_proj_.type, nw_q_proj_.ptr, d_mixed_, d_qfull_, n_head * 2 * hd, H, ps);
    kernels::launch_qsa_q_norm_rope(d_qfull_, static_cast<const float*>(nw_q_norm_.ptr), d_qfp16_,
                                    n_head, hd, n_rot, d_pinned_, cfg_.rope_freq_base, eps, ps);
    kernels::launch_qsa_decode_attn_gated(d_qfp16_, d_qfull_, k_cache_, v_cache_,
                                          d_part_o_, d_part_m_, d_part_l_, d_attn_,
                                          n_head, n_kv, hd, d_pinned_, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
    kernels::launch_gemv(nw_o_proj_.type, nw_o_proj_.ptr, d_attn_, d_bout_, H, n_head * hd, ps);
    kernels::launch_gr_write(d_R_, d_bout_, d_inj_, H, hc, ps);

    // 5. Draft block MoE hyper-connection. All embedded experts remain in
    // their original GGUF quantization and are resident in one expert-major
    // tensor per projection; the identity slot table makes every expert hot.
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(nw_ffn_hc_norm_.ptr), d_xn_, H, hc, hc, eps, ps);
    kernels::launch_gemv(nw_ffn_hc_down_.type, nw_ffn_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, ps);
    kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
    kernels::launch_gemv(nw_ffn_hc_up_.type, nw_ffn_hc_up_.ptr, d_lo_, d_gate_hc_, hc_dim, hc_lr, ps);
    kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    kernels::launch_gemv(nw_ffn_hc_inj_.type, nw_ffn_hc_inj_.ptr, d_xn_, d_inj_, hc, hc_dim, ps);

    kernels::launch_gemv(nw_router_.type, nw_router_.ptr, d_mixed_, d_rlogits_, n_exp, H, ps);
    kernels::launch_router_top10(d_rlogits_, d_rids_, d_rw_, n_exp, k_used, ps);

    kernels::launch_gemv(nw_sh_gate_.type, nw_sh_gate_.ptr, d_mixed_, d_sh_g_, FFN, H, ps);
    kernels::launch_gemv(nw_sh_up_.type, nw_sh_up_.ptr, d_mixed_, d_sh_u_, FFN, H, ps);
    kernels::launch_swiglu(d_sh_g_, d_sh_u_, d_sh_g_, FFN, ps);
    kernels::launch_gemv(nw_sh_down_.type, nw_sh_down_.ptr, d_sh_g_, d_sh_out_, H, FFN, ps);
    kernels::launch_shared_gate_scale(d_mixed_, static_cast<const float*>(nw_sh_gate_inp_.ptr), d_sh_out_, H, ps);

    kernels::launch_quantize_q8_1(d_mixed_, d_xq8_, H, ps);
    kernels::launch_f32_to_fp16(d_mixed_, d_xfp16_, H, ps);
    kernels::launch_fused_experts_r9700_device(
        nw_exp_gate_.type, nw_exp_up_.type, nw_exp_down_.type,
        nw_exp_gate_.ptr, nw_exp_up_.ptr, nw_exp_down_.ptr,
        nw_exp_gate_stride_, nw_exp_up_stride_, nw_exp_down_stride_,
        d_hot_identity_, d_rids_, d_rw_, d_xq8_, d_xfp16_,
        d_inter_, d_hot_out16_, H, FFN, k_used, ps, 1, n_exp);
    kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out16_, nullptr,
                                             true, false, d_inj_, d_R_, H, hc, ps);

    // 6. The MTP tail owns a head-level hyper-connection mixer (not the
    // trunk output_hc_* weights) before reusing the target LM head. The wide
    // pre-mixer residual stays in d_R_ for the next draft step.
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(nw_head_norm_.ptr), d_xn_, H, hc, hc, eps, ps);
    kernels::launch_gemv(nw_head_down_.type, nw_head_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, ps);
    kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
    kernels::launch_gemv(nw_head_up_.type, nw_head_up_.ptr, d_lo_, d_gate_hc_, hc_dim, hc_lr, ps);
    kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);

    kernels::launch_gemv(main_out_type_, main_out_ptr_, d_mixed_, d_logits_, vocab_size_, H, ps);
    kernels::launch_argmax_f32(d_logits_, vocab_size_, d_pinned_ + 2, ps, ban_mask_dev_, ban_penalty_);
}

void MtpDrafter::record_step(bool full, hipStream_t ps) {
    if (embedded_nextn_) {
        record_step_native(full, ps);
        return;
    }
    const int H      = static_cast<int>(cfg_.embedding_length);
    const int FFN    = static_cast<int>(cfg_.expert_ffn_length);
    const int hc     = static_cast<int>(cfg_.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg_.hc_low_rank);
    const int n_head = static_cast<int>(cfg_.head_count);
    const int n_kv   = static_cast<int>(cfg_.head_count_kv);
    const int hd     = static_cast<int>(cfg_.key_length);
    const int n_rot  = static_cast<int>(cfg_.rope_dim);
    const int n_exp  = static_cast<int>(cfg_.expert_count);
    const int k_used = static_cast<int>(cfg_.expert_used_count);
    const float eps  = cfg_.rms_eps;

    // 1. Input branches: emb(tok) -> rms_norm -> fc_embedding; R_in -> rms_norm -> batched fc_hidden[4]
    kernels::launch_embed_q8_0_devtok(main_embd_q8_0_, d_pinned_ + 1, d_emb_, H, ps);
    kernels::launch_rms_norm_single(d_emb_, static_cast<const float*>(w_pre_fc_norm_emb_), d_en_, H, eps, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_fc_emb_), d_en_, d_e2_, H, H, ps);

    kernels::launch_rms_norm_single(d_R_in_, static_cast<const float*>(w_pre_fc_norm_hid_), d_hn_, hc_dim, eps, ps);
    kernels::launch_gemm_bf16_t4(static_cast<const uint16_t*>(w_fc_hid_), d_hn_, d_h2_, H, H, ps);
    kernels::launch_add_streams_broadcast(d_h2_, d_e2_, d_R_, H, hc, ps);

    // 2. Attention Hyper-Connection
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(w_attn_hc_norm_), d_xn_, H, hc, hc, eps, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_attn_hc_down_), d_xn_, d_lo_, hc_lr, hc_dim, ps);
    kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_attn_hc_up_), d_lo_, d_gate_hc_, hc_dim, hc_lr, ps);
    kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_attn_hc_inj_), d_xn_, d_inj_, hc, hc_dim, ps);

    // 3. K/V append into MTP's own KV cache
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_k_proj_), d_mixed_, d_kraw_, n_kv * hd, H, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_v_proj_), d_mixed_, d_vraw_, n_kv * hd, H, ps);
    kernels::launch_qsa_k_norm_rope_append(d_kraw_, d_vraw_, static_cast<const float*>(w_k_norm_),
                                           k_cache_, v_cache_, n_kv, hd, n_rot,
                                           d_pinned_, max_seq_, cfg_.rope_freq_base, eps, ps);
    if (!full) return;

    // 4. QSA Attention + Output Proj + HC write
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_q_proj_), d_mixed_, d_qfull_, n_head * 2 * hd, H, ps);
    kernels::launch_qsa_q_norm_rope(d_qfull_, static_cast<const float*>(w_q_norm_), d_qfp16_,
                                    n_head, hd, n_rot, d_pinned_, cfg_.rope_freq_base, eps, ps);
    kernels::launch_qsa_decode_attn_gated(d_qfp16_, d_qfull_, k_cache_, v_cache_,
                                          d_part_o_, d_part_m_, d_part_l_, d_attn_,
                                          n_head, n_kv, hd, d_pinned_, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_o_proj_), d_attn_, d_bout_, H, n_head * hd, ps);
    kernels::launch_gr_write(d_R_, d_bout_, d_inj_, H, hc, ps);

    // 5. MLP Hyper-Connection + Resident Q2_0 MoE + Shared Expert + HC write
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(w_mlp_hc_norm_), d_xn_, H, hc, hc, eps, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_mlp_hc_down_), d_xn_, d_lo_, hc_lr, hc_dim, ps);
    kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_mlp_hc_up_), d_lo_, d_gate_hc_, hc_dim, hc_lr, ps);
    kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_mlp_hc_inj_), d_xn_, d_inj_, hc, hc_dim, ps);

    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_router_), d_mixed_, d_rlogits_, n_exp, H, ps);
    kernels::launch_router_top10(d_rlogits_, d_rids_, d_rw_, n_exp, k_used, ps);

    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_sh_gate_), d_mixed_, d_sh_g_, FFN, H, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_sh_up_),   d_mixed_, d_sh_u_, FFN, H, ps);
    kernels::launch_swiglu(d_sh_g_, d_sh_u_, d_sh_g_, FFN, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_sh_down_), d_sh_g_, d_sh_out_, H, FFN, ps);
    kernels::launch_shared_gate_scale_bf16(d_mixed_, static_cast<const uint16_t*>(w_sh_gate_inp_), d_sh_out_, H, ps);

    kernels::launch_mtp_moe_q2_0(w_exp_gate_up_, w_exp_down_, d_mixed_, d_rids_, d_rw_,
                                 d_inter_, d_sh_out_, H, FFN, k_used, ps);
    kernels::launch_gr_write(d_R_, d_sh_out_, d_inj_, H, hc, ps);

    // 6. Final HC Mixer + Main Model LM Head -> Argmax Draft Token!
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(w_mixer_norm_), d_xn_, H, hc, hc, eps, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_mixer_down_), d_xn_, d_lo_, hc_lr, hc_dim, ps);
    kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
    kernels::launch_gemv_bf16_vec(static_cast<const uint16_t*>(w_mixer_up_), d_lo_, d_gate_hc_, hc_dim, hc_lr, ps);
    kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);

    kernels::launch_gemv(main_out_type_, main_out_ptr_, d_mixed_, d_logits_, vocab_size_, H, ps);
    kernels::launch_argmax_f32(d_logits_, vocab_size_, d_pinned_ + 2, ps, ban_mask_dev_, ban_penalty_);
}

void MtpDrafter::set_ban_mask(const uint8_t* ban_mask_dev, float ban_penalty, hipStream_t ps) {
    ban_mask_dev_ = ban_mask_dev;
    ban_penalty_  = ban_penalty;
    if (loaded_) build_graphs(ps);
}

void MtpDrafter::build_graphs(hipStream_t ps) {
    destroy_graphs();
    hipEventCreateWithFlags(&ev_done_, hipEventDisableTiming);
    if (std::getenv("UKA_NO_GRAPH") != nullptr) return;
    hipGraph_t fg = nullptr, sg = nullptr;
    if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) == hipSuccess) {
        record_step(true, ps);
        if (hipStreamEndCapture(ps, &fg) == hipSuccess && fg) {
            if (hipGraphInstantiate(&full_graph_, fg, nullptr, nullptr, 0) != hipSuccess) full_graph_ = nullptr;
            hipGraphDestroy(fg);
        }
    }
    if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) == hipSuccess) {
        record_step(false, ps);
        if (hipStreamEndCapture(ps, &sg) == hipSuccess && sg) {
            if (hipGraphInstantiate(&sync_graph_, sg, nullptr, nullptr, 0) != hipSuccess) sync_graph_ = nullptr;
            hipGraphDestroy(sg);
        }
    }
}

bool MtpDrafter::step(
    int32_t tok,
    const float* R_in_dev,
    int pos,
    bool full,
    int32_t* out_draft_tok,
    float* out_R_dev,
    hipStream_t ps,
    std::string& err) {
    if (!loaded_) { err = "MTP not loaded"; return false; }
    if (pos >= max_seq_) { err = "MTP max_seq exceeded"; return false; }

    const size_t hc_dim = size_t(cfg_.embedding_length) * cfg_.hc_count;
    h_pinned_[0] = pos;
    h_pinned_[1] = tok;
    hipMemcpyAsync(d_R_in_, R_in_dev, hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);

    if (full && full_graph_) {
        hipGraphLaunch(full_graph_, ps);
    } else if (!full && sync_graph_) {
        hipGraphLaunch(sync_graph_, ps);
    } else {
        record_step(full, ps);
    }

    if (full && out_R_dev) {
        hipMemcpyAsync(out_R_dev, d_R_, hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    }
    hipEventRecord(ev_done_, ps);
    while (hipEventQuery(ev_done_) == hipErrorNotReady) _mm_pause();
    if (full && out_draft_tok) *out_draft_tok = h_pinned_[2];
    return true;
}

bool MtpDrafter::prefill_kv_batch(
    const int32_t* tok_ids_host,
    const float* R_in_dev,
    int pos0,
    int T_tot,
    hipStream_t ps,
    std::string& err) {
    if (!loaded_) { err = "MTP not loaded"; return false; }
    if (T_tot <= 0) return true;
    if (pos0 + T_tot > max_seq_) { err = "MTP max_seq exceeded"; return false; }

    const int H      = static_cast<int>(cfg_.embedding_length);
    const int hc     = static_cast<int>(cfg_.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg_.hc_low_rank);
    const int n_kv   = static_cast<int>(cfg_.head_count_kv);
    const int hd     = static_cast<int>(cfg_.key_length);
    const int n_rot  = static_cast<int>(cfg_.rope_dim);
    const float eps  = cfg_.rms_eps;
    const int kChunk = std::min(T_tot, embedded_nextn_ ? 4 : 128);

    std::vector<void*> tmp;
    auto free_tmp = [&]() { for (void* p : tmp) hipFree(p); tmp.clear(); };
    int32_t* b_toks = nullptr;
    float *b_emb = nullptr, *b_en = nullptr, *b_e2 = nullptr;
    float *b_hn = nullptr, *b_h2 = nullptr, *b_R = nullptr, *b_xn = nullptr;
    float *b_eh = nullptr;
    float *b_lo = nullptr, *b_ghc = nullptr, *b_mixed = nullptr;
    float *b_kraw = nullptr, *b_vraw = nullptr;

    if (!alloc_dev(b_toks,  size_t(kChunk), tmp, err) ||
        !alloc_dev(b_emb,   size_t(kChunk) * H, tmp, err) ||
        !alloc_dev(b_en,    size_t(kChunk) * H, tmp, err) ||
        !alloc_dev(b_e2,    size_t(kChunk) * H, tmp, err) ||
        !alloc_dev(b_hn,    size_t(kChunk) * hc_dim, tmp, err) ||
        !alloc_dev(b_h2,    size_t(kChunk) * hc_dim, tmp, err) ||
        !alloc_dev(b_eh,    size_t(kChunk) * hc * 2 * H, tmp, err) ||
        !alloc_dev(b_R,     size_t(kChunk) * hc_dim, tmp, err) ||
        !alloc_dev(b_xn,    size_t(kChunk) * hc_dim, tmp, err) ||
        !alloc_dev(b_lo,    size_t(kChunk) * hc_lr, tmp, err) ||
        !alloc_dev(b_ghc,   size_t(kChunk) * hc_dim, tmp, err) ||
        !alloc_dev(b_mixed, size_t(kChunk) * H, tmp, err) ||
        !alloc_dev(b_kraw,  size_t(kChunk) * n_kv * hd, tmp, err) ||
        !alloc_dev(b_vraw,  size_t(kChunk) * n_kv * hd, tmp, err)) {
        free_tmp();
        return false;
    }

    for (int off = 0; off < T_tot; off += kChunk) {
        const int T = std::min(kChunk, T_tot - off);
        const float* R_chunk = R_in_dev + size_t(off) * hc_dim;
        hipMemcpyAsync(b_toks, tok_ids_host + off, size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, ps);

        if (embedded_nextn_) {
            if (main_embd_type_ == TensorType::Q5_K) {
                kernels::launch_embed_q5_k_batch(main_embd_q8_0_, b_toks, b_emb, T, H, ps);
            } else {
                kernels::launch_embed_q8_0_batch(main_embd_q8_0_, b_toks, b_emb, T, H, ps);
            }
            kernels::launch_rms_norm_grouped(b_emb, static_cast<const float*>(nw_enorm_.ptr), b_en, H, T, 1, eps, ps);
            kernels::launch_rms_norm_grouped(R_chunk, static_cast<const float*>(nw_hnorm_.ptr), b_hn, H, T * hc, hc, eps, ps);
            kernels::launch_mtp_eh_concat_batch(b_en, b_hn, b_eh, T, H, hc, ps);
            kernels::launch_gemv_batch(nw_eh_proj_.type, nw_eh_proj_.ptr, b_eh, b_R, H, 2 * H, T * hc, ps);

            kernels::launch_rms_norm_grouped(b_R, static_cast<const float*>(nw_attn_hc_norm_.ptr), b_xn, H, T * hc, hc, eps, ps);
            kernels::launch_gemv_batch(nw_attn_hc_down_.type, nw_attn_hc_down_.ptr, b_xn, b_lo, hc_lr, hc_dim, T, ps);
            kernels::launch_gr_down_silu_batch(b_lo, T, hc_lr, hc, ps);
            kernels::launch_gemv_batch(nw_attn_hc_up_.type, nw_attn_hc_up_.ptr, b_lo, b_ghc, hc_dim, hc_lr, T, ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_ghc, b_mixed, T, H, hc, ps);

            kernels::launch_gemv_batch(nw_k_proj_.type, nw_k_proj_.ptr, b_mixed, b_kraw, n_kv * hd, H, T, ps);
            kernels::launch_gemv_batch(nw_v_proj_.type, nw_v_proj_.ptr, b_mixed, b_vraw, n_kv * hd, H, T, ps);
            kernels::launch_qsa_k_norm_rope_append_batch(b_kraw, b_vraw, static_cast<const float*>(nw_k_norm_.ptr),
                                                         k_cache_, v_cache_, T, n_kv, hd, n_rot,
                                                         pos0 + off, max_seq_, cfg_.rope_freq_base, eps, ps);
            continue;
        }

        // 1. emb(tok) -> rms_norm -> fc_emb; R_in -> rms_norm -> fc_hid -> broadcast add
        kernels::launch_embed_q8_0_batch(main_embd_q8_0_, b_toks, b_emb, T, H, ps);
        kernels::launch_rms_norm_grouped(b_emb, static_cast<const float*>(w_pre_fc_norm_emb_), b_en, H, T, 1, eps, ps);
        kernels::launch_gemm_bf16_batch(static_cast<const uint16_t*>(w_fc_emb_), b_en, b_e2, T, H, H, ps);

        kernels::launch_rms_norm_grouped(R_chunk, static_cast<const float*>(w_pre_fc_norm_hid_), b_hn, hc_dim, T, 1, eps, ps);
        kernels::launch_gemm_bf16_batch(static_cast<const uint16_t*>(w_fc_hid_), b_hn, b_h2, T * hc, H, H, ps);
        kernels::launch_add_streams_broadcast_batch(b_h2, b_e2, b_R, T, H, hc, ps);

        // 2. Attention Hyper-Connection
        kernels::launch_rms_norm_grouped(b_R, static_cast<const float*>(w_attn_hc_norm_), b_xn, H, T * hc, hc, eps, ps);
        kernels::launch_gemm_bf16_batch(static_cast<const uint16_t*>(w_attn_hc_down_), b_xn, b_lo, T, hc_lr, hc_dim, ps);
        kernels::launch_gr_down_silu_batch(b_lo, T, hc_lr, hc, ps);
        kernels::launch_gemm_bf16_batch(static_cast<const uint16_t*>(w_attn_hc_up_), b_lo, b_ghc, T, hc_dim, hc_lr, ps);
        kernels::launch_gr_pre_gated_batch(b_xn, b_ghc, b_mixed, T, H, hc, ps);

        // 3. K/V append into MTP's own KV cache
        kernels::launch_gemm_bf16_batch(static_cast<const uint16_t*>(w_k_proj_), b_mixed, b_kraw, T, n_kv * hd, H, ps);
        kernels::launch_gemm_bf16_batch(static_cast<const uint16_t*>(w_v_proj_), b_mixed, b_vraw, T, n_kv * hd, H, ps);
        kernels::launch_qsa_k_norm_rope_append_batch(b_kraw, b_vraw, static_cast<const float*>(w_k_norm_),
                                                     k_cache_, v_cache_, T, n_kv, hd, n_rot,
                                                     pos0 + off, max_seq_, cfg_.rope_freq_base, eps, ps);
    }

    hipStreamSynchronize(ps);
    free_tmp();
    return true;
}

} // namespace uka
