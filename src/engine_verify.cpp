#include "engine_backend.hpp"
#include "engine_internal.hpp"
#include "spec_rollback.hpp"
#include "uka/env_flags.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

void UkaEngine::destroy_verify_graphs() {
    for (int t = 0; t <= kMaxVerifyT; ++t) {
        auto& gs = v_graphs_[t];
        for (int p = 0; p < 2; ++p) {
            for (auto g : gs.pre[p]) if (g) hipGraphExecDestroy(g);
            gs.pre[p].clear();
            for (auto g : gs.sh[p]) if (g) hipGraphExecDestroy(g);
            gs.sh[p].clear();
        }
        if (gs.lm) { hipGraphExecDestroy(gs.lm); gs.lm = nullptr; }
        gs.ready = false;
        gs.lm_fused = false;
    }
}

void UkaEngine::destroy_tree_graphs() {
    for (auto& width : tree_graphs_) {
        for (auto& graph : width) {
            if (graph.exec) hipGraphExecDestroy(graph.exec);
            graph = {};
        }
    }
}

void UkaEngine::free_verify_scratch() {
    destroy_verify_graphs();
    destroy_tree_graphs();
    if (gdn_commit_stream_) {
        hipStreamSynchronize(gdn_commit_stream_);
        hipStreamDestroy(gdn_commit_stream_);
        gdn_commit_stream_ = nullptr;
    }
    if (ev_gdn_commit_) { hipEventDestroy(ev_gdn_commit_); ev_gdn_commit_ = nullptr; }
    if (ev_gdn_pre_)    { hipEventDestroy(ev_gdn_pre_);    ev_gdn_pre_ = nullptr; }
    gdn_parity_ = 0;
    parity_pool_ = false;
    if (!verify_ready_ && verify_vram_allocs_.empty()) return;
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        if (vc_inter_)   { hipFree(vc_inter_);   vc_inter_ = nullptr; }
        if (vc_out_f32_) { hipFree(vc_out_f32_); vc_out_f32_ = nullptr; }
    }
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        for (void* p : verify_vram_allocs_) hipFree(p);
    }
    verify_vram_allocs_.clear();
    vb_routed_groups_ = nullptr;
    vb_routed_ids_ = nullptr;
    vb_routed_weights_ = vb_routed_down_ = nullptr;
    vb_router_ctr_ = nullptr;
    gdn_state_snap_.clear();
    gdn_conv_snap_.clear();
    v_gdn_qkv_.clear();
    v_gdn_h_.clear();
    v_gdn_gate_.clear();
    v_gdn_beta_.clear();
    v_gdn_exp_.clear();
    v_tree_gdn_ = nullptr;
    v_ple_hist_ = nullptr;
    v_qsa_anc_k_ = v_qsa_anc_v_ = nullptr;
    v_qsa_anc_k8_ = v_qsa_anc_v8_ = nullptr;
    v_qsa_anc_ks_ = v_qsa_anc_vs_ = nullptr;
    v_qsa_rk_.clear();
    v_qsa_rv_.clear();
    v_idx_qk_.clear();
    v_idx_q16_ = nullptr;
    v_idx_scores_ = nullptr;
    v_idx_tiles_ = nullptr;
    v_tree_gather_ = nullptr;
    vs_path_ = nullptr;
    vs_posids_ = nullptr;
    vs_commit_pos_ = nullptr;
    tree_ready_ = false;
    v_shared_.free();
    vs_d0_ = vs_d1_ = nullptr;
    verify_ready_ = false;
}

bool UkaEngine::init_verify_scratch(int graph_T, std::string& err) {
    if (verify_ready_) {
        if (graph_T >= 1 && graph_T <= kMaxVerifyT && !v_graphs_[graph_T].ready) {
            build_verify_graphs(graph_T);
        }
        return true;
    }

    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H        = geometry.hidden();
    const int FFN      = geometry.expert_hidden();
    const int hc       = geometry.hc_streams();
    const int hc_dim   = geometry.hc_width();
    const int hc_lr    = geometry.hc_rank();
    const int k_used   = geometry.experts_per_token();
    const int n_exp    = geometry.experts();
    const int n_layers = static_cast<int>(cfg.block_count);
    const int max_T    = kMaxVerifyT;
    const size_t max_pairs = size_t(max_T) * k_used;

    hipSetDevice(rt_.primary().id);
    auto alloc_v = [&](auto*& p, size_t cnt) -> bool {
        return alloc_vram(p, cnt, verify_vram_allocs_, err);
    };

    gdn_state_snap_.assign(n_layers, nullptr);
    gdn_conv_snap_.assign(n_layers, nullptr);
    v_gdn_qkv_.assign(n_layers, nullptr);
    v_gdn_h_.assign(n_layers, nullptr);
    v_gdn_gate_.assign(n_layers, nullptr);
    v_gdn_beta_.assign(n_layers, nullptr);
    v_gdn_exp_.assign(n_layers, nullptr);
    v_qsa_rk_.assign(n_layers, nullptr);
    v_qsa_rv_.assign(n_layers, nullptr);
    v_idx_qk_.assign(n_layers, nullptr);

    for (int l = 0; l < n_layers; ++l) {
        if (!layers_[l].is_qsa) {
            if (!alloc_v(gdn_state_snap_[l], size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size) ||
                !alloc_v(gdn_conv_snap_[l],  size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1)) ||
                !alloc_v(v_gdn_qkv_[l],      size_t(max_T) * gdn_width_) ||
                !alloc_v(v_gdn_h_[l],        size_t(max_T) * gdn_width_) ||
                !alloc_v(v_gdn_gate_[l],     size_t(max_T) * cfg.ssm_time_step_rank) ||
                !alloc_v(v_gdn_beta_[l],     size_t(max_T) * cfg.ssm_time_step_rank) ||
                !alloc_v(v_gdn_exp_[l], size_t(max_T) * 3 * cfg.ssm_inner_size)) {
                free_verify_scratch();
                return false;
            }
        } else {
            // Raw per-layer K/V for the tree commit's re-append: vb_kraw_/vb_vraw_
            // are layer-shared, so persisting per layer is required.
            if (!alloc_v(v_qsa_rk_[l], size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
                !alloc_v(v_qsa_rv_[l], size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
                (layers_[l].has_indexer &&
                 !alloc_v(v_idx_qk_[l], size_t(max_T) * (cfg.indexer_head_count + 1) * cfg.indexer_key_length))) {
                free_verify_scratch();
                return false;
            }
        }
    }

    if (!alloc_v(ple_hist_snap_, size_t(hc_dim) * 9) ||
        !alloc_v(v_ple_norm_,    size_t(max_T) * hc_dim) ||
        !alloc_v(v_R_out_,       size_t(max_T) * hc_dim) ||
        !alloc_v(v_dflash_cap_,  size_t(max_T) * size_t(spec_tap_width(H))) ||
        !alloc_v(mtp_R_chain_,   size_t(hc_dim)) ||
        !alloc_v(v_logits_,      size_t(max_T) * tok_.vocab_size()) ||
        !alloc_v(vb_toks_,       max_T) ||
        !alloc_v(vb_R_,          size_t(max_T) * hc_dim) ||
        !alloc_v(vb_xn_,         size_t(max_T) * hc_dim) ||
        !alloc_v(vb_lo_,         size_t(max_T) * hc_lr) ||
        !alloc_v(vb_gate_hc_,    size_t(max_T) * hc_dim) ||
        !alloc_v(vb_mixed_,      size_t(max_T) * H) ||
        !alloc_v(vb_bout_,       size_t(max_T) * H) ||
        !alloc_v(vb_inj_,        size_t(max_T) * hc) ||
        !alloc_v(vb_qkv_,        size_t(max_T) * gdn_width_) ||
        !alloc_v(vb_h_,          size_t(max_T) * gdn_width_) ||
        !alloc_v(vb_z_,          size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_v(vb_y_,          size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_v(vb_alpha_,      size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_beta_,       size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_ggate_,      size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_qfull_,      size_t(max_T) * cfg.head_count * 2 * cfg.key_length) ||
        !alloc_v(vb_qfp16_,      size_t(max_T) * cfg.head_count * cfg.key_length) ||
        !alloc_v(vb_kraw_,       size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
        !alloc_v(vb_vraw_,       size_t(max_T) * cfg.head_count_kv * cfg.value_length) ||
        !alloc_v(vb_attn_,       size_t(max_T) * cfg.head_count * cfg.value_length) ||
        !alloc_v(vb_qsa_part_o_, size_t(max_T) * kernels::kVerifyQsaSplits * cfg.head_count * cfg.value_length) ||
        !alloc_v(vb_qsa_part_m_, size_t(max_T) * kernels::kVerifyQsaSplits * cfg.head_count) ||
        !alloc_v(vb_qsa_part_l_, size_t(max_T) * kernels::kVerifyQsaSplits * cfg.head_count) ||
        !alloc_v(vb_xfp16_,      size_t(max_T) * H) ||
        !alloc_v(vb_xq8_1_,      size_t(max_T) * (H / 32)) ||
        !alloc_v(vb_ple_emb_,    size_t(max_T) * H) ||
        !alloc_v(vb_ple_key_,    size_t(max_T) * hc_dim) ||
        !alloc_v(vb_ple_qry_,    size_t(max_T) * hc_dim) ||
        !alloc_v(vb_ple_val_,    size_t(max_T) * H) ||
        !alloc_v(vb_ple_g_,      size_t(max_T) * hc) ||
        !alloc_v(vb_ple_gated_,  size_t(max_T) * hc_dim) ||
        !alloc_v(vb_ple_norm_,   size_t(max_T) * hc_dim) ||
        !alloc_v(vb_rlogits_,    size_t(max_T) * n_exp) ||
        !alloc_v(vb_sh_g_,       size_t(max_T) * FFN) ||
        !alloc_v(vb_sh_u_,       size_t(max_T) * FFN) ||
        !alloc_v(vb_sh_out_,     size_t(max_T) * H) ||
        !alloc_v(vb_hot_inter_,  max_pairs * FFN) ||
        !alloc_v(vb_hot_out_,    size_t(max_T) * H) ||
        !alloc_v(vb_hot_meta_,   1) ||
        !alloc_v(vb_gdn_ctr_,    size_t(cfg.ssm_time_step_rank)) ||
        !alloc_v(vb_router_ctr_, 1)) {
        free_verify_scratch();
        return false;
    }

    if (hipMemset(vb_router_ctr_, 0, sizeof(unsigned)) != hipSuccess) {
        err = "hipMemset failed for fused router ticket";
        free_verify_scratch();
        return false;
    }

    if (!exl3_ && use_gguf_decode_order() && std::getenv("UKA_NO_GROUPED_ROUTED_MOE") == nullptr &&
        std::any_of(layers_.begin(), layers_.end(), [&](const auto& lw) {
            return kernels::supports_grouped_routed_moe(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type, H, FFN, k_used, n_exp);
        }) &&
        (!alloc_v(vb_routed_groups_, 1) || !alloc_v(vb_routed_ids_, max_pairs) ||
         !alloc_v(vb_routed_weights_, max_pairs) || !alloc_v(vb_routed_down_, max_pairs * H))) {
        free_verify_scratch();
        return false;
    }

    // Fused GDN verify path (UKA_NO_GDN_VERIFY_FUSE=1 -> unfused A/B fallback)
    gdn_vfuse_ = std::getenv("UKA_NO_GDN_VERIFY_FUSE") == nullptr;

    // Parity State Pool (UKA_NO_PARITY_POOL=1 -> legacy snapshot/restore). The
    // commit stream carries the async partial-accept replay, overlapped with
    // the next draft on the primary stream.
    parity_pool_ = std::getenv("UKA_NO_PARITY_POOL") == nullptr;
    if (parity_pool_ && !gdn_commit_stream_) {
        if (hipStreamCreate(&gdn_commit_stream_) != hipSuccess) {
            gdn_commit_stream_ = nullptr;
            parity_pool_ = false;
        } else {
            hipEventCreateWithFlags(&ev_gdn_commit_, hipEventDisableTiming);
            hipEventCreateWithFlags(&ev_gdn_pre_,    hipEventDisableTiming);
        }
    }

    if (!v_shared_.alloc(4 * 1024 * 1024, err)) { free_verify_scratch(); return false; }
    hipSetDevice(rt_.primary().id);
    hipHostGetDevicePointer(&vs_d0_, v_shared_.host_ptr, 0);
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipHostGetDevicePointer(&vs_d1_, v_shared_.host_ptr, 0);
        hipMalloc(&vc_inter_, max_pairs * FFN * sizeof(float));
        hipMalloc(&vc_out_f32_, size_t(max_T) * H * sizeof(float));
        alloc_fill_memset(vc_inter_, max_pairs * FFN * sizeof(float), "vc_inter");
        alloc_fill_memset(vc_out_f32_, size_t(max_T) * H * sizeof(float), "vc_out");
        alloc_log(vc_inter_, max_pairs * FFN * sizeof(float), "vc_inter");
        alloc_log(vc_out_f32_, size_t(max_T) * H * sizeof(float), "vc_out_f32");
        hipSetDevice(rt_.primary().id);
    }

    uint8_t* psp = static_cast<uint8_t*>(v_shared_.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    vs_x_fp16_    = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    vs_x_q8_1_    = static_cast<BlockQ8_1*>(ptake(size_t(kMaxVerifyT) * (H / 32) * sizeof(BlockQ8_1)));
    vs_cold_fp16_ = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    vs_rids_      = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    vs_rw_        = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    if (device_moe_decode_) {
        const size_t routes = size_t(n_layers) * max_pairs;
        vs_verify_router_ids_ = static_cast<int32_t*>(ptake(routes * sizeof(int32_t)));
        vs_verify_router_weights_ = static_cast<float*>(ptake(routes * sizeof(float)));
    }
    vs_cgate_     = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    vs_cup_       = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    vs_cdown_     = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    vs_coff_      = static_cast<int32_t*>(ptake(size_t(n_exp + 1) * sizeof(int32_t)));
    vs_ctok_      = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    vs_cw_        = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    vs_hot_meta_  = static_cast<VerifyHotMeta*>(ptake(sizeof(VerifyHotMeta)));
    vs_ple_host_  = static_cast<float*>(ptake(size_t(kMaxVerifyT) * H * sizeof(float)));
    vs_preds_     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_pos0_      = static_cast<int32_t*>(ptake(sizeof(int32_t)));
    vs_path_      = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_hs_out_    = static_cast<int32_t*>(ptake(64));
    vs_posids_    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_commit_pos_ = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_parent_    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_anc_path_  = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * kMaxTreeNodes * sizeof(int32_t)));

    verify_ready_ = true;
    build_verify_graphs(graph_T);

    // HybridSpec router-boundary adaptive verify (UKA_HYBRID_SPEC=1; default
    // OFF leaves the verify path bit-identical — no decide kernel launch, no
    // row bound change). EXL3 linear verify only.
    {
        const char* hs_env = std::getenv("UKA_HYBRID_SPEC");
        hybridspec_ = exl3_ && hs_env && hs_env[0] == '1';
    }
    if (hybridspec_) {
        const ExpertSet hot_mask = hot_resident_mask();
        hybridspec_ctl_.set_hot_mask(hot_mask);
        hybridspec_ctl_.reset();
        if (const char* e = std::getenv("UKA_HS_ROUND_MS"))   hybridspec_ctl_.cost.round_fixed_ms = float(std::atof(e));
        if (const char* e = std::getenv("UKA_HS_ROW_MS"))     hybridspec_ctl_.cost.row_fixed_ms   = float(std::atof(e));
        if (const char* e = std::getenv("UKA_HS_TRELLIS_MS")) hybridspec_ctl_.cost.trellis_ms     = float(std::atof(e));
        if (const char* e = std::getenv("UKA_HS_EXPERT_MB"))  hybridspec_ctl_.cost.expert_bytes   = float(std::atof(e)) * 1048576.0f;
        std::fprintf(stderr, "[uka] hybridspec router-prune ON (hot_ids=%d, hot=%.4fms cold=%.4fms row=%.3fms round=%.2fms)\n",
                     hot_mask.popcount(), hybridspec_ctl_.cost.hot_ms(), hybridspec_ctl_.cost.cold_ms(),
                     hybridspec_ctl_.cost.row_fixed_ms, hybridspec_ctl_.cost.round_fixed_ms);
    }
    return true;
}

// parity < 0: legacy in-place GDN updates on slot 0 (UKA_NO_PARITY_POOL).
// parity 0/1: Parity State Pool — reads the committed base pool[parity] and
// writes pool[parity ^ 1] (captured pointers differ per parity variant).
void UkaEngine::record_verify_layer_decode_order(int l, int T, hipStream_t ps, int parity) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const int hc = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int k = geometry.experts_per_token();
    const int h_v = geometry.value_heads();
    auto copy = [ps](auto* dst, const auto* src, size_t count) {
        hipMemcpyAsync(dst, src, count * sizeof(*src), hipMemcpyDeviceToDevice, ps);
    };
    auto mapped = [&](auto* ptr) {
        const size_t off = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(ptr)>(static_cast<uint8_t*>(vs_d0_) + off);
    };

    SessionSlot slot;
    slot.layers.resize(layers_.size());
    slot.ple_history = ple_hist_dev_;
    const size_t state_size = size_t(h_v) * cfg.ssm_state_size * cfg.ssm_state_size;
    const size_t conv_size = size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1);
    if (!lw.is_qsa) {
        auto& state = slot.layers[l];
        state.gdn_state = parity == 0 ? gdn_state_snap_[l] : gdn_state_[l];
        state.gdn_conv = parity == 0 ? gdn_conv_snap_[l] : gdn_conv_state_[l];
        if (parity >= 0) {
            copy(state.gdn_state, parity ? gdn_state_snap_[l] : gdn_state_[l],
                 state_size);
            copy(state.gdn_conv, parity ? gdn_conv_snap_[l] : gdn_conv_state_[l],
                 conv_size);
        }
    }
    const size_t route_base = size_t(l) * kMaxVerifyT * k;
    auto* router_ids = vs_verify_router_ids_ + route_base;
    auto* router_weights = vs_verify_router_weights_ + route_base;
    const bool grouped = vb_routed_groups_ && T > 1 && T <= kernels::RoutedMoeGroups::max_rows &&
        kernels::supports_grouped_routed_moe(
            lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
            H, cfg.expert_ffn_length, k, cfg.expert_count);
    for (int t = 0; t < T; ++t) {
        const size_t off = size_t(t) * H;
        record_layer_pre(l, ps, false, false, &slot, mapped(vs_posids_) + t,
                         vb_R_ + size_t(t) * hc_dim, vb_ple_emb_ + off, nullptr, true);
                if (lw.has_ple) {
            copy(v_ple_norm_ + size_t(t) * hc_dim, d_ple_norm_, hc_dim);
                    }
        if (!lw.is_qsa) {
            copy(v_gdn_qkv_[l] + size_t(t) * gdn_width_, d_qkv_, gdn_width_);
            copy(v_gdn_h_[l] + size_t(t) * gdn_width_, d_h_, gdn_width_);
            copy(v_gdn_gate_[l] + size_t(t) * h_v, d_gdn_gate_, h_v);
            copy(v_gdn_beta_[l] + size_t(t) * h_v, d_beta_, h_v);
                    }
        record_layer_shared(l, ps);
                copy(vb_sh_out_ + off, d_sh_out_, H);
        copy(vb_inj_ + size_t(t) * hc, d_inject_, hc);
        copy(vb_xq8_1_ + off / 32, d_x_q8_1_, H / 32);
        if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
            copy(vb_xfp16_ + off, d_x_fp16_, H);
        }
        if (grouped) {
            copy(vb_routed_ids_ + size_t(t) * k, d_router_ids_, k);
            copy(vb_routed_weights_ + size_t(t) * k, d_router_w_, k);
        } else {
            hipMemcpyAsync(router_ids + size_t(t) * k, d_router_ids_, size_t(k) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, ps);
            hipMemcpyAsync(router_weights + size_t(t) * k, d_router_w_, size_t(k) * sizeof(float),
                           hipMemcpyDeviceToHost, ps);
        }
    }
    auto* hot_out = reinterpret_cast<__half*>(vb_hot_out_);
    if (grouped) {
        hipMemcpyAsync(router_ids, vb_routed_ids_, size_t(T) * k * sizeof(int32_t),
                       hipMemcpyDeviceToHost, ps);
        hipMemcpyAsync(router_weights, vb_routed_weights_, size_t(T) * k * sizeof(float),
                       hipMemcpyDeviceToHost, ps);
        kernels::launch_grouped_routed_moe(
            lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
            lw.hot_gate_vram, lw.hot_up_vram, lw.hot_down_vram,
            lw.exp_gate_stride, lw.exp_up_stride, lw.exp_down_stride,
            vb_routed_ids_, vb_routed_weights_, vb_xq8_1_, vb_xfp16_,
            vb_routed_groups_, vb_hot_inter_, vb_routed_down_, hot_out, T, ps);
    } else {
        dispatch_gguf_device_experts(lw, mapped(router_ids), mapped(router_weights),
            vb_xq8_1_, vb_xfp16_, vb_hot_inter_, hot_out,
            H, cfg.expert_ffn_length, k, ps, T, cfg.expert_count);
    }
    kernels::launch_moe_combine_and_gr_write_batch(
        vb_sh_out_, hot_out, nullptr, nullptr, vb_inj_, vb_R_, T, H, hc, ps);
    if (dflash2_.is_loaded() || (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
        const int tap = dflash2_.tap_slot_for_layer(l);
        if (tap >= 0) {
            kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, tap, spec_tap_count(), ps);
        }
    }
}

void UkaEngine::record_verify_layer_pre(int l, int T, hipStream_t ps, int parity) {
    if (use_gguf_decode_order()) {
        record_verify_layer_decode_order(l, T, ps, parity);
        return;
    }
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw  = layers_[l];
    const int H      = geometry.hidden();
    const int hc     = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr  = geometry.hc_rank();
    const int k_used = geometry.experts_per_token();
    const int n_exp  = geometry.experts();
    const float eps  = cfg.rms_eps;
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };

    if (lw.has_ple) {
        project_dense_rows(lw.ple_key, vb_ple_emb_, vb_ple_key_, T, hc_dim, H, ps);
        project_dense_rows(lw.ple_value, vb_ple_emb_, vb_ple_val_, T, H,      H, ps);
        kernels::launch_ple_postops_batch(
            vb_R_, vb_ple_key_, vb_ple_qry_, vb_ple_val_, vb_ple_g_, vb_ple_gated_, vb_ple_norm_, ple_hist_dev_,
            static_cast<const float*>(lw.ple_norm_key.ptr),
            static_cast<const float*>(lw.ple_norm_query.ptr),
            static_cast<const float*>(lw.ple_norm_conv.ptr),
            static_cast<const float*>(lw.ple_conv1d.ptr),
            T, H, hc, eps, ps);
        hipMemcpyAsync(v_ple_norm_, vb_ple_norm_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    }

    const bool fused_t = (T == 2 || T == 3 || T == 4 || T == 6 || T == 8);
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    if (fused_t && lw.hc_attn_down.type == TensorType::UKA_Q8 && lw.hc_attn_up.type == TensorType::UKA_Q8 &&
        lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8_tN(lw.hc_attn_down.ptr,
                                                      static_cast<const float*>(lw.hc_attn_inject.ptr),
                                                      vb_xn_, vb_lo_, vb_inj_, T, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8_tN(lw.hc_attn_up.ptr, vb_lo_, vb_xn_, vb_mixed_, T, H, hc, hc_lr, ps);
    } else {
        project_dense_rows(lw.hc_attn_down, vb_xn_, vb_lo_,      T, hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        project_dense_rows(lw.hc_attn_up, vb_lo_, vb_gate_hc_, T, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
        project_dense_rows(lw.hc_attn_inject, vb_xn_, vb_inj_,     T, hc,     hc_dim, ps);
    }

    if (lw.is_qsa) {
        const int n_head = static_cast<int>(cfg.head_count);
        const int n_kv   = static_cast<int>(cfg.head_count_kv);
        const int hd     = geometry.attention_head_dim();
        if (fused_t && lw.attn_q.type == TensorType::UKA_Q8 && lw.attn_k.type == TensorType::UKA_Q8 && lw.attn_v.type == TensorType::UKA_Q8) {
            kernels::launch_gemm_uka_q8_triple_tN(lw.attn_q.ptr, vb_qfull_, n_head * 2 * hd,
                                                  lw.attn_k.ptr, vb_kraw_,  n_kv * hd,
                                                  lw.attn_v.ptr, vb_vraw_,  n_kv * hd, vb_mixed_, T, H, ps);
        } else {
            project_dense_rows(lw.attn_k, vb_mixed_, vb_kraw_,  T, n_kv * hd,       H, ps);
            project_dense_rows(lw.attn_v, vb_mixed_, vb_vraw_,  T, n_kv * hd,       H, ps);
            project_dense_rows(lw.attn_q, vb_mixed_, vb_qfull_, T, n_head * 2 * hd, H, ps);
        }
        if (kv_int8_) {
            kernels::launch_qsa_k_norm_rope_append_batch_devpos_q8(vb_kraw_, vb_vraw_, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                   k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                   T, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                   to_d0(vs_pos0_), max_seq_, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                                                         T, n_head, hd, static_cast<int>(cfg.rope_dim), to_d0(vs_pos0_), cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_verify_attn_gated_splitk_devpos_q8(vb_qfp16_, vb_qfull_,
                                                                   k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                   vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_, vb_attn_,
                                                                   T, n_head, n_kv, hd, to_d0(vs_pos0_), max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        } else {
            kernels::launch_qsa_k_norm_rope_append_batch_devpos(vb_kraw_, vb_vraw_, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                k_cache_[l], v_cache_[l], T, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                to_d0(vs_pos0_), max_seq_, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                                                         T, n_head, hd, static_cast<int>(cfg.rope_dim), to_d0(vs_pos0_), cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_verify_attn_gated_splitk_devpos(vb_qfp16_, vb_qfull_, k_cache_[l], v_cache_[l],
                                                                vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_, vb_attn_,
                                                                T, n_head, n_kv, hd, to_d0(vs_pos0_), max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        }
        project_dense_rows(lw.attn_output, vb_attn_, vb_bout_, T, H, n_head * hd, ps);
    } else {
        const int S   = static_cast<int>(cfg.ssm_state_size);
        const int h_k = geometry.key_heads();
        const int h_v = geometry.value_heads();
        const int V   = static_cast<int>(cfg.ssm_inner_size);
        // parity >= 0: verify reads the committed base slot and writes the other
        // pool slot; parity < 0: legacy in-place updates on slot 0.
        const bool pp = parity >= 0;
        const float* st_in  = pp ? (parity ? gdn_state_snap_[l] : gdn_state_[l]) : gdn_state_[l];
        float*       st_out = pp ? (parity ? gdn_state_[l] : gdn_state_snap_[l]) : gdn_state_[l];
        const float* cv_in  = pp ? (parity ? gdn_conv_snap_[l] : gdn_conv_state_[l]) : gdn_conv_state_[l];
        float*       cv_out = pp ? (parity ? gdn_conv_state_[l] : gdn_conv_snap_[l]) : gdn_conv_state_[l];
        if (fused_t && lw.attn_qkv.type == TensorType::UKA_Q8 && lw.attn_gate.type == TensorType::UKA_Q8) {
            kernels::launch_gemm_uka_q8_pair_tN(lw.attn_qkv.ptr, vb_qkv_, gdn_width_,
                                                lw.attn_gate.ptr, vb_z_, V, vb_mixed_, T, H, ps);
        } else {
            project_dense_rows(lw.attn_qkv, vb_mixed_, vb_qkv_,   T, gdn_width_, H, ps);
            project_dense_rows(lw.attn_gate, vb_mixed_, vb_z_,     T, V,     H, ps);
        }
        const int qk = S * h_k;
        if (gdn_vfuse_ && S == 128 && (h_v % h_k) == 0 && vb_gdn_ctr_) {
            // Fused: 2 tiny GEMMs + prep (conv+silu+L2+ab+snapshots) + step_norm
            // replace 6 kernels + 4 D2D snapshot copies with 3 launches.
            project_dense_rows(lw.ssm_alpha, vb_mixed_, vb_alpha_, T, h_v, H, ps);
            project_dense_rows(lw.ssm_beta, vb_mixed_, vb_beta_,  T, h_v, H, ps);
            kernels::launch_gdn_verify_prep(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                            v_gdn_qkv_[l], v_gdn_h_[l], nullptr,
                                            vb_alpha_, vb_beta_, nullptr, nullptr, nullptr, 0,
                                            static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                            static_cast<const float*>(lw.ssm_a.ptr),
                                            v_gdn_gate_[l], v_gdn_beta_[l], vb_gdn_ctr_,
                                            T, gdn_width_, h_k, h_v, eps, false, ps);
            kernels::launch_gdn_verify_step_norm(st_in, st_out,
                                                 v_gdn_h_[l], v_gdn_h_[l] + qk, v_gdn_h_[l] + 2 * qk,
                                                 gdn_width_, h_k,
                                                 v_gdn_gate_[l], v_gdn_beta_[l], vb_z_,
                                                 static_cast<const float*>(lw.ssm_norm.ptr), vb_y_,
                                                 vb_gdn_ctr_, T, h_v, S, eps, ps);
        } else {
            hipMemcpyAsync(v_gdn_qkv_[l], vb_qkv_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps);
            kernels::launch_gdn_chunk_conv_silu_l2(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                   vb_h_, T, gdn_width_, h_k, S, eps, ps);
            hipMemcpyAsync(v_gdn_h_[l], vb_h_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps);
            project_dense_rows(lw.ssm_alpha, vb_mixed_, vb_alpha_, T, h_v,   H, ps);
            project_dense_rows(lw.ssm_beta, vb_mixed_, vb_beta_,  T, h_v,   H, ps);
            kernels::launch_gdn_chunk_alpha_beta_gate(vb_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                      static_cast<const float*>(lw.ssm_a.ptr), vb_beta_, vb_ggate_, T, h_v, ps);
            hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            kernels::launch_gdn_chunk_step_out_norm(st_in, st_out, vb_h_, vb_ggate_, vb_beta_, vb_z_,
                                                    static_cast<const float*>(lw.ssm_norm.ptr), vb_y_,
                                                    T, gdn_width_, h_k, h_v, S, eps, ps);
        }
        project_dense_rows(lw.ssm_out, vb_y_, vb_bout_,      T, H,     V, ps);
    }
    kernels::launch_gr_write_batch(vb_R_, vb_bout_, vb_inj_, T, H, hc, ps);

    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    if (fused_t && lw.hc_ffn_down.type == TensorType::UKA_Q8 && lw.hc_ffn_up.type == TensorType::UKA_Q8 &&
        lw.hc_ffn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8_tN(lw.hc_ffn_down.ptr,
                                                      static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                                      vb_xn_, vb_lo_, vb_inj_, T, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8_tN(lw.hc_ffn_up.ptr, vb_lo_, vb_xn_, vb_mixed_, T, H, hc, hc_lr, ps);
    } else {
        project_dense_rows(lw.hc_ffn_down, vb_xn_, vb_lo_,      T, hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        project_dense_rows(lw.hc_ffn_up, vb_lo_, vb_gate_hc_, T, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
        project_dense_rows(lw.hc_ffn_inject, vb_xn_, vb_inj_, T, hc, hc_dim, ps);
    }

    project_dense_rows(lw.ffn_gate_inp, vb_mixed_, vb_rlogits_, T, n_exp, H, ps);
    kernels::launch_router_top10_batch(vb_rlogits_, to_d0(vs_rids_), to_d0(vs_rw_), T, n_exp, k_used, ps);
    kernels::launch_quantize_q8_1(vb_mixed_, vb_xq8_1_, T * H, ps);
    hipMemcpyAsync(vs_x_q8_1_, vb_xq8_1_, size_t(T) * (H / 32) * sizeof(BlockQ8_1), hipMemcpyDeviceToHost, ps);
    if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
        kernels::launch_f32_to_fp16_batch(vb_mixed_, vb_xfp16_, T * H, ps);
        hipMemcpyAsync(vs_x_fp16_, vb_xfp16_, size_t(T) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
    }
}

void UkaEngine::build_verify_graphs(int T) {
    // EXL3 verify uses direct kernel launches (the dual-GPU MoE exchange needs
    // host gathers + stream syncs that cannot be captured into HIP Graphs).
    if (exl3_ || T <= 0 || T > kMaxVerifyT || std::getenv("UKA_NO_GRAPH") != nullptr) return;
    auto& gs = v_graphs_[T];
    if (gs.ready) return;
    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    const int n_layers = static_cast<int>(layers_.size());
    // With the Parity State Pool on, each step alternates the base/scratch pool
    // slots, so capture both pointer variants; otherwise a single in-place
    // variant indexed by parity 0.
    const int n_par = parity_pool_ ? 2 : 1;
    const bool decode_order = use_gguf_decode_order();
    const int pre_graph_count = decode_order ? 1 : n_layers;
    for (int p = 0; p < n_par; ++p) {
        gs.pre[p].assign(pre_graph_count, nullptr);
        if (!decode_order) gs.sh[p].assign(n_layers, nullptr);
    }
    auto fail_cleanup = [&]() {
        for (int p = 0; p < 2; ++p) {
            for (auto g : gs.pre[p]) if (g) hipGraphExecDestroy(g);
            gs.pre[p].clear();
            for (auto g : gs.sh[p]) if (g) hipGraphExecDestroy(g);
            gs.sh[p].clear();
        }
        if (gs.lm) { hipGraphExecDestroy(gs.lm); gs.lm = nullptr; }
        gs.ready = false;
    };
    for (int p = 0; p < n_par; ++p) {
        const int cap_par = parity_pool_ ? p : -1;
        for (int l = 0; l < pre_graph_count; ++l) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { fail_cleanup(); return; }
            if (decode_order) {
                for (int layer = 0; layer < n_layers; ++layer) {
                    record_verify_layer_decode_order(layer, T, ps, cap_par);
                }
            } else {
                record_verify_layer_pre(l, T, ps, cap_par);
            }
            if (hipStreamEndCapture(ps, &g) != hipSuccess || !g) { fail_cleanup(); return; }
            if (hipGraphInstantiate(&gs.pre[p][l], g, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(g); fail_cleanup(); return;
            }
            upload_graph_exec(gs.pre[p][l], ps);
            hipGraphDestroy(g);

            if (decode_order) continue;
            hipGraph_t sg = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { fail_cleanup(); return; }
            record_verify_layer_shared(l, T, ps);
            if (hipStreamEndCapture(ps, &sg) != hipSuccess || !sg) { fail_cleanup(); return; }
            if (hipGraphInstantiate(&gs.sh[p][l], sg, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(sg); fail_cleanup(); return;
            }
            upload_graph_exec(gs.sh[p][l], ps);
            hipGraphDestroy(sg);
        }
    }
    hipGraph_t lg = nullptr;
    if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { fail_cleanup(); return; }
    record_verify_lm(T, ps);
    if (hipStreamEndCapture(ps, &lg) != hipSuccess || !lg) { fail_cleanup(); return; }
    if (hipGraphInstantiate(&gs.lm, lg, nullptr, nullptr, 0) != hipSuccess) {
        hipGraphDestroy(lg); fail_cleanup(); return;
    }
    upload_graph_exec(gs.lm, ps);
    hipGraphDestroy(lg);
    gs.lm_fused = verify_lm_record_fused_;
    gs.ready = true;
}

bool UkaEngine::verify_tokens_batch(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds, std::string& err) {
    const int T = static_cast<int>(toks.size());
    if (T <= 0 || T > kMaxVerifyT || !verify_ready_) {
        err = "Invalid verify batch size";
        return false;
    }
    if (exl3_) return verify_tokens_batch_exl3(toks, out_preds, err);

    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H        = geometry.hidden();
    const int FFN      = geometry.expert_hidden();
    const int hc       = geometry.hc_streams();
    const int hc_dim   = geometry.hc_width();
    const int k_used   = geometry.experts_per_token();
    const int n_exp    = geometry.experts();
    const int n_layers = static_cast<int>(cfg.block_count);
    const bool decode_order = use_gguf_decode_order();
    const bool use_vg = v_graphs_[T].ready &&
        (v_graphs_[T].sh[0].empty() == decode_order);
    const int vpar     = parity_pool_ ? gdn_parity_ : 0;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    // Order behind any in-flight async partial-accept replay: it reads the slot
    // this verify now writes (new scratch = old base) and produces the new base.
    gdn_commit_wait(ps);

    // Batched verification writes KV without maintaining pooled index keys.
    decode_index_valid_ = false;
    *vs_pos0_ = cur_pos_;
    if (decode_order) {
        for (int t = 0; t < T; ++t) vs_posids_[t] = cur_pos_ + t;
    }

    // Snapshot GDN + PLE recurrent states before mutating (D2D at 640 GB/s = ~0.18 ms!)
    // With the Parity State Pool on, verify reads the immutable base slot and
    // writes the other slot — no per-step GDN snapshots at all (108 MiB saved).
    if (!parity_pool_) {
        for (int l = 0; l < n_layers; ++l) {
            if (!layers_[l].is_qsa) {
                hipMemcpyAsync(gdn_state_snap_[l], gdn_state_[l],
                               size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(gdn_conv_snap_[l], gdn_conv_state_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
            }
        }
    }
    hipMemcpyAsync(ple_hist_snap_, ple_hist_dev_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, ps);

    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    if (!compute_ple_batch(std::span(toks).first(T), vs_ple_host_, err)) return false;
    hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
    hipMemcpyAsync(vb_toks_, toks.data(), size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
    if (w_token_embd_.type == TensorType::Q5_K) {
        kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, vb_toks_, vb_R_, T, H, hc, ps);
    } else {
        kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, vb_toks_, vb_R_, T, H, hc, ps);
    }

    // Zero-alloc O(T * k_used) flat linked-list bucketer (no heap allocs, no 512-loop clear!)
    int32_t b_head[512];
    int32_t b_active[160];
    int32_t b_next[160];
    int32_t b_tok[160];
    float   b_wt[160];
    std::memset(b_head, -1, sizeof(b_head));

    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        if (const auto status = hipEventRecord(ev, st); status != hipSuccess) return status;
        hipError_t status;
        while ((status = hipEventQuery(ev)) == hipErrorNotReady) _mm_pause();
        return status;
    };

    auto capture_tap = [&](int l) {
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, dslot, spec_tap_count(), ps);
            }
        }
    };
    if (decode_order && use_vg &&
        !exl3_status(hipGraphLaunch(v_graphs_[T].pre[vpar][0], ps), err)) return false;
    for (int l = 0; l < n_layers && !(decode_order && use_vg); ++l) {
        if (decode_order) {
            record_verify_layer_decode_order(l, T, ps, parity_pool_ ? gdn_parity_ : -1);
            continue;
        }
        const auto& lw = layers_[l];
        if (use_vg) {
            hipGraphLaunch(v_graphs_[T].pre[vpar][l], ps);
        } else {
            record_verify_layer_pre(l, T, ps, parity_pool_ ? gdn_parity_ : -1);
        }
        if (!exl3_status(spin_wait(ps, ev_primary_), err)) return false;

        int n_act = 0;
        int n_p = 0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < k_used; ++j) {
                const int eid = vs_rids_[t * k_used + j];
                const float w = vs_rw_[t * k_used + j];
                if (eid >= 0 && eid < n_exp) {
                    ++expert_counts_[size_t(l) * n_exp + eid];
                    if (b_head[eid] < 0) b_active[n_act++] = eid;
                    b_tok[n_p]  = t;
                    b_wt[n_p]   = w;
                    b_next[n_p] = b_head[eid];
                    b_head[eid] = n_p++;
                }
            }
        }

        int n_hot_g = 0, hot_p = 0, n_cold_g = 0, cold_p = 0;
        vs_hot_meta_->hoff[0] = 0;
        vs_coff_[0] = 0;
        for (int ai = 0; ai < n_act; ++ai) {
            const int eid = b_active[ai];
            const int slot = lw.hot_slot[eid];
            if (slot >= 0) {
                vs_hot_meta_->hgate[n_hot_g] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                vs_hot_meta_->hup[n_hot_g]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                vs_hot_meta_->hdown[n_hot_g] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                for (int idx = b_head[eid]; idx >= 0; idx = b_next[idx]) {
                    vs_hot_meta_->htok[hot_p] = b_tok[idx];
                    vs_hot_meta_->hw[hot_p]   = b_wt[idx];
                    ++hot_p;
                }
                vs_hot_meta_->hoff[++n_hot_g] = hot_p;
            } else {
                vs_cgate_[n_cold_g] = static_cast<const uint8_t*>(lw.cold_gate_base) + size_t(eid) * lw.exp_gate_stride;
                vs_cup_[n_cold_g]   = static_cast<const uint8_t*>(lw.cold_up_base)   + size_t(eid) * lw.exp_up_stride;
                vs_cdown_[n_cold_g] = static_cast<const uint8_t*>(lw.cold_down_base) + size_t(eid) * lw.exp_down_stride;
                for (int idx = b_head[eid]; idx >= 0; idx = b_next[idx]) {
                    vs_ctok_[cold_p] = b_tok[idx];
                    vs_cw_[cold_p]   = b_wt[idx];
                    ++cold_p;
                }
                vs_coff_[++n_cold_g] = cold_p;
            }
            b_head[eid] = -1; // O(n_act) reset!
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "verify,%d,%d,%d,%d,%d,%d,%d,", cur_pos_, T, l, hot_p, cold_p, n_hot_g, n_cold_g);
            for (int ai = 0; ai < n_act; ++ai) {
                std::fprintf(expert_trace_fp_, "%s%d", (ai ? ";" : ""), b_active[ai]);
            }
            std::fputc('\n', expert_trace_fp_);
        }

        if (n_cold_g > 0 && rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            hipMemsetAsync(vc_out_f32_, 0, size_t(T) * H * sizeof(float), hs);
            kernels::launch_grouped_moe_experts_t4_q8_1(
                lw.exp_gate_type, to_d1(vs_cgate_),
                lw.exp_up_type,   to_d1(vs_cup_),
                lw.exp_down_type, to_d1(vs_cdown_),
                to_d1(vs_coff_), to_d1(vs_ctok_), to_d1(vs_cw_),
                to_d1(vs_x_q8_1_), to_d1(vs_x_fp16_), vc_inter_, vc_out_f32_,
                n_cold_g, H, FFN, hs);
            int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
            __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(T) * H);
            kernels::launch_f32_to_q8_32_batch(vc_out_f32_, to_d1(vs_cold_q8), to_d1(vs_cold_sc), T * H, hs);
            const uint32_t sync_seq = ++helper_sync_seq_;
            hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), sync_seq, 0);
            hipSetDevice(rt_.primary().id);
        }

        if (use_vg) {
            hipGraphLaunch(v_graphs_[T].sh[vpar][l], ps);
        } else {
            record_verify_layer_shared(l, T, ps);
        }

        if (n_hot_g > 0) {
            hipMemcpyAsync(vb_hot_meta_, vs_hot_meta_, sizeof(VerifyHotMeta), hipMemcpyHostToDevice, ps);
            hipMemsetAsync(vb_hot_out_, 0, size_t(T) * H * sizeof(float), ps);
            kernels::launch_grouped_moe_experts_t4_q8_1(
                lw.exp_gate_type, vb_hot_meta_->hgate,
                lw.exp_up_type,   vb_hot_meta_->hup,
                lw.exp_down_type, vb_hot_meta_->hdown,
                vb_hot_meta_->hoff, vb_hot_meta_->htok, vb_hot_meta_->hw,
                vb_xq8_1_, vb_xfp16_, vb_hot_inter_, vb_hot_out_,
                n_hot_g, H, FFN, ps);
            kernels::launch_add_fp32_to_fp32(vb_sh_out_, vb_hot_out_, T * H, ps);
        }

        if (n_cold_g > 0 && rt_.has_helper()) {
            hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte);
            int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
            __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(T) * H);
            kernels::launch_q8_32_add_to_fp32(vb_sh_out_, to_d0(vs_cold_q8), to_d0(vs_cold_sc), T * H, ps);
        }
        kernels::launch_gr_write_batch(vb_R_, vb_sh_out_, vb_inj_, T, H, hc, ps);
        capture_tap(l);
    }

    // The fused lm epilogue consumes d_tok_hist_ inside the (possibly graphed)
    // lm pass — flush staged window updates before it, not after.
    if (use_vg ? v_graphs_[T].lm_fused : lmhead_verify_fused()) hist_flush(ps);
    if (use_vg) {
        hipGraphLaunch(v_graphs_[T].lm, ps);
    } else {
        record_verify_lm(T, ps);
    }
    last_verify_fused_ = use_vg ? v_graphs_[T].lm_fused : verify_lm_record_fused_;
    if (!exl3_status(spin_wait(ps, ev_primary_), err)) return false;

    if (decode_order) {
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = size_t(l) * kMaxVerifyT * k_used;
            for (int i = 0; i < T * k_used; ++i) {
                const int eid = vs_verify_router_ids_[base + i];
                const float weight = vs_verify_router_weights_[base + i];
                if (static_cast<unsigned>(eid) >= cfg.expert_count || !std::isfinite(weight)) {
                    err = "Invalid verify router output at layer " + std::to_string(l);
                    return false;
                }
                ++expert_counts_[size_t(l) * n_exp + eid];
            }
        }
    }

    out_preds.resize(T);
    for (int t = 0; t < T; ++t) out_preds[t] = vs_preds_[t];
    cur_pos_ += T;
    return true;
}

// ============================================================================
// EXL3 Speculative Verify (Trellis WMMA projections + dual-GPU MoE exchange)
// Mirrors verify_tokens_batch semantics exactly: identical greedy argmax,
// identical GDN/PLE snapshot & replay state, identical KV writes, identical
// DFlash2 hidden-state taps. No HIP Graphs (host gathers + stream syncs).
// ============================================================================
// Debug-only: per-layer |R| checksums to bisect tree-vs-linear verify drift.
bool UkaEngine::verify_tokens_batch_exl3(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds, std::string& err) {
    // T may shrink below toks.size() at the layer-0 router boundary when
    // HybridSpec prunes tail candidates; every per-row structure below is
    // indexed by row, so only the kept prefix is processed.
    int T = static_cast<int>(toks.size());
    if (expert_aware_)
        for (int t = 0; t < T && t < kMaxVerifyT; ++t) ea_node_sets_[t].clear();
    if (hybridspec_)
        for (int t = 0; t < T && t < kMaxVerifyT; ++t) hs_row_sets_[t].clear();
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H        = geometry.hidden();
    const int FFN      = geometry.expert_hidden();
    const int hc       = geometry.hc_streams();
    const int hc_dim   = geometry.hc_width();
    const int hc_lr    = geometry.hc_rank();
    const int k_used   = geometry.experts_per_token();
    const int n_exp    = geometry.experts();
    const int n_layers = static_cast<int>(cfg.block_count);
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = geometry.key_heads();
    const int h_v      = geometry.value_heads();
    const int V        = static_cast<int>(cfg.ssm_inner_size);
    const int qk       = Sd * h_k;
    const int Cexp     = 3 * V;
    const float eps    = cfg.rms_eps;
    const size_t max_pairs = size_t(kMaxVerifyT) * k_used;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    // Order behind any in-flight async partial-accept replay (see
    // verify_tokens_batch).
    gdn_commit_wait(ps);

    // Reuse the prefill scratch (sized for T<=512 chunks) for fp16 GEMM inputs,
    // expanded GDN rows, and the pinned dual-GPU MoE exchange buffer.
    if (!ensure_prefill_scratch(512, err)) return false;
    PfScratch& S = pf_scr_;
    __half *e_x = S.exl3_x, *e_xr = S.exl3_xr, *e_hh = S.exl3_hh;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;

    uint8_t* psp = static_cast<uint8_t*>(pf_shared.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d0) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d1) + off);
    };
    auto v_to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto v_to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    __half*     sh_x_fp16   = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    Exl3Expert* sh_hot_e    = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    Exl3Expert* sh_cold_e   = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    float*      sh_hot_w    = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    float*      sh_cold_w   = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    // Expert-Union Grouped MoE metadata: group offsets, per-pair token/group,
    // per-group K-split counts and per-token pair maps (router order).
    int32_t*    sh_ghot_off    = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_gcold_off   = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_ghot_tok    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tok   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_grp    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_grp   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sgu    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sdn    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sgu   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sdn   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_tpair  = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tpair = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*      sh_cold_out = static_cast<float*>(ptake(size_t(kMaxVerifyT) * H * sizeof(float)));
    int32_t*    sh_pos      = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    int32_t*    sh_flags    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    int32_t*    sh_toks     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    __half*     hot16       = e_hh;
    __half*     cold16      = e_hh + size_t(kMaxVerifyT) * H;

    auto exl3_mm = [&](const DeviceTensor& w, const __half* x, float* y, int m) {
        return project_exl3_verify(w, x, y, e_xr, m, ps, err);
    };
    // Dense weights: launch_gemv_batch reads W once for all T rows with the
    // same per-row accumulation order as launch_gemv (bit-identical output).
    auto dense_mm = [&](const DeviceTensor& w, const float* x, float* y, int N, int K) {
        project_dense_rows_decode_parity(w, x, y, T, N, K, ps);
    };
    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        hipEventRecord(ev, st);
        while (hipEventQuery(ev) == hipErrorNotReady) _mm_pause();
    };

    // Batched verification writes KV without maintaining pooled index keys.
    decode_index_valid_ = false;
    *vs_pos0_ = cur_pos_;
    for (int t = 0; t < T; ++t) sh_pos[t] = cur_pos_ + t;

    // Snapshot GDN + PLE recurrent states before mutating. With the Parity
    // State Pool on, the base slot stays immutable — no GDN snapshots needed.
    if (!parity_pool_) {
        for (int l = 0; l < n_layers; ++l) {
            if (!layers_[l].is_qsa) {
                hipMemcpyAsync(gdn_state_snap_[l], gdn_state_[l],
                               size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(gdn_conv_snap_[l], gdn_conv_state_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
            }
        }
    }
    hipMemcpyAsync(ple_hist_snap_, ple_hist_dev_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, ps);

    if (!compute_ple_batch(std::span(toks).first(T), vs_ple_host_, err)) return false;
    hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
    for (int t = 0; t < T; ++t) sh_toks[t] = toks[t];
    launch_exl3_embed_batch_hc(static_cast<const uint16_t*>(w_token_embd_.ptr),
                               to_d0(sh_toks), vb_R_, T, H, hc, ps);

    // Counts that produce the same gate/up and down split counts can
    // share weights without changing either projection's reduction order.
    const bool moe_grouped = !std::getenv("UKA_EXL3_MOE_PERTOKEN");
    std::vector<int32_t> b_head_vec(size_t(n_exp) * 32, -1);
    int32_t* b_head = b_head_vec.data();
    std::vector<int32_t> b_active(max_pairs), b_next(max_pairs),
        b_tok(max_pairs), b_jdx(max_pairs);
    // Mirrors pick_splits() in exl3_ops.hip (incl. env overrides) so grouped
    // grids/split buffers match the per-token launches exactly.
    auto moe_pick = [](int blocks, int cols, int target, const char* env) {
        int splits = 1;
        if (blocks < target && cols >= 256) {
            splits = (target + blocks - 1) / blocks;
            const int bound = cols / 256;
            if (splits > bound) splits = bound;
            if (splits > 32) splits = 32;
        }
        if (const char* e = std::getenv(env)) splits = std::atoi(e) < 1 ? 1 : std::atoi(e);
        return splits;
    };
    auto moe_splits_gu = [&](int cnt) {
        return moe_pick((FFN / 128) * cnt * 2, 4096, 640, "UKA_PREP_SPLITS");
    };
    auto moe_splits_dn = [&](int cnt) {
        return moe_pick((H / 128) * cnt, 4096, 160, "UKA_DOWN_SPLITS");
    };

    int split_class[16]{}, gu_splits[16]{}, down_splits[16]{};
    for (int c = 1; c <= k_used; ++c) {
        gu_splits[c] = moe_splits_gu(c);
        down_splits[c] = moe_splits_dn(c);
        int rep = 1;
        while (gu_splits[rep] != gu_splits[c] || down_splits[rep] != down_splits[c]) ++rep;
        split_class[c] = rep;
    }

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];

        // PLE + GDN + QSA use the same per-token kernels as decode — the batched
        // chunked kernels accumulate differently and the residual logits error
        // (~0.1 abs) flips argmax on near-ties. Row-local ops stay batched.
        if (lw.has_ple) {
            dense_mm(lw.ple_key,   vb_ple_emb_, vb_ple_key_, hc_dim, H);
            dense_mm(lw.ple_value, vb_ple_emb_, vb_ple_val_, H,      H);
            kernels::launch_rms_norm_grouped(vb_ple_key_, static_cast<const float*>(lw.ple_norm_key.ptr),
                                             vb_ple_key_, H, T * hc, hc, eps, ps);
            for (int t = 0; t < T; ++t) {
                kernels::launch_ple_token_step(vb_R_ + size_t(t) * hc_dim, vb_ple_key_ + size_t(t) * hc_dim,
                                               vb_ple_val_ + size_t(t) * H,
                                               static_cast<const float*>(lw.ple_norm_query.ptr),
                                               static_cast<const float*>(lw.ple_norm_conv.ptr),
                                               static_cast<const float*>(lw.ple_conv1d.ptr),
                                               ple_hist_dev_, vb_ple_gated_ + size_t(t) * hc_dim,
                                               vb_ple_norm_ + size_t(t) * hc_dim,
                                               1, H, hc, eps, ps);
            }
            hipMemcpyAsync(v_ple_norm_, vb_ple_norm_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
        }

        // Half 1: HC read -> GDN or QSA -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
        dense_mm(lw.hc_attn_down,   vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        dense_mm(lw.hc_attn_up,     vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
        dense_mm(lw.hc_attn_inject, vb_xn_, vb_inj_,     hc,     hc_dim);
        kernels::launch_f32_to_fp16_batch(vb_mixed_, e_x, T * H, ps);
        if (lw.is_qsa) {
            const int n_head = static_cast<int>(cfg.head_count);
            const int n_kv   = static_cast<int>(cfg.head_count_kv);
            const int hd     = geometry.attention_head_dim();
            const int32_t* dpos = to_d0(sh_pos);
            if (!exl3_mm(lw.attn_k, e_x, vb_kraw_, T) || !exl3_mm(lw.attn_v, e_x, vb_vraw_, T)) return false;
            if (!exl3_mm(lw.attn_q, e_x, vb_qfull_, T)) return false;
            // Sequential per-token KV append + attention, exactly like decode.
            for (int t = 0; t < T; ++t) {
                const size_t o_kv = size_t(t) * n_kv * hd;
                const size_t o_q  = size_t(t) * n_head * 2 * hd;
                const size_t o_p  = size_t(t) * kernels::kQsaDecodeSplits;
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_q8(vb_kraw_ + o_kv, vb_vraw_ + o_kv, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                              k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                              n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                              dpos + t, max_seq_, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_q_norm_rope(vb_qfull_ + o_q, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_ + size_t(t) * n_head * hd,
                                                    n_head, hd, static_cast<int>(cfg.rope_dim), dpos + t, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_decode_attn_gated_q8(vb_qfp16_ + size_t(t) * n_head * hd, vb_qfull_ + o_q,
                                                               k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                               vb_qsa_part_o_ + o_p * n_head * hd, vb_qsa_part_m_ + o_p * n_head, vb_qsa_part_l_ + o_p * n_head,
                                                               vb_attn_ + size_t(t) * n_head * hd,
                                                               n_head, n_kv, hd, dpos + t, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                } else {
                    kernels::launch_qsa_k_norm_rope_append(vb_kraw_ + o_kv, vb_vraw_ + o_kv, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                           k_cache_[l], v_cache_[l], n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                           dpos + t, max_seq_, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_q_norm_rope(vb_qfull_ + o_q, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_ + size_t(t) * n_head * hd,
                                                    n_head, hd, static_cast<int>(cfg.rope_dim), dpos + t, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_decode_attn_gated(vb_qfp16_ + size_t(t) * n_head * hd, vb_qfull_ + o_q,
                                                          k_cache_[l], v_cache_[l],
                                                          vb_qsa_part_o_ + o_p * n_head * hd, vb_qsa_part_m_ + o_p * n_head, vb_qsa_part_l_ + o_p * n_head,
                                                          vb_attn_ + size_t(t) * n_head * hd,
                                                          n_head, n_kv, hd, dpos + t, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                }
            }
            kernels::launch_f32_to_fp16_batch(vb_attn_, e_x, T * n_head * hd, ps);
            if (!exl3_mm(lw.attn_output, e_x, vb_bout_, T)) return false;
        } else {
            if (!exl3_mm(lw.attn_qkv, e_x, vb_qkv_, T)) return false;
            if (!exl3_mm(lw.attn_gate, e_x, vb_z_, T)) return false;
            const float* st_in  = parity_pool_ ? gdn_state_base(l) : gdn_state_[l];
            float*       st_out = parity_pool_ ? gdn_state_stag(l) : gdn_state_[l];
            const float* cv_in  = parity_pool_ ? gdn_conv_base(l)  : gdn_conv_state_[l];
            float*       cv_out = parity_pool_ ? gdn_conv_stag(l)  : gdn_conv_state_[l];
            if (gdn_vfuse_ && Sd == 128 && (h_v % h_k) == 0 && vb_gdn_ctr_) {
                // Fused: prep (conv+silu+L2 + expanded-layout writes + qkv save +
                // fused F32 alpha/beta GEMV) + step_norm replace the per-token
                // conv/step loops, expand_qk + memcpy2d, and all snapshot copies.
                kernels::launch_gdn_verify_prep(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                v_gdn_qkv_[l], nullptr, v_gdn_exp_[l],
                                                nullptr, nullptr,
                                                static_cast<const float*>(lw.ssm_alpha.ptr),
                                                static_cast<const float*>(lw.ssm_beta.ptr),
                                                vb_mixed_, H,
                                                static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                static_cast<const float*>(lw.ssm_a.ptr),
                                                v_gdn_gate_[l], v_gdn_beta_[l], vb_gdn_ctr_,
                                                T, gdn_width_, h_k, h_v, eps, true, ps);
                kernels::launch_gdn_verify_step_norm(st_in, st_out,
                                                     v_gdn_exp_[l], v_gdn_exp_[l] + V, v_gdn_exp_[l] + 2 * V,
                                                     size_t(Cexp), h_v,
                                                     v_gdn_gate_[l], v_gdn_beta_[l], vb_z_,
                                                     static_cast<const float*>(lw.ssm_norm.ptr), vb_y_,
                                                     vb_gdn_ctr_, T, h_v, Sd, eps, ps);
            } else {
                hipMemcpyAsync(v_gdn_qkv_[l], vb_qkv_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps);
                kernels::launch_gdn_fused_ab_gate_batch(static_cast<const float*>(lw.ssm_alpha.ptr),
                                                        static_cast<const float*>(lw.ssm_beta.ptr),
                                                        static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                        static_cast<const float*>(lw.ssm_a.ptr),
                                                        vb_mixed_, vb_beta_, vb_ggate_, h_v, H, T, ps);
                // Sequential per-token GDN conv + recurrence, exactly like decode.
                // First token goes base -> scratch; the rest chain in place on scratch.
                for (int t = 0; t < T; ++t) {
                    const size_t o_c = size_t(t) * gdn_width_;
                    kernels::launch_gdn_conv_silu_l2(t ? cv_out : cv_in, cv_out, vb_qkv_ + o_c, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                     vb_h_ + o_c, gdn_width_, h_k, Sd, eps, ps);
                }
                // Expanded [q|k|v] rows saved for exact state replay on rollback.
                launch_exl3_expand_qk_batch(vb_h_, v_gdn_exp_[l], h_k, h_v, Sd, T, gdn_width_, size_t(Cexp), ps);
                hipMemcpy2DAsync(v_gdn_exp_[l] + 2 * V, size_t(Cexp) * sizeof(float), vb_h_ + 2 * qk,
                                 size_t(gdn_width_) * sizeof(float), size_t(V) * sizeof(float), T, hipMemcpyDeviceToDevice, ps);
                for (int t = 0; t < T; ++t) {
                    const size_t o_c = size_t(t) * gdn_width_;
                    kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out,
                                                      v_gdn_exp_[l] + size_t(t) * Cexp,
                                                      v_gdn_exp_[l] + size_t(t) * Cexp + V,
                                                      vb_h_ + o_c + 2 * qk,
                                                      vb_ggate_ + size_t(t) * h_v,
                                                      vb_beta_  + size_t(t) * h_v,
                                                      vb_z_ + size_t(t) * V,
                                                      static_cast<const float*>(lw.ssm_norm.ptr),
                                                      vb_y_ + size_t(t) * V,
                                                      h_v, h_v, Sd, eps, ps);
                }
                hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            }
            kernels::launch_f32_to_fp16_batch(vb_y_, e_x, T * V, ps);
            if (!exl3_mm(lw.ssm_out, e_x, vb_bout_, T)) return false;
        }
        kernels::launch_gr_write_batch(vb_R_, vb_bout_, vb_inj_, T, H, hc, ps);

        // Half 2: HC read -> Router -> grouped dual-GPU MoE -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
        dense_mm(lw.hc_ffn_down, vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        dense_mm(lw.hc_ffn_up,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);

        dense_mm(lw.ffn_gate_inp, vb_mixed_, vb_rlogits_, n_exp, H);
        kernels::launch_router_top10_batch(vb_rlogits_, v_to_d0(vs_rids_), v_to_d0(vs_rw_),
                                           T, n_exp, k_used, ps);
        // HybridSpec: device-side kept-prefix decision straight off the
        // layer-0 router output — rides the ev_primary_ sync, no extra stall.
        if (hybridspec_ && l == 0)
            kernels::launch_hybridspec_decide(v_to_d0(vs_rids_),
                                              hybridspec_ctl_.decide_params(T, k_used),
                                              v_to_d0(vs_hs_out_), ps);
        kernels::launch_f32_to_fp16_batch(vb_mixed_, vb_xfp16_, T * H, ps);
        hipMemcpyAsync(sh_x_fp16, vb_xfp16_, size_t(T) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);

        hipEventRecord(ev_primary_, ps);
        // Inject + Shared Expert (EXL3) run while the host gathers expert rows below
        dense_mm(lw.hc_ffn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        if (!exl3_mm(lw.ffn_gate_shexp, vb_xfp16_, vb_sh_g_, T) || !exl3_mm(lw.ffn_up_shexp, vb_xfp16_, vb_sh_u_, T)) return false;
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, T * FFN, ps);
        kernels::launch_f32_to_fp16_batch(vb_sh_g_, e_x, T * FFN, ps);
        if (!exl3_mm(lw.ffn_down_shexp, e_x, vb_sh_out_, T)) return false;
        kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, T, H, ps);
        hipEventSynchronize(ev_primary_);

        // HybridSpec router-boundary prune (layer 0 only): shrink the active
        // prefix to the device-decided valid_rows. Rows >= T become dropped
        // tail candidates — they behave like never-drafted tokens, so the
        // kept prefix stays a contiguous 0..T-1 closure and the commit replay
        // supersedes their layer-0-only state writes.
        if (hybridspec_ && l == 0) {
            const int vr = vs_hs_out_[0];
            if (vr >= 1 && vr < T) T = vr;
        }

        // Partition each token's Top-10 into Hot (R9700 VRAM) / Cold (8060S UMA)
        // in router order — identical to run_exl3_experts so the fused MoE
        // kernels produce bit-identical expert outputs vs single-token decode.
        int tok_khot[kMaxVerifyT], tok_kcold[kMaxVerifyT];
        int n_hot_t = 0, n_cold_t = 0;
        for (int t = 0; t < T; ++t) {
            int kh = 0, kc = 0;
            for (int j = 0; j < k_used; ++j) {
                const int eid = vs_rids_[t * k_used + j];
                const float w = vs_rw_[t * k_used + j];
                if (eid < 0 || eid >= n_exp) continue;
                ++expert_counts_[size_t(l) * n_exp + eid];
                if (expert_aware_ && t < kMaxVerifyT) ea_node_sets_[t].set(eid);
                if (hybridspec_ && t < kMaxVerifyT)  hs_row_sets_[t].set(eid);
                if (lw.hot_slot[eid] >= 0) {
                    sh_hot_e[t * k_used + kh] = lw.exl3_experts[eid];
                    sh_hot_w[t * k_used + kh] = w;
                    ++kh;
                } else {
                    sh_cold_e[t * k_used + kc] = lw.exl3_experts[eid];
                    sh_cold_w[t * k_used + kc] = w;
                    ++kc;
                }
            }
            tok_khot[t] = kh;
            tok_kcold[t] = kc;
            if (kh) ++n_hot_t;
            if (kc) ++n_cold_t;
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "verify,%d,%d,%d,%d,%d,%d,%d,", cur_pos_, T, l, n_hot_t, n_cold_t, n_hot_t, n_cold_t);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid >= 0 && eid < n_exp)
                        std::fprintf(expert_trace_fp_, "%s%d", (t == 0 && j == 0) ? "" : ";", eid);
                }
            }
            std::fputc('\n', expert_trace_fp_);
        }

        int gh = 0, ph = 0, gc = 0, pc = 0;
        int gh_smax_gu = 0, gh_smax_dn = 0, gc_smax_gu = 0, gc_smax_dn = 0;
        if (moe_grouped) {
            // Bucket every (token, expert) pair by expert, side and split class; each
            // bucket emits <=32-row groups sharing one trellis decode.
            int n_act = 0, n_p = 0;
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid < 0 || eid >= n_exp) continue;
                    const bool hot = lw.hot_slot[eid] >= 0;
                    const int key = (eid << 5) | (hot ? 16 : 0) |
                                    split_class[hot ? tok_khot[t] : tok_kcold[t]];
                    if (b_head[key] < 0) b_active[n_act++] = key;
                    b_tok[n_p] = t;
                    b_jdx[n_p] = j;
                    b_next[n_p] = b_head[key];
                    b_head[key] = n_p++;
                }
            }
            for (int i = 0; i < T * k_used; ++i) {
                sh_ghot_tpair[i] = -1;
                sh_gcold_tpair[i] = -1;
            }
            sh_ghot_off[0] = 0;
            sh_gcold_off[0] = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int key = b_active[ai];
                int idx = b_head[key];
                b_head[key] = -1;
                const bool hot = (key >> 4) & 1;
                const int eid = key >> 5;
                const int cnt = key & 15;
                const int sgu = gu_splits[cnt];
                const int sdn = down_splits[cnt];
                Exl3Expert* ge  = hot ? sh_hot_e       : sh_cold_e;
                int32_t* goff   = hot ? sh_ghot_off    : sh_gcold_off;
                int32_t* gtok   = hot ? sh_ghot_tok    : sh_gcold_tok;
                int32_t* ggrp   = hot ? sh_ghot_grp    : sh_gcold_grp;
                int32_t* gsgu   = hot ? sh_ghot_sgu    : sh_gcold_sgu;
                int32_t* gsdn   = hot ? sh_ghot_sdn    : sh_gcold_sdn;
                int32_t* tpair  = hot ? sh_ghot_tpair  : sh_gcold_tpair;
                int& G = hot ? gh : gc;
                int& P = hot ? ph : pc;
                while (idx >= 0) {
                    const int g = G++;
                    ge[g] = lw.exl3_experts[eid];
                    gsgu[g] = sgu;
                    gsdn[g] = sdn;
                    for (int r = 0; r < 32 && idx >= 0; ++r) {
                        const int t = b_tok[idx];
                        gtok[P] = t;
                        ggrp[P] = g;
                        tpair[t * k_used + b_jdx[idx]] = P++;
                        idx = b_next[idx];
                    }
                    goff[G] = P;
                }
                if (hot) {
                    gh_smax_gu = std::max(gh_smax_gu, sgu);
                    gh_smax_dn = std::max(gh_smax_dn, sdn);
                } else {
                    gc_smax_gu = std::max(gc_smax_gu, sgu);
                    gc_smax_dn = std::max(gc_smax_dn, sdn);
                }
            }
        }

        // 8060S Cold Experts first (overlaps the R9700 shared-expert tail above)
        if (n_cold_t > 0) {
            if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
            hipSetDevice(rt_.helper().id);
            if (moe_grouped) {
                auto cscratch = reinterpret_cast<_Float16*>(vc_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_tok),
                    to_d1(sh_gcold_grp), to_d1(sh_gcold_sgu), gc, pc, gc_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16)),
                    cscratch, hs, T, exl3_low_rates_only_);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_grp),
                        to_d1(sh_gcold_sdn), gc, pc, gc_smax_dn, H, cscratch,
                        to_d1(sh_gcold_tpair), v_to_d1(vs_rw_), T, k_used,
                        to_d1(sh_cold_out), hs, exl3_low_rates_only_);
                if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
            } else {
                auto cscratch = reinterpret_cast<_Float16*>(h8060_inter_);
                for (int t = 0; t < T; ++t) {
                    if (!tok_kcold[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d1(sh_cold_e + t * k_used), tok_kcold[t], FFN,
                        reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16) + size_t(t) * H), cscratch, hs, exl3_low_rates_only_);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d1(sh_cold_e + t * k_used), tok_kcold[t], H, cscratch,
                            to_d1(sh_cold_w + t * k_used), to_d1(sh_cold_out) + size_t(t) * H, hs, exl3_low_rates_only_);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
            }
            hipSetDevice(rt_.primary().id);
        }

        // R9700 Hot Experts (grouped fused kernels — one launch per stage)
        if (n_hot_t > 0) {
            if (moe_grouped) {
                auto hscratch = reinterpret_cast<_Float16*>(vb_hot_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_tok),
                    to_d0(sh_ghot_grp), to_d0(sh_ghot_sgu), gh, ph, gh_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(vb_xfp16_),
                    hscratch, ps, T, exl3_low_rates_only_);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_grp),
                        to_d0(sh_ghot_sdn), gh, ph, gh_smax_dn, H, hscratch,
                        to_d0(sh_ghot_tpair), v_to_d0(vs_rw_), T, k_used,
                        vb_hot_out_, ps, exl3_low_rates_only_);
                if (!exl3_status(st, err)) return false;
            } else {
                auto hscratch = reinterpret_cast<_Float16*>(d_hot_inter_);
                for (int t = 0; t < T; ++t) {
                    if (!tok_khot[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d0(sh_hot_e + t * k_used), tok_khot[t], FFN,
                        reinterpret_cast<const _Float16*>(vb_xfp16_ + size_t(t) * H), hscratch, ps, exl3_low_rates_only_);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d0(sh_hot_e + t * k_used), tok_khot[t], H, hscratch,
                            to_d0(sh_hot_w + t * k_used), vb_hot_out_ + size_t(t) * H, ps, exl3_low_rates_only_);
                    if (!exl3_status(st, err)) return false;
                }
            }
        }

        if (n_cold_t > 0) hipStreamSynchronize(hs);

        // fp16-convert both expert sums and fold them into the HC residual exactly
        // like decode's launch_moe_combine_and_gr_write (per token row).
        if (n_hot_t > 0)
            kernels::launch_f32_to_fp16_batch(vb_hot_out_, hot16, T * H, ps);
        if (n_cold_t > 0)
            kernels::launch_f32_to_fp16_batch(to_d0(sh_cold_out), cold16, T * H, ps);
        for (int t = 0; t < T; ++t)
            sh_flags[t] = (tok_khot[t] > 0 ? 1 : 0) | (tok_kcold[t] > 0 ? 2 : 0);
        kernels::launch_moe_combine_and_gr_write_batch(vb_sh_out_, hot16, cold16,
                                                       to_d0(sh_flags), vb_inj_, vb_R_, T, H, hc, ps);
        dbg_dump_r("lin", l, "ffn", vb_R_, T, hc_dim, ps);
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, dslot, spec_tap_count(), ps);
            }
        }
    }

    // Final HC collapse -> LM Head -> Argmax (batched, bit-identical kernels)
    hipMemcpyAsync(v_R_out_, vb_R_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    dense_mm(w_out_hc_down_, vb_xn_, vb_lo_,     hc_lr,  hc_dim);
    kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
    dense_mm(w_out_hc_up_,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
    kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
    kernels::launch_f32_to_fp16_batch(vb_mixed_, e_x, T * H, ps);
    if (!record_verify_head(e_x, e_xr, T, H, v_to_d0(vs_preds_), ps, err)) return false;
    spin_wait(ps, ev_primary_);

    out_preds.resize(T);
    for (int t = 0; t < T; ++t) out_preds[t] = vs_preds_[t];
    if (expert_aware_) expert_refresh_step_union(T);
    if (hybridspec_) {
        // Calibrator feedback: the measured all-layer marginal cost of the
        // kept prefix vs the layer-0-only prediction the kernel reported.
        float l0_ms = 0.0f;
        std::memcpy(&l0_ms, &vs_hs_out_[1], sizeof(float));
        ExpertSet uni;
        double actual_ms = 0.0;
        for (int t = 0; t < T; ++t) {
            actual_ms += hybridspec_ctl_.marginal_ms(hs_row_sets_[t], uni);
            uni.or_inplace(hs_row_sets_[t]);
        }
        hybridspec_ctl_.observe_cost(l0_ms, actual_ms);
    }
    cur_pos_ += T;
    return true;
}

void UkaEngine::rollback_verified_state(int pos0, int n_keep, const int32_t ple_prev_snap[2], const std::vector<int32_t>& toks, hipStream_t ps) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int hc_dim   = geometry.hc_width();
    const int n_layers = static_cast<int>(cfg.block_count);
    const float eps    = cfg.rms_eps;
    const int S        = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = geometry.key_heads();
    const int h_v      = geometry.value_heads();

    // Parity State Pool: the base slot survived verify untouched, so there is
    // nothing to copy back — replay the kept prefix base -> scratch on the
    // dedicated commit stream (overlapped with the next draft on ps), record
    // ev_gdn_commit_, then flip gdn_parity_ so scratch becomes the new base.
    // Legacy mode restores the snapshots and replays in place on ps.
    const bool pooled = parity_pool_ && gdn_commit_stream_;
    hipStream_t cs = ps;
    if (pooled) {
        cs = gdn_commit_stream_;
        hipEventRecord(ev_gdn_pre_, ps);
        hipStreamWaitEvent(cs, ev_gdn_pre_, 0);
    }

    // 1. Restore PLE history + replay n_keep steps
    hipMemcpyAsync(ple_hist_dev_, ple_hist_snap_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, cs);
    for (int t = 0; t < n_keep; ++t) {
        kernels::launch_ple_history_advance(ple_hist_dev_, v_ple_norm_ + size_t(t) * hc_dim, hc_dim, cs);
    }
    restore_ple_token_history(ple_prev_, ple_prev_snap, toks, n_keep);

    // 2. GDN conv + recurrent state replay of the exact n_keep accepted steps
    //    (0 weight reads, ~0.35 ms on the commit stream when pooled).
    for (int l = 0; l < n_layers; ++l) {
        if (layers_[l].is_qsa) continue;
        const float* st_in = gdn_state_[l];
        float*       st_out = gdn_state_[l];
        const float* cv_in = gdn_conv_state_[l];
        float*       cv_out = gdn_conv_state_[l];
        if (pooled) {
            st_in  = gdn_state_base(l); st_out = gdn_state_stag(l);
            cv_in  = gdn_conv_base(l);  cv_out = gdn_conv_stag(l);
        } else {
            hipMemcpyAsync(gdn_conv_state_[l], gdn_conv_snap_[l],
                           size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                           hipMemcpyDeviceToDevice, cs);
            hipMemcpyAsync(gdn_state_[l], gdn_state_snap_[l],
                           size_t(S) * h_v * S * sizeof(float),
                           hipMemcpyDeviceToDevice, cs);
        }
        if (exl3_) {
            // Saved rows are already in the expanded [q(h_v) | k(h_v) | v(h_v)]
            // layout; replay with the same single-token kernels decode uses.
            // First token goes base -> scratch; the rest chain in place.
            for (int t = 0; t < n_keep; ++t) {
                kernels::launch_gdn_conv_silu_l2(t ? cv_out : cv_in, cv_out, v_gdn_qkv_[l] + size_t(t) * gdn_width_,
                                                 static_cast<const float*>(layers_[l].ssm_conv1d.ptr),
                                                 vb_h_, gdn_width_, h_k, S, eps, cs);
                kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out,
                                                  v_gdn_exp_[l] + size_t(t) * 3 * S * h_v,
                                                  v_gdn_exp_[l] + size_t(t) * 3 * S * h_v + S * h_v,
                                                  v_gdn_exp_[l] + size_t(t) * 3 * S * h_v + 2 * S * h_v,
                                                  v_gdn_gate_[l] + size_t(t) * h_v,
                                                  v_gdn_beta_[l] + size_t(t) * h_v,
                                                  vb_z_, static_cast<const float*>(layers_[l].ssm_norm.ptr),
                                                  vb_y_, h_v, h_v, S, eps, cs);
            }
        } else if (use_gguf_decode_order()) {
            const auto& lw = layers_[l];
            const int qk = S * h_k;
            for (int t = 0; t < n_keep; ++t) {
                const size_t off = size_t(t) * gdn_width_;
                const float* packed = v_gdn_h_[l] + off;
                kernels::launch_gdn_conv_silu_l2(t ? cv_out : cv_in, cv_out, v_gdn_qkv_[l] + off,
                    static_cast<const float*>(lw.ssm_conv1d.ptr), vb_h_, gdn_width_, h_k, S, eps, cs);
                kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out, packed, packed + qk,
                    packed + 2 * qk, v_gdn_gate_[l] + size_t(t) * h_v, v_gdn_beta_[l] + size_t(t) * h_v,
                    vb_z_, static_cast<const float*>(lw.ssm_norm.ptr), vb_y_, h_k, h_v, S, eps, cs);
            }
        } else {
            kernels::launch_gdn_chunk_conv_silu_l2(cv_in, cv_out, v_gdn_qkv_[l],
                                                   static_cast<const float*>(layers_[l].ssm_conv1d.ptr),
                                                   vb_h_, n_keep, gdn_width_, h_k, S, eps, cs);
            kernels::launch_gdn_chunk_step_out_norm(st_in, st_out, v_gdn_h_[l], v_gdn_gate_[l], v_gdn_beta_[l],
                                                    vb_z_, static_cast<const float*>(layers_[l].ssm_norm.ptr), vb_y_,
                                                    n_keep, gdn_width_, h_k, h_v, S, eps, cs);
        }
    }
    if (pooled) {
        hipEventRecord(ev_gdn_commit_, cs);
        // The scratch slot now holds the committed state: flip so the next
        // verify/decode sees it as the new base. GDN work on other streams
        // gates on ev_gdn_commit_ via gdn_commit_wait().
        gdn_parity_ ^= 1;
    }
    cur_pos_ = pos0 + n_keep;
}

ExpertSet UkaEngine::hot_resident_mask() const {
    // Hot residency is per layer; price an expert id as hot when it is
    // R9700-resident in at least half of the MoE layers.
    const int n_layers = static_cast<int>(model_.config().block_count);
    const int n_exp    = ModelGeometry(model_.config()).experts();
    ExpertSet hot_mask;
    for (int eid = 0; eid < n_exp && eid < kExpertBits; ++eid) {
        int cnt = 0;
        for (int l = 0; l < n_layers; ++l)
            if (eid < static_cast<int>(layers_[l].hot_slot.size()) &&
                layers_[l].hot_slot[eid] >= 0) ++cnt;
        if (cnt * 2 >= n_layers) hot_mask.set(eid);
    }
    return hot_mask;
}

void UkaEngine::expert_refresh_step_union(int n_rows) {
    expert_step_union_.clear();
    for (int t = 0; t < n_rows && t < kMaxVerifyT; ++t)
        expert_step_union_.or_inplace(ea_node_sets_[t]);
}

void UkaEngine::expert_note_accepted(const int32_t* toks, int n_keep) {
    expert_note_accepted_idx(nullptr, toks, n_keep);
}

void UkaEngine::expert_note_accepted_idx(const int32_t* rows, const int32_t* toks, int n) {
    for (int i = 0; i < n; ++i) {
        const int r = rows ? rows[i] : i;
        if (r < 0 || r >= kMaxVerifyT) continue;
        const ExpertSet& obs = ea_node_sets_[r];
        if (!obs.any()) continue;
        expert_tracker_.commit(obs);
        tok_experts_[toks[i]] = obs;
        expert_global_.or_inplace(obs);
    }
}

} // namespace uka
