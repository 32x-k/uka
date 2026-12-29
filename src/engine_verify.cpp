#include "engine_backend.hpp"
#include "engine_verify_groups.hpp"
#include "engine_internal.hpp"
#include "engine_mix.hpp"
#include "spec_rollback.hpp"
#include "uka/env_flags.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/prefill_gemm_policy.hpp"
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
    for (auto& g : rollback_graphs_) {
        if (g.exec) hipGraphExecDestroy(g.exec);
        g = {};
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
        if (kv_copy_) hipStreamSynchronize(kv_copy_);
        for (void* p : verify_vram_allocs_) hipFree(p);
    }
    verify_vram_allocs_.clear();
    vb_routed_groups_ = nullptr;
    vb_routed_ids_ = nullptr;
    vb_routed_weights_ = vb_routed_down_ = nullptr;
    vb_router_ctr_ = nullptr;
    vb_mix_k_stage_ = vb_mix_v_stage_ = nullptr;
    vb_mix_gdn_beta_ = nullptr;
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
    v_idx_k_compact_ = nullptr;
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
    const int input_rows = verify_route_capacity();
    // Only the residual, PLE input, FFN input/output, injection and route
    // tables span the bundle. Indexing and projection scratch stay local
    // to a single chunk. DFlash requests also keep the one-chunk API.
    const int dense_rows = mix_ ? kMixPrefillRows : max_T;
    const size_t qsa_parts = mix_
        ? size_t(kMixQsaRows) * kernels::kQsaDecodeSplits
        : size_t(max_T) * kernels::kVerifyQsaSplits;
    const size_t kv_stage_elems = size_t(std::min(max_seq_, kv_copy_ ? kKvPrefetchRows : kMixPrefillStagedContext)) *
        cfg.head_count_kv * cfg.key_length;
    const size_t max_pairs = size_t(input_rows) * k_used;

    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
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
                 !alloc_v(v_idx_qk_[l], size_t(dense_rows) * (cfg.indexer_head_count + 1) * cfg.indexer_key_length))) {
                free_verify_scratch();
                return false;
            }
        }
    }

    if ((twx_enabled_ && !alloc_v(v_idx_k_compact_, size_t(input_rows) * cfg.indexer_key_length)) ||
        !alloc_v(ple_hist_snap_, size_t(hc_dim) * 9) ||
        !alloc_v(v_ple_norm_,    size_t(dense_rows) * hc_dim) ||
        !alloc_v(v_R_out_,       size_t(max_T) * hc_dim) ||
        !alloc_v(v_dflash_cap_,  size_t(dense_rows) * size_t(spec_tap_width(H))) ||
        !alloc_v(mtp_R_chain_,   size_t(hc_dim)) ||
        !alloc_v(v_logits_,      size_t(max_T) * tok_.vocab_size()) ||
        !alloc_v(vb_toks_,       input_rows) ||
        !alloc_v(vb_R_,          size_t(input_rows) * hc_dim) ||
        !alloc_v(vb_xn_,         size_t(dense_rows) * hc_dim) ||
        !alloc_v(vb_lo_,         size_t(dense_rows) * hc_lr) ||
        !alloc_v(vb_gate_hc_,    size_t(dense_rows) * hc_dim) ||
        !alloc_v(vb_mixed_,      size_t(input_rows) * H) ||
        !alloc_v(vb_bout_,       size_t(dense_rows) * H) ||
        !alloc_v(vb_inj_,        size_t(input_rows) * hc) ||
        !alloc_v(vb_qkv_,        size_t(dense_rows) * gdn_width_) ||
        !alloc_v(vb_h_,          size_t(dense_rows) * gdn_width_) ||
        !alloc_v(vb_z_,          size_t(dense_rows) * cfg.ssm_inner_size) ||
        !alloc_v(vb_y_,          size_t(dense_rows) * cfg.ssm_inner_size) ||
        !alloc_v(vb_alpha_,      size_t(dense_rows) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_beta_,       size_t(dense_rows) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_ggate_,      size_t(dense_rows) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_qfull_,      size_t(dense_rows) * cfg.head_count * 2 * cfg.key_length) ||
        !alloc_v(vb_qfp16_,      size_t(dense_rows) * cfg.head_count * cfg.key_length) ||
        !alloc_v(vb_kraw_,       size_t(dense_rows) * cfg.head_count_kv * cfg.key_length) ||
        !alloc_v(vb_vraw_,       size_t(dense_rows) * cfg.head_count_kv * cfg.value_length) ||
        !alloc_v(vb_attn_,       size_t(dense_rows) * cfg.head_count * cfg.value_length) ||
        !alloc_v(vb_qsa_part_o_, qsa_parts * cfg.head_count * cfg.value_length) ||
        !alloc_v(vb_qsa_part_m_, qsa_parts * cfg.head_count) ||
        !alloc_v(vb_qsa_part_l_, qsa_parts * cfg.head_count) ||
        !alloc_v(vb_xfp16_,      size_t(max_T) * H) ||
        !alloc_v(vb_xq8_1_,      size_t(max_T) * (H / 32)) ||
        !alloc_v(vb_ple_emb_,    size_t(input_rows) * H) ||
        !alloc_v(vb_ple_key_,    size_t(dense_rows) * hc_dim) ||
        !alloc_v(vb_ple_qry_,    size_t(dense_rows) * hc_dim) ||
        !alloc_v(vb_ple_val_,    size_t(dense_rows) * H) ||
        !alloc_v(vb_ple_g_,      size_t(dense_rows) * hc) ||
        !alloc_v(vb_ple_gated_,  size_t(dense_rows) * hc_dim) ||
        !alloc_v(vb_ple_norm_,   size_t(max_T) * hc_dim) ||
        !alloc_v(vb_rlogits_,    size_t(dense_rows) * n_exp) ||
        !alloc_v(vb_sh_g_,       size_t(dense_rows) * FFN) ||
        !alloc_v(vb_sh_u_,       size_t(dense_rows) * FFN) ||
        !alloc_v(vb_sh_out_,     size_t(input_rows) * H) ||
        !alloc_v(vb_hot_inter_,  size_t(dense_rows) * k_used * FFN) ||
        !alloc_v(vb_hot_out_,    size_t(max_T) * H) ||
        !alloc_v(vb_hot_meta_,   1) ||
        !alloc_v(vb_gdn_ctr_,    size_t(cfg.ssm_time_step_rank)) ||
        !alloc_v(vb_router_ctr_, 1) ||
        (mix_ && !alloc_v(vb_mix_gdn_beta_, size_t(dense_rows) * cfg.ssm_time_step_rank)) ||
        (mix_ && (kv_offload_ || twx_sparse_prefill_) && (!alloc_v(vb_mix_k_stage_, kv_stage_elems) ||
                                !alloc_v(vb_mix_v_stage_, kv_stage_elems)))) {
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
    parity_pool_ = !mix_ && std::getenv("UKA_NO_PARITY_POOL") == nullptr;
    rollback_graph_off_ = std::getenv("UKA_NO_ROLLBACK_GRAPH") != nullptr;
    if (parity_pool_ && !gdn_commit_stream_) {
        if (hipStreamCreate(&gdn_commit_stream_) != hipSuccess) {
            gdn_commit_stream_ = nullptr;
            parity_pool_ = false;
        } else {
            if (!gpu_status(hipEventCreateWithFlags(&ev_gdn_commit_, hipEventDisableTiming), err) ||
                !gpu_status(hipEventCreateWithFlags(&ev_gdn_pre_, hipEventDisableTiming), err)) {
                free_verify_scratch();
                return false;
            }
        }
    }

    // The original slab includes the small verify buffers. Account separately
    // for the large PLE host batch and the per-layer MIX route table.
    const size_t extra = mix_ ? size_t(input_rows) * H * sizeof(float) +
        max_pairs * (n_layers + 2) * (sizeof(int32_t) + sizeof(float)) : 0;
    if (!v_shared_.alloc(4 * 1024 * 1024 + 64 + extra, err)) { free_verify_scratch(); return false; }
    if (!gpu_status(hipSetDevice(rt_.primary().id), err) ||
        !gpu_status(hipHostGetDevicePointer(&vs_d0_, v_shared_.host_ptr, 0), err)) {
        free_verify_scratch();
        return false;
    }
    if (rt_.has_helper()) {
        if (!gpu_status(hipSetDevice(rt_.helper().id), err) ||
            !gpu_status(hipHostGetDevicePointer(&vs_d1_, v_shared_.host_ptr, 0), err)) {
            free_verify_scratch();
            return false;
        }
        if (!gpu_status(hipMalloc(&vc_inter_, max_pairs * FFN * sizeof(float)), err) ||
            !gpu_status(hipMalloc(&vc_out_f32_, size_t(max_T) * H * sizeof(float)), err)) {
            free_verify_scratch();
            return false;
        }
        alloc_fill_memset(vc_inter_, max_pairs * FFN * sizeof(float), "vc_inter");
        alloc_fill_memset(vc_out_f32_, size_t(max_T) * H * sizeof(float), "vc_out");
        alloc_log(vc_inter_, max_pairs * FFN * sizeof(float), "vc_inter");
        alloc_log(vc_out_f32_, size_t(max_T) * H * sizeof(float), "vc_out_f32");
        if (!gpu_status(hipSetDevice(rt_.primary().id), err)) {
            free_verify_scratch();
            return false;
        }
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
    vs_ple_host_  = static_cast<float*>(ptake(size_t(input_rows) * H * sizeof(float)));
    vs_preds_     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_pos0_      = static_cast<int32_t*>(ptake(sizeof(int32_t)));
    vs_path_      = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_hs_out_    = static_cast<int32_t*>(ptake(64));
    vs_posids_    = static_cast<int32_t*>(ptake(size_t(input_rows) * sizeof(int32_t)));
    vs_commit_pos_ = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    // The trailing mask changes with topology even for same-width graph replays.
    vs_parent_    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT + 1) * sizeof(int32_t)));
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

// The next chunk reads its own FFN output and injection before reusing
// those slots. PLE and tap consumers need the updated residual earlier.
bool UkaEngine::defer_mix_gr(int layer, bool prefill) const {
    if (!prefill || !mix_->use_prefill_wmma() || layer < 0 || size_t(layer + 1) >= layers_.size() ||
        layers_[layer + 1].has_ple || dflash2_.is_loaded()) return false;
    const ModelGeometry geometry(model_.config());
    return geometry.hidden() == 2048 && geometry.hc_streams() == 4;
}

void UkaEngine::record_mix_verify_layer(int l, int T, hipStream_t ps, const SessionSlot& slot,
                                        const int32_t* positions, int32_t* ids, float* weights, bool prefill, int offset) {
    const auto& cfg = model_.config();
    const auto rope = cfg.rope_params();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden(), hc = geometry.hc_streams(), width = geometry.hc_width();
    const int FFN = geometry.expert_hidden(), h_v = geometry.value_heads();
    const int V = static_cast<int>(cfg.ssm_inner_size);
    const float eps = cfg.rms_eps;
    const int position = cur_pos_ + offset;
    auto* residual = vb_R_ + size_t(offset) * width;
    auto* mixed = vb_mixed_ + size_t(offset) * H;
    auto* shared = vb_sh_out_ + size_t(offset) * H;
    auto project_rows = [&](const DeviceTensor& w, const float* x, float* y, int N, int K) {
        project_mix_verify_rows(w, x, y, T, N, K, ps, prefill);
    };
    auto pair = [&](const DeviceTensor& w0, const DeviceTensor& w1, const float* x,
                    float* y0, float* y1, int n0, int n1) {
        if (!project_pair(w0, w1, x, y0, y1, n0, n1, H, ps, T, prefill)) {
            project_rows(w0, x, y0, n0, H);
            project_rows(w1, x, y1, n1, H);
        }
    };
    auto copy = [this, ps](float* dst, const float* src, size_t count) {
        note_verify_copy(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, ps));
    };

    if (lw.has_ple) {
        pair(lw.ple_key, lw.ple_value, vb_ple_emb_ + size_t(offset) * H, vb_ple_key_, vb_ple_val_, width, H);
        kernels::launch_ple_postops_batch(residual, vb_ple_key_, vb_ple_qry_, vb_ple_val_, vb_ple_g_,
            vb_ple_gated_, v_ple_norm_, slot.ple_history, static_cast<const float*>(lw.ple_norm_key.ptr),
            static_cast<const float*>(lw.ple_norm_query.ptr), static_cast<const float*>(lw.ple_norm_conv.ptr),
            static_cast<const float*>(lw.ple_conv1d.ptr), T, H, hc, eps, ps);
    }

    // Only reuse the two weight slots if both HC calls leave the packed
    // scratch intact throughout the layer's sequence of full chunks.
    const bool packed_hc = prefill && T == 1024 && mix_->use_prefill_wmma() &&
        H == 2048 && hc == 4 && geometry.hc_rank() == 256 &&
        lw.hc_attn_down.type == TensorType::F32 && lw.hc_attn_up.type == TensorType::F32 &&
        lw.hc_ffn_down.type == TensorType::F32 && lw.hc_ffn_up.type == TensorType::F32 &&
        kernels::prefill_gemm_v5_env_enabled(std::getenv("UKA_PF_GEMM_V5"));
    record_mix_verify_hc(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject,
                         T, ps, prefill, offset, defer_mix_gr(l - 1, prefill) ? shared : nullptr, packed_hc ? 0 : -1);
    if (lw.is_qsa) {
        // The append below writes only [position, position+T). Overlap
        // committed rows with projections and copy the new tail on ps.
        const bool overlap = kv_copy_ && prefill && !twx_sparse_prefill_ && !kv_int8_ &&
            geometry.attention_head_dim() == 256 && position > 0 &&
            position + T <= kMixPrefillStagedContext;
        if (overlap) {
            kvoff_error_ = prefetch_kv(l, position, position + T, ps);
            if (kvoff_error_ != hipSuccess) return;
        }
        const int heads = cfg.head_count, kv_heads = cfg.head_count_kv, hd = geometry.attention_head_dim();
        const int q_cols = 2 * heads * hd, kv_cols = kv_heads * hd, out_cols = heads * hd;
        if (!project_triple(lw.attn_k, lw.attn_v, lw.attn_q, mixed, vb_kraw_, vb_vraw_, vb_qfull_,
                            kv_cols, kv_cols, q_cols, H, ps, T, prefill)) {
            project_rows(lw.attn_k, mixed, vb_kraw_, kv_cols, H);
            project_rows(lw.attn_v, mixed, vb_vraw_, kv_cols, H);
            project_rows(lw.attn_q, mixed, vb_qfull_, q_cols, H);
        }
        const bool maintain_index = decode_index_enabled_ && lw.has_indexer && idx_k_cache_[l] &&
            (twx_enabled_ || kv_offload_ || kv_fp16_index_env_enabled());
        const bool batch_attention = prefill && !kv_int8_ && hd == 256;
        const bool batch_rope = !kv_int8_ && (batch_attention || !maintain_index);
        if (batch_rope) {
            kernels::launch_qsa_k_norm_rope_append_batch_devpos(vb_kraw_, vb_vraw_,
                static_cast<const float*>(lw.attn_k_norm.ptr), k_cache_[l], v_cache_[l],
                T, kv_heads, hd, cfg.rope_dim, positions, max_seq_, rope, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_,
                static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                T, heads, hd, cfg.rope_dim, positions, rope, eps, ps);
        }
        if (batch_attention) {
            if (maintain_index) {
                const int idx_cols = static_cast<int>(cfg.indexer_qk_width());
                project_rows(lw.idx_q_proj, mixed, v_idx_qk_[l], idx_cols, H);
                // Each pool still rounds to FP16 after every position. Sparse
                // selection only reads completed tiles before this chunk.
                kernels::launch_qsa_prefill_pool_keys(v_idx_qk_[l] + 4 * 128,
                    static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                    positions, T, idx_cols, cfg.rope_dim, rope, eps, ps);
                if (twx_enabled_) {
                    const int qi = int((uint32_t(l) + 1) / cfg.full_attention_interval) - 1;
                    const int first = position / 4;
                    const int rows = (position + T + 3) / 4 - first;
                    append_twx(l, qi, first, rows, ps);
                }
            }
            const __half* keys = k_cache_[l];
            const __half* values = v_cache_[l];
            int stride = max_seq_;
            const int length = position + T;
            // The selector already pins 32 local tiles. Leave the remaining
            // local tiles in the contiguous suffix gathered with the chunk.
            constexpr int extra = 144 - 32;
            const int tiles = position / 32 - extra;
            constexpr int top_k = 64;
            if (twx_sparse_prefill_ && maintain_index && position >= twx_min_seq_ &&
                tiles > 40 + top_k && T >= 16 && heads % (4 * kv_heads) == 0) {
                // Only completed tiles enter the index. Keep the partial tile,
                // all earlier rows of this chunk and the current causal prefix.
                constexpr int block = kMixPrefillRows;
                static_assert((40 + top_k + extra) * 32 + 31 + kMixPrefillRows <= kMixPrefillStagedContext);
                const int qi = int((uint32_t(l) + 1) / cfg.full_attention_interval) - 1;
                const int count = std::min((twx_m_blocks_ + 7) / 8, tiles - 40);
                const int prefix = (40 + top_k + extra) * 32 + position % 32;
                for (int t = 0; t < T; t += block) {
                    // The first query cannot leak later prompt tokens into earlier rows.
                    const int rows = std::min(block, T - t);
                    kernels::launch_qsa_idx_q_norm_rope_batch(
                        v_idx_qk_[l] + size_t(t) * cfg.indexer_qk_width(),
                        static_cast<const float*>(lw.idx_q_norm.ptr), d_idx_query_,
                        1, 4, 128, cfg.rope_dim, position + t, rope, eps, ps);
                    kernels::launch_qsa_twx_query(d_idx_query_, d_twx_proj_bt_ + size_t(qi) * 64 * 128,
                                                  d_twx_query_, ps);
                    if (twx_helper_) {
                        if (!helper_twx(l, 0, 0, tiles, top_k, count, true, ps)) return;
                    } else {
                        kernels::launch_qsa_twx_tile_scores(d_idx_query_, d_twx_query_, twx_mean_cache_[l],
                            twx_code_cache_[l], d_idx_scores_, tiles, nullptr, top_k, ps);
                    }
                    kernels::launch_qsa_twx_prefill_select(d_idx_query_, idx_k_cache_[l], d_idx_scores_,
                        d_twx_candidates_, d_twx_candidate_scores_, d_idx_tiles_, tiles, top_k, count, ps, twx_helper_);
                    kernels::launch_qsa_prefill_gather(keys, values, vb_mix_k_stage_, vb_mix_v_stage_,
                        d_idx_tiles_, 40 + top_k, kv_heads, stride, tiles * 32, position + t + rows, ps);
                    // RoPE already uses absolute positions. Only the causal mask
                    // needs the compact offset, preserving the dense WMMA order.
                    kernels::launch_qsa_prefill_attn_gated(vb_qfp16_ + size_t(t) * out_cols,
                        vb_qfull_ + size_t(t) * q_cols, vb_mix_k_stage_, vb_mix_v_stage_,
                        vb_attn_ + size_t(t) * out_cols, rows, heads, kv_heads, hd, prefix + t,
                        prefix + t + rows, 1.0f / std::sqrt(float(hd)), ps, true);
                }
            } else {
                if (kv_offload_ && vb_mix_k_stage_ && length <= kMixPrefillStagedContext) {
                    const size_t bytes = size_t(length) * hd * sizeof(__half);
                    const size_t pitch = size_t(max_seq_) * hd * sizeof(__half);
                    const size_t skip = overlap ? size_t(position) * hd : 0;
                    const size_t tail = bytes - skip * sizeof(__half);
                    auto status = overlap ? hipStreamWaitEvent(ps, kv_ready_, 0) : hipSuccess;
                    if (status == hipSuccess)
                        status = hipMemcpy2DAsync(vb_mix_k_stage_ + skip, bytes, keys + skip, pitch,
                                                  tail, kv_heads, hipMemcpyDeviceToDevice, ps);
                    if (status == hipSuccess)
                        status = hipMemcpy2DAsync(vb_mix_v_stage_ + skip, bytes, values + skip, pitch,
                                                  tail, kv_heads, hipMemcpyDeviceToDevice, ps);
                    if (status == hipSuccess) {
                        keys = vb_mix_k_stage_;
                        values = vb_mix_v_stage_;
                        stride = length;
                    } else {
                        kvoff_error_ = status;
                        return;
                    }
                }
                if (mix_->use_prefill_wmma() && T >= 16 && kv_offload_ && vb_mix_k_stage_ &&
                    length > kMixPrefillStagedContext && heads % (4 * kv_heads) == 0) {
                    static_assert(kMixQsaRows * kernels::kQsaDecodeSplits >= kMixPrefillRows);
                    kernels::launch_qsa_prefill_windowed(vb_qfp16_, vb_qfull_, keys, values, vb_attn_,
                        vb_mix_k_stage_, vb_mix_v_stage_, vb_qsa_part_m_, vb_qsa_part_l_,
                        T, heads, kv_heads, position, stride, kMixPrefillStagedContext, ps);
                } else if (mix_->use_prefill_wmma() && T >= 16) {
                    kernels::launch_qsa_prefill_attn_gated(vb_qfp16_, vb_qfull_, keys, values,
                        vb_attn_, T, heads, kv_heads, hd, position, stride, 1.0f / std::sqrt(float(hd)), ps, true);
                } else {
                    // Reuse split-attention scratch on the same stream. Positions
                    // carry the absolute causal limit for each sub-batch.
                    for (int t = 0; t < T; t += kMixQsaRows) {
                        kernels::launch_qsa_prefill_decode_order(vb_qfp16_ + size_t(t) * out_cols,
                            vb_qfull_ + size_t(t) * q_cols, keys, values, vb_qsa_part_o_, vb_qsa_part_m_,
                            vb_qsa_part_l_, vb_attn_ + size_t(t) * out_cols, std::min(kMixQsaRows, T - t),
                            heads, kv_heads, hd, positions + t, stride, 1.0f / std::sqrt(float(hd)), ps);
                    }
                }
            }
        } else {
            for (int t = 0; t < T; ++t) {
                auto* out = vb_attn_ + size_t(t) * out_cols;
                auto* query = vb_qfull_ + size_t(t) * q_cols;
                if (batch_rope) {
                    kernels::launch_qsa_decode_attn_gated(vb_qfp16_ + size_t(t) * out_cols, query,
                        k_cache_[l], v_cache_[l], d_qsa_part_o_, d_qsa_part_m_, d_qsa_part_l_, out,
                        heads, kv_heads, hd, positions + t, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                } else {
                    const AttentionInputs inputs{mixed + size_t(t) * H, query,
                        vb_kraw_ + size_t(t) * kv_cols, vb_vraw_ + size_t(t) * kv_cols, nullptr};
                    record_attention(l, ps, false, false, &slot, positions + t, &inputs, true);
                    copy(out, d_attn_out_, out_cols);
                }
            }
        }
        project_rows(lw.attn_output, vb_attn_, vb_bout_, H, out_cols);
    } else {
        auto* qkv = prefill ? vb_qkv_ : v_gdn_qkv_[l];
        auto* beta = prefill ? vb_beta_ : v_gdn_beta_[l];
        auto* gate = prefill ? vb_ggate_ : v_gdn_gate_[l];
        pair(lw.attn_qkv, lw.attn_gate, mixed, qkv, vb_z_, gdn_width_, V);
        const bool float_ab = lw.ssm_alpha.type == TensorType::F32 && lw.ssm_beta.type == TensorType::F32;
        const int S = cfg.ssm_state_size, h_k = geometry.key_heads();
        const bool grouped_heads = S == 128 && h_k > 0 && h_v % h_k == 0 &&
            gdn_width_ == (2 * h_k + h_v) * S;
        const bool fused_step = grouped_heads &&
            lw.ssm_alpha.type == TensorType::MIX1 && lw.ssm_beta.type == TensorType::MIX1;
        const bool chunked_step = prefill && grouped_heads && (float_ab || fused_step);
        const auto* bias = static_cast<const float*>(lw.ssm_dt_bias.ptr);
        const auto* decay = static_cast<const float*>(lw.ssm_a.ptr);
        if (float_ab && !chunked_step) {
            kernels::launch_gdn_fused_ab_gate_batch(static_cast<const float*>(lw.ssm_alpha.ptr),
                static_cast<const float*>(lw.ssm_beta.ptr), bias, decay, mixed,
                beta, gate, h_v, H, T, ps);
        } else if (!float_ab) {
            pair(lw.ssm_alpha, lw.ssm_beta, mixed, vb_alpha_, vb_beta_, h_v, h_v);
            if (!fused_step) {
                kernels::launch_gdn_chunk_alpha_beta_gate(vb_alpha_, bias, decay, vb_beta_,
                    gate, T, h_v, ps);
                if (!prefill) copy(beta, vb_beta_, size_t(T) * h_v);
            }
        }
        if (chunked_step) {
            // Keep decode's convolution contraction and contiguous Q/K head groups.
            auto& state = slot.layers[l];
            const int qk = h_k * S;
            auto* beta_out = float_ab ? beta : vb_mix_gdn_beta_;
            kernels::launch_gdn_verify_prep(state.gdn_conv, state.gdn_conv, qkv,
                static_cast<const float*>(lw.ssm_conv1d.ptr), nullptr, vb_h_, nullptr,
                float_ab ? nullptr : vb_alpha_, float_ab ? nullptr : vb_beta_,
                float_ab ? static_cast<const float*>(lw.ssm_alpha.ptr) : nullptr,
                float_ab ? static_cast<const float*>(lw.ssm_beta.ptr) : nullptr,
                mixed, H, bias, decay, gate, beta_out, vb_gdn_ctr_,
                T, gdn_width_, h_k, h_v, eps, true, ps, mix_->use_prefill_wmma());
            const auto* norm = static_cast<const float*>(lw.ssm_norm.ptr);
            // QSA and GDN are mutually exclusive for a layer. Pack two
            // half matrices in the unused FP32 query buffer when they fit.
            auto* attention = size_t(cfg.head_count) * 2 * cfg.key_length >= size_t(h_v) * S
                ? vb_qfull_ : nullptr;
            if (!mix_->use_prefill_wmma() ||
                !kernels::launch_mix_gdn_wy(state.gdn_state, vb_h_, gate, beta_out, vb_z_, norm,
                                            vb_y_, qkv, T, gdn_width_, h_k, h_v, eps, ps, attention)) {
                kernels::launch_gdn_verify_step_norm(state.gdn_state, state.gdn_state,
                    vb_h_, vb_h_ + qk, vb_h_ + 2 * qk, gdn_width_, h_k,
                    gate, beta_out, vb_z_, norm, vb_y_, vb_gdn_ctr_, T, h_v, S, eps, ps, h_v / h_k);
            }
        } else {
            // GDN is recurrent. Keep the single-token update and archive the same
            // packed convolution rows used by partial-accept rollback.
            for (int t = 0; t < T; ++t) {
                const size_t off = size_t(t) * h_v;
                const AttentionInputs inputs{mixed + size_t(t) * H,
                    qkv + size_t(t) * gdn_width_, vb_z_ + size_t(t) * V, nullptr, nullptr,
                    (fused_step ? vb_alpha_ : gate) + off,
                    (fused_step ? vb_beta_ : beta) + off};
                record_attention(l, ps, false, false, &slot, positions + t, &inputs, true);
                copy(vb_y_ + size_t(t) * V, d_y_, V);
                if (!prefill) {
                    copy(v_gdn_h_[l] + size_t(t) * gdn_width_, d_h_, gdn_width_);
                    if (fused_step) {
                        copy(gate + off, d_gdn_gate_, h_v);
                        copy(beta + off, d_beta_, h_v);
                    }
                }
            }
        }
        project_rows(lw.ssm_out, vb_y_, vb_bout_, H, V);
    }
    const bool fuse = prefill && mix_->use_prefill_wmma() && H == 2048 && hc == 4;
    if (!fuse) kernels::launch_gr_write_batch(residual, vb_bout_, vb_inj_ + size_t(offset) * hc, T, H, hc, ps);

    record_mix_verify_hc(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject,
                         T, ps, prefill, offset, fuse ? vb_bout_ : nullptr, packed_hc ? 1 : -1);
    const int experts = geometry.experts();
    if (!prefill || !project_triple(lw.ffn_gate_inp, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                    mixed, vb_rlogits_, vb_sh_g_, vb_sh_u_, experts, FFN, FFN, H, ps, T, true)) {
        project_rows(lw.ffn_gate_inp, mixed, vb_rlogits_, experts, H);
        pair(lw.ffn_gate_shexp, lw.ffn_up_shexp, mixed, vb_sh_g_, vb_sh_u_, FFN, FFN);
    }
    kernels::launch_router_top10_batch(vb_rlogits_, ids, weights, T, experts, geometry.experts_per_token(), ps);
    if (!project_mix_swiglu(lw.ffn_down_shexp, vb_sh_g_, vb_sh_u_, shared, T, H, FFN, ps, prefill)) {
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, T * FFN, ps);
        project_rows(lw.ffn_down_shexp, vb_sh_g_, shared, H, FFN);
    }
    kernels::launch_shared_gate_scale_batch(mixed, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr),
                                           shared, T, H, ps);
}

// parity < 0: legacy in-place GDN updates on slot 0 (UKA_NO_PARITY_POOL).
// parity 0/1: Parity State Pool — reads the committed base pool[parity] and
// writes pool[parity ^ 1] (captured pointers differ per parity variant).
void UkaEngine::record_verify_layer_decode_order(int l, int T, hipStream_t ps, int parity, bool prefill) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const int hc = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int k = geometry.experts_per_token();
    const int h_v = geometry.value_heads();
    auto copy = [this, ps](auto* dst, const auto* src, size_t count) {
        note_verify_copy(hipMemcpyAsync(dst, src, count * sizeof(*src), hipMemcpyDeviceToDevice, ps));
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
    const size_t route_base = size_t(l) * verify_route_capacity() * k;
    auto* router_ids = vs_verify_router_ids_ + route_base;
    auto* router_weights = vs_verify_router_weights_ + route_base;
    const bool grouped = vb_routed_groups_ && T > 1 && T <= kernels::RoutedMoeGroups::max_rows &&
        kernels::supports_grouped_routed_moe(
            lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
            H, cfg.expert_ffn_length, k, cfg.expert_count);
    const bool mix_prefill = prefill && mix_ && T > 1 && !std::getenv("UKA_BATCH_SERIAL");
    // K=1 MTP also fits the exact small-batch projections. GDN and PLE
    // still advance in token order and archive each row for rollback.
    if (mix_prefill || (mix_ && !prefill && T >= 2 && T <= 8 && !std::getenv("UKA_BATCH_SERIAL"))) {
        if (lw.is_qsa && kv_int8_) {
            auto& state = slot.layers[l];
            state.key = k_cache_q8_[l];
            state.value = v_cache_q8_[l];
            state.key_scale = k_scale_q8_[l];
            state.value_scale = v_scale_q8_[l];
            state.index = idx_k_cache_[l];
        }
        // QSA, GDN and PLE still advance one original chunk at a time.
        // Only the independent FFN routes are pooled across these chunks.
        for (int off = 0; off < T; off += kMixPrefillRows) {
            record_mix_verify_layer(l, std::min(kMixPrefillRows, T - off), ps, slot,
                                    mapped(vs_posids_) + off, mapped(router_ids) + off * k,
                                    mapped(router_weights) + off * k, mix_prefill, off);
            if (mix_prefill && kvoff_error_ != hipSuccess) return;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            const size_t off = size_t(t) * H;
            record_layer_pre(l, ps, false, false, &slot, mapped(vs_posids_) + t,
                             vb_R_ + size_t(t) * hc_dim, vb_ple_emb_ + off, nullptr, true);
            if (!prefill && lw.has_ple) {
                copy(v_ple_norm_ + size_t(t) * hc_dim, d_ple_norm_, hc_dim);
            }
            if (!prefill && !lw.is_qsa) {
                copy(v_gdn_qkv_[l] + size_t(t) * gdn_width_, d_qkv_, gdn_width_);
                copy(v_gdn_h_[l] + size_t(t) * gdn_width_, d_h_, gdn_width_);
                copy(v_gdn_gate_[l] + size_t(t) * h_v, d_gdn_gate_, h_v);
                copy(v_gdn_beta_[l] + size_t(t) * h_v, d_beta_, h_v);
            }
            record_layer_shared(l, ps);
            copy(vb_sh_out_ + off, d_sh_out_, H);
            copy(vb_inj_ + size_t(t) * hc, d_inject_, hc);
            if (mix_) {
                copy(vb_mixed_ + off, d_mixed_, H);
                note_verify_copy(hipMemcpyAsync(router_ids + size_t(t) * k, d_router_ids_, size_t(k) * sizeof(int32_t),
                               hipMemcpyDeviceToHost, ps));
                note_verify_copy(hipMemcpyAsync(router_weights + size_t(t) * k, d_router_w_, size_t(k) * sizeof(float),
                               hipMemcpyDeviceToHost, ps));
                continue;
            }
            copy(vb_xq8_1_ + off / 32, d_x_q8_1_, H / 32);
            if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
                copy(vb_xfp16_ + off, d_x_fp16_, H);
            }
            if (grouped) {
                copy(vb_routed_ids_ + size_t(t) * k, d_router_ids_, k);
                copy(vb_routed_weights_ + size_t(t) * k, d_router_w_, k);
            } else {
                note_verify_copy(hipMemcpyAsync(router_ids + size_t(t) * k, d_router_ids_, size_t(k) * sizeof(int32_t),
                               hipMemcpyDeviceToHost, ps));
                note_verify_copy(hipMemcpyAsync(router_weights + size_t(t) * k, d_router_w_, size_t(k) * sizeof(float),
                               hipMemcpyDeviceToHost, ps));
            }
        }
    }
    if (mix_) {
        record_mix_experts(l, vb_mixed_, mapped(router_ids), mapped(router_weights), vb_sh_out_, T, ps, mix_prefill);
        if (!defer_mix_gr(l, mix_prefill))
            kernels::launch_gr_write_batch(vb_R_, vb_sh_out_, vb_inj_, T, H, hc, ps);
        if (dflash2_.is_loaded()) {
            const int tap = dflash2_.tap_slot_for_layer(l);
            if (tap >= 0)
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, tap, spec_tap_count(), ps);
        }
        return;
    }
    auto* hot_out = reinterpret_cast<__half*>(vb_hot_out_);
    if (grouped) {
        note_verify_copy(hipMemcpyAsync(router_ids, vb_routed_ids_, size_t(T) * k * sizeof(int32_t),
                       hipMemcpyDeviceToHost, ps));
        note_verify_copy(hipMemcpyAsync(router_weights, vb_routed_weights_, size_t(T) * k * sizeof(float),
                       hipMemcpyDeviceToHost, ps));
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
    const auto rope = cfg.rope_params();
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
        note_verify_copy(hipMemcpyAsync(v_ple_norm_, vb_ple_norm_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps));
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
                                                                   to_d0(vs_pos0_), max_seq_, rope, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                                                         T, n_head, hd, static_cast<int>(cfg.rope_dim), to_d0(vs_pos0_), rope, eps, ps);
            kernels::launch_qsa_verify_attn_gated_splitk_devpos_q8(vb_qfp16_, vb_qfull_,
                                                                   k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                   vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_, vb_attn_,
                                                                   T, n_head, n_kv, hd, to_d0(vs_pos0_), max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        } else {
            kernels::launch_qsa_k_norm_rope_append_batch_devpos(vb_kraw_, vb_vraw_, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                k_cache_[l], v_cache_[l], T, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                to_d0(vs_pos0_), max_seq_, rope, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                                                         T, n_head, hd, static_cast<int>(cfg.rope_dim), to_d0(vs_pos0_), rope, eps, ps);
            if (verify_prefill_batch_ && (twx_enabled_ || kv_offload_ || kv_fp16_index_env_enabled()) &&
                lw.has_indexer && idx_k_cache_[l] && v_idx_qk_[l]) {
                const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                project_dense_rows(lw.idx_q_proj, vb_mixed_, v_idx_qk_[l], T,
                                   static_cast<int>(cfg.indexer_qk_width()), H, ps);
                note_verify_copy(hipMemcpy2DAsync(v_idx_k_compact_, size_t(idx_hd) * 4,
                                 v_idx_qk_[l] + idx_nh * idx_hd,
                                 size_t(idx_nh + 1) * idx_hd * 4,
                                 size_t(idx_hd) * 4, T, hipMemcpyDeviceToDevice, ps));
                kernels::launch_qsa_idx_k_norm_rope_pool_batch(
                    v_idx_k_compact_, static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                    T, idx_hd, static_cast<int>(cfg.rope_dim), cur_pos_, rope, eps, ps);
                if (twx_enabled_) {
                    const int qi = int((uint32_t(l) + 1) / cfg.full_attention_interval) - 1;
                    append_twx(l, qi, cur_pos_ >> 2, (T + 3) / 4, ps);
                }
            }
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
            note_verify_copy(hipMemcpyAsync(v_gdn_qkv_[l], vb_qkv_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps));
            kernels::launch_gdn_chunk_conv_silu_l2(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                   vb_h_, T, gdn_width_, h_k, S, eps, ps);
            note_verify_copy(hipMemcpyAsync(v_gdn_h_[l], vb_h_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps));
            project_dense_rows(lw.ssm_alpha, vb_mixed_, vb_alpha_, T, h_v,   H, ps);
            project_dense_rows(lw.ssm_beta, vb_mixed_, vb_beta_,  T, h_v,   H, ps);
            kernels::launch_gdn_chunk_alpha_beta_gate(vb_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                      static_cast<const float*>(lw.ssm_a.ptr), vb_beta_, vb_ggate_, T, h_v, ps);
            note_verify_copy(hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps));
            note_verify_copy(hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps));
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
    note_verify_copy(hipMemcpyAsync(vs_x_q8_1_, vb_xq8_1_, size_t(T) * (H / 32) * sizeof(BlockQ8_1), hipMemcpyDeviceToHost, ps));
    if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
        kernels::launch_f32_to_fp16_batch(vb_mixed_, vb_xfp16_, T * H, ps);
        note_verify_copy(hipMemcpyAsync(vs_x_fp16_, vb_xfp16_, size_t(T) * H * sizeof(__half), hipMemcpyDeviceToHost, ps));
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
            verify_copy_error_ = hipSuccess;
            if (decode_order) {
                for (int layer = 0; layer < n_layers; ++layer) {
                    record_verify_layer_decode_order(layer, T, ps, cap_par);
                }
            } else {
                record_verify_layer_pre(l, T, ps, cap_par);
            }
            if (hipStreamEndCapture(ps, &g) != hipSuccess || !g) { fail_cleanup(); return; }
            if (verify_copy_error_ != hipSuccess ||
                hipGraphInstantiate(&gs.pre[p][l], g, nullptr, nullptr, 0) != hipSuccess) {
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
    if (verify_copy_error_ != hipSuccess ||
        hipGraphInstantiate(&gs.lm, lg, nullptr, nullptr, 0) != hipSuccess) {
        hipGraphDestroy(lg); fail_cleanup(); return;
    }
    upload_graph_exec(gs.lm, ps);
    hipGraphDestroy(lg);
    gs.lm_fused = verify_lm_record_fused_;
    gs.ready = true;
}

hipError_t engine_detail::wait_verify_batch(hipStream_t stream, hipEvent_t event, bool offload_prefill) {
    // Native EventQuery only samples the timelines. A stalled fence would
    // spin forever here, bypassing the queue deadlines and KFD fault checks.
    // At a KV offload chunk boundary we need both compute and SDMA to retire.
    if (offload_prefill) return hipStreamSynchronize(stream);
    if (const auto status = hipEventRecord(event, stream); status != hipSuccess) return status;
    hipError_t status;
    while ((status = hipEventQuery(event)) == hipErrorNotReady) _mm_pause();
    return status;
}

bool UkaEngine::verify_tokens_batch(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds,
                                    std::string& err, bool prefill, bool output,
                                    const std::vector<VisionInjection>* vis_injs, int prompt_offset,
                                    MixPleWindow* window) {
    if (!require_valid_state(err)) return false;
    const int T = static_cast<int>(toks.size());
    if (T <= 0 || T > (prefill ? verify_route_capacity() : kMaxVerifyT) || !verify_ready_) {
        err = "Invalid verify batch size";
        return false;
    }
    verify_copy_error_ = hipSuccess;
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
    const bool use_vg = !prefill && v_graphs_[T].ready &&
        (v_graphs_[T].sh[0].empty() == decode_order);
    const int vpar     = parity_pool_ ? gdn_parity_ : 0;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    // Order behind any in-flight async partial-accept replay: it reads the slot
    // this verify now writes (new scratch = old base) and produces the new base.
    if (!gdn_commit_wait(ps, err)) return false;

    // Speculative verification writes KV without rollback-safe pooled index keys.
    // MIX prefill is fully accepted, so Twindex index maintenance keeps the cache valid there.
    verify_prefill_batch_ = prefill;
    if (!(prefill && (twx_enabled_ || kv_offload_ || kv_fp16_index_env_enabled())))
        decode_index_valid_ = false;
    *vs_pos0_ = cur_pos_;
    if (decode_order) {
        for (int t = 0; t < T; ++t) vs_posids_[t] = cur_pos_ + t;
    }

    // Snapshot GDN + PLE recurrent states before mutating (D2D at 640 GB/s = ~0.18 ms!)
    // With the Parity State Pool on, verify reads the immutable base slot and
    // writes the other slot — no per-step GDN snapshots at all (108 MiB saved).
    if (!prefill && !parity_pool_) {
        for (int l = 0; l < n_layers; ++l) {
            if (!layers_[l].is_qsa) {
                if (!gpu_status(hipMemcpyAsync(gdn_state_snap_[l], gdn_state_[l],
                               size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float),
                               hipMemcpyDeviceToDevice, ps), err)) return false;
                if (!gpu_status(hipMemcpyAsync(gdn_conv_snap_[l], gdn_conv_state_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps), err)) return false;
            }
        }
    }
    if (!prefill && !gpu_status(hipMemcpyAsync(ple_hist_snap_, ple_hist_dev_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;

    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    if (window) {
        if (!prepare_mix_ple(*window, toks, vs_ple_host_, err)) return false;
    } else if (!compute_ple_batch(toks, vs_ple_host_, err)) return false;
    if (!cfg.disable_ple)
        if (!gpu_status(hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps), err)) return false;
    if (!gpu_status(hipMemcpyAsync(vb_toks_, toks.data(), size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, ps), err)) return false;
    if (mix_) {
        embed_mix(vb_toks_, 0, vb_R_, T, ps);
    } else if (w_token_embd_.type == TensorType::Q5_K) {
        kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, vb_toks_, vb_R_, T, H, hc, ps);
    } else {
        kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, vb_toks_, vb_R_, T, H, hc, ps);
    }

    if (vis_injs && !vis_injs->empty() &&
        !inject_vision(*vis_injs, prompt_offset, T, H, hc, vb_bout_, vb_R_, ps, err)) return false;

    // Zero-alloc O(T * k_used) flat linked-list bucketer (no heap allocs, no 512-loop clear!)
    int32_t b_head[512];
    int32_t b_active[160];
    int32_t b_next[160];
    int32_t b_tok[160];
    float   b_wt[160];
    std::memset(b_head, -1, sizeof(b_head));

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
        !gpu_status(hipGraphLaunch(v_graphs_[T].pre[vpar][0], ps), err)) return false;
    for (int l = 0; l < n_layers && !(decode_order && use_vg); ++l) {
        if (decode_order) {
            record_verify_layer_decode_order(l, T, ps, parity_pool_ ? gdn_parity_ : -1, prefill);
            if (!gpu_status(verify_copy_error_, err)) return false;
            if (prefill && kv_offload_ &&
                (!gpu_status(kvoff_error_, err) || !check_mix(err) || !gpu_status(hipGetLastError(), err))) {
                err = "KV offload prefill at position " + std::to_string(cur_pos_) +
                      ", layer " + std::to_string(l) + ": " + err;
                return false;
            }
            continue;
        }
        const auto& lw = layers_[l];
        if (use_vg) {
            if (!gpu_status(hipGraphLaunch(v_graphs_[T].pre[vpar][l], ps), err)) return false;
        } else {
            record_verify_layer_pre(l, T, ps, parity_pool_ ? gdn_parity_ : -1);
            if (!gpu_status(verify_copy_error_, err)) return false;
        }
        if (!gpu_status(wait_verify_batch(ps, ev_primary_, false), err)) return false;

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
            if (!gpu_status(hipMemsetAsync(vc_out_f32_, 0, size_t(T) * H * sizeof(float), hs), err)) {
                hipSetDevice(rt_.primary().id);
                return false;
            }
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
            const auto published = hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), sync_seq, 0);
            hipSetDevice(rt_.primary().id);
            if (!gpu_status(published, err)) return false;
        }

        if (use_vg) {
            if (!gpu_status(hipGraphLaunch(v_graphs_[T].sh[vpar][l], ps), err)) return false;
        } else {
            record_verify_layer_shared(l, T, ps);
        }

        if (n_hot_g > 0) {
            if (!gpu_status(hipMemcpyAsync(vb_hot_meta_, vs_hot_meta_, sizeof(VerifyHotMeta), hipMemcpyHostToDevice, ps), err)) return false;
            if (!gpu_status(hipMemsetAsync(vb_hot_out_, 0, size_t(T) * H * sizeof(float), ps), err)) return false;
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
            if (!gpu_status(hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte), err)) return false;
            int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
            __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(T) * H);
            kernels::launch_q8_32_add_to_fp32(vb_sh_out_, to_d0(vs_cold_q8), to_d0(vs_cold_sc), T * H, ps);
        }
        kernels::launch_gr_write_batch(vb_R_, vb_sh_out_, vb_inj_, T, H, hc, ps);
        capture_tap(l);
    }

    // The fused lm epilogue consumes d_tok_hist_ inside the (possibly graphed)
    // lm pass — flush staged window updates before it, not after.
    if (prefill) {
        if (output) {
            record_final_hc(ps, vb_R_ + size_t(T - 1) * hc_dim);
            project(w_output_, d_mixed_, d_logits_, int(tok_.vocab_size()), H, ps);
            kernels::launch_argmax_f32(d_logits_, int(tok_.vocab_size()), dev0_ptr(s_next_tok_),
                                       ps, d_ban_mask_, ban_penalty_);
        }
    } else {
        if (use_vg ? v_graphs_[T].lm_fused : lmhead_verify_fused()) hist_flush(ps);
        if (use_vg) {
            const auto status = hipGraphLaunch(v_graphs_[T].lm, ps);
            if (!gpu_status(status, err)) return false;
        } else {
            record_verify_lm(T, ps);
            if (!gpu_status(verify_copy_error_, err)) return false;
        }
        last_verify_fused_ = use_vg ? v_graphs_[T].lm_fused : verify_lm_record_fused_;
    }
    if (!gpu_status(wait_verify_batch(ps, ev_primary_, prefill && kv_offload_), err) || !check_mix(err)) {
        if (prefill && kv_offload_)
            err = "KV offload prefill at position " + std::to_string(cur_pos_) + ": " + err;
        return false;
    }

    if (decode_order) {
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = size_t(l) * verify_route_capacity() * k_used;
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

    if (!prefill) {
        out_preds.resize(T);
        for (int t = 0; t < T; ++t) out_preds[t] = vs_preds_[t];
    }
    cur_pos_ += T;
    return true;
}

// ============================================================================
// EXL3 Speculative Verify (Trellis WMMA projections + dual-GPU MoE exchange)
// Mirrors verify_tokens_batch semantics exactly: identical greedy argmax,
// identical GDN/PLE snapshot & replay state, identical KV writes, identical
// DFlash2 hidden-state taps. Native device groups defer routing statistics.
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
    const auto rope = cfg.rope_params();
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
    if (!gdn_commit_wait(ps, err)) return false;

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
    int32_t*    sh_counts   = static_cast<int32_t*>(ptake(kExl3TreeMoeCountInts * sizeof(int32_t)));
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

    // Batched verification writes KV without maintaining pooled index keys.
    verify_prefill_batch_ = false;
    decode_index_valid_ = false;
    *vs_pos0_ = cur_pos_;
    for (int t = 0; t < T; ++t) sh_pos[t] = cur_pos_ + t;

    // Snapshot GDN + PLE recurrent states before mutating. With the Parity
    // State Pool on, the base slot stays immutable — no GDN snapshots needed.
    if (!parity_pool_) {
        for (int l = 0; l < n_layers; ++l) {
            if (!layers_[l].is_qsa) {
                if (!gpu_status(hipMemcpyAsync(gdn_state_snap_[l], gdn_state_[l],
                               size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float),
                               hipMemcpyDeviceToDevice, ps), err)) return false;
                if (!gpu_status(hipMemcpyAsync(gdn_conv_snap_[l], gdn_conv_state_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps), err)) return false;
            }
        }
    }
    if (!gpu_status(hipMemcpyAsync(ple_hist_snap_, ple_hist_dev_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;

    if (!compute_ple_batch(std::span(toks).first(T), vs_ple_host_, err)) return false;
    if (!gpu_status(hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps), err)) return false;
    for (int t = 0; t < T; ++t) sh_toks[t] = toks[t];
    launch_exl3_embed_batch_hc(static_cast<const uint16_t*>(w_token_embd_.ptr),
                               to_d0(sh_toks), vb_R_, T, H, hc, ps);

    // Counts that produce the same gate/up and down split counts can
    // share weights without changing either projection's reduction order.
    std::vector<int32_t> b_head_vec(size_t(n_exp) * 32, -1);
    int32_t* b_head = b_head_vec.data();
    std::vector<int32_t> b_active(max_pairs), b_next(max_pairs),
        b_tok(max_pairs), b_jdx(max_pairs);
    // Router ID rows remain live until the batch wait. This keeps profile
    // counters exact without forcing a host round trip inside every layer.
    const size_t route_stride = size_t(T) * k_used;
    const size_t routes_bytes = size_t(n_layers) * route_stride * sizeof(int32_t);
    const size_t used = size_t(psp - static_cast<uint8_t*>(pf_shared.host_ptr));
    const bool room = used <= pf_shared.bytes && routes_bytes <= pf_shared.bytes - used;
    const bool native_backend = rt_.primary().name.find("native KFD") != std::string::npos;
    const Exl3TreeRouting routing{
        .host_observer = expert_aware_ || hybridspec_ || expert_trace_fp_,
        .helper = rt_.has_helper(),
    };
    // All layers must agree. A host observer or a shrinking HybridSpec
    // prefix requires the original synchronization at the router boundary.
    const bool device_groups = native_backend && room && T <= 8 && k_used <= 10 && T * k_used <= n_exp &&
        rt_.primary_xfer_stream() && ev_tree_build_ && ev_tree_hot_ && (!rt_.has_helper() || ev_tree_cold_) &&
        std::all_of(layers_.begin(), layers_.end(), [&](const auto& lw) { return routing.on_device(lw); });
    auto* routes = device_groups ? static_cast<int32_t*>(ptake(routes_bytes)) : nullptr;
    VerifyGroups experts{
        *this, T, native_backend,
        {sh_hot_e, sh_ghot_off, sh_ghot_tok, sh_ghot_grp, sh_ghot_sgu, sh_ghot_sdn, sh_ghot_tpair},
        {sh_cold_e, sh_gcold_off, sh_gcold_tok, sh_gcold_grp, sh_gcold_sgu, sh_gcold_sdn, sh_gcold_tpair},
        sh_x_fp16, sh_cold_out, sh_flags, sh_counts};
    experts.plan();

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
            if (!gpu_status(hipMemcpyAsync(v_ple_norm_, vb_ple_norm_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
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
            if (device_groups) {
                if (!project_exl3_verify_pair(lw.attn_k, lw.attn_v, e_x, vb_kraw_, vb_vraw_, e_xr, T, ps, err)) return false;
            } else if (!exl3_mm(lw.attn_k, e_x, vb_kraw_, T) || !exl3_mm(lw.attn_v, e_x, vb_vraw_, T)) return false;
            if (!exl3_mm(lw.attn_q, e_x, vb_qfull_, T)) return false;
            if (kv_int8_) {
                kernels::launch_qsa_decode_batch_q8(
                    vb_kraw_, vb_vraw_, vb_qfull_, static_cast<const float*>(lw.attn_k_norm.ptr),
                    static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                    k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                    vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_, vb_attn_,
                    T, n_head, n_kv, hd, static_cast<int>(cfg.rope_dim), dpos,
                    max_seq_, rope, eps, 1.0f / std::sqrt(float(hd)), ps);
            } else {
                for (int t = 0; t < T; ++t) {
                    const size_t o_kv = size_t(t) * n_kv * hd;
                    const size_t o_q  = size_t(t) * n_head * 2 * hd;
                    const size_t o_p  = size_t(t) * kernels::kQsaDecodeSplits;
                    kernels::launch_qsa_k_norm_rope_append(vb_kraw_ + o_kv, vb_vraw_ + o_kv, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                           k_cache_[l], v_cache_[l], n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                           dpos + t, max_seq_, rope, eps, ps);
                    kernels::launch_qsa_q_norm_rope(vb_qfull_ + o_q, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_ + size_t(t) * n_head * hd,
                                                    n_head, hd, static_cast<int>(cfg.rope_dim), dpos + t, rope, eps, ps);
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
                if (!gpu_status(hipMemcpyAsync(v_gdn_qkv_[l], vb_qkv_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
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
                if (!gpu_status(hipMemcpy2DAsync(v_gdn_exp_[l] + 2 * V, size_t(Cexp) * sizeof(float), vb_h_ + 2 * qk,
                                 size_t(gdn_width_) * sizeof(float), size_t(V) * sizeof(float), T, hipMemcpyDeviceToDevice, ps), err)) return false;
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
                if (!gpu_status(hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
                if (!gpu_status(hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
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
        if (device_groups) experts.prepare(ps);
        else kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);

        auto* route_ids = device_groups ? to_d0(routes + size_t(l) * route_stride) : v_to_d0(vs_rids_);
        if (device_groups && lw.ffn_gate_inp.type == TensorType::F32 && n_exp == 512 && H == 2560 &&
            vb_router_ctr_ && !std::getenv("UKA_NO_ROUTER16_FUSED")) {
            kernels::launch_router16_fused(static_cast<const float*>(lw.ffn_gate_inp.ptr),
                                           vb_mixed_, vb_rlogits_, route_ids, v_to_d0(vs_rw_),
                                           vb_router_ctr_, T, k_used, ps);
        } else {
            dense_mm(lw.ffn_gate_inp, vb_mixed_, vb_rlogits_, n_exp, H);
            kernels::launch_router_top10_batch(vb_rlogits_, route_ids, v_to_d0(vs_rw_),
                                               T, n_exp, k_used, ps);
        }
        // HybridSpec: device-side kept-prefix decision straight off the
        // layer-0 router output — rides the ev_primary_ sync, no extra stall.
        if (hybridspec_ && l == 0)
            kernels::launch_hybridspec_decide(v_to_d0(vs_rids_),
                                              hybridspec_ctl_.decide_params(T, k_used),
                                              v_to_d0(vs_hs_out_), ps);
        if (device_groups) {
            if (!experts.build(lw, route_ids, ps, err)) return false;
        } else {
            kernels::launch_f32_to_fp16_batch(vb_mixed_, vb_xfp16_, T * H, ps);
            if (!gpu_status(hipMemcpyAsync(sh_x_fp16, vb_xfp16_, size_t(T) * H * sizeof(__half),
                                           hipMemcpyDeviceToHost, ps), err)) return false;
            if (!gpu_status(hipEventRecord(ev_primary_, ps), err)) return false;
        }
        // Inject and shared projections do not depend on the routed experts.
        dense_mm(lw.hc_ffn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        if (device_groups) {
            if (!project_exl3_verify_pair(lw.ffn_gate_shexp, lw.ffn_up_shexp, vb_xfp16_, vb_sh_g_, vb_sh_u_, e_xr, T, ps, err)) return false;
        } else if (!exl3_mm(lw.ffn_gate_shexp, vb_xfp16_, vb_sh_g_, T) || !exl3_mm(lw.ffn_up_shexp, vb_xfp16_, vb_sh_u_, T)) return false;
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, T * FFN, ps);
        kernels::launch_f32_to_fp16_batch(vb_sh_g_, e_x, T * FFN, ps);
        if (!exl3_mm(lw.ffn_down_shexp, e_x, vb_sh_out_, T)) return false;
        kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, T, H, ps);
        if (device_groups) {
            if (!experts.combine(lw, ps, err)) return false;
        } else {
            if (!gpu_status(hipEventSynchronize(ev_primary_), err)) return false;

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
            if (routing.grouped) {
                // Bucket every (token, expert) pair by expert, side and split class; each
                // bucket emits <=32-row groups sharing one trellis decode.
                int n_act = 0, n_p = 0;
                for (int t = 0; t < T; ++t) {
                    for (int j = 0; j < k_used; ++j) {
                        const int eid = vs_rids_[t * k_used + j];
                        if (eid < 0 || eid >= n_exp) continue;
                        const bool hot = lw.hot_slot[eid] >= 0;
                        const int key = (eid << 5) | (hot ? 16 : 0) |
                                        experts.splits.split_class[hot ? tok_khot[t] : tok_kcold[t]];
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
                    const int sgu = experts.splits.gu[cnt];
                    const int sdn = experts.splits.down[cnt];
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
                if (routing.grouped) {
                    auto cscratch = reinterpret_cast<_Float16*>(vc_inter_);
                    hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_tok),
                        to_d1(sh_gcold_grp), to_d1(sh_gcold_sgu), gc, pc, gc_smax_gu,
                        FFN, reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16)),
                        cscratch, hs, T, exl3_low_rates_only_, nullptr, nullptr, 0, exl3_mixed_format_);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_grouped_down_weighted(
                            to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_grp),
                            to_d1(sh_gcold_sdn), gc, pc, gc_smax_dn, H, cscratch,
                            to_d1(sh_gcold_tpair), v_to_d1(vs_rw_), T, k_used,
                            to_d1(sh_cold_out), hs, exl3_low_rates_only_, nullptr, 0, exl3_mixed_format_);
                    if (!gpu_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                } else {
                    auto cscratch = reinterpret_cast<_Float16*>(h8060_inter_);
                    for (int t = 0; t < T; ++t) {
                        if (!tok_kcold[t]) continue;
                        hipError_t st = launch_exl3_moe_gate_up_swiglu(
                            to_d1(sh_cold_e + t * k_used), tok_kcold[t], FFN,
                            reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16) + size_t(t) * H), cscratch, hs, exl3_low_rates_only_, exl3_mixed_format_);
                        if (st == hipSuccess)
                            st = launch_exl3_moe_down_weighted(
                                to_d1(sh_cold_e + t * k_used), tok_kcold[t], H, cscratch,
                                to_d1(sh_cold_w + t * k_used), to_d1(sh_cold_out) + size_t(t) * H, hs, exl3_low_rates_only_, exl3_mixed_format_);
                        if (!gpu_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                    }
                }
                hipSetDevice(rt_.primary().id);
            }

            // R9700 Hot Experts (grouped fused kernels — one launch per stage)
            if (n_hot_t > 0) {
                if (routing.grouped) {
                    auto hscratch = reinterpret_cast<_Float16*>(vb_hot_inter_);
                    hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                        to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_tok),
                        to_d0(sh_ghot_grp), to_d0(sh_ghot_sgu), gh, ph, gh_smax_gu,
                        FFN, reinterpret_cast<const _Float16*>(vb_xfp16_),
                        hscratch, ps, T, exl3_low_rates_only_, nullptr, nullptr, 0, exl3_mixed_format_);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_grouped_down_weighted(
                            to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_grp),
                            to_d0(sh_ghot_sdn), gh, ph, gh_smax_dn, H, hscratch,
                            to_d0(sh_ghot_tpair), v_to_d0(vs_rw_), T, k_used,
                            vb_hot_out_, ps, exl3_low_rates_only_, nullptr, 0, exl3_mixed_format_);
                    if (!gpu_status(st, err)) return false;
                } else {
                    auto hscratch = reinterpret_cast<_Float16*>(d_hot_inter_);
                    for (int t = 0; t < T; ++t) {
                        if (!tok_khot[t]) continue;
                        hipError_t st = launch_exl3_moe_gate_up_swiglu(
                            to_d0(sh_hot_e + t * k_used), tok_khot[t], FFN,
                            reinterpret_cast<const _Float16*>(vb_xfp16_ + size_t(t) * H), hscratch, ps, exl3_low_rates_only_, exl3_mixed_format_);
                        if (st == hipSuccess)
                            st = launch_exl3_moe_down_weighted(
                                to_d0(sh_hot_e + t * k_used), tok_khot[t], H, hscratch,
                                to_d0(sh_hot_w + t * k_used), vb_hot_out_ + size_t(t) * H, ps, exl3_low_rates_only_, exl3_mixed_format_);
                        if (!gpu_status(st, err)) return false;
                    }
                }
            }

            if (n_cold_t > 0 && !gpu_status(hipStreamSynchronize(hs), err)) return false;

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
        }
        if (!gpu_status(dbg_dump_r("lin", l, "ffn", vb_R_, T, hc_dim, ps), err)) return false;
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, dslot, spec_tap_count(), ps);
            }
        }
    }

    // Final HC collapse -> LM Head -> Argmax (batched, bit-identical kernels)
    if (!gpu_status(hipMemcpyAsync(v_R_out_, vb_R_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    dense_mm(w_out_hc_down_, vb_xn_, vb_lo_,     hc_lr,  hc_dim);
    kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
    dense_mm(w_out_hc_up_,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
    kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
    kernels::launch_f32_to_fp16_batch(vb_mixed_, e_x, T * H, ps);
    if (!record_verify_head(e_x, e_xr, T, H, v_to_d0(vs_preds_), ps, err)) return false;
    if (!gpu_status(wait_verify_batch(ps, ev_primary_, false), err)) return false;

    if (device_groups) {
        for (int l = 0; l < n_layers; ++l) {
            tally_verify_routes(std::span(expert_counts_).subspan(size_t(l) * n_exp, n_exp),
                                {routes + size_t(l) * route_stride, route_stride});
        }
    }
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

bool UkaEngine::rollback_verified_state(int pos0, int n_keep, const int32_t ple_prev_snap[2], const std::vector<int32_t>& toks, hipStream_t ps, std::string& err) {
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
        if (!gpu_status(hipEventRecord(ev_gdn_pre_, ps), err)) return false;
        if (!gpu_status(hipStreamWaitEvent(cs, ev_gdn_pre_, 0), err)) return false;
    }

    // Device work only (host PLE token history is restored separately). The
    // legacy MIX1 decode-order path issues ~(2 + 3 * n_keep) launches per GDN
    // layer with fixed pointers, so it is captured once per n_keep and
    // replayed as one graph: identical kernels and order, no launch overhead.
    auto enqueue = [&] {
        // 1. Restore PLE history + replay n_keep steps
        if (!gpu_status(hipMemcpyAsync(ple_hist_dev_, ple_hist_snap_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, cs), err)) return false;
        for (int t = 0; !cfg.disable_ple && t < n_keep; ++t) {
            kernels::launch_ple_history_advance(ple_hist_dev_, v_ple_norm_ + size_t(t) * hc_dim, hc_dim, cs);
        }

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
                if (!gpu_status(hipMemcpyAsync(gdn_conv_state_[l], gdn_conv_snap_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, cs), err)) return false;
                if (!gpu_status(hipMemcpyAsync(gdn_state_[l], gdn_state_snap_[l],
                               size_t(S) * h_v * S * sizeof(float),
                               hipMemcpyDeviceToDevice, cs), err)) return false;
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
                    if (mix_) launch_exl3_expand_qk(packed, exl3_qk_, h_k, h_v, S, cs);
                    kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out,
                        mix_ ? exl3_qk_ : packed, mix_ ? exl3_qk_ + S * h_v : packed + qk,
                        packed + 2 * qk, v_gdn_gate_[l] + size_t(t) * h_v, v_gdn_beta_[l] + size_t(t) * h_v,
                        vb_z_, static_cast<const float*>(lw.ssm_norm.ptr), vb_y_, mix_ ? h_v : h_k, h_v, S, eps, cs);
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
        return true;
    };

    const bool graphable = !pooled && !exl3_ && mix_ && use_gguf_decode_order() &&
        n_keep >= 1 && n_keep <= kMaxVerifyT && !rollback_graph_off_;
    if (graphable) {
        const RollbackGraphKey key{ple_hist_dev_, v_ple_norm_, exl3_qk_, vb_z_, vb_y_, vb_h_};
        auto& g = rollback_graphs_[n_keep];
        if (g.exec && !(g.key == key)) { hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        if (!g.exec && !g.failed) {
            hipGraph_t graph = nullptr;
            hipError_t st = hipStreamBeginCapture(cs, hipStreamCaptureModeRelaxed);
            if (st == hipSuccess) {
                const bool recorded = enqueue();
                st = hipStreamEndCapture(cs, &graph);
                if (!recorded) {
                    if (graph) hipGraphDestroy(graph);
                    return false;
                }
            }
            if (st == hipSuccess) st = hipGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0);
            if (graph) hipGraphDestroy(graph);
            if (st == hipSuccess) {
                upload_graph_exec(g.exec, cs);
                g.key = key;
            } else {
                if (g.exec) hipGraphExecDestroy(g.exec);
                g.exec = nullptr;
                g.failed = true;
                (void)hipGetLastError();
            }
        }
        if (g.exec) {
            if (!gpu_status(hipGraphLaunch(g.exec, cs), err)) return false;
        } else if (!enqueue()) return false;
    } else if (!enqueue()) {
        return false;
    }
    restore_ple_token_history(ple_prev_, ple_prev_snap, toks, n_keep);
    if (pooled) {
        if (!gpu_status(hipEventRecord(ev_gdn_commit_, cs), err)) return false;
        // The scratch slot now holds the committed state: flip so the next
        // verify/decode sees it as the new base. GDN work on other streams
        // gates on ev_gdn_commit_ via gdn_commit_wait().
        gdn_parity_ ^= 1;
    }
    cur_pos_ = pos0 + n_keep;
    return true;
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
