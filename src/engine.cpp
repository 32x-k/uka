#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_draft.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/hot_profile.hpp"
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
#include <fstream>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

UkaEngine::~UkaEngine() {
    unload();
}

void UkaEngine::destroy_graphs() {
    if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    destroy_m1_decode_graphs();
    if (m1_hot_graph_) {
        hipGraphExecDestroy(m1_hot_graph_);
        m1_hot_graph_ = nullptr;
    }
    for (auto& g : pre_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    pre_graphs_.clear();
    for (auto& g : shared_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    shared_graphs_.clear();
    for (auto& g : decode_layer_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    decode_layer_graphs_.clear();
    if (lm_graph_) {
        hipGraphExecDestroy(lm_graph_);
        lm_graph_ = nullptr;
    }
    for (auto& g : pre_sparse_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    pre_sparse_graphs_.clear();
    for (auto& g : pre_sparse_srcs_) {
        if (g) hipGraphDestroy(g);
    }
    pre_sparse_srcs_.clear();
    pre_sparse_nodes_.clear();
    if (ev_primary_) {
        hipEventDestroy(ev_primary_);
        ev_primary_ = nullptr;
    }
    if (ev_tree_build_) {
        hipEventDestroy(ev_tree_build_);
        ev_tree_build_ = nullptr;
    }
    if (ev_tree_hot_) {
        hipEventDestroy(ev_tree_hot_);
        ev_tree_hot_ = nullptr;
    }
    if ((ev_helper_ || ev_tree_cold_ || m1_cold_graph_) && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        if (m1_cold_graph_) {
            hipGraphExecDestroy(m1_cold_graph_);
            m1_cold_graph_ = nullptr;
        }
        if (ev_helper_) {
            hipEventDestroy(ev_helper_);
            ev_helper_ = nullptr;
        }
        if (ev_tree_cold_) {
            hipEventDestroy(ev_tree_cold_);
            ev_tree_cold_ = nullptr;
        }
        hipSetDevice(rt_.primary().id);
    }
    graphs_ready_ = false;
}

void UkaEngine::load_hot_profile(const std::string& path) {
    profile_path_ = path;
    profile_sha256_.clear();
    const size_t n = size_t(model_.config().block_count) * model_.config().expert_count;
    expert_counts_.assign(n, 0);
    std::ifstream f(path, std::ios::binary);
    if (f) {
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
        const size_t take = std::min(bytes.size(), n * sizeof(uint64_t));
        std::memcpy(expert_counts_.data(), bytes.data(), take);
        char hex[65];
        if (dfly2_sha256_hex(bytes.data(), bytes.size(), hex))
            profile_sha256_ = hex;
        std::fprintf(stderr,
                     "[uka] Loaded hot-expert frequency profile: path=%s sha256=%s\n",
                     path.c_str(), profile_sha256_.c_str());
    } else {
        std::fprintf(stderr,
                     "[uka] Hot-expert frequency profile missing: path=%s (zero counts)\n",
                     path.c_str());
    }
}

void UkaEngine::save_hot_profile() const {
    // Learned counts go to profile_save_path_ — NEVER the placement input
    // (profile_path_) unless a human explicitly named it via --save-profile.
    if (!save_profile_ || profile_save_path_.empty() || expert_counts_.empty()) return;
    std::ofstream f(profile_save_path_, std::ios::binary | std::ios::trunc);
    if (f) {
        f.write(reinterpret_cast<const char*>(expert_counts_.data()),
                static_cast<std::streamsize>(expert_counts_.size() * sizeof(uint64_t)));
    }
}

void UkaEngine::unload() {
    free_plain_batch();
    save_hot_profile();
    dfly2_ckpt_.reset();
    dfly2_exporter_.reset();
    dfly2_logit_slab_ = nullptr;  // device slab freed via vram_allocs_
    dfly2_f16_a_ = dfly2_f16_b_ = nullptr;
    if (exl3_prefetch_th_.joinable()) exl3_prefetch_th_.join();
    if (exl3_alloc_th_.joinable()) exl3_alloc_th_.join();
    if (exl3_alloc_host_) {
        hipHostFree(exl3_alloc_host_);
        exl3_alloc_host_ = nullptr;
        exl3_alloc_dev_ = nullptr;
        exl3_alloc_bytes_ = 0;
    }
    for (int b = 0; b < 2; ++b) {
        if (exl3_hstage_ev_[b]) {
            hipEventDestroy(exl3_hstage_ev_[b]);
            exl3_hstage_ev_[b] = nullptr;
        }
        exl3_hstage_[b] = nullptr; // buffer itself freed via exl3_pinned_
        exl3_hstage_used_[b] = false;
    }
    ple_ng8_.reset();
    exl3_dir_.clear();
    exl3_shards_total_ = 0;
    exl3_advised_vmas_.clear();
    if (expert_trace_fp_) {
        std::fclose(expert_trace_fp_);
        expert_trace_fp_ = nullptr;
    }
    destroy_graphs();
    free_verify_scratch();
    free_prefill_scratch();
    mtp_.unload();
    if (tree_draft_stream_) {
        hipStreamDestroy(tree_draft_stream_);
        tree_draft_stream_ = nullptr;
    }
    dflash2_.unload();
    suffix_drafter_.reset();
    vision_.unload();
    if (h8060_inter_ && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipFree(h8060_inter_);
        h8060_inter_ = nullptr;
    }
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        if (repack_tmp_) {
            hipFree(repack_tmp_);
            repack_tmp_ = nullptr;
            repack_tmp_cap_ = 0;
        }
        dfly2_gpu_release(dfly2_gpu_);
        dfly2_gpu_ready_ = false;
        for (void* p : vram_allocs_) hipFree(p);
    }
    vram_allocs_.clear();
    for (void* p : uma_registered_) rt_.unregister_uma_region(p);
    uma_registered_.clear();
    for (void* p : uma_managed_) hipFree(p);
    uma_managed_.clear();
    cold_experts_fallback_.free();
    shared_.free();
    exl3_.reset();
    exl3_low_rates_only_ = true;
    for (auto p : exl3_pinned_) hipHostFree(p);
    exl3_pinned_.clear();
    layers_.clear();
    gdn_state_.clear();
    gdn_conv_state_.clear();
    k_cache_.clear();
    v_cache_.clear();
    k_cache_q8_.clear();
    k_scale_q8_.clear();
    v_cache_q8_.clear();
    v_scale_q8_.clear();
    idx_k_cache_.clear();
    d_ban_mask_ = nullptr;
    h_ban_mask_.clear();
    ban_penalty_ = 0.0f;
    if (h_sample_logits_) {
        hipHostFree(h_sample_logits_);
        h_sample_logits_ = nullptr;
    }
    cached_tokens_.clear();
    hist_ops_.clear();
    d_tok_hist_ = nullptr;
    d_pen_logits_ = nullptr;
    d_hist_ops_ = nullptr;
    free(ple_table_ram_);
    ple_table_ram_ = nullptr;
    ple_table_host_ = nullptr;
    free(exl3_src_bounce_);
    exl3_src_bounce_ = nullptr;
    exl3_src_bounce_cap_ = 0;
    exl3_readers_.clear();
    exl3_direct_use_.clear();
    gguf_readers_.clear();
    gguf_direct_use_.clear();
    ckpt_store_.on_evict({});
    ckpt_store_.clear();
    ckpt_disk_.close();
    ckpt_disk_enabled_ = false;
    ckpt_dflash_file_.clear();
    ckpt_identity_.clear();
    native_head_path_.clear();
    hot_uniform_ = false;
    if (ckpt_stage_) {
        hipHostFree(ckpt_stage_);
        ckpt_stage_ = nullptr;
    }
    native_head_.close();
    model_.close();
    rt_.shutdown();
}

void UkaEngine::reset_state() {
    ckpt_live_had_vision_ = false;
    hipSetDevice(rt_.primary().id);
    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(cfg.block_count);
    // Drain any in-flight async GDN commit before zeroing pool slot 0.
    if (gdn_commit_stream_) hipStreamSynchronize(gdn_commit_stream_);
    gdn_parity_ = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (gdn_state_[l]) {
            hipMemset(gdn_state_[l], 0, size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float));
            hipMemset(gdn_conv_state_[l], 0, size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float));
        }
        if (k_cache_[l]) {
            const size_t bytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(__half);
            hipMemset(k_cache_[l], 0, bytes);
            hipMemset(v_cache_[l], 0, bytes);
        }
        if (k_cache_q8_[l]) {
            const size_t qbytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(int8_t);
            const size_t sbytes = size_t(cfg.head_count_kv) * max_seq_ * (cfg.key_length / 32) * sizeof(__half);
            hipMemset(k_cache_q8_[l], 0, qbytes);
            hipMemset(v_cache_q8_[l], 0, qbytes);
            hipMemset(k_scale_q8_[l], 0, sbytes);
            hipMemset(v_scale_q8_[l], 0, sbytes);
        }
        if (idx_k_cache_[l]) {
            hipMemset(idx_k_cache_[l], 0, size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length * sizeof(__half));
        }
    }
    if (ple_hist_dev_) {
        hipMemset(ple_hist_dev_, 0, size_t(cfg.embedding_length) * cfg.hc_count * 9 * sizeof(float));
    }
    cur_pos_ = 0;
    decode_index_valid_ = true;
    cached_tokens_.clear();
    hist_ops_.clear();
    if (d_tok_hist_) {
        hipMemset(d_tok_hist_, 0, size_t(tok_.vocab_size()) * sizeof(uint32_t));
    }
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
    mtp_.reset();
    dflash2_.reset();
    dfork_.pmi().new_context();
    target_rows_.reset();
    unispec_.reset();
    if (expert_aware_) {
        expert_tracker_.reset();   // routing locality is per-sequence
        expert_pending_.clear();
        expert_step_union_.clear();
    }
    if (suffix_drafter_) suffix_drafter_->reset();
}

bool UkaEngine::clear_runtime_cache(std::string& err) {
    reset_state();
    ckpt_store_.clear();
    if (ckpt_disk_enabled_ && !ckpt_disk_.clear()) {
        err = "failed to remove one or more disk checkpoint entries";
        return false;
    }
    return true;
}

} // namespace uka
