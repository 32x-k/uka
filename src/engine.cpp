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
    if (abc_mode_ != DflashAbcMode::Off) {
        std::fprintf(stderr, "[uka-abc] context rebuilds=%d reuses=%d refresh_tokens=%d hidden_cache=%d kv_cache=%d\n",
                     abc_rebuild_count_, abc_reuse_count_, abc_refresh_tokens_,
                     abc_hidden_cache_enabled_ ? 1 : 0, abc_kv_cache_enabled_ ? 1 : 0);
    }
    unload();
}

std::string UkaEngine::hcp_summary() const {
    return hcp_ ? hcp_->summary() : std::string();
}

bool UkaEngine::hcp_active() const { return hcp_ && hcp_->active(); }

void UkaEngine::hcp_observe_decode(int pos) {
    // The context a plan has to cover is the KV length it reads, which is one
    // past the position being written; `bucket(0)` is not a key, and a prefill
    // that starts at position zero would otherwise fault on every run.
    if (hcp_) hcp_->observe({engine::hcp::PlanPhase::Decode, 1u, uint32_t(pos) + 1u});
}

void UkaEngine::hcp_observe_verify(int rows, int pos) {
    if (hcp_)
        hcp_->observe({engine::hcp::PlanPhase::Verify, uint32_t(rows),
                       uint32_t(pos) + uint32_t(rows)});
}

void UkaEngine::hcp_observe_prefill(int rows, int pos) {
    if (hcp_)
        hcp_->observe({engine::hcp::PlanPhase::Prefill, uint32_t(rows),
                       uint32_t(pos) + uint32_t(rows)});
}

std::unique_ptr<engine::hcp::Tx> UkaEngine::hcp_open_verify(int rows, int pos) {
    if (!hcp_ || !hcp_->active()) return nullptr;
    auto tx = std::make_unique<engine::hcp::Tx>(*hcp_, pos, max_seq_ - pos, max_seq_,
                                                max_seq_);
    if (!tx->begin(rows)) return nullptr;
    return tx;
}

void UkaEngine::hcp_note_verify(engine::hcp::Tx& tx, int n_keep, int n_acc) {
    tx.commit(n_keep, n_acc == 0);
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
    if (mix_token_graph_) {
        hipGraphExecDestroy(mix_token_graph_);
        mix_token_graph_ = nullptr;
    }
    mix_token_graph_parity_ = -1;
    mix_single_ib_ = false;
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
    if (mix_input_busy_) {
        hipSetDevice(rt_.primary().id);
        hipStreamSynchronize(rt_.primary_stream());
    }
    if (twx_recall_total_) {
        std::fprintf(stderr, "[uka] Twindex middle Top-K recall: %llu/%llu (%.2f%%), Top-1 agreement: %llu/%llu (%.2f%%)\n",
                     (unsigned long long)twx_recall_hits_, (unsigned long long)twx_recall_total_,
                     100.0 * double(twx_recall_hits_) / double(twx_recall_total_),
                     (unsigned long long)twx_top1_hits_, (unsigned long long)twx_top1_total_,
                     100.0 * double(twx_top1_hits_) / double(twx_top1_total_));
    }
    twx_recall_hits_ = twx_recall_total_ = twx_top1_hits_ = twx_top1_total_ = 0;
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
    if (ev_ple_ready_) {
        hipEventDestroy(ev_ple_ready_);
        ev_ple_ready_ = nullptr;
    }
    free_kvoffload();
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
    if (mix_) {
        model_.cfg_ = {};
        mix_.reset();
        w_token_embd_ = {};
        w_output_ = {};
        ple_hist_dev_ = nullptr;
        exl3_qk_ = nullptr;
    }
    abc_repo_ = nullptr;
    abc_hidden_repo_ = nullptr;
    abc_kv_repo_ = nullptr;
    abc_capacity_rows_ = 0;
    abc_row_elems_ = 0;
    for (void* p : uma_registered_) rt_.unregister_uma_region(p);
    uma_registered_.clear();
    for (void* p : uma_managed_) hipFree(p);
    uma_managed_.clear();
    cold_experts_fallback_.free();
    shared_.free();
    exl3_.reset();
    exl3_low_rates_only_ = true;
    exl3_mixed_format_ = false;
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
    twx_code_cache_.clear();
    twx_mean_cache_.clear();
    twx_model_.reset();
    gpu_failed_ = false;
    mix_path_.clear();
    ple_path_.clear();
    twx_path_.clear();
    twx_enabled_ = false;
    twx_sparse_prefill_ = false;
    twx_m_blocks_ = 1280;
    twx_min_seq_ = 4096;
    d_idx_fused_ = nullptr;
    d_twx_query_ = nullptr;
    d_twx_candidate_scores_ = nullptr;
    d_twx_candidates_ = nullptr;
    d_twx_mean_ = nullptr;
    d_twx_proj_a_ = nullptr;
    d_twx_proj_bt_ = nullptr;
    d_idx_exact_scores_ = nullptr;
    d_idx_exact_tiles_ = nullptr;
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
    d_sample_rows_ = nullptr;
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
    ckpt_live_key_.clear();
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
    mix_input_busy_ = false;
}

void UkaEngine::note_ngram_tokens(const int32_t* tokens, size_t count) {
    if (ngram_branch_enabled_) ngram_branch_.append_tokens(tokens, count);
}

void UkaEngine::reset_state() {
    ckpt_live_key_.clear();
    ckpt_live_had_vision_ = false;
    hipSetDevice(rt_.primary().id);
    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(cfg.block_count);
    // Drain any in-flight async GDN commit before zeroing pool slot 0.
    if (gdn_commit_stream_) hipStreamSynchronize(gdn_commit_stream_);
    gdn_parity_ = 0;
    const auto zero = [this](void* buffer, size_t bytes) {
        if (mix_) hipMemsetAsync(buffer, 0, bytes, rt_.primary_stream());
        else hipMemset(buffer, 0, bytes);
    };
    for (int l = 0; l < n_layers; ++l) {
        if (gdn_state_[l]) {
            zero(gdn_state_[l], size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float));
            zero(gdn_conv_state_[l], size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float));
        }
        if (k_cache_[l]) {
            const size_t bytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(__half);
            // Remote KV rows are never read beyond the committed position, so
            // skipping a multi-GiB coherence-domain zero-fill is state-neutral
            // and keeps 1M startup bounded.
            if (!kv_offload_) {
                zero(k_cache_[l], bytes);
                zero(v_cache_[l], bytes);
            }
        }
        if (k_cache_q8_[l]) {
            const size_t qbytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(int8_t);
            const size_t sbytes = size_t(cfg.head_count_kv) * max_seq_ * (cfg.key_length / 32) * sizeof(__half);
            zero(k_cache_q8_[l], qbytes);
            zero(v_cache_q8_[l], qbytes);
            zero(k_scale_q8_[l], sbytes);
            zero(v_scale_q8_[l], sbytes);
        }
        if (idx_k_cache_[l]) {
            zero(idx_k_cache_[l], size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length * sizeof(__half));
        }
    }
    if (ple_hist_dev_) {
        zero(ple_hist_dev_, size_t(cfg.embedding_length) * cfg.hc_count * 9 * sizeof(float));
    }
    cur_pos_ = 0;
    decode_index_valid_ = true;
    cached_tokens_.clear();
    hist_ops_.clear();
    if (d_tok_hist_) {
        zero(d_tok_hist_, size_t(tok_.vocab_size()) * sizeof(uint32_t));
    }
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
    mtp_.reset();
    dflash2_.reset();
    abc_reset_sequence();
    dfork_.pmi().new_context();
    tree_diag_round_ = 0;
    target_rows_.reset();
    unispec_.reset();
    if (expert_aware_) {
        expert_tracker_.reset();   // routing locality is per-sequence
        expert_pending_.clear();
        expert_step_union_.clear();
    }
    if (suffix_drafter_) suffix_drafter_->reset();
    if (ngram_branch_enabled_) ngram_branch_.reset();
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
