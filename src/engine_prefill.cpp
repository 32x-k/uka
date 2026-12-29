#include "engine_backend.hpp"
#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/prefill_moe_policy.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/tree_evict_lut.hpp"
#include "uka/tree_evict_select.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

// Choose the next prefill chunk in absolute token coordinates. Without a
// protected fixed prefix this is the legacy fixed-size chunker. With one, chunk
// ends are deterministic: the fixed boundary is materialized exactly, and the
// following transitional chunk returns to the global checkpoint-alignment grid.
// Warm and cold runs that share the same boundary therefore use the same batch
// phase after that boundary.
static int prefill_chunk_size(int cur_pos, int remaining, int max_chunk,
                              int fixed_prefix_pos, int alignment) {
    int count = std::min(max_chunk, remaining);
    if (fixed_prefix_pos <= 0 || alignment <= 0) return count;
    int target = cur_pos + count;
    if (fixed_prefix_pos > cur_pos) target = std::min(target, fixed_prefix_pos);
    if (cur_pos % alignment != 0) {
        const int next_aligned = (cur_pos / alignment + 1) * alignment;
        if (next_aligned > cur_pos) target = std::min(target, next_aligned);
    }
    return std::max(1, target - cur_pos);
}

struct PrefillRoutedPair {
    int32_t tok;
    float weight;
    int32_t router_slot;
};

static bool exl3_prefill_supports_fp8(const std::vector<Exl3Expert>& experts) {
    return !experts.empty() && std::all_of(experts.begin(), experts.end(),
        [](const Exl3Expert& e) {
            auto supported = [](const Exl3Matrix& w) {
                return w.cb == Exl3Codebook::MUL1 &&
                    (w.bits_x2() == 4 || w.bits_x2() == 5);
            };
            return supported(e.gate) && supported(e.up) && supported(e.down);
        });
}

// Dense projections of these matrices use the same tiled FP8 K reduction
// at either batch width. Other rates can switch between GEMV and WMMA.
static bool can_join_exl3_rows(const LayerWeights& layer) {
    auto fixed_rate = [](const DeviceTensor& w) {
        return w.matrix.cb == Exl3Codebook::MUL1 && w.matrix.bits_x2() == 12;
    };
    if (!layer.m1_experts || !layer.m1_hot_slot ||
        !fixed_rate(layer.ffn_gate_shexp) || !fixed_rate(layer.ffn_up_shexp) ||
        !fixed_rate(layer.ffn_down_shexp) || !exl3_prefill_supports_fp8(layer.exl3_experts))
        return false;
    if (layer.is_qsa)
        return fixed_rate(layer.attn_k) && fixed_rate(layer.attn_v) &&
               fixed_rate(layer.attn_q) && fixed_rate(layer.attn_output) &&
               (!layer.has_indexer || fixed_rate(layer.idx_q_proj));
    return fixed_rate(layer.attn_qkv) && fixed_rate(layer.attn_gate) && fixed_rate(layer.ssm_out);
}

void UkaEngine::free_prefill_cold_copy() {
    if (!pf_cold_copy_stream_) return;
    hipStreamSynchronize(pf_cold_copy_stream_);
    hipStreamDestroy(pf_cold_copy_stream_);
    pf_cold_copy_stream_ = nullptr;
    for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
        hipEventDestroy(pf_ev_copy_ready_[g]);
        hipEventDestroy(pf_ev_copy_done_[g]);
        pf_ev_copy_ready_[g] = pf_ev_copy_done_[g] = nullptr;
    }
}

void UkaEngine::free_prefill_scratch() {
    PfScratch& S = pf_scr_;
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        destroy_tree_graphs();
        free_prefill_cold_copy();
        if (S.gguf_router_ready) hipEventDestroy(S.gguf_router_ready);
        for (void* p : S.vram) hipFree(p);
    }
    if (rt_.has_helper() && rt_.helper().id >= 0) {
        hipSetDevice(rt_.helper().id);
        if (S.c_inter) hipFree(S.c_inter);
        if (S.c_out_f32) hipFree(S.c_out_f32);
        if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    }
    S.shared.free();
    S.vram.clear();
    S.max_T = 0;
    S.has_dflash = false;
    S.toks = nullptr;
    S.R = S.xn = S.lo = S.gate_hc = S.mixed = nullptr;
    S.bout = S.inj = nullptr;
    S.qkv = S.h = S.z = S.y = nullptr;
    S.alpha = S.beta = S.ggate = nullptr;
    S.qfull = S.kraw = S.vraw = S.attn = nullptr;
    S.qfp16 = S.xfp16 = nullptr;
    S.ple_emb = S.ple_key = S.ple_qry = S.ple_val = nullptr;
    S.ple_g = S.ple_gated = S.ple_norm = nullptr;
    S.rlogits = S.sh_g = S.sh_u = S.sh_out = nullptr;
    S.hot_inter = S.hot_out = S.hot_slot_scratch = nullptr;
    S.hgate_p = S.hup_p = S.hdown_p = nullptr;
    S.hoff = S.htok = S.hslot = nullptr;
    S.hw = nullptr;
    S.htasks = nullptr;
    S.dflash_cap = nullptr;
    S.gguf_router_ready = nullptr;
    S.pfs_d0 = S.pfs_d1 = nullptr;
    S.c_inter = S.c_out_f32 = nullptr;
    S.exl3_x = S.exl3_xr = S.exl3_xr2 = S.exl3_hh = nullptr;
    S.exl3_hu = S.exl3_qkexp = S.exl3_idx = nullptr;
    S.exl3_perm_x = nullptr;
    S.exl3_perm_out = nullptr;
    S.moe_meta = nullptr;
    S.moe_exp = nullptr;
    if (pf_ev_router_[0]) {
        for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
            hipEventDestroy(pf_ev_router_[g]);
            hipEventDestroy(pf_ev_gather_[g]);
            pf_ev_router_[g] = pf_ev_gather_[g] = nullptr;
        }
    }
    if (pf_ev_cold_[0]) {
        if (rt_.has_helper()) hipSetDevice(rt_.helper().id);
        for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
            hipEventDestroy(pf_ev_cold_[g]);
            hipEventDestroy(pf_ev_cold2_[g]);
            if (pf_ev_scat_[g]) hipEventDestroy(pf_ev_scat_[g]);
            pf_ev_cold_[g] = pf_ev_cold2_[g] = pf_ev_scat_[g] = nullptr;
        }
        for (int g = 0; g < 2 * kMaxPrefillCascadeChunks; ++g) {
            if (pf_ev_meta_[g][0]) hipEventDestroy(pf_ev_meta_[g][0]);
            if (pf_ev_meta_[g][1]) hipEventDestroy(pf_ev_meta_[g][1]);
            pf_ev_meta_[g][0] = pf_ev_meta_[g][1] = nullptr;
        }
        if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    }
}

bool UkaEngine::ensure_prefill_scratch(int max_T, std::string& err) {
    constexpr int kWmmaMinM = 8;
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H      = geometry.hidden();
    const int FFN    = geometry.expert_hidden();
    const int hc     = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr  = geometry.hc_rank();
    const int k_used = geometry.experts_per_token();
    const int n_exp  = geometry.experts();
    const size_t max_pairs = size_t(max_T) * k_used;
    const size_t max_tasks = max_pairs / kWmmaMinM + n_exp + 16;
    const bool want_dflash = dflash2_.is_loaded();

    PfScratch& S = pf_scr_;
    if (S.max_T >= max_T && (!want_dflash || S.has_dflash)) return true;
    free_prefill_scratch();

    static const bool gu_fuse = [] {
        const char* e = std::getenv("UKA_EXL3_GU_FUSE");
        return !e || e[0] != '0';
    }();
    const bool want_fused_gu = exl3_ && gu_fuse &&
        rt_.primary().arch.rfind("gfx1201", 0) == 0 &&
        std::any_of(layers_.begin(), layers_.end(), [](const auto& lw) {
            return exl3_prefill_supports_fp8(lw.exl3_experts);
        });
    const bool want_slot_scratch = prefill_wmma_.gguf_stage2;


    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    auto alloc_tmp = [&](auto*& p, size_t cnt) -> bool {
        return alloc_vram(p, cnt, S.vram, err);
    };
    if (!alloc_tmp(S.toks, max_T) ||
        !alloc_tmp(S.R, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.xn, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.lo, size_t(max_T) * hc_lr) ||
        !alloc_tmp(S.gate_hc, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.mixed, size_t(max_T) * H) ||
        !alloc_tmp(S.bout, size_t(max_T) * H) ||
        !alloc_tmp(S.inj, size_t(max_T) * hc) ||
        !alloc_tmp(S.qkv, size_t(max_T) * gdn_width_) ||
        !alloc_tmp(S.h, size_t(max_T) * gdn_width_) ||
        !alloc_tmp(S.z, size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_tmp(S.y, size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_tmp(S.alpha, size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_tmp(S.beta, size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_tmp(S.ggate, size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_tmp(S.qfull, size_t(max_T) * cfg.head_count * 2 * cfg.key_length) ||
        !alloc_tmp(S.qfp16, size_t(max_T) * cfg.head_count * cfg.key_length) ||
        !alloc_tmp(S.kraw, size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
        !alloc_tmp(S.vraw, size_t(max_T) * cfg.head_count_kv * cfg.value_length) ||
        !alloc_tmp(S.attn, size_t(max_T) * cfg.head_count * cfg.value_length) ||
        !alloc_tmp(S.idx_q_raw, size_t(max_T) * cfg.indexer_head_count * cfg.indexer_key_length) ||
        !alloc_tmp(S.idx_k_raw, size_t(max_T) * cfg.indexer_key_length) ||
        (twx_enabled_ && !alloc_tmp(S.idx_qk_raw, size_t(max_T) * cfg.indexer_qk_width())) ||
        !alloc_tmp(S.idx_q_fp16, size_t(max_T) * cfg.indexer_head_count * cfg.indexer_key_length) ||
        !alloc_tmp(S.idx_tile_ids, size_t((max_T + 15) / 16) * kernels::kMaxSparseTiles) ||
        !alloc_tmp(S.idx_tile_cnt, size_t((max_T + 15) / 16)) ||
        !alloc_tmp(S.xfp16, size_t(max_T) * H) ||
        !alloc_tmp(S.ple_emb, size_t(max_T) * H) ||
        !alloc_tmp(S.ple_key, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.ple_qry, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.ple_val, size_t(max_T) * H) ||
        !alloc_tmp(S.ple_g, size_t(max_T) * hc) ||
        !alloc_tmp(S.ple_gated, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.ple_norm, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.rlogits, size_t(max_T) * n_exp) ||
        !alloc_tmp(S.sh_g, size_t(max_T) * FFN) ||
        !alloc_tmp(S.sh_u, size_t(max_T) * FFN) ||
        !alloc_tmp(S.sh_out, size_t(max_T) * H) ||
        !alloc_tmp(S.hot_inter, max_pairs * FFN) ||
        !alloc_tmp(S.hot_out, size_t(max_T) * H) ||
        (want_slot_scratch && !alloc_tmp(S.hot_slot_scratch, max_pairs * size_t(H))) ||
        !alloc_tmp(S.hgate_p, n_exp) ||
        !alloc_tmp(S.hup_p, n_exp) ||
        !alloc_tmp(S.hdown_p, n_exp) ||
        !alloc_tmp(S.hoff, n_exp + 1) ||
        !alloc_tmp(S.htok, max_pairs) ||
        (want_slot_scratch && !alloc_tmp(S.hslot, max_pairs)) ||
        !alloc_tmp(S.hw, max_pairs) ||
        !alloc_tmp(S.htasks, max_tasks) ||
        (want_dflash && !alloc_tmp(S.dflash_cap, size_t(max_T) * size_t(spec_tap_width(H)))) ||
        (exl3_ && (!alloc_tmp(S.exl3_x, size_t(max_T) * cfg.ssm_inner_size) ||
                   !alloc_tmp(S.exl3_xr, max_pairs * cfg.embedding_length) ||
                   // Second rotated-x scratch for the fused gate+up stage.
                   (want_fused_gu && !alloc_tmp(S.exl3_xr2, max_pairs * cfg.embedding_length)) ||
                   !alloc_tmp(S.exl3_hu, max_pairs * cfg.expert_ffn_length) ||
                   !alloc_tmp(S.exl3_hh, max_pairs * cfg.expert_ffn_length) ||
                   !alloc_tmp(S.exl3_qkexp, size_t(max_T) * 3 * cfg.ssm_inner_size) ||
                   !alloc_tmp(S.exl3_idx, size_t(max_T) * (cfg.indexer_head_count + 1) * cfg.indexer_key_length) ||
                   !alloc_tmp(S.exl3_perm_x, max_pairs * cfg.embedding_length) ||
                   !alloc_tmp(S.exl3_perm_out, (max_pairs + size_t(max_T - max_T / 2) * k_used) * cfg.embedding_length) ||
                   // Two parity generations per possible cascade chunk: a
                   // deferred scatter still reads one generation while the
                   // same micro-batch builds next layer's tables (mb*2+parity).
                   !alloc_tmp(S.moe_meta, 2 * size_t(kMaxPrefillCascadeChunks) * size_t(Exl3MoeMeta{
                                  int(max_pairs), max_T,
                                  int(max_pairs) / 16 + n_exp,
                                  n_exp + int(max_pairs) / 64 + 8}.total())) ||
                   !alloc_tmp(S.moe_exp, n_exp) ||
                   !alloc_tmp(S.moe_scratch, std::max(
                       n_exp + size_t(max_T) + 17 * n_exp + max_pairs,
                       size_t(n_exp) * 32 + 7 * max_pairs + 8))))) {
        free_prefill_scratch();
        return false;
    }
    // Shared pinned exchange buffer for batched MoE (X_fp16, cold_out_fp16, router ids/weights, cold metadata)
    const size_t pf_shared_bytes = 288 * 1024 * 1024; // ~272 MiB for up to T=4096 chunk
    if (!S.shared.alloc(pf_shared_bytes, err)) { free_prefill_scratch(); return false; }
    if (!gpu_status(hipHostGetDevicePointer(&S.pfs_d0, S.shared.host_ptr, 0), err)) {
        free_prefill_scratch();
        return false;
    }
    if (rt_.has_helper()) {
        if (!gpu_status(hipSetDevice(rt_.helper().id), err) ||
            !gpu_status(hipHostGetDevicePointer(&S.pfs_d1, S.shared.host_ptr, 0), err)) {
            free_prefill_scratch();
            return false;
        }
        if (hipMalloc(&S.c_inter, max_pairs * FFN * sizeof(float)) != hipSuccess ||
            hipMalloc(&S.c_out_f32, size_t(max_T) * H * sizeof(float)) != hipSuccess) {
            hipSetDevice(rt_.primary().id);
            err = "OOM allocating 8060S chunk scratch";
            free_prefill_scratch();
            return false;
        }
        alloc_fill_memset(S.c_inter, max_pairs * FFN * sizeof(float), "c_inter");
        alloc_fill_memset(S.c_out_f32, size_t(max_T) * H * sizeof(float), "c_out");
        alloc_log(S.c_inter, max_pairs * FFN * sizeof(float), "c_inter");
        alloc_log(S.c_out_f32, size_t(max_T) * H * sizeof(float), "c_out_f32");
        if (!gpu_status(hipSetDevice(rt_.primary().id), err)) {
            free_prefill_scratch();
            return false;
        }
    }
    S.max_T = max_T;
    S.has_dflash = want_dflash;
    return true;
}

bool UkaEngine::warm_prefill_scratch(std::string& err) {
    if (mix_) return verify_ready_ || init_verify_scratch(0, err);
    if (exl3_) return ensure_prefill_scratch(512, err);
    const int kMaxChunk = (max_seq_ <= 65536) ? 4096 : 1024;
    return ensure_prefill_scratch(kMaxChunk, err);
}

bool UkaEngine::inject_vision(const std::vector<VisionInjection>& inputs, int offset, int rows, int width,
                              int hc, float* staging, float* residual, hipStream_t stream, std::string& err) {
    return visit_injections(inputs, offset, rows, width,
        [&](int dst, std::span<const float> data, std::span<const Position3D>) {
            if (!gpu_status(hipMemcpyAsync(staging, data.data(), data.size_bytes(),
                                           hipMemcpyHostToDevice, stream), err)) return false;
            kernels::launch_embed_override_hc(staging, residual, dst, int(data.size() / width), width, hc, stream);
            return gpu_status(hipGetLastError(), err);
        });
}

bool UkaEngine::prefill_tokens(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err,
                               const std::vector<VisionInjection>* vis_injs,
                               int fixed_prefix_pos,
                               const std::vector<int>* branch_points) {
    if (!require_valid_state(err)) return false;
    if (ckpt_disk_enabled_ && vis_injs && !vis_injs->empty()) ckpt_live_had_vision_ = true;
    if (token_ids.empty()) {
        err = "Empty prompt";
        return false;
    }
    const int n_tot = static_cast<int>(token_ids.size());
    if (vis_injs && !vis_injs->empty() &&
        (!valid_injections(*vis_injs, n_tot, model_.config().embedding_length) ||
         std::ranges::any_of(token_ids, [&](int32_t id) { return id < 0 || uint32_t(id) >= tok_.vocab_size(); }))) {
        err = "Invalid multimodal embedding shape, range or token";
        return false;
    }
    // The first suffix token completes the last prefix MTP row. A branch
    // may have a different successor from the one used during initial prefill.
    if (mtp_.is_loaded() && cur_pos_ > 0 && n_tot <= max_seq_ - cur_pos_ &&
        !mtp_.prefill_kv_batch(token_ids.data(), d_R_, cur_pos_ - 1, 1, rt_.primary_stream(), err))
        return false;
    report_prefill_progress(0, n_tot);
    if (mix_) {
        return prefill_mix(token_ids, next_token, err, fixed_prefix_pos, branch_points, vis_injs);
    }
    // Keep the batch plan unchanged. The generated assistant suffix may
    // disappear on re-render, so choose the last grid point at or before
    // the header, even if the suffix crosses an alignment boundary.
    const int stable_end = branch_points && !branch_points->empty()
        ? branch_points->back() : cur_pos_ + n_tot;
    if (exl3_) {
        if (token_ids.size() > size_t(max_seq_ - cur_pos_)) { err = "Prompt exceeds context"; return false; }
        return prefill_tokens_exl3(token_ids, next_token, err, fixed_prefix_pos, stable_end, vis_injs);
    }
    if (token_ids.size() == 1 && (!vis_injs || vis_injs->empty())) {
        if (!forward_token(token_ids[0], next_token, err)) return false;
        maybe_save_aligned_prefill_checkpoint(cur_pos_, false, fixed_prefix_pos);
        report_prefill_progress(1, 1);
        return true;
    }
    if (cur_pos_ + static_cast<int>(token_ids.size()) > max_seq_) {
        err = "Prompt exceeds max_seq (" + std::to_string(max_seq_) + ")";
        return false;
    }
    if (!abc_begin_prefill(token_ids, cur_pos_, err)) return false;

    const auto& cfg = model_.config();
    const auto rope = cfg.rope_params();
    const ModelGeometry geometry(cfg);
    const int H      = geometry.hidden();
    const int FFN    = geometry.expert_hidden();
    const int hc     = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr  = geometry.hc_rank();
    const int k_used = geometry.experts_per_token();
    const int n_exp  = geometry.experts();
    const int n_layers = static_cast<int>(cfg.block_count);
    const float eps  = cfg.rms_eps;
    const int kMaxChunk = (max_seq_ <= 65536) ? 4096 : 1024;
    constexpr int kWmmaMinM = 8;
    constexpr int kWmmaTaskM = 64;

    const int max_T = std::min(kMaxChunk, n_tot);
    const int abs_end_pos = cur_pos_ + n_tot;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    if (!gdn_commit_wait(ps, err)) return false;

    // Persistent chunk scratch on R9700 VRAM + pinned shared buffer (~1.7 GiB at T=4096).
    // Allocated once (warm_prefill_scratch at load, else lazily here) and reused across calls;
    // re-allocating per request costs ~10 s.
    if (!ensure_prefill_scratch(max_T, err)) return false;
    PfScratch& S = pf_scr_;
    const size_t max_pairs = size_t(max_T) * k_used;
    const size_t max_tasks = max_pairs / kWmmaMinM + n_exp + 16;

    int32_t* b_toks = S.toks;
    float *b_R = S.R, *b_xn = S.xn, *b_lo = S.lo, *b_gate_hc = S.gate_hc, *b_mixed = S.mixed;
    float *b_bout = S.bout, *b_inj = S.inj;
    float *b_qkv = S.qkv, *b_h = S.h, *b_z = S.z, *b_y = S.y;
    float *b_alpha = S.alpha, *b_beta = S.beta, *b_ggate = S.ggate;
    float *b_qfull = S.qfull, *b_kraw = S.kraw, *b_vraw = S.vraw, *b_attn = S.attn;
    __half *b_qfp16 = S.qfp16, *b_xfp16 = S.xfp16;
    float *b_ple_emb = S.ple_emb, *b_ple_key = S.ple_key, *b_ple_qry = S.ple_qry, *b_ple_val = S.ple_val;
    float *b_ple_g = S.ple_g, *b_ple_gated = S.ple_gated, *b_ple_norm = S.ple_norm;
    float *b_rlogits = S.rlogits, *b_sh_g = S.sh_g, *b_sh_u = S.sh_u, *b_sh_out = S.sh_out;
    float *b_hot_inter = S.hot_inter, *b_hot_out = S.hot_out, *b_hot_slot_scratch = S.hot_slot_scratch;
    const void **b_hgate_p = S.hgate_p, **b_hup_p = S.hup_p, **b_hdown_p = S.hdown_p;
    int32_t *b_hoff = S.hoff, *b_htok = S.htok, *b_hslot = S.hslot;
    float *b_hw = S.hw;
    kernels::MoeWmmaTask* b_htasks = S.htasks;
    float* b_dflash_cap = S.dflash_cap;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;
    float *c_inter = S.c_inter, *c_out_f32 = S.c_out_f32;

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

    __half*  sh_x_fp16     = static_cast<__half*>(ptake(size_t(max_T) * H * sizeof(__half)));
    __half*  sh_cold_fp16  = static_cast<__half*>(ptake(size_t(max_T) * H * sizeof(__half)));
    int32_t* sh_rids       = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*   sh_rw         = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    const void** sh_cgate  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_cup    = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_cdown  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    int32_t* sh_coff       = static_cast<int32_t*>(ptake(size_t(n_exp + 1) * sizeof(int32_t)));
    int32_t* sh_ctok       = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*   sh_cw         = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    kernels::MoeWmmaTask* sh_ctasks = static_cast<kernels::MoeWmmaTask*>(ptake(max_tasks * sizeof(kernels::MoeWmmaTask)));
    kernels::MoeWmmaPairTask* sh_cptasks = static_cast<kernels::MoeWmmaPairTask*>(ptake(max_tasks * sizeof(kernels::MoeWmmaPairTask)));
    const void** sh_hgate  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_hup    = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_hdown  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    int32_t* sh_hoff       = static_cast<int32_t*>(ptake(size_t(n_exp + 1) * sizeof(int32_t)));
    int32_t* sh_htok       = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t* sh_hslot      = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*   sh_hw         = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    kernels::MoeWmmaTask* sh_htasks = static_cast<kernels::MoeWmmaTask*>(ptake(max_tasks * sizeof(kernels::MoeWmmaTask)));
    float*   sh_ple_host   = static_cast<float*>(ptake(size_t(max_T) * H * sizeof(float)));

    std::vector<std::vector<PrefillRoutedPair>> buckets(n_exp);
    std::vector<kernels::MoeWmmaTask> ctails;
    ctails.reserve(n_exp);

    const bool prof = prof_enabled();
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pf_hc1 = 0, pf_gdn = 0, pf_qsa = 0, pf_hc2_rt = 0, pf_moe_r97 = 0, pf_moe_cold = 0;
    long long pf_cold_pairs = 0, pf_cold_groups = 0, pf_cold_tasks = 0, pf_hot_pairs = 0, pf_hot_groups = 0;
    long long pf_ct_le32 = 0, pf_ct_gt32 = 0, pf_csmall_g = 0, pf_csmall_p = 0, pf_ct_pack = 0;

    // Last-layer MoE pruning: only the final chunk's last row feeds lm_head, so with
    // no drafter (DFlash2/MTP capture all-token hidden states) the last layer's
    // MoE/FFN half is run for that single row only. Attention, KV/GDN state and
    // PLE history updates still run for all T tokens.
    static const bool ll_prune_enabled = []() {
        const char* e = std::getenv("UKA_NO_LAST_LAYER_PRUNE");
        return !(e && e[0] == '1');
    }();
    // DFly2 export needs the true final hidden of every token: last-layer MoE
    // pruning must stay off while exporting.
    const bool ll_prune = ll_prune_enabled && !dflash2_.is_loaded() && !mtp_.is_loaded() && !dfly2_exporter_;

    int chunk_len = 0;
    for (int offset = 0; offset < n_tot; offset += chunk_len) {
        chunk_len = prefill_chunk_size(cur_pos_, n_tot - offset, kMaxChunk,
                                       fixed_prefix_pos, prefill_checkpoint_alignment());
        const int T = chunk_len;
        const int pos0 = cur_pos_;
        hcp_observe_prefill(T, pos0);
        if (dfly2_exporter_) for (auto& v : dfly2_tile_segs_) v.clear();

        // DFlash2 Context-KV optimization: only positions >= this floor can
        // survive in the 2048-token ring, so captures/commits below it are dead
        // work (UKA_NO_DFLASH_OPT=1 -> INT32_MIN restores the legacy path).
        const int dflash_win_floor = (b_dflash_cap && dflash2_.opt_enabled() && !abc_active())
            ? pos0 + (n_tot - offset) - DFlash2Drafter::kSlidingWindow
            : INT32_MIN;

        // Precompute PLE embeddings for all T tokens on CPU
        if (!compute_ple_batch(std::span(token_ids).subspan(offset, T), sh_ple_host, err)) return false;
        hipMemcpyAsync(b_ple_emb, sh_ple_host, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
        hipMemcpyAsync(b_toks, token_ids.data() + offset, size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, ps);

        // 1. Batched Embedding -> b_R[T, hc, H]
        if (w_token_embd_.type == TensorType::Q5_K) kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, b_toks, b_R, T, H, hc, ps);
        else kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, b_toks, b_R, T, H, hc, ps);

        if (vis_injs && !vis_injs->empty() &&
            !inject_vision(*vis_injs, offset, T, H, hc, b_bout, b_R, ps, err)) return false;

        // 2. 48 Layers (with optional ASAP dual micro-batch A/B pipeline to hide 8060S Cold MoE behind R9700 Attn/GDN!)
        static const bool asap_enabled = []() {
            const char* e = std::getenv("UKA_ASAP_PIPE");
            return !(e && e[0] == '0');
        }();
        const bool use_asap = asap_enabled && rt_.has_helper() && (T >= 64) && !prof;
        const int n_mb = use_asap ? 2 : 1;
        const int mb_T_arr[2]   = { use_asap ? (T / 2) : T, use_asap ? (T - T / 2) : 0 };
        const int mb_off_arr[2] = { 0, mb_T_arr[0] };

        struct PendingCold {
            bool active = false;
            int layer = -1;
            int off = 0;
            int T = 0;
            bool has_cold = false;
        };
        PendingCold pending_cold{};

        auto finish_pending_cold = [&]() {
            if (!pending_cold.active) return;
            const int pl   = pending_cold.layer;
            const int poff = pending_cold.off;
            const int pT   = pending_cold.T;
            float* p_R      = b_R + size_t(poff) * hc_dim;
            float* p_sh_out = b_sh_out + size_t(poff) * H;
            float* p_inj    = b_inj + size_t(poff) * hc;
            if (pending_cold.has_cold) {
                hipStreamSynchronize(hs);
                int8_t* sh_cold_q8 = reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(poff) * H;
                __half* sh_cold_sc = reinterpret_cast<__half*>(reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(max_T) * H) + size_t(poff) * (H / 32);
                kernels::launch_q8_32_add_to_fp32(p_sh_out, to_d0(sh_cold_q8), to_d0(sh_cold_sc), pT * H, ps);
            }
            kernels::launch_gr_write_batch(p_R, p_sh_out, p_inj, pT, H, hc, ps);
            if (b_dflash_cap) {
                const int dslot = dflash2_.tap_slot_for_layer(pl);
                if (dslot >= 0) {
                    const int rskip = DFlash2Drafter::window_tail_skip(pT, pos0 + poff, dflash_win_floor);
                    if (rskip < pT) {
                        kernels::launch_dflash2_stream_mean(p_R + size_t(rskip) * hc_dim,
                                                            b_dflash_cap + size_t(poff + rskip) * size_t(spec_tap_width(H)),
                                                            pT - rskip, H, dslot, spec_tap_count(), ps);
                    }
                }
            }
            pending_cold.active = false;
        };

        const bool last_chunk = (offset + T >= n_tot);
        const int progress_units_total = n_layers * n_mb;
        auto report_mb_progress = [&](int layer, int mb) {
            const int units = layer * n_mb + mb + 1;
            report_prefill_progress(offset + static_cast<int>((int64_t(T) * units) / progress_units_total), n_tot);
        };

        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[l];
            const bool prune_l = ll_prune && (l == n_layers - 1);
            const bool all_experts_resident = prefill_all_experts_resident(lw.hot_slot, n_exp);
            if (all_experts_resident && !S.gguf_router_ready) {
                const auto status = hipEventCreateWithFlags(
                    &S.gguf_router_ready, hipEventDisableTiming | hipEventReleaseToSystem);
                if (status != hipSuccess) {
                    err = std::string("GGUF prefill router event creation: ") + hipGetErrorString(status);
                    return false;
                }
            }

            if (lw.has_ple) {
                // PLE uses sequential ple_hist_dev_ across all T tokens; flush pending cold before modifying b_R
                finish_pending_cold();
                project_dense_rows(lw.ple_key, b_ple_emb, b_ple_key, T, hc_dim, H, ps);
                project_dense_rows(lw.ple_value, b_ple_emb, b_ple_val, T, H,      H, ps);
                kernels::launch_ple_postops_batch(
                    b_R, b_ple_key, b_ple_qry, b_ple_val, b_ple_g, b_ple_gated, b_ple_norm, ple_hist_dev_,
                    static_cast<const float*>(lw.ple_norm_key.ptr),
                    static_cast<const float*>(lw.ple_norm_query.ptr),
                    static_cast<const float*>(lw.ple_norm_conv.ptr),
                    static_cast<const float*>(lw.ple_conv1d.ptr),
                    T, H, hc, eps, ps);
            }

            for (int mb = 0; mb < n_mb; ++mb) {
                const int m_off  = mb_off_arr[mb];
                const int mT     = mb_T_arr[mb];
                const int m_pos0 = pos0 + m_off;
                float* m_R       = b_R + size_t(m_off) * hc_dim;
                float* m_inj     = b_inj + size_t(m_off) * hc;

            double t0 = prof ? now_ms() : 0.0;
            // Half 1: HC read -> GDN or QSA -> HC write
            kernels::launch_rms_norm_grouped(m_R, static_cast<const float*>(lw.hc_attn_norm.ptr), b_xn, H, mT * hc, hc, eps, ps);
            project_dense_rows(lw.hc_attn_down, b_xn, b_lo,      mT, hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu_batch(b_lo, mT, hc_lr, hc, ps);
            project_dense_rows(lw.hc_attn_up, b_lo, b_gate_hc, mT, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, mT, H, hc, ps);
            project_dense_rows(lw.hc_attn_inject, b_xn, m_inj,     mT, hc,     hc_dim, ps);
            double t1 = 0.0;
            if (prof) { hipStreamSynchronize(ps); t1 = now_ms(); pf_hc1 += t1 - t0; }

            if (lw.is_qsa) {
                const int n_head = static_cast<int>(cfg.head_count);
                const int n_kv   = static_cast<int>(cfg.head_count_kv);
                const int hd     = geometry.attention_head_dim();
                project_dense_rows(lw.attn_k, b_mixed, b_kraw,  mT, n_kv * hd,       H, ps);
                project_dense_rows(lw.attn_v, b_mixed, b_vraw,  mT, n_kv * hd,       H, ps);
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_batch_q8(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                    k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                    mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                    m_pos0, max_seq_, rope, eps, ps);
                    project_dense_rows(lw.attn_q, b_mixed, b_qfull, mT, n_head * 2 * hd, H, ps);
                    kernels::launch_qsa_q_norm_rope_batch(b_qfull, static_cast<const float*>(lw.attn_q_norm.ptr), b_qfp16,
                                                          mT, n_head, hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                    static const bool sparse_enabled = []() {
                        const char* e = std::getenv("UKA_QSA_SPARSE");
                        return !(e && e[0] == '0');
                    }();
                    const bool use_idx = sparse_enabled && lw.has_indexer && idx_k_cache_[l] != nullptr;
                    if (use_idx) {
                        const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                        const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                        if (mix_) {
                            project_dense_rows(lw.idx_q_proj, b_mixed, S.idx_qk_raw, mT,
                                               static_cast<int>(cfg.indexer_qk_width()), H, ps);
                            hipMemcpy2DAsync(S.idx_k_raw, size_t(idx_hd) * 4,
                                             S.idx_qk_raw + idx_nh * idx_hd,
                                             size_t(idx_nh + 1) * idx_hd * 4,
                                             size_t(idx_hd) * 4, mT, hipMemcpyDeviceToDevice, ps);
                        } else {
                            project_dense_rows(lw.idx_k_proj, b_mixed, S.idx_k_raw, mT, idx_hd, H, ps);
                        }
                        kernels::launch_qsa_idx_k_norm_rope_pool_batch(
                            S.idx_k_raw, static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                            mT, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                        if (twx_enabled_) {
                            const int qi = int((uint32_t(l) + 1) / cfg.full_attention_interval) - 1;
                            append_twx(l, qi, m_pos0 >> 2, (mT + 3) / 4, ps);
                        }
                    }
                    const int max_kv_chunk = m_pos0 + mT;
                    const int idx_budget   = static_cast<int>(cfg.indexer_top_k);
                    if (use_idx && max_kv_chunk > idx_budget) {
                        const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                        const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                        if (mix_) {
                            hipMemcpy2DAsync(S.idx_q_raw, size_t(idx_nh) * idx_hd * 4,
                                             S.idx_qk_raw, size_t(idx_nh + 1) * idx_hd * 4,
                                             size_t(idx_nh) * idx_hd * 4, mT, hipMemcpyDeviceToDevice, ps);
                        } else {
                            project_dense_rows(lw.idx_q_proj, b_mixed, S.idx_q_raw, mT, idx_nh * idx_hd, H, ps);
                        }
                        kernels::launch_qsa_idx_q_norm_rope_batch(
                            S.idx_q_raw, static_cast<const float*>(lw.idx_q_norm.ptr), S.idx_q_fp16,
                            mT, idx_nh, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                        const int top_k_tiles = idx_budget / 32; // 2048 / 32 = 64 tiles
                        kernels::launch_qsa_idx_select_tiles(
                            S.idx_q_fp16, idx_k_cache_[l], S.idx_tile_ids, S.idx_tile_cnt,
                            mT, m_pos0, top_k_tiles, 8, 32, kernels::kMaxSparseTiles, ps);
                        if (dfly2_exporter_) {
                            const int slot = dfly2_pair_slot(l);
                            if (slot >= 0 &&
                                !dfly2_stage_prefill_tiles(slot, m_off, S.idx_tile_ids, S.idx_tile_cnt,
                                                           (mT + 15) / 16, ps, err)) {
                                return false;
                            }
                        }
                        kernels::launch_qsa_prefill_attn_gated_q8_sparse(
                            b_qfp16, b_qfull,
                            k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                            S.idx_tile_ids, S.idx_tile_cnt, kernels::kMaxSparseTiles,
                            b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                    } else {
                        kernels::launch_qsa_prefill_attn_gated_q8(b_qfp16, b_qfull,
                                                                  k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                  b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                    }
                } else {
                    kernels::launch_qsa_k_norm_rope_append_batch(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                 k_cache_[l], v_cache_[l], mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                 m_pos0, max_seq_, rope, eps, ps);
                    project_dense_rows(lw.attn_q, b_mixed, b_qfull, mT, n_head * 2 * hd, H, ps);
                    kernels::launch_qsa_q_norm_rope_batch(b_qfull, static_cast<const float*>(lw.attn_q_norm.ptr), b_qfp16,
                                                          mT, n_head, hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                    if ((twx_enabled_ || kv_offload_ || kv_fp16_index_env_enabled()) && lw.has_indexer && idx_k_cache_[l]) {
                        const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                        const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                        project_dense_rows(lw.idx_q_proj, b_mixed, S.idx_qk_raw, mT,
                                           static_cast<int>(cfg.indexer_qk_width()), H, ps);
                        hipMemcpy2DAsync(S.idx_k_raw, size_t(idx_hd) * 4,
                                         S.idx_qk_raw + idx_nh * idx_hd,
                                         size_t(idx_nh + 1) * idx_hd * 4,
                                         size_t(idx_hd) * 4, mT, hipMemcpyDeviceToDevice, ps);
                        kernels::launch_qsa_idx_k_norm_rope_pool_batch(
                            S.idx_k_raw, static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                            mT, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                        if (twx_enabled_) {
                            const int qi = int((uint32_t(l) + 1) / cfg.full_attention_interval) - 1;
                            append_twx(l, qi, m_pos0 >> 2, (mT + 3) / 4, ps);
                        }
                    }
                    kernels::launch_qsa_prefill_attn_gated(b_qfp16, b_qfull, k_cache_[l], v_cache_[l], b_attn,
                                                           mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                }
                project_dense_rows(lw.attn_output, b_attn, b_bout, mT, H, n_head * hd, ps);
            } else {
                const int S   = static_cast<int>(cfg.ssm_state_size);
                const int h_k = geometry.key_heads();
                const int h_v = geometry.value_heads();
                const int V   = static_cast<int>(cfg.ssm_inner_size);
                project_dense_rows(lw.attn_qkv, b_mixed, b_qkv,   mT, gdn_width_, H, ps);
                kernels::launch_gdn_chunk_conv_silu_l2(gdn_conv_base(l), gdn_conv_base(l), b_qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                       b_h, mT, gdn_width_, h_k, S, eps, ps);
                project_dense_rows(lw.ssm_alpha, b_mixed, b_alpha, mT, h_v,   H, ps);
                project_dense_rows(lw.ssm_beta, b_mixed, b_beta,  mT, h_v,   H, ps);
                kernels::launch_gdn_chunk_alpha_beta_gate(b_alpha, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), b_beta, b_ggate, mT, h_v, ps);
                project_dense_rows(lw.attn_gate, b_mixed, b_z,     mT, V,     H, ps);
                kernels::launch_gdn_chunk_step_out_norm(gdn_state_base(l), gdn_state_base(l), b_h, b_ggate, b_beta, b_z,
                                                        static_cast<const float*>(lw.ssm_norm.ptr), b_y,
                                                        mT, gdn_width_, h_k, h_v, S, eps, ps);
                project_dense_rows(lw.ssm_out, b_y, b_bout,      mT, H,     V, ps);
            }
            kernels::launch_gr_write_batch(m_R, b_bout, m_inj, mT, H, hc, ps);
            double t2 = 0.0;
            if (prof) { hipStreamSynchronize(ps); t2 = now_ms(); (lw.is_qsa ? pf_qsa : pf_gdn) += t2 - t1; }

            // Last-layer MoE pruning: only the final chunk's last row feeds lm_head,
            // so Half 2 runs on that row alone (fT == 1). For earlier chunks the
            // last layer's MoE output is never consumed; skip it entirely (fT == 0).
            const int  fT    = !prune_l ? mT : (last_chunk && mb == n_mb - 1) ? 1 : 0;
            const int  f_off = prune_l ? (m_off + mT - 1) : m_off;
            if (fT == 0) {
                // Still flush the previous micro-batch's pending cold MoE so the next
                // micro-batch's Half 1 (and the next chunk) observe the written rows.
                finish_pending_cold();
                report_mb_progress(l, mb);
                continue;
            }
            float*  f_R      = b_R       + size_t(f_off) * hc_dim;
            float*  f_sh_out = b_sh_out  + size_t(f_off) * H;
            float*  f_inj    = b_inj     + size_t(f_off) * hc;
            __half* f_sh_x   = sh_x_fp16 + size_t(f_off) * H;

            // Half 2: HC read -> Router -> Grouped Dual-GPU MoE -> HC write
            kernels::launch_rms_norm_grouped(f_R, static_cast<const float*>(lw.hc_ffn_norm.ptr), b_xn, H, fT * hc, hc, eps, ps);
            project_dense_rows(lw.hc_ffn_down, b_xn, b_lo,      fT, hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu_batch(b_lo, fT, hc_lr, hc, ps);
            project_dense_rows(lw.hc_ffn_up, b_lo, b_gate_hc, fT, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, fT, H, hc, ps);

            project_dense_rows(lw.ffn_gate_inp, b_mixed, b_rlogits, fT, n_exp, H, ps);
            kernels::launch_router_top10_batch(b_rlogits, to_d0(sh_rids), to_d0(sh_rw), fT, n_exp, k_used, ps);
            if (all_experts_resident) {
                // Publish the mapped router IDs and weights before the device-only FP16 work.
                const auto status = hipEventRecord(S.gguf_router_ready, ps);
                if (status != hipSuccess) {
                    err = std::string("GGUF prefill router event record: ") + hipGetErrorString(status);
                    return false;
                }
            }
            kernels::launch_f32_to_fp16_batch(b_mixed, b_xfp16, fT * H, ps);
            if (all_experts_resident) {
                const auto status = hipEventSynchronize(S.gguf_router_ready);
                if (status != hipSuccess) {
                    err = std::string("GGUF prefill router event wait: ") + hipGetErrorString(status);
                    return false;
                }
            } else {
                hipMemcpyAsync(f_sh_x, b_xfp16, size_t(fT) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
                hipStreamSynchronize(ps);
            }
            double t3 = prof ? now_ms() : 0.0;
            if (prof) pf_hc2_rt += t3 - t2;

            // Flush previous micro-batch's 8060S Cold MoE BEFORE overwriting sh_c* metadata!
            finish_pending_cold();

            // Group (tok, weight) pairs by expert ID into Hot (R9700) and Cold (8060S) buckets
            static const float pf_cold_prune = []() {
                const char* e = std::getenv("UKA_COLD_PRUNE");
                return e ? static_cast<float>(std::atof(e)) : 0.0f;
            }();
            for (auto& b : buckets) b.clear();
            for (int t = 0; t < fT; ++t) {
                float top1_w = 0.0f;
                int top1_j = 0;
                if (pf_cold_prune > 0.0f) {
                    for (int j = 0; j < k_used; ++j) {
                        const float w = sh_rw[t * k_used + j];
                        if (w > top1_w) { top1_w = w; top1_j = j; }
                    }
                }
                const float cold_thresh = top1_w * pf_cold_prune;
                for (int j = 0; j < k_used; ++j) {
                    const int eid = sh_rids[t * k_used + j];
                    const float w = sh_rw[t * k_used + j];
                    if (eid >= 0 && eid < n_exp) {
                        ++expert_counts_[size_t(l) * n_exp + eid];
                        if (pf_cold_prune > 0.0f && lw.hot_slot[eid] < 0 && j != top1_j && w < cold_thresh) continue;
                        buckets[eid].push_back({t, w, j});
                    }
                }
            }

            int n_hot_g = 0, hot_p = 0, n_htasks = 0;
            int n_cold_g = 0, cold_p = 0, n_ctasks = 0, n_cptasks = 0;
            ctails.clear();
            const bool pack_ok = ((lw.exp_gate_type == TensorType::Q4_K || lw.exp_gate_type == TensorType::Q5_K) &&
                                  (lw.exp_up_type   == TensorType::Q4_K || lw.exp_up_type   == TensorType::Q5_K) &&
                                  (lw.exp_down_type == TensorType::Q5_1 || lw.exp_down_type == TensorType::Q8_0));
            sh_hoff[0] = 0;
            sh_coff[0] = 0;
            for (int eid = 0; eid < n_exp; ++eid) {
                if (buckets[eid].empty()) continue;
                const int slot = lw.hot_slot[eid];
                if (slot >= 0) {
                    const int g = n_hot_g;
                    const int beg = hot_p;
                    sh_hgate[g] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                    sh_hup[g]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                    sh_hdown[g] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                    for (const auto& rp : buckets[eid]) {
                        sh_htok[hot_p]  = rp.tok;
                        sh_hslot[hot_p] = rp.router_slot;
                        sh_hw[hot_p]    = rp.weight;
                        ++hot_p;
                    }
                    sh_hoff[++n_hot_g] = hot_p;
                    if (hot_p - beg >= kWmmaMinM) {
                        for (int p0 = beg; p0 < hot_p; p0 += kWmmaTaskM) {
                            sh_htasks[n_htasks++] = {g, p0, std::min(kWmmaTaskM, hot_p - p0)};
                        }
                    }
                } else {
                    const int g = n_cold_g;
                    const int beg = cold_p;
                    sh_cgate[g] = static_cast<const uint8_t*>(lw.cold_gate_base) + size_t(eid) * lw.exp_gate_stride;
                    sh_cup[g]   = static_cast<const uint8_t*>(lw.cold_up_base)   + size_t(eid) * lw.exp_up_stride;
                    sh_cdown[g] = static_cast<const uint8_t*>(lw.cold_down_base) + size_t(eid) * lw.exp_down_stride;
                    for (const auto& rp : buckets[eid]) {
                        sh_ctok[cold_p] = rp.tok;
                        sh_cw[cold_p]   = rp.weight;
                        ++cold_p;
                    }
                    sh_coff[++n_cold_g] = cold_p;
                    if (cold_p - beg >= kWmmaMinM) {
                        for (int p0 = beg; p0 < cold_p; p0 += kWmmaTaskM) {
                            const int m = std::min(kWmmaTaskM, cold_p - p0);
                            if (m <= 32) ++pf_ct_le32; else ++pf_ct_gt32;
                            if (pack_ok && m <= 32) {
                                ctails.push_back({g, p0, m});
                            } else {
                                sh_ctasks[n_ctasks++] = {g, p0, m};
                            }
                        }
                    } else {
                        ++pf_csmall_g; pf_csmall_p += cold_p - beg;
                    }
                }
            }
            // Pack pairs of <=32-row tail tiles: two experts share one 64-row CTA.
            for (size_t i = 0; i + 1 < ctails.size(); i += 2) {
                sh_cptasks[n_cptasks++] = {ctails[i].g, ctails[i].p0, ctails[i].m,
                                           ctails[i + 1].g, ctails[i + 1].p0, ctails[i + 1].m};
            }
            if (ctails.size() & 1) sh_ctasks[n_ctasks++] = ctails.back();
            pf_ct_pack += n_cptasks;
            if (expert_trace_fp_) {
                std::fprintf(expert_trace_fp_, "prefill,%d,%d,%d,%d,%d,%d,%d,", m_pos0, fT, l, hot_p, cold_p, n_hot_g, n_cold_g);
                bool first = true;
                for (int eid = 0; eid < n_exp; ++eid) {
                    if (buckets[eid].empty()) continue;
                    std::fprintf(expert_trace_fp_, "%s%d", (first ? "" : ";"), eid);
                    first = false;
                }
                std::fputc('\n', expert_trace_fp_);
            }

            // Launch 8060S Cold Grouped MoE FIRST (in parallel with R9700!)
            const bool has_cold = (n_cold_g > 0 && rt_.has_helper());
            if (has_cold) {
                hipSetDevice(rt_.helper().id);
                hipMemsetAsync(c_out_f32, 0, size_t(fT) * H * sizeof(float), hs);
                kernels::launch_grouped_moe_experts(
                    lw.exp_gate_type, to_d1(sh_cgate),
                    lw.exp_up_type,   to_d1(sh_cup),
                    lw.exp_down_type, to_d1(sh_cdown),
                    to_d1(sh_coff), to_d1(sh_ctok), to_d1(sh_cw),
                    to_d1(sh_ctasks), n_ctasks, to_d1(sh_cptasks), n_cptasks, kWmmaMinM,
                    to_d1(f_sh_x), c_inter, c_out_f32,
                    n_cold_g, H, FFN, hs);
                int8_t* sh_cold_q8 = reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(f_off) * H;
                __half* sh_cold_sc = reinterpret_cast<__half*>(reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(max_T) * H) + size_t(f_off) * (H / 32);
                kernels::launch_f32_to_q8_32_batch(c_out_f32, to_d1(sh_cold_q8), to_d1(sh_cold_sc), fT * H, hs);
                hipSetDevice(rt_.primary().id);
            }

            // Meanwhile on R9700: hc_ffn_inject + Shared Expert + Hot Grouped MoE
            project_dense_rows(lw.hc_ffn_inject, b_xn, f_inj, fT, hc, hc_dim, ps);
            project_dense_rows(lw.ffn_gate_shexp, b_mixed, b_sh_g, fT, FFN, H, ps);
            project_dense_rows(lw.ffn_up_shexp, b_mixed, b_sh_u, fT, FFN, H, ps);
            kernels::launch_swiglu(b_sh_g, b_sh_u, b_sh_g, fT * FFN, ps);
            project_dense_rows(lw.ffn_down_shexp, b_sh_g, f_sh_out, fT, H, FFN, ps);
            kernels::launch_shared_gate_scale_batch(b_mixed, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), f_sh_out, fT, H, ps);

            if (n_hot_g > 0) {
                hipMemcpyAsync(b_hgate_p, sh_hgate, size_t(n_hot_g) * sizeof(void*), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hup_p,   sh_hup,   size_t(n_hot_g) * sizeof(void*), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hdown_p, sh_hdown, size_t(n_hot_g) * sizeof(void*), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hoff,    sh_hoff,  size_t(n_hot_g + 1) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_htok,    sh_htok,  size_t(hot_p) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                if (b_hslot) hipMemcpyAsync(b_hslot, sh_hslot, size_t(hot_p) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hw,      sh_hw,    size_t(hot_p) * sizeof(float),   hipMemcpyHostToDevice, ps);
                if (n_htasks > 0) {
                    hipMemcpyAsync(b_htasks, sh_htasks, size_t(n_htasks) * sizeof(kernels::MoeWmmaTask), hipMemcpyHostToDevice, ps);
                }
                hipMemsetAsync(b_hot_out, 0, size_t(fT) * H * sizeof(float), ps);
                const bool slot_reduce = all_experts_resident && pf_cold_prune == 0.0f &&
                                         b_hot_slot_scratch && hot_p == fT * k_used;
                kernels::launch_grouped_moe_experts(
                    lw.exp_gate_type, b_hgate_p,
                    lw.exp_up_type,   b_hup_p,
                    lw.exp_down_type, b_hdown_p,
                    b_hoff, b_htok, b_hw,
                    b_htasks, n_htasks, nullptr, 0, kWmmaMinM,
                    b_xfp16, b_hot_inter, b_hot_out,
                    n_hot_g, H, FFN, ps,
                    slot_reduce ? b_hslot : nullptr,
                    slot_reduce ? b_hot_slot_scratch : nullptr,
                    fT, k_used);
                kernels::launch_add_fp32_to_fp32(f_sh_out, b_hot_out, fT * H, ps);
            }
            double t4 = 0.0;
            if (prof) { hipStreamSynchronize(ps); t4 = now_ms(); pf_moe_r97 += t4 - t3; pf_cold_pairs += cold_p; pf_cold_groups += n_cold_g; pf_cold_tasks += n_ctasks; pf_hot_pairs += hot_p; pf_hot_groups += n_hot_g; }

            pending_cold = {true, l, f_off, fT, has_cold};
            if (!use_asap) {
                finish_pending_cold();
                if (prof) { hipStreamSynchronize(ps); pf_moe_cold += now_ms() - t4; }
            }
            report_mb_progress(l, mb);
            } // end mb loop
        }
        finish_pending_cold();

        // DFly2 export: b_R now holds every token's final-layer streams for
        // this chunk — write records before the next chunk overwrites scratch.
        if (dfly2_exporter_ &&
            !dfly2_export_range(pos0, token_ids.data() + offset, T, b_R, ps, err)) {
            return false;
        }

        // If DFlash2 is loaded, commit captured 5-layer hidden states within the 2048 sliding window!
        if (dflash2_.is_loaded() && b_dflash_cap) {
            if (abc_active()) {
                if (!abc_capture_rows(b_dflash_cap, T, pos0, ps, err)) return false;
            } else {
                const int remaining_after = n_tot - (offset + T);
                if (remaining_after < DFlash2Drafter::kSlidingWindow) {
                    if (!dflash2_.commit_window(b_dflash_cap, T, pos0, dflash_win_floor, ps, err)) {
                        return false;
                    }
                    if (d_dflash_cap_) {
                        // Preserve the last committed token's 5-tap hidden capture in
                        // the canonical decode buffer; the batched prefill buffer is
                        // scratch and is overwritten by the next chunk/request.
                        hipMemcpyAsync(d_dflash_cap_, b_dflash_cap + size_t(T - 1) * size_t(spec_tap_width(H)),
                                       size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToDevice, ps);
                    }
                }
            }
        }

        // If MTP is loaded, sync MTP's KV cache on prompt tokens [offset .. offset + T - 1]
        // (for each token t < n_tot - 1, MTP takes (token_ids[t + 1], b_R[t]) at position pos0 + t)
        if (mtp_.is_loaded()) {
            // Intermediate checkpoints need the residual before the next chunk.
            if (!gpu_status(hipMemcpyAsync(d_R_, b_R + size_t(T - 1) * hc_dim,
                    size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
            const int sync_end = (offset + T < n_tot) ? T : (T - 1);
            if (sync_end > 0) {
                if (!mtp_.prefill_kv_batch(token_ids.data() + offset + 1, b_R, pos0, sync_end, ps, err)) {
                    return false;
                }
            }
        }

        cur_pos_ += T;
        report_prefill_progress(offset + T, n_tot);
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), token_ids.begin() + offset, token_ids.begin() + offset + T);
        hist_note_appended(hist_base, T);
        if (abc_is_online() && abc_active()) {
            abc_online_.index_committed(cached_tokens_, cur_pos_, abc_context_len_);
        }
        if (dfork_.params().jp_graft.enabled)
            dfork_.pmi().add_tokens(token_ids.data() + offset, T);

        if (suffix_drafter_) suffix_drafter_->append_tokens(token_ids.data() + offset, T);
        note_ngram_tokens(token_ids.data() + offset, T);
        maybe_save_aligned_prefill_checkpoint(abs_end_pos, vis_injs && !vis_injs->empty(), fixed_prefix_pos, 0, stable_end);

        // On the final chunk, copy the last token's R[4, H] into d_R_ and run LM Head -> Argmax/Sample!
        if (offset + T >= n_tot) {
            if (prof) {
                double tot = pf_hc1 + pf_gdn + pf_qsa + pf_hc2_rt + pf_moe_r97 + pf_moe_cold;
                std::fprintf(stderr, "[uka-pf-prof T=%d] total=%.1fms | hc1=%.1f | gdn=%.1f | qsa=%.1f | hc2+rt=%.1f | moe_r97=%.1f | moe_cold_wait=%.1f | cold(pairs=%lld,uniq=%lld,tasks=%lld) hot(pairs=%lld,uniq=%lld) | ctask(le32=%lld,gt32=%lld) csmall(g=%lld,p=%lld)\n",
                             n_tot, tot, pf_hc1, pf_gdn, pf_qsa, pf_hc2_rt, pf_moe_r97, pf_moe_cold,
                             pf_cold_pairs, pf_cold_groups, pf_cold_tasks, pf_hot_pairs, pf_hot_groups,
                             pf_ct_le32, pf_ct_gt32, pf_csmall_g, pf_csmall_p);
                std::fprintf(stderr, "[uka-pf-prof2] packed_tasks=%lld\n", pf_ct_pack);
                std::fflush(stderr);
            }
            if (!mtp_.is_loaded() &&
                !gpu_status(hipMemcpyAsync(d_R_, b_R + size_t(T - 1) * hc_dim,
                    size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
            if (lmhead_decode_fused()) hist_flush(ps); // fused argmax reads d_tok_hist_ inside the lm head
            if (graphs_ready_ && lm_graph_ && !dfly2_exporter_) {
                if (!gpu_status(hipGraphLaunch(lm_graph_, ps), err)) return false;
            } else {
                record_lm_head(ps);
            }
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            if (state_dump_enabled() && !lm_head_record_fused_) {
                state_dump_line("pfLogits", n_tot, -3, d_logits_,
                                size_t(tok_.vocab_size()) * sizeof(float));
            }
            if (!lm_head_record_fused_ && use_host_sampling()) {
                next_token = sample_from_logits(d_logits_, static_cast<int>(tok_.vocab_size()), ps);
                if (next_token < 0) { err = "sampling failed or no eligible token"; return false; }
            } else {
                next_token = *s_next_tok_;
            }
        }
    }

    return true;
}

// ============================================================================
// EXL3 Batched Prefill (Trellis WMMA GEMMs + grouped dual-GPU MoE)
// ============================================================================

bool UkaEngine::prefill_tokens_exl3(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err,
                                    int fixed_prefix_pos, int stable_end, const std::vector<VisionInjection>* vis_injs) {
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
    const float eps    = cfg.rms_eps;
    constexpr int kMaxChunk = 512;
    const int n_tot    = static_cast<int>(token_ids.size());
    const int max_T    = std::min(kMaxChunk, n_tot);
    // Keep the existing short-prompt math. A full chunk amortizes the
    // grouped WMMA launch and routing table build.
    const char* mixed_wmma_env = std::getenv("UKA_EXL3_MIXED_WMMA");
    const bool enable_mixed_wmma = mixed_wmma_env ? std::atoi(mixed_wmma_env) != 0
                                                 : n_tot >= kMaxChunk;
    const bool r9700 = rt_.primary().arch.rfind("gfx1201", 0) == 0;
    const bool direct_wy = r9700 && Sd == 128 && h_k > 0 && h_v % h_k == 0 &&
                           !std::getenv("UKA_NO_GDN_WY");
    const bool fused_hot = H == 2560 && FFN == 640 &&
                           !std::getenv("UKA_EXL3_MOE_PREFILL_REUSE");
    const bool helper_wmma = rt_.has_helper() &&
        (rt_.helper().arch.rfind("gfx1151", 0) == 0 ||
         rt_.helper().arch.rfind("gfx1201", 0) == 0);
    const int abs_end_pos = cur_pos_ + n_tot;
    const int qk       = Sd * h_k;
    const int Cexp     = 3 * V; // expanded per-token GDN layout [q(h_v) | k(h_v) | v(h_v)]

    if (!abc_begin_prefill(token_ids, cur_pos_, err)) return false;
    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    if (!gdn_commit_wait(ps, err)) return false;

    if (!ensure_prefill_scratch(max_T, err)) return false;
    PfScratch& S = pf_scr_;
    const size_t max_pairs = size_t(max_T) * k_used;

    float *b_R = S.R, *b_xn = S.xn, *b_lo = S.lo, *b_gate_hc = S.gate_hc, *b_mixed = S.mixed;
    float *b_bout = S.bout, *b_inj = S.inj;
    float *b_qkv = S.qkv, *b_h = S.h, *b_z = S.z, *b_y = S.y;
    float *b_alpha = S.alpha, *b_beta = S.beta, *b_ggate = S.ggate;
    float *b_qfull = S.qfull, *b_kraw = S.kraw, *b_vraw = S.vraw, *b_attn = S.attn;
    __half *b_qfp16 = S.qfp16, *b_xfp16 = S.xfp16;
    float *b_ple_emb = S.ple_emb, *b_ple_key = S.ple_key, *b_ple_qry = S.ple_qry, *b_ple_val = S.ple_val;
    float *b_ple_g = S.ple_g, *b_ple_gated = S.ple_gated, *b_ple_norm = S.ple_norm;
    float *b_rlogits = S.rlogits, *b_sh_g = S.sh_g, *b_sh_u = S.sh_u, *b_sh_out = S.sh_out;
    float *b_hot_inter = S.hot_inter, *b_hot_out = S.hot_out;
    float *b_dflash_cap = S.dflash_cap;
    __half *e_x = S.exl3_x, *e_xr = S.exl3_xr, *e_xr2 = S.exl3_xr2, *e_hh = S.exl3_hh;
    float *e_hu = S.exl3_hu, *e_qkexp = S.exl3_qkexp, *e_idx = S.exl3_idx;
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

    // Pinned exchange layout: expert pairs are gathered into contiguous per-expert
    // slices (cold experts first, hot after) so each routed expert runs one batched
    // GEMM; weighted outputs are scattered back to token rows on the host.
    // The ASAP A/B pipeline double-generates the cold side: mb B's 8060S work
    // runs while mb A's pinned rows are still being consumed, so mb 0 owns
    // region [0, max_pairs) and mb 1 owns [max_pairs, max_pairs + cap_pairs).
    const size_t cap_pairs = size_t(max_T - max_T / 2) * k_used; // larger mb (ceil(T/2))
    float*   sh_ple_host = static_cast<float*>(ptake(size_t(max_T) * H * sizeof(float)));
    __half*  sh_x_fp16   = static_cast<__half*>(ptake(size_t(max_T + kMaxPrefillCascadeChunks) * H * sizeof(__half)));
    int32_t* sh_rids     = static_cast<int32_t*>(ptake(2 * max_pairs * sizeof(int32_t)));
    float*   sh_rw       = static_cast<float*>(ptake(2 * max_pairs * sizeof(float)));
    __half*  sh_perm_x   = static_cast<__half*>(ptake((max_pairs + cap_pairs) * H * sizeof(__half)));
    float*   sh_perm_g   = static_cast<float*>(ptake((max_pairs + cap_pairs) * FFN * sizeof(float)));
    float*   sh_perm_u   = static_cast<float*>(ptake((max_pairs + cap_pairs) * FFN * sizeof(float)));
    __half*  sh_perm_h   = static_cast<__half*>(ptake((max_pairs + cap_pairs) * FFN * sizeof(__half)));
    __half*  sh_xr_c     = static_cast<__half*>(ptake((max_pairs + cap_pairs) * H * sizeof(__half)));
    // Second cold-chunk stream gets its own prep scratch: xr rows are written
    // at stage-dependent strides (H for gate/up, FFN for down), so the two
    // streams cannot share one buffer without colliding.
    __half*  sh_xr_c2    = static_cast<__half*>(ptake((max_pairs + cap_pairs) * H * sizeof(__half)));
    float*   sh_perm_out = static_cast<float*>(ptake((max_pairs + cap_pairs) * H * sizeof(float)));
    // Cascade generation strides can overshoot max_T by at most chunks-1
    // rows (n*ceil(max_T/n)); keep that tiny padding for exchange-local sums.
    float*   sh_moe_out  = static_cast<float*>(ptake(
        size_t(max_T + kMaxPrefillCascadeChunks) * H * sizeof(float)));
    // GPU-MoE metadata staging: [src P | w P | list P | off fT+1 | grp P | path P |
    //   ata 3*capA | bta 3*capB | cpa P | fta 4*capB | cbta 3*capB | ccpa P |
    //   cta 3*capA | cfta 4*capB] with capA = P/16 + n_exp,
    //   capB = n_exp + P/64 + 8 (cold gemm slices emit one task per 64 rows).
    // Two generations: dev1 kernels read the pinned task lists lazily at
    // execution time, so the host may only rewrite generation p after the
    // layer l-2 cold work that consumed it has completed.
    int32_t* sh_meta     = static_cast<int32_t*>(ptake(
        2 * kMaxPrefillCascadeChunks *
        (7 * max_pairs + size_t(max_T) + 1 + 6 * (max_pairs / 16 + n_exp) +
         14 * (n_exp + max_pairs / 64 + 8) + 32) * sizeof(int32_t)));
    Exl3Expert* sh_exp   = static_cast<Exl3Expert*>(ptake(
        2 * kMaxPrefillCascadeChunks * size_t(n_exp) * sizeof(Exl3Expert)));

    // UKA_NO_EXL3_PF_GPU_MOE=1 restores the host gather/scatter prefill path.
    static const bool gpu_moe_enabled = []() {
        const char* e = std::getenv("UKA_NO_EXL3_PF_GPU_MOE");
        return !(e && e[0] == '1');
    }();
    // UKA_EXL3_PF_COLD_LOCAL=0 restores the original pair exchange.
    // Mode 1 reduces cold expert rows on the helper and changes FP32 sum order.
    // Mode 2 (default) stages inputs per token and preserves expert sum order.
    enum class ColdExchange { Legacy, LocalSum, Ordered };
    static const ColdExchange cold_exchange = []() {
        const char* e = std::getenv("UKA_EXL3_PF_COLD_LOCAL");
        if (e && e[0] == '0') return ColdExchange::Legacy;
        if (e && e[0] == '1') return ColdExchange::LocalSum;
        return ColdExchange::Ordered;
    }();
    // Ordered combine preserves the per-token accumulation order and lets the
    // cold-copy path stage helper results into VRAM instead of making the
    // scatter read pinned memory over the interconnect. UKA_EXL3_PF_ORDERED_COMBINE=0
    // restores the scalar pinned-read path.
    static const char* combine_env = std::getenv("UKA_EXL3_PF_ORDERED_COMBINE");
    const bool ordered_combine = combine_env ? combine_env[0] != '0' : true;
    const bool use_cold_copy = ordered_combine && gpu_moe_enabled &&
        cold_exchange == ColdExchange::Ordered && H % 4 == 0 && rt_.has_helper() &&
        rt_.primary().arch.rfind("gfx1201", 0) == 0;
    if (use_cold_copy && !pf_cold_copy_stream_) {
        hipStream_t stream = nullptr;
        hipError_t status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        for (int g = 0; g < kMaxPrefillCascadeChunks && status == hipSuccess; ++g) {
            status = hipEventCreateWithFlags(&pf_ev_copy_ready_[g], hipEventDisableTiming);
            if (status == hipSuccess)
                status = hipEventCreateWithFlags(&pf_ev_copy_done_[g], hipEventDisableTiming);
        }
        if (!exl3_status(status, err)) {
            for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
                if (pf_ev_copy_ready_[g]) hipEventDestroy(pf_ev_copy_ready_[g]);
                if (pf_ev_copy_done_[g]) hipEventDestroy(pf_ev_copy_done_[g]);
                pf_ev_copy_ready_[g] = pf_ev_copy_done_[g] = nullptr;
            }
            if (stream) hipStreamDestroy(stream);
            return false;
        }
        pf_cold_copy_stream_ = stream;
    }
    if (gpu_moe_enabled && !pf_ev_router_[0]) {
        for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
            hipEventCreateWithFlags(&pf_ev_router_[g], hipEventDisableTiming);
            hipEventCreateWithFlags(&pf_ev_gather_[g], hipEventDisableTiming);
            // Recorded on ps (dev0); only waited on by dev1 streams.
            hipEventCreateWithFlags(&pf_ev_scat_[g], hipEventDisableTiming);
        }
        if (rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
                hipEventCreateWithFlags(&pf_ev_cold_[g], hipEventDisableTiming);
                hipEventCreateWithFlags(&pf_ev_cold2_[g], hipEventDisableTiming);
            }
            for (int g = 0; g < 2 * kMaxPrefillCascadeChunks; ++g) {
                hipEventCreateWithFlags(&pf_ev_meta_[g][0], hipEventDisableTiming);
                hipEventCreateWithFlags(&pf_ev_meta_[g][1], hipEventDisableTiming);
            }
            // Peer access measured as a net loss: dev1's P2P stores into dev0
            // run at ~6.8 GB/s vs UMA-local pinned writes, stalling the cold
            // down-stage more than the scatter's pinned read saved.
            pf_p2p_ok_ = false;
            hipSetDevice(rt_.primary().id);
        }
    }

    std::vector<std::vector<std::pair<int32_t, float>>> buckets(n_exp);
    std::vector<std::vector<int32_t>> tok_pairs(max_T);
    std::vector<int32_t> pair_src; pair_src.reserve(max_pairs);
    std::vector<float>   pair_w;   pair_w.reserve(max_pairs);
    struct Slice { int eid, p0, m; };
    std::vector<Slice> hot_slices, cold_slices;
    hot_slices.reserve(n_exp);
    cold_slices.reserve(n_exp);
    std::vector<Slice> cold_psl;  // cold slices kept on per-slice dispatch
    cold_psl.reserve(n_exp);

    // Last-layer MoE pruning: only the final chunk's last row feeds lm_head, so with
    // no drafter the last layer's MoE/FFN half is run for that single row only.
    // Attention, KV/GDN state and PLE history updates still run for all T tokens.
    static const bool ll_prune_enabled = []() {
        const char* e = std::getenv("UKA_NO_LAST_LAYER_PRUNE");
        return !(e && e[0] == '1');
    }();
    // See the GGUF path: teacher export needs the true final hidden per token.
    const bool ll_prune = ll_prune_enabled && !dflash2_.is_loaded() && !mtp_.is_loaded() && !dfly2_exporter_;

    // UKA_PROF: GPU-rate per layer (router-event timestamps) + host-side costs.
    const bool prof = prof_enabled();
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    std::vector<double> pf_rt_ts;
    double pf_host_bucket = 0, pf_host_meta = 0, pf_host_wait = 0;
    long long pf_nA = 0, pf_nB = 0, pf_nC = 0, pf_nF = 0;
    long long pf_nBc = 0, pf_nCc = 0, pf_nCt = 0, pf_nFc = 0;
    double pf_t_bucket = 0, pf_t_meta = 0;
    // Per-layer GPU segment events: half1 -> router -> MoE end.
    std::vector<hipEvent_t> pf_ev_h1, pf_ev_rt, pf_ev_moe;
    std::vector<hipEvent_t> pf_ev_sh, pf_ev_gat, pf_ev_hot;
    std::vector<hipEvent_t> pf_ev_cs, pf_ev_ce;   // cold start/end on hs
    std::vector<hipEvent_t> pf_ev_cgu, pf_ev_csw; // cold: gate+up done, swiglu done
    std::vector<hipEvent_t> pf_ev_gu, pf_ev_sw; // hot: gate+up done, swiglu done
    std::vector<hipEvent_t> pf_ev_cw_start;     // flush point before cold wait
    std::vector<hipEvent_t> pf_ev_cw;           // cold wait done, scatter starts
    std::vector<hipEvent_t> pf_ev_scat_done;    // scatter + residual write done
    auto pf_mark = [&](std::vector<hipEvent_t>& v, hipStream_t st = nullptr) {
        if (!prof) return;
        v.push_back(nullptr);
        hipEventCreateWithFlags(&v.back(), hipEventDefault);
        hipEventRecord(v.back(), st ? st : ps);
    };

    const bool flash_hc = r9700 && H == 2560 && hc == 4 && hc_lr == 320 &&
                          env_flag_default_on(std::getenv("UKA_PF_GEMM_V5"));
    auto project_hc = [&](const DeviceTensor& down, const DeviceTensor& up, int rows) {
        const bool wmma = flash_hc && rows >= 16;
        if (wmma && down.type == TensorType::BF16)
            kernels::launch_flash_hc_down(down.ptr, b_xn, b_lo, rows, ps);
        else
            project_dense_rows(down, b_xn, b_lo, rows, hc_lr, hc_dim, ps);
        kernels::launch_gr_down_silu_batch(b_lo, rows, hc_lr, hc, ps);
        // Only the mixed vector survives this read. Neither half uses the gate again.
        if (wmma && up.type == TensorType::BF16) {
            kernels::launch_flash_hc_up_gr(up.ptr, b_lo, b_xn, b_mixed, rows, ps);
        } else {
            project_dense_rows(up, b_lo, b_gate_hc, rows, hc_dim, hc_lr, ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, rows, H, hc, ps);
        }
    };
    auto exl3_mm = [&](const DeviceTensor& w, const __half* x, float* y, int m,
                       bool shared_prefill = false) -> bool {
        return exl3_status(project_exl3_prefill(w.matrix, x, y, e_xr, m, ps, shared_prefill), err);
    };
    auto uniform_expert_rate = [](const std::vector<Exl3Expert>& experts, int which) {
        if (experts.empty()) return 0;
        auto matrix_of = [which](const Exl3Expert& e) -> const Exl3Matrix& {
            return which == 0 ? e.gate : (which == 1 ? e.up : e.down);
        };
        const int rate = matrix_of(experts.front()).bits_x2();
        for (const Exl3Expert& e : experts)
            if (matrix_of(e).bits_x2() != rate) return 0;
        return rate;
    };

    int chunk_len = 0;
    for (int offset = 0; offset < n_tot; offset += chunk_len) {
        chunk_len = prefill_chunk_size(cur_pos_, n_tot - offset, kMaxChunk,
                                       fixed_prefix_pos, prefill_checkpoint_alignment());
        const int T = chunk_len;
        const int pos0 = cur_pos_;
        hcp_observe_prefill(T, pos0);
        if (dfly2_exporter_) for (auto& v : dfly2_tile_segs_) v.clear();

        // DFlash2 Context-KV optimization: only positions >= this floor can
        // survive in the 2048-token ring, so captures/commits below it are dead
        // work (UKA_NO_DFLASH_OPT=1 -> INT32_MIN restores the legacy path).
        const int dflash_win_floor = (b_dflash_cap && dflash2_.opt_enabled() && !abc_active())
            ? pos0 + (n_tot - offset) - DFlash2Drafter::kSlidingWindow
            : INT32_MIN;

        // Precompute PLE embeddings for all T tokens on CPU
        const auto tokens = std::span(token_ids).subspan(offset, T);
        auto upload_ple = [&] {
            hipMemcpyAsync(b_ple_emb, sh_ple_host, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
        };
        std::future<bool> ple_ready;
        int32_t next_prev[2] = {ple_prev_[0], ple_prev_[1]};
        if (ple_ng8_) {
            std::vector<PleNg8::Context> contexts;
            contexts.reserve(T);
            for (int32_t token : tokens) {
                contexts.push_back(ple_context(token, next_prev));
                next_prev[0] = next_prev[1];
                next_prev[1] = token;
            }
            ple_ready = ahead_of_use_lookup(std::move(contexts), sh_ple_host, err);
        } else {
            if (!compute_ple_batch(tokens, sh_ple_host, err)) return false;
            upload_ple();
        }
        // Batched Embedding -> b_R[T, hc, H] (BF16 row -> FP32 replicated across hc streams)
        for (int t = 0; t < T; ++t) {
            launch_exl3_embed(static_cast<const uint16_t*>(w_token_embd_.ptr) + size_t(token_ids[offset + t]) * H,
                              b_R + size_t(t) * hc_dim, H, hc, ps);
        }
        if (ple_ready.valid()) {
            if (!ple_ready.get()) return false;
            std::copy_n(next_prev, 2, ple_prev_);
            upload_ple();
        }

        if (vis_injs && !vis_injs->empty() &&
            !inject_vision(*vis_injs, offset, T, H, hc, b_bout, b_R, ps, err)) return false;

        const bool last_chunk = (offset + T >= n_tot);

        // ASAP dual micro-batch pipeline (ported from the GGUF prefill path):
        // split the chunk into A/B micro-batches and defer each mb's
        // cold-wait + weighted scatter to the other mb's pre-hot point, so
        // the 8060S cold-expert chain overlaps R9700 half1 + hot work instead
        // of serializing behind it. Each mb owns generation mb of the pinned
        // cold exchange buffers and MoE metadata, so dev1 can still be
        // draining mb A's slots while mb B's tables are being built.
        // UKA_NO_EXL3_PF_ASAP=1 restores the single-batch path.
        static const bool asap_enabled = []() {
            const char* e = std::getenv("UKA_NO_EXL3_PF_ASAP");
            return !(e && e[0] == '1');
        }();
        // CASCADE_EP defaults to two chunks. Explicit opt-outs retain the
        // legacy A/B layout. Chunk rows remain contiguous and in token order,
        // preserving the per-token expert sequence for routing and FP32 combine.
        static const int cascade_env = []() {
            return prefill_cascade_env_chunks(std::getenv("UKA_PF_CASCADE_CHUNKS"));
        }();
        const bool allow_split = asap_enabled && gpu_moe_enabled &&
                                 rt_.has_helper() && T >= 64 && cascade_env != 1;
        // For short prompts, batch row projections and expert tiles once.
        // Keep both original attention ranges below. Only the fixed-order
        // FP8 path with device routes and ordered combine can join rows.
        // DFlash2 consumes the same per-row taps in token order. Leave
        // last-layer pruning off so every tap includes the full FFN.
        const bool join_rows = allow_split && cascade_env == 2 &&
            prefill_join_shape(T, n_tot, pos0, static_cast<int>(cfg.indexer_top_k)) &&
            !std::getenv("UKA_PF_CASCADE_CHUNKS") && kv_int8_ &&
            (ll_prune || (dflash2_.is_loaded() && b_dflash_cap && !abc_active() &&
                          !mtp_.is_loaded() && !dfly2_exporter_)) &&
            flash_hc && helper_wmma && use_cold_copy && fused_hot && e_xr2 &&
            !expert_trace_fp_ && !std::getenv("UKA_NO_GPU_META") && !std::getenv("UKA_COLD_PRUNE") &&
            [&] {
                for (const auto& layer : layers_)
                    if (!can_join_exl3_rows(layer)) return false;
                return true;
            }();
        const bool use_asap = allow_split && !join_rows;
        const bool use_cascade = use_asap && cascade_env >= 2 &&
                                 prefill_cascade_shape_safe(T, cascade_env);
        const int n_mb = !use_asap ? 1 : (use_cascade ? cascade_env : 2);
        int mb_T[kMaxPrefillCascadeChunks] = {};
        int mb_base[kMaxPrefillCascadeChunks] = {};
        if (use_cascade) {
            prefill_cascade_chunk_sizes(T, n_mb, mb_T);
            for (int i = 1; i < n_mb; ++i) mb_base[i] = mb_base[i - 1] + mb_T[i - 1];
        } else {
            mb_T[0] = use_asap ? T / 2 : T;
            mb_T[1] = use_asap ? T - T / 2 : 0;
            mb_base[1] = mb_T[0];
        }
        // Fixed offsets keep the exchange generations disjoint even if the
        // final chunk has a different size.  Cascade uses compact equal
        // strides; the legacy two-generation layout is retained bit-for-bit
        // when CASCADE_EP is disabled.
        const int cascade_tstride = use_cascade ? prefill_cascade_token_stride(max_T, n_mb) : 0;
        const size_t cascade_pstride = size_t(cascade_tstride) * k_used;
        auto pair_base_at = [&](int mb) -> size_t {
            return use_cascade ? size_t(mb) * cascade_pstride
                               : (mb ? max_pairs : 0);
        };
        auto pair_cap_at = [&](int mb) -> size_t {
            return use_cascade ? cascade_pstride
                               : (mb ? cap_pairs : max_pairs);
        };
        auto router_base_at = [&](int mb) -> size_t {
            return use_cascade ? size_t(mb) * cascade_pstride
                               : size_t(mb) * max_pairs;
        };
        auto exchange_row_at = [&](int mb) -> size_t {
            return use_cascade ? size_t(mb) * cascade_tstride
                               : size_t(mb ? max_T / 2 : 0);
        };

        const Exl3MoeMeta lay_meta{int(max_pairs), max_T,
                                   int(max_pairs) / 16 + n_exp,
                                   n_exp + int(max_pairs) / 64 + 8};
        const size_t meta_stride = size_t(lay_meta.total());

        // Pending deferred cold-wait + scatter: set at the end of each mb's
        // MoE dispatch, flushed at the next mb's pre-hot point (its pinned
        // generation and exl3_perm_out are still intact there), before PLE
        // (PLE reads all b_R rows), and at chunk end.
        struct PfPending {
            int mb = 0, mgen = 0, layer = -1, off = 0, T = 0;
            size_t pair_base = 0;
            bool active = false, has_cold = false, cold_two = false, p2p = false;
            bool staged = false;
            ColdExchange exchange = ColdExchange::Legacy;
        } pending{};
        auto finish_pending = [&]() {
            if (!pending.active) return;
            pf_mark(pf_ev_cw_start);
            const int g = pending.mb;
            const size_t pb = pending.pair_base;
            const int32_t* d_meta_p = S.moe_meta + pending.mgen * meta_stride;
            const int32_t* p_hdr  = d_meta_p + lay_meta.o_hdr();
            const int32_t* p_off  = d_meta_p + lay_meta.o_off();
            const int32_t* p_list = d_meta_p + lay_meta.o_list();
            const float*   p_w    = reinterpret_cast<const float*>(
                                        d_meta_p + lay_meta.o_w());
            if (pending.staged) {
                hipStreamWaitEvent(ps, pf_ev_copy_done_[g], 0);
            } else if (pending.has_cold) {
                hipStreamWaitEvent(ps, pf_ev_cold_[g], 0);
                if (pending.cold_two && pending.exchange != ColdExchange::LocalSum)
                    hipStreamWaitEvent(ps, pf_ev_cold2_[g], 0);
            }
            pf_mark(pf_ev_cw);
            float* f_sh_out = b_sh_out + size_t(pending.off) * H;
            const float* hot_out = S.exl3_perm_out + (use_cascade ? pb * H : 0);
            const float* cold_out = pending.p2p ? S.exl3_perm_out + pb * H
                                               : to_d0(sh_perm_out + pb * H);
            if (pending.exchange == ColdExchange::LocalSum)
                cold_out = pending.has_cold ? to_d0(sh_moe_out + exchange_row_at(g) * H)
                                            : nullptr;
            if (pending.staged)
                cold_out = hot_out;
            launch_exl3_moe_scatter(cold_out, hot_out, p_hdr, p_off, p_list,
                                    p_w, pending.T, H, b_hot_out, ps,
                                    pending.exchange == ColdExchange::LocalSum,
                                    ordered_combine);
            kernels::launch_add_fp32_to_fp32(f_sh_out, b_hot_out,
                                             size_t(pending.T) * H, ps);
            kernels::launch_gr_write_batch(b_R + size_t(pending.off) * hc_dim,
                                           f_sh_out,
                                           b_inj + size_t(pending.off) * hc,
                                           pending.T, H, hc, ps);
            // Scatter-done stamp: dev1's next same-generation cold dispatch
            // waits on this before rewriting the pinned out region.
            if (pf_ev_scat_[g]) hipEventRecord(pf_ev_scat_[g], ps);
            pf_mark(pf_ev_scat_done);
            if (b_dflash_cap) {
                const int dslot = dflash2_.tap_slot_for_layer(pending.layer);
                if (dslot >= 0) {
                    const int rskip = DFlash2Drafter::window_tail_skip(pending.T, pos0 + pending.off,
                                                                     dflash_win_floor);
                    if (rskip < pending.T) {
                        kernels::launch_dflash2_stream_mean(
                            b_R + size_t(pending.off + rskip) * hc_dim,
                            b_dflash_cap + size_t(pending.off + rskip) * size_t(spec_tap_width(H)),
                            pending.T - rskip, H, dslot, spec_tap_count(), ps);
                    }
                }
            }
            pending.active = false;
        };

        const int progress_units_total = n_layers * n_mb;
        auto report_mb_progress = [&](int layer, int mb) {
            const int units = layer * n_mb + mb + 1;
            report_prefill_progress(offset + static_cast<int>((int64_t(T) * units) / progress_units_total), n_tot);
        };

        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[l];
            const bool prune_l = ll_prune && (l == n_layers - 1);

            if (lw.has_ple) {
                finish_pending(); // PLE consumes every b_R row — flush first
                project_dense_rows(lw.ple_key, b_ple_emb, b_ple_key, T, hc_dim, H, ps);
                project_dense_rows(lw.ple_value, b_ple_emb, b_ple_val, T, H,      H, ps);
                kernels::launch_ple_postops_batch(
                    b_R, b_ple_key, b_ple_qry, b_ple_val, b_ple_g, b_ple_gated, b_ple_norm, ple_hist_dev_,
                    static_cast<const float*>(lw.ple_norm_key.ptr),
                    static_cast<const float*>(lw.ple_norm_query.ptr),
                    static_cast<const float*>(lw.ple_norm_conv.ptr),
                    static_cast<const float*>(lw.ple_conv1d.ptr),
                    T, H, hc, eps, ps);
            }

            for (int mb = 0; mb < n_mb; ++mb) {
            const int m0 = mb_base[mb], mT = mb_T[mb], m_pos0 = pos0 + m0;
            if (mT == 0) continue;
            float* m_R   = b_R   + size_t(m0) * hc_dim;
            float* m_inj = b_inj + size_t(m0) * hc;

            // Half 1: HC read -> GDN or QSA -> HC write (micro-batch rows)
            kernels::launch_rms_norm_grouped(m_R, static_cast<const float*>(lw.hc_attn_norm.ptr), b_xn, H, mT * hc, hc, eps, ps);
            project_hc(lw.hc_attn_down, lw.hc_attn_up, mT);
            project_dense_rows(lw.hc_attn_inject, b_xn, m_inj,     mT, hc,     hc_dim, ps);
            kernels::launch_f32_to_fp16_batch(b_mixed, e_x, mT * H, ps);

            if (lw.is_qsa) {
                const int n_head = static_cast<int>(cfg.head_count);
                const int n_kv   = static_cast<int>(cfg.head_count_kv);
                const int hd     = geometry.attention_head_dim();
                if (!exl3_mm(lw.attn_k, e_x, b_kraw, mT) || !exl3_mm(lw.attn_v, e_x, b_vraw, mT)) return false;
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_batch_q8(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                    k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                    mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                    m_pos0, max_seq_, rope, eps, ps);
                } else {
                    kernels::launch_qsa_k_norm_rope_append_batch(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                 k_cache_[l], v_cache_[l], mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                 m_pos0, max_seq_, rope, eps, ps);
                }
                if (!exl3_mm(lw.attn_q, e_x, b_qfull, mT)) return false;
                kernels::launch_qsa_q_norm_rope_batch(b_qfull, static_cast<const float*>(lw.attn_q_norm.ptr), b_qfp16,
                                                      mT, n_head, hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                static const bool sparse_enabled = []() {
                    const char* e = std::getenv("UKA_QSA_SPARSE");
                    return !(e && e[0] == '0');
                }();
                const bool use_idx = sparse_enabled && lw.has_indexer && idx_k_cache_[l] != nullptr;
                const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                if (use_idx) {
                    // EXL3 index_qk_proj emits [q(idx_nh*hd) | k(hd)] per token; split the slices.
                    if (!exl3_mm(lw.idx_q_proj, e_x, e_idx, mT)) return false;
                    hipMemcpy2DAsync(S.idx_k_raw, size_t(idx_hd) * 4, e_idx + idx_nh * idx_hd,
                                     size_t(idx_nh + 1) * idx_hd * 4, size_t(idx_hd) * 4, mT, hipMemcpyDeviceToDevice, ps);
                    prefill_attention_parts(mT, join_rows, [&](int start, int rows) {
                        kernels::launch_qsa_idx_k_norm_rope_pool_batch(
                            S.idx_k_raw + size_t(start) * idx_hd,
                            static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                            rows, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0 + start, rope, eps, ps);
                    });
                }
                const int idx_budget = static_cast<int>(cfg.indexer_top_k);
                if (kv_int8_ && use_idx && m_pos0 + mT > idx_budget) {
                    hipMemcpy2DAsync(S.idx_q_raw, size_t(idx_nh) * idx_hd * 4, e_idx,
                                     size_t(idx_nh + 1) * idx_hd * 4, size_t(idx_nh) * idx_hd * 4, mT, hipMemcpyDeviceToDevice, ps);
                    kernels::launch_qsa_idx_q_norm_rope_batch(
                        S.idx_q_raw, static_cast<const float*>(lw.idx_q_norm.ptr), S.idx_q_fp16,
                        mT, idx_nh, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, rope, eps, ps);
                    kernels::launch_qsa_idx_select_tiles(
                        S.idx_q_fp16, idx_k_cache_[l], S.idx_tile_ids, S.idx_tile_cnt,
                        mT, m_pos0, idx_budget / 32, 8, 32, kernels::kMaxSparseTiles, ps);
                    if (dfly2_exporter_) {
                        const int slot = dfly2_pair_slot(l);
                        if (slot >= 0 &&
                            !dfly2_stage_prefill_tiles(slot, m0, S.idx_tile_ids, S.idx_tile_cnt,
                                                       (mT + 15) / 16, ps, err)) {
                            return false;
                        }
                    }
                    kernels::launch_qsa_prefill_attn_gated_q8_sparse(
                        b_qfp16, b_qfull,
                        k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                        S.idx_tile_ids, S.idx_tile_cnt, kernels::kMaxSparseTiles,
                        b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                } else if (kv_int8_) {
                    prefill_attention_parts(mT, join_rows, [&](int start, int rows) {
                        const size_t off = size_t(start) * n_head * hd;
                        kernels::launch_qsa_prefill_attn_gated_q8(
                            b_qfp16 + off, b_qfull + 2 * off,
                            k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                            b_attn + off, rows, n_head, n_kv, hd, m_pos0 + start,
                            max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                    });
                } else {
                    kernels::launch_qsa_prefill_attn_gated(b_qfp16, b_qfull, k_cache_[l], v_cache_[l], b_attn,
                                                           mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                }
                kernels::launch_f32_to_fp16_batch(b_attn, e_x, mT * n_head * hd, ps);
                if (!exl3_mm(lw.attn_output, e_x, b_bout, mT)) return false;
            } else {
                if (!exl3_mm(lw.attn_qkv, e_x, b_qkv, mT)) return false;
                kernels::launch_gdn_chunk_conv_silu_l2(gdn_conv_base(l), gdn_conv_base(l), b_qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                       b_h, mT, gdn_width_, h_k, Sd, eps, ps);
                project_dense_rows(lw.ssm_alpha, b_mixed, b_alpha, mT, h_v, H, ps);
                project_dense_rows(lw.ssm_beta, b_mixed, b_beta,  mT, h_v, H, ps);
                kernels::launch_gdn_chunk_alpha_beta_gate(b_alpha, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), b_beta, b_ggate, mT, h_v, ps);
                if (!exl3_mm(lw.attn_gate, e_x, b_z, mT)) return false;
                // The contiguous-head WY sweep reads the checkpoint's Q/K
                // groups directly. QKV has already fed the convolution, so
                // its space and the expansion buffer can hold the two tiles.
                const auto* norm = static_cast<const float*>(lw.ssm_norm.ptr);
                auto* state = gdn_state_base(l);
                prefill_attention_parts(mT, join_rows, [&](size_t start, int rows) {
                    const auto* h = b_h + start * gdn_width_;
                    const auto* gate = b_ggate + start * h_v;
                    const auto* beta = b_beta + start * h_v;
                    const auto* z = b_z + start * V;
                    auto* y = b_y + start * V;
                    if (!direct_wy || !kernels::launch_mix_gdn_wy(
                            state, h, gate, beta, z, norm, y, b_qkv,
                            rows, gdn_width_, h_k, h_v, eps, ps, e_qkexp)) {
                        launch_exl3_expand_qk_batch(h, e_qkexp, h_k, h_v, Sd, rows, gdn_width_, Cexp, ps);
                        hipMemcpy2DAsync(e_qkexp + 2 * V, size_t(Cexp) * 4, h + 2 * qk, size_t(gdn_width_) * 4,
                                         size_t(V) * 4, rows, hipMemcpyDeviceToDevice, ps);
                        kernels::launch_gdn_chunk_step_out_norm(state, state, e_qkexp, gate, beta, z,
                                                                norm, y, rows, Cexp, h_v, h_v, Sd, eps, ps);
                    }
                });
                kernels::launch_f32_to_fp16_batch(b_y, e_x, mT * V, ps);
                if (!exl3_mm(lw.ssm_out, e_x, b_bout, mT)) return false;
            }
            kernels::launch_gr_write_batch(m_R, b_bout, m_inj, mT, H, hc, ps);
            pf_mark(pf_ev_h1);

            // Last-layer MoE pruning: only the final chunk's last row feeds lm_head,
            // so Half 2 runs on that row alone (fT == 1). For earlier chunks the
            // last layer's MoE output is never consumed; skip it entirely (fT == 0).
            const int  fT    = !prune_l ? mT : (last_chunk && mb == n_mb - 1) ? 1 : 0;
            const int  f_off = prune_l ? (m0 + mT - 1) : m0;
            if (fT == 0) { pf_mark(pf_ev_rt); pf_mark(pf_ev_sh); pf_mark(pf_ev_gat);
                          pf_mark(pf_ev_cs); pf_mark(pf_ev_cgu); pf_mark(pf_ev_csw);
                          pf_mark(pf_ev_ce); pf_mark(pf_ev_gu);
                          pf_mark(pf_ev_sw); pf_mark(pf_ev_hot);
                          finish_pending();
                          pf_mark(pf_ev_moe); continue; }
            float* f_R      = b_R      + size_t(f_off) * hc_dim;
            float* f_sh_out = b_sh_out + size_t(f_off) * H;
            float* f_inj    = b_inj    + size_t(f_off) * hc;
            __half* f_xfp16 = b_xfp16  + size_t(f_off) * H;

            // Half 2: HC read -> Router -> grouped dual-GPU MoE -> HC write
            kernels::launch_rms_norm_grouped(f_R, static_cast<const float*>(lw.hc_ffn_norm.ptr), b_xn, H, fT * hc, hc, eps, ps);
            project_hc(lw.hc_ffn_down, lw.hc_ffn_up, fT);

            // The low-rate hot path uses FP8. Mixed rates use FP16 WMMA
            // to avoid narrowing their higher-precision weights to FP8.
            const bool low_rate = exl3_prefill_supports_fp8(lw.exl3_experts);
            const bool mixed_wmma = enable_mixed_wmma && !low_rate && r9700 && helper_wmma;
            const bool grouped_moe = (low_rate || mixed_wmma) && r9700;
            const bool gpu_meta = gpu_moe_enabled && grouped_moe && helper_wmma &&
                lw.m1_experts && lw.m1_hot_slot &&
                !expert_trace_fp_ && !getenv("UKA_NO_GPU_META") &&
                !getenv("UKA_COLD_PRUNE");

            project_dense_rows(lw.ffn_gate_inp, b_mixed, b_rlogits, fT, n_exp, H, ps);
            const size_t router_base = router_base_at(mb);
            // With device metadata, every active expert scans the same
            // router outputs, and the host never reads them. Reuse the
            // consumed attention output until the next half-1 projection.
            // Both that projection and the metadata builder run on ps.
            const bool local_routes = gpu_meta && H >= 2 * k_used;
            auto* route_ids = local_routes ? reinterpret_cast<int32_t*>(b_bout)
                                           : to_d0(sh_rids + router_base);
            auto* route_weights = local_routes ? b_bout + size_t(fT) * k_used
                                               : to_d0(sh_rw + router_base);
            kernels::launch_router_top10_batch(b_rlogits, route_ids, route_weights, fT, n_exp, k_used, ps);
            if (pf_p2p_ok_) {
                // dev1's P2P gather reads this mb's b_xfp16 rows lazily; wait
                // for last layer's cold dispatch before overwriting them.
                hipStreamWaitEvent(ps, pf_ev_cold_[mb], 0);
                hipStreamWaitEvent(ps, pf_ev_cold2_[mb], 0);
            }
            kernels::launch_f32_to_fp16_batch(b_mixed, f_xfp16, fT * H, ps);
            if (gpu_moe_enabled) {
                // Only host bucketing needs the pinned router results.
                hipEventRecord(pf_ev_router_[mb], ps);
                pf_mark(pf_ev_rt);
            } else {
                hipMemcpyAsync(sh_x_fp16, f_xfp16, size_t(fT) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
            }

            // Inject + Shared Expert (EXL3) run while the host gathers expert rows below
            project_dense_rows(lw.hc_ffn_inject, b_xn, f_inj, fT, hc, hc_dim, ps);
            if (!exl3_mm(lw.ffn_gate_shexp, f_xfp16, b_sh_g, fT, true) || !exl3_mm(lw.ffn_up_shexp, f_xfp16, b_sh_u, fT, true)) return false;
            kernels::launch_swiglu(b_sh_g, b_sh_u, b_sh_g, fT * FFN, ps);
            kernels::launch_f32_to_fp16_batch(b_sh_g, e_x, fT * FFN, ps);
            if (!exl3_mm(lw.ffn_down_shexp, e_x, f_sh_out, fT, true)) return false;
            kernels::launch_shared_gate_scale_batch(b_mixed, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), f_sh_out, fT, H, ps);
            pf_mark(pf_ev_sh);
            if (prof) pf_t_bucket = now_ms();
            const int expert_gate_rate = uniform_expert_rate(lw.exl3_experts, 0);
            const int expert_up_rate = uniform_expert_rate(lw.exl3_experts, 1);
            const int expert_down_rate = uniform_expert_rate(lw.exl3_experts, 2);
            if (gpu_moe_enabled && !gpu_meta) hipEventSynchronize(pf_ev_router_[mb]);
            else if (!gpu_moe_enabled)        hipStreamSynchronize(ps);
            if (prof) { pf_rt_ts.push_back(now_ms()); pf_host_wait += pf_rt_ts.back() - pf_t_bucket; pf_t_bucket = pf_rt_ts.back(); }

            const int32_t* mb_rids = sh_rids + router_base;
            const float*   mb_rw   = sh_rw   + router_base;
            int pc = 0, ph = 0, P = 0, cold_p0_2 = 0;
            hot_slices.clear();
            cold_slices.clear();
            if (!gpu_moe_enabled || !gpu_meta) {
            // Group routed (token, weight) pairs by expert: cold (8060S UMA) slices
            // first, hot (R9700 VRAM) slices after — each expert gets one batched GEMM.
            for (auto& b : buckets) b.clear();
            for (int t = 0; t < fT; ++t) tok_pairs[t].clear();
            pair_src.clear();
            pair_w.clear();
            for (int t = 0; t < fT; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = mb_rids[t * k_used + j];
                    const float w = mb_rw[t * k_used + j];
                    if (eid >= 0 && eid < n_exp) {
                        ++expert_counts_[size_t(l) * n_exp + eid];
                        buckets[eid].push_back({t, w});
                    }
                }
            }
            for (int eid = 0; eid < n_exp; ++eid) {
                if (buckets[eid].empty()) continue;
                if (lw.hot_slot[eid] >= 0) ph += static_cast<int>(buckets[eid].size());
                else                       pc += static_cast<int>(buckets[eid].size());
            }
            P = pc + ph;
            // Slots are ordered cold-slices-first ([0,pc) cold, [pc,P) hot), but
            // experts are visited in eid order — pair metadata must be indexed by
            // the assigned slot, not append order, or gather/scatter cross pairs.
            pair_src.resize(P);
            pair_w.resize(P);
            int c_off = 0, h_off = pc;
            for (int eid = 0; eid < n_exp; ++eid) {
                auto& b = buckets[eid];
                if (b.empty()) continue;
                const bool hot = lw.hot_slot[eid] >= 0;
                const int p0 = hot ? h_off : c_off;
                if (hot) { h_off += static_cast<int>(b.size()); hot_slices.push_back({eid, p0, static_cast<int>(b.size())}); }
                else     { c_off += static_cast<int>(b.size()); cold_slices.push_back({eid, p0, static_cast<int>(b.size())}); }
                int p = p0;
                for (auto [tok, w] : b) {
                    pair_src[p] = tok;
                    pair_w[p] = w;
                    tok_pairs[tok].push_back(p++);
                }
            }
            if (prof) { pf_host_bucket += now_ms() - pf_t_bucket; pf_t_meta = now_ms(); }
            if (expert_trace_fp_) {
                std::fprintf(expert_trace_fp_, "prefill,%d,%d,%d,%d,%d,%d,%d,", m_pos0, fT, l, ph, pc,
                             static_cast<int>(hot_slices.size()), static_cast<int>(cold_slices.size()));
                bool first = true;
                for (int eid = 0; eid < n_exp; ++eid) {
                    if (buckets[eid].empty()) continue;
                    std::fprintf(expert_trace_fp_, "%s%d", (first ? "" : ";"), eid);
                    first = false;
                }
                std::fputc('\n', expert_trace_fp_);
            }
            } // !gpu_moe_enabled || !gpu_meta
            if (gpu_moe_enabled) {
                // Peer access (enabled once at init) lets the 8060S gather
                // cold rows straight out of dev0 b_xfp16 and write cold
                // outputs straight into dev0 exl3_perm_out (cold slots [0,pc)
                // are unused by hot experts), so the scatter reads VRAM
                // instead of pinned over OCuLink.
                const bool p2p_ok = pf_p2p_ok_ && !gpu_meta;
                const Exl3MoeMeta& lay = lay_meta;
                // Pack pair metadata: [src MP | w MP | list MP | off MT+1 |
                //   grp MP | path MP | ata 3capA | bta 3capB | cpa MP |
                //   fta 4capB | cbta 3capB | ccpa MP | cta 3capA | cfta 4capB |
                //   hdr 32] at static Exl3MoeMeta offsets (same layout in dev0
                //   VRAM and pinned, each device reads only its own sections).
                // Under ASAP each micro-batch owns two generations alternating
                // by layer parity: this mb's deferred scatter still reads gen
                // mb*2+(l&1) while the same mb builds layer l+1's tables into
                // the other parity slot. Without ASAP meta keeps two parity
                // generations (none for the device build — it is stream-
                // ordered through ps).
                const int mgen = use_asap ? mb * 2 + (l & 1)
                                        : (gpu_meta ? 0 : (l & 1));
                if (!gpu_meta && pf_ev_meta_[0][0]) {
                    // dev1 grouped kernels dereference the pinned task lists at
                    // kernel-run time, not launch time. Without a fence, the
                    // host would rewrite them while last layers' cold work is
                    // still queued. Alternate two generations and only
                    // overwrite one after the cold dispatch from two layers
                    // ago has drained. (The device build is stream-ordered
                    // through ps and needs no parity fence.)
                    hipEventSynchronize(pf_ev_meta_[mgen][0]);
                    hipEventSynchronize(pf_ev_meta_[mgen][1]);
                }
                int32_t* sh_meta_g = sh_meta + mgen * meta_stride;
                Exl3Expert* sh_exp_g = sh_exp + size_t(mgen) * n_exp;
                int32_t* d_meta_g  = S.moe_meta + mgen * meta_stride;
                int32_t* m_src  = sh_meta_g + lay.o_src();
                float*   m_w    = reinterpret_cast<float*>(sh_meta_g + lay.o_w());
                int32_t* m_list = sh_meta_g + lay.o_list();
                int32_t* m_off  = sh_meta_g + lay.o_off();
                int32_t* m_grp  = sh_meta_g + lay.o_grp();
                int32_t* m_path = sh_meta_g + lay.o_path();
                int32_t* m_ata  = sh_meta_g + lay.o_ata();
                int32_t* m_cbta = sh_meta_g + lay.o_cbta();
                int32_t* m_ccpa = sh_meta_g + lay.o_ccpa();
                int32_t* m_cta  = sh_meta_g + lay.o_cta();
                int32_t* m_cfta = sh_meta_g + lay.o_cfta();
                int32_t* m_hdr  = sh_meta_g + lay.o_hdr();
                if (gpu_meta) {
                    // Use the immutable layer tables already uploaded for
                    // decode. Re-uploading pageable host vectors here drains
                    // both devices on every micro-batch in the native runtime.
                    // dev1 lazily reads the pinned sections of this generation;
                    // the device build must wait for the cold dispatch that
                    // consumed this same generation two layers ago.
                    hipStreamWaitEvent(ps, pf_ev_meta_[mgen][0], 0);
                    hipStreamWaitEvent(ps, pf_ev_meta_[mgen][1], 0);
                    if (launch_exl3_moe_meta_build(
                            route_ids, route_weights, fT, k_used, n_exp,
                            lw.m1_hot_slot, lw.m1_experts, d_meta_g,
                            to_d0(sh_meta_g), S.moe_exp, to_d0(sh_exp_g),
                            S.moe_scratch, lay, ps, mixed_wmma) != hipSuccess) {
                        err = "EXL3 MoE meta build launch failed";
                        return false;
                    }
                    // Host does not learn pc/ph/P: consumers read the hdr.
                }
                if (!gpu_meta) {
                int acc = 0;
                for (int t = 0; t < fT; ++t) {
                    m_off[t] = acc;
                    for (int32_t p : tok_pairs[t]) m_list[acc++] = p;
                }
                m_off[fT] = acc;
                std::memcpy(m_src, pair_src.data(), size_t(P) * sizeof(int32_t));
                std::memcpy(m_w, pair_w.data(), size_t(P) * sizeof(float));
                // Compact hot experts into a device table; emit one task list
                // per kernel path so each stage takes a handful of launches.
                int nG = 0, nA = 0, nB = 0, nC = 0, nF = 0;
                for (const Slice& sl : hot_slices) {
                    const int g = nG++;
                    sh_exp_g[g] = lw.exl3_experts[sl.eid];
                    // Keep precision independent of slice size and ASAP splits.
                    const int mpath = mixed_wmma ? 1 : 0;
                    int32_t* tasks = mixed_wmma ? sh_meta_g + lay.o_bta() : m_ata;
                    int& count = mixed_wmma ? nB : nA;
                    for (int p = sl.p0; p < sl.p0 + sl.m; ++p) { m_grp[p] = g; m_path[p] = mpath; }
                    for (int r = 0; r < sl.m; r += 64) {
                        tasks[count * 3] = g;
                        tasks[count * 3 + 1] = sl.p0 + r;
                        tasks[count * 3 + 2] = std::min(64, sl.m - r);
                        ++count;
                    }
                }
                // Cold task lists use the same pinned metadata on the helper.
                int nBc = 0, nCc = 0, nCt = 0, nFc = 0;
                // Split point for running the cold slices as two chunks on two
                // helper streams (their gu->sw->down chains overlap). Balance by
                // rough decode cost, not pairs: a gemm/tiled task decodes the
                // full weight matrix via weight() while a fused slice shares
                // one decode over its <=8 rows — approx 2:1.
                cold_psl.clear();
                // First pass: total weighted cost to find the midpoint.
                int ccost = 0;
                for (const Slice& sl : cold_slices)
                    ccost += sl.m >= 8 ? 2 : 1;
                int cacc = 0;
                for (const Slice& sl : cold_slices) {
                    const int wgt = sl.m >= 8 ? 2 : 1;
                    if (!cold_p0_2 && ccost > 0 && cacc >= ccost / 2 && cacc > 0)
                        cold_p0_2 = sl.p0;
                    cacc += wgt;
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    const bool mul1 = e.gate.cb == Exl3Codebook::MUL1 &&
                                      e.up.cb == Exl3Codebook::MUL1 &&
                                      e.down.cb == Exl3Codebook::MUL1;
                    const bool r45 = (e.gate.bits_x2() == 4 || e.gate.bits_x2() == 5) &&
                                     (e.up.bits_x2() == 4 || e.up.bits_x2() == 5) &&
                                     (e.down.bits_x2() == 4 || e.down.bits_x2() == 5);
                    // Split-invariant classification (same reason as hot):
                    // every grouped cold slice runs the 64-row gemm tasks;
                    // the fused/tiled size classes would pick different
                    // kernels after the ASAP split halves slice sizes.
                    const int mpath = (mixed_wmma || (mul1 && r45)) ? 1 : 3;
                    if (mpath == 3) {
                        cold_psl.push_back(sl);
                        for (int p = sl.p0; p < sl.p0 + sl.m; ++p) { m_grp[p] = -1; m_path[p] = 3; }
                    } else {
                        const int g = nG++;
                        sh_exp_g[g] = e;
                        for (int p = sl.p0; p < sl.p0 + sl.m; ++p) { m_grp[p] = g; m_path[p] = mpath; }
                        // <=64-row tasks share one decoded weight tile
                        // across up to 4 stacked wmma row tiles.
                        for (int r = 0; r < sl.m; r += 64) {
                            m_cbta[nBc * 3] = g; m_cbta[nBc * 3 + 1] = sl.p0 + r;
                            m_cbta[nBc * 3 + 2] = std::min(64, sl.m - r); ++nBc;
                        }
                    }
                }
                if (prof) { pf_host_meta += now_ms() - pf_t_meta; pf_nA += nA; pf_nB += nB; pf_nC += nC; pf_nBc += nBc; pf_nCc += nCc; pf_nCt += nCt; pf_nF += nF; pf_nFc += nFc; }
                // Short per-slice GEMVs share the device's split-K partials
                // buffer. Keep them on one helper stream so a projection
                // cannot overwrite another stream's partials before reduction.
                if (std::any_of(cold_psl.begin(), cold_psl.end(),
                                [](const Slice& sl) { return sl.m < 8; })) {
                    cold_p0_2 = 0;
                }
                // hdr mirrors what the device build emits — the grouped
                // kernels read all counts/split from it.
                m_hdr[kMoePc] = pc; m_hdr[kMoePh] = ph;
                m_hdr[kMoeNa] = nA; m_hdr[kMoeNb] = nB;
                m_hdr[kMoeNc] = nC; m_hdr[kMoeNf] = nF;
                m_hdr[kMoeNbc] = nBc; m_hdr[kMoeNcc] = nCc;
                m_hdr[kMoeNct] = nCt; m_hdr[kMoeNfc] = nFc;
                m_hdr[kMoeSp] = cold_p0_2; m_hdr[kMoeP] = P;
                m_hdr[kMoeNg] = nG;
                hipMemcpyAsync(d_meta_g, sh_meta_g,
                               size_t(lay.o_cbta()) * sizeof(int32_t),
                               hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(d_meta_g + lay.o_hdr(), m_hdr,
                               32 * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                if (nG > 0)
                    hipMemcpyAsync(S.moe_exp, sh_exp_g, size_t(nG) * sizeof(Exl3Expert),
                                   hipMemcpyHostToDevice, ps);
                } // !gpu_meta
                const int32_t* d_src  = d_meta_g + lay.o_src();
                const int32_t* d_grp  = d_meta_g + lay.o_grp();
                const int32_t* d_path = d_meta_g + lay.o_path();
                const int32_t* d_ata  = d_meta_g + lay.o_ata();
                // Both GPU route builders issue only A tasks for FP8 or B
                // tasks for mixed WMMA. Omit the unused grids and split-K
                // scratch without reading counts back from the device.
                const int32_t* d_bta  = gpu_meta && !mixed_wmma ? nullptr : d_meta_g + lay.o_bta();
                const int32_t* d_cpa  = gpu_meta ? nullptr : d_meta_g + lay.o_cpa();
                const int32_t* d_fta  = gpu_meta ? nullptr : d_meta_g + lay.o_fta();
                const int32_t* d_hdr  = d_meta_g + lay.o_hdr();
                const int32_t* m_hdr_p = sh_meta_g + lay.o_hdr();
                // GPU gather: hot slots -> VRAM. With peer access the 8060S
                // gathers its own cold rows from b_xfp16; without it this one
                // kernel covers cold -> pinned as well.
                const ColdExchange exchange = !p2p_ok && rt_.has_helper()
                    ? cold_exchange : ColdExchange::Legacy;
                const bool cold_local = exchange != ColdExchange::Legacy;
                const int g0 = p2p_ok ? pc : 0;
                const size_t pb = pair_base_at(mb); // this mb's pinned generation base
                if (!p2p_ok) {
                    // dev1 may still be reading this generation's gathered
                    // rows for the previous layer's cold dispatch.
                    hipStreamWaitEvent(ps, pf_ev_cold_[mb], 0);
                    hipStreamWaitEvent(ps, pf_ev_cold2_[mb], 0);
                }
                const int pair_capacity = int(pair_cap_at(mb));
                __half* exchange_x = sh_x_fp16 + exchange_row_at(mb) * H;
                if (cold_local && (pc > 0 || gpu_meta)) {
                    if (!exl3_status(hipMemcpyAsync(exchange_x, f_xfp16,
                            size_t(fT) * H * sizeof(__half), hipMemcpyDeviceToHost, ps), err))
                        return false;
                    // The device builder keeps these tables in VRAM. Copy
                    // only the prefix consumed by helper gather and reduce.
                    if (gpu_meta && !exl3_status(hipMemcpyAsync(sh_meta_g, d_meta_g,
                            size_t(exchange == ColdExchange::LocalSum ? lay.o_off() + fT + 1 : lay.mp) *
                                sizeof(int32_t), hipMemcpyDeviceToHost, ps), err))
                        return false;
                    launch_exl3_moe_gather(reinterpret_cast<const _Float16*>(f_xfp16),
                                           d_src, nullptr,
                                           reinterpret_cast<_Float16*>(S.exl3_perm_x),
                                           d_hdr, 0, gpu_meta ? pair_capacity : P, H, ps,
                                           true);
                } else if (gpu_meta || P - g0 > 0)
                    launch_exl3_moe_gather(reinterpret_cast<const _Float16*>(f_xfp16), d_src,
                                           reinterpret_cast<_Float16*>(to_d0(sh_perm_x + pb * H)),
                                           reinterpret_cast<_Float16*>(S.exl3_perm_x), d_hdr, g0,
                                           gpu_meta ? pair_capacity : P - g0, H, ps);
                if (!p2p_ok) hipEventRecord(pf_ev_gather_[mb], ps);
                pf_mark(pf_ev_gat);

                // 8060S Cold Experts first (overlaps R9700 hot work); everything is UMA.
                const bool has_cold = pc > 0 || gpu_meta;
                bool cold_two = false;
                if (has_cold) {
                    if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
                    hipSetDevice(rt_.helper().id);
                    // Second helper stream: the two cold chunks' gu->sw->down
                    // chains overlap on the 8060S (same math per element, just
                    // disjoint slot ranges on disjoint buffer rows).
                    static hipStream_t hs2 = nullptr;
                    if (!hs2) hipStreamCreateWithFlags(&hs2, hipStreamNonBlocking);
                    const __half* cx = to_d1(sh_perm_x + pb * H);
                    float* cg = to_d1(sh_perm_g + pb * FFN);
                    float* cu = to_d1(sh_perm_u + pb * FFN);
                    __half* ch = to_d1(sh_perm_h + pb * FFN);
                    __half* cxr = to_d1(sh_xr_c + pb * H);
                    __half* cxr2 = to_d1(sh_xr_c2 + pb * H);
                    // With peer access, cold outputs land straight in dev0
                    // exl3_perm_out slots [0,pc) — the scatter then reads VRAM.
                    float* co = p2p_ok ? S.exl3_perm_out + pb * H : to_d1(sh_perm_out + pb * H);
                    if (!p2p_ok) {
                        hipStreamWaitEvent(hs, pf_ev_gather_[mb], 0);
                        hipStreamWaitEvent(hs2, pf_ev_gather_[mb], 0);
                    }
                    if (use_asap) {
                        // Keep this generation's pinned out intact until the
                        // pending scatter that consumed it has completed.
                        hipStreamWaitEvent(hs, pf_ev_scat_[mb], 0);
                        hipStreamWaitEvent(hs2, pf_ev_scat_[mb], 0);
                    }
                    // Grouped batched dispatch for cold slices: every grouped
                    // slice runs the 64-row cbta gemm tasks (mpath is format-
                    // only now — see the classification above). Pinned metadata
                    // is read through dev1 VAs.
                    const int32_t* cgrp  = to_d1(m_grp);
                    const int32_t* cpath = to_d1(m_path);
                    const int32_t* cbta  = to_d1(m_cbta);
                    // Both builders emit only cbta tasks for grouped cold
                    // experts. Skip the empty tiled and split-K dispatches
                    // while retaining the old launch sequence in legacy mode.
                    const int32_t* ccpa  = cold_local ? nullptr : to_d1(m_ccpa);
                    const int32_t* ccta  = cold_local ? nullptr : to_d1(m_cta);
                    const int32_t* cfta  = cold_local ? nullptr : to_d1(m_cfta);
                    const Exl3Expert* cexp = to_d1(sh_exp_g);
                    const int32_t* chdr  = to_d1(m_hdr_p);
                    if (helper_wmma) {
                        pf_mark(pf_ev_cs, hs);
                        cold_two = gpu_meta || cold_p0_2 > 0;
                        if (p2p_ok) {
                            // Each stream gathers its own chunk's rows over
                            // P2P (m_src is host-written pinned, b_xfp16 dev0).
                            const int gc1 = cold_two ? cold_p0_2 : pc;
                            hipStreamWaitEvent(hs, pf_ev_router_[mb], 0);
                            // The other helper stream may still be reading
                            // this generation's gathered rows from last layer.
                            hipStreamWaitEvent(hs, pf_ev_cold2_[mb], 0);
                            launch_exl3_moe_gather(
                                reinterpret_cast<const _Float16*>(f_xfp16),
                                to_d1(m_src),
                                reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                nullptr, to_d1(m_hdr_p), 0, gc1, H, hs);
                            if (cold_two) {
                                hipStreamWaitEvent(hs2, pf_ev_router_[mb], 0);
                                hipStreamWaitEvent(hs2, pf_ev_cold_[mb], 0);
                                launch_exl3_moe_gather(
                                    reinterpret_cast<const _Float16*>(f_xfp16),
                                    to_d1(m_src),
                                    reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                    nullptr, to_d1(m_hdr_p), gc1, pc - gc1, H, hs2);
                            }
                        }
                        // Both chunks are always dispatched: kernels read the
                        // split/counts from hdr and self-prune, so the host
                        // needs no routing data (mode 0 = [0, sp or pc),
                        // mode 1 = [sp, pc)).
                        // Grouped prep can read the token rows directly.
                        // Per-slice GEMMs still need contiguous gathered rows.
                        const int32_t* token_src = cold_local && (gpu_meta || cold_psl.empty())
                            ? to_d1(m_src) : nullptr;
                        const __half* gate_up_x = token_src ? to_d1(exchange_x) : cx;
                        auto cold_chunk = [&](int mode, __half* cxr_, int pid,
                                              hipStream_t s2, bool mark) -> hipError_t {
                            if (cold_local && !token_src)
                                launch_exl3_moe_cold_gather(
                                    reinterpret_cast<const _Float16*>(to_d1(exchange_x)),
                                    to_d1(m_src),
                                    reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                    chdr, mode, pair_capacity, H, s2);
                            hipError_t st = launch_exl3_pf_moe_stage(
                                cexp, cgrp, cpath, chdr, mode, nullptr, cbta,
                                ccpa, ccta, cfta, int(max_pairs), n_exp, 0,
                                FFN, H,
                                reinterpret_cast<const _Float16*>(gate_up_x),
                                reinterpret_cast<_Float16*>(cxr_), cg, s2, pid, 64, token_src);
                            if (st == hipSuccess)
                                st = launch_exl3_pf_moe_stage(
                                    cexp, cgrp, cpath, chdr, mode, nullptr,
                                    cbta, ccpa, ccta, cfta, int(max_pairs),
                                    n_exp, 1, FFN, H,
                                    reinterpret_cast<const _Float16*>(gate_up_x),
                                    reinterpret_cast<_Float16*>(cxr_), cu, s2, pid, 64, token_src);
                            if (st != hipSuccess) return st;
                            if (!gpu_meta) {
                                const int p0c = mode == 0 ? 0 : cold_p0_2;
                                const int pcc = mode == 0
                                    ? (cold_p0_2 > 0 ? cold_p0_2 : pc)
                                    : (cold_p0_2 > 0 ? pc - cold_p0_2 : 0);
                                for (const Slice& sl : cold_psl) {
                                    if (sl.p0 < p0c || sl.p0 >= p0c + pcc) continue;
                                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                                    const __half* x = cx + size_t(sl.p0) * H;
                                    st = project_exl3_prefill(e.gate, x, cg + size_t(sl.p0) * FFN, cxr_, sl.m, s2);
                                    if (st == hipSuccess)
                                        st = project_exl3_prefill(e.up, x, cu + size_t(sl.p0) * FFN, cxr_, sl.m, s2);
                                    if (st != hipSuccess) return st;
                                }
                            }
                            if (mark) pf_mark(pf_ev_cgu, s2);
                            launch_exl3_moe_swiglu_rng(cg, cu, chdr, mode, FFN,
                                                       int(max_pairs), s2);
                            launch_exl3_moe_f32_to_fp16_rng(
                                cg, reinterpret_cast<_Float16*>(ch), chdr,
                                mode, FFN, int(max_pairs), s2);
                            if (mark) pf_mark(pf_ev_csw, s2);
                            st = launch_exl3_pf_moe_stage(
                                cexp, cgrp, cpath, chdr, mode, nullptr, cbta,
                                ccpa, ccta, cfta, int(max_pairs), n_exp, 2,
                                H, FFN,
                                reinterpret_cast<const _Float16*>(ch),
                                reinterpret_cast<_Float16*>(cxr_), co, s2, pid, 64);
                            if (st != hipSuccess) return st;
                            if (!gpu_meta) {
                                const int p0c = mode == 0 ? 0 : cold_p0_2;
                                const int pcc = mode == 0
                                    ? (cold_p0_2 > 0 ? cold_p0_2 : pc)
                                    : (cold_p0_2 > 0 ? pc - cold_p0_2 : 0);
                                for (const Slice& sl : cold_psl) {
                                    if (sl.p0 < p0c || sl.p0 >= p0c + pcc) continue;
                                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                                    st = project_exl3_prefill(e.down, ch + size_t(sl.p0) * FFN, co + size_t(sl.p0) * H, cxr_, sl.m, s2);
                                    if (st != hipSuccess) return st;
                                }
                            }
                            return hipSuccess;
                        };
                        hipError_t st = cold_chunk(0, cxr, 0, hs, true);
                        if (cold_two) {
                            const hipError_t st2 = cold_chunk(1, cxr2, 1, hs2, false);
                            if (st == hipSuccess) st = st2;
                        }
                        hipEventRecord(pf_ev_cold2_[mb], hs2);
                        if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                    } else {
                        if (cold_local)
                            launch_exl3_moe_gather(
                                reinterpret_cast<const _Float16*>(to_d1(exchange_x)),
                                to_d1(m_src), reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                nullptr, chdr, 0, pc, H, hs);
                        if (p2p_ok) {
                            hipStreamWaitEvent(hs, pf_ev_router_[mb], 0);
                            hipStreamWaitEvent(hs, pf_ev_cold2_[mb], 0);
                            launch_exl3_moe_gather(
                                reinterpret_cast<const _Float16*>(f_xfp16),
                                to_d1(m_src),
                                reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                nullptr, to_d1(m_hdr_p), 0, pc, H, hs);
                        }
                        for (const Slice& sl : cold_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            const __half* x = cx + size_t(sl.p0) * H;
                            hipError_t st = project_exl3_prefill(e.gate, x, cg + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                            if (st == hipSuccess)
                                st = project_exl3_prefill(e.up, x, cu + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                            if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                        }
                        pf_mark(pf_ev_cgu, hs);
                        kernels::launch_swiglu(cg, cu, cg, pc * FFN, hs);
                        kernels::launch_f32_to_fp16_batch(cg, ch, pc * FFN, hs);
                        pf_mark(pf_ev_csw, hs);
                        for (const Slice& sl : cold_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            hipError_t st = project_exl3_prefill(e.down, ch + size_t(sl.p0) * FFN, co + size_t(sl.p0) * H, cxr, sl.m, hs);
                            if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                        }
                    }
                    if (exchange == ColdExchange::LocalSum) {
                        if (cold_two) hipStreamWaitEvent(hs, pf_ev_cold2_[mb], 0);
                        launch_exl3_moe_cold_reduce(co, to_d1(sh_meta_g), lay, fT, H,
                                                    to_d1(sh_moe_out + exchange_row_at(mb) * H), hs);
                    }
                    hipEventRecord(pf_ev_cold_[mb], hs);
                    // Stamp this generation's consumers so the host's next
                    // write to this pinned meta buffer waits for them.
                    hipEventRecord(pf_ev_meta_[mgen][0], hs);
                    hipEventRecord(pf_ev_meta_[mgen][1], hs2);
                    pf_mark(pf_ev_ce, hs);
                    hipSetDevice(rt_.primary().id);
                } else {
                    pf_mark(pf_ev_cs);
                    pf_mark(pf_ev_cgu);
                    pf_mark(pf_ev_csw);
                    pf_mark(pf_ev_ce);
                }

                // Legacy ASAP flushes the pending micro-batch here because its
                // single hot-output generation is about to be overwritten.
                // CASCADE gives every mb a generation-local output region, so
                // the flush is delayed until after this mb's hot launches:
                // dev1's cold tail then overlaps R9700 hot work instead of
                // exposing a wait bubble in front of it.
                if (!use_cascade) finish_pending();

                const bool staged = use_cold_copy && has_cold && !p2p_ok;
                float* hot_out_base = S.exl3_perm_out + (use_cascade ? pb * H : 0);
                if (staged) {
                    // The previous combine is queued ahead of this event. The
                    // transfer and this batch's hot GEMM use disjoint slots.
                    const hipStream_t copy_stream = pf_cold_copy_stream_;
                    hipEventRecord(pf_ev_copy_ready_[mb], ps);
                    hipStreamWaitEvent(copy_stream, pf_ev_copy_ready_[mb], 0);
                    hipStreamWaitEvent(copy_stream, pf_ev_cold_[mb], 0);
                    const float* from = to_d0(sh_perm_out + pb * H);
                    launch_exl3_moe_stage_cold_rows(from, d_hdr, H, 0, hot_out_base,
                                                   copy_stream);
                    if (cold_two) {
                        hipStreamWaitEvent(copy_stream, pf_ev_cold2_[mb], 0);
                        launch_exl3_moe_stage_cold_rows(from, d_hdr, H, 1, hot_out_base,
                                                       copy_stream);
                    }
                    hipEventRecord(pf_ev_copy_done_[mb], copy_stream);
                }

                // R9700 Hot Experts: gathered rows + outputs stay in VRAM.
                if (ph > 0 || gpu_meta) {
                    const __half* hx = S.exl3_perm_x;
                    float* hg = b_hot_inter;
                    float* hu = e_hu;
                    __half* hh = e_hh;
                    float* ho = hot_out_base;
                    if (fused_hot && gpu_meta && !mixed_wmma && e_xr2) {
                        // Small micro-batches rarely put two tiles on the same expert.
                        const int rate = fT >= 64 && expert_gate_rate == expert_up_rate &&
                                         expert_gate_rate == expert_down_rate ? expert_gate_rate : 0;
                        auto st = launch_exl3_pf_moe_fp8_hot(
                            S.moe_exp, d_grp, d_path, d_hdr, d_ata, pair_capacity,
                            reinterpret_cast<const _Float16*>(hx),
                            reinterpret_cast<_Float16*>(e_xr),
                            reinterpret_cast<_Float16*>(e_xr2), hg, hu, ho, ps, rate);
                        if (!exl3_status(st, err)) return false;
                        // The gate event covers the entire fused hot chain.
                        pf_mark(pf_ev_gu);
                        pf_mark(pf_ev_sw);
                    } else if (grouped_moe) {
                        // Hot stage mode -1: kernels read pc/P/counts from hdr
                        // and self-prune, so the host needs no routing data.
                        const int mcap = pair_capacity;
                        hipError_t st;
                        const int32_t* hot_fp8_tasks = mixed_wmma ? nullptr : d_ata;
                        // Fused gate+up: one prep pass over x and dual-accumulator
                        // gemm kernels — bitwise identical to the two stage calls.
                        // After the private-array scratch was eliminated from the
                        // _gu kernels it is ~8% faster on a 1024-token prefill, so
                        // it is on by default; UKA_EXL3_GU_FUSE=0 opts out.
                        if (e_xr2 && !mixed_wmma) {
                            st = launch_exl3_pf_moe_stage_gu(
                                S.moe_exp, d_grp, d_path, d_hdr, -1,
                                d_ata, d_bta, d_cpa, d_fta,
                                mcap, n_exp, FFN, H,
                                reinterpret_cast<const _Float16*>(hx),
                                reinterpret_cast<_Float16*>(e_xr),
                                reinterpret_cast<_Float16*>(e_xr2), hg, hu, ps);
                        } else {
                        st = launch_exl3_pf_moe_stage(
                            S.moe_exp, d_grp, d_path, d_hdr, -1,
                            hot_fp8_tasks, d_bta, d_cpa, nullptr, d_fta,
                            mcap, n_exp, 0, FFN, H,
                            reinterpret_cast<const _Float16*>(hx),
                            reinterpret_cast<_Float16*>(e_xr), hg, ps,
                            0, 128, nullptr, expert_gate_rate);
                        if (st == hipSuccess)
                            st = launch_exl3_pf_moe_stage(
                                S.moe_exp, d_grp, d_path, d_hdr, -1,
                                hot_fp8_tasks, d_bta, d_cpa, nullptr, d_fta,
                                mcap, n_exp, 1, FFN, H,
                                reinterpret_cast<const _Float16*>(hx),
                                reinterpret_cast<_Float16*>(e_xr), hu, ps,
                                0, 128, nullptr, expert_up_rate);
                        }
                        if (!exl3_status(st, err)) return false;
                        pf_mark(pf_ev_gu);
                        launch_exl3_moe_swiglu_rng(hg, hu, d_hdr, -1, FFN,
                                                   int(max_pairs), ps);
                        launch_exl3_moe_f32_to_fp16_rng(
                            hg, reinterpret_cast<_Float16*>(hh), d_hdr, -1,
                            FFN, int(max_pairs), ps);
                        pf_mark(pf_ev_sw);
                        st = launch_exl3_pf_moe_stage(
                            S.moe_exp, d_grp, d_path, d_hdr, -1,
                            hot_fp8_tasks, d_bta, d_cpa, nullptr, d_fta,
                            int(max_pairs), n_exp, 2, H, FFN,
                            reinterpret_cast<const _Float16*>(hh),
                            reinterpret_cast<_Float16*>(e_xr), ho, ps,
                            0, 128, nullptr, expert_down_rate);
                        if (!exl3_status(st, err)) return false;
                    } else {
                        for (const Slice& sl : hot_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            const __half* x = hx + size_t(sl.p0) * H;
                            hipError_t st = project_exl3_prefill(e.gate, x, hg + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                            if (st == hipSuccess)
                                st = project_exl3_prefill(e.up, x, hu + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                            if (!exl3_status(st, err)) return false;
                        }
                        pf_mark(pf_ev_gu);
                        kernels::launch_swiglu(hg + size_t(pc) * FFN, hu + size_t(pc) * FFN, hg + size_t(pc) * FFN, ph * FFN, ps);
                        kernels::launch_f32_to_fp16_batch(hg + size_t(pc) * FFN, hh + size_t(pc) * FFN, ph * FFN, ps);
                        pf_mark(pf_ev_sw);
                        for (const Slice& sl : hot_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            hipError_t st = project_exl3_prefill(e.down, hh + size_t(sl.p0) * FFN, ho + size_t(sl.p0) * H, e_xr, sl.m, ps);
                            if (!exl3_status(st, err)) return false;
                        }
                    }
                } else {
                    pf_mark(pf_ev_gu);
                    pf_mark(pf_ev_sw);
                }

                pf_mark(pf_ev_hot);
                // CASCADE: only now gate the previous generation's scatter.
                // The wait is stream-ordered after this mb's hot launches, so
                // the helper's cold tail-wave overlaps primary hot GEMMs.  In
                // legacy mode the same pre-hot flush as before has already run.
                if (use_cascade) finish_pending();
                // Defer this mb's cold wait + weighted scatter: under ASAP the
                // pending record is flushed at the other mb's post-dispatch /
                // pre-hot point, so dev1's cold chain overlaps that mb's work.
                // Single-batch flushes immediately (same order as before).
                pending.mb = mb; pending.mgen = mgen; pending.layer = l;
                pending.pair_base = pb;
                pending.off = f_off; pending.T = fT;
                pending.has_cold = has_cold; pending.cold_two = cold_two;
                pending.p2p = p2p_ok;
                pending.staged = staged;
                pending.exchange = exchange;
                pending.active = true;
                if (!use_asap) finish_pending();
            } else {
            // Gather token activation rows -> contiguous per-expert slices (pinned)
            parallel_elems(0, P, [&](size_t i) {
                std::memcpy(sh_perm_x + i * H, sh_x_fp16 + size_t(pair_src[i]) * H, size_t(H) * sizeof(__half));
            });
            pf_mark(pf_ev_gat);

            // 8060S Cold Experts first (overlaps R9700 hot work); everything is UMA.
            if (pc > 0) {
                if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
                hipSetDevice(rt_.helper().id);
                pf_mark(pf_ev_cs);
                const __half* cx = to_d1(sh_perm_x);
                float* cg = to_d1(sh_perm_g);
                float* cu = to_d1(sh_perm_u);
                __half* ch = to_d1(sh_perm_h);
                __half* cxr = to_d1(sh_xr_c);
                float* co = to_d1(sh_perm_out);
                for (const Slice& sl : cold_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    const __half* x = cx + size_t(sl.p0) * H;
                    hipError_t st = project_exl3_prefill(e.gate, x, cg + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                    if (st == hipSuccess)
                        st = project_exl3_prefill(e.up, x, cu + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
                pf_mark(pf_ev_cgu, hs);
                kernels::launch_swiglu(cg, cu, cg, pc * FFN, hs);
                kernels::launch_f32_to_fp16_batch(cg, ch, pc * FFN, hs);
                pf_mark(pf_ev_csw, hs);
                for (const Slice& sl : cold_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    hipError_t st = project_exl3_prefill(e.down, ch + size_t(sl.p0) * FFN, co + size_t(sl.p0) * H, cxr, sl.m, hs);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
                pf_mark(pf_ev_ce, hs);
                hipSetDevice(rt_.primary().id);
            } else {
                pf_mark(pf_ev_cs);
                pf_mark(pf_ev_cgu);
                pf_mark(pf_ev_csw);
                pf_mark(pf_ev_ce);
            }

            // R9700 Hot Experts (VRAM intermediates, output into the pinned buffer)
            if (ph > 0) {
                const __half* hx = to_d0(sh_perm_x);
                float* hg = b_hot_inter;
                float* hu = e_hu;
                __half* hh = e_hh;
                float* ho = to_d0(sh_perm_out);
                for (const Slice& sl : hot_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    const __half* x = hx + size_t(sl.p0) * H;
                    hipError_t st = project_exl3_prefill(e.gate, x, hg + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                    if (st == hipSuccess)
                        st = project_exl3_prefill(e.up, x, hu + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                    if (!exl3_status(st, err)) return false;
                }
                kernels::launch_swiglu(hg + size_t(pc) * FFN, hu + size_t(pc) * FFN, hg + size_t(pc) * FFN, ph * FFN, ps);
                kernels::launch_f32_to_fp16_batch(hg + size_t(pc) * FFN, hh + size_t(pc) * FFN, ph * FFN, ps);
                for (const Slice& sl : hot_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    hipError_t st = project_exl3_prefill(e.down, hh + size_t(sl.p0) * FFN, ho + size_t(sl.p0) * H, e_xr, sl.m, ps);
                    if (!exl3_status(st, err)) return false;
                }
            }

            hipStreamSynchronize(ps);
            if (pc > 0) hipStreamSynchronize(hs);
            pf_mark(pf_ev_hot);
            // Weighted scatter-add expert outputs back to token rows (host, pinned)
            parallel_elems(0, fT, [&](size_t i) {
                float* dst = sh_moe_out + i * H;
                const auto& plist = tok_pairs[i];
                if (plist.empty()) { std::memset(dst, 0, size_t(H) * sizeof(float)); return; }
                for (size_t j = 0; j < plist.size(); ++j) {
                    const int p = plist[j];
                    const float w = pair_w[p];
                    const float* src = sh_perm_out + size_t(p) * H;
                    if (j == 0) for (int e2 = 0; e2 < H; ++e2) dst[e2] = w * src[e2];
                    else        for (int e2 = 0; e2 < H; ++e2) dst[e2] += w * src[e2];
                }
            });
            hipMemcpyAsync(b_hot_out, sh_moe_out, size_t(fT) * H * sizeof(float), hipMemcpyHostToDevice, ps);
            kernels::launch_add_fp32_to_fp32(f_sh_out, b_hot_out, fT * H, ps);
            kernels::launch_gr_write_batch(f_R, f_sh_out, f_inj, fT, H, hc, ps);
            if (b_dflash_cap) {
                const int dslot = dflash2_.tap_slot_for_layer(l);
                if (dslot >= 0) {
                    const int rskip = DFlash2Drafter::window_tail_skip(mT, m_pos0, dflash_win_floor);
                    if (rskip < mT) {
                        kernels::launch_dflash2_stream_mean(m_R + size_t(rskip) * hc_dim,
                                                            b_dflash_cap + size_t(m0 + rskip) * size_t(spec_tap_width(H)),
                                                            mT - rskip, H, dslot, spec_tap_count(), ps);
                    }
                }
            }
            }
            pf_mark(pf_ev_moe);
            report_mb_progress(l, mb);
            } // for mb
            if (state_dump_enabled() && dump_layers_enabled()) {
                state_dump_line("pfL", pos0 + T, l, b_R, size_t(T) * hc_dim * sizeof(float));
            }
        }
        finish_pending(); // drain the last micro-batch's deferred scatter

        // DFly2 export: b_R now holds every token's final-layer streams for
        // this chunk — write records before the next chunk overwrites scratch.
        if (dfly2_exporter_ &&
            !dfly2_export_range(pos0, token_ids.data() + offset, T, b_R, ps, err)) {
            return false;
        }

        // If DFlash2 is loaded, commit captured 5-layer hidden states within the 2048 sliding window!
        if (dflash2_.is_loaded() && b_dflash_cap) {
            if (abc_active()) {
                if (!abc_capture_rows(b_dflash_cap, T, pos0, ps, err)) return false;
            } else {
                const int remaining_after = n_tot - (offset + T);
                if (remaining_after < DFlash2Drafter::kSlidingWindow) {
                    if (!dflash2_.commit_window(b_dflash_cap, T, pos0, dflash_win_floor, ps, err)) {
                        return false;
                    }
                    if (d_dflash_cap_) {
                        // Preserve the last committed token's 5-tap hidden capture in
                        // the canonical decode buffer; the batched prefill buffer is
                        // scratch and is overwritten by the next chunk/request.
                        hipMemcpyAsync(d_dflash_cap_, b_dflash_cap + size_t(T - 1) * size_t(spec_tap_width(H)),
                                       size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToDevice, ps);
                    }
                }
            }
        }

        // If MTP is loaded, sync MTP's KV cache on prompt tokens [offset .. offset + T - 1]
        if (mtp_.is_loaded()) {
            // Intermediate checkpoints need the residual before the next chunk.
            if (!gpu_status(hipMemcpyAsync(d_R_, b_R + size_t(T - 1) * hc_dim,
                    size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
            const int sync_end = (offset + T < n_tot) ? T : (T - 1);
            if (sync_end > 0) {
                if (!mtp_.prefill_kv_batch(token_ids.data() + offset + 1, b_R, pos0, sync_end, ps, err)) {
                    return false;
                }
            }
        }

        cur_pos_ += T;
        report_prefill_progress(offset + T, n_tot);
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), token_ids.begin() + offset, token_ids.begin() + offset + T);
        hist_note_appended(hist_base, T);
        if (abc_is_online() && abc_active()) {
            abc_online_.index_committed(cached_tokens_, cur_pos_, abc_context_len_);
        }
        if (dfork_.params().jp_graft.enabled)
            dfork_.pmi().add_tokens(token_ids.data() + offset, T);

        if (suffix_drafter_) suffix_drafter_->append_tokens(token_ids.data() + offset, T);
        note_ngram_tokens(token_ids.data() + offset, T);
        maybe_save_aligned_prefill_checkpoint(abs_end_pos, vis_injs && !vis_injs->empty(), fixed_prefix_pos, 0, stable_end);

        // On the final chunk, copy the last token's R[4, H] into d_R_ and run LM Head -> Argmax/Sample!
        if (offset + T >= n_tot) {
            if (!mtp_.is_loaded() &&
                !gpu_status(hipMemcpyAsync(d_R_, b_R + size_t(T - 1) * hc_dim,
                    size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
            if (lmhead_decode_fused()) hist_flush(ps); // fused argmax reads d_tok_hist_ inside the lm head
            if (graphs_ready_ && lm_graph_ && !dfly2_exporter_) {
                if (!gpu_status(hipGraphLaunch(lm_graph_, ps), err)) return false;
            } else {
                record_lm_head(ps);
            }
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            if (state_dump_enabled() && !lm_head_record_fused_) {
                state_dump_line("pfLogits", n_tot, -3, d_logits_,
                                size_t(tok_.vocab_size()) * sizeof(float));
            }
            if (!lm_head_record_fused_ && use_host_sampling()) {
                next_token = sample_from_logits(d_logits_, static_cast<int>(tok_.vocab_size()), ps);
                if (next_token < 0) { err = "sampling failed or no eligible token"; return false; }
            } else {
                next_token = *s_next_tok_;
            }
            if (state_dump_enabled()) {
                state_dump_line("pfR", n_tot, -2, b_R + size_t(T - 1) * hc_dim, size_t(hc_dim) * sizeof(float));
                std::fprintf(stderr, "[sd] prefill_end tok=%d\n", next_token);
                std::fflush(stderr);
            }
        }
    }

    // All pending combines have completed. Decode only needs the primary
    // and helper inference streams.
    free_prefill_cold_copy();

    if (prof) {
        std::vector<double> d;
        for (size_t i = 1; i < pf_rt_ts.size(); ++i) d.push_back(pf_rt_ts[i] - pf_rt_ts[i - 1]);
        std::sort(d.begin(), d.end());
        double sum = 0;
        for (double v : d) sum += v;
        std::fprintf(stderr,
                     "[pf-prof] layers=%zu gpu-rate ms/layer: avg=%.2f p50=%.2f "
                     "min=%.2f max=%.2f | host: wait=%.0fms bucket=%.0fms meta=%.0fms "
                     "| tasks/layer: A=%.0f B=%.0f C=%.0f/F=%.0f cB=%.0f cC=%.0f cT=%.0f/cF=%.0f\n",
                     pf_rt_ts.size(), d.empty() ? 0.0 : sum / d.size(),
                     d.empty() ? 0.0 : d[d.size() / 2], d.empty() ? 0.0 : d.front(),
                     d.empty() ? 0.0 : d.back(), pf_host_wait, pf_host_bucket,
                     pf_host_meta,
                     pf_rt_ts.empty() ? 0.0 : double(pf_nA) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nB) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nC) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nF) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nBc) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nCc) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nCt) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nFc) / pf_rt_ts.size());
        // GPU segment breakdown: half1 (attn/gdn+hcw), hc2+router, moe end.
        hipStreamSynchronize(ps);
        auto seg = [](const std::vector<hipEvent_t>& a, const std::vector<hipEvent_t>& b,
                      size_t off) {
            std::vector<float> v;
            for (size_t i = off; i < a.size() && i < b.size(); ++i) {
                float ms = 0;
                if (hipEventElapsedTime(&ms, a[i - off], b[i]) == hipSuccess)
                    v.push_back(ms);
            }
            double s = 0;
            for (float x : v) s += x;
            return v.empty() ? 0.0 : s / v.size();
        };
        std::fprintf(stderr,
                     "[pf-prof] gpu ms/layer: half1=%.2f hc2+rt=%.2f sh+inj=%.2f gat=%.2f gu=%.2f sw=%.2f down=%.2f cwait+scat=%.2f | cold(hs)=%.2f cgu=%.2f csw=%.2f cdn=%.2f\n",
                     seg(pf_ev_moe, pf_ev_h1, 1), seg(pf_ev_h1, pf_ev_rt, 0),
                     seg(pf_ev_rt, pf_ev_sh, 0), seg(pf_ev_sh, pf_ev_gat, 0),
                     seg(pf_ev_gat, pf_ev_gu, 0), seg(pf_ev_gu, pf_ev_sw, 0),
                     seg(pf_ev_sw, pf_ev_hot, 0), seg(pf_ev_hot, pf_ev_cw, 0),
                     seg(pf_ev_cs, pf_ev_ce, 0), seg(pf_ev_cs, pf_ev_cgu, 0),
                     seg(pf_ev_cgu, pf_ev_csw, 0), seg(pf_ev_csw, pf_ev_ce, 0));
        std::fprintf(stderr, "[pf-prof] scat+tail=%.2f\n",
                     seg(pf_ev_cw, pf_ev_moe, 0));
        auto flush_seg = [](const std::vector<hipEvent_t>& a,
                            const std::vector<hipEvent_t>& b) {
            double sum = 0;
            int n = 0;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                float ms = 0;
                if (hipEventElapsedTime(&ms, a[i], b[i]) == hipSuccess) {
                    sum += ms;
                    ++n;
                }
            }
            return n ? sum / n : 0.0;
        };
        std::fprintf(stderr,
                     "[pf-prof] pending-flush ms: exposed-cold-wait=%.3f scatter+write=%.3f flushes=%zu\n",
                     flush_seg(pf_ev_cw_start, pf_ev_cw),
                     flush_seg(pf_ev_cw, pf_ev_scat_done), pf_ev_cw.size());
        for (auto e : pf_ev_cw_start) hipEventDestroy(e);
        for (auto e : pf_ev_cw) hipEventDestroy(e);
        for (auto e : pf_ev_scat_done) hipEventDestroy(e);
        for (auto e : pf_ev_h1) hipEventDestroy(e);
        for (auto e : pf_ev_rt) hipEventDestroy(e);
        for (auto e : pf_ev_moe) hipEventDestroy(e);
        for (auto e : pf_ev_sh) hipEventDestroy(e);
        for (auto e : pf_ev_gat) hipEventDestroy(e);
        for (auto e : pf_ev_hot) hipEventDestroy(e);
        for (auto e : pf_ev_cs) hipEventDestroy(e);
        for (auto e : pf_ev_ce) hipEventDestroy(e);
        for (auto e : pf_ev_cgu) hipEventDestroy(e);
        for (auto e : pf_ev_csw) hipEventDestroy(e);
        for (auto e : pf_ev_gu) hipEventDestroy(e);
        for (auto e : pf_ev_sw) hipEventDestroy(e);
    }
    return true;
}

} // namespace uka
