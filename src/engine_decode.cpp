#include "engine_backend.hpp"
#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_export.hpp"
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
#include <thread>
#include <unistd.h>

// Only the KFD executable supplies this opt-in for immutable executable nodes.
extern "C" bool uka_native_fixed_ib(hipGraphExec_t) __attribute__((weak));

namespace uka {

using namespace engine_detail;

void UkaEngine::record_dflash_hidden_tap(int layer, hipStream_t ps) {
    if (!d_dflash_cap_) return;
    const int dslot = dflash2_.tap_slot_for_layer(layer);
    if (dslot >= 0) {
        kernels::launch_dflash2_stream_mean(d_R_, d_dflash_cap_, 1,
            ModelGeometry(model_.config()).hidden(), dslot, spec_tap_count(), ps);
    }
}



void UkaEngine::record_attention_input(int l, hipStream_t ps, float* residual,
                                       const float* ple, float* history, float* precomputed_key,
                                       const float* precomputed_value, bool ple_only) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const int hc = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr = geometry.hc_rank();
    const float eps = cfg.rms_eps;
    if (lw.has_ple) {
        if (!precomputed_key) {
            if (!project_pair(lw.ple_key, lw.ple_value, ple, d_ple_key_, d_ple_val_, hc_dim, H, H, ps)) {
                project(lw.ple_key,   ple, d_ple_key_, hc_dim, H, ps);
                project(lw.ple_value, ple, d_ple_val_, H,      H, ps);
            }
        }
        auto* key = precomputed_key ? precomputed_key : d_ple_key_;
        const auto* value = precomputed_value ? precomputed_value : d_ple_val_;
        kernels::launch_rms_norm_grouped(key, static_cast<const float*>(lw.ple_norm_key.ptr),   key, H, hc, hc, eps, ps);
        kernels::launch_rms_norm_grouped(residual,       static_cast<const float*>(lw.ple_norm_query.ptr), d_ple_qry_, H, hc, hc, eps, ps);
        kernels::launch_ple_gate(key, d_ple_qry_, d_ple_g_, H, hc, ps);
        kernels::launch_ple_mul_gate(value, d_ple_g_, d_ple_gated_, H, hc, ps);
        kernels::launch_rms_norm_grouped(d_ple_gated_, static_cast<const float*>(lw.ple_norm_conv.ptr), d_ple_norm_, H, hc, hc, eps, ps);
                kernels::launch_ple_dilated_conv_residual(residual, d_ple_gated_, d_ple_norm_, history,
                                                  static_cast<const float*>(lw.ple_conv1d.ptr), hc_dim, ps);
        kernels::launch_ple_history_advance(history, d_ple_norm_, hc_dim, ps);
    }

    if (ple_only) return;

    // Half 1: Fused HC read (16B-aligned UKA_Q8 + fused hc_inject!) -> GDN or QSA -> HC write
    kernels::launch_rms_norm_grouped(residual, static_cast<const float*>(lw.hc_attn_norm.ptr), d_xn_, H, hc, hc, eps, ps);
    if (exl3_ && H == 2560 && hc == 4 && hc_lr == 320 &&
        lw.hc_attn_down.type == TensorType::BF16 && lw.hc_attn_up.type == TensorType::BF16 &&
        lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_flash_hc_decode(lw.hc_attn_down.ptr, lw.hc_attn_up.ptr,
                                        static_cast<const float*>(lw.hc_attn_inject.ptr),
                                        d_xn_, d_lo_, d_gate_hc_, d_inject_, d_mixed_,
                                        d_x_fp16_, ps);
    } else if (lw.hc_attn_down.type == TensorType::UKA_Q8 && lw.hc_attn_up.type == TensorType::UKA_Q8 &&
        lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8(lw.hc_attn_down.ptr,
                                                   static_cast<const float*>(lw.hc_attn_inject.ptr),
                                                   d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8(lw.hc_attn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else if (lw.hc_attn_down.type == TensorType::Q8_0 && lw.hc_attn_up.type == TensorType::Q8_0 &&
               lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_q8_0(lw.hc_attn_down.ptr,
                                                 static_cast<const float*>(lw.hc_attn_inject.ptr),
                                                 d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(lw.hc_attn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        const bool fused_hc = lw.hc_attn_down.bf16_mirror && lw.hc_attn_inject.bf16_mirror;
        if (fused_hc) {
            kernels::launch_hc_down_silu_inject_bf16(lw.hc_attn_down.bf16_mirror, lw.hc_attn_inject.bf16_mirror,
                                                     d_xn_, d_lo_, d_inject_, hc_lr, hc, hc_dim, hc, ps);
        } else {
            project(lw.hc_attn_down, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        }
        if (mix_ && lw.hc_attn_up.bf16_mirror && H == 2048 && hc == 4 && hc_lr == 256) {
            kernels::launch_mix_hc_decode(lw.hc_attn_up.bf16_mirror, d_lo_, d_xn_, d_gate_hc_, d_mixed_, ps);
        } else {
            project(lw.hc_attn_up,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
        }
        if (!fused_hc) project(lw.hc_attn_inject, d_xn_, d_inject_, hc, hc_dim, ps);
    }
}

void UkaEngine::record_layer_pre(int l, hipStream_t ps, bool sparse, bool fused_m1,
                                 const SessionSlot* slot, const int32_t* batch_pos,
                                 float* residual, const float* ple, const AttentionInputs* inputs,
                                 bool device_route) {
    if (!residual) residual = d_R_;
    if (!inputs) record_attention_input(l, ps, residual, ple ? ple : d_ple_emb_,
                                           slot ? slot->ple_history : ple_hist_dev_);
    record_attention(l, ps, sparse, fused_m1, slot, slot ? batch_pos : dev0_ptr(s_pos_),
                     inputs, false);
    const auto& cfg = model_.config();
    kernels::launch_gr_write(residual, d_block_out_, inputs ? inputs->inject : d_inject_,
                             cfg.embedding_length, cfg.hc_count, ps);
    record_ffn_input(l, ps, residual, fused_m1, device_route);
}

static bool twx_recall_diag() {
    static const bool v = std::getenv("UKA_TWX_RECALL") != nullptr;
    return v;
}

void UkaEngine::record_attention(int l, hipStream_t ps, bool sparse, bool fused_m1,
                                 const SessionSlot* slot, const int32_t* position,
                                 const AttentionInputs* inputs, bool defer_projection) {
    const auto& cfg = model_.config();
    const auto rope = cfg.rope_params();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const float eps = cfg.rms_eps;
    const auto* state = slot ? &slot->layers[l] : nullptr;
    const auto* mixed = inputs ? inputs->mixed : d_mixed_;
    const bool half_input = exl3_ && !inputs && H == 2560 && geometry.hc_streams() == 4 &&
        geometry.hc_rank() == 320 && lw.hc_attn_down.type == TensorType::BF16 &&
        lw.hc_attn_up.type == TensorType::BF16 && lw.hc_attn_inject.type == TensorType::F32;
    auto* x16 = reinterpret_cast<_Float16*>(d_x_fp16_);
    auto* scratch = reinterpret_cast<_Float16*>(exl3_input_);
    if (lw.is_qsa) {
        auto* query = inputs ? inputs->query : d_q_full_;
        auto* key = inputs ? inputs->key : d_k_raw_;
        auto* value = inputs ? inputs->value : d_v_raw_;
        const int n_head = static_cast<int>(cfg.head_count);
        const int n_kv   = static_cast<int>(cfg.head_count_kv);
        const int hd     = geometry.attention_head_dim();
        if (!inputs) {
            if (half_input && lw.attn_k.matrix.valid() && lw.attn_v.matrix.valid() && lw.attn_q.matrix.valid()) {
                launch_exl3_gemv_f16_pair(lw.attn_k.matrix, lw.attn_v.matrix, x16, key, value, scratch, 1, ps);
                launch_exl3_gemv_f16(lw.attn_q.matrix, x16, query, scratch, 1, ps);
            } else if (lw.attn_q.type == TensorType::UKA_Q8 && lw.attn_k.type == TensorType::UKA_Q8 && lw.attn_v.type == TensorType::UKA_Q8) {
                kernels::launch_gemv_uka_q8_triple(lw.attn_q.ptr, query, n_head * 2 * hd,
                                                   lw.attn_k.ptr, key,  n_kv * hd,
                                                   lw.attn_v.ptr, value,  n_kv * hd, mixed, H, ps);
            } else if (lw.attn_q.type == TensorType::Q8_0 && lw.attn_k.type == TensorType::Q8_0 && lw.attn_v.type == TensorType::Q8_0) {
                kernels::launch_gemv_q8_0_triple(lw.attn_q.ptr, query, n_head * 2 * hd,
                                                 lw.attn_k.ptr, key,  n_kv * hd,
                                                 lw.attn_v.ptr, value,  n_kv * hd, mixed, H, ps);
            } else {
                if (!project_triple(lw.attn_k, lw.attn_v, lw.attn_q, mixed, key, value, query,
                                    n_kv * hd, n_kv * hd, n_head * 2 * hd, H, ps)) {
                    project(lw.attn_k, mixed, key, n_kv * hd, H, ps);
                    project(lw.attn_v, mixed, value, n_kv * hd, H, ps);
                    project(lw.attn_q, mixed, query, n_head * 2 * hd, H, ps);
                }
            }
        }
        if (kv_int8_) {
            auto* index = slot ? state->index : idx_k_cache_[l];
            kernels::launch_qsa_k_norm_rope_append_q8(key, value, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                      (slot ? state->key : k_cache_q8_[l]), (slot ? state->key_scale : k_scale_q8_[l]), (slot ? state->value : v_cache_q8_[l]), (slot ? state->value_scale : v_scale_q8_[l]),
                                                      n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                      position, max_seq_, rope, eps, ps);
            kernels::launch_qsa_q_norm_rope(query, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_fp16_,
                                            n_head, hd, static_cast<int>(cfg.rope_dim), position, rope, eps, ps);
            int active_tiles = 0;
            int dynamic_top_k = -1;
            if (decode_index_enabled_ && lw.has_indexer && index) {
                if (half_input && lw.idx_q_proj.matrix.valid())
                    launch_exl3_gemv_f16(lw.idx_q_proj.matrix, x16, exl3_index_, scratch, 1, ps);
                else if (exl3_) project(lw.idx_q_proj, mixed, exl3_index_, 640, H, ps);
                else project(lw.idx_k_proj, mixed, d_idx_raw_, 128, H, ps);
                kernels::launch_qsa_decode_pool_key(exl3_ ? exl3_index_ + 512 : d_idx_raw_, static_cast<const float*>(lw.idx_k_norm.ptr),
                    index, position, cfg.rope_dim, rope, eps, ps);
                if (sparse) {
                    if (!exl3_) project(lw.idx_q_proj, mixed, d_idx_raw_, 4 * 128, H, ps);
                    const auto* pos_ptr = fused_m1 ? position : nullptr;
                    kernels::launch_qsa_idx_q_norm_rope_batch(exl3_ ? exl3_index_ : d_idx_raw_, static_cast<const float*>(lw.idx_q_norm.ptr),
                        d_idx_query_, 1, 4, 128, cfg.rope_dim, cur_pos_, rope, eps, ps, pos_ptr);
                    const int tiles = (fused_m1 ? max_seq_ - 1 : cur_pos_) / 32 + 1;
                    const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                    kernels::launch_qsa_decode_select(d_idx_query_, index, d_idx_scores_, d_idx_tiles_,
                                                      tiles, top_k, ps, pos_ptr);
                    active_tiles = std::min(tiles, 40 + top_k);
                    if (fused_m1) dynamic_top_k = top_k;
                }
            }
            kernels::launch_qsa_decode_attn_gated_q8(d_q_fp16_, query,
                                                     (slot ? state->key : k_cache_q8_[l]), (slot ? state->key_scale : k_scale_q8_[l]), (slot ? state->value : v_cache_q8_[l]), (slot ? state->value_scale : v_scale_q8_[l]),
                                                     d_qsa_part_o_, d_qsa_part_m_, d_qsa_part_l_, d_attn_out_,
                                                     n_head, n_kv, hd, position, max_seq_, 1.0f / std::sqrt(float(hd)), ps,
                                                     active_tiles ? d_idx_tiles_ : nullptr, active_tiles, dynamic_top_k);
        } else {
            const bool remote_qsa = kv_offload_ && !slot && !inputs && !fused_m1;
            int remote_count = 0, remote_top_k = 0;
            if (!remote_qsa) {
                kernels::launch_qsa_k_norm_rope_append(key, value, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                       k_cache_[l], v_cache_[l], n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                       position, max_seq_, rope, eps, ps);
            }
            kernels::launch_qsa_q_norm_rope(query, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_fp16_,
                                            n_head, hd, static_cast<int>(cfg.rope_dim), position, rope, eps, ps);
            int active_tiles = 0;
            int dynamic_top_k = -1;
            if (decode_index_enabled_ && lw.has_indexer && idx_k_cache_[l] && mix_ && !twx_enabled_ &&
                (kv_offload_ || kv_fp16_index_env_enabled())) {
                project(lw.idx_q_proj, mixed, d_idx_fused_, static_cast<int>(cfg.indexer_qk_width()), H, ps);
                auto* index = idx_k_cache_[l];
                kernels::launch_qsa_decode_pool_key(d_idx_fused_ + 4 * 128, static_cast<const float*>(lw.idx_k_norm.ptr),
                    index, position, cfg.rope_dim, rope, eps, ps);
                if (sparse) {
                    kernels::launch_qsa_idx_q_norm_rope_batch(d_idx_fused_, static_cast<const float*>(lw.idx_q_norm.ptr),
                        d_idx_query_, 1, 4, 128, cfg.rope_dim, cur_pos_, rope, eps, ps,
                        fused_m1 ? position : nullptr);
                    const int tiles = (fused_m1 ? max_seq_ - 1 : cur_pos_) / 32 + 1;
                    const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                    const auto* pos_ptr = fused_m1 ? position : nullptr;
                    kernels::launch_qsa_decode_select(d_idx_query_, index, d_idx_scores_, d_idx_tiles_,
                                                      tiles, top_k, ps, pos_ptr);
                    active_tiles = std::min(tiles, 40 + top_k);
                    if (fused_m1) dynamic_top_k = top_k;
                }
            } else if (decode_index_enabled_ && lw.has_indexer && idx_k_cache_[l] && twx_enabled_) {
                project(lw.idx_q_proj, mixed, d_idx_fused_, static_cast<int>(cfg.indexer_qk_width()), H, ps);
                auto* index = idx_k_cache_[l];
                kernels::launch_qsa_decode_pool_key(d_idx_fused_ + 4 * 128, static_cast<const float*>(lw.idx_k_norm.ptr),
                    index, position, cfg.rope_dim, rope, eps, ps);
                const int qi = int((uint32_t(l) + 1) / cfg.full_attention_interval) - 1;
                // Submit the staged row and query together with KV, so the
                // final tile list never leaves the helper during plain decode.
                const bool defer = remote_qsa && twx_helper_ && sparse &&
                                   cur_pos_ + 1 > twx_min_seq_ && !twx_recall_diag();
                append_twx(l, qi, 0, 1, ps, position, defer);
                if (sparse) {
                    kernels::launch_qsa_idx_q_norm_rope_batch(d_idx_fused_, static_cast<const float*>(lw.idx_q_norm.ptr),
                        d_idx_query_, 1, 4, 128, cfg.rope_dim, cur_pos_, rope, eps, ps,
                        fused_m1 ? position : nullptr);
                    kernels::launch_qsa_twx_query(d_idx_query_, d_twx_proj_bt_ + size_t(qi) * 64 * 128,
                        d_twx_query_, ps);
                    const int tiles = (fused_m1 ? max_seq_ - 1 : cur_pos_) / 32 + 1;
                    const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                    const auto* pos_ptr = fused_m1 ? position : nullptr;
                    const bool coarse = cur_pos_ + 1 > twx_min_seq_;
                    if (coarse) {
                        const int cand_count = std::min({256, (twx_m_blocks_ + 7) / 8, std::max(0, tiles - 40)});
                        if (defer) {
                            remote_count = cand_count;
                            remote_top_k = top_k;
                        } else if (twx_helper_) {
                            if (!helper_twx(l, 0, 0, tiles, top_k, cand_count, false, ps)) return;
                        } else {
                            kernels::launch_qsa_twx_tile_scores(d_idx_query_, d_twx_query_, twx_mean_cache_[l],
                                twx_code_cache_[l], d_idx_scores_, tiles, pos_ptr, top_k, ps);
                            kernels::launch_qsa_twx_select_candidates(d_idx_scores_, d_twx_candidates_,
                                tiles, cand_count, ps, pos_ptr);
                        }
                        if (!defer) {
                            kernels::launch_qsa_twx_rescore_candidates(d_idx_query_, index, d_twx_candidates_,
                                d_twx_candidate_scores_, cand_count, ps);
                            kernels::launch_qsa_twx_select_final(d_twx_candidate_scores_, d_twx_candidates_,
                                d_idx_tiles_, tiles, top_k, cand_count, ps, pos_ptr);
                        }
                    } else {
                        // Short histories are cheap enough for the native indexer: bypass the
                        // compressed two-stage path instead of paying approximation error.
                        kernels::launch_qsa_decode_select(d_idx_query_, index, d_idx_scores_, d_idx_tiles_,
                                                          tiles, top_k, ps, pos_ptr);
                    }
                    if (twx_recall_diag() && coarse && !fused_m1) {
                        static bool logged = false;
                        if (!logged) {
                            std::fprintf(stderr, "[uka] Twindex recall diagnostic active (layer %d, pos %d)\n", l, cur_pos_);
                            logged = true;
                        }
                        kernels::launch_qsa_decode_tile_scores_only(d_idx_query_, index, d_idx_exact_scores_,
                                                                    tiles, top_k, ps, nullptr);
                        int32_t approx[kernels::kMaxSparseTiles], exact[kernels::kMaxSparseTiles];
                        std::vector<float> exact_scores(tiles);
                        const bool copied_scores = hipMemcpyAsync(exact_scores.data(), d_idx_exact_scores_,
                                                                  size_t(tiles) * sizeof(float), hipMemcpyDeviceToHost, ps) == hipSuccess;
                        hipStreamSynchronize(ps);
                        kernels::launch_qsa_decode_select_tiles_only(d_idx_exact_scores_, d_idx_exact_tiles_,
                                                                     tiles, top_k, ps, nullptr);
                        hipStreamSynchronize(ps);
                        if (copied_scores &&
                            hipMemcpy(approx, d_idx_tiles_, sizeof(approx), hipMemcpyDeviceToHost) == hipSuccess &&
                            hipMemcpy(exact, d_idx_exact_tiles_, sizeof(exact), hipMemcpyDeviceToHost) == hipSuccess) {
                            std::vector<char> in_exact(tiles, 0);
                            int exact_top1 = -1;
                            float exact_best = -1e30f;
                            for (int t = 8; t < tiles - 32; ++t) {
                                if (exact_scores[t] > exact_best) {
                                    exact_best = exact_scores[t];
                                    exact_top1 = t;
                                }
                            }
                            bool approx_has_top1 = false;
                            for (int i = 0; i < top_k; ++i) {
                                const int t = exact[8 + i];
                                if (t >= 0 && t < tiles) in_exact[t] = true;
                            }
                            for (int i = 0; i < top_k; ++i) {
                                const int t = approx[8 + i];
                                if (t == exact_top1) approx_has_top1 = true;
                                if (t >= 0 && t < tiles && in_exact[t]) ++twx_recall_hits_;
                                ++twx_recall_total_;
                            }
                            twx_top1_hits_ += approx_has_top1 ? 1 : 0;
                            ++twx_top1_total_;
                        }
                    }
                    active_tiles = std::min(tiles, 40 + top_k);
                    if (fused_m1) dynamic_top_k = top_k;
                }
            }
            if (remote_qsa) {
                record_kvoffload_attention(l, n_head, n_kv, hd, active_tiles, dynamic_top_k, ps,
                                           remote_count, remote_top_k);
            } else if (active_tiles) {
                kernels::launch_qsa_decode_attn_gated_sparse(d_q_fp16_, query, k_cache_[l], v_cache_[l],
                                                  d_qsa_part_o_, d_qsa_part_m_, d_qsa_part_l_, d_attn_out_,
                                                  n_head, n_kv, hd, position, max_seq_, 1.0f / std::sqrt(float(hd)), ps,
                                                  d_idx_tiles_, active_tiles, dynamic_top_k);
            } else {
                kernels::launch_qsa_decode_attn_gated(d_q_fp16_, query, k_cache_[l], v_cache_[l],
                                                  d_qsa_part_o_, d_qsa_part_m_, d_qsa_part_l_, d_attn_out_,
                                                  n_head, n_kv, hd, position, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
            }
        }
        if (!defer_projection) project(lw.attn_output, d_attn_out_, d_block_out_, H, n_head * hd, ps);
    } else {
        auto* qkv = inputs ? inputs->query : d_qkv_;
        auto* gate = inputs ? inputs->key : d_z_;
        auto* conv = slot ? state->gdn_conv : gdn_conv_base(l);
        auto* recurrent = slot ? state->gdn_state : gdn_state_base(l);
        const int S   = static_cast<int>(cfg.ssm_state_size);
        const int h_k = geometry.key_heads();
        const int h_v = geometry.value_heads();
        const int V   = static_cast<int>(cfg.ssm_inner_size);
        const int qk  = S * h_k;
        if (!inputs) {
            if (half_input && lw.attn_qkv.matrix.valid() && lw.attn_gate.matrix.valid()) {
                launch_exl3_gemv_f16_pair(lw.attn_qkv.matrix, lw.attn_gate.matrix, x16, qkv, gate, scratch, 1, ps);
            } else if (lw.attn_qkv.type == TensorType::UKA_Q8 && lw.attn_gate.type == TensorType::UKA_Q8) {
                kernels::launch_gemv_uka_q8_pair(lw.attn_qkv.ptr, qkv, gdn_width_,
                                                 lw.attn_gate.ptr, gate, V, mixed, H, ps);
            } else if (lw.attn_qkv.type == TensorType::Q8_0 && lw.attn_gate.type == TensorType::Q8_0) {
                kernels::launch_gemv_q8_0_pair(lw.attn_qkv.ptr, qkv, gdn_width_,
                                               lw.attn_gate.ptr, gate, V, mixed, H, ps);
            } else {
                if (!project_pair(lw.attn_qkv, lw.attn_gate, mixed, qkv, gate, gdn_width_, V, H, ps)) {
                    project(lw.attn_qkv,  mixed, qkv, gdn_width_, H, ps);
                    project(lw.attn_gate, mixed, gate,   V,     H, ps);
                }
            }
        }
        // The verify kernels also support a single token. Keep this experimental
        // decode path opt-in; the original launches remain the default.
        const char* fuse_env = std::getenv("UKA_GDN_DECODE_FUSE");
        if (!mix_ && fuse_env && std::strcmp(fuse_env, "1") == 0 && S == 128 &&
            h_k > 0 && h_v % h_k == 0 && gdn_width_ == (2 * h_k + h_v) * S) {
            kernels::launch_gdn_verify_prep(
                conv, conv, qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                nullptr, d_h_, nullptr, nullptr, nullptr,
                static_cast<const float*>(lw.ssm_alpha.ptr), static_cast<const float*>(lw.ssm_beta.ptr),
                mixed, H, static_cast<const float*>(lw.ssm_dt_bias.ptr), static_cast<const float*>(lw.ssm_a.ptr),
                d_gdn_gate_, d_beta_, d_gdn_decode_ctr_, 1, gdn_width_, h_k, h_v, eps, true, ps);
            const bool expand_qk = exl3_ && !gdn_decode_fuse_io();
            if (expand_qk) launch_exl3_expand_qk(d_h_, exl3_qk_, h_k, h_v, S, ps);
            kernels::launch_gdn_verify_step_norm(
                recurrent, recurrent, expand_qk ? exl3_qk_ : d_h_,
                expand_qk ? exl3_qk_ + V : d_h_ + qk, d_h_ + 2 * qk,
                gdn_width_, expand_qk ? h_v : h_k, d_gdn_gate_, d_beta_, gate,
                static_cast<const float*>(lw.ssm_norm.ptr), d_y_, d_gdn_decode_ctr_,
                1, h_v, S, eps, ps, exl3_ && !expand_qk ? h_v / h_k : 0);
        } else {
            const bool mix_fused_step = mix_ && S == 128 && h_k > 0 && h_v % h_k == 0 &&
                                        gdn_width_ == (2 * h_k + h_v) * S &&
                                        lw.ssm_alpha.type == TensorType::MIX1 &&
                                        lw.ssm_beta.type == TensorType::MIX1;
            if (mix_fused_step) {
                const auto* alpha = inputs ? inputs->alpha : nullptr;
                const auto* beta = inputs ? inputs->beta : nullptr;
                if (!alpha && !project_pair(lw.ssm_alpha, lw.ssm_beta, mixed, d_alpha_, d_beta_, h_v, h_v, H, ps)) {
                    project(lw.ssm_alpha, mixed, d_alpha_, h_v, H, ps);
                    project(lw.ssm_beta,  mixed, d_beta_,  h_v, H, ps);
                }
                kernels::launch_gdn_verify_prep(
                    conv, conv, qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                    nullptr, alpha ? d_h_ : nullptr, exl3_qk_,
                    alpha ? alpha : d_alpha_, beta ? beta : d_beta_, nullptr, nullptr,
                    mixed, H, static_cast<const float*>(lw.ssm_dt_bias.ptr), static_cast<const float*>(lw.ssm_a.ptr),
                    d_gdn_gate_, d_beta_, d_gdn_decode_ctr_, 1, gdn_width_, h_k, h_v, eps, true, ps);
                kernels::launch_gdn_verify_step_norm(
                    recurrent, recurrent, exl3_qk_, exl3_qk_ + V, exl3_qk_ + 2 * V,
                    size_t(3) * V, h_v, d_gdn_gate_, d_beta_, gate,
                    static_cast<const float*>(lw.ssm_norm.ptr), d_y_, d_gdn_decode_ctr_,
                    1, h_v, S, eps, ps, 0);
            } else {
                kernels::launch_gdn_conv_silu_l2(conv, conv, qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                 d_h_, gdn_width_, h_k, S, eps, ps);
                const bool precomputed = inputs && inputs->alpha;
                if (!precomputed && lw.ssm_alpha.type == TensorType::F32 && lw.ssm_beta.type == TensorType::F32) {
                    kernels::launch_gdn_fused_ab_gate(static_cast<const float*>(lw.ssm_alpha.ptr),
                                                      static_cast<const float*>(lw.ssm_beta.ptr),
                                                      static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                      static_cast<const float*>(lw.ssm_a.ptr),
                                                      mixed, d_beta_, d_gdn_gate_, h_v, H, ps);
                } else if (!precomputed) {
                    if (!project_pair(lw.ssm_alpha, lw.ssm_beta, mixed, d_alpha_, d_beta_, h_v, h_v, H, ps)) {
                        project(lw.ssm_alpha, mixed, d_alpha_, h_v, H, ps);
                        project(lw.ssm_beta,  mixed, d_beta_,  h_v, H, ps);
                    }
                    kernels::launch_gdn_chunk_alpha_beta_gate(d_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                              static_cast<const float*>(lw.ssm_a.ptr), d_beta_, d_gdn_gate_, 1, h_v, ps);
                }
                const bool expand_qk = exl3_ || mix_;
                if (expand_qk) launch_exl3_expand_qk(d_h_, exl3_qk_, h_k, h_v, S, ps);
                kernels::launch_gdn_step_out_norm(recurrent, recurrent, expand_qk ? exl3_qk_ : d_h_,
                                                  expand_qk ? exl3_qk_ + V : d_h_ + qk, d_h_ + 2 * qk,
                                                  precomputed ? inputs->alpha : d_gdn_gate_,
                                                  precomputed ? inputs->beta : d_beta_, gate,
                                                  static_cast<const float*>(lw.ssm_norm.ptr),
                                                  d_y_, expand_qk ? h_v : h_k, h_v, S, eps, ps);
            }
        }
        if (!defer_projection) project(lw.ssm_out, d_y_, d_block_out_, H, V, ps);
    }

}

void UkaEngine::record_ffn_input(int l, hipStream_t ps, float* residual, bool fused_m1, bool device_route) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const int hc = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr = geometry.hc_rank();
    const float eps = cfg.rms_eps;

    // Half 2 pre-MoE: Fused HC read (including hc_ffn_inject!) + Router Top-10 + Q8_1 activation publish
    kernels::launch_rms_norm_grouped(residual, static_cast<const float*>(lw.hc_ffn_norm.ptr), d_xn_, H, hc, hc, eps, ps);
    const bool fuse_activation = fused_m1;
    bool published_fp16 = false;
    const float* logits = nullptr;
    if (exl3_ && H == 2560 && hc == 4 && hc_lr == 320 &&
        lw.hc_ffn_down.type == TensorType::BF16 && lw.hc_ffn_up.type == TensorType::BF16 &&
        lw.hc_ffn_inject.type == TensorType::F32 && geometry.experts() == 512 &&
        lw.ffn_gate_inp.type == TensorType::F32 && !lw.ffn_gate_inp.bf16_mirror) {
        kernels::launch_flash_hc_decode(lw.hc_ffn_down.ptr, lw.hc_ffn_up.ptr,
                                        static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                        d_xn_, d_lo_, d_gate_hc_, d_inject_, d_mixed_, d_x_fp16_, ps);
        kernels::launch_flash_router(static_cast<const float*>(lw.ffn_gate_inp.ptr),
                                     d_mixed_, d_router_logits_, d_x_fp16_,
                                     !fused_m1 || lw.m1_has_cold ? dev0_ptr(s_x_fp16_) : nullptr, ps);
        logits = d_router_logits_;
        published_fp16 = true;
    } else if (lw.hc_ffn_down.type == TensorType::UKA_Q8 && lw.hc_ffn_up.type == TensorType::UKA_Q8 &&
        lw.hc_ffn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8(lw.hc_ffn_down.ptr,
                                                   static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                                   d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8(lw.hc_ffn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else if (lw.hc_ffn_down.type == TensorType::Q8_0 && lw.hc_ffn_up.type == TensorType::Q8_0 &&
               lw.hc_ffn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_q8_0(lw.hc_ffn_down.ptr,
                                                 static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                                 d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(lw.hc_ffn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        const bool fused_hc = lw.hc_ffn_down.bf16_mirror && lw.hc_ffn_inject.bf16_mirror;
        if (fused_hc) {
            kernels::launch_hc_down_silu_inject_bf16(lw.hc_ffn_down.bf16_mirror, lw.hc_ffn_inject.bf16_mirror,
                                                     d_xn_, d_lo_, d_inject_, hc_lr, hc, hc_dim, hc, ps);
        } else {
            project(lw.hc_ffn_down, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        }
        if (!fuse_activation && mix_ && lw.hc_ffn_up.bf16_mirror && H == 2048 && hc == 4 && hc_lr == 256) {
            kernels::launch_mix_hc_decode(lw.hc_ffn_up.bf16_mirror, d_lo_, d_xn_, d_gate_hc_, d_mixed_, ps);
        } else {
            project(lw.hc_ffn_up,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps,
                fuse_activation ? d_x_fp16_ : nullptr, fuse_activation && lw.m1_has_cold ? dev0_ptr(s_x_fp16_) : nullptr);
        }
        published_fp16 = fuse_activation;
        if (!fused_hc) project(lw.hc_ffn_inject, d_xn_, d_inject_, hc, hc_dim, ps);
    }

    record_router(l, ps, fused_m1, published_fp16, logits, device_route);
}

void UkaEngine::record_final_hc(hipStream_t ps, const float* residual) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H = geometry.hidden();
    const int hc = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr = geometry.hc_rank();
    const float eps = cfg.rms_eps;

    kernels::launch_rms_norm_grouped(residual ? residual : d_R_, static_cast<const float*>(w_out_hc_norm_.ptr), d_xn_, H, hc, hc, eps, ps);
    if (w_out_hc_down_.type == TensorType::UKA_Q8 && w_out_hc_up_.type == TensorType::UKA_Q8) {
        kernels::launch_hc_down_silu_uka_q8(w_out_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8(w_out_hc_up_.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else if (w_out_hc_down_.type == TensorType::Q8_0 && w_out_hc_up_.type == TensorType::Q8_0) {
        kernels::launch_hc_down_silu_q8_0(w_out_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(w_out_hc_up_.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        project(w_out_hc_down_, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        project(w_out_hc_up_,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    }

}

void UkaEngine::destroy_m1_decode_graph_slot(int parity) {
    m1_decode_capture_attempted_[parity] = false;
    m1_decode_graph_dflash_[parity] = false;
    if (m1_primary_decode_graph_[parity]) {
        hipGraphExecDestroy(m1_primary_decode_graph_[parity]);
        m1_primary_decode_graph_[parity] = nullptr;
    }
    for (auto event : m1_primary_publish_[parity]) if (event) hipEventDestroy(event);
    m1_primary_publish_[parity].clear();
    if (m1_helper_decode_graph_[parity] || !m1_helper_publish_[parity].empty()) {
        hipSetDevice(rt_.helper().id);
        if (m1_helper_decode_graph_[parity]) hipGraphExecDestroy(m1_helper_decode_graph_[parity]);
        m1_helper_decode_graph_[parity] = nullptr;
        for (auto event : m1_helper_publish_[parity]) if (event) hipEventDestroy(event);
        m1_helper_publish_[parity].clear();
        hipSetDevice(rt_.primary().id);
    }
}

void UkaEngine::destroy_m1_decode_graphs() {
    destroy_m1_decode_graph_slot(0);
    destroy_m1_decode_graph_slot(1);
}

hipError_t UkaEngine::record_m1_decode_helper(int parity) {
    const auto hs = rt_.helper_stream();
    auto* phase = dev1_ptr(s_m1_graph_phase_);
    for (size_t l = 0; l < layers_.size(); ++l) {
        if (!layers_[l].m1_has_cold) continue;
        const uint32_t ready = 2 * l + 1;
        auto st = hipStreamWaitValue32(hs, phase, ready, hipStreamWaitValueEq);
        if (st == hipSuccess) st = record_exl3_m1_experts(true);
        if (st == hipSuccess) st = hipEventRecordWithFlags(m1_helper_publish_[parity][l], hs, hipEventRecordExternal);
        if (st == hipSuccess) st = hipStreamWriteValue32(hs, phase, ready + 1, 0);
        if (st != hipSuccess) return st;
    }
    return hipSuccess;
}

void UkaEngine::build_m1_decode_graphs(bool sparse) {
    const int parity = gdn_parity_ ? 1 : 0;
    destroy_m1_decode_graph_slot(parity);
    // Capture each device independently. Each cold layer has two distinct
    // phases: its route and input are ready, then its helper output is ready.
    // A phase cannot repeat before both graphs complete a token.
    auto capture = [](hipStream_t stream, hipGraphExec_t& exec, auto record) {
        auto st = hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed);
        if (st != hipSuccess) return st;
        st = record();
        hipGraph_t graph = nullptr;
        const auto ended = hipStreamEndCapture(stream, &graph);
        if (st == hipSuccess) st = ended;
        if (st == hipSuccess) st = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        if (graph) hipGraphDestroy(graph);
        if (st == hipSuccess) upload_graph_exec(exec, stream);
        return st;
    };
    auto create_publish_events = [&](std::vector<hipEvent_t>& events) {
        events.resize(layers_.size());
        for (size_t l = 0; l < layers_.size(); ++l) {
            if (!layers_[l].m1_has_cold) continue;
            const auto st = hipEventCreateWithFlags(&events[l], hipEventDisableTiming | hipEventReleaseToSystem);
            if (st != hipSuccess) return st;
        }
        return hipSuccess;
    };
    const auto ps = rt_.primary_stream();
    auto st = create_publish_events(m1_primary_publish_[parity]);
    if (st == hipSuccess) st = capture(ps, m1_primary_decode_graph_[parity], [&] {
        auto* phase = dev0_ptr(s_m1_graph_phase_);
        for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
            const bool cold = layers_[l].m1_has_cold;
            const uint32_t ready = 2 * l + 1;
            record_layer_pre(l, ps, sparse, /*fused_m1=*/true);
            auto step = record_m1_route(l);
            if (step == hipSuccess && cold) {
                step = hipEventRecordWithFlags(m1_primary_publish_[parity][l], ps, hipEventRecordExternal);
            }
            if (step == hipSuccess && cold) step = hipStreamWriteValue32(ps, phase, ready, 0);
            if (step != hipSuccess) return step;
            record_layer_shared(l, ps, /*reuse_m1_input=*/true);
            step = record_exl3_m1_experts(false);
            if (step == hipSuccess && cold) step = hipStreamWaitValue32(ps, phase, ready + 1, hipStreamWaitValueEq);
            if (step != hipSuccess) return step;
            record_m1_combine();
            record_dflash_hidden_tap(l, ps);
        }
        record_lm_head(ps);
        return hipGetLastError();
    });
    if (st == hipSuccess && std::any_of(layers_.begin(), layers_.end(),
                                      [](const auto& lw) { return lw.m1_has_cold; })) {
        hipSetDevice(rt_.helper().id);
        st = create_publish_events(m1_helper_publish_[parity]);
        if (st == hipSuccess) {
            st = capture(rt_.helper_stream(), m1_helper_decode_graph_[parity],
                         [this, parity] { return record_m1_decode_helper(parity); });
        }
        hipSetDevice(rt_.primary().id);
    }
    if (st != hipSuccess) {
        std::fprintf(stderr, "[uka] EXL3 M=1 decode graph capture failed: %s\n", hipGetErrorString(st));
        destroy_m1_decode_graph_slot(parity);
    } else {
        std::fprintf(stderr, "[uka] EXL3 M=1 decode graphs enabled (%d launches/token)\n",
                     m1_helper_decode_graph_[parity] ? 2 : 1);
    }
    m1_decode_capture_attempted_[parity] = true;
    m1_decode_graph_sparse_[parity] = sparse;
    m1_decode_graph_dflash_[parity] = d_dflash_cap_ != nullptr;
}

void UkaEngine::rebuild_mix_token_graph(hipStream_t ps) {
    // Drop the previous LM arguments even if recapture fails. Decode can
    // always use the layer graphs and the current standalone LM head.
    if (mix_token_graph_) hipGraphExecDestroy(mix_token_graph_);
    mix_token_graph_ = nullptr;
    mix_token_graph_parity_ = -1;
    mix_single_ib_ = false;
    if (kv_offload_) return; // Remote QSA switches devices and streams.
    const int n_layers = static_cast<int>(layers_.size());
    const char* token_graph_env = std::getenv("UKA_MIX_TOKEN_GRAPH");
    if (mix_ && device_moe_decode_ && (!token_graph_env || std::strcmp(token_graph_env, "0") != 0)) {
        hipGraph_t tg = nullptr;
        const bool native_backend = rt_.primary().name.find("native KFD") != std::string::npos;
        bool ple_xfer_graph = native_backend && !model_.config().disable_ple;
        const char* d3 = std::getenv("UKA_MIX_SINGLE_IB");
        const bool single = ple_xfer_graph && uka_native_fixed_ib && (!d3 || std::strcmp(d3, "0") != 0);
        if (!single && ple_xfer_graph && !ev_ple_ready_)
            ple_xfer_graph = hipEventCreateWithFlags(&ev_ple_ready_, hipEventDisableTiming) == hipSuccess;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) == hipSuccess) {
            const ModelGeometry geometry(model_.config());
            const int H = geometry.hidden();
            const int hc = geometry.hc_streams();
            bool ple_capture_ok = true;
            bool ple_wait_pending = ple_xfer_graph;
            if (single) {
                // The mapped input token is consumed before the LM head writes its successor.
                embed_mix(dev0_ptr(s_next_tok_), 0, d_R_, 1, ps);
            } else if (ple_xfer_graph) {
                hipStream_t xs = rt_.primary_xfer_stream();
                ple_capture_ok = hipMemcpyAsync(d_ple_emb_, s_ple_emb_host_, H * sizeof(float),
                                                hipMemcpyHostToDevice, xs) == hipSuccess;
                ple_capture_ok = ple_capture_ok && hipEventRecord(ev_ple_ready_, xs) == hipSuccess;
            }
            for (int l = 0; l < n_layers; ++l) {
                if (ple_wait_pending && layers_[l].has_ple) {
                    // Native graph instantiation lowers mapped copies to compute kernels.
                    if (single)
                        ple_capture_ok = hipMemcpyAsync(d_ple_emb_, s_ple_emb_host_, H * sizeof(float),
                                                        hipMemcpyHostToDevice, ps) == hipSuccess;
                    else
                        ple_capture_ok = ple_capture_ok && hipStreamWaitEvent(ps, ev_ple_ready_, 0) == hipSuccess;
                    ple_wait_pending = false;
                }
                record_layer_pre(l, ps, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, true);
                record_layer_shared(l, ps);
                record_mix_experts(l, d_mixed_, d_router_ids_, d_router_w_, d_sh_out_, 1, ps);
                kernels::launch_gr_write(d_R_, d_sh_out_, d_inject_, H, hc, ps);
            }
            record_lm_head(ps);
            if (single)
                ple_capture_ok = ple_capture_ok && !ple_wait_pending &&
                    hipMemcpyAsync(s_router_history_, d_router_history_, size_t(n_layers) * 16 * sizeof(int32_t),
                                   hipMemcpyDeviceToHost, ps) == hipSuccess;
            if (hipStreamEndCapture(ps, &tg) == hipSuccess && tg) {
                hipGraphExec_t candidate = nullptr;
                if (ple_capture_ok &&
                    hipGraphInstantiate(&candidate, tg, nullptr, nullptr, 0) == hipSuccess) {
                    if (single && !uka_native_fixed_ib(candidate)) {
                        hipGraphExecDestroy(candidate);
                        hipGraphDestroy(tg);
                        return;
                    }
                    mix_token_graph_ = candidate;
                    mix_single_ib_ = single;
                    mix_token_graph_parity_ = gdn_parity_ ? 1 : 0;
                    upload_graph_exec(mix_token_graph_, ps);
                } else if (candidate) {
                    hipGraphExecDestroy(candidate);
                }
                hipGraphDestroy(tg);
            }
        }
    }
}

void UkaEngine::build_graphs() {
    destroy_graphs();
    hipSetDevice(rt_.primary().id);
    hipEventCreateWithFlags(&ev_primary_, hipEventDisableTiming);
    hipEventCreateWithFlags(&ev_tree_build_, hipEventDisableTiming);
    hipEventCreateWithFlags(&ev_tree_hot_, hipEventDisableTiming);
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipEventCreateWithFlags(&ev_helper_, hipEventDisableTiming);
        hipEventCreateWithFlags(&ev_tree_cold_, hipEventDisableTiming);
        hipSetDevice(rt_.primary().id);
    }
    if (std::getenv("UKA_NO_GRAPH") != nullptr) return;
    hipStream_t ps = rt_.primary_stream();
    if (s_m1_router_history_) {
        // The expert grids use the same buffers and capacity in every layer.
        auto capture_m1 = [this](hipStream_t stream, bool cold, hipGraphExec_t& exec) {
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) return;
            const auto launched = record_exl3_m1_experts(cold);
            hipGraph_t graph = nullptr;
            const auto captured = hipStreamEndCapture(stream, &graph);
            if (captured == hipSuccess && graph && launched == hipSuccess) {
                if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) exec = nullptr;
            }
            if (graph) hipGraphDestroy(graph);
        };
        capture_m1(ps, false, m1_hot_graph_);
        if (std::any_of(layers_.begin(), layers_.end(), [](const auto& lw) { return lw.m1_has_cold; })) {
            hipSetDevice(rt_.helper().id);
            capture_m1(rt_.helper_stream(), true, m1_cold_graph_);
            hipSetDevice(rt_.primary().id);
        }
    }
    const int n_layers = static_cast<int>(layers_.size());
    pre_graphs_.assign(n_layers, nullptr);
    shared_graphs_.assign(n_layers, nullptr);
    decode_layer_graphs_.assign(n_layers, nullptr);
    // GDN layers bake the active parity pool slot pointers; forward_token only
    // replays these graphs while gdn_parity_ matches this capture parity.
    decode_graphs_parity_ = gdn_parity_;

    for (int l = 0; l < n_layers; ++l) {
        // Keep helper transfers and cross-device events outside capture.
        const bool local = !kv_offload_ || !layers_[l].is_qsa;
        if (local) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
            record_layer_pre(l, ps, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, device_moe_decode_);
            if (hipStreamEndCapture(ps, &g) != hipSuccess || !g) { destroy_graphs(); return; }
            if (hipGraphInstantiate(&pre_graphs_[l], g, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(g);
                destroy_graphs();
                return;
            }
            upload_graph_exec(pre_graphs_[l], ps);
            hipGraphDestroy(g);
        }

        hipGraph_t sg = nullptr;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
        record_layer_shared(l, ps, /*reuse_m1_input=*/bool(exl3_));
        if (hipStreamEndCapture(ps, &sg) != hipSuccess || !sg) { destroy_graphs(); return; }
        if (hipGraphInstantiate(&shared_graphs_[l], sg, nullptr, nullptr, 0) != hipSuccess) {
            hipGraphDestroy(sg);
            destroy_graphs();
            return;
        }
        upload_graph_exec(shared_graphs_[l], ps);
        hipGraphDestroy(sg);

        if (local && device_moe_decode_) {
            const auto& cfg = model_.config();
            const ModelGeometry geometry(cfg);
            const auto& lw = layers_[l];
            const int H = geometry.hidden();
            const int FFN = geometry.expert_hidden();
            const int hc = geometry.hc_streams();
            const int k_used = geometry.experts_per_token();
            hipGraph_t fg = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
            record_layer_pre(l, ps, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, true);
            record_layer_shared(l, ps);
            if (mix_) {
                record_mix_experts(l, d_mixed_, d_router_ids_, d_router_w_, d_sh_out_, 1, ps);
                kernels::launch_gr_write(d_R_, d_sh_out_, d_inject_, H, hc, ps);
            } else {
                dispatch_gguf_device_experts(lw, d_router_ids_, d_router_w_, d_x_q8_1_, d_x_fp16_,
                d_hot_inter_, d_hot_out_, H, FFN, k_used, ps);
                kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                         true, false, d_inject_, d_R_, H, hc, ps);
            }
            if (hipStreamEndCapture(ps, &fg) != hipSuccess || !fg) { destroy_graphs(); return; }
            if (hipGraphInstantiate(&decode_layer_graphs_[l], fg, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(fg);
                destroy_graphs();
                return;
            }
            upload_graph_exec(decode_layer_graphs_[l], ps);
            hipGraphDestroy(fg);
        }
    }

    hipGraph_t lg = nullptr;
    if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
    record_lm_head(ps);
    if (hipStreamEndCapture(ps, &lg) != hipSuccess || !lg) { destroy_graphs(); return; }
    if (hipGraphInstantiate(&lm_graph_, lg, nullptr, nullptr, 0) != hipSuccess) {
        hipGraphDestroy(lg);
        destroy_graphs();
        return;
    }
    upload_graph_exec(lm_graph_, ps);
    hipGraphDestroy(lg);

    rebuild_mix_token_graph(ps);

    // Capture the sparse QSA decode path (indexer top-K tile selection + tile-sparse split-K
    // attention) into dedicated HIP Graphs for 128K decode. The graph is captured at the max
    // position so every dynamically-sized node exists; per-step values are patched before each
    // launch via hipGraphExecKernelNodeSetParams (update_sparse_graph_nodes).
    pre_sparse_graphs_.assign(n_layers, nullptr);
    pre_sparse_srcs_.assign(n_layers, nullptr);
    pre_sparse_nodes_.assign(n_layers, SparseGraphNodes{});
    const bool fp16_exact_index = mix_ && !kv_int8_ &&
        (kv_offload_ || kv_fp16_index_env_enabled());
    if (decode_index_enabled_ && !twx_enabled_ && !fp16_exact_index) {
        const int save_pos = cur_pos_;
        cur_pos_ = max_seq_ - 1;
        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[l];
            if (!lw.is_qsa || !lw.has_indexer || !idx_k_cache_[l]) continue;
            hipGraph_t sg = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) break;
            record_layer_pre(l, ps, /*sparse=*/true, false, nullptr, nullptr, nullptr, nullptr, nullptr, device_moe_decode_);
            if (hipStreamEndCapture(ps, &sg) != hipSuccess || !sg) break;
            if (!find_sparse_graph_nodes(l, sg)) {
                hipGraphDestroy(sg);
                continue;
            }
            if (hipGraphInstantiate(&pre_sparse_graphs_[l], sg, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(sg);
                continue;
            }
            upload_graph_exec(pre_sparse_graphs_[l], ps);
            pre_sparse_srcs_[l] = sg;
        }
        cur_pos_ = save_pos;
    }

    graphs_ready_ = true;
}

// Locate the four dynamic kernel nodes inside a captured sparse QSA decode graph. Nodes are
// identified by launch geometry plus pointer-arg values captured at max position (cap_pos):
//   rope   : qsa_idx_q_norm_rope_batch_kernel (grid 4x1, blk 32)  kp[7]  = pos0
//   scores : decode_tile_scores              (grid tiles-40, blk 256)  gridDim.x = n_tiles - 40
//   sel    : decode_select_tiles             (grid 1, blk 256)    kp[2]  = n_tiles
//   splitk : qsa_decode_splitk_q8_kernel<1>  (grid n_kv x 32)     kp[15] = active tiles
bool UkaEngine::find_sparse_graph_nodes(int l, hipGraph_t g) {
    const auto& cfg = model_.config();
    size_t n_nodes = 0;
    if (hipGraphGetNodes(g, nullptr, &n_nodes) != hipSuccess || n_nodes == 0) return false;
    std::vector<hipGraphNode_t> nodes(n_nodes);
    if (hipGraphGetNodes(g, nodes.data(), &n_nodes) != hipSuccess) return false;

    const int cap_pos    = max_seq_ - 1;
    const int cap_tiles  = cap_pos / 32 + 1;
    const int cap_top_k  = std::min(64, int(cfg.indexer_top_k / 32));
    const int cap_active = std::min(cap_tiles, 40 + cap_top_k);
    const int n_kv       = static_cast<int>(cfg.head_count_kv);
    const int splitk_blk = static_cast<int>(cfg.head_count / cfg.head_count_kv) * 32;

    SparseGraphNodes nd{};
    auto argp = [](const hipKernelNodeParams& p, int i) {
        return *static_cast<void* const*>(p.kernelParams[i]);
    };
    auto argi = [](const hipKernelNodeParams& p, int i) {
        return *static_cast<const int*>(p.kernelParams[i]);
    };
    // Snapshot the node's kernelParams pointer array into private storage; the returned array
    // aliases node-owned memory that must not be written through.
    auto grab_args = [](const hipKernelNodeParams& p, std::vector<void*>& out, int n) {
        out.assign(p.kernelParams, p.kernelParams + n);
    };
    for (hipGraphNode_t n : nodes) {
        hipGraphNodeType t;
        if (hipGraphNodeGetType(n, &t) != hipSuccess || t != hipGraphNodeTypeKernel) continue;
        hipKernelNodeParams p{};
        if (hipGraphKernelNodeGetParams(n, &p) != hipSuccess || !p.kernelParams) continue;
        const dim3 gd = p.gridDim;
        const dim3 bd = p.blockDim;
        if (!nd.rope && bd.x == 32 && bd.y == 1 && bd.z == 1 &&
            gd.x == 4 && gd.y == 1 && gd.z == 1 &&
            argp(p, 0) == (exl3_ ? static_cast<void*>(exl3_index_) : static_cast<void*>(d_idx_raw_)) &&
            argp(p, 2) == static_cast<void*>(d_idx_query_) &&
            argi(p, 7) == cap_pos) {
            nd.rope = n;
            nd.rope_p = p;
            grab_args(p, nd.rope_args, 11);      // qsa_idx_q_norm_rope_batch_kernel
        } else if (!nd.scores && bd.x == 256 && bd.y == 1 && bd.z == 1 &&
                   gd.x == unsigned(cap_tiles - 40) && gd.y == 1 && gd.z == 1 &&
                   argp(p, 0) == static_cast<void*>(d_idx_query_) &&
                   argp(p, 2) == static_cast<void*>(d_idx_scores_)) {
            nd.scores = n;
            nd.scores_p = p;
            grab_args(p, nd.scores_args, 5);     // decode_tile_scores
        } else if (!nd.sel && bd.x == 256 && bd.y == 1 && bd.z == 1 &&
                   gd.x == 1 && gd.y == 1 && gd.z == 1 &&
                   argp(p, 0) == static_cast<void*>(d_idx_scores_) &&
                   argp(p, 1) == static_cast<void*>(d_idx_tiles_)) {
            nd.sel = n;
            nd.sel_p = p;
            grab_args(p, nd.sel_args, 6);        // decode_select_tiles
        } else if (!nd.splitk && bd.x == unsigned(splitk_blk) && bd.y == 1 && bd.z == 1 &&
                   gd.x == unsigned(n_kv) && gd.y == unsigned(kernels::kQsaDecodeSplits) && gd.z == 1 &&
                   argp(p, 0) == static_cast<void*>(d_q_fp16_) &&
                   argp(p, 14) == static_cast<void*>(d_idx_tiles_) &&
                   argi(p, 15) == cap_active) {
            nd.splitk = n;
            nd.splitk_p = p;
            grab_args(p, nd.splitk_args, 16);    // qsa_decode_splitk_q8_kernel
        }
    }
    if (!nd.rope || !nd.sel || !nd.splitk) return false; // scores node optional (small max_seq_)
    pre_sparse_nodes_[l] = nd;
    SparseGraphNodes& st = pre_sparse_nodes_[l];
    // Repoint the dynamic kernel args at per-layer storage owned by this struct so each
    // hipGraphExecKernelNodeSetParams picks up the freshly written per-step value. The
    // kernelParams arrays must point at our private copies: writing into the node-owned
    // array corrupts the source graph and aborts at hipGraphDestroy.
    st.rope_p.kernelParams    = st.rope_args.data();
    st.sel_p.kernelParams     = st.sel_args.data();
    st.splitk_p.kernelParams  = st.splitk_args.data();
    if (nd.scores) st.scores_p.kernelParams = st.scores_args.data();
    st.rope_p.kernelParams[7]   = &st.rope_pos0;
    st.sel_p.kernelParams[2]    = &st.sel_ntiles;
    st.splitk_p.kernelParams[15] = &st.splitk_active;
    return true;
}

void UkaEngine::update_sparse_graph_nodes(int l) {
    const auto& cfg = model_.config();
    SparseGraphNodes& nd = pre_sparse_nodes_[l];
    const int tiles  = cur_pos_ / 32 + 1;
    const int top_k  = std::min(64, int(cfg.indexer_top_k / 32));
    const int active = std::min(tiles, 40 + top_k);
    hipGraphExec_t exec = pre_sparse_graphs_[l];
    if (nd.rope) {
        nd.rope_pos0 = cur_pos_;
        hipGraphExecKernelNodeSetParams(exec, nd.rope, &nd.rope_p);
    }
    if (nd.scores) {
        nd.scores_p.gridDim.x = static_cast<unsigned>(std::max(1, tiles - 40));
        hipGraphExecKernelNodeSetParams(exec, nd.scores, &nd.scores_p);
    }
    if (nd.sel) {
        nd.sel_ntiles = tiles;
        hipGraphExecKernelNodeSetParams(exec, nd.sel, &nd.sel_p);
    }
    if (nd.splitk) {
        nd.splitk_active = active;
        hipGraphExecKernelNodeSetParams(exec, nd.splitk, &nd.splitk_p);
    }
}

void UkaEngine::compute_ple_ctx(const int32_t ctx[3], float* out_hidden) {
    const auto& cfg = model_.config();
    const int kNgram = static_cast<int>(cfg.ple_ngram_size);
    const int kHeadsPerNgram = static_cast<int>(cfg.ple_heads_per_ngram);
    const int kHeadDim = static_cast<int>(cfg.ple_embd_len);
    const bool q8 = ple_table_type_ == TensorType::Q8_0;
    const size_t kRowBytes = (kHeadDim / 32) * (q8 ? sizeof(BlockQ8_0) : sizeof(BlockIQ4_NL));

    int head_idx = 0;
    for (int n = 2; n <= kNgram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_layer_multipliers[j];
        }
        for (int g = 0; g < kHeadsPerNgram; ++g, ++head_idx) {
            const uint64_t row = (mixed % cfg.ple_head_vocab_sizes[head_idx]) + cfg.ple_head_offsets[head_idx];
            const uint8_t* src = ple_table_host_ + row * kRowBytes;
            float* dst = out_hidden + head_idx * kHeadDim;
            for (int b = 0; b < kHeadDim / 32; ++b) {
                const uint8_t* blk = src + b * (q8 ? sizeof(BlockQ8_0) : 18);
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = f16_to_f32_host(dbits);
                const uint8_t* qs = blk + 2;
                if (q8) {
                    for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * float(int8_t(qs[j]));
                } else {
                    for (int j = 0; j < 16; ++j) {
                        dst[b * 32 + j]      = d * float(kIQ4NLValues[qs[j] & 0x0F]);
                        dst[b * 32 + j + 16] = d * float(kIQ4NLValues[qs[j] >> 4]);
                    }
                }
            }
        }
    }

}

PleNg8::Context UkaEngine::ple_context(int32_t token, const int32_t (&prev)[2]) const {
    const auto& cfg = model_.config();
    const int ngram = int(cfg.ple_ngram_size);
    const int32_t eos = int32_t(cfg.ple_eos_token_id);
    PleNg8::Context ctx{token};
    bool cut = false;
    for (int s = 1; s < ngram; ++s) {
        const int32_t t = prev[ngram - 1 - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    return ctx;
}

bool UkaEngine::compute_ple_host(int32_t token, float* output, int32_t (&prev)[2], std::string& err) {
    const auto ctx = ple_context(token, prev);
    if (mix_) {
        if (!lookup_mix_ple(ctx.data(), output, err)) return false;
    } else if (ple_ng8_) {
        if (!ple_ng8_->lookup(std::span(&ctx, 1), output, err)) return false;
    } else {
        compute_ple_ctx(ctx.data(), output);
    }
    prev[0] = prev[1];
    prev[1] = token;
    return true;
}

bool UkaEngine::compute_mix_ple_rows(std::span<const int32_t> tokens, float* output,
                                     int32_t (&prev)[2], std::string& err) {
    const size_t hidden = model_.config().embedding_length;
    // Every PLE row depends only on its token and two predecessors.
    // Independent ranges can fault in unrelated Q8 pages concurrently.
    // With at least 32 tokens per range, each nonzero first
    // index has both predecessors in the current input.
    struct Part {
        int32_t prev[2];
        std::string error;
        bool ok = true;
    };
    constexpr size_t limit = 8;
    const size_t count = std::min({limit, tokens.size() / 32,
                                   size_t(std::max(1u, std::thread::hardware_concurrency()))});
    Part parts[limit];
    auto lookup = [&](size_t i) {
        const size_t first = tokens.size() * i / count;
        const size_t last = tokens.size() * (i + 1) / count;
        Part& part = parts[i];
        part.prev[0] = first ? tokens[first - 2] : prev[0];
        part.prev[1] = first ? tokens[first - 1] : prev[1];
        for (size_t j = first; j < last; ++j) {
            if (!compute_ple_host(tokens[j], output + j * hidden, part.prev, part.error)) {
                part.ok = false;
                break;
            }
        }
    };
    {
        std::jthread workers[limit - 1];
        for (size_t i = 1; i < count; ++i) workers[i - 1] = std::jthread(lookup, i);
        lookup(0);
    }
    // Commit only the state preceding the first failure in token order.
    for (size_t i = 0; i < count; ++i) {
        if (parts[i].ok && i + 1 < count) continue;
        prev[0] = parts[i].prev[0];
        prev[1] = parts[i].prev[1];
        if (!parts[i].ok) {
            err = std::move(parts[i].error);
            return false;
        }
    }
    return true;
}

bool UkaEngine::compute_ple_batch(std::span<const int32_t> tokens, float* output, std::string& err) {
    if (!ple_ng8_) {
        const size_t hidden = model_.config().embedding_length;
        if (mix_ && !model_.config().disable_ple && tokens.size() >= 128) {
            return compute_mix_ple_rows(tokens, output, ple_prev_, err);
        }
        for (size_t i = 0; i < tokens.size(); ++i)
            if (!compute_ple_host(tokens[i], output + i * hidden, ple_prev_, err)) return false;
        return true;
    }
    int32_t prev[2] = {ple_prev_[0], ple_prev_[1]};
    std::vector<PleNg8::Context> contexts;
    contexts.reserve(tokens.size());
    for (int32_t token : tokens) {
        contexts.push_back(ple_context(token, prev));
        prev[0] = prev[1];
        prev[1] = token;
    }
    if (!ple_ng8_->lookup(contexts, output, err)) return false;
    std::copy_n(prev, 2, ple_prev_);
    return true;
}

std::future<bool> UkaEngine::ahead_of_use_lookup(std::vector<PleNg8::Context> contexts,
                                                 float* output, std::string& err) {
    return std::async(std::launch::async, [this, contexts = std::move(contexts), output, &err] {
        return ple_ng8_->lookup(contexts, output, err);
    });
}

bool UkaEngine::forward_token(int32_t token_id, int32_t& next_token, std::string& err, bool force_m1) {
    if (!require_valid_state(err)) return false;
    return forward_token_impl(token_id, next_token, err, force_m1, true);
}

bool UkaEngine::forward_token_impl(int32_t token_id, int32_t& next_token, std::string& err,
                                   bool force_m1, bool commit_dflash) {
    if (cur_pos_ >= max_seq_) {
        err = "Context limit reached (" + std::to_string(max_seq_) + ")";
        return false;
    }

    if (mix_ && (token_id < 0 || unsigned(token_id) >= tok_.vocab_size())) {
        err = "MIX1 token ID out of vocabulary";
        return false;
    }

    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H = geometry.hidden();
    const int FFN = geometry.expert_hidden();
    const int hc = geometry.hc_streams();
    const int k_used = geometry.experts_per_token();
    const int n_layers = static_cast<int>(cfg.block_count);

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    if (!gdn_commit_wait(ps, err)) return false;

    if (expert_aware_) expert_pending_.clear(); // run_exl3_experts refills per layer

    // One mapped generation suffices for synchronous M=1. Never recycle
    // its position, token or PLE after an unconfirmed completion.
    if (mix_input_busy_) {
        err = "MIX1 input still in flight";
        return false;
    }
    *s_pos_ = cur_pos_;
    hcp_observe_decode(cur_pos_);

    if (dfly2_exporter_ || dfly2_ckpt_.loaded) {
        dfly2_dec_tile_cnt_[0] = dfly2_dec_tile_cnt_[1] = dfly2_dec_tile_cnt_[2] = 0;
        // A plain decode refreshes d_mixed_/d_dflash_cap_ — they become the
        // freshest anchor inputs again (verify-retained copies are stale).
        dfly2_anchor_valid_ = false;
    }

    const bool prof = prof_enabled();
    const bool use_graphs = graphs_ready_;
    const bool gpu_m1 = exl3_ && s_m1_router_history_ && !prof && !expert_aware_ &&
                        (!has_speculator() || force_m1) && !dfly2_exporter_ && !state_dump_enabled();
    const char* m1_graph_env = std::getenv("UKA_M1_DECODE_GRAPH");
    const bool sparse_decode = decode_index_enabled_ && decode_index_valid_ &&
        unsigned(cur_pos_ + 1) > cfg.indexer_top_k &&
        !(twx_enabled_ && has_speculator());
    const int m1_parity = gdn_parity_ ? 1 : 0;
    const bool native_backend = rt_.primary().name.find("native KFD") != std::string::npos;
    const bool m1_graph_eligible = gpu_m1 && use_graphs && !native_backend &&
        (!m1_graph_env || std::strcmp(m1_graph_env, "0") != 0);
    if (mix_single_ib_ && use_graphs && mix_token_graph_parity_ != m1_parity)
        rebuild_mix_token_graph(ps);
    const bool whole_token_graph = mix_ && device_moe_decode_ && use_graphs && !prof &&
        !sparse_decode && !dfly2_exporter_ && !dfly2_ckpt_.loaded && !state_dump_enabled() &&
        !d_dflash_cap_ && mix_token_graph_ && mix_token_graph_parity_ == m1_parity;

    const bool single = whole_token_graph && mix_single_ib_;
    // Precompute PLE embedding on CPU (takes ~5 us). On the native backend the
    // fixed IB copies on the compute queue. The original graph uses the transfer
    // queue; in eager native mode issue the same transfer now and join it just
    // before the first PLE-consuming layer. HIP keeps its original stream order.
    if (!compute_ple_host(token_id, s_ple_emb_host_, ple_prev_, err)) return false;
    bool ple_xfer_pending = false;
    if (!cfg.disable_ple) {
        const bool ple_copy_in_graph = native_backend && whole_token_graph && (single || ev_ple_ready_);
        bool ple_copy_started = false;
        hipError_t ple_copy_status = hipSuccess;
        if (!ple_copy_in_graph && native_backend && !use_graphs) {
            if (!ev_ple_ready_)
                (void)hipEventCreateWithFlags(&ev_ple_ready_, hipEventDisableTiming);
            if (ev_ple_ready_) {
                ple_copy_status = hipMemcpyAsync(d_ple_emb_, s_ple_emb_host_, H * sizeof(float),
                                                 hipMemcpyHostToDevice, rt_.primary_xfer_stream());
                if (ple_copy_status == hipSuccess)
                    ple_copy_status = hipEventRecord(ev_ple_ready_, rt_.primary_xfer_stream());
                ple_copy_started = ple_copy_status == hipSuccess;
                ple_xfer_pending = ple_copy_started;
            }
        }
        if (!ple_copy_in_graph && !ple_copy_started && ple_copy_status == hipSuccess)
            ple_copy_status = hipMemcpyAsync(d_ple_emb_, s_ple_emb_host_, H * sizeof(float),
                                             hipMemcpyHostToDevice, ps);
        if (!gpu_status(ple_copy_status, err)) return false;
    }

    // 1. Token embedding -> R[4, 2560]
    if (single) {
        *s_next_tok_ = token_id;
    } else if (mix_) {
        embed_mix(nullptr, token_id, d_R_, 1, ps);
    } else if (exl3_) launch_exl3_embed(static_cast<const uint16_t*>(w_token_embd_.ptr) + size_t(token_id)*H, d_R_, H, hc, ps);
    else if (w_token_embd_.type == TensorType::Q5_K) kernels::launch_embed_q5_k_to_hc(w_token_embd_.ptr, token_id, d_R_, H, hc, ps);
    else kernels::launch_embed_q8_0_to_hc(w_token_embd_.ptr, token_id, d_R_, H, hc, ps);

    if (m1_graph_eligible && (!m1_decode_capture_attempted_[m1_parity] ||
                              m1_decode_graph_sparse_[m1_parity] != sparse_decode ||
                              m1_decode_graph_dflash_[m1_parity] != (d_dflash_cap_ != nullptr))) {
        build_m1_decode_graphs(sparse_decode);
    }
    const bool m1_graph = m1_graph_eligible && m1_primary_decode_graph_[m1_parity];
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_pre = 0, t_moe_wait = 0, t_lm = 0;
    int total_hot = 0, total_cold = 0;

    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        auto status = hipEventRecord(ev, st);
        if (status != hipSuccess) return status;
        while ((status = hipEventQuery(ev)) == hipErrorNotReady) {
            _mm_pause();
        }
        return status;
    };

    // 2. 48 Transformer blocks (36 GDN + 12 QSA, each with Hyper-Connections + Dual-GPU MoE)
    for (int l = 0; !m1_graph && !whole_token_graph && l < n_layers; ++l) {
        const auto& lw = layers_[l];
        double tp0 = prof ? now_ms() : 0.0;

        if (ple_xfer_pending && lw.has_ple) {
            const auto wait_status = hipStreamWaitEvent(ps, ev_ple_ready_, 0);
            if (!gpu_status(wait_status, err)) return false;
            ple_xfer_pending = false;
        }
        const bool sparse = sparse_decode && lw.has_indexer && idx_k_cache_[l];
        // Captured pre graphs bake the GDN pool slot at decode_graphs_parity_;
        // after a parity flip GDN layers fall back to direct launches (QSA
        // layers hold no GDN pointers and stay graph-launched).
        const bool gdn_g = lw.is_qsa || gdn_parity_ == decode_graphs_parity_;
        if (device_moe_decode_ && use_graphs && !sparse && gdn_g && decode_layer_graphs_[l]) {
            const auto status = hipGraphLaunch(decode_layer_graphs_[l], ps);
            if (!gpu_status(status, err)) return false;
            total_hot += k_used;
            if (d_dflash_cap_) record_dflash_hidden_tap(l, ps);
            if (prof) {
                if (!gpu_status(spin_wait(ps, ev_primary_), err)) return false;
                t_moe_wait += now_ms() - tp0;
            }
            continue;
        }
        if (use_graphs && !sparse && gdn_g && pre_graphs_[l]) {
            const auto status = hipGraphLaunch(pre_graphs_[l], ps);
            if (!gpu_status(status, err)) return false;
        } else if (use_graphs && sparse && pre_sparse_graphs_[l] && gdn_g) {
            update_sparse_graph_nodes(l);
            if (!gpu_status(hipGraphLaunch(pre_sparse_graphs_[l], ps), err)) return false;
        } else {
            record_layer_pre(l, ps, sparse, false, nullptr, nullptr, nullptr, nullptr, nullptr, device_moe_decode_);
        }
        if (gpu_m1) {
            if (!run_exl3_m1_gpu(l, err)) return false;
            record_dflash_hidden_tap(l, ps);
            continue;
        }
        if (device_moe_decode_) {
            // Shared expert and routed experts are both stream-ordered after the
            // layer pre-graph. Router ids/weights never leave the device on the
            // critical path, so there is no per-layer host synchronization.
            if (use_graphs) {
                if (!gpu_status(hipGraphLaunch(shared_graphs_[l], ps), err)) return false;
            } else {
                record_layer_shared(l, ps);
            }
            if (mix_) {
                record_mix_experts(l, d_mixed_, d_router_ids_, d_router_w_, d_sh_out_, 1, ps);
                kernels::launch_gr_write(d_R_, d_sh_out_, d_inject_, H, hc, ps);
            } else {
                dispatch_gguf_device_experts(lw, d_router_ids_, d_router_w_, d_x_q8_1_, d_x_fp16_,
                d_hot_inter_, d_hot_out_, H, FFN, k_used, ps);
                kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                         true, false, d_inject_, d_R_, H, hc, ps);
            }
            total_hot += k_used;
            record_dflash_hidden_tap(l, ps);
            if ((dfly2_exporter_ || dfly2_ckpt_.loaded) && sparse) {
                if (!gpu_status(spin_wait(ps, ev_primary_), err)) return false;
                const int slot = dfly2_pair_slot(l);
                if (slot >= 0) {
                    const int tiles = cur_pos_ / 32 + 1;
                    const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                    const int cnt = std::min(tiles, 40 + top_k);
                    dfly2_dec_tile_cnt_[slot] = cnt;
                    if (hipMemcpy(dfly2_dec_tiles_[slot], d_idx_tiles_,
                                  size_t(cnt) * sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
                        err = "DFly2 sparse-tile D2H failed";
                        return false;
                    }
                }
            }
            if (prof) {
                if (!gpu_status(spin_wait(ps, ev_primary_), err)) return false;
                t_moe_wait += now_ms() - tp0;
            }
            continue;
        }
        if (!gpu_status(spin_wait(ps, ev_primary_), err)) return false;
        // DFly2: d_idx_tiles_ holds THIS layer's fresh selection only until
        // the next sparse QSA layer overwrites it — grab paired layers now
        // (export path + host drafter's Index Share both consume these).
        if ((dfly2_exporter_ || dfly2_ckpt_.loaded) && sparse) {
            const int slot = dfly2_pair_slot(l);
            if (slot >= 0) {
                const int tiles = cur_pos_ / 32 + 1;
                const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                const int cnt = std::min(tiles, 40 + top_k);
                dfly2_dec_tile_cnt_[slot] = cnt;
                if (hipMemcpy(dfly2_dec_tiles_[slot], d_idx_tiles_,
                              size_t(cnt) * sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
                    err = "DFly2 sparse-tile D2H failed";
                    return false;
                }
            }
        }
        double tp1 = prof ? now_ms() : 0.0;
        if (prof) t_pre += tp1 - tp0;

        if (exl3_) {
            if (!run_exl3_experts(l, err)) return false;
            if (state_dump_enabled() && dump_layers_enabled()) {
                if (!gpu_status(spin_wait(ps, ev_primary_), err)) return false;
                state_dump_line("R", cur_pos_, l, d_R_, size_t(hc) * H * sizeof(float));
            }
            record_dflash_hidden_tap(l, ps);
            continue;
        }
        // Partition Top-10 into Hot (R9700 VRAM) vs Cold (8060S UMA) using by-value kernarg structs
        // Optional Training-Free Cold Expert Pruning + ASET (UKA_COLD_PRUNE=<ratio>):
        // Keeps top-10 router normalization intact & runs all Hot experts, skipping low-weight Cold experts (< top1_w * ratio).
        static const float cold_prune_ratio = []() {
            const char* e = std::getenv("UKA_COLD_PRUNE");
            return e ? static_cast<float>(std::atof(e)) : 0.0f;
        }();
        float top1_w = 0.0f;
        int top1_idx = 0;
        if (cold_prune_ratio > 0.0f) {
            for (int i = 0; i < k_used; ++i) {
                if (s_router_w_[i] > top1_w) { top1_w = s_router_w_[i]; top1_idx = i; }
            }
        }
        const float cold_thresh = top1_w * cold_prune_ratio;
        kernels::HotExpertsArgs hot_args{};
        kernels::ColdExpertsArgs cold_args{};
        int k_hot = 0, k_cold = 0;
        for (int i = 0; i < k_used; ++i) {
            const int eid = s_router_ids_[i];
            const float w = s_router_w_[i];
            if (eid < 0 || eid >= geometry.experts()) continue;
            ++expert_counts_[size_t(l) * cfg.expert_count + eid];
            const int slot = lw.hot_slot[eid];
            if (slot >= 0) {
                hot_args.gate[k_hot] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                hot_args.up[k_hot]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                hot_args.down[k_hot] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                hot_args.w[k_hot]    = w;
                ++k_hot;
            } else {
                if (cold_prune_ratio > 0.0f && i != top1_idx && w < cold_thresh) continue;
                cold_args.ids[k_cold] = eid;
                cold_args.w[k_cold]   = w;
                ++k_cold;
            }
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "decode,%d,1,%d,%d,%d,%d,%d,", cur_pos_, l, k_hot, k_cold, k_hot, k_cold);
            for (int i = 0; i < k_used; ++i) {
                std::fprintf(expert_trace_fp_, "%s%d", (i ? ";" : ""), s_router_ids_[i]);
            }
            std::fputc('\n', expert_trace_fp_);
        }

        // Launch 8060S Cold Experts FIRST (runs in parallel with R9700 Shared + Hot Experts!)
        if (k_cold > 0 && rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            kernels::launch_fused_cold_moe_generic_q8_1(
                lw.exp_gate_type, lw.cold_gate_base,
                lw.exp_up_type,   lw.cold_up_base,
                lw.exp_down_type, lw.cold_down_base,
                dev1_ptr(s_x_q8_1_), dev1_ptr(s_x_fp16_), cold_args, h8060_inter_, dev1_ptr(s_cold_out_),
                H, FFN, k_cold, hs);
            const uint32_t sync_seq = ++helper_sync_seq_;
            const auto published = hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), sync_seq, 0);
            hipSetDevice(rt_.primary().id);
            if (!gpu_status(published, err)) return false;
        }

        // Meanwhile on R9700: Shared Expert (1 HIP Graph launch!) + Hot Experts (hardware sudot4!)
        if (use_graphs) {
            if (!gpu_status(hipGraphLaunch(shared_graphs_[l], ps), err)) return false;
        } else {
            record_layer_shared(l, ps);
        }

        if (k_hot > 0) {
            kernels::launch_fused_experts_r9700_q8_1(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
                hot_args, d_x_q8_1_, d_x_fp16_, d_hot_inter_, d_hot_out_,
                H, FFN, k_hot, ps);
        }

        // GPU-to-GPU direct wait for 8060S cold experts (zero CPU spin!)
        if (k_cold > 0 && rt_.has_helper()) {
            if (!gpu_status(hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte), err)) return false;
        }
        total_hot += k_hot; total_cold += k_cold;
        kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                 k_hot > 0, k_cold > 0, d_inject_, d_R_, H, hc, ps);
        if (d_dflash_cap_) {
            // Same 5-tap stream-mean capture as the EXL3 branch above — feeds
            // the DFly2 student's tap fusion on non-EXL3 targets.
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(d_R_, d_dflash_cap_, 1, H, dslot, spec_tap_count(), ps);
            }
        }
        if (prof) {
            if (!gpu_status(spin_wait(ps, ev_primary_), err)) return false;
            t_moe_wait += now_ms() - tp1;
        }
    }

    double tp_lm0 = prof ? now_ms() : 0.0;
    // 3. Final HC collapse -> LM Head -> Argmax
    // The fused argmax consumes d_tok_hist_ inside the (possibly graphed) LM
    // head, so the penalty-window update must be staged + flushed BEFORE the
    // launch instead of after it.
    const bool lm_fused = lmhead_decode_fused();
    // Once prefill has allocated the sampler and flushed the history,
    // both the next window and the draw can be submitted before the wait.
    const bool queue_sample = d_sample_rows_ && d_tok_hist_ && s_next_tok_ && hist_ops_.empty() &&
        !sampling_.legacy_greedy() && !sampling_.grammar && !sampling_.tool_guard &&
        !ban_penalty_ && !dfly2_exporter_ && !has_speculator() && !state_dump_enabled();
    if (lm_fused || queue_sample) {
        cached_tokens_.push_back(token_id);
        hist_note_appended(cached_tokens_.size() - 1, 1);
        hist_flush(ps);
    }
    if (whole_token_graph) {
        if (single) {
            mix_input_busy_ = true;
            _mm_sfence(); // Publish write-combined mapped inputs before ringing the doorbell.
        }
        if (!gpu_status(hipGraphLaunch(mix_token_graph_, ps), err)) return false;
    } else if (m1_graph) {
        if (!gpu_status(hipGraphLaunch(m1_primary_decode_graph_[m1_parity], ps), err)) return false;
        if (m1_helper_decode_graph_[m1_parity]) {
            hipSetDevice(rt_.helper().id);
            auto st = hipGraphLaunch(m1_helper_decode_graph_[m1_parity], hs);
            // Keep the primary's phase waits serviced if the helper graph
            // cannot be submitted but its stream can still accept work.
            if (st != hipSuccess) st = record_m1_decode_helper(m1_parity);
            hipSetDevice(rt_.primary().id);
            if (!gpu_status(st, err)) return false;
        }
    } else if (use_graphs && !dfly2_exporter_ && lm_graph_) {
        const auto status = hipGraphLaunch(lm_graph_, ps);
        if (!gpu_status(status, err)) return false;
    } else {
        record_lm_head(ps);
    }
    if (queue_sample) {
        const bool penalize = sampling_.repetition_penalty != 1 ||
                              sampling_.presence_penalty || sampling_.frequency_penalty;
        if (!kernels::launch_gpu_sample(d_logits_, dev0_ptr(s_next_tok_), int(tok_.vocab_size()),
                                        sampling_, rng_(), penalize ? d_tok_hist_ : nullptr, d_sample_rows_, ps)) {
            err = "sampling failed";
            return false;
        }
    }
    if (!single && device_moe_decode_ && !exl3_) {
        const auto copy = hipMemcpyAsync(s_router_history_, d_router_history_,
                                         size_t(n_layers) * 16 * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, ps);
        if (!gpu_status(copy, err)) return false;
    }
    if (kvoff_error_ != hipSuccess) {
        err = std::string("8060S KV offload transfer/attention failed: ") + hipGetErrorString(kvoff_error_);
        return false;
    }
    if (!gpu_status(spin_wait(ps, ev_primary_), err) || !check_mix(err)) return false;
    mix_input_busy_ = false;
    if (gpu_m1) {
        // The LM-head wait also makes every layer's mapped router IDs visible.
        for (int l = 0; l < n_layers; ++l) {
            const auto* ids = s_m1_router_history_ + size_t(l) * k_used;
            for (int i = 0; i < k_used; ++i) {
                if (ids[i] < 0) {
                    err = "Invalid EXL3 router output at layer " + std::to_string(l);
                    return false;
                }
                ++expert_counts_[size_t(l) * cfg.expert_count + ids[i]];
            }
        }
    }
    if (device_moe_decode_ && !exl3_) {
        // Router IDs were mirrored layer-by-layer into pinned memory by the
        // per-layer graphs. The single LM-head synchronization above is the
        // only host wait needed for the entire token.
        for (int l = 0; l < n_layers; ++l) {
            const auto* ids = s_router_history_ + size_t(l) * 16;
            if (expert_trace_fp_) {
                std::fprintf(expert_trace_fp_, "decode,%d,1,%d,%d,0,%d,0,", cur_pos_, l, k_used, k_used);
                for (int i = 0; i < k_used; ++i) std::fprintf(expert_trace_fp_, "%s%d", (i ? ";" : ""), ids[i]);
                std::fputc('\n', expert_trace_fp_);
            }
            for (int i = 0; i < k_used; ++i) {
                if (ids[i] < 0 || ids[i] >= geometry.experts()) {
                    err = "Invalid device-dispatched router output at layer " + std::to_string(l);
                    return false;
                }
                ++expert_counts_[size_t(l) * cfg.expert_count + ids[i]];
            }
        }
    }
    if (prof && cur_pos_ == 25) {
        t_lm = now_ms() - tp_lm0;
        double sum = t_pre + t_moe_wait + t_lm;
        std::fprintf(stderr, "\n[uka-prof pos=%d] total=%.2fms | pre=%.2f | moe=%.2f (hot=%d cold=%d hit=%.1f%%) | lm=%.2f\n",
                     cur_pos_, sum, t_pre, t_moe_wait,
                     total_hot, total_cold, 100.0 * total_hot / std::max(1, total_hot + total_cold), t_lm);
        std::fflush(stderr);
    }

    if (!lm_fused && !queue_sample) {
        cached_tokens_.push_back(token_id);
        hist_note_appended(cached_tokens_.size() - 1, 1);
    }
    if (suffix_drafter_) suffix_drafter_->append_tokens(&token_id, 1);
    note_ngram_tokens(&token_id, 1);
    if (commit_dflash && d_dflash_cap_ && dflash2_.is_loaded()) {
        if (abc_active()) {
            if (!abc_capture_rows(d_dflash_cap_, 1, cur_pos_, ps, err)) return false;
        } else if (!dflash2_.commit_context(d_dflash_cap_, 1, cur_pos_, ps, err)) return false;
    }
    if (queue_sample) {
        next_token = *s_next_tok_;
        if (next_token < 0) { err = "sampling failed or no eligible token"; return false; }
    } else if (!lm_head_record_fused_ && use_host_sampling()) {
        next_token = sample_from_logits(d_logits_, static_cast<int>(tok_.vocab_size()), ps);
        if (next_token < 0) { err = "sampling failed or no eligible token"; return false; }
    } else {
        next_token = *s_next_tok_;
    }
    if (state_dump_enabled()) {
        state_dump_line("mixed", cur_pos_, -1, d_mixed_, size_t(H) * sizeof(float));
        std::fprintf(stderr, "[sd] pos=%d tok=%d\n", cur_pos_, next_token);
        std::fflush(stderr);
    }
    // DFly2 export: d_mixed_/d_logits_ hold this token's final hidden + logits,
    // paired-layer KV row `cur_pos_` is committed, and sparse tiles were staged
    // during the layer loop.
    if (dfly2_exporter_ &&
        !dfly2_export_decoded_token(token_id, cur_pos_, ps, err)) {
        return false;
    }
    if (expert_aware_ && expert_pending_.any()) {
        expert_tracker_.commit(expert_pending_);
        tok_experts_[token_id] = expert_pending_;
        expert_global_.or_inplace(expert_pending_);
    }
    ++cur_pos_;
    return true;
}

} // namespace uka
