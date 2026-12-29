#include "engine_backend.hpp"
#include "engine_mix.hpp"
#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/kernels.hpp"
#include "uka/lmhead_fused.hpp"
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
#include <thread>
#include <unistd.h>

namespace uka::engine_detail {

void project_dense_rows(const DeviceTensor& w, const float* x, float* y,
                        int tokens, int rows, int cols, hipStream_t stream, DenseRows kernel) {
    if (w.type == TensorType::MIX1) {
        project_mix(w, x, y, tokens, rows, cols, stream);
    } else if (kernel == DenseRows::Gemv) {
        kernels::launch_gemv_batch(w.type, w.ptr, x, y, rows, cols, tokens, stream);
    } else {
        kernels::launch_gemm(w.type, w.ptr, x, y, tokens, rows, cols, stream);
    }
}

void project_dense_rows_decode_parity(const DeviceTensor& w, const float* x, float* y,
                                      int tokens, int rows, int cols, hipStream_t stream) {
    if (w.type == TensorType::F32 && rows == 512 && cols == 2560 && tokens > 1) {
        for (int t = 0; t < tokens; ++t)
            kernels::launch_gemv(w.type, w.ptr, x + size_t(t) * cols, y + size_t(t) * rows,
                                 rows, cols, stream);
        return;
    }
    project_dense_rows(w, x, y, tokens, rows, cols, stream, DenseRows::Gemv);
}

bool project_qsa_qkv_rows(const LayerWeights& w, const float* x, float* q, float* k, float* v,
                          int tokens, int q_rows, int kv_rows, int cols, hipStream_t stream) {
    const auto type = w.attn_q.type;
    if ((type != TensorType::UKA_Q8 && type != TensorType::Q8_0) ||
        type != w.attn_k.type || type != w.attn_v.type) return false;
    if (tokens == 1) {
        const auto triple = type == TensorType::UKA_Q8 ? kernels::launch_gemv_uka_q8_triple
                                                      : kernels::launch_gemv_q8_0_triple;
        triple(w.attn_q.ptr, q, q_rows, w.attn_k.ptr, k, kv_rows,
               w.attn_v.ptr, v, kv_rows, x, cols, stream);
        return true;
    }

    // The decode triple accumulates each weight row in one wave, even for
    // narrow K/V projections that would otherwise use split-K.
    constexpr bool allow_split_k = false;
    kernels::launch_gemv_batch(type, w.attn_q.ptr, x, q, q_rows, cols, tokens, stream, allow_split_k);
    kernels::launch_gemv_batch(type, w.attn_k.ptr, x, k, kv_rows, cols, tokens, stream, allow_split_k);
    kernels::launch_gemv_batch(type, w.attn_v.ptr, x, v, kv_rows, cols, tokens, stream, allow_split_k);
    return true;
}

hipError_t project_exl3_prefill(const Exl3Matrix& w, const __half* x, float* y, __half* scratch,
                              int tokens, hipStream_t stream, bool shared_prefill) {
    const auto* input = reinterpret_cast<const _Float16*>(x);
    auto* rotated = reinterpret_cast<_Float16*>(scratch);
    if (tokens < 8) {
        return launch_exl3_gemv_f16(w, input, y, rotated, tokens, stream);
    }
    const int rate = w.bits_x2();
    if (rate >= 6 && rate != 12) {
        return launch_exl3_gemm_wmma(w, input, y, rotated, tokens, stream, true);
    }
    if (shared_prefill) {
        return launch_exl3_shared_prefill(w, input, y, rotated, tokens, stream);
    }
    return launch_exl3_gemm_wmma(w, input, y, rotated, tokens, stream);
}

// Keep decode's K splits. Unsupported shapes use the original eight-row slices.
bool project_exl3_verify(const DeviceTensor& w, const __half* x, float* y, __half* scratch,
                        int tokens, hipStream_t stream, std::string& err) {
    if (tokens >= 2) {
        const auto st = launch_exl3_verify_dense(
            w.matrix, reinterpret_cast<const _Float16*>(x), y, tokens, stream);
        if (st != hipErrorNotSupported) return exl3_status(st, err);
    }
    for (int off = 0; off < tokens; off += 8) {
        const int count = std::min(8, tokens - off);
        const hipError_t status = launch_exl3_gemv_f16(
            w.matrix, reinterpret_cast<const _Float16*>(x) + size_t(off) * w.matrix.cols,
            y + size_t(off) * w.matrix.rows, reinterpret_cast<_Float16*>(scratch), count, stream);
        if (!exl3_status(status, err)) return false;
    }
    return true;
}

bool project_exl3_verify_pair(const DeviceTensor& w0, const DeviceTensor& w1,
                              const __half* x, float* y0, float* y1, __half* scratch,
                              int tokens, hipStream_t stream, std::string& err) {
    if (tokens >= 2) {
        const auto st = launch_exl3_verify_dense(
            w0.matrix, reinterpret_cast<const _Float16*>(x), y0, tokens, stream, w1.matrix, y1);
        if (st != hipErrorNotSupported) return exl3_status(st, err);
    }
    for (int off = 0; off < tokens; off += 8) {
        const int count = std::min(8, tokens - off);
        const hipError_t status = launch_exl3_gemv_f16_pair(
            w0.matrix, w1.matrix,
            reinterpret_cast<const _Float16*>(x) + size_t(off) * w0.matrix.cols,
            y0 + size_t(off) * w0.matrix.rows,
            y1 + size_t(off) * w1.matrix.rows,
            reinterpret_cast<_Float16*>(scratch), count, stream);
        if (!exl3_status(status, err)) return false;
    }
    return true;
}

bool project_verify_rows(const DeviceTensor& w, const float* x32, const __half* x16,
                         float* y, __half* scratch, int tokens, int rows, int cols,
                         hipStream_t stream, std::string& err, bool exl3, DenseRows kernel) {
    if (exl3) return project_exl3_verify(w, x16, y, scratch, tokens, stream, err);
    project_dense_rows(w, x32, y, tokens, rows, cols, stream, kernel);
    return true;
}

void dispatch_gguf_device_experts(const LayerWeights& weights, const int32_t* ids,
                                  const float* routing_weights, const BlockQ8_1* x_q8,
                                  const __half* x_fp16, float* intermediate, __half* output,
                                  int hidden, int ffn, int top_k, hipStream_t stream,
                                  int tokens, int experts) {
    kernels::launch_fused_experts_r9700_device(
        weights.exp_gate_type, weights.exp_up_type, weights.exp_down_type,
        weights.hot_gate_vram, weights.hot_up_vram, weights.hot_down_vram,
        weights.exp_gate_stride, weights.exp_up_stride, weights.exp_down_stride,
        nullptr, ids, routing_weights, x_q8, x_fp16, intermediate, output,
        hidden, ffn, top_k, stream, tokens, experts);
}

} // namespace uka::engine_detail

namespace uka {

using namespace engine_detail;

void UkaEngine::project(const DeviceTensor& w, const float* x, float* y, int rows, int cols, hipStream_t stream) {
    if (w.bf16_mirror) {
        kernels::launch_gemv_bf16_exact(w.bf16_mirror, x, y, rows, cols, stream);
        return;
    }
    if (exl3_ && w.matrix.valid()) {
        kernels::launch_f32_to_fp16(x, exl3_input_, cols, stream);
        auto input = reinterpret_cast<_Float16*>(exl3_input_);
        launch_exl3_gemv_f16(w.matrix, input, y, input, 1, stream);
    } else if (w.type == TensorType::MIX1) {
        project_mix(w, x, y, 1, rows, cols, stream);
    } else kernels::launch_gemv(w.type, w.ptr, x, y, rows, cols, stream);
}

bool UkaEngine::project_pair(const DeviceTensor& w0, const DeviceTensor& w1, const float* x,
                             float* y0, float* y1, int rows0, int rows1, int cols, hipStream_t stream, int tokens, bool mix_prefill) {
    if (w0.type != TensorType::MIX1 || w1.type != TensorType::MIX1)
        return false;
    const auto& p0 = *static_cast<const mix::Runtime::Projection*>(w0.ptr);
    const auto& p1 = *static_cast<const mix::Runtime::Projection*>(w1.ptr);
    if (p0.runtime != p1.runtime)
        return false;
    const mix::Runtime::SharedProjection projections[]{
        {&p0.matrix, y0, unsigned(rows0)},
        {&p1.matrix, y1, unsigned(rows1)},
    };
    p0.runtime->project_shared(projections, 2, x, tokens, cols, stream, mix_prefill);
    return true;
}

bool UkaEngine::project_triple(const DeviceTensor& w0, const DeviceTensor& w1, const DeviceTensor& w2,
                               const float* x, float* y0, float* y1, float* y2,
                               int rows0, int rows1, int rows2, int cols, hipStream_t stream, int tokens, bool mix_prefill) {
    if (w0.type != TensorType::MIX1 || w1.type != TensorType::MIX1 || w2.type != TensorType::MIX1)
        return false;
    const auto& p0 = *static_cast<const mix::Runtime::Projection*>(w0.ptr);
    const auto& p1 = *static_cast<const mix::Runtime::Projection*>(w1.ptr);
    const auto& p2 = *static_cast<const mix::Runtime::Projection*>(w2.ptr);
    if (p0.runtime != p1.runtime || p0.runtime != p2.runtime)
        return false;
    const mix::Runtime::SharedProjection projections[]{
        {&p0.matrix, y0, unsigned(rows0)},
        {&p1.matrix, y1, unsigned(rows1)},
        {&p2.matrix, y2, unsigned(rows2)},
    };
    p0.runtime->project_shared(projections, 3, x, tokens, cols, stream, mix_prefill);
    return true;
}

bool UkaEngine::run_exl3_experts(int layer, std::string& err) {
    const auto& lw = layers_[layer];
    int hot = 0, cold = 0;
    for (unsigned i = 0; i < model_.config().expert_used_count; ++i) {
        int id = s_router_ids_[i];
        if (unsigned(id) >= lw.exl3_experts.size() || !std::isfinite(s_router_w_[i])) {
            err = "Invalid EXL3 router output at layer " + std::to_string(layer);
            return false;
        }
        ++expert_counts_[layer*lw.exl3_experts.size()+id];
        if (expert_aware_) expert_pending_.set(id);
        if (lw.hot_slot[id] >= 0) {
            exl3_hot_args_[hot] = lw.exl3_experts[id];
            s_hot_w_[hot++] = s_router_w_[i];
        } else {
            exl3_cold_args_[cold] = lw.exl3_experts[id];
            s_cold_w_[cold++] = s_router_w_[i];
        }
    }
    auto ps = rt_.primary_stream(), hs = rt_.helper_stream();
    int h = model_.config().embedding_length, f = model_.config().expert_ffn_length;
    if (cold) {
        hipSetDevice(rt_.helper().id);
        auto scratch = reinterpret_cast<_Float16*>(h8060_inter_);
        auto st = launch_exl3_moe_gate_up_swiglu(dev1_ptr(exl3_cold_args_), cold, f,
                      reinterpret_cast<_Float16*>(dev1_ptr(s_x_fp16_)), scratch, hs, exl3_low_rates_only_, exl3_mixed_format_);
        if (st == hipSuccess) st = launch_exl3_moe_down_weighted(dev1_ptr(exl3_cold_args_), cold, h,
                      scratch, dev1_ptr(s_cold_w_), dev1_ptr(exl3_cold_out_), hs, exl3_low_rates_only_, exl3_mixed_format_);
        if (st == hipSuccess) st = hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), ++helper_sync_seq_, 0);
        hipSetDevice(rt_.primary().id);
        if (!exl3_status(st, err)) return false;
    }
    if (graphs_ready_) hipGraphLaunch(shared_graphs_[layer], ps);
    else record_layer_shared(layer, ps, /*reuse_m1_input=*/true);
    if (hot) {
        auto scratch = reinterpret_cast<_Float16*>(d_hot_inter_);
        if (!exl3_status(launch_exl3_moe_gate_up_swiglu(dev0_ptr(exl3_hot_args_), hot, f,
                reinterpret_cast<_Float16*>(d_x_fp16_), scratch, ps, exl3_low_rates_only_, exl3_mixed_format_), err) ||
            !exl3_status(launch_exl3_moe_down_weighted(dev0_ptr(exl3_hot_args_), hot, h,
                scratch, dev0_ptr(s_hot_w_), d_block_out_, ps, exl3_low_rates_only_, exl3_mixed_format_), err)) return false;
        kernels::launch_f32_to_fp16(d_block_out_, d_hot_out_, h, ps);
    }
    if (cold) {
        if (!exl3_status(hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte), err)) return false;
        kernels::launch_f32_to_fp16(dev0_ptr(exl3_cold_out_), dev0_ptr(s_cold_out_), h, ps);
    }
    kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_), hot, cold,
                                              d_inject_, d_R_, h, model_.config().hc_count, ps);
    return true;
}

hipError_t UkaEngine::record_exl3_m1_experts(bool cold) {
    const auto& cfg = model_.config();
    return launch_exl3_m1_experts(
        cold ? dev1_ptr(exl3_cold_args_) : d_m1_hot_,
        cold ? dev1_ptr(s_cold_w_) : d_m1_hot_w_,
        cold ? dev1_ptr(s_m1_cold_count_) : d_m1_hot_count_,
        cfg.expert_used_count, cfg.embedding_length, cfg.expert_ffn_length,
        reinterpret_cast<_Float16*>(cold ? dev1_ptr(s_x_fp16_) : d_x_fp16_),
        cold ? reinterpret_cast<_Float16*>(h8060_inter_) : reinterpret_cast<_Float16*>(d_hot_inter_),
        reinterpret_cast<_Float16*>(cold ? dev1_ptr(s_cold_out_) : d_hot_out_),
        cold ? rt_.helper_stream() : rt_.primary_stream(), exl3_low_rates_only_, exl3_mixed_format_);
}

hipError_t UkaEngine::record_m1_route(int layer) {
    const auto& lw = layers_[layer];
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int k = geometry.experts_per_token();
    return launch_exl3_m1_route(dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_),
            k, cfg.expert_count, lw.m1_hot_slot, lw.m1_experts,
            d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_,
            dev0_ptr(exl3_cold_args_), dev0_ptr(s_cold_w_), dev0_ptr(s_m1_cold_count_),
            dev0_ptr(s_m1_router_history_) + size_t(layer) * k, rt_.primary_stream());
}

void UkaEngine::record_m1_combine(float* residual) {
    const auto& cfg = model_.config();
    kernels::launch_moe_combine_and_gr_write_batch(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
        d_m1_hot_count_ + 1, d_inject_, residual ? residual : d_R_, 1, cfg.embedding_length, cfg.hc_count, rt_.primary_stream());
}

bool UkaEngine::run_exl3_m1_gpu(int layer, std::string& err, float* residual) {
    const auto& lw = layers_[layer];
    auto ps = rt_.primary_stream(), hs = rt_.helper_stream();

    if (lw.m1_has_cold) {
        // The helper reads this layer's mapped route and input after pre completes.
        // The primary waits before combining and before those buffers are reused.
        if (!exl3_status(hipEventRecord(ev_primary_, ps), err)) return false;
        hipSetDevice(rt_.helper().id);
        auto st = hipStreamWaitEvent(hs, ev_primary_, 0);
        if (st == hipSuccess) {
            st = m1_cold_graph_ ? hipGraphLaunch(m1_cold_graph_, hs) : record_exl3_m1_experts(true);
        }
        if (st == hipSuccess) st = hipEventRecord(ev_helper_, hs);
        hipSetDevice(rt_.primary().id);
        if (!exl3_status(st, err)) return false;
    }
    if (graphs_ready_) {
        if (!exl3_status(hipGraphLaunch(shared_graphs_[layer], ps), err)) return false;
    } else {
        record_layer_shared(layer, ps, /*reuse_m1_input=*/true);
    }
    const auto hot_status = m1_hot_graph_ ? hipGraphLaunch(m1_hot_graph_, ps) : record_exl3_m1_experts(false);
    if (!exl3_status(hot_status, err)) return false;

    if (lw.m1_has_cold && !exl3_status(hipStreamWaitEvent(ps, ev_helper_, 0), err)) return false;
    record_m1_combine(residual);
    return true;
}

void UkaEngine::record_router(int l, hipStream_t ps, bool fused_m1, bool published_fp16,
                              const float* logits, bool device_route) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const int k_used = geometry.experts_per_token();
    const bool deferred_mix_router = mix_ && device_route && !exl3_ && !logits;
    if (deferred_mix_router) return;
    if (!logits) {
        project(lw.ffn_gate_inp, d_mixed_, d_router_logits_, geometry.experts(), H, ps);
        logits = d_router_logits_;
    }
    if (exl3_ && s_m1_router_history_ && !fused_m1) {
        // The standalone pre-graph can partition in the selecting wave.
        // Keep publishing the selected IDs and weights for host consumers.
        kernels::launch_router_top10_m1(logits, dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_),
            geometry.experts(), k_used,
            {lw.m1_hot_slot, lw.m1_experts, d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_,
             dev0_ptr(exl3_cold_args_), dev0_ptr(s_cold_w_), dev0_ptr(s_m1_cold_count_),
             dev0_ptr(s_m1_router_history_) + size_t(l) * k_used}, ps);
    } else if (device_route && !exl3_) {
        kernels::launch_router_top10_mirror(logits, d_router_ids_, d_router_w_,
                                            d_router_history_ + size_t(l) * 16,
                                            geometry.experts(), k_used, ps);
    } else {
        kernels::launch_router_top10(logits, dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_),
                                     geometry.experts(), k_used, ps);
    }
    if (exl3_) {
        if (!published_fp16) {
            kernels::launch_f32_to_fp16(d_mixed_, d_x_fp16_, H, ps);
            if (!fused_m1 || lw.m1_has_cold) {
                hipMemcpyAsync(s_x_fp16_, d_x_fp16_, H * sizeof(__half), hipMemcpyDeviceToHost, ps);
            }
        }
        return;
    }
    if (mix_) return;
    kernels::launch_quantize_q8_1(d_mixed_, d_x_q8_1_, H, ps);
    if (!device_route) {
        hipMemcpyAsync(s_x_q8_1_, d_x_q8_1_, size_t(H / 32) * sizeof(BlockQ8_1), hipMemcpyDeviceToHost, ps);
    }
    if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
        kernels::launch_f32_to_fp16(d_mixed_, d_x_fp16_, H, ps);
        if (!device_route) hipMemcpyAsync(s_x_fp16_, d_x_fp16_, H * sizeof(__half), hipMemcpyDeviceToHost, ps);
    }
}

void UkaEngine::record_layer_shared(int l, hipStream_t ps, bool reuse_m1_input) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[l];
    const int H = geometry.hidden();
    const int FFN = geometry.expert_hidden();

    bool projected = false;
    if (lw.ffn_gate_shexp.type == TensorType::UKA_Q8 && lw.ffn_up_shexp.type == TensorType::UKA_Q8) {
        kernels::launch_shared_gate_up_swiglu_uka_q8(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                     d_mixed_, d_sh_gate_, FFN, H, ps);
    } else if (lw.ffn_gate_shexp.type == TensorType::Q8_0 && lw.ffn_up_shexp.type == TensorType::Q8_0) {
        kernels::launch_shared_gate_up_swiglu_q8_1(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                   d_x_q8_1_, d_sh_gate_, FFN, H, ps);
    } else {
        if (exl3_ && lw.ffn_gate_shexp.matrix.valid() && lw.ffn_up_shexp.matrix.valid()) {
            // Single fp16 conversion + one fused pair launch instead of two
            // conversions and two independent project() launches.
            if (!reuse_m1_input) kernels::launch_f32_to_fp16(d_mixed_, exl3_input_, H, ps);
            auto input = reinterpret_cast<_Float16*>(reuse_m1_input ? d_x_fp16_ : exl3_input_);
            launch_exl3_gemv_f16_pair(lw.ffn_gate_shexp.matrix, lw.ffn_up_shexp.matrix,
                                      input, d_sh_gate_, d_sh_up_,
                                      reinterpret_cast<_Float16*>(exl3_input_), 1, ps);
        } else {
            bool fused_router = false;
            if (mix_ && device_moe_decode_) {
                fused_router = project_triple(lw.ffn_gate_inp, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                              d_mixed_, d_router_logits_, d_sh_gate_, d_sh_up_,
                                              geometry.experts(), FFN, FFN, H, ps);
                if (fused_router) {
                    kernels::launch_router_top10_mirror(d_router_logits_, d_router_ids_, d_router_w_,
                                                        d_router_history_ + size_t(l) * 16,
                                                        geometry.experts(), geometry.experts_per_token(), ps);
                }
            }
            if (!fused_router) {
                if (mix_ && device_moe_decode_) {
                    project(lw.ffn_gate_inp, d_mixed_, d_router_logits_, geometry.experts(), H, ps);
                    kernels::launch_router_top10_mirror(d_router_logits_, d_router_ids_, d_router_w_,
                                                        d_router_history_ + size_t(l) * 16,
                                                        geometry.experts(), geometry.experts_per_token(), ps);
                }
                if (!project_pair(lw.ffn_gate_shexp, lw.ffn_up_shexp, d_mixed_, d_sh_gate_, d_sh_up_, FFN, FFN, H, ps)) {
                    project(lw.ffn_gate_shexp, d_mixed_, d_sh_gate_, FFN, H, ps);
                    project(lw.ffn_up_shexp,   d_mixed_, d_sh_up_,   FFN, H, ps);
                }
            }
        }
        projected = project_mix_swiglu(lw.ffn_down_shexp, d_sh_gate_, d_sh_up_, d_sh_out_, 1, H, FFN, ps);
        if (!projected) kernels::launch_swiglu(d_sh_gate_, d_sh_up_, d_sh_gate_, FFN, ps);
    }
    if (!projected) project(lw.ffn_down_shexp, d_sh_gate_, d_sh_out_, H, FFN, ps);
    kernels::launch_shared_gate_scale(d_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), d_sh_out_, H, ps);
}

void UkaEngine::record_lm_head(hipStream_t ps) {
    record_final_hc(ps);
    const int H = ModelGeometry(model_.config()).hidden();
    // Only the argmax is observable on this path. Sampling and masks
    // have their own eligibility requirements below.
    if (mix_ && !use_host_sampling() && !d_ban_mask_ && !dfly2_exporter_ && !state_dump_enabled() &&
        mix_->greedy_head(d_mixed_, d_logits_, ps)) {
        kernels::launch_logits_argmax(d_logits_, static_cast<int>(tok_.vocab_size()), d_argmax_parts_,
                                      dev0_ptr(s_next_tok_), ps);
        lm_head_record_fused_ = true;
        return;
    }
    // Only the original top k values can feed this unmasked sampler.
    if (mix_ && !d_ban_mask_ && !ban_penalty_ && !dfly2_exporter_ && !state_dump_enabled() &&
        mix_->top_head(d_mixed_, d_logits_, mix::head_top_k(sampling_), ps)) {
        lm_head_record_fused_ = false;
        return;
    }
    if (lmhead_decode_fused()) {
        const uint32_t* hist = (sampling_.repetition_penalty > 1.0f) ? d_tok_hist_ : nullptr;
        if (exl3_) {
            kernels::launch_f32_to_fp16(d_mixed_, exl3_input_, H, ps);
            const hipError_t st = launch_exl3_lmhead_argmax(
                w_output_.matrix, reinterpret_cast<const _Float16*>(exl3_input_), 1,
                d_ban_mask_, ban_penalty_, hist, sampling_.repetition_penalty,
                dev0_ptr(s_next_tok_), ps);
            if (st == hipSuccess) { lm_head_record_fused_ = true; return; }
        } else if (kernels::launch_lmhead_argmax(
                       w_output_.type, w_output_.ptr, d_mixed_, 1,
                       static_cast<int>(tok_.vocab_size()), H,
                       d_ban_mask_, ban_penalty_, hist, sampling_.repetition_penalty,
                       dev0_ptr(s_next_tok_), ps)) {
            lm_head_record_fused_ = true;
            return;
        }
    }
    project(w_output_, d_mixed_, d_logits_, static_cast<int>(tok_.vocab_size()), H, ps);
    kernels::launch_logits_argmax(d_logits_, static_cast<int>(tok_.vocab_size()), d_argmax_parts_,
                                  dev0_ptr(s_next_tok_), ps, d_ban_mask_, ban_penalty_);
    lm_head_record_fused_ = false;
}

bool UkaEngine::dispatch_batch_experts(int layer, int row, const float* mixed,
                                       const __half* activation, std::string& err) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw = layers_[layer];
    const int h = geometry.hidden(), f = geometry.expert_hidden(), k = geometry.experts_per_token();
    const auto ps = rt_.primary_stream();
    auto& primary = batch_.cold_primary[row];
    if (!exl3_status(launch_exl3_m1_route(dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_), k, cfg.expert_count,
            lw.m1_hot_slot, lw.m1_experts, d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_,
            lw.m1_has_cold ? primary.experts : dev0_ptr(exl3_cold_args_),
            lw.m1_has_cold ? primary.weights : dev0_ptr(s_cold_w_),
            lw.m1_has_cold ? primary.count : dev0_ptr(s_m1_cold_count_),
            dev0_ptr(s_m1_router_history_) + size_t(layer) * k, ps), err)) return false;
    if (lw.m1_has_cold) {
        const auto hs = rt_.helper_stream();
        kernels::launch_f32_to_fp16(mixed, primary.input, h, ps);
        const auto ready = batch_.route_ready[row];
        if (!exl3_status(hipEventRecord(ready, ps), err)) return false;
        const auto& helper = batch_.cold_helper[row];
        hipSetDevice(rt_.helper().id);
        auto st = hipStreamWaitEvent(hs, ready, 0);
        if (st == hipSuccess) {
            st = launch_exl3_m1_experts(helper.experts, helper.weights, helper.count, k, h, f,
                reinterpret_cast<const _Float16*>(helper.input), reinterpret_cast<_Float16*>(h8060_inter_),
                reinterpret_cast<_Float16*>(helper.output), hs, exl3_low_rates_only_, exl3_mixed_format_);
        }
        hipSetDevice(rt_.primary().id);
        if (!exl3_status(st, err)) return false;
    }
    if (!exl3_status(launch_exl3_m1_experts(d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_, k, h, f,
            reinterpret_cast<const _Float16*>(activation), reinterpret_cast<_Float16*>(d_hot_inter_),
            reinterpret_cast<_Float16*>(batch_.hot + row * h), ps, exl3_low_rates_only_, exl3_mixed_format_), err)) return false;
    return exl3_status(hipMemcpyAsync(batch_.flags + row, d_m1_hot_count_ + 1, sizeof(int),
                                     hipMemcpyDeviceToDevice, ps), err);
}

void UkaEngine::project_mix_verify_rows(const DeviceTensor& w, const float* x, float* y,
                                        int tokens, int rows, int cols, hipStream_t ps, bool prefill) {
    if (prefill && mix_->use_prefill_wmma() && w.type == TensorType::F32 &&
        tokens >= 16 && rows >= 64 && cols % 32 == 0) {
        kernels::launch_gemm(w.type, w.ptr, x, y, tokens, rows, cols, ps);
    } else if (w.bf16_mirror) {
        kernels::launch_gemv_bf16_exact_batch(w.bf16_mirror, nullptr, x, y, nullptr,
                                              rows, 0, cols, 1, tokens, ps);
    } else if (w.type == TensorType::MIX1) {
        project_mix(w, x, y, tokens, rows, cols, ps, prefill);
    } else if (prefill && w.type == TensorType::F32 && !(rows == 512 && cols == 2560)) {
        // The F32 batch kernels use the same lane and split-K trees as
        // launch_gemv, except for the specialized 512 x 2560 router.
        int t = 0;
        if (cols % 4 == 0 && tokens >= 24) {
            t = tokens / 8 * 8;
            kernels::launch_gemv_batch(w.type, w.ptr, x, y, rows, cols, t, ps);
        }
        for (; t < tokens; t += 8)
            kernels::launch_gemv_batch(w.type, w.ptr, x + size_t(t) * cols, y + size_t(t) * rows,
                                       rows, cols, std::min(8, tokens - t), ps);
    } else {
        for (int t = 0; t < tokens; ++t)
            project(w, x + size_t(t) * cols, y + size_t(t) * rows, rows, cols, ps);
    }
}

void UkaEngine::record_mix_verify_hc(const DeviceTensor& norm, const DeviceTensor& down,
                                     const DeviceTensor& up, const DeviceTensor* inject,
                                     int T, hipStream_t ps, bool prefill, int offset,
                                     const float* block_out, int packed_slot) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H = geometry.hidden(), hc = geometry.hc_streams();
    const int width = geometry.hc_width(), rank = geometry.hc_rank();
    auto* residual = vb_R_ + size_t(offset) * width;
    const auto* gamma = static_cast<const float*>(norm.ptr);
    if (block_out)
        kernels::launch_mix_gr_write_norm(residual, block_out, vb_inj_ + size_t(offset) * hc,
                                          gamma, vb_xn_, T, cfg.rms_eps, ps);
    else
        kernels::launch_rms_norm_grouped(residual, gamma, vb_xn_, H, T * hc, hc, cfg.rms_eps, ps);
    auto* mixed = vb_mixed_ + size_t(offset) * H;
    if (packed_slot >= 0) {
        mix_->hc_prefill(down.ptr, up.ptr, vb_xn_, vb_lo_, mixed, vb_gate_hc_, packed_slot, offset == 0, ps);
        project_mix_verify_rows(*inject, vb_xn_, vb_inj_ + size_t(offset) * hc, T, hc, width, ps, prefill);
        return;
    }
    if (inject && inject->bf16_mirror && down.bf16_mirror &&
        !(prefill && T >= 16 && mix_->use_prefill_wmma())) {
        kernels::launch_gemv_bf16_exact_batch(down.bf16_mirror, inject->bf16_mirror, vb_xn_,
                                              vb_lo_, vb_inj_ + size_t(offset) * hc, rank, hc, width, hc, T, ps);
    } else {
        if (prefill && mix_->use_prefill_wmma() && down.type == TensorType::F32 &&
            T == 1024 && rank == 256 && width == 8192 &&
            kernels::prefill_gemm_v5_env_enabled(std::getenv("UKA_PF_GEMM_V5")))
            mix_->hc_down(down.ptr, vb_xn_, vb_lo_, vb_gate_hc_, ps);
        else
            project_mix_verify_rows(down, vb_xn_, vb_lo_, T, rank, width, ps, prefill);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, rank, hc, ps);
        if (inject) project_mix_verify_rows(*inject, vb_xn_, vb_inj_ + size_t(offset) * hc, T, hc, width, ps, prefill);
    }
    if (prefill && T >= 16 && mix_->use_prefill_wmma() && up.type == TensorType::F32 &&
        H == 2048 && hc == 4 && rank == 256 &&
        kernels::prefill_gemm_v5_env_enabled(std::getenv("UKA_PF_GEMM_V5"))) {
        kernels::launch_mix_hc_up_gr(static_cast<const float*>(up.ptr), vb_lo_, vb_xn_, mixed, T, ps);
        return;
    }
    project_mix_verify_rows(up, vb_lo_, vb_gate_hc_, T, width, rank, ps, prefill);
    kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, mixed, T, H, hc, ps, prefill);
}

void UkaEngine::record_verify_layer_shared(int l, int T, hipStream_t ps) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const auto& lw  = layers_[l];
    const int H      = geometry.hidden();
    const int FFN    = geometry.expert_hidden();

    const bool fused_t = (T == 2 || T == 3 || T == 4 || T == 6 || T == 8);
    if (fused_t && lw.ffn_gate_shexp.type == TensorType::UKA_Q8 && lw.ffn_up_shexp.type == TensorType::UKA_Q8) {
        kernels::launch_shared_gate_up_swiglu_uka_q8_tN(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                        vb_mixed_, vb_sh_g_, T, FFN, H, ps);
    } else {
        project_dense_rows(lw.ffn_gate_shexp, vb_mixed_, vb_sh_g_, T, FFN, H, ps);
        project_dense_rows(lw.ffn_up_shexp, vb_mixed_, vb_sh_u_, T, FFN, H, ps);
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, T * FFN, ps);
    }
    project_dense_rows(lw.ffn_down_shexp, vb_sh_g_, vb_sh_out_, T, H, FFN, ps);
    kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, T, H, ps);
}

void UkaEngine::record_verify_lm(int T, hipStream_t ps) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H      = geometry.hidden();
    const int hc     = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int hc_lr  = geometry.hc_rank();
    const float eps  = cfg.rms_eps;
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };

    const bool fused_t = (T == 2 || T == 3 || T == 4 || T == 6 || T == 8);
    note_verify_copy(hipMemcpyAsync(v_R_out_, vb_R_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps));
    if (mix_ && T >= 2 && T <= 8 && !std::getenv("UKA_BATCH_SERIAL")) {
        const int vocab = static_cast<int>(tok_.vocab_size());
        record_mix_verify_hc(w_out_hc_norm_, w_out_hc_down_, w_out_hc_up_, nullptr, T, ps);
        project_mix_verify_rows(w_output_, vb_mixed_, v_logits_, T, vocab, H, ps);
        kernels::launch_argmax_f32_batch(v_logits_, T, vocab, to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
        verify_lm_record_fused_ = false;
        return;
    }
    if (use_gguf_decode_order()) {
        verify_lm_record_fused_ = lmhead_verify_fused();
        const int vocab = static_cast<int>(tok_.vocab_size());
        for (int t = 0; t < T; ++t) {
            record_final_hc(ps, vb_R_ + size_t(t) * hc_dim);
            if (verify_lm_record_fused_) {
                kernels::launch_lmhead_argmax(w_output_.type, w_output_.ptr, d_mixed_, 1, vocab, H,
                    d_ban_mask_, ban_penalty_, nullptr, 1.0f, to_d0(vs_preds_) + t, ps);
            } else if (mix_) {
                note_verify_copy(hipMemcpyAsync(vb_mixed_ + size_t(t) * H, d_mixed_, size_t(H) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps));
            } else {
                project(w_output_, d_mixed_, v_logits_ + size_t(t) * vocab, vocab, H, ps);
            }
        }
        if (mix_) project_dense_rows(w_output_, vb_mixed_, v_logits_, T, vocab, H, ps);
        if (!verify_lm_record_fused_) {
            kernels::launch_argmax_f32_batch(v_logits_, T, vocab, to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
        }
        return;
    }

    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    if (fused_t && w_out_hc_down_.type == TensorType::UKA_Q8 && w_out_hc_up_.type == TensorType::UKA_Q8) {
        kernels::launch_hc_down_silu_inject_uka_q8_tN(w_out_hc_down_.ptr, nullptr, vb_xn_, vb_lo_, nullptr, T, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8_tN(w_out_hc_up_.ptr, vb_lo_, vb_xn_, vb_mixed_, T, H, hc, hc_lr, ps);
    } else {
        project_dense_rows(w_out_hc_down_, vb_xn_, vb_lo_,      T, hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        project_dense_rows(w_out_hc_up_, vb_lo_, vb_gate_hc_, T, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
    }
    if (lmhead_verify_fused() &&
        kernels::launch_lmhead_argmax(w_output_.type, w_output_.ptr, vb_mixed_, T,
                                      static_cast<int>(tok_.vocab_size()), H,
                                      d_ban_mask_, ban_penalty_,
                                      (sampling_.repetition_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                                      sampling_.repetition_penalty,
                                      to_d0(vs_preds_), ps)) {
        verify_lm_record_fused_ = true;
        return;
    }
    project_dense_rows(w_output_, vb_mixed_, v_logits_, T, static_cast<int>(tok_.vocab_size()), H, ps);
    kernels::launch_argmax_f32_batch(v_logits_, T, static_cast<int>(tok_.vocab_size()), to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
    verify_lm_record_fused_ = false;
}

bool UkaEngine::record_verify_head(const __half* input, __half* scratch, int tokens, int hidden,
                        int32_t* predictions, hipStream_t ps, std::string& err, bool tree) {
    const int vocab = static_cast<int>(tok_.vocab_size());
    bool fused_ok = false;
    if (exl3_) {
        if (lmhead_verify_fused()) {
            hist_flush(ps);
            if (tokens >= 2) {
                const auto st = launch_exl3_verify_argmax(
                    w_output_.matrix, reinterpret_cast<const _Float16*>(input),
                    reinterpret_cast<_Float16*>(scratch), tokens, d_ban_mask_, ban_penalty_,
                    sampling_.repetition_penalty > 1.0f ? d_tok_hist_ : nullptr,
                    sampling_.repetition_penalty, predictions, ps);
                if (st != hipErrorNotSupported) {
                    if (!exl3_status(st, err)) return false;
                    last_verify_fused_ = true;
                    return true;
                }
            }
            fused_ok = true;
            for (int off = 0; off < tokens; off += 8) {
                const int count = std::min(8, tokens - off);
                const hipError_t status = launch_exl3_lmhead_argmax(
                    w_output_.matrix, reinterpret_cast<const _Float16*>(input + size_t(off) * hidden), count,
                    d_ban_mask_, ban_penalty_,
                    (sampling_.repetition_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                    sampling_.repetition_penalty, predictions + off, ps);
                if (status == hipErrorNotSupported) {
                    fused_ok = false;
                    break;
                }
                if (!exl3_status(status, err)) return false;
            }
        }
        if (!fused_ok) {
            for (int off = 0; off < tokens; off += 8) {
                const int mm = std::min(8, tokens - off);
                hipError_t st = launch_exl3_gemv_f16(w_output_.matrix,
                                                     reinterpret_cast<const _Float16*>(input + size_t(off) * hidden),
                                                     v_logits_ + size_t(off) * vocab,
                                                     reinterpret_cast<_Float16*>(scratch), mm, ps);
                if (!exl3_status(st, err)) return false;
            }
            kernels::launch_argmax_f32_batch(v_logits_, tokens, vocab, predictions, ps, d_ban_mask_, ban_penalty_);
        }
    } else {
        if (lmhead_verify_fused()) {
            hist_flush(ps);
            fused_ok = kernels::launch_lmhead_argmax(
                w_output_.type, w_output_.ptr, vb_mixed_, tokens, vocab, hidden,
                d_ban_mask_, ban_penalty_,
                (sampling_.repetition_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                sampling_.repetition_penalty, predictions, ps);
        }
        if (!fused_ok) {
            const auto kernel = tree && use_gguf_decode_order() && !std::getenv("UKA_NO_TREE_BATCH_HEAD")
                ? DenseRows::Gemv : DenseRows::Gemm;
            project_dense_rows(w_output_, vb_mixed_, v_logits_, tokens, vocab, hidden, ps, kernel);
            kernels::launch_argmax_f32_batch(v_logits_, tokens, vocab, predictions, ps, d_ban_mask_, ban_penalty_);
        }
    }
    last_verify_fused_ = fused_ok;
    return true;
}

double UkaEngine::model_bpw() const {
    if (exl3_) return exl3_->nominal_bpw();
    long double bits = 0.0L;
    long double elements = 0.0L;
    for (const auto& [name, tensor] : model_.tensors()) {
        (void)name;
        if (tensor.row_view) continue;
        uint64_t tensor_elements = 1;
        for (uint64_t dim : tensor.dims) tensor_elements *= dim;
        bits += static_cast<long double>(tensor.nbytes) * 8.0L;
        elements += static_cast<long double>(tensor_elements);
    }
    return elements > 0.0L ? static_cast<double>(bits / elements) : 0.0;
}

} // namespace uka
