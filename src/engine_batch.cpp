#include "engine_backend.hpp"
#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/kernels.hpp"
#include "uka/lmhead_fused.hpp"
#include "uka/prefill_kernels.hpp"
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

namespace uka {

using namespace engine_detail;

bool UkaEngine::plain_batch_capable() const {
    if (mix_) return false;
    return exl3_ && kv_int8_ && s_m1_router_history_ && w_output_.matrix.valid() &&
           !dfly2_exporter_ && !expert_aware_ &&
           !state_dump_enabled() && !prof_enabled();
}

bool UkaEngine::supports_plain_batch() const {
    return plain_batch_capable() && !use_host_sampling();
}

void UkaEngine::free_plain_batch() {
    if (batch_.allocations.empty() && !batch_.host.host_ptr) return;
    hipSetDevice(rt_.primary().id);
    for (auto& slot : batch_slots_) {
        for (void* ptr : slot.allocations) hipFree(ptr);
        slot = SessionSlot{};
    }
    for (void* ptr : batch_.allocations) hipFree(ptr);
    batch_.allocations.clear();
    for (auto& event : batch_.route_ready) {
        if (event) hipEventDestroy(event);
        event = nullptr;
    }
    batch_.cold_mapped.free();
    batch_.host.free();
}

bool UkaEngine::ensure_batch_slot(SessionSlot& slot, std::string& err) {
    if (!slot.layers.empty()) return true;
    const auto& cfg = model_.config();
    const size_t kv = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length;
    const size_t rec = size_t(cfg.ssm_time_step_rank) * cfg.ssm_state_size * cfg.ssm_state_size;
    SessionSlot pending;
    pending.layers.resize(layers_.size());
    auto alloc = [&](auto*& ptr, size_t count) {
        return alloc_vram(ptr, count, pending.allocations, err) &&
               exl3_status(hipMemsetAsync(ptr, 0, count * sizeof(*ptr), rt_.primary_stream()), err);
    };
    auto allocate = [&] {
        for (size_t l = 0; l < layers_.size(); ++l) {
            auto& state = pending.layers[l];
            if (!layers_[l].is_qsa) {
                if (!alloc(state.gdn_state, rec) ||
                    !alloc(state.gdn_conv, size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1))) return false;
                continue;
            }
            if (!alloc(state.key, kv) || !alloc(state.value, kv) ||
                !alloc(state.key_scale, kv / 32) || !alloc(state.value_scale, kv / 32)) return false;
            if (layers_[l].has_indexer &&
                !alloc(state.index, size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length)) return false;
        }
        return !ple_hist_dev_ || alloc(pending.ple_history, size_t(cfg.embedding_length) * cfg.hc_count * 9);
    };
    if (!allocate()) {
        for (void* ptr : pending.allocations) hipFree(ptr);
        return false;
    }
    slot = std::move(pending);
    return true;
}

bool UkaEngine::reset_batch_slot(std::size_t slot_id, std::string& err) {
    if (slot_id >= batch_slots_.size()) {
        err = "Invalid plain batch slot";
        return false;
    }
    auto& slot = batch_slots_[slot_id];
    if (slot.allocations.empty()) return true;
    if (!exl3_status(hipSetDevice(rt_.primary().id), err)) return false;
    slot.needs_reset = true;
    for (void*& ptr : slot.allocations) {
        if (ptr && !exl3_status(hipFree(ptr), err)) return false;
        ptr = nullptr;
    }
    slot = SessionSlot{};
    return true;
}

bool UkaEngine::seed_batch_slot(std::size_t slot_id, std::string& err) {
    if (!require_valid_state(err)) return false;
    if (!supports_plain_batch() || slot_id >= batch_slots_.size() || cur_pos_ <= 0) {
        err = "Seeding a plain batch slot requires a committed EXL3 sequence and a valid slot";
        return false;
    }
    auto& slot = batch_slots_[slot_id];
    if (!exl3_status(hipSetDevice(rt_.primary().id), err) ||
        !ensure_plain_batch_scratch(err) || !ensure_batch_slot(slot, err)) return false;

    const auto ps = rt_.primary_stream();
    const auto& cfg = model_.config();
    const size_t kv = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length;
    const size_t rec = size_t(cfg.ssm_time_step_rank) * cfg.ssm_state_size * cfg.ssm_state_size;
    if (!gdn_commit_wait(ps, err)) return false;
    auto copy = [&](auto* dst, const auto* src, size_t count) {
        return exl3_status(hipMemcpyAsync(dst, src, count * sizeof(*dst), hipMemcpyDeviceToDevice, ps), err);
    };
    auto copy_state = [&] {
        for (size_t l = 0; l < layers_.size(); ++l) {
            const auto& state = slot.layers[l];
            if (state.gdn_state) {
                if (!copy(state.gdn_state, gdn_state_base(l), rec) ||
                    !copy(state.gdn_conv, gdn_conv_base(l), size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1))) return false;
                continue;
            }
            if (!copy(state.key, k_cache_q8_[l], kv) || !copy(state.value, v_cache_q8_[l], kv) ||
                !copy(state.key_scale, k_scale_q8_[l], kv / 32) ||
                !copy(state.value_scale, v_scale_q8_[l], kv / 32)) return false;
            if (state.index && !copy(state.index, idx_k_cache_[l],
                                     size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length)) return false;
        }
        return !slot.ple_history ||
               copy(slot.ple_history, ple_hist_dev_, size_t(cfg.embedding_length) * cfg.hc_count * 9);
    };
    slot.needs_reset = true;
    const bool copied = copy_state();
    if (!exl3_status(hipStreamSynchronize(ps), err) || !copied) return false;
    slot.position = cur_pos_;
    slot.ple_prev[0] = ple_prev_[0];
    slot.ple_prev[1] = ple_prev_[1];
    slot.index_valid = decode_index_valid_;
    slot.needs_reset = false;
    return true;
}

bool UkaEngine::ensure_plain_batch_cold(std::string& err) {
    if (std::none_of(layers_.begin(), layers_.end(), [](const auto& lw) { return lw.m1_has_cold; })) return true;
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int h = geometry.hidden(), k = geometry.experts_per_token();
    constexpr size_t n = kPlainBatchSlots;
    auto align = [](size_t bytes) { return (bytes + 63) & ~size_t(63); };
    const size_t expert_bytes = align(size_t(k) * sizeof(Exl3Expert));
    const size_t weight_bytes = align(size_t(k) * sizeof(float));
    const size_t count_bytes = align(sizeof(int));
    const size_t activation_bytes = align(size_t(h) * sizeof(__half));
    const size_t stride = expert_bytes + weight_bytes + count_bytes + activation_bytes;
    // Keep the output slab contiguous for one transfer after the layer's cold work.
    const size_t output_bytes = n * size_t(h) * sizeof(__half);
    if (!batch_.cold_mapped.alloc(n * stride + output_bytes, err)) return false;
    auto map = [&](int device, auto& rows) {
        void* mapped = nullptr;
        if (!exl3_status(hipSetDevice(device), err) ||
            !exl3_status(hipHostGetDevicePointer(&mapped, batch_.cold_mapped.host_ptr, 0), err)) return false;
        auto* base = static_cast<uint8_t*>(mapped);
        auto* output = reinterpret_cast<__half*>(base + n * stride);
        for (size_t row = 0; row < n; ++row) {
            auto* p = base + row * stride;
            rows[row] = {
                reinterpret_cast<Exl3Expert*>(p),
                reinterpret_cast<float*>(p + expert_bytes),
                reinterpret_cast<int*>(p + expert_bytes + weight_bytes),
                reinterpret_cast<__half*>(p + expert_bytes + weight_bytes + count_bytes),
                output + row * h
            };
        }
        return true;
    };
    const bool mapped = map(rt_.primary().id, batch_.cold_primary) &&
                        map(rt_.helper().id, batch_.cold_helper);
    if (!exl3_status(hipSetDevice(rt_.primary().id), err) || !mapped) return false;
    for (auto& event : batch_.route_ready) {
        if (!exl3_status(hipEventCreateWithFlags(&event, hipEventDisableTiming | hipEventReleaseToSystem), err)) return false;
    }
    return true;
}

bool UkaEngine::ensure_plain_batch_scratch(std::string& err) {
    if (batch_.host.host_ptr) return true;
    const auto& cfg = model_.config();
    constexpr size_t n = kPlainBatchSlots;
    const size_t h = cfg.embedding_length, f = cfg.expert_ffn_length, hc = cfg.hc_count;
    const size_t attn_inner = std::max<size_t>(cfg.ssm_inner_size, size_t(cfg.head_count) * cfg.key_length);
    const size_t query = size_t(cfg.head_count) * 2 * cfg.key_length;
    const size_t kv = size_t(cfg.head_count_kv) * cfg.key_length;
    auto alloc = [&](auto*& ptr, size_t count) { return alloc_vram(ptr, count, batch_.allocations, err); };
    if (alloc(batch_.positions, n) && alloc(batch_.predictions, n) &&
        alloc(batch_.residual, n * h * hc) && alloc(batch_.ple, n * h) &&
        alloc(batch_.mixed, n * h) && alloc(batch_.inject, n * hc) &&
        alloc(batch_.input, n * std::max({h, f, attn_inner})) &&
        alloc(batch_.hot, n * h) && alloc(batch_.cold, n * h) && alloc(batch_.flags, n) &&
        alloc(batch_.gate, n * f) && alloc(batch_.up, n * f) && alloc(batch_.shared_out, n * h) &&
        alloc(batch_.attention[0], n * std::max<size_t>(gdn_width_, query)) &&
        alloc(batch_.attention[1], n * std::max<size_t>(cfg.ssm_inner_size, kv)) &&
        alloc(batch_.attention[2], n * kv) &&
        alloc(batch_.ple_key, n * h * hc) && alloc(batch_.ple_value, n * h) &&
        alloc(batch_.norm, n * hc * h) && alloc(batch_.low_rank, n * cfg.hc_low_rank) &&
        alloc(batch_.gates, n * hc * h) && alloc(batch_.block_out, n * h) &&
        alloc(batch_.router, n * cfg.expert_count) &&
        batch_.host.alloc(n * (sizeof(int32_t) + h * sizeof(float)), err) &&
        ensure_plain_batch_cold(err)) return true;
    free_plain_batch();
    return false;
}

void UkaEngine::record_hc_batch(const DeviceTensor& norm, const DeviceTensor& down,
                                const DeviceTensor& up, const DeviceTensor& inject,
                                int rows, hipStream_t ps) {
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int h = geometry.hidden(), hc = geometry.hc_streams(), rank = geometry.hc_rank();
    const int r = h * hc;
    kernels::launch_rms_norm_grouped(batch_.residual, static_cast<const float*>(norm.ptr),
                                    batch_.norm, h, rows * hc, hc, cfg.rms_eps, ps);
    project_dense_rows(down, batch_.norm, batch_.low_rank, rows, rank, r, ps, DenseRows::Gemv);
    kernels::launch_gr_down_silu_batch(batch_.low_rank, rows, rank, hc, ps);
    project_dense_rows(up, batch_.low_rank, batch_.gates, rows, r, rank, ps, DenseRows::Gemv);
    kernels::launch_gr_pre_gated_batch(batch_.norm, batch_.gates, batch_.mixed, rows, h, hc, ps);
    project_dense_rows(inject, batch_.norm, batch_.inject, rows, hc, r, ps, DenseRows::Gemv);
}

bool UkaEngine::forward_batch_plain(const std::vector<BatchReq>& requests,
                                    std::vector<int32_t>& next_tokens, std::string& err) {
    if (!require_valid_state(err)) return false;
    if (!supports_plain_batch()) {
        err = "Plain batch requires EXL3, INT8 KV and unpenalized greedy decode with the GPU router";
        return false;
    }
    std::array<int, kPlainBatchSlots> positions{};
    for (size_t i = 0; i < positions.size(); ++i) {
        positions[i] = batch_slots_[i].needs_reset ? max_seq_ : batch_slots_[i].position;
    }
    if (!valid_plain_batch(requests, positions, max_seq_, tok_.vocab_size())) {
        err = "Invalid plain batch request or slot requires reset";
        return false;
    }

    const auto ps = rt_.primary_stream();
    if (!exl3_status(hipSetDevice(rt_.primary().id), err) ||
        !ensure_plain_batch_scratch(err)) return false;
    for (const auto& req : requests) {
        if (!ensure_batch_slot(batch_slots_[req.slot], err)) return false;
    }
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int h = geometry.hidden(), hc = geometry.hc_streams(), f = geometry.expert_hidden();
    const size_t r = size_t(h) * hc;
    const int n = static_cast<int>(requests.size());
    auto* host_pos = static_cast<int32_t*>(batch_.host.host_ptr);
    auto* host_ple = reinterpret_cast<float*>(host_pos + kPlainBatchSlots);

    auto copy = [&](auto* dst, const auto* src, size_t count, hipMemcpyKind kind = hipMemcpyDeviceToDevice) {
        return exl3_status(hipMemcpyAsync(dst, src, count * sizeof(*dst), kind, ps), err);
    };
    for (int row = 0; row < n; ++row) {
        const auto& req = requests[row];
        auto& slot = batch_slots_[req.slot];
        // A failed submission may have partially advanced GPU state.
        slot.needs_reset = true;
        host_pos[row] = slot.position;
        if (!compute_ple_host(req.token_id, host_ple + row * h, slot.ple_prev, err)) return false;
    }
    auto run = [&] {
        if (!copy(batch_.positions, host_pos, n, hipMemcpyHostToDevice) ||
            !copy(batch_.ple, host_ple, n * h, hipMemcpyHostToDevice)) return false;
        for (int row = 0; row < n; ++row) {
            launch_exl3_embed(static_cast<const uint16_t*>(w_token_embd_.ptr) +
                                  size_t(requests[row].token_id) * h,
                              batch_.residual + row * r, h, hc, ps);
        }
        for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
            const auto& lw = layers_[l];
            const auto& gate = lw.ffn_gate_shexp.matrix;
            const auto& up = lw.ffn_up_shexp.matrix;
            const auto& down = lw.ffn_down_shexp.matrix;
            const bool share = n > 1 && gate.valid() && up.valid() && down.valid();
            const auto& attn_q = lw.is_qsa ? lw.attn_q.matrix : lw.attn_qkv.matrix;
            const auto& attn_k = lw.is_qsa ? lw.attn_k.matrix : lw.attn_gate.matrix;
            const auto& attn_v = lw.attn_v.matrix;
            const bool share_attn = n > 1 && attn_q.valid() && attn_k.valid() &&
                                    (!lw.is_qsa || attn_v.valid());
            const auto& attn_out = lw.is_qsa ? lw.attn_output.matrix : lw.ssm_out.matrix;
            const bool share_hc = share && share_attn && attn_out.valid() &&
                lw.hc_attn_down.type == TensorType::BF16 && lw.hc_attn_up.type == TensorType::BF16 &&
                lw.hc_attn_inject.type == TensorType::F32 &&
                lw.hc_ffn_down.type == TensorType::BF16 && lw.hc_ffn_up.type == TensorType::BF16 &&
                lw.hc_ffn_inject.type == TensorType::F32 && lw.ffn_gate_inp.type == TensorType::F32;
            // Rows share weights but keep their token positions and recurrent state.
            // Finish this layer for all active slots before advancing any slot.
            auto* input = reinterpret_cast<_Float16*>(batch_.input);
            auto project_rows = [&](const Exl3Matrix& weights, float* output) {
                return exl3_status(launch_exl3_gemv_f16(weights, input, output, input, n, ps), err);
            };
            if (share_attn) {
                const bool share_ple = lw.has_ple && lw.ple_key.type == TensorType::BF16 &&
                                       lw.ple_value.type == TensorType::BF16;
                if (share_ple) {
                    project_dense_rows(lw.ple_key, batch_.ple, batch_.ple_key, n, static_cast<int>(r), h, ps, DenseRows::Gemv);
                    project_dense_rows(lw.ple_value, batch_.ple, batch_.ple_value, n, h, h, ps, DenseRows::Gemv);
                }
                for (int row = 0; row < n; ++row) {
                    const auto& slot = batch_slots_[requests[row].slot];
                    record_attention_input(l, ps, batch_.residual + row * r, batch_.ple + row * h,
                        slot.ple_history, share_ple ? batch_.ple_key + row * r : nullptr,
                        share_ple ? batch_.ple_value + row * h : nullptr, share_hc);
                    if (!share_hc &&
                        (!copy(batch_.inject + row * hc, d_inject_, hc) ||
                         !copy(batch_.mixed + row * h, d_mixed_, h))) return false;
                }
                if (share_hc) record_hc_batch(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                                               lw.hc_attn_inject, n, ps);
                kernels::launch_f32_to_fp16(batch_.mixed, batch_.input, n * h, ps);
                if (!project_rows(attn_q, batch_.attention[0]) ||
                    !project_rows(attn_k, batch_.attention[1]) ||
                    (lw.is_qsa && !project_rows(attn_v, batch_.attention[2]))) return false;
            }

            auto attention = [&](int row, bool defer_projection) {
                const auto& slot = batch_slots_[requests[row].slot];
                const bool sparse = decode_index_enabled_ && slot.index_valid && lw.has_indexer &&
                                    unsigned(slot.position + 1) > cfg.indexer_top_k;
                const AttentionInputs projected{
                    batch_.mixed + row * h,
                    batch_.attention[0] + row * attn_q.rows,
                    batch_.attention[1] + row * attn_k.rows,
                    lw.is_qsa ? batch_.attention[2] + row * attn_v.rows : nullptr,
                    batch_.inject + row * hc
                };
                auto* residual = batch_.residual + row * r;
                if (defer_projection) {
                    record_attention(l, ps, sparse, true, &slot, batch_.positions + row, &projected, true);
                    kernels::launch_f32_to_fp16(lw.is_qsa ? d_attn_out_ : d_y_,
                        batch_.input + row * attn_out.cols, attn_out.cols, ps);
                } else {
                    record_layer_pre(l, ps, sparse, true, &slot, batch_.positions + row,
                                     residual, batch_.ple + row * h, share_attn ? &projected : nullptr);
                }
            };
            if (share_hc) {
                for (int row = 0; row < n; ++row) {
                    attention(row, true);
                }
                if (!project_rows(attn_out, batch_.block_out)) return false;
                kernels::launch_gr_write_batch(batch_.residual, batch_.block_out, batch_.inject, n, h, hc, ps);
                record_hc_batch(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, n, ps);
                project_dense_rows(lw.ffn_gate_inp, batch_.mixed, batch_.router, n, cfg.expert_count, h, ps, DenseRows::Gemv);
            }

            if (share_hc) kernels::launch_f32_to_fp16(batch_.mixed, batch_.input, n * h, ps);
            for (int row = 0; row < n; ++row) {
                if (share_hc) {
                    record_router(l, ps, true, true, batch_.router + row * cfg.expert_count);
                } else {
                    attention(row, false);
                }
                if (!share) {
                    if (!exl3_status(record_m1_route(l), err) ||
                        !run_exl3_m1_gpu(l, err, batch_.residual + row * r)) return false;
                    continue;
                }
                if (!share_hc &&
                    (!copy(batch_.mixed + row * h, d_mixed_, h) ||
                     !copy(batch_.inject + row * hc, d_inject_, hc) ||
                     !copy(batch_.input + row * h, d_x_fp16_, h))) return false;
                if (!dispatch_batch_experts(l, row, batch_.mixed + row * h,
                                            batch_.input + row * h, err)) return false;
            }
            if (!share) continue;

            // Each helper row owns its mailbox until the layer-wide wait.
            // Shared expert work can run on the primary while the helper drains.
            if (lw.m1_has_cold) {
                hipSetDevice(rt_.helper().id);
                const auto status = hipEventRecord(ev_helper_, rt_.helper_stream());
                hipSetDevice(rt_.primary().id);
                if (!exl3_status(status, err)) return false;
            }
            // The split count and per-row reductions match single-token EXL3 GEMV.
            if (!project_rows(gate, batch_.gate) || !project_rows(up, batch_.up)) return false;
            kernels::launch_swiglu(batch_.gate, batch_.up, batch_.gate, n * f, ps);
            kernels::launch_f32_to_fp16(batch_.gate, batch_.input, n * f, ps);
            if (!project_rows(down, batch_.shared_out)) return false;
            for (int row = 0; row < n; ++row) {
                kernels::launch_shared_gate_scale(batch_.mixed + row * h,
                    static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), batch_.shared_out + row * h, h, ps);
            }
            if (lw.m1_has_cold &&
                (!exl3_status(hipStreamWaitEvent(ps, ev_helper_, 0), err) ||
                 !copy(batch_.cold, batch_.cold_primary[0].output, n * h))) return false;
            kernels::launch_moe_combine_and_gr_write_batch(batch_.shared_out, batch_.hot, batch_.cold,
                batch_.flags, batch_.inject, batch_.residual, n, h, hc, ps);
        }
        for (int row = 0; row < n; ++row) {
            record_final_hc(ps, batch_.residual + row * r);
            kernels::launch_f32_to_fp16(d_mixed_, batch_.input + row * h, h, ps);
        }
        const auto* input = reinterpret_cast<const _Float16*>(batch_.input);
        const auto status = lmhead_decode_fused()
            ? launch_exl3_lmhead_argmax(w_output_.matrix, input, n, d_ban_mask_, ban_penalty_,
                                      nullptr, 1.0f, batch_.predictions, ps)
            : hipErrorNotSupported;
        if (status == hipErrorNotSupported) {
            for (int row = 0; row < n; ++row) {
                if (!exl3_status(launch_exl3_gemv_f16(w_output_.matrix, input + row * h, d_logits_,
                        reinterpret_cast<_Float16*>(exl3_input_), 1, ps), err)) return false;
                kernels::launch_argmax_f32(d_logits_, static_cast<int>(tok_.vocab_size()),
                    batch_.predictions + row, ps, d_ban_mask_, ban_penalty_);
            }
        } else if (!exl3_status(status, err)) {
            return false;
        }
        return copy(host_pos, batch_.predictions, n, hipMemcpyDeviceToHost) &&
               exl3_status(hipStreamSynchronize(ps), err);
    };
    if (!run()) {
        hipStreamSynchronize(ps);
        if (rt_.has_helper()) hipStreamSynchronize(rt_.helper_stream());
        return false;
    }
    next_tokens.assign(host_pos, host_pos + n);
    for (const auto& req : requests) {
        auto& slot = batch_slots_[req.slot];
        slot.needs_reset = false;
        ++slot.position;
    }
    return true;
}

} // namespace uka
