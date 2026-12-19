#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/spec_sampling.hpp"
#include "uka/server_format.hpp"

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

void UkaEngine::set_sampling(const SamplingParams& sp) {
    // temperature / repeat_penalty decide the fused-vs-unfused LM-head argmax
    // and are baked into captured HIP graphs — recapture them on change.
    const bool lm_rebuild =
        sp.temperature != sampling_.temperature ||
        sp.repeat_penalty != sampling_.repeat_penalty ||
        bool(sp.tool_guard) != bool(sampling_.tool_guard);
    sampling_ = sp;
    if (sp.seed != 0) {
        rng_.seed(sp.seed);
    } else {
        std::random_device rd;
        uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        rng_.seed(s ? s : 0x554B4132303236ULL);
    }
    if (lm_rebuild) rebuild_lm_graphs();
}

// Greedy fused LM-head predicates. Every input is either static (env, weight
// type, reserved workspace) or triggers rebuild_lm_graphs() when it changes
// (temperature / repeat_penalty via set_sampling, ban args via the ban-mask
// rebuild, suffix_drafter_ via enable_suffix_draft) — so a captured graph
// always agrees with the predicate at replay time.
bool UkaEngine::lmhead_decode_fused() const {
    static const bool disabled = std::getenv("UKA_NO_FUSED_LMHEAD") != nullptr;
    if (disabled || !lmhead_ws_ready_ || !s_next_tok_) return false;
    // Teacher export needs the full d_logits_ row per token, which the fused
    // argmax epilogue deliberately never materializes.
    if (dfly2_exporter_ || sampling_.tool_guard) return false;
    if (sampling_.temperature > 0.0f) return false;
    if (sampling_.repeat_penalty > 1.0f && !d_tok_hist_) return false;
    if (exl3_) {
        const Exl3Matrix& w = w_output_.matrix;
        return w.valid() && w.rows % 128 == 0 && w.cols % 128 == 0 &&
               w.bits_x2() >= 3 && (w.bits_x2() <= 8 || w.bits_x2() == 12);
    }
    return w_output_.type == TensorType::UKA_Q8;
}

bool UkaEngine::lmhead_verify_fused() const {
    if (!lmhead_decode_fused()) return false;
    // With a suffix drafter + repeat penalty, accepted tokens mutate the GPU
    // histogram between verify positions — keep the sequential per-row
    // sampling loop for that case.
    if (sampling_.repeat_penalty > 1.0f && suffix_drafter_) return false;
    return true;
}

void UkaEngine::rebuild_lm_graphs() {
    // Recapture the LM-head decode graph and all ready verify graphs (same
    // capture pattern as the ban-mask rebuild).
    if (graphs_ready_) {
        hipSetDevice(rt_.primary().id);
        destroy_m1_decode_graphs();
        if (lm_graph_) { hipGraphExecDestroy(lm_graph_); lm_graph_ = nullptr; }
        hipGraph_t lg = nullptr;
        hipStream_t ps = rt_.primary_stream();
        rebuild_mix_token_graph(ps);
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) == hipSuccess) {
            record_lm_head(ps);
            if (hipStreamEndCapture(ps, &lg) == hipSuccess && lg) {
                if (hipGraphInstantiate(&lm_graph_, lg, nullptr, nullptr, 0) == hipSuccess)
                    upload_graph_exec(lm_graph_, ps);
                else lm_graph_ = nullptr;
                hipGraphDestroy(lg);
            }
        }
    }
    if (verify_ready_) {
        std::vector<int> rebuild_ts;
        for (int t = 1; t <= kMaxVerifyT; ++t) {
            if (v_graphs_[t].ready) rebuild_ts.push_back(t);
        }
        destroy_verify_graphs();
        for (int t : rebuild_ts) build_verify_graphs(t);
    }
}

// Queue GPU token-histogram deltas for cached_tokens_[first_idx, first_idx+count).
// The histogram mirrors the CPU sampler's penalty window = last kRepeatHistWindow tokens:
// each appended token enters the window (+1); the token sliding out of the window (-1)
// is cached_tokens_[j - kRepeatHistWindow].
void UkaEngine::hist_note_appended(size_t first_idx, size_t count) {
    const int V = static_cast<int>(tok_.vocab_size());
    for (size_t j = first_idx; j < first_idx + count && j < cached_tokens_.size(); ++j) {
        const int32_t add = cached_tokens_[j];
        if (add >= 0 && add < V) {
            hist_ops_.push_back(add);
            hist_ops_.push_back(+1);
        }
        if (j >= kRepeatHistWindow) {
            const int32_t del = cached_tokens_[j - kRepeatHistWindow];
            if (del >= 0 && del < V) {
                hist_ops_.push_back(del);
                hist_ops_.push_back(-1);
            }
        }
    }
}

// Flush pending (token, delta) ops to the GPU histogram. Stream-ordered before the
// sampling/argmax kernel that consumes it — zero extra syncs.
void UkaEngine::hist_flush(hipStream_t ps) {
    if (!d_tok_hist_ || hist_ops_.empty()) return;
    const size_t total = hist_ops_.size() / 2;
    for (size_t off = 0; off < total; off += kHistOpCap) {
        const int n = static_cast<int>(std::min<size_t>(kHistOpCap, total - off));
        hipMemcpyAsync(d_hist_ops_, hist_ops_.data() + 2 * off,
                       size_t(n) * 2 * sizeof(int32_t), hipMemcpyHostToDevice, ps);
        kernels::launch_hist_apply_ops(d_tok_hist_, d_hist_ops_, n, ps);
    }
    hist_ops_.clear();
}

int32_t UkaEngine::sample_from_logits(const float* d_logits, int vocab_size, hipStream_t ps) {
    // GPU-resident path: sorting-free Top-K/Top-P sampling (or argmax for temp<=0) with
    // repeat penalty + ban mask applied on-device from the 128-token window histogram.
    // No 248K-logit D2H copy; the CPU sampler below is only a degenerate fallback.
    const float rp = sampling_.repeat_penalty;
    const bool penalize = (rp > 1.0f) || (ban_penalty_ != 0.0f);
    // Only active masks need a host row. Otherwise keep the GPU sampler.
    const auto* guard = sampling_.tool_guard;
    const bool mask = guard && (guard->in_think() || guard->awaiting_fn_header());
    if (!mask && s_next_tok_ && (!penalize || d_tok_hist_)) {
        if (sampling_.temperature <= 0.0f) {
            hist_flush(ps);
            const float* logits_in = d_logits;
            if (penalize) {
                kernels::launch_apply_logit_bias(d_logits, d_pen_logits_, vocab_size,
                                                 d_ban_mask_, ban_penalty_,
                                                 (rp > 1.0f) ? d_tok_hist_ : nullptr, rp, ps);
                logits_in = d_pen_logits_;
            }
            kernels::launch_gpu_argmax_fast(logits_in, dev0_ptr(s_next_tok_), vocab_size, ps);
            hipStreamSynchronize(ps);
            return *s_next_tok_;
        }
        const float* logits_in = d_logits;
        if (penalize) {
            hist_flush(ps);
            kernels::launch_apply_logit_bias(d_logits, d_pen_logits_, vocab_size,
                                             d_ban_mask_, ban_penalty_,
                                             (rp > 1.0f) ? d_tok_hist_ : nullptr, rp, ps);
            logits_in = d_pen_logits_;
        }
        const int K = std::clamp(sampling_.top_k > 0 ? sampling_.top_k : 256, 1, vocab_size);
        kernels::launch_gpu_sample_top_kp(logits_in, dev0_ptr(s_next_tok_), vocab_size,
                                          sampling_.temperature, K, sampling_.top_p, rng_(), ps);
        hipStreamSynchronize(ps);
        return *s_next_tok_;
    }
    if (!h_sample_logits_) {
        hipHostMalloc(&h_sample_logits_, size_t(vocab_size) * sizeof(float), hipHostMallocDefault);
    }
    hipMemcpyAsync(h_sample_logits_, d_logits, size_t(vocab_size) * sizeof(float), hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);

    float* logits = h_sample_logits_;
    if (mask) guard->apply_logit_mask(logits, vocab_size);
    // Apply Chinese token filter mask on host if active
    if (!h_ban_mask_.empty() && static_cast<int>(h_ban_mask_.size()) == vocab_size && ban_penalty_ != 0.0f) {
        const bool hard = std::isinf(ban_penalty_);
        for (int i = 0; i < vocab_size; ++i) {
            if (h_ban_mask_[i]) logits[i] = hard ? -1e30f : (logits[i] + ban_penalty_);
        }
    }
    // Apply repeat penalty over last 128 tokens if enabled
    if (sampling_.repeat_penalty > 1.0f && !cached_tokens_.empty()) {
        const size_t n = cached_tokens_.size();
        const size_t beg = (n > 128) ? (n - 128) : 0;
        const float rp = sampling_.repeat_penalty;
        for (size_t i = beg; i < n; ++i) {
            const int32_t tid = cached_tokens_[i];
            if (tid >= 0 && tid < vocab_size) {
                logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
            }
        }
    }

    if (sampling_.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    const int K = std::clamp(sampling_.top_k > 0 ? sampling_.top_k : 256, 1, vocab_size);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(K + 1);
    float kth_min = -1e30f;
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (static_cast<int>(top.size()) < K) {
            top.push_back({v, i});
            if (static_cast<int>(top.size()) == K) {
                std::make_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                kth_min = top.front().first;
            }
        } else if (v > kth_min) {
            std::pop_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            kth_min = top.front().first;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / std::max(1e-4f, sampling_.temperature);
    const float max_l = top[0].first;
    double sum = 0.0;
    std::vector<double> probs(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp(double(top[i].first - max_l) * double(inv_t));
        sum += probs[i];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    double cum = 0.0;
    size_t keep = top.size();
    const double top_p = std::clamp(double(sampling_.top_p), 0.01, 1.0);
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] *= inv_sum;
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    double r = std::uniform_real_distribution<double>(0.0, cum)(rng_);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].second;
    }
    return top[keep - 1].second;
}

// Exact lossless speculative rejection sampling:
//   Accept draft_tok w.p. min(1, P(draft_tok)/Q(draft_tok)); otherwise sample
//   from the residual norm(max(0, P - Q)). q_n == 0 is the deterministic
//   drafter Q(draft_tok) = 1 (original behavior — identical RNG stream).
void UkaEngine::sample_verify_step(const float* d_logits, int vocab_size, int32_t draft_tok,
                                   const int32_t* q_toks, const double* q_probs, int q_n,
                                   bool& out_accepted, int32_t& out_tok, hipStream_t ps) {
    // Greedy verify: penalized GPU argmax (ban mask + repeat-penalty histogram) — no D2H.
    const float rp = sampling_.repeat_penalty;
    const bool penalize = (rp > 1.0f) || (ban_penalty_ != 0.0f);
    if (s_next_tok_ && sampling_.temperature <= 0.0f && (!penalize || d_tok_hist_)) {
        hist_flush(ps);
        const float* logits_in = d_logits;
        if (penalize) {
            kernels::launch_apply_logit_bias(d_logits, d_pen_logits_, vocab_size,
                                             d_ban_mask_, ban_penalty_,
                                             (rp > 1.0f) ? d_tok_hist_ : nullptr, rp, ps);
            logits_in = d_pen_logits_;
        }
        kernels::launch_gpu_argmax_fast(logits_in, dev0_ptr(s_next_tok_), vocab_size, ps);
        hipStreamSynchronize(ps);
        out_tok = *s_next_tok_;
        out_accepted = (out_tok == draft_tok);
        return;
    }
    if (!h_sample_logits_) {
        hipHostMalloc(&h_sample_logits_, size_t(vocab_size) * sizeof(float), hipHostMallocDefault);
    }
    hipMemcpyAsync(h_sample_logits_, d_logits, size_t(vocab_size) * sizeof(float), hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);

    float* logits = h_sample_logits_;
    if (!h_ban_mask_.empty() && static_cast<int>(h_ban_mask_.size()) == vocab_size && ban_penalty_ != 0.0f) {
        const bool hard = std::isinf(ban_penalty_);
        for (int i = 0; i < vocab_size; ++i) {
            if (h_ban_mask_[i]) logits[i] = hard ? -1e30f : (logits[i] + ban_penalty_);
        }
    }
    if (sampling_.repeat_penalty > 1.0f && !cached_tokens_.empty()) {
        const size_t n = cached_tokens_.size();
        const size_t beg = (n > 128) ? (n - 128) : 0;
        const float rp = sampling_.repeat_penalty;
        for (size_t i = beg; i < n; ++i) {
            const int32_t tid = cached_tokens_[i];
            if (tid >= 0 && tid < vocab_size) {
                logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
            }
        }
    }

    if (sampling_.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        out_accepted = (best == draft_tok);
        out_tok = best;
        return;
    }

    // Stochastic verify: shared pure-host primitives (identical top-K ->
    // softmax -> top-P -> renormalize pipeline and RNG draw layout to the
    // previous inline implementation for the q_n == 0 deterministic case).
    spec::Dist p;
    spec::target_dist(logits, vocab_size, sampling_.temperature,
                      sampling_.top_k, sampling_.top_p, p);
    const spec::Verdict v = spec::verify_token(
        p.toks.data(), p.probs.data(), static_cast<int>(p.toks.size()),
        draft_tok, q_toks, q_probs, q_n, rng_);
    out_accepted = v.accepted;
    out_tok = v.token;
}

} // namespace uka
