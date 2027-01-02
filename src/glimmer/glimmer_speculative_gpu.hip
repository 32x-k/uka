// HIP adapters for the strict-lossless greedy speculative loop.

#include "uka/glimmer_speculative_gpu.hpp"

#include <algorithm>

namespace uka::glimmer::gpu {

GpuSpecTarget::GpuSpecTarget(Model& model, Cache& cache, const GlimmerConfig& config,
                             std::span<const int64_t> tap_layers, int64_t prefill_chunk)
    : model_(model),
      cache_(cache),
      config_(config),
      // Match plain prefill boundaries without shrinking the verify/rollback window.
      prefill_rows_(prefill_chunk > 0 ? std::min(prefill_chunk, config.slack_rows)
                                      : config.slack_rows),
      tap_layers_(tap_layers.begin(), tap_layers.end()) {}

int64_t GpuSpecTarget::vocab() const { return config_.vocab; }

int64_t GpuSpecTarget::hidden() const { return config_.hidden; }

int64_t GpuSpecTarget::tap_count() const { return static_cast<int64_t>(tap_layers_.size()); }

int64_t GpuSpecTarget::context_limit() const { return cache_capacity(cache_); }

bool GpuSpecTarget::forward(std::span<const int32_t> tokens, int64_t start,
                            std::span<float> logits, std::span<float> taps,
                            std::string& error) {
    if (!sticky_error_.empty()) {
        error = sticky_error_;
        return false;
    }
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t taps_n = tap_count();
    const int64_t width = hidden();
    const int64_t n_vocab = vocab();
    const bool want_taps = !taps.empty();
    if (want_taps && taps.size() != static_cast<size_t>(count * taps_n * width)) {
        error = "speculative target: tap buffer size mismatch";
        return false;
    }
    if (logits.size() != static_cast<size_t>(count * n_vocab)) {
        error = "speculative target: logits buffer size mismatch";
        return false;
    }
    const int64_t slack = config_.slack_rows;
    const int64_t row = taps_n * width;
    if (count == 1 && !want_taps) {
        // A plain decode row cannot be followed by a rollback, so it must not
        // pay the verify block's SWA/global staging. This is the same graph
        // path the non-speculative runner uses.
        return forward_decode(model_, cache_, tokens[0], start, logits, error);
    }
    if (count == 1) {
        // One row with drafter taps still needs the verify epilogue, but the
        // accept length is known (one), so nothing is staged.
        VerifyOptions options;
        options.commit_rows = 1;
        options.tap_layers = std::span<const int64_t>(tap_layers_);
        options.tap_rows = taps;
        options.keep_rollback_staging = false;
        return forward_verify(model_, cache_, tokens, start, 0, logits, options, error);
    }
    if (count <= slack) {
        // A verify block: every row needs logits and every row is staged, because
        // the accept length is only known after this call returns.
        VerifyOptions options;
        options.commit_rows = 0;
        options.tap_layers = want_taps ? std::span<const int64_t>(tap_layers_)
                                       : std::span<const int64_t>();
        options.tap_rows = want_taps ? taps : std::span<float>();
        options.keep_rollback_staging = true;
        return forward_verify(model_, cache_, tokens, start, 0, logits, options, error);
    }
    // A long prompt: prefill in ring-safe chunks. Only the last row's logits are
    // needed and no rollback can follow, so the chunks are not staged.
    for (int64_t offset = 0; offset < count; offset += slack) {
        const int64_t rows = std::min(slack, count - offset);
        const bool last = offset + rows >= count;
        VerifyOptions options;
        options.commit_rows = 0;
        options.tap_layers = want_taps ? std::span<const int64_t>(tap_layers_)
                                       : std::span<const int64_t>();
        options.tap_rows = want_taps
            ? taps.subspan(static_cast<size_t>(offset * row),
                           static_cast<size_t>(rows * row))
            : std::span<float>();
        const std::span<const int32_t> chunk(tokens.data() + offset, static_cast<size_t>(rows));
        if (last) {
            const std::span<float> tail(logits.data() + (count - 1) * n_vocab,
                                        static_cast<size_t>(n_vocab));
            if (!forward_verify(model_, cache_, chunk, start + offset, 1, tail, options, error)) {
                return false;
            }
        } else if (!forward_verify(model_, cache_, chunk, start + offset, -1, std::span<float>(),
                                   options, error)) {
            return false;
        }
    }
    return true;
}

bool GpuSpecTarget::has_greedy_verify() const {
    return supports_greedy_verify(model_);
}

bool GpuSpecTarget::verify_greedy(std::span<const int32_t> tokens, int64_t start,
                                  std::span<int32_t> ids, std::span<float> taps,
                                  std::string& error) {
    if (!sticky_error_.empty()) {
        error = sticky_error_;
        return false;
    }
    VerifyOptions options;
    if (!taps.empty()) options.tap_layers = tap_layers_;
    options.tap_rows = taps;
    options.keep_rollback_staging = true;
    options.greedy_ids = ids;
    return forward_verify(model_, cache_, tokens, start, 0, {}, options, error);
}

int64_t GpuSpecTarget::prefill_rows() const {
    return std::max<int64_t>(1, prefill_rows_);
}

bool GpuSpecTarget::prefill(std::span<const int32_t> tokens, int64_t start,
                            std::span<float> last_logits, std::span<float> taps, bool last,
                            std::string& error) {
    if (!sticky_error_.empty()) {
        error = sticky_error_;
        return false;
    }
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t taps_n = tap_count();
    const int64_t width = hidden();
    const bool want_taps = !taps.empty();
    if (want_taps && taps.size() != static_cast<size_t>(count * taps_n * width)) {
        error = "speculative prefill: tap buffer size mismatch";
        return false;
    }
    if (last) {
        if (last_logits.size() != static_cast<size_t>(vocab())) {
            error = "speculative prefill: logits buffer size mismatch";
            return false;
        }
    } else if (!last_logits.empty()) {
        error = "speculative prefill: logits must be empty before the last chunk";
        return false;
    }
    if (count > config_.slack_rows) {
        error = "speculative prefill: chunk exceeds the KV ring slack";
        return false;
    }
    VerifyOptions options;
    options.commit_rows = 0;
    options.tap_layers = want_taps ? std::span<const int64_t>(tap_layers_)
                                   : std::span<const int64_t>();
    options.tap_rows = want_taps ? taps : std::span<float>();
    options.keep_rollback_staging = false;
    return forward_verify(model_, cache_, tokens, start, last ? 1 : -1, last_logits, options,
                          error);
}

void GpuSpecTarget::rollback(int64_t keep) {
    if (!sticky_error_.empty()) return;
    std::string error;
    if (!rollback_verify(model_, cache_, keep, error)) sticky_error_ = error;
}

int64_t GpuSpecDrafter::block_size() const { return config_.block_size; }

GpuSpecDrafter::GpuSpecDrafter(Drafter& drafter, DrafterCache& cache, const Model& target,
                               const DrafterConfig& config)
    : drafter_(drafter), cache_(cache), target_(target), config_(config) {}

int64_t GpuSpecDrafter::begin_prefill(int64_t tokens) {
    return drafter_begin_prompt(cache_, tokens);
}

bool GpuSpecDrafter::append(std::span<const float> taps, int64_t first, std::string& error) {
    if (first != drafter_cache_length(cache_)) {
        error = "speculative drafter: context is not contiguous";
        return false;
    }
    return drafter_append_context(drafter_, cache_, taps, error);
}

bool GpuSpecDrafter::propose(int32_t anchor, int64_t position, int64_t n,
                             std::span<int32_t> out, std::string& error) {
    if (position != drafter_cache_length(cache_)) {
        error = "speculative drafter: propose position does not match the context";
        return false;
    }
    return drafter_propose(drafter_, cache_, model_embedding(target_), model_lm_head(target_),
                           anchor, n, out, error);
}

void GpuSpecDrafter::truncate(int64_t length) { drafter_cache_truncate(cache_, length); }

} // namespace uka::glimmer::gpu
