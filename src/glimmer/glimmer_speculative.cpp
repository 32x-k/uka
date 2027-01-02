// Strict-lossless greedy speculative decoding (see glimmer_speculative.hpp).

#include "uka/glimmer_speculative.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace uka::glimmer {
namespace {

int32_t argmax(const float* values, int64_t count) {
    int64_t best = 0;
    for (int64_t i = 1; i < count; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return static_cast<int32_t>(best);
}

bool contains(std::span<const int32_t> ids, int32_t token) {
    for (int32_t id : ids) {
        if (id == token) return true;
    }
    return false;
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void count_width(SpeculativeStats& stats, int64_t width) {
    switch (width) {
    case 0: ++stats.rounds_width_0; break;
    case 3: ++stats.rounds_width_3; break;
    case 7: ++stats.rounds_width_7; break;
    case 15: ++stats.rounds_width_15; break;
    default: break;
    }
}

} // namespace

AdaptiveDraftWidth::AdaptiveDraftWidth() : AdaptiveDraftWidth(Options{}) {}

AdaptiveDraftWidth::AdaptiveDraftWidth(Options options) : opt_(options) {}

int AdaptiveDraftWidth::slot(int64_t width) {
    switch (width) {
    case 0: return 0;
    case 3: return 1;
    case 7: return 2;
    case 15: return 3;
    default: return -1;
    }
}

bool AdaptiveDraftWidth::measured(int64_t width) const {
    const int s = slot(width);
    return s >= 0 && state_[static_cast<size_t>(s)].samples > 0;
}

double AdaptiveDraftWidth::score(int64_t width) const {
    const int s = slot(width);
    if (s < 0) return -std::numeric_limits<double>::infinity();
    const State& st = state_[static_cast<size_t>(s)];
    if (st.samples == 0 || st.cost <= 0.0) return -std::numeric_limits<double>::infinity();
    // Tokens emitted per second: one anchor plus the accepted proposals.
    const double tokens = width == 0 ? 1.0 : 1.0 + st.accepted;
    return tokens / st.cost;
}

int AdaptiveDraftWidth::best_width(bool include_plain) const {
    int best = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int64_t width : {0, 3, 7, 15}) {
        if (width == 0 && !include_plain) continue;
        if (!measured(width)) continue;
        const double s = score(width);
        if (s > best_score) {
            best_score = s;
            best = static_cast<int>(width);
        }
    }
    return best;
}

void AdaptiveDraftWidth::switch_to(int64_t width) {
    if (width == current_) return;
    current_ = width;
    ++switches_;
    emitted_since_probe_ = 0;
}

void AdaptiveDraftWidth::record(int64_t width, int64_t accepted, double seconds) {
    const int s = slot(width);
    if (s < 0) return;
    State& st = state_[static_cast<size_t>(s)];
    const double sample = static_cast<double>(accepted);
    if (st.samples == 0) {
        st.accepted = sample;
        st.cost = seconds;
    } else {
        const double a = opt_.ema_alpha;
        st.accepted = a * sample + (1.0 - a) * st.accepted;
        st.cost = a * seconds + (1.0 - a) * st.cost;
    }
    ++st.samples;
}

void AdaptiveDraftWidth::decide() {
    const int best_spec = best_width(false);
    if (best_spec > 0 && !measured(0) &&
        state_[static_cast<size_t>(slot(best_spec))].accepted < opt_.plain_measure_below) {
        // Speculation is not obviously paying for itself. Spend one round on the
        // plain path and compare measured throughput before committing.
        measure_plain_ = true;
        probes_enabled_ = true;
        current_ = 0;
        explored_ = true;
        emitted_since_probe_ = 0;
        return;
    }
    int best = best_width(true);
    if (best < 0) best = 3;
    const State& s15 = state_[static_cast<size_t>(slot(15))];
    if (s15.samples > 0 && s15.accepted >= opt_.prefer15_accept &&
        (!measured(0) || score(15) > score(0))) {
        best = 15;
    }
    // If the best speculative width never confirmed a token, there is nothing
    // to recover by probing; keep plain decoding free of tap extraction.
    probes_enabled_ = best_spec > 0 &&
                      state_[static_cast<size_t>(slot(best_spec))].accepted > 0.0;
    current_ = best;
    explored_ = true;
    measure_plain_ = false;
    emitted_since_probe_ = 0;
}

int64_t AdaptiveDraftWidth::next_width() {
    if (!explored_) return explore_;
    if (measure_plain_) return 0;
    if (current_ == 0) {
        if (probes_enabled_ && emitted_since_probe_ >= opt_.probe_interval) {
            const int probe = best_width(false);
            if (probe > 0) {
                probing_ = true;
                ++probes_;
                return probe;
            }
        }
        return 0;
    }
    return current_;
}

void AdaptiveDraftWidth::observe(int64_t width, int64_t accepted, double seconds) {
    record(width, accepted, seconds);

    if (!explored_) {
        // Short exploration: 3 first, then 7 unless width 3 is already strong,
        // then 15. A low acceptance at 7 measures plain instead of paying for a
        // 15-wide round that cannot recover.
        if (width == 3) {
            if (state_[slot(3)].accepted < opt_.low_accept) explore_ = 0;
            else if (state_[slot(3)].accepted >= opt_.high_accept) explore_ = 15;
            else explore_ = 7;
        } else if (width == 7) {
            if (state_[slot(7)].accepted >= opt_.jump_accept) explore_ = 15;
            else if (state_[slot(7)].accepted < opt_.low_accept) explore_ = 0;
            else explore_ = 15;
        } else if (width == 15) {
            // A single 15-wide round is too noisy to rank against width 3:
            // confirm it once when it already looks strong.
            if (state_[slot(15)].samples < 4 &&
                state_[slot(15)].accepted >= opt_.high_accept) {
                explore_ = 15;
            } else {
                decide();
            }
        } else if (width == 0) {
            decide();
        }
        return;
    }

    if (measure_plain_) {
        measure_plain_ = false;
        decide();
        return;
    }

    if (probing_) {
        probing_ = false;
        if (width > 0 && measured(0) && score(width) > score(0) * opt_.switch_margin) {
            switch_to(width);
        } else {
            current_ = 0;
            emitted_since_probe_ = 0;
        }
        return;
    }

    emitted_since_probe_ += accepted + 1;
    if (current_ > 0 && measured(0) && score(0) > score(current_) * opt_.switch_margin) {
        switch_to(0);
    }
}

bool prefill_speculative_prompt(SpecTarget& target, SpecDrafter& drafter, std::span<const int32_t> prompt,
                    std::vector<float>& last_logits, SpeculativeStats& stats, std::string& error) {
    if (prompt.empty()) {
        error = "speculative: empty prompt";
        return false;
    }
    const int64_t vocab = target.vocab();
    const int64_t hidden = target.hidden();
    const int64_t taps = target.tap_count();
    const int64_t block_size = drafter.block_size();
    if (vocab <= 0 || hidden <= 0 || block_size < 2) {
        error = "speculative: adapter reported an invalid shape";
        return false;
    }
    for (int32_t token : prompt) {
        if (token < 0 || token >= vocab) {
            error = "speculative: prompt token out of range";
            return false;
        }
    }

    const int64_t prompt_count = static_cast<int64_t>(prompt.size());
    if (prompt_count > target.context_limit()) {
        error = "speculative: prompt does not fit the target context";
        return false;
    }

    // Prefill in bounded chunks. A 262K prompt must not allocate
    // prompt_count * vocab logits, and the target's own ring slack is the
    // natural chunk size (it is also what forward() splits at internally).
    const int64_t chunk = std::max<int64_t>(
        1, std::min<int64_t>(target.prefill_rows(), prompt_count));
    const int64_t history = taps > 0 ? drafter.begin_prefill(prompt_count) : 0;
    if (history < 0 || history > prompt_count) {
        error = "speculative: invalid first drafter history row";
        return false;
    }
    last_logits.assign(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> chunk_taps(static_cast<size_t>(chunk * taps * hidden), 0.0f);
    for (int64_t offset = 0; offset < prompt_count; offset += chunk) {
        const int64_t rows = std::min(chunk, prompt_count - offset);
        const bool last = offset + rows >= prompt_count;
        const std::span<const int32_t> batch(prompt.data() + offset,
                                             static_cast<size_t>(rows));
        const bool capture = taps > 0 && offset + rows > history;
        const std::span<float> tap_span =
            capture ? std::span<float>(chunk_taps.data(),
                                        static_cast<size_t>(rows * taps * hidden))
                     : std::span<float>();
        const std::span<float> logit_span =
            last ? std::span<float>(last_logits) : std::span<float>();
        if (!target.prefill(batch, offset, logit_span, tap_span, last, error)) return false;
        ++stats.target_forwards;
        if (capture) {
            const int64_t first = std::max(offset, history);
            const auto skip = static_cast<size_t>((first - offset) * taps * hidden);
            if (!drafter.append(tap_span.subspan(skip), first, error)) return false;
        }
    }

    return true;
}

namespace {

bool run_speculative(SpecTarget& target, SpecDrafter& drafter,
                     std::span<const int32_t> prompt, int64_t max_new, int64_t draft_width,
                     AdaptiveDraftWidth* policy, std::span<const int32_t> eos,
                     SpeculativeResult& out, std::string& error,
                     const std::function<void(int32_t)>* on_token) {
    out = SpeculativeResult{};
    if (max_new < 0 || (policy == nullptr && draft_width < 0)) {
        error = "speculative: negative budget";
        return false;
    }
    std::vector<float> last_logits;
    if (!prefill_speculative_prompt(target, drafter, prompt, last_logits, out.stats, error)) return false;
    const int64_t vocab = target.vocab();
    const int64_t hidden = target.hidden();
    const int64_t taps = target.tap_count();
    const int64_t block_size = drafter.block_size();
    const int64_t prompt_count = static_cast<int64_t>(prompt.size());

    // `anchor` is always the next token to emit and `position` is its KV slot,
    // so the target never sees a token twice and never skips one.
    const double decode_start = now_seconds();
    int64_t position = prompt_count;
    int32_t anchor = argmax(last_logits.data(), vocab);

    std::vector<int32_t> proposals(static_cast<size_t>(std::max<int64_t>(block_size - 1, 1)));
    std::vector<int32_t> block;
    const bool compact = target.has_greedy_verify();
    std::vector<int32_t> verify_ids;
    std::vector<float> verify_logits;
    std::vector<float> verify_taps;
    bool eos_hit = false;

    auto emit = [&](int32_t token) {
        if (static_cast<int64_t>(out.tokens.size()) >= max_new) return;
        out.tokens.push_back(token);
        if (on_token != nullptr && *on_token) (*on_token)(token);
        if (contains(eos, token)) {
            out.stopped_on_eos = true;
            eos_hit = true;
        }
    };

    while (static_cast<int64_t>(out.tokens.size()) < max_new) {
        // No slot left for the pending anchor: the target cannot accept more.
        if (position >= target.context_limit()) break;
        const int64_t width = policy != nullptr ? policy->next_width() : draft_width;
        const double round_start = policy != nullptr ? now_seconds() : 0.0;
        const int64_t max_draft = std::min(width, block_size - 1);
        const int64_t room = target.context_limit() - position - 1;
        const int64_t n = std::min(max_draft, room);
        int64_t accepted = 0;

        if (n < 1) {
            // No room for a verify block: one plain greedy step. The loop keeps
            // its invariant (`anchor` pending at `position`), so this is the
            // same arithmetic the reference loop performs.
            const int32_t single = anchor;
            std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
            // A plain step needs no taps unless a later probe must reuse this
            // position. Skipping them keeps the fallback as cheap as the
            // reference greedy loop.
            const bool need_taps = taps > 0 && policy != nullptr && policy->wants_taps();
            std::vector<float> tap_rows(static_cast<size_t>(need_taps ? taps * hidden : 0),
                                        0.0f);
            const std::span<float> tap_span = need_taps
                ? std::span<float>(tap_rows)
                : std::span<float>();
            if (!target.forward(std::span<const int32_t>(&single, 1), position, logits,
                                tap_span, error)) {
                return false;
            }
            ++out.stats.target_forwards;
            ++out.stats.plain_steps;
            count_width(out.stats, 0);
            if (need_taps && !drafter.append(tap_rows, position, error)) return false;
            emit(anchor);
            if (policy != nullptr) policy->observe(0, 0, now_seconds() - round_start);
            if (eos_hit) break;
            anchor = argmax(logits.data(), vocab);
            ++position;
            ++out.stats.rounds;
            continue;
        }

        if (!drafter.propose(anchor, position, n, proposals, error)) return false;
        out.stats.drafted += n;

        block.resize(static_cast<size_t>(n + 1));
        block[0] = anchor;
        for (int64_t i = 0; i < n; ++i) {
            block[static_cast<size_t>(i + 1)] = proposals[static_cast<size_t>(i)];
        }
        const int64_t rows = n + 1;
        verify_taps.assign(static_cast<size_t>(rows * taps * hidden), 0.0f);
        if (compact) {
            verify_ids.assign(static_cast<size_t>(rows), -1);
            if (!target.verify_greedy(block, position, verify_ids, verify_taps, error)) return false;
            for (const int32_t id : verify_ids) {
                if (id < 0 || id >= vocab) {
                    error = "invalid target prediction";
                    return false;
                }
            }
        } else {
            verify_logits.assign(static_cast<size_t>(rows * vocab), 0.0f);
            if (!target.forward(block, position, verify_logits, verify_taps, error)) return false;
        }
        const auto prediction = [&](int64_t i) {
            return compact ? verify_ids[static_cast<size_t>(i)]
                           : argmax(verify_logits.data() + i * vocab, vocab);
        };
        ++out.stats.target_forwards;
        ++out.stats.rounds;

        // Accept the longest prefix of proposals the target itself predicted.
        while (accepted < n) {
            const int32_t predicted = prediction(accepted);
            if (predicted != proposals[static_cast<size_t>(accepted)]) break;
            ++accepted;
        }
        out.stats.accepted += accepted;
        count_width(out.stats, width);

        // Keep the target's state for the accepted prefix plus the anchor;
        // every rejected draft must not survive into the next round.
        target.rollback(position + accepted + 1);

        // Feed the drafter only the residual rows the target actually committed.
        if (taps > 0) {
            const size_t row = static_cast<size_t>(taps * hidden);
            if (!drafter.append(std::span<const float>(verify_taps.data(),
                                                       row * static_cast<size_t>(accepted + 1)),
                                position, error)) {
                return false;
            }
        }

        emit(anchor);
        for (int64_t i = 0; i < accepted && !eos_hit; ++i) {
            emit(proposals[static_cast<size_t>(i)]);
        }
        if (policy != nullptr) {
            policy->observe(width, accepted, now_seconds() - round_start);
        }
        if (eos_hit) break;
        anchor = prediction(accepted);
        position += accepted + 1;
    }
    if (static_cast<int64_t>(out.tokens.size()) > max_new) {
        out.tokens.resize(static_cast<size_t>(max_new));
    }
    out.stats.decode_seconds = now_seconds() - decode_start;
    out.stats.final_width = policy != nullptr ? policy->current_width() : draft_width;
    out.stats.width_switches = policy != nullptr ? policy->switches() : 0;
    out.stats.probes = policy != nullptr ? policy->probes() : 0;
    return true;
}

} // namespace

bool speculative_greedy(SpecTarget& target, SpecDrafter& drafter,
                        std::span<const int32_t> prompt, int64_t max_new,
                        int64_t draft_width, std::span<const int32_t> eos,
                        SpeculativeResult& out, std::string& error,
                        const std::function<void(int32_t)>& on_token) {
    return run_speculative(target, drafter, prompt, max_new, draft_width, nullptr, eos, out,
                           error, on_token ? &on_token : nullptr);
}

bool speculative_greedy_adaptive(SpecTarget& target, SpecDrafter& drafter,
                                 std::span<const int32_t> prompt, int64_t max_new,
                                 AdaptiveDraftWidth& policy, std::span<const int32_t> eos,
                                 SpeculativeResult& out, std::string& error,
                                 const std::function<void(int32_t)>& on_token) {
    return run_speculative(target, drafter, prompt, max_new, 0, &policy, eos, out, error,
                           on_token ? &on_token : nullptr);
}

// ---------------------------------------------------------------------------
// CPU adapters
// ---------------------------------------------------------------------------

bool SpecTarget::prefill(std::span<const int32_t> tokens, int64_t start,
                         std::span<float> last_logits, std::span<float> taps, bool last,
                         std::string& error) {
    const int64_t count = static_cast<int64_t>(tokens.size());
    std::vector<float> logits(static_cast<size_t>(count * vocab()), 0.0f);
    std::vector<float> all_taps(static_cast<size_t>(count * tap_count() * hidden()), 0.0f);
    if (!forward(tokens, start, logits, all_taps, error)) return false;
    if (last && !last_logits.empty()) {
        if (last_logits.size() != static_cast<size_t>(vocab())) {
            error = "prefill: last_logits buffer size mismatch";
            return false;
        }
        std::memcpy(last_logits.data(), logits.data() + (count - 1) * vocab(),
                    static_cast<size_t>(vocab()) * sizeof(float));
    }
    if (!taps.empty()) {
        if (taps.size() != all_taps.size()) {
            error = "prefill: tap buffer size mismatch";
            return false;
        }
        std::memcpy(taps.data(), all_taps.data(), all_taps.size() * sizeof(float));
    }
    return true;
}

CpuSpecTarget::CpuSpecTarget(const GlimmerWeights& weights, GlimmerKvCache& cache,
                             std::span<const int64_t> tap_layers, bool suffix_rollback)
    : weights_(weights),
      cache_(cache),
      tap_layers_(tap_layers.begin(), tap_layers.end()),
      suffix_rollback_(suffix_rollback) {}

int64_t CpuSpecTarget::vocab() const { return weights_.config.vocab; }

int64_t CpuSpecTarget::hidden() const { return weights_.config.hidden; }

int64_t CpuSpecTarget::tap_count() const {
    return static_cast<int64_t>(tap_layers_.size());
}

int64_t CpuSpecTarget::context_limit() const { return cache_.capacity; }

bool CpuSpecTarget::run(std::span<const int32_t> tokens, int64_t start, std::span<float> logits,
                        std::span<float> taps, std::string& error) {
    const GlimmerTapOutput view{
        taps.empty() ? std::span<const int64_t>() : std::span<const int64_t>(tap_layers_),
        taps};
    return glimmer_forward_cpu_taps(weights_, cache_, tokens, start, logits, view, error);
}

bool CpuSpecTarget::forward(std::span<const int32_t> tokens, int64_t start,
                            std::span<float> logits, std::span<float> taps,
                            std::string& error) {
    snapshot_ = cache_;
    snapshot_start_ = start;
    snapshot_count_ = static_cast<int64_t>(tokens.size());
    last_tokens_.assign(tokens.begin(), tokens.end());
    return run(tokens, start, logits, taps, error);
}

void CpuSpecTarget::rollback(int64_t keep) {
    if (!suffix_rollback_) {
        cache_ = snapshot_;
        return;
    }
    // Rewind to the pre-round cache, then replay only the committed rows. The
    // sliding-window layers are a ring, so a rejected row can share a slot with
    // an accepted one; replaying from the snapshot is the only way to keep the
    // committed prefix exact without depending on the ring layout. It is also
    // exactly what the device path does by copying only the committed rows out
    // of its staging buffer.
    cache_ = snapshot_;
    const int64_t start = snapshot_start_;
    const int64_t count = std::min(keep - start, snapshot_count_);
    if (count <= 0) return;
    std::vector<float> logits(static_cast<size_t>(count * vocab()));
    std::vector<float> taps(static_cast<size_t>(count * tap_count() * hidden()));
    std::string ignored;
    run(std::span<const int32_t>(last_tokens_.data(), static_cast<size_t>(count)), start, logits,
        taps, ignored);
}

CpuSpecDrafter::CpuSpecDrafter(const DrafterWeights& weights, DrafterKvCache& cache,
                               const GlimmerWeights& target)
    : weights_(weights), cache_(cache), target_(target) {}

int64_t CpuSpecDrafter::block_size() const { return weights_.config.block_size; }

bool CpuSpecDrafter::append(std::span<const float> taps, int64_t first, std::string& error) {
    return drafter_append_context_cpu(weights_, cache_, taps, first, error);
}

bool CpuSpecDrafter::propose(int32_t anchor, int64_t position, int64_t n,
                             std::span<int32_t> out, std::string& error) {
    if (position != cache_.length) {
        error = "CpuSpecDrafter: propose position " + std::to_string(position) +
                " is not the context length " + std::to_string(cache_.length);
        return false;
    }
    return drafter_propose_cpu(weights_, cache_, target_, anchor, n, out, {}, error);
}

void CpuSpecDrafter::truncate(int64_t length) { drafter_truncate_cpu(cache_, length); }

} // namespace uka::glimmer
