// CPU reference tests for the Muse Glimmer 1.5 30B text graph (P2).
//
// These tests exercise the scalar oracle only: config validation, the canonical
// 3-sliding / 1-global layer pattern, determinism, prefix reuse, the BF16 ring
// wrap of the sliding-window layers, the softcap, and the error paths. The GPU
// executor is compared against this oracle by uka-glimmer-gpu-test.

#include "uka/glimmer_graph.hpp"
#include "glimmer_prefix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace uka::glimmer;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

std::vector<float> forward(GlimmerWeights& weights, GlimmerKvCache& cache,
                           const std::vector<int32_t>& tokens, int64_t start_position,
                           bool& ok) {
    std::vector<float> logits(static_cast<size_t>(tokens.size()) * weights.config.vocab, 0.0f);
    std::string error;
    ok = glimmer_forward_cpu(weights, cache, tokens, start_position, logits, error);
    if (!ok) std::printf("FAIL forward: %s\n", error.c_str());
    return logits;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

void test_config() {
    GlimmerConfig mini = synthetic_glimmer_config();
    std::string error;
    check(mini.validate(error), "mini config validates: " + error);
    check(mini.attn_width() == 256, "mini attention width");
    check(mini.kv_width() == 128, "mini KV width");
    check(mini.groups() == 2, "mini hidden groups");
    check(mini.global_layer(3) && !mini.global_layer(0) && !mini.global_layer(2),
          "mini global layer pattern");

    GlimmerConfig full;
    check(full.validate(error), "canonical config validates: " + error);
    check(full.layers == 52, "canonical layer count");
    check(full.attn_width() == 4096, "canonical attention width");
    check(full.kv_width() == 256, "canonical KV width");
    check(full.groups() == 26, "canonical hidden groups");
    check(full.sliding_window == 2048, "canonical sliding window");
    check(full.rope_theta == 500000, "canonical RoPE theta");
    check(full.qk_scale == 3.87f, "canonical QK scale");
    check(full.output_multiplier == 0.19611613513818404f, "canonical output multiplier");
    check(full.logit_softcap == 20.0f, "canonical logit softcap");
    int64_t global_layers = 0;
    for (int64_t i = 0; i < full.layers; ++i) global_layers += full.global_layer(i) ? 1 : 0;
    check(global_layers == 13, "canonical global layer count");
    check(full.global_layer(51) && !full.global_layer(50), "canonical last layer is global");

    GlimmerConfig bad = mini;
    bad.hidden = 500;
    check(!bad.validate(error), "hidden must be a multiple of 256");
    bad = mini;
    bad.head_dim = 48;
    check(!bad.validate(error), "head_dim must be a multiple of the global KV group");
    bad = mini;
    bad.q_heads = 5;
    check(!bad.validate(error), "q_heads must divide kv_heads");
    bad = mini;
    bad.post_norm_eps = 0.0f;
    check(!bad.validate(error), "eps must be positive");
}

void test_server_prefix() {
    GlimmerConfig cfg;
    cfg.sliding_window = 4;
    cfg.slack_rows = 3;
    cfg.vocab = 2;
    const std::vector<int32_t> input{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const auto short_prompt = std::span(input).first(8);
    GlimmerPrefix prefix;
    prefix.logits = {1.5f, -0.25f};
    auto take = [&](std::span<const int32_t> prompt) { return prefix.take(prompt, 3, cfg); };
    check(take(input) == 0, "cold cache");
    prefix.remember(short_prompt, 10);
    check(take(input) == 6, "oldest needed slot still present, partial chunk recomputed");
    check(take(input) == 0, "a failed request cannot republish its predecessor");
    prefix.remember(short_prompt, 11);
    check(take(input) == 0, "one overwritten slot requires a full prefill");
    prefix.remember(input, 15);
    check(take(input) == 12 && prefix.logits[0] == 1.5f, "repeat reuses raw prompt logits");
    prefix.remember(input, 12);
    auto changed = input;
    ++changed.back();
    check(take(changed) == 0, "shorter decode cannot resurrect overwritten keys");
    prefix.remember(input, 12);
    check(take(changed) == 9, "changed last token invalidates the entire last chunk");
    prefix.remember(input, 12);
    ++changed[2];
    check(take(changed) == 0, "changed first chunk misses");
    prefix.remember(input, 12);
    check(take(std::span(input).first(9)) == 0, "shorter exact prefix needs its last chunk");
    prefix.remember(short_prompt, 8);
    check(take(std::span(input).first(6)) == 0, "rewind before first ring wrap is unsafe");
    prefix.remember(std::span(input).first(7), 7);
    check(take(std::span(input).first(6)) == 3, "short aligned prompt recomputes logits");
    prefix.remember(short_prompt, 8);
    prefix.clear();
    check(take(short_prompt) == 0, "speculative use invalidates a plain key");
}

void test_weights() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GlimmerWeights weights = make_synthetic_glimmer_weights(cfg, 7);
    std::string error;
    check(weights.validate(error), "synthetic weights validate: " + error);
    check(weights.embed_tokens.rows == cfg.vocab && weights.embed_tokens.cols == cfg.hidden,
          "embedding shape");
    check(weights.lm_head.rows == cfg.vocab && weights.lm_head.cols == cfg.hidden, "lm_head shape");
    check(weights.layers.size() == static_cast<size_t>(cfg.layers), "layer weight count");
    for (int64_t i = 0; i < cfg.layers; ++i) {
        check(weights.layers[static_cast<size_t>(i)].global == cfg.global_layer(i),
              "layer global flag");
    }
    GlimmerWeights broken = make_synthetic_glimmer_weights(cfg, 8);
    broken.layers[1].q_proj.rows += 1;
    check(!broken.validate(error), "mismatched q_proj rejected");
}

void test_forward_shapes() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GlimmerWeights weights = make_synthetic_glimmer_weights(cfg, 11);
    GlimmerKvCache cache;
    std::string error;
    check(cache.init(cfg, 64, error), "cache init: " + error);
    check(cache.bytes() > 0, "cache has a non-zero footprint");
    check(cache.layers.size() == static_cast<size_t>(cfg.layers), "cache layer count");

    const std::vector<int32_t> tokens{1, 2, 3};
    bool ok = false;
    const std::vector<float> logits = forward(weights, cache, tokens, 0, ok);
    check(ok, "forward succeeds");
    check(logits.size() == tokens.size() * static_cast<size_t>(cfg.vocab), "logits shape");
    float worst = 0.0f;
    bool finite = true;
    for (float value : logits) {
        finite = finite && std::isfinite(value);
        worst = std::max(worst, std::fabs(value));
    }
    check(finite, "logits are finite");
    check(worst <= cfg.logit_softcap + 1e-3f, "softcap bounds the logits");

    // Determinism: a second identical run with a fresh cache is bit-identical.
    GlimmerKvCache other;
    check(other.init(cfg, 64, error), "second cache init");
    bool ok2 = false;
    const std::vector<float> again = forward(weights, other, tokens, 0, ok2);
    check(ok2 && again == logits, "forward is deterministic");
}

void test_incremental_matches_batch() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GlimmerWeights weights = make_synthetic_glimmer_weights(cfg, 23);
    std::vector<int32_t> tokens;
    for (int32_t i = 0; i < 10; ++i) tokens.push_back(4 + i);

    std::string error;
    GlimmerKvCache batch_cache;
    check(batch_cache.init(cfg, 32, error), "batch cache init");
    bool ok = false;
    const std::vector<float> batched = forward(weights, batch_cache, tokens, 0, ok);
    check(ok, "batched forward");

    GlimmerKvCache step_cache;
    check(step_cache.init(cfg, 32, error), "step cache init");
    std::vector<float> last;
    for (int64_t t = 0; t < static_cast<int64_t>(tokens.size()); ++t) {
        bool step_ok = false;
        const std::vector<int32_t> one{tokens[static_cast<size_t>(t)]};
        const std::vector<float> step = forward(weights, step_cache, one, t, step_ok);
        check(step_ok, "incremental forward");
        last = step;
    }
    const std::vector<float> batched_last(batched.end() - cfg.vocab, batched.end());
    const float diff = max_abs_diff(batched_last, last);
    std::printf("incremental vs batched max|diff| = %.3g\n", static_cast<double>(diff));
    check(diff < 1e-4f, "incremental decode matches a batched prefill");
}

void test_prefix_reuse() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GlimmerWeights weights = make_synthetic_glimmer_weights(cfg, 31);
    std::vector<int32_t> tokens;
    for (int32_t i = 0; i < 12; ++i) tokens.push_back(10 + i);
    std::string error;

    GlimmerKvCache one_shot;
    check(one_shot.init(cfg, 32, error), "one-shot cache init");
    bool ok = false;
    const std::vector<float> full = forward(weights, one_shot, tokens, 0, ok);
    check(ok, "one-shot forward");

    GlimmerKvCache reused;
    check(reused.init(cfg, 32, error), "reuse cache init");
    const std::vector<int32_t> head(tokens.begin(), tokens.begin() + 4);
    const std::vector<int32_t> tail(tokens.begin() + 4, tokens.end());
    bool ok_head = false;
    bool ok_tail = false;
    (void)forward(weights, reused, head, 0, ok_head);
    const std::vector<float> rest = forward(weights, reused, tail, 4, ok_tail);
    check(ok_head && ok_tail, "split forward succeeds");
    const std::vector<float> expected(full.end() - cfg.vocab, full.end());
    const std::vector<float> actual(rest.end() - cfg.vocab, rest.end());
    const float diff = max_abs_diff(expected, actual);
    std::printf("prefix reuse max|diff| = %.3g\n", static_cast<double>(diff));
    check(diff < 1e-5f, "prefix reuse reproduces the one-shot result");
}

void test_ring_wrap() {
    // All sliding-window layers: the global layer pattern is disabled so the
    // comparison isolates the BF16 ring wrap at window 8.
    GlimmerConfig cfg = synthetic_glimmer_config();
    cfg.global_layer_period = 1000;
    GlimmerWeights weights = make_synthetic_glimmer_weights(cfg, 37);
    std::vector<int32_t> tokens;
    for (int32_t i = 0; i < 12; ++i) tokens.push_back(20 + i);
    std::string error;

    GlimmerKvCache long_cache;
    check(long_cache.init(cfg, 32, error), "ring cache init");
    bool ok = false;
    const std::vector<float> full = forward(weights, long_cache, tokens, 0, ok);
    check(ok, "12-token forward");

    // Positions 4..11 with a cold cache cover exactly the window of position 11.
    GlimmerKvCache short_cache;
    check(short_cache.init(cfg, 32, error), "ring cache init 2");
    const std::vector<int32_t> window(tokens.begin() + 4, tokens.end());
    bool ok_short = false;
    const std::vector<float> wrapped = forward(weights, short_cache, window, 4, ok_short);
    check(ok_short, "window forward");
    const std::vector<float> expected(full.end() - cfg.vocab, full.end());
    const std::vector<float> actual(wrapped.end() - cfg.vocab, wrapped.end());
    const float diff = max_abs_diff(expected, actual);
    std::printf("ring wrap max|diff| = %.3g\n", static_cast<double>(diff));
    check(diff < 1e-5f, "sliding-window ring wrap drops only out-of-window positions");

    // The ring must not retain more than the window: position 11 with a 12-token
    // history equals a cold cache holding positions 4..11.
    long_cache.reset();
    for (auto& layer : long_cache.layers) {
        check(layer.k.empty() || std::all_of(layer.k.begin(), layer.k.end(),
                                             [](uint16_t v) { return v == 0; }),
              "reset clears the BF16 ring");
    }
}

void test_error_paths() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GlimmerWeights weights = make_synthetic_glimmer_weights(cfg, 41);
    GlimmerKvCache cache;
    std::string error;
    check(cache.init(cfg, 8, error), "cache init");

    std::vector<float> logits(static_cast<size_t>(cfg.vocab), 0.0f);
    const std::vector<int32_t> empty;
    const std::vector<int32_t> one{0};
    const std::vector<int32_t> bad_token{static_cast<int32_t>(cfg.vocab)};
    const std::vector<int32_t> two{0, 1};
    check(!glimmer_forward_cpu(weights, cache, empty, 0, logits, error), "empty batch rejected");
    check(!glimmer_forward_cpu(weights, cache, one, 8, logits, error), "position past capacity rejected");
    check(!glimmer_forward_cpu(weights, cache, bad_token, 0, logits, error),
          "out-of-range token rejected");
    check(!glimmer_forward_cpu(weights, cache, two, 0, logits, error), "logits size mismatch rejected");

    GlimmerKvCache mismatched;
    check(mismatched.init(cfg, 8, error), "mismatched cache init");
    mismatched.config.hidden = cfg.hidden * 2;
    check(!glimmer_forward_cpu(weights, mismatched, one, 0, logits, error),
          "cache/model mismatch rejected");
}

void test_norm_and_rope() {
    constexpr int64_t cols = 8;
    const std::vector<float> input{0.5f, -1.5f, 2.0f, 0.25f, -0.75f, 1.0f, 0.0f, 3.0f};
    const std::vector<float> weight{0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f};
    std::vector<float> out(cols, 0.0f);
    glimmer_centered_rmsnorm(input, weight, 1, cols, 1e-5f, 1.0f, out);

    double square = 0.0;
    for (float value : input) square += static_cast<double>(value) * value;
    const double scale = 1.0 / std::sqrt(square / cols + 1e-5);
    double worst = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        const double expected =
            static_cast<double>(input[static_cast<size_t>(i)]) * scale * (1.0 + weight[static_cast<size_t>(i)]);
        worst = std::max(worst, std::fabs(expected - out[static_cast<size_t>(i)]));
    }
    check(worst < 1e-5, "centered RMSNorm matches the definition");

    std::vector<float> weightless(cols, 0.0f);
    glimmer_centered_rmsnorm(input, {}, 1, cols, 1e-5f, 3.87f, weightless);
    double worst_weightless = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        const double expected =
            static_cast<double>(input[static_cast<size_t>(i)]) * scale * 3.87;
        worst_weightless = std::max(worst_weightless, std::fabs(expected - weightless[static_cast<size_t>(i)]));
    }
    check(worst_weightless < 1e-4, "weightless QK norm applies the Q scale only");

    // RoPE: identity at position 0, norm preserving elsewhere, half-split only.
    const int64_t heads = 2;
    const int64_t head_dim = 8;
    std::vector<float> rope_input(static_cast<size_t>(heads * head_dim));
    for (size_t i = 0; i < rope_input.size(); ++i) {
        rope_input[i] = static_cast<float>(static_cast<int>(i) - 7) * 0.375f;
    }
    std::vector<float> at_zero(rope_input);
    glimmer_apply_rope(at_zero, 1, heads, head_dim, 0, 500000);
    check(max_abs_diff(at_zero, rope_input) == 0.0f, "RoPE at position 0 is the identity");

    std::vector<float> rotated(rope_input);
    glimmer_apply_rope(rotated, 1, heads, head_dim, 7, 500000);
    const int64_t half = head_dim / 2;
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t d = 0; d < half; ++d) {
            const size_t i = static_cast<size_t>(h * head_dim + d);
            const size_t j = static_cast<size_t>(h * head_dim + d + half);
            const double before = std::hypot(rope_input[i], rope_input[j]);
            const double after = std::hypot(rotated[i], rotated[j]);
            check(std::fabs(before - after) < 1e-5, "RoPE preserves the rotation radius");
        }
    }
    check(rotated != rope_input, "RoPE rotates at a non-zero position");
}

} // namespace

int main() {
    test_config();
    test_server_prefix();
    test_weights();
    test_forward_shapes();
    test_incremental_matches_batch();
    test_prefix_reuse();
    test_ring_wrap();
    test_error_paths();
    test_norm_and_rope();
    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("glimmer graph CPU reference: all checks passed\n");
    return 0;
}
