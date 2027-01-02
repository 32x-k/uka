#pragma once

#include "uka/glimmer_fractional_q4.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Muse Glimmer 1.5 30B text graph (P2) with the canonical fractional_q4
// weights and the hybrid KV cache described by
// qat_quantization_spec.json / UKA_INT4_IMPLEMENTATION.md:
//
//   * 52 dense layers, hidden 6656, FFN 19968, 32 Q heads / 2 KV heads,
//     head_dim 128, Q/O/gate width 4096.
//   * Centered RMSNorm (1 + w). eps 1e-5 for the input / embedding / final
//     norms, 1e-8 for the post-attention / post-FFN norms.
//   * Weightless RMSNorm after the embedding lookup (never folded into the
//     embedding), weightless per-head QK RMSNorm with Q scaled by 3.87.
//   * 39 sliding-window layers (window 2048, RoPE theta 500000, BF16 ring KV)
//     and 13 global NoPE layers (gs32 fractional_q4 KV).
//   * Attention gating sigmoid(gate) * attn_out, SwiGLU FFN.
//   * lm_head output multiplier 0.19611613513818404 and 20*tanh(logits/20).
//
// This translation unit is the scalar CPU reference. The HIP implementation in
// glimmer_w4a8_gpu.hip mirrors it operation for operation; the CPU path is the
// oracle used by the CPU and GPU graph tests. Activations are carried in FP32
// (the official checkpoint's residual stream is BF16); the FP32 choice is
// recorded as a known deviation because no official weights are available in
// this environment to calibrate the cast points.
namespace uka::glimmer {

struct GlimmerConfig {
    int64_t hidden = 6656;
    int64_t intermediate = 19968;
    int64_t layers = 52;
    int64_t q_heads = 32;
    int64_t kv_heads = 2;
    int64_t head_dim = 128;
    int64_t vocab = 202048;
    int64_t sliding_window = 2048;
    // Extra physical ring slots behind the visibility window. A block forward
    // writes `rows` positions before it attends, so a pure `sliding_window`
    // ring would overwrite keys the earliest rows of the same block still need.
    // Reserving slack keeps a block forward identical to row-by-row decoding;
    // blocks must therefore never exceed `slack_rows`.
    int64_t slack_rows = 1024;
    int64_t rope_theta = 500000;
    int64_t global_kv_group = 32;
    int64_t global_layer_period = 4; // layer index % period == period-1 is global
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float logit_softcap = 20.0f;

    int64_t attn_width() const { return q_heads * head_dim; }
    int64_t kv_width() const { return kv_heads * head_dim; }
    int64_t groups() const { return hidden / kFractionalQ4GroupSize; }
    int64_t ring_slots() const { return sliding_window + slack_rows; }
    bool global_layer(int64_t layer) const {
        return global_layer_period > 0 && layer % global_layer_period == global_layer_period - 1;
    }
    // Fails closed on shapes the canonical kernels cannot represent.
    bool validate(std::string& error) const;
};

// Owns a packed matrix when the graph is built synthetically or converted by the
// loader. Spans inside FractionalMatrix point into these vectors, so they must
// not move after the view is created (they are only ever built once).
struct GlimmerMatrixStorage {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale_bits;
    std::vector<uint16_t> offset_bits;
    FractionalMatrix view() const {
        return FractionalMatrix{rows, cols, packed, scale_bits, offset_bits};
    }
};

struct GlimmerLayerWeights {
    bool global = false;
    FractionalMatrix q_proj;
    FractionalMatrix k_proj;
    FractionalMatrix v_proj;
    FractionalMatrix gate_proj;
    FractionalMatrix o_proj;
    FractionalMatrix ffn_gate;
    FractionalMatrix ffn_up;
    FractionalMatrix ffn_down;
    std::span<const float> input_norm;
    std::span<const float> post_attention_norm;
    std::span<const float> pre_feedforward_norm;
    std::span<const float> post_feedforward_norm;
};

struct GlimmerWeights {
    // Nonempty only for a verified GPU-only PCLQ decoder cache.
    std::string pclq_cache;
    bool pclq_dense = false;
    std::vector<uint16_t> bf16_embed, bf16_head;
    GlimmerConfig config;
    FractionalMatrix embed_tokens;
    FractionalMatrix lm_head;
    std::span<const float> final_norm;
    std::vector<GlimmerLayerWeights> layers;
    // Stable backing storage (synthetic models and loader-converted norms).
    std::vector<float> owned_norms;
    std::vector<std::unique_ptr<GlimmerMatrixStorage>> owned_matrices;
    bool validate(std::string& error) const;
};

// ---------------------------------------------------------------------------
// Hybrid KV cache (host reference layout; the GPU executor keeps the same
// per-layer split in device memory).
// ---------------------------------------------------------------------------
struct GlimmerLayerCache {
    bool global = false;
    // Sliding-window layers: BF16 ring, [kv_heads][window][head_dim].
    std::vector<uint16_t> k;
    std::vector<uint16_t> v;
    // Global layers: gs32 fractional_q4, [kv_heads][capacity][head_dim/2]
    // packed and [kv_heads][capacity][head_dim/32] scale/offset.
    std::vector<uint8_t> k_packed;
    std::vector<uint8_t> v_packed;
    std::vector<uint16_t> k_scale;
    std::vector<uint16_t> k_offset;
    std::vector<uint16_t> v_scale;
    std::vector<uint16_t> v_offset;
};

struct GlimmerKvCache {
    GlimmerConfig config;
    int64_t capacity = 0; // maximum absolute position + 1 for global layers
    std::vector<GlimmerLayerCache> layers;
    bool init(const GlimmerConfig& config, int64_t capacity, std::string& error);
    void reset();
    size_t bytes() const;
};

// Optional residual-stream capture for the DFlash-2 drafter. `layers` holds
// 0-based target layer ids whose *output* residual (the tensor the next layer's
// input norm consumes) is wanted; `rows` must hold
// tokens.size() * layers.size() * config.hidden floats, row-major as
// [token][tap][hidden]. This is the HF `dflash_config.target_layer_ids`
// convention; GGUF stores the matching layer-input index (id + 1).
struct GlimmerTapOutput {
    std::span<const int64_t> layers;
    std::span<float> rows;
};

// Scalar reference forward. `tokens` are absolute token ids; `start_position`
// is the absolute position of tokens[0] (prefix reuse is therefore explicit).
// `logits` must hold tokens.size() * config.vocab floats. Returns false and sets
// `error` on a shape/cache violation.
bool glimmer_forward_cpu(const GlimmerWeights& weights, GlimmerKvCache& cache,
                         std::span<const int32_t> tokens, int64_t start_position,
                         std::span<float> logits, std::string& error);

// Same forward, additionally writing the requested residual taps. An empty
// `taps.layers` is exactly glimmer_forward_cpu().
bool glimmer_forward_cpu_taps(const GlimmerWeights& weights, GlimmerKvCache& cache,
                              std::span<const int32_t> tokens, int64_t start_position,
                              std::span<float> logits, const GlimmerTapOutput& taps,
                              std::string& error);

// Deterministic synthetic model used by the CPU/GPU tests and the smoke runner.
// `config` must satisfy validate(); the usual test configuration is a mini model
// (hidden 512, intermediate 512, 4 layers, 4 Q / 2 KV heads, head_dim 64,
// vocab 512, window 8) so that every kernel shape is exercised.
GlimmerConfig synthetic_glimmer_config();
GlimmerWeights make_synthetic_glimmer_weights(const GlimmerConfig& config, uint64_t seed);

// Test/benchmark helpers shared with the loader.
void glimmer_centered_rmsnorm(std::span<const float> input, std::span<const float> weight,
                              int64_t rows, int64_t cols, float eps, float post_scale,
                              std::span<float> output);
void glimmer_apply_rope(std::span<float> values, int64_t rows, int64_t heads, int64_t head_dim,
                        int64_t start_position, int64_t theta);

} // namespace uka::glimmer
