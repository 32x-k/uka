#pragma once

#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_graph.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Meta Muse Glimmer 1.5 30B official DFlash-2 drafter
// (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, revision
// 1966a87a...): the five-layer block drafter described by the drafter's own
// config.json (`DFlash2DraftModel`) and by UKA_INT4_IMPLEMENTATION.md §6.
//
// Graph (per proposal block, [anchor, mask * n], n <= block_size - 1):
//   * taps: the residual stream *after* target layers 1, 13, 25, 37, 49 are
//     concatenated to a 5 * hidden feature row and projected by `fc`
//     (W4A16) to the hidden width. The tap convention is the HF
//     `dflash_config.target_layer_ids` one: those ids are 0-based *output*
//     layer indices. GGUF's `dflash.target_layers` stores the matching *layer
//     input* index, i.e. `target_layer_ids + 1` (llama.cpp
//     conversion/muse_glimmer.py). The tap layer list is therefore explicit
//     and validated, never inferred from the file name.
//   * context pass: for each of the five drafter layers, K = Wk * rms(fc(taps))
//     (per-head QK RMSNorm then NEOX RoPE at the target position) and
//     V = Wv * rms(fc(taps)); K/V are stored as BF16 (the official cache
//     dtype).
//   * block pass: plain RMSNorm (the drafter weights are *not* centered, unlike
//     the target), a two-tap per-channel dynamic convolution whose
//     coefficients come from a BF16 low-rank projection of the same sublayer
//     input, Q/K/V, per-head QK RMSNorm, NEOX RoPE, non-causal attention over
//     the windowed context plus the whole block (last key = block end), then
//     `x += conv(Wo * attention)` and the SwiGLU FFN with the same dynamic
//     convolution on both sides.
//   * output: `output_norm` over rows 1..n, the target's raw `lm_head` (no
//     output multiplier and no soft-cap, multiplier 1.0), then the DFlash-2
//     low-rank candidate selector: top-k over the head logits, a greedy walk
//     that adds `predecessor[prev] . gate[r] . successor[id]` (rank 256,
//     BF16 codebooks) and picks the best candidate per row.
//
// The drafter never owns an embedding or a head: both are the target's, read
// as stored (the raw embedding row is used with no scale and no norm).
namespace uka::glimmer {

struct DrafterConfig {
    int64_t hidden = 6656;
    int64_t intermediate = 19968;
    int64_t layers = 5;
    int64_t q_heads = 32;
    int64_t kv_heads = 8;
    int64_t head_dim = 128;
    int64_t vocab = 202048;
    int64_t sliding_window = 2048;
    int64_t rope_theta = 500000;
    int64_t block_size = 16;
    int64_t mask_token_id = 201818;
    int64_t conv_kernel = 2;   // attention_conv / mlp_conv taps
    int64_t conv_group = 16;   // channel group of the dynamic coefficients
    int64_t selector_rank = 256;
    int64_t selector_top_k = 16;
    // HF output-layer ids. The canonical value is {1, 13, 25, 37, 49}; GGUF
    // stores {2, 14, 26, 38, 50} because it indexes layer *inputs*.
    std::vector<int64_t> target_layer_ids{1, 13, 25, 37, 49};
    float rms_norm_eps = 1e-5f;

    int64_t attn_width() const { return q_heads * head_dim; }
    int64_t kv_width() const { return kv_heads * head_dim; }
    int64_t feature_width() const {
        return static_cast<int64_t>(target_layer_ids.size()) * hidden;
    }
    int64_t conv_groups() const { return hidden / conv_group; }
    int64_t dynamic_width() const { return 2 * conv_kernel * conv_groups(); }
    int64_t taps() const { return static_cast<int64_t>(target_layer_ids.size()); }
    bool validate(std::string& error) const;
};

// Canonical 30B drafter config and the deterministic mini config used by the
// tests (hidden 512, FFN 512, 2 layers, 4 Q / 2 KV heads, head_dim 64,
// vocab 512, window 8, block 4, rank 32, top-k 4, taps at layers 1..5).
DrafterConfig canonical_drafter_config();
DrafterConfig synthetic_drafter_config();

// The two-tap dynamic convolution weights of one sublayer (attention or MLP).
struct DrafterConvWeights {
    // BF16 [2 * conv_kernel][hidden], index k = side * conv_kernel + tap.
    std::span<const uint16_t> base_kernel;
    // W4A16 [dynamic_width][hidden] (BF16 in the official file).
    std::span<const uint16_t> kernel_projection;
};

struct DrafterLayerWeights {
    DrafterConvWeights attention_conv;
    DrafterConvWeights mlp_conv;
    FractionalMatrix q_proj; // [attn_width][hidden]
    FractionalMatrix k_proj; // [kv_width][hidden]
    FractionalMatrix v_proj; // [kv_width][hidden]
    FractionalMatrix o_proj; // [hidden][attn_width]
    FractionalMatrix gate_proj; // [intermediate][hidden]
    FractionalMatrix up_proj;   // [intermediate][hidden]
    FractionalMatrix down_proj; // [hidden][intermediate]
    std::span<const float> input_norm;          // plain (not 1 + w)
    std::span<const float> post_attention_norm; // plain
    std::span<const float> q_norm; // [head_dim]
    std::span<const float> k_norm; // [head_dim]
};

struct DrafterWeights {
    DrafterConfig config;
    FractionalMatrix fc; // [hidden][feature_width]
    std::span<const float> hidden_norm;
    std::span<const float> output_norm;
    std::span<const uint16_t> selector_hidden;      // BF16 [rank][hidden]
    std::span<const uint16_t> predecessor_codebook; // BF16 [vocab][rank]
    std::span<const uint16_t> successor_codebook;   // BF16 [vocab][rank]
    std::vector<DrafterLayerWeights> layers;
    // Stable backing storage for the loader / synthetic builder.
    std::vector<float> owned_norms;
    std::vector<uint16_t> owned_bf16;
    std::vector<std::unique_ptr<GlimmerMatrixStorage>> owned_matrices;
    bool validate(std::string& error) const;
};

// Host reference KV cache: BF16 keys and values, [capacity][kv_width] per
// layer. `length` is the number of target positions the drafter has consumed.
struct DrafterLayerCache {
    std::vector<uint16_t> k;
    std::vector<uint16_t> v;
};

struct DrafterKvCache {
    DrafterConfig config;
    int64_t capacity = 0;
    int64_t length = 0;
    std::vector<DrafterLayerCache> layers;
    bool init(const DrafterConfig& config, int64_t capacity, std::string& error);
    void reset();
    size_t bytes() const;
};

// ---------------------------------------------------------------------------
// Loader (payload reads only; no download)
// ---------------------------------------------------------------------------
struct DrafterLoadStats {
    int64_t tensors = 0;
    int64_t fractional_q4 = 0; // packed weight_packed/scale/offset triplets
    int64_t bf16 = 0;
    int64_t f16 = 0;
    uint64_t payload_bytes = 0;
};

bool load_drafter_config(const std::filesystem::path& dir, DrafterConfig& config,
                         std::string& error);
// `weights` owns every payload it reads. The directory must contain exactly the
// canonical 153 tensors (36 fractional_q4 triplets, 45 BF16 + 72 F16 tensors).
bool load_drafter_weights(const std::filesystem::path& dir, const DrafterConfig& config,
                          DrafterWeights& weights, std::string& error,
                          DrafterLoadStats* stats = nullptr);
// Header-only validation of a captured SafeTensors metadata JSON (the shape
// used by `metadata/drafter_model.safetensors.header.json`) or of a raw
// SafeTensors header. Reads no payload.
bool validate_drafter_header(std::span<const uint8_t> json, const DrafterConfig& config,
                             DrafterLoadStats& stats, std::string& error);

// Deterministic synthetic drafter (mini shapes) used by the CPU/GPU tests.
DrafterWeights make_synthetic_drafter_weights(const DrafterConfig& config, uint64_t seed);

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
// Plain (non-centered) RMSNorm used by the drafter: out = (x * rsqrt(mean+eps)) * w.
void drafter_rmsnorm(std::span<const float> input, std::span<const float> weight, int64_t rows,
                     int64_t cols, float eps, std::span<float> output);

// Half-split NEOX RoPE in place on [rows][heads][head_dim].
void drafter_rope_neox(std::span<float> values, int64_t rows, int64_t heads, int64_t head_dim,
                       int64_t start_position, int64_t theta);

// Two-tap dynamic convolution, `side` 0 (pre-projection) or 1 (post-projection).
void drafter_dynamic_conv(std::span<const float> input, std::span<const uint16_t> base_kernel,
                          std::span<const float> coefficients, int64_t rows, int64_t width,
                          int64_t conv_kernel, int64_t conv_group, int64_t side,
                          std::span<float> output);

// Appends `tap_rows.size() / (taps * hidden)` rows at `first_position` (which
// must equal cache.length).
bool drafter_append_context_cpu(const DrafterWeights& weights, DrafterKvCache& cache,
                                std::span<const float> tap_rows, int64_t first_position,
                                std::string& error);

// Proposes `n` tokens after `anchor` at absolute `position` (== cache.length).
// `target` supplies the raw embedding and the raw head. `hidden_out`, when
// sized n * hidden, receives the rows the head read.
bool drafter_propose_cpu(const DrafterWeights& weights, DrafterKvCache& cache,
                         const GlimmerWeights& target, int32_t anchor, int64_t n,
                         std::span<int32_t> proposals, std::span<float> hidden_out,
                         std::string& error);

void drafter_truncate_cpu(DrafterKvCache& cache, int64_t length);

// Dequantized W4A16 matrix product: out[r][n] = sum_k W[n,k] * x[r][k], with
// W[n,k] = (code + offset) * scale in FP32. Used by the CPU reference and by
// the tests as the oracle for the device kernel.
void drafter_w4a16_matmul(const FractionalMatrix& matrix, std::span<const float> x, int64_t rows,
                          std::span<float> out);

// BF16 matrix product: out[r][n] = sum_k bf16(W[n,k]) * x[r][k].
void drafter_bf16_matmul(std::span<const uint16_t> weights, int64_t outputs, int64_t width,
                         std::span<const float> x, int64_t rows, std::span<float> out);

// DFlash-2 candidate selector (top-k + greedy rank-256 walk). `logits` is
// [rows][vocab], `gate` [rows][rank]; the codebooks are BF16 [vocab][rank].
void drafter_select(std::span<const float> logits, int64_t rows, int64_t vocab,
                    std::span<const float> gate, int64_t rank,
                    std::span<const uint16_t> predecessor,
                    std::span<const uint16_t> successor, int32_t anchor, int64_t top_k,
                    std::span<int32_t> result);

} // namespace uka::glimmer
