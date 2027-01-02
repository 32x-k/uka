#include "uka/glimmer_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace uka::glimmer {
namespace {

// ---------------------------------------------------------------------------
// Deterministic RNG for the synthetic model (splitmix64).
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // Uniform in [0, 1).
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double range(double lo, double hi) { return lo + (hi - lo) * unit(); }
};

GlimmerMatrixStorage make_synthetic_matrix(int64_t rows, int64_t cols, double scale_lo,
                                           double scale_hi, Rng& rng) {
    GlimmerMatrixStorage out;
    out.rows = rows;
    out.cols = cols;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    out.packed.resize(static_cast<size_t>(rows * (cols / 2)));
    out.scale_bits.resize(static_cast<size_t>(rows * groups));
    out.offset_bits.resize(static_cast<size_t>(rows * groups));
    for (size_t i = 0; i < out.packed.size(); ++i) {
        const uint8_t lo = static_cast<uint8_t>(rng.next() & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>(rng.next() & 0x0Fu);
        out.packed[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (size_t i = 0; i < out.scale_bits.size(); ++i) {
        out.scale_bits[i] = f32_to_f16_bits(static_cast<float>(rng.range(scale_lo, scale_hi)));
        out.offset_bits[i] = f32_to_f16_bits(static_cast<float>(rng.range(-8.0, 8.0)));
    }
    return out;
}

// ---------------------------------------------------------------------------
// CPU activation quantization / W4A8 matmul (same arithmetic as the GPU path).
// ---------------------------------------------------------------------------
struct CpuActivation {
    std::vector<int8_t> codes;
    std::vector<int32_t> sums;
    std::vector<float> scale;
    int64_t tokens = 0;
    int64_t cols = 0;
};

bool quantize_tokens(std::span<const float> x, int64_t tokens, int64_t cols, CpuActivation& out,
                     std::string& error) {
    if (tokens <= 0 || cols <= 0 || cols % kFractionalQ4GroupSize != 0 ||
        x.size() != static_cast<size_t>(tokens * cols)) {
        error = "activation quantization shape mismatch";
        return false;
    }
    const int64_t groups = cols / kFractionalQ4GroupSize;
    out.tokens = tokens;
    out.cols = cols;
    out.codes.assign(static_cast<size_t>(tokens * cols), 0);
    out.sums.assign(static_cast<size_t>(tokens * groups), 0);
    out.scale.assign(static_cast<size_t>(tokens), 0.0f);
    for (int64_t t = 0; t < tokens; ++t) {
        const auto row = x.subspan(static_cast<size_t>(t * cols), static_cast<size_t>(cols));
        const ActivationQuantParams params = activation_quant_params(row);
        if (!(params.scale > 0.0f)) {
            error = "activation quantization produced a non-positive scale";
            return false;
        }
        out.scale[static_cast<size_t>(t)] = params.scale;
        const auto codes = std::span<int8_t>(out.codes.data() + t * cols, static_cast<size_t>(cols));
        if (!activation_quantize_token(row, params, codes)) {
            error = "activation quantization rejected a non-finite value";
            return false;
        }
        for (int64_t g = 0; g < groups; ++g) {
            out.sums[static_cast<size_t>(t * groups + g)] =
                w4a8_activation_sum(codes.subspan(static_cast<size_t>(g * kFractionalQ4GroupSize),
                                                  static_cast<size_t>(kFractionalQ4GroupSize)));
        }
    }
    return true;
}

// out[t * rows + row]
void matmul(const FractionalMatrix& matrix, const CpuActivation& act, std::span<float> out) {
    const int64_t rows = matrix.rows;
    const int64_t cols = matrix.cols;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    for (int64_t t = 0; t < act.tokens; ++t) {
        const int8_t* codes = act.codes.data() + t * cols;
        const int32_t* sums = act.sums.data() + t * groups;
        float* dst = out.data() + t * rows;
        for (int64_t row = 0; row < rows; ++row) {
            const uint8_t* row_codes = matrix.packed.data() + row * (cols / 2);
            float acc = 0.0f;
            for (int64_t g = 0; g < groups; ++g) {
                const auto group_codes = std::span<const uint8_t>(
                    row_codes + g * (kFractionalQ4GroupSize / 2),
                    static_cast<size_t>(kFractionalQ4GroupSize / 2));
                const auto group_act = std::span<const int8_t>(
                    codes + g * kFractionalQ4GroupSize, static_cast<size_t>(kFractionalQ4GroupSize));
                const int32_t dot = w4a8_group_int_dot_packed(group_codes, group_act);
                const float s = matrix.scale(row, g);
                const float o = matrix.offset(row, g);
                acc += s * (static_cast<float>(dot) + o * static_cast<float>(sums[g]));
            }
            dst[row] = act.scale[static_cast<size_t>(t)] * acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Global-layer KV (gs32 fractional_q4) store / dequant.
// ---------------------------------------------------------------------------
int64_t global_group_count(const GlimmerConfig& cfg) { return cfg.head_dim / cfg.global_kv_group; }

void store_global_kv(GlimmerLayerCache& layer, const GlimmerConfig& cfg, int64_t capacity,
                     int64_t position, const float* k, const float* v) {
    const int64_t groups = global_group_count(cfg);
    const int64_t packed_row = cfg.head_dim / 2;
    for (int64_t h = 0; h < cfg.kv_heads; ++h) {
        const int64_t base_packed = (h * capacity + position) * packed_row;
        const int64_t base_param = (h * capacity + position) * groups;
        for (int64_t g = 0; g < groups; ++g) {
            const auto span_k = std::span<const float>(k + h * cfg.head_dim + g * cfg.global_kv_group,
                                                       static_cast<size_t>(cfg.global_kv_group));
            const auto span_v = std::span<const float>(v + h * cfg.head_dim + g * cfg.global_kv_group,
                                                       static_cast<size_t>(cfg.global_kv_group));
            uint8_t codes_k[32];
            uint8_t codes_v[32];
            const FractionalGroupParams pk = fractional_group_params(span_k);
            const FractionalGroupParams pv = fractional_group_params(span_v);
            fractional_quantize_group(span_k, pk, codes_k);
            fractional_quantize_group(span_v, pv, codes_v);
            for (int64_t j = 0; j < cfg.global_kv_group / 2; ++j) {
                layer.k_packed[static_cast<size_t>(base_packed + g * (cfg.global_kv_group / 2) + j)] =
                    static_cast<uint8_t>(codes_k[2 * j] | (codes_k[2 * j + 1] << 4));
                layer.v_packed[static_cast<size_t>(base_packed + g * (cfg.global_kv_group / 2) + j)] =
                    static_cast<uint8_t>(codes_v[2 * j] | (codes_v[2 * j + 1] << 4));
            }
            layer.k_scale[static_cast<size_t>(base_param + g)] = pk.scale_bits;
            layer.k_offset[static_cast<size_t>(base_param + g)] = pk.offset_bits;
            layer.v_scale[static_cast<size_t>(base_param + g)] = pv.scale_bits;
            layer.v_offset[static_cast<size_t>(base_param + g)] = pv.offset_bits;
        }
    }
}

void load_global_kv(const GlimmerLayerCache& layer, const GlimmerConfig& cfg, int64_t capacity,
                    int64_t position, int64_t head, bool want_v, std::span<float> out) {
    const int64_t groups = global_group_count(cfg);
    const int64_t packed_row = cfg.head_dim / 2;
    const int64_t base_packed = (head * capacity + position) * packed_row;
    const int64_t base_param = (head * capacity + position) * groups;
    const std::vector<uint8_t>& packed = want_v ? layer.v_packed : layer.k_packed;
    const std::vector<uint16_t>& scales = want_v ? layer.v_scale : layer.k_scale;
    const std::vector<uint16_t>& offsets = want_v ? layer.v_offset : layer.k_offset;
    for (int64_t g = 0; g < groups; ++g) {
        const float s = f16_bits_to_f32(scales[static_cast<size_t>(base_param + g)]);
        const float o = f16_bits_to_f32(offsets[static_cast<size_t>(base_param + g)]);
        for (int64_t j = 0; j < cfg.global_kv_group / 2; ++j) {
            const uint8_t byte =
                packed[static_cast<size_t>(base_packed + g * (cfg.global_kv_group / 2) + j)];
            out[static_cast<size_t>(g * cfg.global_kv_group + 2 * j)] =
                (static_cast<float>(byte & 0x0Fu) + o) * s;
            out[static_cast<size_t>(g * cfg.global_kv_group + 2 * j + 1)] =
                (static_cast<float>(byte >> 4) + o) * s;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------
void glimmer_centered_rmsnorm(std::span<const float> input, std::span<const float> weight,
                              int64_t rows, int64_t cols, float eps, float post_scale,
                              std::span<float> output) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* src = input.data() + r * cols;
        float* dst = output.data() + r * cols;
        float sum = 0.0f;
        for (int64_t i = 0; i < cols; ++i) sum += src[i] * src[i];
        const float scale = 1.0f / std::sqrt(sum / static_cast<float>(cols) + eps) * post_scale;
        for (int64_t i = 0; i < cols; ++i) {
            const float w = weight.empty() ? 1.0f : (1.0f + weight[static_cast<size_t>(i)]);
            dst[i] = src[i] * scale * w;
        }
    }
}

void glimmer_apply_rope(std::span<float> values, int64_t rows, int64_t heads, int64_t head_dim,
                        int64_t start_position, int64_t theta) {
    const int64_t half = head_dim / 2;
    const double base = static_cast<double>(theta);
    for (int64_t r = 0; r < rows; ++r) {
        const double position = static_cast<double>(start_position + r);
        for (int64_t h = 0; h < heads; ++h) {
            float* head = values.data() + (r * heads + h) * head_dim;
            for (int64_t d = 0; d < half; ++d) {
                const double exponent = static_cast<double>(2 * d) / static_cast<double>(head_dim);
                const double angle = position * std::pow(base, -exponent);
                const float c = static_cast<float>(std::cos(angle));
                const float s = static_cast<float>(std::sin(angle));
                const float x1 = head[d];
                const float x2 = head[d + half];
                head[d] = x1 * c - x2 * s;
                head[d + half] = x2 * c + x1 * s;
            }
        }
    }
}

bool GlimmerConfig::validate(std::string& error) const {
    auto fail = [&](const std::string& message) {
        error = message;
        return false;
    };
    if (layers <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0) return fail("empty config");
    if (hidden % kFractionalQ4GroupSize != 0) return fail("hidden must be a multiple of 256");
    if (intermediate % kFractionalQ4GroupSize != 0) return fail("intermediate must be a multiple of 256");
    if (vocab <= 0) return fail("vocab must be positive");
    if (attn_width() % kFractionalQ4GroupSize != 0) return fail("attention width must be a multiple of 256");
    if (head_dim % global_kv_group != 0) return fail("head_dim must be a multiple of the global KV group");
    if (head_dim % 2 != 0) return fail("head_dim must be even for half-split RoPE");
    if (q_heads % kv_heads != 0) return fail("q_heads must be divisible by kv_heads");
    if (sliding_window <= 0) return fail("sliding window must be positive");
    if (slack_rows < 0) return fail("ring slack must not be negative");
    if (global_layer_period <= 0) return fail("global layer period must be positive");
    if (!(rms_norm_eps > 0.0f) || !(post_norm_eps > 0.0f)) return fail("norm eps must be positive");
    return true;
}

bool GlimmerWeights::validate(std::string& error) const {
    if (!config.validate(error)) return false;
    auto check = [&](const FractionalMatrix& m, int64_t rows, int64_t cols, const char* what) {
        if (m.rows != rows || m.cols != cols || !m.valid()) {
            error = std::string("matrix shape mismatch: ") + what;
            return false;
        }
        return true;
    };
    if (!bf16_embed.empty() || !bf16_head.empty()) {
        const size_t elements = size_t(config.vocab) * config.hidden;
        if (bf16_embed.size() != elements || bf16_head.size() != elements) {
            error = "invalid Glimmer BF16 boundaries";
            return false;
        }
    } else if (!check(embed_tokens, config.vocab, config.hidden, "embed_tokens") ||
               !check(lm_head, config.vocab, config.hidden, "lm_head")) return false;
    if (final_norm.size() != static_cast<size_t>(config.hidden)) {
        error = "final norm size mismatch";
        return false;
    }
    if (layers.size() != static_cast<size_t>(config.layers)) {
        error = "layer count mismatch";
        return false;
    }
    for (int64_t i = 0; i < config.layers; ++i) {
        const GlimmerLayerWeights& layer = layers[static_cast<size_t>(i)];
        const int64_t aw = config.attn_width();
        const int64_t kw = config.kv_width();
        if (pclq_cache.empty()) {
            if (!check(layer.q_proj, aw, config.hidden, "q_proj")) return false;
            if (!check(layer.k_proj, kw, config.hidden, "k_proj")) return false;
            if (!check(layer.v_proj, kw, config.hidden, "v_proj")) return false;
            if (!check(layer.gate_proj, aw, config.hidden, "gate_proj")) return false;
            if (!check(layer.o_proj, config.hidden, aw, "o_proj")) return false;
            if (!check(layer.ffn_gate, config.intermediate, config.hidden, "ffn_gate")) return false;
            if (!check(layer.ffn_up, config.intermediate, config.hidden, "ffn_up")) return false;
            if (!check(layer.ffn_down, config.hidden, config.intermediate, "ffn_down")) return false;
        }
        const auto norm_ok = [&](std::span<const float> w) {
            return w.size() == static_cast<size_t>(config.hidden);
        };
        if (!norm_ok(layer.input_norm) || !norm_ok(layer.post_attention_norm) ||
            !norm_ok(layer.pre_feedforward_norm) || !norm_ok(layer.post_feedforward_norm)) {
            error = "layer norm size mismatch";
            return false;
        }
        if (layer.global != config.global_layer(i)) {
            error = "layer attention type mismatch";
            return false;
        }
    }
    return true;
}

bool GlimmerKvCache::init(const GlimmerConfig& cfg, int64_t max_capacity, std::string& error) {
    if (!cfg.validate(error)) return false;
    if (max_capacity <= 0) {
        error = "KV cache capacity must be positive";
        return false;
    }
    config = cfg;
    capacity = max_capacity;
    layers.assign(static_cast<size_t>(cfg.layers), GlimmerLayerCache{});
    const int64_t groups = cfg.head_dim / cfg.global_kv_group;
    for (int64_t i = 0; i < cfg.layers; ++i) {
        GlimmerLayerCache& layer = layers[static_cast<size_t>(i)];
        layer.global = cfg.global_layer(i);
        if (layer.global) {
            const size_t packed = static_cast<size_t>(cfg.kv_heads * capacity * (cfg.head_dim / 2));
            const size_t params = static_cast<size_t>(cfg.kv_heads * capacity * groups);
            layer.k_packed.assign(packed, 0);
            layer.v_packed.assign(packed, 0);
            layer.k_scale.assign(params, 0);
            layer.k_offset.assign(params, 0);
            layer.v_scale.assign(params, 0);
            layer.v_offset.assign(params, 0);
        } else {
            const size_t elements =
                static_cast<size_t>(cfg.kv_heads * cfg.ring_slots() * cfg.head_dim);
            layer.k.assign(elements, 0);
            layer.v.assign(elements, 0);
        }
    }
    return true;
}

void GlimmerKvCache::reset() {
    for (GlimmerLayerCache& layer : layers) {
        std::fill(layer.k.begin(), layer.k.end(), uint16_t{0});
        std::fill(layer.v.begin(), layer.v.end(), uint16_t{0});
        std::fill(layer.k_packed.begin(), layer.k_packed.end(), uint8_t{0});
        std::fill(layer.v_packed.begin(), layer.v_packed.end(), uint8_t{0});
        std::fill(layer.k_scale.begin(), layer.k_scale.end(), uint16_t{0});
        std::fill(layer.k_offset.begin(), layer.k_offset.end(), uint16_t{0});
        std::fill(layer.v_scale.begin(), layer.v_scale.end(), uint16_t{0});
        std::fill(layer.v_offset.begin(), layer.v_offset.end(), uint16_t{0});
    }
}

size_t GlimmerKvCache::bytes() const {
    size_t total = 0;
    for (const GlimmerLayerCache& layer : layers) {
        total += layer.k.size() * sizeof(uint16_t) + layer.v.size() * sizeof(uint16_t);
        total += layer.k_packed.size() + layer.v_packed.size();
        total += (layer.k_scale.size() + layer.k_offset.size() + layer.v_scale.size() +
                  layer.v_offset.size()) * sizeof(uint16_t);
    }
    return total;
}

// ---------------------------------------------------------------------------
// CPU reference forward
// ---------------------------------------------------------------------------
bool glimmer_forward_cpu(const GlimmerWeights& weights, GlimmerKvCache& cache,
                         std::span<const int32_t> tokens, int64_t start_position,
                         std::span<float> logits, std::string& error) {
    const GlimmerTapOutput taps{};
    return glimmer_forward_cpu_taps(weights, cache, tokens, start_position, logits, taps,
                                    error);
}

bool glimmer_forward_cpu_taps(const GlimmerWeights& weights, GlimmerKvCache& cache,
                              std::span<const int32_t> tokens, int64_t start_position,
                              std::span<float> logits, const GlimmerTapOutput& taps,
                              std::string& error) {
    const GlimmerConfig& cfg = weights.config;
    if (!weights.pclq_cache.empty() || !weights.bf16_embed.empty()) {
        error = "PCLQ or BF16 requires the HIP executor";
        return false;
    }
    if (!weights.validate(error)) return false;
    if (cache.config.hidden != cfg.hidden || cache.capacity <= 0) {
        error = "KV cache does not match the model";
        return false;
    }
    const int64_t count = static_cast<int64_t>(tokens.size());
    if (count <= 0) {
        error = "empty token batch";
        return false;
    }
    if (start_position < 0 || start_position + count > cache.capacity) {
        error = "position range exceeds the KV cache capacity";
        return false;
    }
    if (logits.size() != static_cast<size_t>(count * cfg.vocab)) {
        error = "logits buffer size mismatch";
        return false;
    }
    for (int32_t token : tokens) {
        if (token < 0 || token >= cfg.vocab) {
            error = "token id out of range";
            return false;
        }
    }
    const int64_t tap_count = static_cast<int64_t>(taps.layers.size());
    if (tap_count > 0) {
        if (taps.rows.size() != static_cast<size_t>(count * tap_count * cfg.hidden)) {
            error = "tap buffer size mismatch";
            return false;
        }
        for (int64_t tap_layer : taps.layers) {
            if (tap_layer < 0 || tap_layer >= cfg.layers) {
                error = "tap layer id out of range";
                return false;
            }
        }
    }

    const int64_t hidden = cfg.hidden;
    const int64_t aw = cfg.attn_width();
    const int64_t kw = cfg.kv_width();
    const int64_t hd = cfg.head_dim;
    const int64_t gqa = cfg.q_heads / cfg.kv_heads;

    std::vector<float> x(static_cast<size_t>(count * hidden));
    std::vector<float> normed(static_cast<size_t>(count * hidden));
    std::vector<float> q(static_cast<size_t>(count * aw));
    std::vector<float> k(static_cast<size_t>(count * kw));
    std::vector<float> v(static_cast<size_t>(count * kw));
    std::vector<float> gate(static_cast<size_t>(count * aw));
    std::vector<float> attn(static_cast<size_t>(count * aw));
    std::vector<float> proj(static_cast<size_t>(count * hidden));
    std::vector<float> ffn(static_cast<size_t>(count * cfg.intermediate));
    std::vector<float> ffn_up(static_cast<size_t>(count * cfg.intermediate));
    std::vector<float> down(static_cast<size_t>(count * hidden));
    std::vector<float> key_row(static_cast<size_t>(hd));
    std::vector<float> value_row(static_cast<size_t>(hd));
    std::vector<float> scores;

    // Embedding lookup (weight-only dequant) followed by the weightless RMSNorm.
    for (int64_t t = 0; t < count; ++t) {
        const int32_t token = tokens[static_cast<size_t>(t)];
        float* dst = x.data() + t * hidden;
        if (!fractional_dequantize_row_f32(weights.embed_tokens, token, std::span<float>(dst, hidden))) {
            error = "embedding dequantization failed";
            return false;
        }
    }
    glimmer_centered_rmsnorm(x, {}, count, hidden, cfg.rms_norm_eps, 1.0f, normed);

    CpuActivation activation;
    for (int64_t layer_index = 0; layer_index < cfg.layers; ++layer_index) {
        const GlimmerLayerWeights& layer = weights.layers[static_cast<size_t>(layer_index)];
        GlimmerLayerCache& kv = cache.layers[static_cast<size_t>(layer_index)];

        glimmer_centered_rmsnorm(normed, layer.input_norm, count, hidden, cfg.rms_norm_eps, 1.0f,
                                 x);
        if (!quantize_tokens(x, count, hidden, activation, error)) return false;
        matmul(layer.q_proj, activation, q);
        matmul(layer.k_proj, activation, k);
        matmul(layer.v_proj, activation, v);
        matmul(layer.gate_proj, activation, gate);

        glimmer_centered_rmsnorm(q, {}, count * cfg.q_heads, hd, cfg.rms_norm_eps, cfg.qk_scale, q);
        glimmer_centered_rmsnorm(k, {}, count * cfg.kv_heads, hd, cfg.rms_norm_eps, 1.0f, k);
        if (!layer.global) {
            glimmer_apply_rope(q, count, cfg.q_heads, hd, start_position, cfg.rope_theta);
            glimmer_apply_rope(k, count, cfg.kv_heads, hd, start_position, cfg.rope_theta);
        }

        // Write and attend one row at a time. A block longer than the sliding
        // window would otherwise overwrite the ring slots that the earlier rows
        // of the same block still need, so the batch result would depend on the
        // block length instead of matching one-token-at-a-time decoding.
        for (int64_t t = 0; t < count; ++t) {
            const int64_t position = start_position + t;
            if (layer.global) {
                store_global_kv(kv, cfg, cache.capacity, position, k.data() + t * kw, v.data() + t * kw);
            } else {
                const int64_t slot = position % cfg.ring_slots();
                for (int64_t h = 0; h < cfg.kv_heads; ++h) {
                    const int64_t dst = (h * cfg.ring_slots() + slot) * hd;
                    for (int64_t d = 0; d < hd; ++d) {
                        kv.k[static_cast<size_t>(dst + d)] =
                            f32_to_bf16_bits(k[static_cast<size_t>(t * kw + h * hd + d)]);
                        kv.v[static_cast<size_t>(dst + d)] =
                            f32_to_bf16_bits(v[static_cast<size_t>(t * kw + h * hd + d)]);
                    }
                }
            }
            const int64_t first = layer.global
                                      ? 0
                                      : std::max<int64_t>(0, position - cfg.sliding_window + 1);
            scores.resize(static_cast<size_t>(position - first + 1));
            for (int64_t qh = 0; qh < cfg.q_heads; ++qh) {
                const int64_t kvh = qh / gqa;
                const float* qrow = q.data() + (t * cfg.q_heads + qh) * hd;
                float best = -std::numeric_limits<float>::infinity();
                for (int64_t pos = first; pos <= position; ++pos) {
                    float dot = 0.0f;
                    if (layer.global) {
                        load_global_kv(kv, cfg, cache.capacity, pos, kvh, false, key_row);
                        for (int64_t d = 0; d < hd; ++d) dot += qrow[d] * key_row[static_cast<size_t>(d)];
                    } else {
                        const int64_t slot = pos % cfg.ring_slots();
                        const int64_t base = (kvh * cfg.ring_slots() + slot) * hd;
                        for (int64_t d = 0; d < hd; ++d) {
                            dot += qrow[d] * bf16_bits_to_f32(kv.k[static_cast<size_t>(base + d)]);
                        }
                    }
                    const float score = dot / std::sqrt(static_cast<float>(hd));
                    scores[static_cast<size_t>(pos - first)] = score;
                    best = std::max(best, score);
                }
                float total = 0.0f;
                for (float& score : scores) {
                    score = std::exp(score - best);
                    total += score;
                }
                float* out = attn.data() + (t * cfg.q_heads + qh) * hd;
                std::fill(out, out + hd, 0.0f);
                for (int64_t pos = first; pos <= position; ++pos) {
                    const float p = scores[static_cast<size_t>(pos - first)] / total;
                    if (layer.global) {
                        load_global_kv(kv, cfg, cache.capacity, pos, kvh, true, value_row);
                        for (int64_t d = 0; d < hd; ++d) {
                            out[d] += p * value_row[static_cast<size_t>(d)];
                        }
                    } else {
                        const int64_t slot = pos % cfg.ring_slots();
                        const int64_t base = (kvh * cfg.ring_slots() + slot) * hd;
                        for (int64_t d = 0; d < hd; ++d) {
                            out[d] += p * bf16_bits_to_f32(kv.v[static_cast<size_t>(base + d)]);
                        }
                    }
                }
            }
        }

        for (size_t i = 0; i < attn.size(); ++i) {
            const float g = gate[i];
            attn[i] *= 1.0f / (1.0f + std::exp(-g));
        }
        if (!quantize_tokens(attn, count, aw, activation, error)) return false;
        matmul(layer.o_proj, activation, proj);
        glimmer_centered_rmsnorm(proj, layer.post_attention_norm, count, hidden, cfg.post_norm_eps,
                                 1.0f, proj);
        for (size_t i = 0; i < x.size(); ++i) normed[i] += proj[i];

        glimmer_centered_rmsnorm(normed, layer.pre_feedforward_norm, count, hidden,
                                 cfg.post_norm_eps, 1.0f, x);
        if (!quantize_tokens(x, count, hidden, activation, error)) return false;
        matmul(layer.ffn_gate, activation, ffn);
        matmul(layer.ffn_up, activation, ffn_up);
        for (size_t i = 0; i < ffn.size(); ++i) {
            const float g = ffn[i];
            ffn[i] = (g / (1.0f + std::exp(-g))) * ffn_up[i];
        }
        if (!quantize_tokens(ffn, count, cfg.intermediate, activation, error)) return false;
        matmul(layer.ffn_down, activation, down);
        glimmer_centered_rmsnorm(down, layer.post_feedforward_norm, count, hidden,
                                 cfg.post_norm_eps, 1.0f, down);
        for (size_t i = 0; i < normed.size(); ++i) normed[i] += down[i];
        for (int64_t j = 0; j < tap_count; ++j) {
            if (taps.layers[static_cast<size_t>(j)] != layer_index) continue;
            for (int64_t t = 0; t < count; ++t) {
                std::copy_n(normed.data() + t * hidden, hidden,
                            taps.rows.data() + (t * tap_count + j) * hidden);
            }
        }
    }

    glimmer_centered_rmsnorm(normed, weights.final_norm, count, hidden, cfg.rms_norm_eps, 1.0f, x);
    if (!quantize_tokens(x, count, hidden, activation, error)) return false;
    std::vector<float> raw_logits(static_cast<size_t>(cfg.vocab));
    for (int64_t t = 0; t < count; ++t) {
        CpuActivation single;
        single.tokens = 1;
        single.cols = hidden;
        single.codes.assign(activation.codes.begin() + t * hidden,
                            activation.codes.begin() + (t + 1) * hidden);
        single.sums.assign(activation.sums.begin() + t * (hidden / kFractionalQ4GroupSize),
                           activation.sums.begin() + (t + 1) * (hidden / kFractionalQ4GroupSize));
        single.scale.assign(1, activation.scale[static_cast<size_t>(t)]);
        matmul(weights.lm_head, single, raw_logits);
        float* dst = logits.data() + t * cfg.vocab;
        const float cap = cfg.logit_softcap;
        for (int64_t i = 0; i < cfg.vocab; ++i) {
            float value = raw_logits[static_cast<size_t>(i)] * cfg.output_multiplier;
            if (cap > 0.0f) value = cap * std::tanh(value / cap);
            dst[i] = value;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Synthetic model
// ---------------------------------------------------------------------------
GlimmerConfig synthetic_glimmer_config() {
    GlimmerConfig cfg;
    cfg.hidden = 512;
    cfg.intermediate = 512;
    cfg.layers = 4;
    cfg.q_heads = 4;
    cfg.kv_heads = 2;
    cfg.head_dim = 64;
    cfg.vocab = 512;
    cfg.sliding_window = 8;
    cfg.slack_rows = 8;
    cfg.rope_theta = 500000;
    cfg.global_kv_group = 32;
    cfg.global_layer_period = 4;
    return cfg;
}

GlimmerWeights make_synthetic_glimmer_weights(const GlimmerConfig& config, uint64_t seed) {
    GlimmerWeights weights;
    weights.config = config;
    Rng rng{seed};
    const int64_t hidden = config.hidden;
    const int64_t intermediate = config.intermediate;
    const int64_t aw = config.attn_width();
    const int64_t kw = config.kv_width();

    auto add_matrix = [&](int64_t rows, int64_t cols, double lo, double hi) {
        weights.owned_matrices.push_back(
            std::make_unique<GlimmerMatrixStorage>(make_synthetic_matrix(rows, cols, lo, hi, rng)));
        return weights.owned_matrices.back()->view();
    };

    weights.embed_tokens = add_matrix(config.vocab, hidden, 0.01, 0.03);
    weights.lm_head = add_matrix(config.vocab, hidden, 0.01, 0.03);

    // All norms share one stable buffer: 4 per layer + the final norm.
    weights.owned_norms.reserve(static_cast<size_t>((config.layers * 4 + 1) * hidden));
    for (int64_t i = 0; i < (config.layers * 4 + 1) * hidden; ++i) {
        weights.owned_norms.push_back(static_cast<float>(rng.range(-0.05, 0.05)));
    }
    weights.final_norm =
        std::span<const float>(weights.owned_norms.data() + config.layers * 4 * hidden,
                               static_cast<size_t>(hidden));

    weights.layers.resize(static_cast<size_t>(config.layers));
    for (int64_t i = 0; i < config.layers; ++i) {
        GlimmerLayerWeights& layer = weights.layers[static_cast<size_t>(i)];
        layer.global = config.global_layer(i);
        layer.q_proj = add_matrix(aw, hidden, 0.01, 0.03);
        layer.k_proj = add_matrix(kw, hidden, 0.01, 0.03);
        layer.v_proj = add_matrix(kw, hidden, 0.01, 0.03);
        layer.gate_proj = add_matrix(aw, hidden, 0.01, 0.03);
        layer.o_proj = add_matrix(hidden, aw, 0.01, 0.03);
        layer.ffn_gate = add_matrix(intermediate, hidden, 0.01, 0.03);
        layer.ffn_up = add_matrix(intermediate, hidden, 0.01, 0.03);
        layer.ffn_down = add_matrix(hidden, intermediate, 0.01, 0.03);
        const size_t base = static_cast<size_t>(i * 4 * hidden);
        layer.input_norm = std::span<const float>(weights.owned_norms.data() + base,
                                                  static_cast<size_t>(hidden));
        layer.post_attention_norm = std::span<const float>(
            weights.owned_norms.data() + base + hidden, static_cast<size_t>(hidden));
        layer.pre_feedforward_norm = std::span<const float>(
            weights.owned_norms.data() + base + 2 * hidden, static_cast<size_t>(hidden));
        layer.post_feedforward_norm = std::span<const float>(
            weights.owned_norms.data() + base + 3 * hidden, static_cast<size_t>(hidden));
    }
    return weights;
}

} // namespace uka::glimmer
