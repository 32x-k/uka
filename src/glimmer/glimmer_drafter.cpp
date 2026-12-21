// Meta Muse Glimmer 1.5 30B official DFlash-2 drafter: loader + CPU reference.
//
// Everything here is a direct transcription of the reference implementation
// shipped with the handoff
// (`reference_code/gufo_extension/src/muse_glimmer/draft/hip/`): the plain
// (non-centered) RMSNorm, the two-tap per-channel dynamic convolution with its
// shared coefficient buffer, half-split NEOX RoPE, the per-head QK RMSNorm, the
// non-causal block attention whose last key is the block end, and the rank-256
// low-rank candidate selector. Numerics are kept in the same order and the same
// precision (FP32 accumulation, BF16 KV storage) so the device kernels can be
// compared against this oracle bit-for-bit on synthetic tensors.

#include "uka/glimmer_drafter.hpp"

#include "uka/glimmer_json.hpp"
#include "uka/glimmer_safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace uka::glimmer {
namespace {

constexpr float kHeadNormEps = 1e-6f; // DFlash-2 QK RMSNorm, independent of config

float bf16_to_f32(uint16_t bits) { return bf16_bits_to_f32(bits); }
uint16_t f32_to_bf16(float value) { return f32_to_bf16_bits(value); }

bool read_text_file(const std::filesystem::path& path, std::string& out, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open " + path.string();
        return false;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    if (size < 0) {
        error = "cannot size " + path.string();
        return false;
    }
    file.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (size > 0 && !file.read(out.data(), size)) {
        error = "cannot read " + path.string();
        return false;
    }
    return true;
}

bool read_range(const std::filesystem::path& path, uint64_t offset, size_t bytes, void* dst,
                std::string& error) {
    if (bytes == 0) return true;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open " + path.string();
        return false;
    }
    file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!file) {
        error = "cannot seek " + path.string();
        return false;
    }
    if (!file.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
        error = "short read from " + path.string();
        return false;
    }
    return true;
}

const JsonValue* member(const JsonValue& object, const char* key) {
    return object.is_object() ? object.find(key) : nullptr;
}

int64_t int_member(const JsonValue& object, const char* key, int64_t fallback) {
    const JsonValue* value = member(object, key);
    if (value == nullptr || !value->is_number() || !value->is_integer) return fallback;
    return value->integer;
}

double number_member(const JsonValue& object, const char* key, double fallback) {
    const JsonValue* value = member(object, key);
    if (value == nullptr || !value->is_number()) return fallback;
    return value->number;
}

// ---------------------------------------------------------------------------
// Elementwise building blocks
// ---------------------------------------------------------------------------

void rmsnorm_rows(std::span<const float> input, std::span<const float> weight, int64_t rows,
                  int64_t cols, float eps, std::span<float> output) {
    for (int64_t r = 0; r < rows; ++r) {
        const float* src = input.data() + r * cols;
        double sum = 0.0;
        for (int64_t i = 0; i < cols; ++i) {
            const double v = static_cast<double>(src[i]);
            sum += v * v;
        }
        const float mean = static_cast<float>(sum / static_cast<double>(cols));
        const float scale = 1.0f / std::sqrt(mean + eps);
        float* dst = output.data() + r * cols;
        for (int64_t i = 0; i < cols; ++i) {
            dst[i] = (src[i] * scale) * weight[i];
        }
    }
}

// Per-head RMSNorm over the last axis of [rows][heads][head_dim].
void head_rmsnorm(std::span<float> values, std::span<const float> weight, int64_t rows,
                  int64_t heads, int64_t head_dim) {
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t h = 0; h < heads; ++h) {
            float* head = values.data() + (r * heads + h) * head_dim;
            double sum = 0.0;
            for (int64_t i = 0; i < head_dim; ++i) {
                const double v = static_cast<double>(head[i]);
                sum += v * v;
            }
            const float mean = static_cast<float>(sum / static_cast<double>(head_dim));
            const float scale = 1.0f / std::sqrt(mean + kHeadNormEps);
            for (int64_t i = 0; i < head_dim; ++i) {
                head[i] = (head[i] * scale) * weight[i];
            }
        }
    }
}

void rope_neox_rows(std::span<float> values, int64_t rows, int64_t heads, int64_t head_dim,
                    int64_t start_position, int64_t theta) {
    const int64_t half = head_dim / 2;
    const double base = static_cast<double>(theta);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t position = start_position + r;
        for (int64_t h = 0; h < heads; ++h) {
            float* head = values.data() + (r * heads + h) * head_dim;
            for (int64_t i = 0; i < half; ++i) {
                // exponent = 2i / head_dim, exactly as the reference table.
                const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
                const double inv_freq = std::pow(base, -exponent);
                const double angle = static_cast<double>(position) * inv_freq;
                const float cos_value = static_cast<float>(std::cos(angle));
                const float sin_value = static_cast<float>(std::sin(angle));
                const float x0 = head[i];
                const float x1 = head[i + half];
                head[i] = x0 * cos_value - x1 * sin_value;
                head[i + half] = x0 * sin_value + x1 * cos_value;
            }
        }
    }
}

// The convolution is causal *inside the block*: row r reads rows r - t for
// t <= r (draft_ops.hip ConvKernel). The coefficient buffer is projected once
// on side 0 from the pre-projection input and reused on side 1.
void dynamic_conv(std::span<const float> input, std::span<const uint16_t> base_kernel,
                  std::span<const float> coefficients, int64_t rows, int64_t width,
                  int64_t conv_kernel, int64_t conv_group, int64_t side,
                  std::span<float> output) {
    const int64_t groups = width / conv_group;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t i = 0; i < width; ++i) {
            const int64_t group = i / conv_group;
            double acc = 0.0;
            for (int64_t t = 0; t < conv_kernel && t <= r; ++t) {
                const int64_t k = side * conv_kernel + t;
                const float base = bf16_to_f32(base_kernel[static_cast<size_t>(k * width + i)]);
                const float coeff =
                    coefficients[static_cast<size_t>((r * 2 * conv_kernel + k) * groups + group)];
                const float x = input[static_cast<size_t>((r - t) * width + i)];
                acc += static_cast<double>(base + coeff) * static_cast<double>(x);
            }
            output[static_cast<size_t>(r * width + i)] = static_cast<float>(acc);
        }
    }
}

// y = W * x for a dequantized fractional_q4 matrix (W4A16, FP32 accumulate).
void w4a16_matmul(const FractionalMatrix& matrix, std::span<const float> x, int64_t rows,
                  std::span<float> out) {
    const int64_t cols = matrix.cols;
    const int64_t groups = matrix.groups();
    std::vector<float> row(static_cast<size_t>(cols));
    for (int64_t n = 0; n < matrix.rows; ++n) {
        for (int64_t g = 0; g < groups; ++g) {
            const float s = matrix.scale(n, g);
            const float o = matrix.offset(n, g);
            const uint8_t* packed = matrix.packed.data() + (n * cols + g * 256) / 2;
            for (int64_t i = 0; i < 256; ++i) {
                const uint8_t byte = packed[i / 2];
                const uint8_t code = (i & 1) == 0 ? static_cast<uint8_t>(byte & 0x0f)
                                                  : static_cast<uint8_t>(byte >> 4);
                row[static_cast<size_t>(g * 256 + i)] = (static_cast<float>(code) + o) * s;
            }
        }
        for (int64_t r = 0; r < rows; ++r) {
            const float* src = x.data() + r * cols;
            double acc = 0.0;
            for (int64_t k = 0; k < cols; ++k) {
                acc += static_cast<double>(row[static_cast<size_t>(k)]) *
                       static_cast<double>(src[k]);
            }
            out[static_cast<size_t>(r * matrix.rows + n)] = static_cast<float>(acc);
        }
    }
}

void bf16_matmul(std::span<const uint16_t> weights, int64_t outputs, int64_t width,
                 std::span<const float> x, int64_t rows, std::span<float> out) {
    for (int64_t n = 0; n < outputs; ++n) {
        const uint16_t* w = weights.data() + n * width;
        for (int64_t r = 0; r < rows; ++r) {
            const float* src = x.data() + r * width;
            double acc = 0.0;
            for (int64_t k = 0; k < width; ++k) {
                acc += static_cast<double>(bf16_to_f32(w[k])) * static_cast<double>(src[k]);
            }
            out[static_cast<size_t>(r * outputs + n)] = static_cast<float>(acc);
        }
    }
}

void swiglu(std::span<const float> gate, std::span<const float> up, int64_t count,
            std::span<float> out) {
    for (int64_t i = 0; i < count; ++i) {
        const float g = gate[static_cast<size_t>(i)];
        const float u = up[static_cast<size_t>(i)];
        out[static_cast<size_t>(i)] = (g / (1.0f + std::exp(-g))) * u;
    }
}

// Non-causal block attention: row r (absolute position p) attends to every key
// in [max(0, p - window + 1), last_key]. The block's own keys live at
// [position, position + rows - 1]; the last key is the block end for every row.
void block_attention(std::span<const float> q, const DrafterLayerCache& cache, int64_t rows,
                     int64_t heads, int64_t kv_heads, int64_t head_dim, int64_t position,
                     int64_t last_key, int64_t window, std::span<float> out) {
    const int64_t group = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t p = position + r;
        const int64_t first = std::max<int64_t>(0, p - window + 1);
        const int64_t count = last_key - first + 1;
        scores.resize(static_cast<size_t>(count));
        for (int64_t h = 0; h < heads; ++h) {
            const float* qh = q.data() + (r * heads + h) * head_dim;
            const int64_t kvh = h / group;
            float max_score = -std::numeric_limits<float>::infinity();
            for (int64_t k = 0; k < count; ++k) {
                const int64_t key_position = first + k;
                const uint16_t* kh =
                    cache.k.data() + (key_position * kv_heads + kvh) * head_dim;
                double acc = 0.0;
                for (int64_t i = 0; i < head_dim; ++i) {
                    acc += static_cast<double>(qh[i]) * static_cast<double>(bf16_to_f32(kh[i]));
                }
                const float score = static_cast<float>(acc) * scale;
                scores[static_cast<size_t>(k)] = score;
                max_score = std::max(max_score, score);
            }
            double sum = 0.0;
            for (int64_t k = 0; k < count; ++k) {
                const float e = std::exp(scores[static_cast<size_t>(k)] - max_score);
                scores[static_cast<size_t>(k)] = e;
                sum += static_cast<double>(e);
            }
            const float inv_sum = static_cast<float>(1.0 / sum);
            float* oh = out.data() + (r * heads + h) * head_dim;
            for (int64_t i = 0; i < head_dim; ++i) oh[i] = 0.0f;
            for (int64_t k = 0; k < count; ++k) {
                const float w = scores[static_cast<size_t>(k)] * inv_sum;
                const uint16_t* vh = cache.v.data() +
                                     ((first + k) * kv_heads + kvh) * head_dim;
                for (int64_t i = 0; i < head_dim; ++i) {
                    oh[i] += w * bf16_to_f32(vh[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Weight validation helpers
// ---------------------------------------------------------------------------

bool check_matrix(const FractionalMatrix& matrix, int64_t rows, int64_t cols,
                  const std::string& name, std::string& error) {
    if (matrix.rows != rows || matrix.cols != cols || !matrix.valid()) {
        error = name + " is not a valid " + std::to_string(rows) + "x" + std::to_string(cols) +
                " fractional_q4 matrix";
        return false;
    }
    return true;
}

bool check_span(std::span<const uint16_t> span, size_t count, const std::string& name,
                std::string& error) {
    if (span.size() != count) {
        error = name + " has " + std::to_string(span.size()) + " elements, expected " +
                std::to_string(count);
        return false;
    }
    return true;
}

bool check_float_span(std::span<const float> span, size_t count, const std::string& name,
                      std::string& error) {
    if (span.size() != count) {
        error = name + " has " + std::to_string(span.size()) + " elements, expected " +
                std::to_string(count);
        return false;
    }
    return true;
}

bool check_conv(const DrafterConvWeights& conv, const DrafterConfig& config,
                const std::string& name, std::string& error) {
    if (!check_span(conv.base_kernel,
                    static_cast<size_t>(2 * config.conv_kernel * config.hidden),
                    name + ".base_kernel", error)) {
        return false;
    }
    if (!check_span(conv.kernel_projection,
                    static_cast<size_t>(config.dynamic_width() * config.hidden),
                    name + ".kernel_projection", error)) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Synthetic weights
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed == 0 ? 0x9e3779b97f4a7c15ull : seed) {}
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float uniform() {
        return static_cast<float>(static_cast<double>(next() >> 11) *
                                  (1.0 / 9007199254740992.0)) *
                   2.0f -
               1.0f;
    }
    float normal() {
        // Box-Muller; deterministic and good enough for weight fill.
        double u1 = (static_cast<double>(next() >> 11) + 1.0) / 9007199254740993.0;
        double u2 = static_cast<double>(next() >> 11) / 9007199254740992.0;
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

FractionalMatrix make_synthetic_matrix(GlimmerMatrixStorage& storage, int64_t rows, int64_t cols,
                                       float scale_hint, Rng& rng) {
    storage.rows = rows;
    storage.cols = cols;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    storage.packed.resize(static_cast<size_t>(rows * cols / 2));
    storage.scale_bits.resize(static_cast<size_t>(rows * groups));
    storage.offset_bits.resize(static_cast<size_t>(rows * groups));
    for (size_t i = 0; i < storage.packed.size(); ++i) {
        storage.packed[i] = static_cast<uint8_t>(rng.next() & 0xff);
    }
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < groups; ++g) {
            const float scale = scale_hint * (0.5f + 0.5f * std::fabs(rng.uniform()));
            storage.scale_bits[static_cast<size_t>(r * groups + g)] = f32_to_f16_bits(scale);
            storage.offset_bits[static_cast<size_t>(r * groups + g)] =
                f32_to_f16_bits(0.25f * rng.uniform());
        }
    }
    return storage.view();
}

} // namespace

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

bool DrafterConfig::validate(std::string& error) const {
    auto fail = [&](const std::string& message) {
        error = message;
        return false;
    };
    if (hidden <= 0 || intermediate <= 0 || layers <= 0 || vocab <= 0) {
        return fail("drafter config has a non-positive dimension");
    }
    if (q_heads <= 0 || kv_heads <= 0 || head_dim <= 0) {
        return fail("drafter config has a non-positive attention dimension");
    }
    if (q_heads % kv_heads != 0) return fail("q_heads must be a multiple of kv_heads");
    if (hidden % conv_group != 0) return fail("hidden must be a multiple of conv_group");
    if (conv_kernel <= 0) return fail("conv_kernel must be positive");
    if (block_size < 2) return fail("block_size must be at least 2");
    if (mask_token_id < 0 || mask_token_id >= vocab) {
        return fail("mask_token_id is outside the vocabulary");
    }
    if (sliding_window <= 0) return fail("sliding_window must be positive");
    if (selector_rank <= 0 || selector_top_k <= 0 || selector_top_k > selector_rank) {
        return fail("selector rank/top_k is inconsistent");
    }
    if (selector_top_k > vocab) return fail("selector_top_k exceeds the vocabulary");
    if (target_layer_ids.empty()) return fail("target_layer_ids is empty");
    for (size_t i = 0; i < target_layer_ids.size(); ++i) {
        if (target_layer_ids[i] < 0) return fail("target_layer_ids contains a negative id");
        if (i > 0 && target_layer_ids[i] <= target_layer_ids[i - 1]) {
            return fail("target_layer_ids must be strictly increasing (layer outputs)");
        }
    }
    // Every fractional_q4 *column* count must be a multiple of the 256-wide
    // group. kv_width is only ever a row count, so it is unconstrained.
    if (attn_width() % 256 != 0) return fail("q_heads * head_dim must be a multiple of 256");
    if (feature_width() % 256 != 0) {
        return fail("taps * hidden must be a multiple of 256 for the W4A16 fc");
    }
    if (hidden % 256 != 0) return fail("hidden must be a multiple of 256");
    if (intermediate % 256 != 0) return fail("intermediate must be a multiple of 256");
    if (!(rms_norm_eps > 0.0f)) return fail("rms_norm_eps must be positive");
    return true;
}

DrafterConfig canonical_drafter_config() { return DrafterConfig{}; }

DrafterConfig synthetic_drafter_config() {
    DrafterConfig config;
    config.hidden = 512;
    config.intermediate = 512;
    config.layers = 2;
    config.q_heads = 4;
    config.kv_heads = 2;
    config.head_dim = 64;
    config.vocab = 512;
    config.sliding_window = 8;
    config.rope_theta = 10000;
    config.block_size = 4;
    config.mask_token_id = 511;
    config.conv_kernel = 2;
    config.conv_group = 16;
    config.selector_rank = 32;
    config.selector_top_k = 4;
    config.target_layer_ids = {1, 2, 3, 4, 5};
    config.rms_norm_eps = 1e-5f;
    return config;
}

bool DrafterWeights::validate(std::string& error) const {
    if (!config.validate(error)) return false;
    const int64_t hidden = config.hidden;
    if (!check_matrix(fc, hidden, config.feature_width(), "fc", error)) return false;
    if (!check_float_span(hidden_norm, static_cast<size_t>(hidden), "hidden_norm", error)) {
        return false;
    }
    if (!check_float_span(output_norm, static_cast<size_t>(hidden), "norm", error)) return false;
    if (!check_span(selector_hidden,
                    static_cast<size_t>(config.selector_rank * hidden),
                    "candidate_selector.hidden_projection", error)) {
        return false;
    }
    if (!check_span(predecessor_codebook,
                    static_cast<size_t>(config.vocab * config.selector_rank),
                    "predecessor_codebook", error)) {
        return false;
    }
    if (!check_span(successor_codebook,
                    static_cast<size_t>(config.vocab * config.selector_rank),
                    "successor_codebook", error)) {
        return false;
    }
    if (static_cast<int64_t>(layers.size()) != config.layers) {
        error = "drafter has " + std::to_string(layers.size()) + " layers, expected " +
                std::to_string(config.layers);
        return false;
    }
    for (int64_t l = 0; l < config.layers; ++l) {
        const DrafterLayerWeights& layer = layers[static_cast<size_t>(l)];
        const std::string prefix = "layers." + std::to_string(l);
        if (!check_conv(layer.attention_conv, config, prefix + ".attention_conv", error) ||
            !check_conv(layer.mlp_conv, config, prefix + ".mlp_conv", error)) {
            return false;
        }
        if (!check_matrix(layer.q_proj, config.attn_width(), hidden, prefix + ".q_proj", error) ||
            !check_matrix(layer.k_proj, config.kv_width(), hidden, prefix + ".k_proj", error) ||
            !check_matrix(layer.v_proj, config.kv_width(), hidden, prefix + ".v_proj", error) ||
            !check_matrix(layer.o_proj, hidden, config.attn_width(), prefix + ".o_proj", error) ||
            !check_matrix(layer.gate_proj, config.intermediate, hidden, prefix + ".gate_proj",
                          error) ||
            !check_matrix(layer.up_proj, config.intermediate, hidden, prefix + ".up_proj", error) ||
            !check_matrix(layer.down_proj, hidden, config.intermediate, prefix + ".down_proj",
                          error)) {
            return false;
        }
        if (!check_float_span(layer.input_norm, static_cast<size_t>(hidden),
                              prefix + ".input_layernorm", error) ||
            !check_float_span(layer.post_attention_norm, static_cast<size_t>(hidden),
                              prefix + ".post_attention_layernorm", error) ||
            !check_float_span(layer.q_norm, static_cast<size_t>(config.head_dim),
                              prefix + ".self_attn.q_norm", error) ||
            !check_float_span(layer.k_norm, static_cast<size_t>(config.head_dim),
                              prefix + ".self_attn.k_norm", error)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Host KV cache
// ---------------------------------------------------------------------------

bool DrafterKvCache::init(const DrafterConfig& cfg, int64_t cap, std::string& error) {
    if (!cfg.validate(error)) return false;
    if (cap <= 0) {
        error = "drafter KV capacity must be positive";
        return false;
    }
    config = cfg;
    capacity = cap;
    length = 0;
    layers.assign(static_cast<size_t>(cfg.layers), DrafterLayerCache{});
    for (DrafterLayerCache& layer : layers) {
        layer.k.assign(static_cast<size_t>(cap * cfg.kv_width()), 0);
        layer.v.assign(static_cast<size_t>(cap * cfg.kv_width()), 0);
    }
    return true;
}

void DrafterKvCache::reset() {
    length = 0;
    for (DrafterLayerCache& layer : layers) {
        std::fill(layer.k.begin(), layer.k.end(), 0);
        std::fill(layer.v.begin(), layer.v.end(), 0);
    }
}

size_t DrafterKvCache::bytes() const {
    size_t total = 0;
    for (const DrafterLayerCache& layer : layers) {
        total += (layer.k.size() + layer.v.size()) * sizeof(uint16_t);
    }
    return total;
}

// ---------------------------------------------------------------------------
// Synthetic drafter
// ---------------------------------------------------------------------------

DrafterWeights make_synthetic_drafter_weights(const DrafterConfig& config, uint64_t seed) {
    Rng rng(seed);
    DrafterWeights weights;
    weights.config = config;
    const int64_t hidden = config.hidden;
    const int64_t layers = config.layers;
    const int64_t head_dim = config.head_dim;

    const size_t bf16_count =
        static_cast<size_t>(2 * config.conv_kernel * hidden) * 2 * layers +
        static_cast<size_t>(config.dynamic_width() * hidden) * 2 * layers +
        static_cast<size_t>(config.selector_rank * hidden) +
        static_cast<size_t>(2 * config.vocab * config.selector_rank);
    weights.owned_bf16.resize(bf16_count);
    size_t bf16_at = 0;
    auto take_bf16 = [&](size_t count) {
        std::span<const uint16_t> span(weights.owned_bf16.data() + bf16_at, count);
        bf16_at += count;
        return span;
    };
    auto fill_bf16 = [&](std::span<const uint16_t> span, float gain) {
        auto* dst = const_cast<uint16_t*>(span.data());
        for (size_t i = 0; i < span.size(); ++i) {
            dst[i] = f32_to_bf16(gain * rng.normal());
        }
    };

    weights.owned_norms.resize(
        static_cast<size_t>((layers * 4 + 2) * hidden + layers * 2 * head_dim));
    float* norm_at = weights.owned_norms.data();
    auto take_norm = [&](int64_t count, float mean) {
        std::span<const float> span(norm_at, static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) norm_at[i] = mean + 0.05f * rng.normal();
        norm_at += count;
        return span;
    };

    weights.hidden_norm = take_norm(hidden, 1.0f);
    weights.output_norm = take_norm(hidden, 1.0f);

    auto make_matrix = [&](int64_t rows, int64_t cols) {
        auto storage = std::make_unique<GlimmerMatrixStorage>();
        const FractionalMatrix view =
            make_synthetic_matrix(*storage, rows, cols, 0.02f, rng);
        weights.owned_matrices.push_back(std::move(storage));
        return view;
    };

    weights.fc = make_matrix(hidden, config.feature_width());
    weights.selector_hidden = take_bf16(static_cast<size_t>(config.selector_rank * hidden));
    fill_bf16(weights.selector_hidden, 0.05f);
    weights.predecessor_codebook =
        take_bf16(static_cast<size_t>(config.vocab * config.selector_rank));
    fill_bf16(weights.predecessor_codebook, 0.1f);
    weights.successor_codebook =
        take_bf16(static_cast<size_t>(config.vocab * config.selector_rank));
    fill_bf16(weights.successor_codebook, 0.1f);

    weights.layers.resize(static_cast<size_t>(layers));
    for (int64_t l = 0; l < layers; ++l) {
        DrafterLayerWeights& layer = weights.layers[static_cast<size_t>(l)];
        layer.attention_conv.base_kernel =
            take_bf16(static_cast<size_t>(2 * config.conv_kernel * hidden));
        fill_bf16(layer.attention_conv.base_kernel, 0.1f);
        layer.attention_conv.kernel_projection =
            take_bf16(static_cast<size_t>(config.dynamic_width() * hidden));
        fill_bf16(layer.attention_conv.kernel_projection, 0.02f);
        layer.mlp_conv.base_kernel =
            take_bf16(static_cast<size_t>(2 * config.conv_kernel * hidden));
        fill_bf16(layer.mlp_conv.base_kernel, 0.1f);
        layer.mlp_conv.kernel_projection =
            take_bf16(static_cast<size_t>(config.dynamic_width() * hidden));
        fill_bf16(layer.mlp_conv.kernel_projection, 0.02f);

        layer.q_proj = make_matrix(config.attn_width(), hidden);
        layer.k_proj = make_matrix(config.kv_width(), hidden);
        layer.v_proj = make_matrix(config.kv_width(), hidden);
        layer.o_proj = make_matrix(hidden, config.attn_width());
        layer.gate_proj = make_matrix(config.intermediate, hidden);
        layer.up_proj = make_matrix(config.intermediate, hidden);
        layer.down_proj = make_matrix(hidden, config.intermediate);
        layer.input_norm = take_norm(hidden, 1.0f);
        layer.post_attention_norm = take_norm(hidden, 1.0f);
        layer.q_norm = take_norm(head_dim, 1.0f);
        layer.k_norm = take_norm(head_dim, 1.0f);
    }
    return weights;
}

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------
namespace {

struct ExpectedTensor {
    std::string name;
    DType dtype;
    std::vector<int64_t> shape;
    bool scale_or_offset = false; // F16 canonical, BF16 tolerated
};

void push_triplet(std::vector<ExpectedTensor>& out, const std::string& base, int64_t rows,
                  int64_t cols) {
    const int64_t groups = cols / kFractionalQ4GroupSize;
    out.push_back({base + ".weight_packed", DType::kU8, {rows, cols / 2}, false});
    out.push_back({base + ".weight_scale", DType::kF16, {rows, groups}, true});
    out.push_back({base + ".weight_offset", DType::kF16, {rows, groups}, true});
}

std::vector<ExpectedTensor> expected_drafter_tensors(const DrafterConfig& config) {
    std::vector<ExpectedTensor> out;
    push_triplet(out, "fc", config.hidden, config.feature_width());
    out.push_back({"hidden_norm.weight", DType::kBF16, {config.hidden}, false});
    out.push_back({"norm.weight", DType::kBF16, {config.hidden}, false});
    out.push_back({"candidate_selector.hidden_projection.weight", DType::kBF16,
                   {config.selector_rank, config.hidden}, false});
    out.push_back({"candidate_selector.predecessor_codebook", DType::kBF16,
                   {config.vocab, config.selector_rank}, false});
    out.push_back({"candidate_selector.successor_codebook", DType::kBF16,
                   {config.vocab, config.selector_rank}, false});
    for (int64_t l = 0; l < config.layers; ++l) {
        const std::string prefix = "layers." + std::to_string(l) + ".";
        for (const char* conv : {"attention_conv", "mlp_conv"}) {
            const std::string base = prefix + conv + ".";
            out.push_back({base + "base_kernel", DType::kBF16,
                           {2, config.conv_kernel, config.hidden}, false});
            out.push_back({base + "kernel_projection.weight", DType::kBF16,
                           {config.dynamic_width(), config.hidden}, false});
        }
        out.push_back({prefix + "input_layernorm.weight", DType::kBF16, {config.hidden}, false});
        out.push_back(
            {prefix + "post_attention_layernorm.weight", DType::kBF16, {config.hidden}, false});
        out.push_back(
            {prefix + "self_attn.q_norm.weight", DType::kBF16, {config.head_dim}, false});
        out.push_back(
            {prefix + "self_attn.k_norm.weight", DType::kBF16, {config.head_dim}, false});
        const std::string attn = prefix + "self_attn.";
        push_triplet(out, attn + "q_proj", config.attn_width(), config.hidden);
        push_triplet(out, attn + "k_proj", config.kv_width(), config.hidden);
        push_triplet(out, attn + "v_proj", config.kv_width(), config.hidden);
        push_triplet(out, attn + "o_proj", config.hidden, config.attn_width());
        const std::string mlp = prefix + "mlp.";
        push_triplet(out, mlp + "gate_proj", config.intermediate, config.hidden);
        push_triplet(out, mlp + "up_proj", config.intermediate, config.hidden);
        push_triplet(out, mlp + "down_proj", config.hidden, config.intermediate);
    }
    return out;
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) text += ",";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

bool check_expected(const std::unordered_map<std::string, const TensorHeader*>& tensors,
                    const DrafterConfig& config, DrafterLoadStats& stats, std::string& error) {
    const std::vector<ExpectedTensor> expected = expected_drafter_tensors(config);
    if (tensors.size() != expected.size()) {
        error = "drafter has " + std::to_string(tensors.size()) + " tensors, expected " +
                std::to_string(expected.size());
        return false;
    }
    for (const ExpectedTensor& want : expected) {
        const auto it = tensors.find(want.name);
        if (it == tensors.end()) {
            error = "missing drafter tensor '" + want.name + "'";
            return false;
        }
        const TensorHeader& got = *it->second;
        const bool dtype_ok =
            got.dtype == want.dtype || (want.scale_or_offset && got.dtype == DType::kBF16);
        if (!dtype_ok) {
            error = want.name + " has dtype " + dtype_name(got.dtype) + ", expected " +
                    dtype_name(want.dtype);
            return false;
        }
        if (got.shape != want.shape) {
            error = want.name + " has shape " + shape_text(got.shape) + ", expected " +
                    shape_text(want.shape);
            return false;
        }
        const int64_t elements = got.element_count();
        if (elements < 0 || got.byte_size() != static_cast<uint64_t>(elements) * dtype_bytes(got.dtype)) {
            error = want.name + " has an inconsistent byte size";
            return false;
        }
        if (want.dtype == DType::kU8) {
            ++stats.fractional_q4;
        } else if (got.dtype == DType::kBF16) {
            ++stats.bf16;
        } else {
            ++stats.f16;
        }
        stats.payload_bytes += got.byte_size();
    }
    stats.tensors = static_cast<int64_t>(expected.size());
    return true;
}

struct ShardRef {
    std::filesystem::path path;
    ShardHeader header;
    uint64_t payload_offset = 0;
};

} // namespace

bool validate_drafter_header(std::span<const uint8_t> json, const DrafterConfig& config,
                             DrafterLoadStats& stats, std::string& error) {
    if (!config.validate(error)) return false;
    ShardHeader header;
    const std::string_view text(reinterpret_cast<const char*>(json.data()), json.size());
    if (!parse_shard_header_json(text, header, error)) return false;
    std::unordered_map<std::string, const TensorHeader*> tensors;
    for (const TensorHeader& tensor : header.tensors) {
        if (!tensors.emplace(tensor.name, &tensor).second) {
            error = "duplicate drafter tensor '" + tensor.name + "'";
            return false;
        }
    }
    stats = DrafterLoadStats{};
    return check_expected(tensors, config, stats, error);
}

bool load_drafter_config(const std::filesystem::path& dir, DrafterConfig& config,
                         std::string& error) {
    const std::filesystem::path path = dir / "config.json";
    std::string text;
    if (!read_text_file(path, text, error)) return false;
    JsonValue root;
    if (!parse_json(text, root, error)) {
        error = path.string() + ": " + error;
        return false;
    }
    if (!root.is_object()) {
        error = path.string() + ": config is not a JSON object";
        return false;
    }
    if (const JsonValue* architectures = member(root, "architectures");
        architectures != nullptr && architectures->is_array()) {
        bool found = false;
        for (const JsonValue& entry : architectures->array) {
            if (entry.is_string() && entry.string == "DFlash2DraftModel") found = true;
        }
        if (!found) {
            error = path.string() + ": architectures does not name DFlash2DraftModel";
            return false;
        }
    }
    if (const JsonValue* causal = member(root, "is_causal");
        causal != nullptr && causal->is_bool() && causal->boolean) {
        error = path.string() + ": is_causal must be false for the block drafter";
        return false;
    }

    config.hidden = int_member(root, "hidden_size", config.hidden);
    config.intermediate = int_member(root, "intermediate_size", config.intermediate);
    config.layers = int_member(root, "num_hidden_layers", config.layers);
    config.q_heads = int_member(root, "num_attention_heads", config.q_heads);
    config.kv_heads = int_member(root, "num_key_value_heads", config.kv_heads);
    config.head_dim = int_member(root, "head_dim", config.head_dim);
    config.vocab = int_member(root, "vocab_size", config.vocab);
    config.sliding_window = int_member(root, "sliding_window", config.sliding_window);
    config.rms_norm_eps =
        static_cast<float>(number_member(root, "rms_norm_eps", config.rms_norm_eps));
    double theta = number_member(root, "rope_theta", static_cast<double>(config.rope_theta));
    if (const JsonValue* rope = member(root, "rope_parameters");
        rope != nullptr && rope->is_object()) {
        theta = number_member(*rope, "rope_theta", theta);
    }
    config.rope_theta = static_cast<int64_t>(theta);

    const JsonValue* dflash = member(root, "dflash_config");
    if (dflash == nullptr || !dflash->is_object()) {
        error = path.string() + ": missing dflash_config";
        return false;
    }
    config.block_size = int_member(*dflash, "block_size", config.block_size);
    config.mask_token_id = int_member(*dflash, "mask_token_id", config.mask_token_id);
    config.conv_kernel = int_member(*dflash, "conv_kernel_size", config.conv_kernel);
    config.conv_group = int_member(*dflash, "conv_group_size", config.conv_group);
    config.selector_rank = int_member(*dflash, "selector_rank", config.selector_rank);
    config.selector_top_k = int_member(*dflash, "selector_top_k", config.selector_top_k);
    if (const JsonValue* ids = member(*dflash, "target_layer_ids");
        ids != nullptr && ids->is_array()) {
        std::vector<int64_t> parsed;
        parsed.reserve(ids->array.size());
        for (const JsonValue& entry : ids->array) {
            if (!entry.is_number() || !entry.is_integer) {
                error = path.string() + ": target_layer_ids has a non-integer entry";
                return false;
            }
            parsed.push_back(entry.integer);
        }
        if (parsed.size() != 5) {
            error = path.string() + ": target_layer_ids must have exactly five entries";
            return false;
        }
        config.target_layer_ids = std::move(parsed);
    }
    if (const JsonValue* quantization = member(root, "quantization_config");
        quantization != nullptr && quantization->is_object()) {
        const int64_t bits = int_member(*quantization, "bits", 4);
        const int64_t group = int_member(*quantization, "group_size", kFractionalQ4GroupSize);
        if (bits != 4 || group != kFractionalQ4GroupSize) {
            error = path.string() + ": quantization_config is not fractional_q4 gs256";
            return false;
        }
    }
    if (!config.validate(error)) {
        error = path.string() + ": " + error;
        return false;
    }
    return true;
}

bool load_drafter_weights(const std::filesystem::path& dir, const DrafterConfig& config,
                          DrafterWeights& weights, std::string& error,
                          DrafterLoadStats* stats) {
    if (!config.validate(error)) return false;

    std::vector<std::string> shard_files;
    const std::filesystem::path index_path = dir / "model.safetensors.index.json";
    if (std::filesystem::exists(index_path)) {
        std::string text;
        if (!read_text_file(index_path, text, error)) return false;
        TensorIndex index;
        if (!parse_index_json(text, index, error)) {
            error = index_path.string() + ": " + error;
            return false;
        }
        for (const auto& entry : index.weight_map) {
            if (std::find(shard_files.begin(), shard_files.end(), entry.second) ==
                shard_files.end()) {
                shard_files.push_back(entry.second);
            }
        }
        std::sort(shard_files.begin(), shard_files.end());
    } else {
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".safetensors") continue;
            shard_files.push_back(entry.path().filename().string());
        }
        std::sort(shard_files.begin(), shard_files.end());
    }
    if (shard_files.empty()) {
        error = "no .safetensors shards in " + dir.string();
        return false;
    }

    std::vector<ShardRef> shards;
    std::unordered_map<std::string, const TensorHeader*> tensors;
    std::unordered_map<std::string, size_t> shard_of;
    DrafterLoadStats local_stats;
    for (const std::string& name : shard_files) {
        ShardRef shard;
        shard.path = dir / name;
        if (!read_safetensors_header(shard.path, shard.header, error)) return false;
        shard.payload_offset = 8 + shard.header.header_size;
        const size_t shard_index = shards.size();
        for (const TensorHeader& tensor : shard.header.tensors) {
            if (!tensors.emplace(tensor.name, &tensor).second) {
                error = "duplicate drafter tensor '" + tensor.name + "'";
                return false;
            }
            shard_of.emplace(tensor.name, shard_index);
        }
        shards.push_back(std::move(shard));
    }
    if (!check_expected(tensors, config, local_stats, error)) return false;

    // Pre-size the owners so no span handed out below is ever invalidated.
    const int64_t bf16_elements =
        config.selector_rank * config.hidden + 2 * config.vocab * config.selector_rank +
        config.layers * (4 * config.conv_kernel * config.hidden +
                         2 * config.dynamic_width() * config.hidden + 2 * config.head_dim);
    const int64_t norm_elements =
        2 * config.hidden + config.layers * (2 * config.hidden + 2 * config.head_dim);

    weights = DrafterWeights{};
    weights.config = config;
    weights.owned_bf16.resize(static_cast<size_t>(bf16_elements));
    weights.owned_norms.resize(static_cast<size_t>(norm_elements));
    size_t bf16_at = 0;
    size_t norm_at = 0;

    auto read_bits = [&](const std::string& name, int64_t count) {
        const TensorHeader& header = *tensors.at(name);
        const size_t shard_index = shard_of.at(name);
        std::span<const uint16_t> span(weights.owned_bf16.data() + bf16_at,
                                       static_cast<size_t>(count));
        auto* dst = const_cast<uint16_t*>(span.data());
        if (!read_range(shards[shard_index].path,
                        shards[shard_index].payload_offset + header.begin,
                        static_cast<size_t>(count) * sizeof(uint16_t), dst, error)) {
            return std::span<const uint16_t>{};
        }
        bf16_at += static_cast<size_t>(count);
        if (header.dtype == DType::kF16) {
            // Tolerated container variant: normalise to BF16 so the device and
            // the CPU reference read one format.
            for (int64_t i = 0; i < count; ++i) {
                dst[i] = f32_to_bf16(f16_bits_to_f32(dst[i]));
            }
        }
        return span;
    };

    auto read_norm = [&](const std::string& name, int64_t count) {
        const TensorHeader& header = *tensors.at(name);
        const size_t shard_index = shard_of.at(name);
        std::vector<uint16_t> bits(static_cast<size_t>(count));
        if (!read_range(shards[shard_index].path,
                        shards[shard_index].payload_offset + header.begin,
                        bits.size() * sizeof(uint16_t), bits.data(), error)) {
            return std::span<const float>{};
        }
        float* dst = weights.owned_norms.data() + norm_at;
        for (int64_t i = 0; i < count; ++i) {
            dst[i] = header.dtype == DType::kBF16 ? bf16_bits_to_f32(bits[static_cast<size_t>(i)])
                                                  : f16_bits_to_f32(bits[static_cast<size_t>(i)]);
        }
        norm_at += static_cast<size_t>(count);
        return std::span<const float>(dst, static_cast<size_t>(count));
    };

    auto read_matrix = [&](const std::string& base, int64_t rows, int64_t cols,
                           FractionalMatrix& out) -> bool {
        auto has = [&](const char* suffix) { return tensors.count(base + suffix) != 0; };
        if (!has(".weight_packed") || !has(".weight_scale") || !has(".weight_offset")) {
            error = "missing canonical triplet '" + base + ".*'";
            return false;
        }
        auto storage = std::make_unique<GlimmerMatrixStorage>();
        storage->rows = rows;
        storage->cols = cols;
        const int64_t groups = cols / kFractionalQ4GroupSize;
        storage->packed.resize(static_cast<size_t>(rows * cols / 2));
        storage->scale_bits.resize(static_cast<size_t>(rows * groups));
        storage->offset_bits.resize(static_cast<size_t>(rows * groups));

        const std::string packed_key = base + ".weight_packed";
        const std::string scale_key = base + ".weight_scale";
        const std::string offset_key = base + ".weight_offset";
        const TensorHeader& packed = *tensors.at(packed_key);
        if (!read_range(shards[shard_of.at(packed_key)].path,
                        shards[shard_of.at(packed_key)].payload_offset + packed.begin,
                        storage->packed.size(), storage->packed.data(), error)) {
            return false;
        }
        for (int which = 0; which < 2; ++which) {
            const std::string& key = which == 0 ? scale_key : offset_key;
            const TensorHeader& header = *tensors.at(key);
            std::vector<uint16_t>& dst = which == 0 ? storage->scale_bits : storage->offset_bits;
            if (!read_range(shards[shard_of.at(key)].path,
                            shards[shard_of.at(key)].payload_offset + header.begin,
                            dst.size() * sizeof(uint16_t), dst.data(), error)) {
                return false;
            }
            if (header.dtype == DType::kBF16) {
                for (uint16_t& bits : dst) bits = f32_to_f16_bits(bf16_bits_to_f32(bits));
            }
        }
        out = storage->view();
        weights.owned_matrices.push_back(std::move(storage));
        return true;
    };

    weights.hidden_norm = read_norm("hidden_norm.weight", config.hidden);
    weights.output_norm = read_norm("norm.weight", config.hidden);
    if (weights.hidden_norm.empty() || weights.output_norm.empty()) return false;
    weights.selector_hidden =
        read_bits("candidate_selector.hidden_projection.weight",
                  config.selector_rank * config.hidden);
    weights.predecessor_codebook = read_bits(
        "candidate_selector.predecessor_codebook", config.vocab * config.selector_rank);
    weights.successor_codebook = read_bits("candidate_selector.successor_codebook",
                                           config.vocab * config.selector_rank);
    if (weights.selector_hidden.empty() || weights.predecessor_codebook.empty() ||
        weights.successor_codebook.empty()) {
        return false;
    }
    if (!read_matrix("fc", config.hidden, config.feature_width(), weights.fc)) return false;

    weights.layers.resize(static_cast<size_t>(config.layers));
    for (int64_t l = 0; l < config.layers; ++l) {
        DrafterLayerWeights& layer = weights.layers[static_cast<size_t>(l)];
        const std::string prefix = "layers." + std::to_string(l) + ".";
        for (int conv = 0; conv < 2; ++conv) {
            DrafterConvWeights& target =
                conv == 0 ? layer.attention_conv : layer.mlp_conv;
            const std::string base = prefix + (conv == 0 ? "attention_conv." : "mlp_conv.");
            target.base_kernel = read_bits(base + "base_kernel",
                                           2 * config.conv_kernel * config.hidden);
            target.kernel_projection = read_bits(base + "kernel_projection.weight",
                                                 config.dynamic_width() * config.hidden);
            if (target.base_kernel.empty() || target.kernel_projection.empty()) return false;
        }
        layer.input_norm = read_norm(prefix + "input_layernorm.weight", config.hidden);
        layer.post_attention_norm =
            read_norm(prefix + "post_attention_layernorm.weight", config.hidden);
        layer.q_norm = read_norm(prefix + "self_attn.q_norm.weight", config.head_dim);
        layer.k_norm = read_norm(prefix + "self_attn.k_norm.weight", config.head_dim);
        if (layer.input_norm.empty() || layer.post_attention_norm.empty() ||
            layer.q_norm.empty() || layer.k_norm.empty()) {
            return false;
        }
        const std::string attn = prefix + "self_attn.";
        if (!read_matrix(attn + "q_proj", config.attn_width(), config.hidden, layer.q_proj) ||
            !read_matrix(attn + "k_proj", config.kv_width(), config.hidden, layer.k_proj) ||
            !read_matrix(attn + "v_proj", config.kv_width(), config.hidden, layer.v_proj) ||
            !read_matrix(attn + "o_proj", config.hidden, config.attn_width(), layer.o_proj)) {
            return false;
        }
        const std::string mlp = prefix + "mlp.";
        if (!read_matrix(mlp + "gate_proj", config.intermediate, config.hidden,
                         layer.gate_proj) ||
            !read_matrix(mlp + "up_proj", config.intermediate, config.hidden,
                         layer.up_proj) ||
            !read_matrix(mlp + "down_proj", config.hidden, config.intermediate,
                         layer.down_proj)) {
            return false;
        }
    }
    if (stats != nullptr) *stats = local_stats;
    if (!weights.validate(error)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// CPU reference: public wrappers and the two passes
// ---------------------------------------------------------------------------
namespace {

void dequantize_matrix_row(const FractionalMatrix& matrix, int64_t row, float* out) {
    const int64_t cols = matrix.cols;
    const int64_t groups = matrix.groups();
    for (int64_t g = 0; g < groups; ++g) {
        const float s = matrix.scale(row, g);
        const float o = matrix.offset(row, g);
        const uint8_t* packed = matrix.packed.data() + (row * cols + g * 256) / 2;
        for (int64_t i = 0; i < 256; ++i) {
            const uint8_t byte = packed[i / 2];
            const uint8_t code = (i & 1) == 0 ? static_cast<uint8_t>(byte & 0x0f)
                                              : static_cast<uint8_t>(byte >> 4);
            out[g * 256 + i] = (static_cast<float>(code) + o) * s;
        }
    }
}

} // namespace

void drafter_rmsnorm(std::span<const float> input, std::span<const float> weight, int64_t rows,
                     int64_t cols, float eps, std::span<float> output) {
    rmsnorm_rows(input, weight, rows, cols, eps, output);
}

void drafter_rope_neox(std::span<float> values, int64_t rows, int64_t heads, int64_t head_dim,
                       int64_t start_position, int64_t theta) {
    rope_neox_rows(values, rows, heads, head_dim, start_position, theta);
}

void drafter_dynamic_conv(std::span<const float> input, std::span<const uint16_t> base_kernel,
                          std::span<const float> coefficients, int64_t rows, int64_t width,
                          int64_t conv_kernel, int64_t conv_group, int64_t side,
                          std::span<float> output) {
    dynamic_conv(input, base_kernel, coefficients, rows, width, conv_kernel, conv_group, side,
                 output);
}

void drafter_w4a16_matmul(const FractionalMatrix& matrix, std::span<const float> x, int64_t rows,
                          std::span<float> out) {
    w4a16_matmul(matrix, x, rows, out);
}

void drafter_bf16_matmul(std::span<const uint16_t> weights, int64_t outputs, int64_t width,
                         std::span<const float> x, int64_t rows, std::span<float> out) {
    bf16_matmul(weights, outputs, width, x, rows, out);
}

void drafter_select(std::span<const float> logits, int64_t rows, int64_t vocab,
                    std::span<const float> gate, int64_t rank,
                    std::span<const uint16_t> predecessor,
                    std::span<const uint16_t> successor, int32_t anchor, int64_t top_k,
                    std::span<int32_t> result) {
    // One sequential pass keeps the `top_k` best ids under (score desc, id asc);
    // that is exactly the prefix std::partial_sort would produce, without the
    // permutation array and its random accesses over a 200k-entry vocabulary.
    std::vector<int32_t> ids(static_cast<size_t>(top_k));
    std::vector<float> kept(static_cast<size_t>(top_k));
    std::vector<float> scores(static_cast<size_t>(top_k));
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = logits.data() + r * vocab;
        int64_t held = 0;
        for (int64_t i = 0; i < vocab; ++i) {
            const float score = row[i];
            if (held == top_k && !(score > kept[static_cast<size_t>(held - 1)])) continue;
            int64_t slot = held < top_k ? held : top_k - 1;
            while (slot > 0 && score > kept[static_cast<size_t>(slot - 1)]) {
                kept[static_cast<size_t>(slot)] = kept[static_cast<size_t>(slot - 1)];
                ids[static_cast<size_t>(slot)] = ids[static_cast<size_t>(slot - 1)];
                --slot;
            }
            kept[static_cast<size_t>(slot)] = score;
            ids[static_cast<size_t>(slot)] = static_cast<int32_t>(i);
            if (held < top_k) ++held;
        }
        bool valid = true;
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t id = ids[static_cast<size_t>(j)];
            double transition = 0.0;
            for (int64_t q = 0; q < rank; ++q) {
                transition += static_cast<double>(bf16_to_f32(
                                  predecessor[static_cast<size_t>(anchor) * rank + q])) *
                              static_cast<double>(gate[static_cast<size_t>(r * rank + q)]) *
                              static_cast<double>(bf16_to_f32(
                                  successor[static_cast<size_t>(id) * rank + q]));
            }
            const float score = row[id] + static_cast<float>(transition);
            scores[static_cast<size_t>(j)] = score;
            if (!std::isfinite(score)) valid = false;
        }
        float best_score = 0.0f;
        int32_t best_id = std::numeric_limits<int32_t>::max();
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t id = ids[static_cast<size_t>(j)];
            const float score = scores[static_cast<size_t>(j)];
            if (best_id == std::numeric_limits<int32_t>::max() || score > best_score ||
                (score == best_score && id < best_id)) {
                best_score = score;
                best_id = id;
            }
        }
        result[static_cast<size_t>(r)] = valid ? best_id : -1;
        anchor = valid ? best_id : anchor;
    }
}

void drafter_truncate_cpu(DrafterKvCache& cache, int64_t length) {
    if (length < 0 || length > cache.length) return;
    const int64_t width = cache.config.kv_width();
    for (DrafterLayerCache& layer : cache.layers) {
        const size_t begin = static_cast<size_t>(length * width);
        const size_t end = static_cast<size_t>(cache.length * width);
        std::fill(layer.k.begin() + static_cast<std::ptrdiff_t>(begin),
                  layer.k.begin() + static_cast<std::ptrdiff_t>(end), uint16_t{0});
        std::fill(layer.v.begin() + static_cast<std::ptrdiff_t>(begin),
                  layer.v.begin() + static_cast<std::ptrdiff_t>(end), uint16_t{0});
    }
    cache.length = length;
}

bool drafter_append_context_cpu(const DrafterWeights& weights, DrafterKvCache& cache,
                                std::span<const float> tap_rows, int64_t first_position,
                                std::string& error) {
    const DrafterConfig& c = weights.config;
    const int64_t feature = c.feature_width();
    if (tap_rows.size() % static_cast<size_t>(feature) != 0) {
        error = "drafter tap rows are not a multiple of taps * hidden";
        return false;
    }
    const int64_t rows = static_cast<int64_t>(tap_rows.size()) / feature;
    if (first_position != cache.length) {
        error = "drafter append: first_position " + std::to_string(first_position) +
                " is not the context length " + std::to_string(cache.length);
        return false;
    }
    if (cache.length + rows > cache.capacity) {
        error = "drafter append exceeds the KV capacity";
        return false;
    }
    if (rows == 0) return true;

    std::vector<float> fused(static_cast<size_t>(rows * c.hidden));
    drafter_w4a16_matmul(weights.fc, tap_rows, rows, fused);
    std::vector<float> normed(static_cast<size_t>(rows * c.hidden));
    rmsnorm_rows(fused, weights.hidden_norm, rows, c.hidden, c.rms_norm_eps, normed);

    std::vector<float> k(static_cast<size_t>(rows * c.kv_width()));
    std::vector<float> v(static_cast<size_t>(rows * c.kv_width()));
    for (int64_t l = 0; l < c.layers; ++l) {
        const DrafterLayerWeights& layer = weights.layers[static_cast<size_t>(l)];
        w4a16_matmul(layer.k_proj, normed, rows, k);
        w4a16_matmul(layer.v_proj, normed, rows, v);
        head_rmsnorm(k, layer.k_norm, rows, c.kv_heads, c.head_dim);
        rope_neox_rows(k, rows, c.kv_heads, c.head_dim, first_position, c.rope_theta);
        DrafterLayerCache& slot = cache.layers[static_cast<size_t>(l)];
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t position = first_position + r;
            uint16_t* kd = slot.k.data() + position * c.kv_width();
            uint16_t* vd = slot.v.data() + position * c.kv_width();
            for (int64_t i = 0; i < c.kv_width(); ++i) {
                kd[i] = f32_to_bf16(k[static_cast<size_t>(r * c.kv_width() + i)]);
                vd[i] = f32_to_bf16(v[static_cast<size_t>(r * c.kv_width() + i)]);
            }
        }
    }
    cache.length += rows;
    return true;
}

bool drafter_propose_cpu(const DrafterWeights& weights, DrafterKvCache& cache,
                         const GlimmerWeights& target, int32_t anchor, int64_t n,
                         std::span<int32_t> proposals, std::span<float> hidden_out,
                         std::string& error) {
    const DrafterConfig& c = weights.config;
    if (n <= 0 || n + 1 > c.block_size) {
        error = "drafter propose: n must be in [1, block_size - 1]";
        return false;
    }
    if (proposals.size() < static_cast<size_t>(n)) {
        error = "drafter propose: proposal buffer is too small";
        return false;
    }
    const int64_t position = cache.length;
    if (position + n + 1 > cache.capacity) {
        error = "drafter propose exceeds the KV capacity";
        return false;
    }
    if (anchor < 0 || anchor >= target.config.vocab || target.config.hidden != c.hidden) {
        error = "drafter propose: anchor or target hidden width is inconsistent";
        return false;
    }
    if (target.embed_tokens.rows != target.config.vocab ||
        target.lm_head.rows != target.config.vocab || target.lm_head.cols != c.hidden) {
        error = "drafter propose: the target embedding/head shape is inconsistent";
        return false;
    }

    const int64_t rows = n + 1;
    const int64_t hidden = c.hidden;
    const int64_t dynamic = c.dynamic_width();

    // [4] residual = the target's raw embedding rows, [anchor, mask * n].
    std::vector<float> fused(static_cast<size_t>(rows * hidden));
    {
        std::vector<float> row(static_cast<size_t>(hidden));
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t token = r == 0 ? anchor : static_cast<int32_t>(c.mask_token_id);
            dequantize_matrix_row(target.embed_tokens, token, row.data());
            std::copy(row.begin(), row.end(), fused.begin() + r * hidden);
        }
    }

    std::vector<float> normed(static_cast<size_t>(rows * hidden));
    std::vector<float> coeff(static_cast<size_t>(rows * dynamic));
    std::vector<float> conv(static_cast<size_t>(rows * hidden));
    std::vector<float> q(static_cast<size_t>(rows * c.attn_width()));
    std::vector<float> k(static_cast<size_t>(rows * c.kv_width()));
    std::vector<float> v(static_cast<size_t>(rows * c.kv_width()));
    std::vector<float> attention(static_cast<size_t>(rows * c.attn_width()));
    std::vector<float> branch(static_cast<size_t>(rows * hidden));
    std::vector<float> gate(static_cast<size_t>(rows * c.intermediate));
    std::vector<float> up(static_cast<size_t>(rows * c.intermediate));
    std::vector<float> act(static_cast<size_t>(rows * c.intermediate));

    const int64_t last_key = position + n;
    for (int64_t l = 0; l < c.layers; ++l) {
        const DrafterLayerWeights& layer = weights.layers[static_cast<size_t>(l)];
        // attention sublayer
        rmsnorm_rows(fused, layer.input_norm, rows, hidden, c.rms_norm_eps, normed);
        bf16_matmul(layer.attention_conv.kernel_projection, dynamic, hidden, normed, rows,
                    coeff);
        dynamic_conv(normed, layer.attention_conv.base_kernel, coeff, rows, hidden,
                     c.conv_kernel, c.conv_group, 0, conv);
        w4a16_matmul(layer.q_proj, conv, rows, q);
        w4a16_matmul(layer.k_proj, conv, rows, k);
        w4a16_matmul(layer.v_proj, conv, rows, v);
        head_rmsnorm(q, layer.q_norm, rows, c.q_heads, c.head_dim);
        head_rmsnorm(k, layer.k_norm, rows, c.kv_heads, c.head_dim);
        rope_neox_rows(q, rows, c.q_heads, c.head_dim, position, c.rope_theta);
        rope_neox_rows(k, rows, c.kv_heads, c.head_dim, position, c.rope_theta);
        // The block's K/V go past the context and are dropped after the draft.
        DrafterLayerCache& slot = cache.layers[static_cast<size_t>(l)];
        for (int64_t r = 0; r < rows; ++r) {
            uint16_t* kd = slot.k.data() + (position + r) * c.kv_width();
            uint16_t* vd = slot.v.data() + (position + r) * c.kv_width();
            for (int64_t i = 0; i < c.kv_width(); ++i) {
                kd[i] = f32_to_bf16(k[static_cast<size_t>(r * c.kv_width() + i)]);
                vd[i] = f32_to_bf16(v[static_cast<size_t>(r * c.kv_width() + i)]);
            }
        }
        block_attention(q, slot, rows, c.q_heads, c.kv_heads, c.head_dim, position, last_key,
                        c.sliding_window, attention);
        w4a16_matmul(layer.o_proj, attention, rows, branch);
        dynamic_conv(branch, layer.attention_conv.base_kernel, coeff, rows, hidden,
                     c.conv_kernel, c.conv_group, 1, conv);
        for (int64_t i = 0; i < rows * hidden; ++i) fused[i] += conv[i];
        // MLP sublayer
        rmsnorm_rows(fused, layer.post_attention_norm, rows, hidden, c.rms_norm_eps, normed);
        bf16_matmul(layer.mlp_conv.kernel_projection, dynamic, hidden, normed, rows, coeff);
        dynamic_conv(normed, layer.mlp_conv.base_kernel, coeff, rows, hidden, c.conv_kernel,
                     c.conv_group, 0, conv);
        w4a16_matmul(layer.gate_proj, conv, rows, gate);
        w4a16_matmul(layer.up_proj, conv, rows, up);
        swiglu(gate, up, rows * c.intermediate, act);
        w4a16_matmul(layer.down_proj, act, rows, branch);
        dynamic_conv(branch, layer.mlp_conv.base_kernel, coeff, rows, hidden, c.conv_kernel,
                     c.conv_group, 1, conv);
        for (int64_t i = 0; i < rows * hidden; ++i) fused[i] += conv[i];
    }

    // [7] output_norm over rows 1..n; the anchor row is not read.
    std::vector<float> out_hidden(static_cast<size_t>(n * hidden));
    rmsnorm_rows(std::span<const float>(fused.data() + hidden, static_cast<size_t>(n * hidden)),
                 weights.output_norm, n, hidden, c.rms_norm_eps, out_hidden);
    if (!hidden_out.empty()) {
        if (hidden_out.size() < out_hidden.size()) {
            error = "drafter propose: hidden buffer is too small";
            return false;
        }
        std::copy(out_hidden.begin(), out_hidden.end(), hidden_out.begin());
    }

    std::vector<float> logits(static_cast<size_t>(n * c.vocab));
    w4a16_matmul(target.lm_head, out_hidden, n, logits);
    std::vector<float> selector_gate(static_cast<size_t>(n * c.selector_rank));
    bf16_matmul(weights.selector_hidden, c.selector_rank, hidden, out_hidden, n,
                selector_gate);
    drafter_select(logits, n, c.vocab, selector_gate, c.selector_rank,
                   weights.predecessor_codebook, weights.successor_codebook, anchor,
                   c.selector_top_k, proposals);
    return true;
}

} // namespace uka::glimmer
