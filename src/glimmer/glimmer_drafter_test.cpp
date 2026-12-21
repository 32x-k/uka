// CPU reference tests for the official DFlash-2 drafter (P4).
//
// Covers the canonical config (including the HF output-layer tap convention),
// the strict SafeTensors header validation against the captured official header
// (when the handoff directory is available), the loader round-trip with a
// synthetic mini checkpoint written in the canonical layout, the elementwise
// building blocks against their formulas, and the two passes (context append and
// block propose) on a synthetic mini target.

#include "uka/glimmer_drafter.hpp"
#include "uka/glimmer_json.hpp"
#include "uka/glimmer_safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
void test_canonical_config() {
    const DrafterConfig c = canonical_drafter_config();
    std::string error;
    check(c.validate(error), "canonical drafter config validates: " + error);
    check(c.hidden == 6656, "canonical hidden 6656");
    check(c.intermediate == 19968, "canonical FFN 19968");
    check(c.layers == 5, "canonical five layers");
    check(c.q_heads == 32 && c.kv_heads == 8, "canonical 32 Q / 8 KV heads");
    check(c.head_dim == 128, "canonical head_dim 128");
    check(c.vocab == 202048, "canonical vocabulary");
    check(c.sliding_window == 2048, "canonical sliding window 2048");
    check(c.rope_theta == 500000, "canonical RoPE theta 500000");
    check(c.block_size == 16, "canonical block size 16");
    check(c.mask_token_id == 201818, "canonical mask token id");
    check(c.conv_kernel == 2 && c.conv_group == 16, "canonical conv 2 taps / group 16");
    check(c.selector_rank == 256 && c.selector_top_k == 16, "canonical selector rank/top-k");
    check(c.attn_width() == 4096, "canonical attention width 4096");
    check(c.kv_width() == 1024, "canonical KV width 1024");
    check(c.feature_width() == 33280, "canonical fc feature width 5 * 6656");
    check(c.conv_groups() == 416, "canonical 416 channel groups");
    check(c.dynamic_width() == 1664, "canonical dynamic width 2 * 2 * 416");

    // The HF file stores 0-based *output* layer ids; GGUF's
    // dflash.target_layers stores the matching layer *input* index, i.e. +1.
    const std::vector<int64_t> expected{1, 13, 25, 37, 49};
    check(c.target_layer_ids == expected, "canonical target_layer_ids are layer outputs");
    for (int64_t id : c.target_layer_ids) {
        check(id >= 1 && id < 52, "canonical tap layer is a real target layer");
    }
    check(c.taps() == 5, "canonical five taps");

    const DrafterConfig mini = synthetic_drafter_config();
    check(mini.validate(error), "synthetic drafter config validates: " + error);
    check(mini.feature_width() == 5 * 512, "mini feature width");
    check(mini.dynamic_width() == 128, "mini dynamic width");
    check(mini.block_size == 4 && mini.mask_token_id == 511, "mini block/mask");

    // Rejections.
    auto reject = [](DrafterConfig bad, const std::string& what) {
        std::string reason;
        check(!bad.validate(reason), "rejects " + what);
        check(!reason.empty(), "rejection of " + what + " explains itself");
    };
    DrafterConfig bad = mini;
    bad.target_layer_ids = {1, 1, 2, 3, 4};
    reject(bad, "duplicate tap layer ids");
    bad = mini;
    bad.target_layer_ids = {5, 4, 3, 2, 1};
    reject(bad, "descending tap layer ids");
    bad = mini;
    bad.target_layer_ids.clear();
    reject(bad, "empty tap list");
    bad = mini;
    bad.mask_token_id = mini.vocab;
    reject(bad, "mask token outside the vocabulary");
    bad = mini;
    bad.hidden = 500;
    reject(bad, "hidden not a multiple of the conv group");
    bad = mini;
    bad.selector_top_k = mini.selector_rank + 1;
    reject(bad, "top-k above the rank");
    bad = mini;
    bad.q_heads = 5;
    reject(bad, "q_heads not a multiple of kv_heads");
    bad = mini;
    bad.block_size = 1;
    reject(bad, "block size below 2");
    bad = mini;
    bad.target_layer_ids = {1, 2, 3, 4, 53};
    check(bad.validate(error), "config alone cannot bound the target layer count");
}

// ---------------------------------------------------------------------------
// Real header snapshot
// ---------------------------------------------------------------------------
void test_official_header(const std::filesystem::path& handoff) {
    const std::filesystem::path use =
        handoff / "metadata" / "drafter_model.safetensors.header.json";
    if (!std::filesystem::exists(use)) {
        std::printf("SKIP official drafter header (handoff metadata not available)\n");
        return;
    }
    std::ifstream file(use, std::ios::binary);
    check(static_cast<bool>(file), "open " + use.string());
    if (!file) return;
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::vector<uint8_t> bytes(text.begin(), text.end());

    DrafterLoadStats stats;
    std::string error;
    const bool ok = validate_drafter_header(bytes, canonical_drafter_config(), stats, error);
    check(ok, "official drafter header validates: " + error);
    if (!ok) return;
    check(stats.tensors == 153, "official header has 153 tensors");
    check(stats.fractional_q4 == 36, "official header has 36 fractional_q4 matrices");
    check(stats.bf16 == 45, "official header has 45 BF16 tensors");
    check(stats.f16 == 72, "official header has 72 F16 tensors");

    // Shape mismatches must be rejected, not repaired.
    std::string mutated = text;
    const std::string needle = "\"layers.0.self_attn.q_proj.weight_packed\"";
    const size_t at = mutated.find(needle);
    check(at != std::string::npos, "header contains a q_proj packed tensor");
    if (at != std::string::npos) {
        const size_t rows_at = mutated.find("4096", at);
        const size_t cols_at = rows_at == std::string::npos
                                   ? std::string::npos
                                   : mutated.find("3328", rows_at);
        check(cols_at != std::string::npos, "header contains the canonical q_proj shape");
        if (cols_at != std::string::npos) {
            mutated.replace(cols_at, 4, "3327");
            DrafterLoadStats bad_stats;
            std::string bad_error;
            check(!validate_drafter_header(
                      std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(mutated.data()),
                                               mutated.size()),
                      canonical_drafter_config(), bad_stats, bad_error),
                  "rejects a mutated q_proj shape");
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic checkpoint on disk (canonical layout, mini shapes)
// ---------------------------------------------------------------------------
struct FileTensor {
    std::string name;
    DType dtype = DType::kU8;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void append_tensor(std::vector<FileTensor>& out, const std::string& name, DType dtype,
                   std::vector<int64_t> shape, const void* data, size_t bytes) {
    FileTensor tensor;
    tensor.name = name;
    tensor.dtype = dtype;
    tensor.shape = std::move(shape);
    tensor.bytes.resize(bytes);
    std::memcpy(tensor.bytes.data(), data, bytes);
    out.push_back(std::move(tensor));
}

const char* dtype_text(DType dtype) {
    switch (dtype) {
    case DType::kU8: return "U8";
    case DType::kI8: return "I8";
    case DType::kF16: return "F16";
    case DType::kBF16: return "BF16";
    default: return "U8";
    }
}

bool write_safetensors(const std::filesystem::path& path, std::vector<FileTensor> tensors) {
    std::sort(tensors.begin(), tensors.end(),
              [](const FileTensor& a, const FileTensor& b) { return a.name < b.name; });
    std::string header = "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const FileTensor& t = tensors[i];
        if (i != 0) header += ",";
        header += "\"" + t.name + "\":{\"dtype\":\"" + dtype_text(t.dtype) + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d != 0) header += ",";
            header += std::to_string(t.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + t.bytes.size()) + "]}";
        offset += t.bytes.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header += ' ';

    std::ofstream file(path, std::ios::binary);
    if (!file) return false;
    const uint64_t length = header.size();
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const FileTensor& t : tensors) {
        file.write(reinterpret_cast<const char*>(t.bytes.data()),
                   static_cast<std::streamsize>(t.bytes.size()));
    }
    return static_cast<bool>(file);
}

void append_matrix(std::vector<FileTensor>& out, const std::string& base,
                   const FractionalMatrix& matrix) {
    append_tensor(out, base + ".weight_packed", DType::kU8,
                  {matrix.rows, matrix.cols / 2}, matrix.packed.data(), matrix.packed.size());
    append_tensor(out, base + ".weight_scale", DType::kF16, {matrix.rows, matrix.groups()},
                  matrix.scale_bits.data(), matrix.scale_bits.size() * sizeof(uint16_t));
    append_tensor(out, base + ".weight_offset", DType::kF16, {matrix.rows, matrix.groups()},
                  matrix.offset_bits.data(), matrix.offset_bits.size() * sizeof(uint16_t));
}

void append_bf16(std::vector<FileTensor>& out, const std::string& name,
                 std::vector<int64_t> shape, std::span<const uint16_t> bits) {
    append_tensor(out, name, DType::kBF16, std::move(shape), bits.data(),
                  bits.size() * sizeof(uint16_t));
}

void append_norm(std::vector<FileTensor>& out, const std::string& name,
                 std::span<const float> values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16_bits(values[i]);
    append_tensor(out, name, DType::kBF16, {static_cast<int64_t>(values.size())}, bits.data(),
                  bits.size() * sizeof(uint16_t));
}

void write_mini_config(const std::filesystem::path& dir, const DrafterConfig& c) {
    std::ofstream file(dir / "config.json", std::ios::binary);
    file << "{\n"
         << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
         << "  \"model_type\": \"qwen3\",\n"
         << "  \"is_causal\": false,\n"
         << "  \"hidden_size\": " << c.hidden << ",\n"
         << "  \"intermediate_size\": " << c.intermediate << ",\n"
         << "  \"num_hidden_layers\": " << c.layers << ",\n"
         << "  \"num_attention_heads\": " << c.q_heads << ",\n"
         << "  \"num_key_value_heads\": " << c.kv_heads << ",\n"
         << "  \"head_dim\": " << c.head_dim << ",\n"
         << "  \"vocab_size\": " << c.vocab << ",\n"
         << "  \"sliding_window\": " << c.sliding_window << ",\n"
         << "  \"rms_norm_eps\": 1e-5,\n"
         << "  \"rope_parameters\": {\"rope_theta\": " << c.rope_theta << "},\n"
         << "  \"quantization_config\": {\"bits\": 4, \"group_size\": 256},\n"
         << "  \"dflash_config\": {\n"
         << "    \"block_size\": " << c.block_size << ",\n"
         << "    \"mask_token_id\": " << c.mask_token_id << ",\n"
         << "    \"conv_kernel_size\": " << c.conv_kernel << ",\n"
         << "    \"conv_group_size\": " << c.conv_group << ",\n"
         << "    \"selector_rank\": " << c.selector_rank << ",\n"
         << "    \"selector_top_k\": " << c.selector_top_k << ",\n"
         << "    \"target_layer_ids\": [" << c.target_layer_ids[0] << ", "
         << c.target_layer_ids[1] << ", " << c.target_layer_ids[2] << ", "
         << c.target_layer_ids[3] << ", " << c.target_layer_ids[4] << "]\n"
         << "  }\n"
         << "}\n";
}

void test_loader_round_trip() {
    const DrafterConfig config = synthetic_drafter_config();
    const DrafterWeights source = make_synthetic_drafter_weights(config, 0x1234);

    std::vector<FileTensor> tensors;
    append_matrix(tensors, "fc", source.fc);
    append_norm(tensors, "hidden_norm.weight", source.hidden_norm);
    append_norm(tensors, "norm.weight", source.output_norm);
    append_bf16(tensors, "candidate_selector.hidden_projection.weight",
                {config.selector_rank, config.hidden}, source.selector_hidden);
    append_bf16(tensors, "candidate_selector.predecessor_codebook",
                {config.vocab, config.selector_rank}, source.predecessor_codebook);
    append_bf16(tensors, "candidate_selector.successor_codebook",
                {config.vocab, config.selector_rank}, source.successor_codebook);
    for (int64_t l = 0; l < config.layers; ++l) {
        const DrafterLayerWeights& layer = source.layers[static_cast<size_t>(l)];
        const std::string prefix = "layers." + std::to_string(l) + ".";
        for (int conv = 0; conv < 2; ++conv) {
            const DrafterConvWeights& weights =
                conv == 0 ? layer.attention_conv : layer.mlp_conv;
            const std::string base = prefix + (conv == 0 ? "attention_conv." : "mlp_conv.");
            append_bf16(tensors, base + "base_kernel",
                        {2, config.conv_kernel, config.hidden}, weights.base_kernel);
            append_bf16(tensors, base + "kernel_projection.weight",
                        {config.dynamic_width(), config.hidden}, weights.kernel_projection);
        }
        append_norm(tensors, prefix + "input_layernorm.weight", layer.input_norm);
        append_norm(tensors, prefix + "post_attention_layernorm.weight",
                    layer.post_attention_norm);
        append_norm(tensors, prefix + "self_attn.q_norm.weight", layer.q_norm);
        append_norm(tensors, prefix + "self_attn.k_norm.weight", layer.k_norm);
        append_matrix(tensors, prefix + "self_attn.q_proj", layer.q_proj);
        append_matrix(tensors, prefix + "self_attn.k_proj", layer.k_proj);
        append_matrix(tensors, prefix + "self_attn.v_proj", layer.v_proj);
        append_matrix(tensors, prefix + "self_attn.o_proj", layer.o_proj);
        append_matrix(tensors, prefix + "mlp.gate_proj", layer.gate_proj);
        append_matrix(tensors, prefix + "mlp.up_proj", layer.up_proj);
        append_matrix(tensors, prefix + "mlp.down_proj", layer.down_proj);
    }
    check(static_cast<int64_t>(tensors.size()) == 8 + 29 * config.layers,
          "mini checkpoint has the canonical tensor count");

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "uka-glimmer-drafter-loader";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    check(!ec, "create the synthetic drafter directory");
    write_mini_config(dir, config);
    check(write_safetensors(dir / "model.safetensors", tensors),
          "write the synthetic drafter shard");

    DrafterConfig loaded_config;
    std::string error;
    check(load_drafter_config(dir, loaded_config, error), "load config: " + error);
    check(loaded_config.hidden == config.hidden, "loaded hidden");
    check(loaded_config.feature_width() == config.feature_width(), "loaded fc width");
    check(loaded_config.block_size == config.block_size, "loaded block size");
    check(loaded_config.target_layer_ids == config.target_layer_ids, "loaded tap layers");
    check(loaded_config.rope_theta == config.rope_theta, "loaded RoPE theta");

    DrafterWeights loaded;
    DrafterLoadStats stats;
    check(load_drafter_weights(dir, loaded_config, loaded, error, &stats),
          "load weights: " + error);
    check(stats.tensors == static_cast<int64_t>(tensors.size()), "loader counted every tensor");
    check(stats.fractional_q4 == 1 + 7 * config.layers, "loader counted the q4 matrices");
    check(loaded.validate(error), "loaded weights validate: " + error);

    auto same_matrix = [&](const FractionalMatrix& a, const FractionalMatrix& b,
                           const std::string& what) {
        check(a.rows == b.rows && a.cols == b.cols, what + " shape");
        check(std::equal(a.packed.begin(), a.packed.end(), b.packed.begin()), what + " packed");
        check(std::equal(a.scale_bits.begin(), a.scale_bits.end(), b.scale_bits.begin()),
              what + " scale");
        check(std::equal(a.offset_bits.begin(), a.offset_bits.end(), b.offset_bits.begin()),
              what + " offset");
    };
    auto same_bits = [&](std::span<const uint16_t> a, std::span<const uint16_t> b,
                         const std::string& what) {
        check(a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()), what);
    };
    // Norms are stored as BF16, so the loader returns the rounded values.
    auto same_norm = [&](std::span<const float> a, std::span<const float> b,
                         const std::string& what) {
        bool ok = a.size() == b.size();
        for (size_t i = 0; ok && i < a.size(); ++i) {
            ok = f32_to_bf16_bits(a[i]) == f32_to_bf16_bits(b[i]);
        }
        check(ok, what);
    };
    same_matrix(source.fc, loaded.fc, "fc");
    same_norm(source.hidden_norm, loaded.hidden_norm, "hidden_norm");
    same_norm(source.output_norm, loaded.output_norm, "norm");
    same_bits(source.selector_hidden, loaded.selector_hidden, "selector hidden");
    same_bits(source.predecessor_codebook, loaded.predecessor_codebook, "predecessor");
    same_bits(source.successor_codebook, loaded.successor_codebook, "successor");
    for (int64_t l = 0; l < config.layers; ++l) {
        const DrafterLayerWeights& a = source.layers[static_cast<size_t>(l)];
        const DrafterLayerWeights& b = loaded.layers[static_cast<size_t>(l)];
        same_bits(a.attention_conv.base_kernel, b.attention_conv.base_kernel, "attn base");
        same_bits(a.attention_conv.kernel_projection, b.attention_conv.kernel_projection,
                  "attn projection");
        same_bits(a.mlp_conv.base_kernel, b.mlp_conv.base_kernel, "mlp base");
        same_bits(a.mlp_conv.kernel_projection, b.mlp_conv.kernel_projection, "mlp projection");
        same_norm(a.input_norm, b.input_norm, "input norm");
        same_norm(a.post_attention_norm, b.post_attention_norm, "post attn norm");
        same_norm(a.q_norm, b.q_norm, "q norm");
        same_norm(a.k_norm, b.k_norm, "k norm");
        same_matrix(a.q_proj, b.q_proj, "q_proj");
        same_matrix(a.k_proj, b.k_proj, "k_proj");
        same_matrix(a.v_proj, b.v_proj, "v_proj");
        same_matrix(a.o_proj, b.o_proj, "o_proj");
        same_matrix(a.gate_proj, b.gate_proj, "gate_proj");
        same_matrix(a.up_proj, b.up_proj, "up_proj");
        same_matrix(a.down_proj, b.down_proj, "down_proj");
    }

    // The loaded drafter must propose the same tokens as the in-memory one.
    DrafterKvCache cache_a;
    DrafterKvCache cache_b;
    check(cache_a.init(config, 16, error) && cache_b.init(config, 16, error),
          "cache init for the equivalence check");
    std::vector<float> taps(static_cast<size_t>(2 * config.feature_width()));
    for (size_t i = 0; i < taps.size(); ++i) {
        taps[i] = 0.03f * static_cast<float>(static_cast<int>(i % 13) - 6);
    }
    check(drafter_append_context_cpu(source, cache_a, taps, 0, error), "append source");
    check(drafter_append_context_cpu(loaded, cache_b, taps, 0, error), "append loaded");
    const int64_t n = config.block_size - 1;
    std::vector<int32_t> pa(static_cast<size_t>(n), -1);
    std::vector<int32_t> pb(static_cast<size_t>(n), -1);
    check(drafter_propose_cpu(source, cache_a, make_synthetic_glimmer_weights(
                                                   synthetic_glimmer_config(), 0x77),
                              5, n, pa, {}, error),
          "source propose: " + error);
    check(drafter_propose_cpu(loaded, cache_b, make_synthetic_glimmer_weights(
                                                   synthetic_glimmer_config(), 0x77),
                              5, n, pb, {}, error),
          "loaded propose: " + error);
    check(pa == pb, "the loaded drafter proposes exactly what the source proposes");

    std::filesystem::remove_all(dir, ec);
}

// ---------------------------------------------------------------------------
// Elementwise formulas
// ---------------------------------------------------------------------------
void test_formulas() {
    // RMSNorm: out = (x * rsqrt(mean(x^2) + eps)) * w.
    const int64_t cols = 4;
    const float input[4] = {1.0f, -2.0f, 3.0f, -4.0f};
    const float weight[4] = {1.0f, 0.5f, 2.0f, -1.0f};
    float out[4] = {};
    drafter_rmsnorm(input, weight, 1, cols, 1e-5f, out);
    double sum = 0.0;
    for (float v : input) sum += static_cast<double>(v) * v;
    const float mean = static_cast<float>(sum / 4.0);
    const float scale = 1.0f / std::sqrt(mean + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        check(std::fabs(out[i] - (input[i] * scale) * weight[i]) < 1e-6f,
              "drafter RMSNorm matches the plain formula");
    }
    check(std::fabs(out[0] - (input[0] * scale)) < 1e-6f, "RMSNorm is not centered (w=1)");

    // RoPE: position 0 is the identity; a rotation preserves x0^2 + x1^2.
    const int64_t head_dim = 8;
    std::vector<float> values(head_dim);
    for (int64_t i = 0; i < head_dim; ++i) values[static_cast<size_t>(i)] = 0.1f * (i + 1);
    std::vector<float> at_zero = values;
    drafter_rope_neox(at_zero, 1, 1, head_dim, 0, 500000);
    for (int64_t i = 0; i < head_dim; ++i) {
        check(std::fabs(at_zero[static_cast<size_t>(i)] - values[static_cast<size_t>(i)]) < 1e-6f,
              "RoPE at position 0 is the identity");
    }
    std::vector<float> rotated = values;
    drafter_rope_neox(rotated, 1, 1, head_dim, 12345, 500000);
    const int64_t half = head_dim / 2;
    for (int64_t i = 0; i < half; ++i) {
        const double before = std::hypot(values[static_cast<size_t>(i)],
                                         values[static_cast<size_t>(i + half)]);
        const double after = std::hypot(rotated[static_cast<size_t>(i)],
                                        rotated[static_cast<size_t>(i + half)]);
        check(std::fabs(before - after) < 1e-5, "RoPE preserves the rotation radius");
    }
    check(rotated != values, "RoPE rotates at a non-zero position");

    // Dynamic convolution: causal inside the block, and side 1 uses the
    // coefficients projected on side 0.
    const int64_t width = 4;
    const int64_t kernel = 2;
    const int64_t group = 2;
    std::vector<uint16_t> base(static_cast<size_t>(2 * kernel * width));
    for (size_t i = 0; i < base.size(); ++i) base[i] = f32_to_bf16_bits(1.0f);
    std::vector<float> coeff(static_cast<size_t>(3 * 2 * kernel * (width / group)), 0.0f);
    coeff[0] = 1.0f; // row 0, side 0, tap 0, group 0
    coeff[1] = 2.0f; // row 0, side 0, tap 0, group 1
    coeff[10] = 3.0f; // row 1, side 0, tap 1, group 0
    coeff[11] = 4.0f; // row 1, side 0, tap 1, group 1
    const float x[3 * 4] = {1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60};
    float conv[3 * 4] = {};
    drafter_dynamic_conv(std::span<const float>(x, 12), base, coeff, 3, width, kernel, group, 0,
                         conv);
    // Row 0: (1 + coeff[group]) * x. Channels 0/1 are group 0, 2/3 group 1.
    check(std::fabs(conv[0] - (1.0f + 1.0f) * 1.0f) < 1e-5, "conv row 0 tap 0 group 0");
    check(std::fabs(conv[1] - (1.0f + 1.0f) * 10.0f) < 1e-5, "conv row 0 tap 0 group 0 (ch 1)");
    check(std::fabs(conv[2] - (1.0f + 2.0f) * 2.0f) < 1e-5, "conv row 0 tap 0 group 1");
    check(std::fabs(conv[3] - (1.0f + 2.0f) * 20.0f) < 1e-5, "conv row 0 tap 0 group 1 (ch 3)");
    // Row 1: (1 + 0) * x[1] + (1 + 3) * x[0] for group 0.
    check(std::fabs(conv[4] - (1.0f * 3.0f + 4.0f * 1.0f)) < 1e-5, "conv row 1 is causal");
    // Row 2 has no coefficients set for tap 1, so it is x[2] + x[1].
    check(std::fabs(conv[6] - (4.0f + (1.0f + 4.0f) * 2.0f)) < 1e-5,
          "conv row 1 group 1 is causal");
    check(std::fabs(conv[7] - (40.0f + (1.0f + 4.0f) * 20.0f)) < 1e-5,
          "conv row 1 group 1 (ch 3)");
    check(std::fabs(conv[8] - (5.0f + 3.0f)) < 1e-5, "conv row 2 reads row 1");
    float side1[3 * 4] = {};
    drafter_dynamic_conv(std::span<const float>(x, 12), base, coeff, 3, width, kernel, group, 1,
                         side1);
    check(std::fabs(side1[0] - 1.0f * 1.0f) < 1e-5, "conv side 1 uses its own base row");
    check(std::fabs(side1[4] - (1.0f * 3.0f + 1.0f * 1.0f)) < 1e-5,
          "conv side 1 is causal too");

    // Selector: a better transition must beat a higher raw logit.
    const int64_t vocab = 6;
    const int64_t rank = 2;
    std::vector<float> logits(vocab, 0.0f);
    logits[2] = 5.0f; // best raw logit
    logits[4] = 4.0f;
    logits[1] = 1.0f;
    std::vector<float> gate(rank, 1.0f);
    std::vector<uint16_t> prev(static_cast<size_t>(vocab * rank), f32_to_bf16_bits(1.0f));
    std::vector<uint16_t> next(static_cast<size_t>(vocab * rank), f32_to_bf16_bits(0.0f));
    // id 4 gets +10 from the transition, id 2 gets nothing.
    for (int64_t q = 0; q < rank; ++q) next[static_cast<size_t>(4 * rank + q)] = f32_to_bf16_bits(5.0f);
    int32_t result = -1;
    drafter_select(logits, 1, vocab, gate, rank, prev, next, 0, 3,
                   std::span<int32_t>(&result, 1));
    check(result == 4, "selector prefers the better transition");

    // Without a transition the raw logit wins, and ties pick the lower id.
    std::fill(next.begin(), next.end(), f32_to_bf16_bits(0.0f));
    drafter_select(logits, 1, vocab, gate, rank, prev, next, 0, 3,
                   std::span<int32_t>(&result, 1));
    check(result == 2, "selector falls back to the raw logit");
    std::vector<float> flat(vocab, 1.0f);
    drafter_select(flat, 1, vocab, gate, rank, prev, next, 0, 3,
                   std::span<int32_t>(&result, 1));
    check(result == 0, "selector tie-breaks to the lower id");
}

// ---------------------------------------------------------------------------
// Two passes on a synthetic mini model
// ---------------------------------------------------------------------------
struct MiniPair {
    GlimmerConfig target_config;
    GlimmerWeights target;
    DrafterWeights drafter;
    DrafterKvCache cache;
};

MiniPair make_pair() {
    MiniPair pair;
    pair.target_config = synthetic_glimmer_config();
    pair.target_config.layers = 6; // taps at layer outputs 1..5
    pair.target = make_synthetic_glimmer_weights(pair.target_config, 0x5eed);
    pair.drafter = make_synthetic_drafter_weights(synthetic_drafter_config(), 0xbeef);
    std::string error;
    check(pair.drafter.validate(error), "synthetic drafter validates: " + error);
    check(pair.cache.init(pair.drafter.config, 32, error), "drafter cache init: " + error);
    return pair;
}

void test_context_and_propose() {
    MiniPair pair = make_pair();
    const DrafterConfig& c = pair.drafter.config;
    const int64_t feature = c.feature_width();
    const int64_t rows = 3;
    std::vector<float> taps(static_cast<size_t>(rows * feature));
    for (size_t i = 0; i < taps.size(); ++i) {
        taps[i] = 0.05f * static_cast<float>(static_cast<int>(i % 17) - 8);
    }
    std::string error;
    check(drafter_append_context_cpu(pair.drafter, pair.cache, taps, 0, error),
          "context append: " + error);
    check(pair.cache.length == rows, "context length advanced");
    check(!drafter_append_context_cpu(pair.drafter, pair.cache, taps, 0, error),
          "context append rejects a stale first_position");

    const int64_t n = c.block_size - 1;
    std::vector<int32_t> first(static_cast<size_t>(n), -1);
    std::vector<int32_t> second(static_cast<size_t>(n), -1);
    check(drafter_propose_cpu(pair.drafter, pair.cache, pair.target, 7, n, first, {}, error),
          "propose: " + error);
    check(drafter_propose_cpu(pair.drafter, pair.cache, pair.target, 7, n, second, {}, error),
          "propose again: " + error);
    check(first == second, "propose is deterministic for the same context");
    for (int32_t id : first) {
        check(id >= 0 && id < c.vocab, "proposal is a valid token");
    }
    check(pair.cache.length == rows, "propose does not advance the context length");

    // Truncation zeroes the discarded suffix and rewinds the length.
    check(drafter_append_context_cpu(pair.drafter, pair.cache, taps, rows, error),
          "second context append: " + error);
    check(pair.cache.length == 2 * rows, "context grew");
    drafter_truncate_cpu(pair.cache, rows);
    check(pair.cache.length == rows, "truncate rewinds the length");
    bool zeroed = true;
    for (const DrafterLayerCache& layer : pair.cache.layers) {
        for (size_t i = static_cast<size_t>(rows * c.kv_width());
             i < static_cast<size_t>(2 * rows * c.kv_width()); ++i) {
            if (layer.k[i] != 0 || layer.v[i] != 0) zeroed = false;
        }
    }
    check(zeroed, "truncate clears the discarded KV suffix");

    // Re-proposing after truncate matches the pre-truncate proposals.
    std::vector<int32_t> third(static_cast<size_t>(n), -1);
    check(drafter_propose_cpu(pair.drafter, pair.cache, pair.target, 7, n, third, {}, error),
          "propose after truncate: " + error);
    check(first == third, "truncate restores the exact context");

    // Proposal bounds.
    check(!drafter_propose_cpu(pair.drafter, pair.cache, pair.target, 7, 0, first, {}, error),
          "propose rejects n = 0");
    check(!drafter_propose_cpu(pair.drafter, pair.cache, pair.target, 7, c.block_size, first, {},
                               error),
          "propose rejects n = block_size");
    check(!drafter_propose_cpu(pair.drafter, pair.cache, pair.target, c.vocab, n, first, {}, error),
          "propose rejects an anchor outside the vocabulary");
}

void test_tap_convention() {
    // The tap at layer L is the residual stream the next layer's input norm
    // consumes: applying the final norm + head to the last tap reproduces the
    // logits, and every earlier tap differs.
    MiniPair pair = make_pair();
    const GlimmerConfig& cfg = pair.target.config;
    GlimmerKvCache cache;
    std::string error;
    check(cache.init(cfg, 16, error), "target cache init: " + error);
    const std::vector<int64_t> taps{1, 2, 3, 4, 5};
    const std::vector<int32_t> tokens{3, 9, 27};
    std::vector<float> logits(static_cast<size_t>(tokens.size() * cfg.vocab));
    std::vector<float> rows(static_cast<size_t>(tokens.size() * taps.size() * cfg.hidden));
    const GlimmerTapOutput view{std::span<const int64_t>(taps), rows};
    check(glimmer_forward_cpu_taps(pair.target, cache, tokens, 0, logits, view, error),
          "tapped forward: " + error);

    // Recompute the final norm + head from tap[4] (the last layer's output).
    const int64_t hidden = cfg.hidden;
    std::vector<float> normed(static_cast<size_t>(hidden));
    const size_t last = static_cast<size_t>((taps.size() - 1) * hidden);
    const float* residual = rows.data() + last;
    glimmer_centered_rmsnorm(std::span<const float>(residual, static_cast<size_t>(hidden)),
                             pair.target.final_norm, 1, hidden, cfg.rms_norm_eps, 1.0f, normed);
    // Compare a few logits against the head's raw values by dequantizing the
    // lm_head row and applying the same multiplier/softcap as the forward.
    for (int64_t id : {0, 7, 123}) {
        double acc = 0.0;
        const int64_t groups = pair.target.lm_head.groups();
        for (int64_t g = 0; g < groups; ++g) {
            const float s = pair.target.lm_head.scale(id, g);
            const float o = pair.target.lm_head.offset(id, g);
            const uint8_t* packed =
                pair.target.lm_head.packed.data() + (id * hidden + g * 256) / 2;
            for (int64_t i = 0; i < 256; ++i) {
                const uint8_t byte = packed[i / 2];
                const uint8_t code = (i & 1) == 0 ? static_cast<uint8_t>(byte & 0x0f)
                                                  : static_cast<uint8_t>(byte >> 4);
                acc += static_cast<double>((static_cast<float>(code) + o) * s) *
                       static_cast<double>(normed[static_cast<size_t>(g * 256 + i)]);
            }
        }
        float expected = static_cast<float>(acc) * cfg.output_multiplier;
        if (cfg.logit_softcap > 0.0f) {
            expected = cfg.logit_softcap * std::tanh(expected / cfg.logit_softcap);
        }
        const float got = logits[static_cast<size_t>(2 * cfg.vocab + id)];
        // The forward quantises the final-norm activations to fractional_q4
        // before the head matmul, so the raw-dequant reference differs by the
        // activation quantisation error (a few percent), not by a tap mistake.
        check(std::fabs(expected - got) <= 0.05f * std::fabs(got) + 1e-3f,
              "tap at the last layer reproduces the target logits");
    }

    bool distinct = true;
    for (size_t t = 1; t < taps.size(); ++t) {
        const float* a = rows.data() + t * hidden;
        const float* b = rows.data() + (t - 1) * hidden;
        bool same = true;
        for (int64_t i = 0; i < hidden; ++i) {
            if (a[i] != b[i]) same = false;
        }
        if (same) distinct = false;
    }
    check(distinct, "consecutive taps are different residual streams");

    // Taps at layer 0 must equal the embedding residual (after the weightless
    // norm) plus layer 0's contributions, i.e. differ from the raw embedding.
    std::vector<int64_t> only_zero{0};
    std::vector<float> zero_rows(static_cast<size_t>(tokens.size() * hidden));
    GlimmerKvCache cache2;
    check(cache2.init(cfg, 16, error), "target cache init 2: " + error);
    const GlimmerTapOutput zero_view{std::span<const int64_t>(only_zero), zero_rows};
    check(glimmer_forward_cpu_taps(pair.target, cache2, tokens, 0, logits, zero_view, error),
          "layer 0 tap forward: " + error);
    check(std::memcmp(zero_rows.data(), rows.data(), static_cast<size_t>(hidden) * sizeof(float)) !=
              0,
          "layer 0 tap is not the layer 1 tap");
}

} // namespace

int main(int argc, char** argv) {
    test_canonical_config();
    test_formulas();
    test_loader_round_trip();
    test_context_and_propose();
    test_tap_convention();
    std::filesystem::path handoff;
    if (argc > 1) handoff = argv[1];
    if (handoff.empty()) {
        if (const char* env = std::getenv("UKA_GLIMMER_HANDOFF_DIR")) handoff = env;
    }
    if (!handoff.empty()) test_official_header(handoff);
    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("glimmer DFlash-2 drafter CPU reference: all checks passed\n");
    return 0;
}
