// Canonical SafeTensors loader for the Muse Glimmer 1.5 30B packed INT4 release.
//
// Only the metadata (JSON header / index / config) and the fractional_q4
// language tensors are read. Shards that contain nothing but `model.vision_*`
// tensors are skipped before any payload byte is touched, and a shard that mixes
// vision and language tensors is rejected by validate_model() and by the loader.

#include "uka/glimmer_loader.hpp"

#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_json.hpp"
#include "uka/glimmer_safetensors.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uka::glimmer {
namespace {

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

struct ShardRef {
    std::filesystem::path path;
    ShardHeader header;
    uint64_t payload_offset = 0;
    bool vision_only = false;
};

struct TensorLoc {
    size_t shard = 0;
    const TensorHeader* header = nullptr;
};

float decode_f16(uint16_t bits) { return f16_bits_to_f32(bits); }

} // namespace

bool load_glimmer_config(const std::filesystem::path& dir, GlimmerConfig& config,
                         std::string& error) {
    const std::filesystem::path path = dir / "config.json";
    std::string text;
    if (!read_text_file(path, text, error)) return false;
    JsonValue root;
    if (!parse_json(text, root, error)) {
        error = path.string() + ": " + error;
        return false;
    }
    const JsonValue* text_config = member(root, "text_config");
    const JsonValue& source = text_config != nullptr && text_config->is_object() ? *text_config : root;
    if (!source.is_object()) {
        error = "config.json has no text_config object";
        return false;
    }

    config.hidden = int_member(source, "hidden_size", config.hidden);
    config.intermediate = int_member(source, "intermediate_size", config.intermediate);
    config.layers = int_member(source, "num_hidden_layers", config.layers);
    config.q_heads = int_member(source, "num_attention_heads", config.q_heads);
    config.kv_heads = int_member(source, "num_key_value_heads", config.kv_heads);
    config.head_dim = int_member(source, "head_dim", config.head_dim);
    config.vocab = int_member(source, "vocab_size", config.vocab);
    config.sliding_window = int_member(source, "sliding_window", config.sliding_window);
    config.slack_rows = int_member(source, "slack_rows", config.slack_rows);
    config.rope_theta =
        static_cast<int64_t>(number_member(source, "rope_theta", static_cast<double>(config.rope_theta)));
    config.global_kv_group = int_member(source, "global_kv_group_size", config.global_kv_group);
    config.rms_norm_eps = static_cast<float>(number_member(source, "rms_norm_eps", config.rms_norm_eps));
    config.post_norm_eps = static_cast<float>(number_member(source, "post_norm_eps", config.post_norm_eps));
    config.qk_scale = static_cast<float>(number_member(source, "qk_scale_factor", config.qk_scale));
    config.output_multiplier =
        static_cast<float>(number_member(source, "output_multiplier", config.output_multiplier));
    config.logit_softcap =
        static_cast<float>(number_member(source, "final_logit_softcapping", config.logit_softcap));

    if (const JsonValue* layer_types = member(source, "layer_types");
        layer_types != nullptr && layer_types->is_array()) {
        if (static_cast<int64_t>(layer_types->array.size()) != config.layers) {
            error = "layer_types does not cover every decoder layer";
            return false;
        }
        for (int64_t i = 0; i < config.layers; ++i) {
            const JsonValue& entry = layer_types->array[static_cast<size_t>(i)];
            if (!entry.is_string()) {
                error = "layer_types entry is not a string";
                return false;
            }
            const bool global = entry.string == "full_attention" || entry.string == "global";
            if (global != config.global_layer(i)) {
                error = "layer_types contradicts the canonical 3-sliding / 1-global pattern at layer " +
                        std::to_string(i);
                return false;
            }
        }
    }

    if (const JsonValue* tied = member(source, "tie_word_embeddings");
        tied != nullptr && tied->is_bool() && tied->boolean) {
        error = "tie_word_embeddings must be false for the canonical packed checkpoint";
        return false;
    }
    if (!config.validate(error)) return false;
    return true;
}

bool load_glimmer_weights(const std::filesystem::path& model_dir, const GlimmerConfig& config,
                          GlimmerWeights& weights, std::string& error, GlimmerLoadStats* stats,
                          const std::filesystem::path& pclq_cache,
                          const std::filesystem::path& bf16_dir) {
    if (!config.validate(error)) return false;
    std::vector<ShardRef> shards;
    std::unordered_map<std::string, TensorLoc> tensors;
    GlimmerLoadStats local_stats;
    // The BF16 source owns exactly these three tensors. Never replace
    // decoder layer norms with those of the boundary checkpoint.
    auto is_boundary = [](const std::string& name) {
        return name == "lm_head.weight" || name == "model.language_model.embed_tokens.weight" ||
               name == "model.language_model.norm.weight";
    };
    auto index_shards = [&](const std::filesystem::path& dir, bool boundary_only) {
        // Shard list: prefer the canonical index, otherwise every *.safetensors file.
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
                if (boundary_only && !is_boundary(entry.first)) continue;
                if (std::find(shard_files.begin(), shard_files.end(), entry.second) == shard_files.end()) {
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

        for (const std::string& name : shard_files) {
            ShardRef shard;
            shard.path = dir / name;
            if (!read_safetensors_header(shard.path, shard.header, error)) return false;
            shard.payload_offset = 8 + shard.header.header_size;
            shard.vision_only = !shard.header.tensors.empty();
            for (const TensorHeader& tensor : shard.header.tensors) {
                shard.vision_only = shard.vision_only && is_vision_tensor(tensor.name);
            }
            if (shard.vision_only) {
                ++local_stats.vision_shards_skipped;
                continue;
            }
            const size_t shard_index = shards.size();
            for (const TensorHeader& tensor : shard.header.tensors) {
                if (is_vision_tensor(tensor.name)) {
                    error = name + ": language shard mixes vision tensor '" + tensor.name + "'";
                    return false;
                }
                if (boundary_only && !is_boundary(tensor.name)) continue;
                if (!boundary_only && !bf16_dir.empty() && is_boundary(tensor.name)) continue;
                if (!tensors.emplace(tensor.name, TensorLoc{shard_index, &tensor}).second) {
                    error = "duplicate tensor '" + tensor.name + "'";
                    return false;
                }
            }
            shards.push_back(std::move(shard));
            ++local_stats.shards_read;
        }
        return true;
    };
    if ((pclq_cache.empty() || bf16_dir.empty()) && !index_shards(model_dir, false)) return false;
    if (!bf16_dir.empty() && !index_shards(bf16_dir, true)) return false;

    const int64_t hidden = config.hidden;
    const int64_t groups = config.groups();

    auto read_matrix = [&](const std::string& base, int64_t rows, int64_t cols,
                           FractionalMatrix& out) -> bool {
        auto find = [&](const std::string& suffix) -> const TensorLoc* {
            const auto it = tensors.find(base + suffix);
            return it == tensors.end() ? nullptr : &it->second;
        };
        const TensorLoc* packed = find(".weight_packed");
        const TensorLoc* scale = find(".weight_scale");
        const TensorLoc* offset = find(".weight_offset");
        if (packed == nullptr || scale == nullptr || offset == nullptr) {
            error = "missing canonical triplet '" + base + ".*'";
            return false;
        }
        const int64_t matrix_groups = cols / kFractionalQ4GroupSize;
        const uint64_t expected_packed = static_cast<uint64_t>(rows * cols / 2);
        const uint64_t expected_params =
            static_cast<uint64_t>(rows * matrix_groups) * sizeof(uint16_t);
        if (packed->header->dtype != DType::kU8 || packed->header->byte_size() != expected_packed ||
            packed->header->shape.size() != 2 || packed->header->shape[0] != rows ||
            packed->header->shape[1] != cols / 2) {
            error = base + ".weight_packed does not match " + std::to_string(rows) + "x" +
                    std::to_string(cols);
            return false;
        }
        for (const TensorLoc* param : {scale, offset}) {
            if ((param->header->dtype != DType::kF16 && param->header->dtype != DType::kBF16) ||
                param->header->byte_size() != expected_params ||
                param->header->shape.size() != 2 || param->header->shape[0] != rows ||
                param->header->shape[1] != matrix_groups) {
                error = base + " scale/offset does not match " + std::to_string(rows) + "x" +
                        std::to_string(cols);
                return false;
            }
        }

        auto storage = std::make_unique<GlimmerMatrixStorage>();
        storage->rows = rows;
        storage->cols = cols;
        storage->packed.resize(static_cast<size_t>(expected_packed));
        storage->scale_bits.resize(static_cast<size_t>(rows * matrix_groups));
        storage->offset_bits.resize(static_cast<size_t>(rows * matrix_groups));

        const ShardRef& packed_shard = shards[packed->shard];
        if (!read_range(packed_shard.path, packed_shard.payload_offset + packed->header->begin,
                        storage->packed.size(), storage->packed.data(), error)) {
            return false;
        }
        for (int which = 0; which < 2; ++which) {
            const TensorLoc* loc = which == 0 ? scale : offset;
            const ShardRef& shard = shards[loc->shard];
            std::vector<uint16_t>& dst = which == 0 ? storage->scale_bits : storage->offset_bits;
            if (!read_range(shard.path, shard.payload_offset + loc->header->begin,
                            dst.size() * sizeof(uint16_t), dst.data(), error)) {
                return false;
            }
            if (loc->header->dtype == DType::kBF16) {
                // A BF16 zero point / scale is legal in the container but not in
                // the canonical recipe; convert rather than silently misread it.
                for (uint16_t& bits : dst) {
                    bits = f32_to_f16_bits(bf16_bits_to_f32(bits));
                }
            }
        }
        local_stats.payload_bytes += packed->header->byte_size() + scale->header->byte_size() +
                                     offset->header->byte_size();
        local_stats.matrices += 1;
        out = storage->view();
        weights.owned_matrices.push_back(std::move(storage));
        return true;
    };

    auto read_norm = [&](const std::string& name, float* dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            error = "missing canonical norm '" + name + "'";
            return false;
        }
        const TensorLoc& loc = it->second;
        const TensorHeader& header = *loc.header;
        const uint64_t expected = static_cast<uint64_t>(hidden) * sizeof(uint16_t);
        if (header.shape.size() != 1 || header.shape[0] != hidden) {
            error = name + " is not a [" + std::to_string(hidden) + "] vector";
            return false;
        }
        if (header.dtype == DType::kF16 || header.dtype == DType::kBF16) {
            if (header.byte_size() != expected) {
                error = name + " has an inconsistent 16-bit byte size";
                return false;
            }
            std::vector<uint16_t> bits(static_cast<size_t>(hidden));
            if (!read_range(shards[loc.shard].path, shards[loc.shard].payload_offset + header.begin,
                            bits.size() * sizeof(uint16_t), bits.data(), error)) {
                return false;
            }
            for (int64_t i = 0; i < hidden; ++i) {
                dst[i] = header.dtype == DType::kBF16 ? bf16_bits_to_f32(bits[static_cast<size_t>(i)])
                                                     : decode_f16(bits[static_cast<size_t>(i)]);
            }
        } else {
            error = name + " has an unsupported norm dtype";
            return false;
        }
        local_stats.payload_bytes += header.byte_size();
        local_stats.norms += 1;
        return true;
    };

    weights = GlimmerWeights{};
    weights.config = config;
    if (bf16_dir.empty()) {
        if (!read_matrix("model.language_model.embed_tokens", config.vocab, hidden, weights.embed_tokens) ||
            !read_matrix("lm_head", config.vocab, hidden, weights.lm_head)) return false;
    } else {
        auto boundary = [&](const std::string& name, std::vector<uint16_t>& out) {
            auto it = tensors.find(name);
            const size_t n = size_t(config.vocab) * hidden;
            if (it == tensors.end() || it->second.header->dtype != DType::kBF16 ||
                it->second.header->shape.size() != 2 ||
                it->second.header->shape[0] != config.vocab ||
                it->second.header->shape[1] != hidden || it->second.header->byte_size() != n * 2) {
                error = "missing or invalid BF16 boundary: " + name;
                return false;
            }
            const auto& shard = shards[it->second.shard];
            out.resize(n);
            ++local_stats.matrices;
            local_stats.payload_bytes += n * 2;
            return read_range(shard.path, shard.payload_offset + it->second.header->begin,
                              n * 2, out.data(), error);
        };
        if (!boundary("model.language_model.embed_tokens.weight", weights.bf16_embed) ||
            !boundary("lm_head.weight", weights.bf16_head)) return false;
    }

    weights.owned_norms.resize(static_cast<size_t>((config.layers * 4 + 1) * hidden));
    float* norm_base = weights.owned_norms.data();
    weights.final_norm = std::span<const float>(
        norm_base + static_cast<size_t>(config.layers * 4 * hidden), static_cast<size_t>(hidden));
    if (!pclq_cache.empty()) {
        std::string marker;
        if (config.layers != 52 || config.hidden != 6656 || config.vocab != 202048 ||
            config.attn_width() != 4096 || config.kv_width() != 256 ||
            config.intermediate != 19968 ||
            !read_text_file(pclq_cache / "ready", marker, error) ||
            (marker != "UKA-HY7-1\n" && marker != "UKA-Z2-1\n")) {
            error = "incomplete PCLQ cache or incorrect Glimmer dimensions";
            return false;
        }
        weights.pclq_cache = pclq_cache.string();
        if (!read_range(pclq_cache / "norms", 0, weights.owned_norms.size() * sizeof(float),
                        norm_base, error)) return false;
        if (!bf16_dir.empty() &&
            !read_norm("model.language_model.norm.weight", norm_base + config.layers * 4 * hidden))
            return false;
        if (!std::all_of(weights.owned_norms.begin(), weights.owned_norms.end(),
                         [](float v) { return std::isfinite(v); })) {
            error = "nonfinite PCLQ norm";
            return false;
        }
        local_stats.norms += config.layers * 4 + 1;
        local_stats.payload_bytes += weights.owned_norms.size() * sizeof(float);
    } else if (!read_norm("model.language_model.norm.weight", norm_base + config.layers * 4 * hidden)) {
        return false;
    }

    weights.layers.resize(static_cast<size_t>(config.layers));
    const int64_t aw = config.attn_width();
    const int64_t kw = config.kv_width();
    for (int64_t i = 0; i < config.layers; ++i) {
        GlimmerLayerWeights& layer = weights.layers[static_cast<size_t>(i)];
        layer.global = config.global_layer(i);
        const std::string prefix =
            "model.language_model.layers." + std::to_string(i) + ".";
        if (pclq_cache.empty() && (!read_matrix(prefix + "self_attn.q_proj", aw, hidden, layer.q_proj) ||
            !read_matrix(prefix + "self_attn.k_proj", kw, hidden, layer.k_proj) ||
            !read_matrix(prefix + "self_attn.v_proj", kw, hidden, layer.v_proj) ||
            !read_matrix(prefix + "self_attn.gate_proj", aw, hidden, layer.gate_proj) ||
            !read_matrix(prefix + "self_attn.o_proj", hidden, aw, layer.o_proj) ||
            !read_matrix(prefix + "mlp.gate_proj", config.intermediate, hidden, layer.ffn_gate) ||
            !read_matrix(prefix + "mlp.up_proj", config.intermediate, hidden, layer.ffn_up) ||
            !read_matrix(prefix + "mlp.down_proj", hidden, config.intermediate, layer.ffn_down))) {
            return false;
        }
        const size_t base = static_cast<size_t>(i * 4 * hidden);
        layer.input_norm = std::span<const float>(norm_base + base, static_cast<size_t>(hidden));
        layer.post_attention_norm =
            std::span<const float>(norm_base + base + hidden, static_cast<size_t>(hidden));
        layer.pre_feedforward_norm =
            std::span<const float>(norm_base + base + 2 * hidden, static_cast<size_t>(hidden));
        layer.post_feedforward_norm =
            std::span<const float>(norm_base + base + 3 * hidden, static_cast<size_t>(hidden));
        if (pclq_cache.empty() && (!read_norm(prefix + "input_layernorm.weight", norm_base + base) ||
            !read_norm(prefix + "post_attention_layernorm.weight", norm_base + base + hidden) ||
            !read_norm(prefix + "pre_feedforward_layernorm.weight", norm_base + base + 2 * hidden) ||
            !read_norm(prefix + "post_feedforward_layernorm.weight",
                       norm_base + base + 3 * hidden))) {
            return false;
        }
    }

    if (stats != nullptr) *stats = local_stats;
    if (!weights.validate(error)) return false;
    (void)groups;
    return true;
}

} // namespace uka::glimmer
