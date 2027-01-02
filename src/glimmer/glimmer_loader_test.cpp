// Canonical SafeTensors loader test for the packed INT4 release.
//
// The test builds a real checkpoint on disk (config.json, a language shard with
// canonical tensor names and payload bytes, a vision-only shard, and the shard
// index) from the deterministic synthetic model, loads it back through
// load_glimmer_config / load_glimmer_weights, and requires the loaded weights to
// reproduce the in-memory model bit for bit. No weight file is downloaded.

#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_graph.hpp"
#include "uka/glimmer_loader.hpp"
#include "uka/glimmer_safetensors.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>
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

void append_le64(std::string& out, uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
}

struct TensorOut {
    std::string name;
    DType dtype;
    std::vector<int64_t> shape;
    std::string payload;
};

TensorOut make_tensor(const std::string& name, DType dtype, std::vector<int64_t> shape,
                      const void* data, size_t bytes) {
    TensorOut out;
    out.name = name;
    out.dtype = dtype;
    out.shape = std::move(shape);
    out.payload.assign(static_cast<const char*>(data), bytes);
    return out;
}

std::string make_header_json(const std::vector<TensorOut>& tensors) {
    std::string json = "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t cursor = 0;
    for (const TensorOut& tensor : tensors) {
        json += ",\"" + tensor.name + "\":{\"dtype\":\"";
        json += dtype_name(tensor.dtype);
        json += "\",\"shape\":[";
        for (size_t i = 0; i < tensor.shape.size(); ++i) {
            if (i) json += ",";
            json += std::to_string(tensor.shape[i]);
        }
        json += "],\"data_offsets\":[" + std::to_string(cursor) + "," +
                std::to_string(cursor + tensor.payload.size()) + "]}";
        cursor += tensor.payload.size();
    }
    json += "}";
    return json;
}

bool write_shard(const std::filesystem::path& path, const std::vector<TensorOut>& tensors,
                 std::string& error) {
    const std::string json = make_header_json(tensors);
    std::string blob;
    append_le64(blob, json.size());
    blob += json;
    for (const TensorOut& tensor : tensors) blob += tensor.payload;
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot create " + path.string();
        return false;
    }
    file.write(blob.data(), static_cast<std::streamsize>(blob.size()));
    return static_cast<bool>(file);
}

bool write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream file(path, std::ios::binary);
    if (!file) return false;
    file << text;
    return static_cast<bool>(file);
}

std::string config_json(const GlimmerConfig& cfg) {
    std::string layer_types = "[";
    for (int64_t i = 0; i < cfg.layers; ++i) {
        if (i) layer_types += ",";
        layer_types += cfg.global_layer(i) ? "\"full_attention\"" : "\"sliding_attention\"";
    }
    layer_types += "]";
    std::string json = "{\"text_config\":{";
    json += "\"hidden_size\":" + std::to_string(cfg.hidden);
    json += ",\"intermediate_size\":" + std::to_string(cfg.intermediate);
    json += ",\"num_hidden_layers\":" + std::to_string(cfg.layers);
    json += ",\"num_attention_heads\":" + std::to_string(cfg.q_heads);
    json += ",\"num_key_value_heads\":" + std::to_string(cfg.kv_heads);
    json += ",\"head_dim\":" + std::to_string(cfg.head_dim);
    json += ",\"vocab_size\":" + std::to_string(cfg.vocab);
    json += ",\"sliding_window\":" + std::to_string(cfg.sliding_window);
    json += ",\"slack_rows\":" + std::to_string(cfg.slack_rows);
    json += ",\"rope_theta\":" + std::to_string(cfg.rope_theta);
    json += ",\"rms_norm_eps\":1e-05";
    json += ",\"post_norm_eps\":1e-08";
    json += ",\"qk_scale_factor\":3.87";
    json += ",\"output_multiplier\":0.19611613513818404";
    json += ",\"final_logit_softcapping\":20.0";
    json += ",\"global_kv_group_size\":" + std::to_string(cfg.global_kv_group);
    json += ",\"tie_word_embeddings\":false";
    json += ",\"layer_types\":" + layer_types;
    json += "}}";
    return json;
}

void add_matrix(std::vector<TensorOut>& tensors, const std::string& base, const FractionalMatrix& m) {
    tensors.push_back(make_tensor(base + ".weight_packed", DType::kU8, {m.rows, m.cols / 2},
                                  m.packed.data(), m.packed.size()));
    tensors.push_back(make_tensor(base + ".weight_scale", DType::kF16, {m.rows, m.groups()},
                                  m.scale_bits.data(), m.scale_bits.size() * sizeof(uint16_t)));
    tensors.push_back(make_tensor(base + ".weight_offset", DType::kF16, {m.rows, m.groups()},
                                  m.offset_bits.data(), m.offset_bits.size() * sizeof(uint16_t)));
}

void add_norm(std::vector<TensorOut>& tensors, const std::string& name, std::span<const float> w) {
    std::vector<uint16_t> bits(w.size());
    for (size_t i = 0; i < w.size(); ++i) bits[i] = f32_to_bf16_bits(w[i]);
    tensors.push_back(make_tensor(name, DType::kBF16, {static_cast<int64_t>(w.size())}, bits.data(),
                                  bits.size() * sizeof(uint16_t)));
}

std::vector<TensorOut> language_tensors(const GlimmerWeights& weights) {
    std::vector<TensorOut> tensors;
    add_matrix(tensors, "model.language_model.embed_tokens", weights.embed_tokens);
    add_matrix(tensors, "lm_head", weights.lm_head);
    add_norm(tensors, "model.language_model.norm.weight", weights.final_norm);
    for (size_t i = 0; i < weights.layers.size(); ++i) {
        const GlimmerLayerWeights& layer = weights.layers[i];
        const std::string prefix = "model.language_model.layers." + std::to_string(i) + ".";
        add_matrix(tensors, prefix + "self_attn.q_proj", layer.q_proj);
        add_matrix(tensors, prefix + "self_attn.k_proj", layer.k_proj);
        add_matrix(tensors, prefix + "self_attn.v_proj", layer.v_proj);
        add_matrix(tensors, prefix + "self_attn.gate_proj", layer.gate_proj);
        add_matrix(tensors, prefix + "self_attn.o_proj", layer.o_proj);
        add_matrix(tensors, prefix + "mlp.gate_proj", layer.ffn_gate);
        add_matrix(tensors, prefix + "mlp.up_proj", layer.ffn_up);
        add_matrix(tensors, prefix + "mlp.down_proj", layer.ffn_down);
        add_norm(tensors, prefix + "input_layernorm.weight", layer.input_norm);
        add_norm(tensors, prefix + "post_attention_layernorm.weight", layer.post_attention_norm);
        add_norm(tensors, prefix + "pre_feedforward_layernorm.weight", layer.pre_feedforward_norm);
        add_norm(tensors, prefix + "post_feedforward_layernorm.weight", layer.post_feedforward_norm);
    }
    return tensors;
}

std::vector<TensorOut> vision_tensors() {
    std::vector<TensorOut> tensors;
    const std::vector<uint8_t> packed(64, 0x31);
    const std::vector<uint16_t> params(4, f32_to_f16_bits(0.5f));
    tensors.push_back(make_tensor("model.vision_tower.blocks.0.attn.q_proj.weight_packed",
                                  DType::kU8, {8, 8}, packed.data(), 64));
    tensors.push_back(make_tensor("model.vision_tower.blocks.0.attn.q_proj.weight_scale", DType::kF16,
                                  {8, 2}, params.data(), params.size() * sizeof(uint16_t)));
    return tensors;
}

bool same_matrix(const FractionalMatrix& a, const FractionalMatrix& b) {
    return a.rows == b.rows && a.cols == b.cols && a.packed.size() == b.packed.size() &&
           std::memcmp(a.packed.data(), b.packed.data(), a.packed.size()) == 0 &&
           a.scale_bits.size() == b.scale_bits.size() &&
           std::memcmp(a.scale_bits.data(), b.scale_bits.data(),
                       a.scale_bits.size() * sizeof(uint16_t)) == 0 &&
           a.offset_bits.size() == b.offset_bits.size() &&
           std::memcmp(a.offset_bits.data(), b.offset_bits.data(),
                       a.offset_bits.size() * sizeof(uint16_t)) == 0;
}

bool same_norm(std::span<const float> expect, std::span<const float> loaded) {
    if (expect.size() != loaded.size()) return false;
    for (size_t i = 0; i < expect.size(); ++i) {
        if (expect[i] != loaded[i]) {
            std::printf("  norm[%zu] expect %.9g got %.9g\n", i, expect[i], loaded[i]);
            return false;
        }
    }
    return true;
}

// The container stores norms as BF16, so the reference for a round trip is the
// BF16-rounded copy of the synthetic model, not the unrounded one.
GlimmerWeights bf16_norms(const GlimmerWeights& src) {
    // GlimmerWeights is not copyable (it owns matrix storage); the copies below
    // keep pointing into `src`, which outlives the returned view.
    GlimmerWeights out;
    out.config = src.config;
    out.embed_tokens = src.embed_tokens;
    out.lm_head = src.lm_head;
    out.layers = src.layers;
    out.owned_norms.resize(src.owned_norms.size());
    for (size_t i = 0; i < src.owned_norms.size(); ++i) {
        out.owned_norms[i] = bf16_bits_to_f32(f32_to_bf16_bits(src.owned_norms[i]));
    }
    const float* base = src.owned_norms.data();
    const float* dst = out.owned_norms.data();
    const auto remap = [&](std::span<const float> span) {
        return std::span<const float>(dst + (span.data() - base), span.size());
    };
    out.final_norm = remap(src.final_norm);
    for (size_t i = 0; i < out.layers.size(); ++i) {
        out.layers[i].input_norm = remap(src.layers[i].input_norm);
        out.layers[i].post_attention_norm = remap(src.layers[i].post_attention_norm);
        out.layers[i].pre_feedforward_norm = remap(src.layers[i].pre_feedforward_norm);
        out.layers[i].post_feedforward_norm = remap(src.layers[i].post_feedforward_norm);
    }
    return out;
}

int run() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("uka-glimmer-loader-" + std::to_string(static_cast<long long>(::getpid())));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::printf("FAIL cannot create %s\n", dir.string().c_str());
        return 1;
    }

    GlimmerConfig cfg = synthetic_glimmer_config();
    cfg.layers = 2;
    const GlimmerWeights synthetic = make_synthetic_glimmer_weights(cfg, 4242);
    const GlimmerWeights original = bf16_norms(synthetic);

    std::string error;
    const std::vector<TensorOut> language = language_tensors(original);
    check(write_shard(dir / "model-00001-of-00002.safetensors", language, error),
          "write language shard: " + error);
    check(write_shard(dir / "model-00002-of-00002.safetensors", vision_tensors(), error),
          "write vision shard: " + error);

    std::string index = "{\"metadata\":{\"total_size\":1},\"weight_map\":{";
    bool first = true;
    for (const TensorOut& tensor : language) {
        if (!first) index += ",";
        first = false;
        index += "\"" + tensor.name + "\":\"model-00001-of-00002.safetensors\"";
    }
    index += ",\"model.vision_tower.blocks.0.attn.q_proj.weight_packed\":\"model-00002-of-00002.safetensors\"";
    index += "}}";
    check(write_text(dir / "model.safetensors.index.json", index), "write index");
    check(write_text(dir / "config.json", config_json(cfg)), "write config.json");

    GlimmerConfig loaded_cfg;
    check(load_glimmer_config(dir, loaded_cfg, error), "load config: " + error);
    check(loaded_cfg.hidden == cfg.hidden && loaded_cfg.layers == cfg.layers &&
              loaded_cfg.vocab == cfg.vocab && loaded_cfg.sliding_window == cfg.sliding_window &&
              loaded_cfg.slack_rows == cfg.slack_rows &&
              loaded_cfg.rope_theta == cfg.rope_theta && loaded_cfg.q_heads == cfg.q_heads &&
              loaded_cfg.kv_heads == cfg.kv_heads && loaded_cfg.head_dim == cfg.head_dim &&
              loaded_cfg.global_kv_group == cfg.global_kv_group,
          "loaded config matches the written text_config");
    check(loaded_cfg.output_multiplier == cfg.output_multiplier &&
              loaded_cfg.logit_softcap == cfg.logit_softcap && loaded_cfg.qk_scale == cfg.qk_scale,
          "loaded config keeps the canonical scalars");

    GlimmerWeights loaded;
    GlimmerLoadStats stats;
    check(load_glimmer_weights(dir, loaded_cfg, loaded, error, &stats), "load weights: " + error);
    check(stats.vision_shards_skipped == 1, "vision-only shard skipped without reading payload");
    check(stats.shards_read == 1, "exactly one language shard read");
    check(stats.matrices == 2 + 8 * cfg.layers, "matrix count matches");
    check(stats.norms == 1 + 4 * cfg.layers, "norm count matches");
    check(loaded.validate(error), "loaded weights validate: " + error);

    check(same_matrix(loaded.embed_tokens, original.embed_tokens), "embed_tokens round trip");
    check(same_matrix(loaded.lm_head, original.lm_head), "lm_head round trip");
    check(same_norm(loaded.final_norm, original.final_norm), "final norm round trip");
    for (size_t i = 0; i < original.layers.size(); ++i) {
        const GlimmerLayerWeights& a = original.layers[i];
        const GlimmerLayerWeights& b = loaded.layers[i];
        const std::string tag = "layer " + std::to_string(i);
        check(a.global == b.global, tag + " layer type");
        check(same_matrix(b.q_proj, a.q_proj) && same_matrix(b.k_proj, a.k_proj) &&
                  same_matrix(b.v_proj, a.v_proj) && same_matrix(b.gate_proj, a.gate_proj) &&
                  same_matrix(b.o_proj, a.o_proj),
              tag + " attention matrices round trip");
        check(same_matrix(b.ffn_gate, a.ffn_gate) && same_matrix(b.ffn_up, a.ffn_up) &&
                  same_matrix(b.ffn_down, a.ffn_down),
              tag + " mlp matrices round trip");
        check(same_norm(b.input_norm, a.input_norm) &&
                  same_norm(b.post_attention_norm, a.post_attention_norm) &&
                  same_norm(b.pre_feedforward_norm, a.pre_feedforward_norm) &&
                  same_norm(b.post_feedforward_norm, a.post_feedforward_norm),
              tag + " norms round trip");
    }

    // The loaded checkpoint must drive the graph to the same logits as the
    // in-memory model it was written from.
    GlimmerKvCache cache_a;
    GlimmerKvCache cache_b;
    check(cache_a.init(cfg, 16, error) && cache_b.init(cfg, 16, error), "caches init");
    const std::vector<int32_t> tokens{7, 11, 13};
    std::vector<float> logits_a(tokens.size() * static_cast<size_t>(cfg.vocab), 0.0f);
    std::vector<float> logits_b(tokens.size() * static_cast<size_t>(cfg.vocab), 0.0f);
    check(glimmer_forward_cpu(original, cache_a, tokens, 0, logits_a, error), "forward in-memory");
    check(glimmer_forward_cpu(loaded, cache_b, tokens, 0, logits_b, error), "forward loaded");
    check(logits_a == logits_b, "loaded checkpoint reproduces the in-memory logits");

    GlimmerWeights invalid_cache;
    check(!load_glimmer_weights(dir, loaded_cfg, invalid_cache, error, nullptr, dir / "missing"),
          "missing PCLQ cache cannot silently use the INT4 decoder");
    loaded.pclq_cache = "gpu-only";
    check(!glimmer_forward_cpu(loaded, cache_b, tokens, 0, logits_b, error) &&
              error.find("HIP") != std::string::npos,
          "CPU reference refuses PCLQ weights");
    check(!load_glimmer_weights(dir, loaded_cfg, invalid_cache, error, nullptr, {}, dir),
          "INT4 shards cannot substitute for BF16 boundaries");
    const auto boundaries = dir / "boundaries";
    std::filesystem::create_directories(boundaries);
    std::vector<TensorOut> tensors;
    std::vector<uint16_t> bits(size_t(cfg.vocab) * cfg.hidden, f32_to_bf16_bits(0.5f));
    for (const auto* name : {"lm_head.weight", "model.language_model.embed_tokens.weight"})
        tensors.push_back(make_tensor(name, DType::kBF16, {cfg.vocab, cfg.hidden}, bits.data(),
                                      bits.size() * sizeof(uint16_t)));
    std::vector<float> final(cfg.hidden, 0.75f);
    add_norm(tensors, "model.language_model.norm.weight", final);
    add_norm(tensors, "model.language_model.layers.0.input_layernorm.weight", final);
    check(write_shard(boundaries / "boundary.safetensors", tensors, error), "write BF16 fixture");
    GlimmerWeights mixed_weights;
    check(load_glimmer_weights(dir, loaded_cfg, mixed_weights, error, nullptr, {}, boundaries) &&
              mixed_weights.bf16_embed == bits && mixed_weights.bf16_head == bits &&
              mixed_weights.final_norm.front() == final.front() &&
              mixed_weights.layers.front().input_norm.front() == loaded.layers.front().input_norm.front(),
          "INT4 decoder keeps its layer norms and uses BF16 boundaries");
    check(!glimmer_forward_cpu(mixed_weights, cache_b, tokens, 0, logits_b, error),
          "CPU executor refuses GPU-only BF16 boundaries");
    check(!load_glimmer_weights(dir, loaded_cfg, invalid_cache, error, nullptr, dir, dir) &&
              error.find("BF16 boundary") != std::string::npos,
          "BF16 mode must not fall back to packed INT4 tensors");
    loaded.bf16_embed.resize(size_t(cfg.vocab) * cfg.hidden);
    check(!loaded.validate(error), "missing BF16 head rejected");
    loaded.bf16_head.resize(loaded.bf16_embed.size());
    check(loaded.validate(error), "complete BF16 boundaries accepted");
    loaded.bf16_head.pop_back();
    check(!loaded.validate(error), "truncated BF16 head rejected");
    loaded.pclq_cache.clear();

    // A shard that mixes vision and language tensors must be rejected, not
    // silently filtered.
    std::vector<TensorOut> mixed = language;
    const std::vector<TensorOut> vision = vision_tensors();
    mixed.push_back(vision.front());
    check(write_shard(dir / "model-00001-of-00002.safetensors", mixed, error), "rewrite mixed shard");
    GlimmerWeights rejected;
    check(!load_glimmer_weights(dir, loaded_cfg, rejected, error), "mixed shard rejected");
    check(error.find("vision") != std::string::npos, "mixed shard error names the vision tensor");

    // A missing language tensor is an error, not a zero fill.
    check(write_shard(dir / "model-00001-of-00002.safetensors",
                      std::vector<TensorOut>(language.begin() + 1, language.end()), error),
          "rewrite incomplete shard");
    check(!load_glimmer_weights(dir, loaded_cfg, rejected, error), "missing tensor rejected");

    // layer_types that contradicts the 3-sliding / 1-global pattern is refused.
    std::string bad = config_json(cfg);
    const size_t pos = bad.find("\"sliding_attention\"");
    if (pos != std::string::npos) bad.replace(pos, 19, "\"full_attention\"");
    check(write_text(dir / "config.json", bad), "rewrite contradictory config.json");
    check(!load_glimmer_config(dir, loaded_cfg, error), "contradictory layer_types rejected");

    std::filesystem::remove_all(dir, ec);
    return g_failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    const int rc = run();
    if (rc == 0) std::printf("glimmer loader: all checks passed\n");
    else std::printf("%d check(s) failed\n", g_failures);
    return rc;
}
