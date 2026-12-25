#include "uka/gguf.hpp"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <json-c/json.h>
#include <memory>
#include <numbers>
#include <type_traits>

namespace uka {

RopeParams RopeConfig::rope_params() const {
    RopeParams p(rope_freq_base);
    if (!yarn) return p;
    // YaRN correction bounds are pair indices, rounded outwards.
    auto correction = [&](double beta) {
        return rope_dim * std::log(original_context / (2 * std::numbers::pi * beta))
               / (2 * std::log(double(rope_freq_base)));
    };
    p.low = std::max(0., std::floor(correction(beta_fast)));
    const float high = std::min(double(rope_dim - 1), std::ceil(correction(beta_slow)));
    p.width = high == p.low ? 0.001f : high - p.low;
    p.inv_factor = 1.f / factor;
    p.amplitude = attention_factor > 0 ? attention_factor : 1.f + 0.1f * mscale * std::log(factor);
    return p;
}

std::string RopeConfig::rope_tag() const {
    std::string tag = yarn ? "/rope:yarn" : "/rope:default";
    tag += ":" + std::to_string(rope_dim) + ":" + std::to_string(original_context);
    for (float v : {rope_freq_base, factor, beta_fast, beta_slow, mscale, attention_factor})
        tag += ":" + std::to_string(std::bit_cast<uint32_t>(v));
    return tag;
}

namespace {
template<class T>
bool assign_number(double x, T& dst) {
    if (!std::isfinite(x) || x < 0 || x > UINT32_MAX) return false;
    if constexpr (std::is_integral_v<T>) {
        if (std::trunc(x) != x) return false;
    }
    dst = static_cast<T>(x);
    return true;
}

using Json = json_object*;
Json field(Json obj, const char* name) {
    return json_object_object_get(obj, name);
}

bool read_json(Json root, RopeConfig& r, uint32_t head_dim, std::string& type) {
    if (auto text = field(root, "text_config")) root = text;
    if (!json_object_is_type(root, json_type_object)) return false;
    auto params = field(root, "rope_parameters");
    if (!params) params = field(root, "rope_scaling");
    if (params && !json_object_is_type(params, json_type_object)) return false;
    auto get = [&](const char* key) {
        auto v = field(params, key);
        return v ? v : field(root, key);
    };
    auto kind = get("rope_type");
    if (!kind) kind = field(params, "type");
    if (kind) {
        if (!json_object_is_type(kind, json_type_string)) return false;
        type = json_object_get_string(kind);
    }
    auto number = [&](const char* key, auto& dst) {
        auto v = get(key);
        if (!v) return true;
        if (!json_object_is_type(v, json_type_double) && !json_object_is_type(v, json_type_int))
            return false;
        return assign_number(json_object_get_double(v), dst);
    };
    float partial = 1;
    if (get("partial_rotary_factor")) {
        if (!number("partial_rotary_factor", partial) || partial > 1 ||
            !assign_number(head_dim * double(partial), r.rope_dim)) return false;
    }
    return number("rope_theta", r.rope_freq_base) && number("rope_dim", r.rope_dim)
        && number("factor", r.factor) && number("beta_fast", r.beta_fast)
        && number("beta_slow", r.beta_slow) && number("mscale", r.mscale)
        && number("attention_factor", r.attention_factor)
        && number("original_max_position_embeddings", r.original_context);
}
} // namespace

bool Qwen4ExpConfig::load_rope(const std::unordered_map<std::string, GgufMetaValue>& meta,
                               const std::string& config_path, std::string& err) {
    RopeConfig r;
    std::string type = "default";
    auto invalid = [&] {
        err = "Invalid qwen4exp RoPE/YaRN metadata (expected 64 rotary dimensions)";
        return false;
    };
    auto find = [&](const char* key) -> const GgufMetaValue* {
        auto it = meta.find(std::string("qwen4exp.rope.") + key);
        return it == meta.end() ? nullptr : &it->second;
    };
    auto read = [&](const char* key, auto& dst) {
        auto v = find(key);
        if (!v) return true;
        double x;
        if (auto f = std::get_if<double>(v)) x = *f;
        else if (auto u = std::get_if<uint64_t>(v)) x = *u;
        else if (auto i = std::get_if<int64_t>(v)) x = *i;
        else return false;
        return assign_number(x, dst);
    };
    if (auto kind = find("scaling.type")) {
        auto s = std::get_if<std::string>(kind);
        if (!s) return invalid();
        type = *s;
    }
    if (!read("dimension_count", r.rope_dim) || !read("freq_base", r.rope_freq_base)
        || !read("scaling.factor", r.factor) || !read("scaling.original_context_length", r.original_context)
        || !read("scaling.beta_fast", r.beta_fast) || !read("scaling.beta_slow", r.beta_slow)
        || !read("scaling.yarn_beta_fast", r.beta_fast) || !read("scaling.yarn_beta_slow", r.beta_slow)
        || !read("scaling.mscale", r.mscale) || !read("scaling.attn_factor", r.attention_factor)
        || !read("scaling.yarn_attn_factor", r.attention_factor))
        return invalid();

    // Both families use qwen4exp. Only Flash Next accepts the HF long-context override.
    const bool flash = block_count == 48 && embedding_length == 2560 && expert_count == 512;
    if (!config_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(config_path, ec)) {
            std::unique_ptr<json_object, decltype(&json_object_put)> root(
                json_object_from_file(config_path.c_str()), json_object_put);
            if (!root || !read_json(root.get(), r, key_length, type)) return invalid();
        } else if (ec) return invalid();
    }
    // Each wave rotates two 32-lane blocks, including in the INT8 KV path.
    if (r.rope_dim != 64 || r.rope_freq_base <= 1) return invalid();
    if (type != "yarn" && type != "default" && type != "none") return invalid();
    if (flash && type == "yarn") {
        if (!r.original_context || r.factor <= 1 || r.beta_slow <= 0 || r.beta_fast <= r.beta_slow
            || r.mscale <= 0) return invalid();
        r.yarn = true;
    } else {
        const float theta = r.rope_freq_base;
        r = {};
        r.rope_freq_base = theta;
    }
    static_cast<RopeConfig&>(*this) = r;
    return true;
}

} // namespace uka
