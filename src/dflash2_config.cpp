#include "uka/dflash2_config.hpp"
#include "uka/server_json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace uka {
namespace {

std::filesystem::path checkpoint_dir(const std::string& path) {
    std::filesystem::path p(path);
    if (p.filename() == "model.safetensors" || p.extension() == ".safetensors") return p.parent_path();
    return p;
}

std::filesystem::path safetensors_path(const std::string& path) {
    std::filesystem::path p(path);
    if (p.filename() == "model.safetensors" || p.extension() == ".safetensors") return p;
    return p / "model.safetensors";
}

bool read_file(const std::filesystem::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool json_int(const JsonVal* v, int& out) {
    if (!v || v->type != JsonVal::Number || !std::isfinite(v->nval)) return false;
    out = static_cast<int>(v->nval);
    return true;
}

bool json_float(const JsonVal* v, float& out) {
    if (!v || v->type != JsonVal::Number || !std::isfinite(v->nval)) return false;
    out = static_cast<float>(v->nval);
    return true;
}

void optional_int(const JsonVal& root, const char* key, int& dst) {
    int v = 0;
    if (json_int(root.get(key), v)) dst = v;
}

void optional_float(const JsonVal& root, const char* key, float& dst) {
    float v = 0.0f;
    if (json_float(root.get(key), v)) dst = v;
}

bool parse_shape(const JsonVal& v, DFlash2TensorInfo& out) {
    const JsonVal* shape = v.get("shape");
    if (!shape || shape->type != JsonVal::Array) return false;
    for (const JsonVal& d : shape->arr) {
        if (d.type != JsonVal::Number) return false;
        out.shape.push_back(static_cast<int64_t>(d.nval));
    }
    return true;
}

bool expect_shape(const DFlash2CheckpointAudit& audit, const char* name,
                  std::initializer_list<int64_t> shape, std::string& err) {
    const auto it = audit.tensors.find(name);
    if (it == audit.tensors.end()) {
        err = std::string("missing tensor ") + name;
        return false;
    }
    if (it->second.shape.size() != shape.size() ||
        !std::equal(it->second.shape.begin(), it->second.shape.end(), shape.begin())) {
        std::ostringstream ss;
        ss << "tensor " << name << " shape [";
        for (size_t i = 0; i < it->second.shape.size(); ++i) ss << (i ? "," : "") << it->second.shape[i];
        ss << "] does not match expected [";
        size_t i = 0;
        for (int64_t d : shape) ss << (i++ ? "," : "") << d;
        ss << "]";
        err = ss.str();
        return false;
    }
    return true;
}

} // namespace

bool load_dflash2_config(const std::string& path, DFlash2Config& out, std::string& err) {
    out = DFlash2Config{};
    const auto cfg_path = checkpoint_dir(path) / "config.json";
    std::string text;
    if (!read_file(cfg_path, text)) return true; // legacy fallback

    JsonVal root;
    JsonParser parser;
    parser.p = text.data();
    parser.end = text.data() + text.size();
    if (!parser.parse_value(root) || root.type != JsonVal::Object) {
        err = "failed to parse DFlash2 config.json: " + cfg_path.string();
        return false;
    }

    optional_int(root, "num_hidden_layers", out.num_layers);
    optional_int(root, "hidden_size", out.hidden_size);
    optional_int(root, "intermediate_size", out.intermediate_size);
    optional_int(root, "num_attention_heads", out.num_attention_heads);
    optional_int(root, "num_key_value_heads", out.num_key_value_heads);
    optional_int(root, "head_dim", out.head_dim);
    optional_int(root, "sliding_window", out.sliding_window);
    optional_int(root, "block_size", out.block_size);
    optional_int(root, "vocab_size", out.vocab_size);
    optional_int(root, "draft_vocab_size", out.draft_vocab_size);
    optional_float(root, "rms_norm_eps", out.rms_norm_eps);
    optional_float(root, "rope_theta", out.rope_theta);
    if (const JsonVal* v = root.get("is_causal"); v && v->type == JsonVal::Bool) out.causal = v->bval;
    if (const JsonVal* v = root.get("has_embed_tokens"); v && v->type == JsonVal::Bool) out.has_embed_tokens = v->bval;

    if (const JsonVal* dc = root.get("dflash_config"); dc && dc->type == JsonVal::Object) {
        optional_int(*dc, "block_size", out.block_size);
        optional_int(*dc, "mask_token_id", out.mask_token_id);
        optional_int(*dc, "selector_rank", out.selector_rank);
        optional_int(*dc, "selector_top_k", out.selector_top_k);
        optional_int(*dc, "conv_kernel_size", out.conv_kernel_size);
        optional_int(*dc, "conv_group_size", out.conv_group_size);
        if (const JsonVal* ids = dc->get("target_layer_ids"); ids && ids->type == JsonVal::Array) {
            out.target_layer_ids.clear();
            for (const JsonVal& x : ids->arr) {
                if (x.type != JsonVal::Number) {
                    err = "DFlash2 dflash_config.target_layer_ids must be numeric";
                    return false;
                }
                out.target_layer_ids.push_back(static_cast<int>(x.nval));
            }
        }
    }

    if (out.num_layers <= 0 || out.hidden_size <= 0 || out.intermediate_size <= 0 ||
        out.num_attention_heads <= 0 || out.num_key_value_heads <= 0 || out.head_dim <= 0 ||
        out.sliding_window <= 0 || out.block_size < 2 || out.block_size > 16 ||
        out.selector_rank <= 0 || out.selector_top_k != 16 || out.conv_kernel_size != 2 ||
        out.conv_group_size <= 0 || (out.hidden_size % out.conv_group_size) != 0 ||
        (out.num_attention_heads % out.num_key_value_heads) != 0 || out.target_layer_ids.empty() ||
        out.target_layer_ids.size() > 8) {
        err = "unsupported or inconsistent DFlash2 config dimensions in " + cfg_path.string();
        return false;
    }
    return true;
}

bool audit_dflash2_safetensors(const std::string& path, DFlash2CheckpointAudit& out, std::string& err) {
    out = DFlash2CheckpointAudit{};
    const auto st_path = safetensors_path(path);
    std::ifstream f(st_path, std::ios::binary);
    if (!f) {
        err = "failed to open DFlash2 safetensors: " + st_path.string();
        return false;
    }
    uint64_t len = 0;
    f.read(reinterpret_cast<char*>(&len), 8);
    if (!f || len == 0 || len > (64ull << 20)) {
        err = "corrupt DFlash2 safetensors header length";
        return false;
    }
    std::string header(len, '\0');
    f.read(header.data(), static_cast<std::streamsize>(len));
    if (!f) {
        err = "truncated DFlash2 safetensors header";
        return false;
    }
    out.header_bytes = len;

    JsonVal root;
    JsonParser parser;
    parser.p = header.data();
    parser.end = header.data() + header.size();
    if (!parser.parse_value(root) || root.type != JsonVal::Object) {
        err = "failed to parse DFlash2 safetensors JSON header";
        return false;
    }
    for (size_t i = 0; i < root.obj_keys.size(); ++i) {
        const std::string& name = root.obj_keys[i];
        const JsonVal& tv = root.obj_vals[i];
        if (name == "__metadata__") continue;
        DFlash2TensorInfo info;
        if (const JsonVal* dt = tv.get("dtype"); dt && dt->type == JsonVal::String) info.dtype = dt->sval;
        if (!parse_shape(tv, info)) {
            err = "invalid safetensors shape for " + name;
            return false;
        }
        if (const JsonVal* off = tv.get("data_offsets"); off && off->type == JsonVal::Array && off->arr.size() == 2) {
            info.offset_begin = static_cast<uint64_t>(off->arr[0].nval);
            info.offset_end   = static_cast<uint64_t>(off->arr[1].nval);
        }
        out.tensors.emplace(name, std::move(info));
    }
    out.tensor_count = out.tensors.size();
    out.selector_present = out.tensors.count("candidate_selector.hidden_projection.weight") != 0 &&
                           out.tensors.count("candidate_selector.predecessor_codebook") != 0 &&
                           out.tensors.count("candidate_selector.successor_codebook") != 0;
    return true;
}

bool validate_dflash2_checkpoint(const DFlash2Config& cfg, const DFlash2CheckpointAudit& audit, std::string& err) {
    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t q = int64_t(cfg.num_attention_heads) * cfg.head_dim;
    const int64_t kv = int64_t(cfg.num_key_value_heads) * cfg.head_dim;
    const int64_t cw = cfg.conv_width();
    const int64_t taps = cfg.tap_count();
    if (!expect_shape(audit, "fc.weight", {H, taps * H}, err) ||
        !expect_shape(audit, "hidden_norm.weight", {H}, err) ||
        !expect_shape(audit, "norm.weight", {H}, err)) return false;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!expect_shape(audit, (p + "input_layernorm.weight").c_str(), {H}, err) ||
            !expect_shape(audit, (p + "attention_conv.base_kernel").c_str(), {2, 2, H}, err) ||
            !expect_shape(audit, (p + "attention_conv.kernel_projection.weight").c_str(), {cw, H}, err) ||
            !expect_shape(audit, (p + "self_attn.q_proj.weight").c_str(), {q, H}, err) ||
            !expect_shape(audit, (p + "self_attn.k_proj.weight").c_str(), {kv, H}, err) ||
            !expect_shape(audit, (p + "self_attn.v_proj.weight").c_str(), {kv, H}, err) ||
            !expect_shape(audit, (p + "self_attn.q_norm.weight").c_str(), {cfg.head_dim}, err) ||
            !expect_shape(audit, (p + "self_attn.k_norm.weight").c_str(), {cfg.head_dim}, err) ||
            !expect_shape(audit, (p + "self_attn.o_proj.weight").c_str(), {H, q}, err) ||
            !expect_shape(audit, (p + "post_attention_layernorm.weight").c_str(), {H}, err) ||
            !expect_shape(audit, (p + "mlp_conv.base_kernel").c_str(), {2, 2, H}, err) ||
            !expect_shape(audit, (p + "mlp_conv.kernel_projection.weight").c_str(), {cw, H}, err) ||
            !expect_shape(audit, (p + "mlp.gate_proj.weight").c_str(), {I, H}, err) ||
            !expect_shape(audit, (p + "mlp.up_proj.weight").c_str(), {I, H}, err) ||
            !expect_shape(audit, (p + "mlp.down_proj.weight").c_str(), {H, I}, err)) return false;
    }
    if (audit.selector_present &&
        (!expect_shape(audit, "candidate_selector.hidden_projection.weight", {cfg.selector_rank, H}, err) ||
         !expect_shape(audit, "candidate_selector.predecessor_codebook", {cfg.vocab_size, cfg.selector_rank}, err) ||
         !expect_shape(audit, "candidate_selector.successor_codebook", {cfg.vocab_size, cfg.selector_rank}, err))) return false;
    return true;
}

int dflash2_tap_slot_for_layer(const DFlash2Config& cfg, int layer_idx) {
    for (int i = 0; i < cfg.tap_count(); ++i) {
        if (cfg.target_layer_ids[size_t(i)] == layer_idx) return i;
    }
    return -1;
}

std::string dflash2_config_summary(const DFlash2Config& cfg) {
    std::ostringstream ss;
    ss << "H=" << cfg.hidden_size << " layers=" << cfg.num_layers
       << " heads=" << cfg.num_attention_heads << '/' << cfg.num_key_value_heads
       << " hd=" << cfg.head_dim << " inter=" << cfg.intermediate_size
       << " block=" << cfg.block_size << (cfg.causal ? " causal" : " non-causal")
       << " taps=[";
    for (size_t i = 0; i < cfg.target_layer_ids.size(); ++i) {
        ss << (i ? "," : "") << cfg.target_layer_ids[i];
    }
    ss << "]";
    return ss.str();
}

} // namespace uka
