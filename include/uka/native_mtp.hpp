#pragma once

#include "uka/gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace uka {

struct StandaloneMtpRequirement {
    const char* name;
    TensorType type;
    std::vector<uint64_t> dims; // GGUF order, contiguous dimension first

    bool matches(const GgufTensor& t) const {
        if (!t.ptr || t.type != type || t.ndims != dims.size()) return false;
        const auto spec = quant_spec(type);
        if (!dims[0] || dims[0] % spec.block_elems) return false;
        uint64_t bytes = spec.block_bytes;
        for (size_t i = 0; i < dims.size(); ++i) {
            if (t.dims[i] != dims[i]) return false;
            const uint64_t n = i ? dims[i] : dims[i] / spec.block_elems;
            if (!n || bytes > UINT64_MAX / n) return false;
            bytes *= n;
        }
        return t.nbytes == bytes;
    }
};

inline std::vector<StandaloneMtpRequirement> standalone_mtp_requirements(const Qwen4ExpConfig& cfg) {
    const uint64_t H = cfg.embedding_length, C = cfg.hc_count, D = H * C, R = cfg.hc_low_rank;
    const uint64_t L = cfg.key_length, Q = cfg.head_count * L, K = cfg.head_count_kv * L;
    const uint64_t E = cfg.expert_count, F = cfg.expert_ffn_length;
    return {
        {"mtp.pre_fc_norm_embedding.weight", TensorType::F32, {H}},
        {"mtp.pre_fc_norm_hidden.weight", TensorType::F32, {D}},
        {"mtp.fc_embedding.weight", TensorType::BF16, {H, H}},
        {"mtp.fc_hidden.weight", TensorType::BF16, {H, H}},
        {"mtp.layers.0.attn_hyper_connection.hc_norm.weight", TensorType::F32, {D}},
        {"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", TensorType::BF16, {D, R}},
        {"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", TensorType::BF16, {R, D}},
        {"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", TensorType::BF16, {D, C}},
        {"mtp.layers.0.self_attn.q_proj.weight", TensorType::BF16, {H, 2 * Q}},
        {"mtp.layers.0.self_attn.k_proj.weight", TensorType::BF16, {H, K}},
        {"mtp.layers.0.self_attn.v_proj.weight", TensorType::BF16, {H, K}},
        {"mtp.layers.0.self_attn.o_proj.weight", TensorType::BF16, {Q, H}},
        {"mtp.layers.0.self_attn.q_norm.weight", TensorType::F32, {L}},
        {"mtp.layers.0.self_attn.k_norm.weight", TensorType::F32, {L}},
        {"mtp.layers.0.mlp_hyper_connection.hc_norm.weight", TensorType::F32, {D}},
        {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", TensorType::BF16, {D, R}},
        {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", TensorType::BF16, {R, D}},
        {"mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", TensorType::BF16, {D, C}},
        {"mtp.layers.0.mlp.gate.weight", TensorType::BF16, {H, E}},
        {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", TensorType::BF16, {H, F}},
        {"mtp.layers.0.mlp.shared_expert.up_proj.weight", TensorType::BF16, {H, F}},
        {"mtp.layers.0.mlp.shared_expert.down_proj.weight", TensorType::BF16, {F, H}},
        {"mtp.layers.0.mlp.shared_expert_gate.weight", TensorType::BF16, {H}},
        {"mtp.layers.0.mlp.experts.gate_up_proj", TensorType::Q2_0, {H, 2 * F, E}},
        {"mtp.layers.0.mlp.experts.down_proj", TensorType::Q2_0, {F, H, E}},
        {"mtp.hyper_connection_mixer.hc_norm.weight", TensorType::F32, {D}},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", TensorType::BF16, {D, R}},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", TensorType::BF16, {R, D}},
    };
}

inline bool has_nextn_projection(const GgufModel& m) {
    return m.find("blk." + std::to_string(m.config().block_count) + ".nextn.eh_proj.weight");
}

inline bool audit_standalone_mtp(const GgufModel& m, const Qwen4ExpConfig& target, std::string& err) {
    if (target.hc_count != 4) {
        err = "standalone MTP requires four HC streams";
        return false;
    }
    for (const auto& req : standalone_mtp_requirements(target)) {
        const auto* t = m.find(req.name);
        if (!t || !req.matches(*t)) {
            err = std::string("missing or incompatible standalone MTP tensor: ") + req.name;
            return false;
        }
    }
    return true;
}

// CPU-only description of the embedded qwen4exp NextN/MTP tail.  The GGUF
// stores the draft as one additional trunk-shaped full-attention block at
// layer `block_count` (blk.40 on Qwen4-35B-A3B), plus its input combiner and
// output hyper-connection mixer below `blk.N.nextn.*`.
struct EmbeddedMtpRequirement {
    std::string name;
    uint32_t ndims = 0;
    uint64_t ne0 = 1;
    uint64_t ne1 = 1;
    uint64_t ne2 = 1;
};

struct EmbeddedMtpAudit {
    uint32_t layer = 0;
    uint32_t hidden = 0;
    uint32_t hc_streams = 0;
    uint32_t hc_width = 0;
    uint32_t hc_low_rank = 0;
    uint32_t experts = 0;
    uint32_t experts_per_token = 0;
    uint32_t expert_ffn = 0;
    uint64_t logical_tensor_bytes = 0;
    bool has_sparse_indexer = false;
    std::vector<EmbeddedMtpRequirement> requirements;
};

inline std::vector<EmbeddedMtpRequirement> embedded_mtp_requirements(const Qwen4ExpConfig& cfg) {
    const uint32_t l = cfg.block_count;
    const uint64_t H = cfg.embedding_length;
    const uint64_t hc_dim = cfg.hc_dim();
    const uint64_t hc_lr = cfg.hc_low_rank;
    const uint64_t hc = cfg.hc_count;
    const uint64_t q_rows = uint64_t(cfg.head_count) * 2 * cfg.key_length;
    const uint64_t kv_rows = uint64_t(cfg.head_count_kv) * cfg.key_length;
    const uint64_t attn_in = uint64_t(cfg.head_count) * cfg.key_length;
    const uint64_t experts = cfg.expert_count;
    const uint64_t ffn = cfg.expert_ffn_length;
    const std::string p = "blk." + std::to_string(l) + ".";

    return {
        {p + "nextn.eh_proj.weight",       2, 2 * H,  H,      1},
        {p + "nextn.enorm.weight",         1, H,      1,      1},
        {p + "nextn.hnorm.weight",         1, hc_dim, 1,      1},
        {p + "nextn.hc_head_norm.weight",  1, hc_dim, 1,      1},
        {p + "nextn.hc_head_down.weight",  2, hc_dim, hc_lr,  1},
        {p + "nextn.hc_head_up.weight",    2, hc_lr,  hc_dim, 1},

        {p + "hc_attn_norm.weight",        1, hc_dim, 1,      1},
        {p + "hc_attn_down.weight",        2, hc_dim, hc_lr,  1},
        {p + "hc_attn_up.weight",          2, hc_lr,  hc_dim, 1},
        {p + "hc_attn_inject.weight",      2, hc_dim, hc,     1},
        {p + "attn_q.weight",              2, H,      q_rows, 1},
        {p + "attn_k.weight",              2, H,      kv_rows,1},
        {p + "attn_v.weight",              2, H,      kv_rows,1},
        {p + "attn_output.weight",         2, attn_in,H,      1},
        {p + "attn_q_norm.weight",         1, cfg.key_length, 1, 1},
        {p + "attn_k_norm.weight",         1, cfg.key_length, 1, 1},

        {p + "hc_ffn_norm.weight",         1, hc_dim, 1,      1},
        {p + "hc_ffn_down.weight",         2, hc_dim, hc_lr,  1},
        {p + "hc_ffn_up.weight",           2, hc_lr,  hc_dim, 1},
        {p + "hc_ffn_inject.weight",       2, hc_dim, hc,     1},
        {p + "ffn_gate_inp.weight",        2, H,      experts,1},
        {p + "ffn_gate_inp_shexp.weight",  1, H,      1,      1},
        {p + "ffn_gate_shexp.weight",      2, H,      ffn,    1},
        {p + "ffn_up_shexp.weight",        2, H,      ffn,    1},
        {p + "ffn_down_shexp.weight",      2, ffn,    H,      1},
        {p + "ffn_gate_exps.weight",       3, H,      ffn,    experts},
        {p + "ffn_up_exps.weight",         3, H,      ffn,    experts},
        {p + "ffn_down_exps.weight",       3, ffn,    H,      experts},
    };
}

inline bool embedded_mtp_type_supported(TensorType type) {
    switch (type) {
        case TensorType::F32:
        case TensorType::BF16:
        case TensorType::Q8_0:
        case TensorType::Q4_K:
        case TensorType::Q5_1:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
            return true;
        default:
            return false;
    }
}

inline bool audit_embedded_mtp(const GgufModel& model, EmbeddedMtpAudit& out, std::string& err) {
    const Qwen4ExpConfig& cfg = model.config();
    auto fail = [&](const std::string& msg) { err = msg; return false; };
    if (cfg.nextn_predict_layers != 1 || cfg.raw_block_count != cfg.block_count + 1) {
        return fail("embedded MTP requires exactly one NextN tail layer");
    }
    if (cfg.block_count == 0 || cfg.embedding_length == 0 || cfg.hc_count == 0 ||
        cfg.expert_count == 0 || cfg.expert_ffn_length == 0) {
        return fail("embedded MTP geometry is incomplete");
    }

    out = {};
    out.layer = cfg.block_count;
    out.hidden = cfg.embedding_length;
    out.hc_streams = cfg.hc_count;
    out.hc_width = static_cast<uint32_t>(cfg.hc_dim());
    out.hc_low_rank = cfg.hc_low_rank;
    out.experts = cfg.expert_count;
    out.experts_per_token = cfg.expert_used_count;
    out.expert_ffn = cfg.expert_ffn_length;
    out.requirements = embedded_mtp_requirements(cfg);

    for (const EmbeddedMtpRequirement& req : out.requirements) {
        const GgufTensor* t = model.find(req.name);
        if (!t) return fail("embedded MTP missing tensor: " + req.name);
        if (t->ndims != req.ndims || t->dims[0] != req.ne0 ||
            (req.ndims >= 2 && t->dims[1] != req.ne1) ||
            (req.ndims >= 3 && t->dims[2] != req.ne2)) {
            return fail("embedded MTP tensor has unexpected shape: " + req.name);
        }
        if (!embedded_mtp_type_supported(t->type)) {
            return fail(std::string("embedded MTP tensor has unsupported quantization ") +
                        quant_spec(t->type).name + ": " + req.name);
        }
        out.logical_tensor_bytes += t->nbytes;
    }

    const std::string p = "blk." + std::to_string(out.layer) + ".indexer.";
    out.has_sparse_indexer = model.find(p + "q_proj.weight") && model.find(p + "k_proj.weight") &&
                             model.find(p + "q_norm.weight") && model.find(p + "k_norm.weight");
    return true;
}

} // namespace uka
