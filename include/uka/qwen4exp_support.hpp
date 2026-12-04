#pragma once

#include "uka/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace uka {

inline bool validate_qwen4exp_config(const Qwen4ExpConfig& cfg, std::string& err) {
    auto fail = [&](const char* msg) { err = msg; return false; };
    if (cfg.architecture != "qwen4exp") return fail("architecture is not qwen4exp");
    if (cfg.block_count == 0 || cfg.block_count > cfg.raw_block_count) return fail("invalid trunk block count");
    if (cfg.nextn_predict_layers != cfg.raw_block_count - cfg.block_count) return fail("NextN/trunk layer accounting mismatch");
    if (cfg.embedding_length == 0 || cfg.vocab_size == 0 || cfg.full_attention_interval == 0) return fail("missing core geometry");
    if (cfg.head_count == 0 || cfg.head_count_kv == 0 || cfg.key_length == 0 || cfg.value_length == 0) return fail("missing QSA geometry");
    if (cfg.expert_count == 0 || cfg.expert_used_count == 0 || cfg.expert_used_count > cfg.expert_count) return fail("invalid MoE routing geometry");
    if (cfg.expert_ffn_length == 0 || cfg.shared_ffn_length == 0) return fail("invalid MoE FFN geometry");
    if (cfg.ssm_state_size == 0 || cfg.ssm_group_count == 0 || cfg.ssm_time_step_rank == 0) return fail("missing GDN geometry");
    if (cfg.ssm_inner_size != cfg.ssm_state_size * cfg.ssm_time_step_rank) return fail("GDN inner size does not equal V heads times head dim");
    if (cfg.gdn_qkv_width() != uint64_t(2) * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size) return fail("GDN QKV width mismatch");
    if (cfg.hc_count < 2 || cfg.hc_low_rank == 0) return fail("invalid hyper-connection geometry");
    if (cfg.indexer_head_count == 0 || cfg.indexer_key_length == 0 || cfg.indexer_top_k == 0) return fail("missing QSA indexer geometry");
    if (!cfg.ple_layers.empty()) {
        const uint32_t heads = cfg.ple_head_count();
        if (heads == 0 || cfg.ple_embd_len == 0) return fail("invalid PLE head geometry");
        if (uint64_t(heads) * cfg.ple_embd_len != cfg.embedding_length) return fail("PLE width does not cover hidden size");
        if (cfg.ple_layer_multipliers.size() < cfg.ple_ngram_size ||
            cfg.ple_head_offsets.size() < heads || cfg.ple_head_vocab_sizes.size() < heads) {
            return fail("truncated PLE hash tables");
        }
        for (int64_t layer : cfg.ple_layers) {
            if (layer < 0 || layer >= int64_t(cfg.block_count)) return fail("PLE layer out of trunk range");
            if (cfg.is_qsa_layer(static_cast<uint32_t>(layer))) return fail("PLE layer is not a GDN layer");
        }
    }
    return true;
}

struct Qwen4TensorFootprint {
    uint64_t dense_bytes = 0;       // attention/GDN/HC/router/shared-expert/misc layer weights
    uint64_t expert_bytes = 0;      // routed expert tensors only
    uint64_t ple_bytes = 0;         // per_layer_token_embd.weight
    uint64_t token_embd_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t other_bytes = 0;       // MTP tail and tensors not consumed by the trunk runtime

    uint64_t trunk_resident_bytes() const {
        return dense_bytes + expert_bytes + token_embd_bytes + output_bytes;
    }
};

inline Qwen4TensorFootprint footprint_gguf_tensors(const GgufModel& model) {
    Qwen4TensorFootprint out;
    for (const auto& [name, t] : model.tensors()) {
        if (t.row_view) continue; // views partition fused storage; never count them twice
        if (name == "per_layer_token_embd.weight") out.ple_bytes += t.nbytes;
        else if (name == "token_embd.weight") out.token_embd_bytes += t.nbytes;
        else if (name == "output.weight") out.output_bytes += t.nbytes;
        else if (name.find("_exps.weight") != std::string::npos) out.expert_bytes += t.nbytes;
        else if (name.rfind("blk.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            const long layer = dot == std::string::npos ? -1 : std::atol(name.c_str() + 4);
            if (layer >= 0 && uint32_t(layer) < model.config().block_count) out.dense_bytes += t.nbytes;
            else out.other_bytes += t.nbytes;
        } else {
            out.dense_bytes += t.nbytes;
        }
    }
    return out;
}

struct Qwen4PlacementOptions {
    uint64_t r9700_capacity_bytes = static_cast<uint64_t>(31.86 * 1024.0 * 1024.0 * 1024.0);
    uint64_t r9700_reserve_bytes = static_cast<uint64_t>(2.0 * 1024.0 * 1024.0 * 1024.0);
    uint64_t hot_kv_bytes = 0;
    uint64_t scratch_bytes = 0;
};

struct Qwen4PlacementPlan {
    bool all_experts_r9700 = false;
    bool ple_in_uma = true;
    uint32_t hot_experts_per_layer = 0;
    uint64_t r9700_weight_bytes = 0;
    uint64_t r9700_total_bytes = 0;
    uint64_t uma_expert_bytes = 0;
    uint64_t uma_total_bytes = 0;
    uint64_t r9700_free_bytes = 0;
};

inline Qwen4PlacementPlan plan_qwen4exp_placement(const Qwen4ExpConfig& cfg,
                                                  const Qwen4TensorFootprint& fp,
                                                  const Qwen4PlacementOptions& options = {}) {
    Qwen4PlacementPlan plan;
    const uint64_t fixed = options.r9700_reserve_bytes + options.hot_kv_bytes + options.scratch_bytes;
    const uint64_t budget = options.r9700_capacity_bytes > fixed ? options.r9700_capacity_bytes - fixed : 0;
    plan.all_experts_r9700 = fp.trunk_resident_bytes() <= budget;
    if (plan.all_experts_r9700) {
        plan.hot_experts_per_layer = cfg.expert_count;
        plan.r9700_weight_bytes = fp.trunk_resident_bytes();
        plan.uma_expert_bytes = 0;
    } else {
        const uint64_t dense_fixed = fp.dense_bytes + fp.token_embd_bytes + fp.output_bytes;
        const uint64_t expert_budget = budget > dense_fixed ? budget - dense_fixed : 0;
        const uint64_t total_experts = uint64_t(cfg.block_count) * cfg.expert_count;
        const uint64_t bytes_per_expert = total_experts ? std::max<uint64_t>(1, fp.expert_bytes / total_experts) : 0;
        const uint64_t hot_total = bytes_per_expert ? std::min<uint64_t>(total_experts, expert_budget / bytes_per_expert) : 0;
        plan.hot_experts_per_layer = static_cast<uint32_t>(std::min<uint64_t>(cfg.expert_count, cfg.block_count ? hot_total / cfg.block_count : 0));
        const uint64_t hot_bytes = std::min<uint64_t>(fp.expert_bytes, hot_total * bytes_per_expert);
        plan.r9700_weight_bytes = dense_fixed + hot_bytes;
        plan.uma_expert_bytes = fp.expert_bytes - hot_bytes;
    }
    plan.r9700_total_bytes = plan.r9700_weight_bytes + options.hot_kv_bytes + options.scratch_bytes;
    plan.uma_total_bytes = plan.uma_expert_bytes + fp.ple_bytes;
    plan.r9700_free_bytes = options.r9700_capacity_bytes > plan.r9700_total_bytes
        ? options.r9700_capacity_bytes - plan.r9700_total_bytes : 0;
    return plan;
}

struct RouterPick {
    int32_t id = -1;
    float weight = 0.0f;
};

// CPU oracle for the one-wave router kernel: softmax over all expert logits,
// deterministic top-K with lower-index tie break, then renormalize selected masses.
inline std::vector<RouterPick> router_topk_host(const float* logits, int n_expert, int k) {
    std::vector<float> probs(static_cast<size_t>(n_expert));
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_expert; ++i) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n_expert; ++i) {
        probs[i] = std::exp(logits[i] - mx);
        sum += probs[i];
    }
    for (float& p : probs) p = static_cast<float>(p / sum);

    std::vector<int> order(static_cast<size_t>(n_expert));
    for (int i = 0; i < n_expert; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return probs[a] > probs[b]; });
    k = std::min(k, n_expert);
    double selected = 0.0;
    for (int i = 0; i < k; ++i) selected += probs[order[i]];
    selected = std::max(selected, 6.103515625e-5);
    std::vector<RouterPick> out;
    out.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        out.push_back({order[i], static_cast<float>(probs[order[i]] / selected)});
    }
    return out;
}

} // namespace uka
