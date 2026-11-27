#include "uka/gguf.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    std::string path = (argc > 1)
        ? argv[1]
        : "/path/to/docs/Strata-data/models/UD-Q4_K_XL";

    uka::GgufModel model;
    std::string err;
    if (!model.open(path, err)) {
        std::fprintf(stderr, "[uka-inspect] ERROR: %s\n", err.c_str());
        return 1;
    }

    const auto& cfg = model.config();
    std::printf("=== Uka GGUF Inspector ===\n");
    std::printf("Path   : %s (%zu shards)\n", path.c_str(), model.shards().size());
    std::printf("Tensors: %zu (total %.2f GiB)\n",
                model.tensors().size(),
                model.total_tensor_bytes() / (1024.0 * 1024.0 * 1024.0));
    std::printf("Arch   : qwen4exp | layers=%u (full_attn_interval=%u) | H=%u | heads=%u/%u (D=%u, rope=%u)\n",
                cfg.block_count, cfg.full_attention_interval, cfg.embedding_length,
                cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim);
    std::printf("MoE    : %u experts (top-%u), FFN=%u, shared_FFN=%u\n",
                cfg.expert_count, cfg.expert_used_count, cfg.expert_ffn_length, cfg.shared_ffn_length);
    std::printf("GDN    : inner=%u, state=%u, groups=%u, dt_rank=%u, conv_k=%u\n",
                cfg.ssm_inner_size, cfg.ssm_state_size, cfg.ssm_group_count,
                cfg.ssm_time_step_rank, cfg.ssm_conv_kernel);
    std::printf("HC/PLE : hc_streams=%u (low_rank=%u) | ple_dim=%u (ngram=%u, heads=%u)\n",
                cfg.hc_count, cfg.hc_low_rank, cfg.ple_embd_len,
                cfg.ple_ngram_size, cfg.ple_heads_per_ngram);

    // Categorize memory footprint for R9700 (32 GiB VRAM) + 8060S (96 GiB UMA)
    uint64_t bytes_dense = 0;
    uint64_t bytes_experts = 0;
    uint64_t bytes_ple = 0;
    uint64_t bytes_embd_head = 0;

    for (const auto& [name, t] : model.tensors()) {
        if (name == "per_layer_token_embd.weight") {
            bytes_ple += t.nbytes;
        } else if (name == "token_embd.weight" || name == "output.weight") {
            bytes_embd_head += t.nbytes;
        } else if (name.find("_exps.weight") != std::string::npos) {
            bytes_experts += t.nbytes;
        } else {
            bytes_dense += t.nbytes;
        }
    }

    auto gib = [](uint64_t b) { return b / (1024.0 * 1024.0 * 1024.0); };
    const uint64_t total_experts = uint64_t(cfg.block_count) * cfg.expert_count;
    const double mb_per_expert = (double(bytes_experts) / double(total_experts)) / (1024.0 * 1024.0);

    // State footprint:
    // GDN state: 36 GDN layers * dt_rank(48) * state(128) * state(128) * 4B (F32)
    const uint32_t n_full = cfg.block_count / cfg.full_attention_interval;
    const uint32_t n_gdn  = cfg.block_count - n_full;
    const uint64_t gdn_state_bytes =
        uint64_t(n_gdn) * cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4ULL;
    // KV cache (FP16) for 32K hot resident on R9700 (12 full-attn layers, 2 KV heads, D=256, K+V):
    const uint64_t kv_32k_bytes =
        uint64_t(n_full) * 32768ULL * cfg.head_count_kv * cfg.key_length * 2ULL * 2ULL;
    // KV cache (FP16) for 128K on 8060S UMA:
    const uint64_t kv_128k_bytes =
        uint64_t(n_full) * 131072ULL * cfg.head_count_kv * cfg.key_length * 2ULL * 2ULL;

    std::printf("\n=== Memory Breakdown ===\n");
    std::printf("  Dense layer weights (Attention/GDN/HC/Shared) : %6.2f GiB -> R9700 VRAM (resident)\n", gib(bytes_dense));
    std::printf("  Token embd + LM head                          : %6.2f GiB -> R9700 VRAM (output.weight) / UMA (token_embd)\n", gib(bytes_embd_head));
    std::printf("  MoE Routed Experts (%llu experts, %.2f MiB/exp): %6.2f GiB -> Hot in R9700 VRAM + Cold in 8060S UMA\n",
                (unsigned long long)total_experts, mb_per_expert, gib(bytes_experts));
    std::printf("  PLE n-gram table (IQ4_NL, random lookup)      : %6.2f GiB -> Host RAM / mmap (0 VRAM)\n", gib(bytes_ple));
    std::printf("  GDN recurrent state (%u layers, F32)          : %6.2f GiB -> R9700 VRAM\n", n_gdn, gib(gdn_state_bytes));
    std::printf("  KV Cache FP16 (%u QSA layers): 32K = %.2f GiB (R9700 Hot), 128K = %.2f GiB (8060S UMA Split-K)\n",
                n_full, gib(kv_32k_bytes), gib(kv_128k_bytes));

    // Estimate Hot Expert slots in R9700 (31.86 GiB total, leave 2.0 GiB headroom)
    const double r9700_budget_gib = 29.8;
    const double fixed_vram_gib = gib(bytes_dense) + gib(bytes_embd_head) * 0.5 + gib(gdn_state_bytes) + gib(kv_32k_bytes) + 1.0;
    const double hot_expert_gib = std::max(0.0, r9700_budget_gib - fixed_vram_gib);
    const uint64_t hot_experts = static_cast<uint64_t>((hot_expert_gib * 1024.0) / mb_per_expert);
    const double hot_pct = 100.0 * double(hot_experts) / double(total_experts);

    std::printf("\n=== R9700 + 8060S Placement Plan ===\n");
    std::printf("  R9700 VRAM fixed (dense + head + GDN + 32K KV + scratch): %.2f GiB\n", fixed_vram_gib);
    std::printf("  R9700 VRAM Hot Expert pool                              : %.2f GiB (~%llu / %llu experts = %.1f%%, ~%llu/layer)\n",
                hot_expert_gib, (unsigned long long)hot_experts, (unsigned long long)total_experts,
                hot_pct, (unsigned long long)(hot_experts / cfg.block_count));
    std::printf("  8060S UMA Cold Expert + 128K Cold KV pool               : %.2f GiB (Zero-copy, 0 OCuLink weight transfers)\n",
                gib(bytes_experts) + gib(kv_128k_bytes));
    return 0;
}
