#include "uka/gguf.hpp"
#include "uka/qwen4exp_support.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    const char* model_env = std::getenv("UKA_MODEL_DIR");
    const char* home_env = std::getenv("HOME");
    std::string path = (argc > 1)
        ? argv[1]
        : model_env && model_env[0]
              ? model_env
              : home_env && home_env[0]
                    ? std::string(home_env) + "/models/UD-Q4_K_XL"
                    : "models/UD-Q4_K_XL";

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

    const auto fp = uka::footprint_gguf_tensors(model);
    auto gib = [](uint64_t b) { return b / (1024.0 * 1024.0 * 1024.0); };
    const uint64_t total_experts = uint64_t(cfg.block_count) * cfg.expert_count;
    const double mb_per_expert = total_experts
        ? (double(fp.expert_bytes) / double(total_experts)) / (1024.0 * 1024.0) : 0.0;

    const uint32_t n_full = cfg.qsa_layer_count();
    const uint32_t n_gdn  = cfg.gdn_layer_count();
    const uint64_t gdn_state_bytes =
        uint64_t(n_gdn) * cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4ULL;
    const uint64_t kv_32k_bytes =
        uint64_t(n_full) * 32768ULL * cfg.head_count_kv * cfg.key_length * 2ULL * 2ULL;
    const uint64_t kv_128k_bytes =
        uint64_t(n_full) * 131072ULL * cfg.head_count_kv * cfg.key_length * 2ULL * 2ULL;

    std::printf("\n=== Memory Breakdown ===\n");
    std::printf("  Dense layer weights (Attention/GDN/HC/Shared) : %6.2f GiB -> R9700 VRAM (resident)\n", gib(fp.dense_bytes));
    std::printf("  Token embd + LM head                          : %6.2f GiB -> R9700 VRAM (output.weight) / UMA (token_embd)\n", gib(fp.token_embd_bytes + fp.output_bytes));
    std::printf("  MoE Routed Experts (%llu experts, %.2f MiB/exp): %6.2f GiB -> Hot in R9700 VRAM + Cold in 8060S UMA\n",
                (unsigned long long)total_experts, mb_per_expert, gib(fp.expert_bytes));
    std::printf("  PLE n-gram table (%s, random lookup)          : %6.2f GiB -> Host RAM / mmap (0 VRAM)\n",
                model.find("per_layer_token_embd.weight") ? uka::quant_spec(model.find("per_layer_token_embd.weight")->type).name : "missing",
                gib(fp.ple_bytes));
    std::printf("  GDN recurrent state (%u layers, F32)          : %6.2f GiB -> R9700 VRAM\n", n_gdn, gib(gdn_state_bytes));
    std::printf("  KV Cache FP16 (%u QSA layers): 32K = %.2f GiB (R9700 Hot), 128K = %.2f GiB (8060S UMA Split-K)\n",
                n_full, gib(kv_32k_bytes), gib(kv_128k_bytes));

    uka::Qwen4PlacementOptions popts;
    popts.hot_kv_bytes = kv_32k_bytes;
    popts.scratch_bytes = uint64_t(1) << 30;
    popts.r9700_reserve_bytes = uint64_t(2) << 30;
    const auto plan = uka::plan_qwen4exp_placement(cfg, fp, popts);

    std::printf("\n=== R9700 + 8060S Placement Plan ===\n");
    std::printf("  R9700 resident weights                            : %.2f GiB\n", gib(plan.r9700_weight_bytes));
    std::printf("  R9700 total incl. hot KV/scratch                  : %.2f GiB (%.2f GiB free within nominal capacity)\n",
                gib(plan.r9700_total_bytes), gib(plan.r9700_free_bytes));
    std::printf("  Routed expert residency                           : %s (%u / %u experts per layer hot)\n",
                plan.all_experts_r9700 ? "ALL-EXPERT R9700 RESIDENCY" : "hot/cold split",
                plan.hot_experts_per_layer, cfg.expert_count);
    std::printf("  8060S/host UMA                                    : %.2f GiB (PLE %.2f GiB + cold experts %.2f GiB)\n",
                gib(plan.uma_total_bytes), gib(fp.ple_bytes), gib(plan.uma_expert_bytes));
    return 0;
}
