#include "uka/dflash2_config.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #cond); \
        return 1; \
    } \
} while (0)

namespace {

int test_qwen4_35b_checkpoint() {
    const char* env = std::getenv("UKA_DFLASH2_QWEN4_DIR");
    const char* home = std::getenv("HOME");
    const std::string dir = env && env[0]
        ? env
        : home && home[0]
              ? std::string(home) + "/models/Qwen4-35B/Qwen4-35B-A3B-Dflash2"
              : "models/Qwen4-35B/Qwen4-35B-A3B-Dflash2";
    if (!std::filesystem::exists(dir + "/config.json") ||
        !std::filesystem::exists(dir + "/model.safetensors")) {
        std::puts("uka-dflash2-config-test: SKIP (Qwen4-35B-A3B-Dflash2 checkpoint not present)");
        return 0;
    }

    uka::DFlash2Config cfg;
    std::string err;
    CHECK(uka::load_dflash2_config(dir, cfg, err));
    CHECK(err.empty());
    CHECK(cfg.hidden_size == 2048);
    CHECK(cfg.num_layers == 5);
    CHECK(cfg.num_attention_heads == 16);
    CHECK(cfg.num_key_value_heads == 2);
    CHECK(cfg.head_dim == 128);
    CHECK(cfg.intermediate_size == 6144);
    CHECK(cfg.block_size == 8);
    CHECK(cfg.sliding_window == 2048);
    CHECK(cfg.causal);
    CHECK(cfg.rope_theta == 10000000.0f);
    CHECK(cfg.tap_count() == 5);
    CHECK(cfg.conv_width() == 512);
    CHECK(cfg.max_draft_tokens() == 7);
    const int expected_taps[] = {19, 23, 27, 31, 35};
    for (int i = 0; i < 5; ++i) {
        CHECK(cfg.target_layer_ids[size_t(i)] == expected_taps[i]);
        CHECK(uka::dflash2_tap_slot_for_layer(cfg, expected_taps[i]) == i);
    }
    CHECK(uka::dflash2_tap_slot_for_layer(cfg, 18) == -1);
    CHECK(uka::dflash2_tap_slot_for_layer(cfg, 39) == -1);

    uka::DFlash2CheckpointAudit audit;
    CHECK(uka::audit_dflash2_safetensors(dir, audit, err));
    CHECK(err.empty());
    CHECK(audit.tensor_count == 81);
    CHECK(audit.selector_present);
    CHECK(audit.tensors.at("fc.weight").shape.size() == 2);
    CHECK(audit.tensors.at("fc.weight").shape[0] == 2048);
    CHECK(audit.tensors.at("fc.weight").shape[1] == 10240);
    CHECK(audit.tensors.at("layers.0.self_attn.q_proj.weight").shape[0] == 2048);
    CHECK(audit.tensors.at("layers.0.self_attn.k_proj.weight").shape[0] == 256);
    CHECK(uka::validate_dflash2_checkpoint(cfg, audit, err));
    CHECK(err.empty());
    return 0;
}

int test_legacy_defaults_and_mask() {
    const uka::DFlash2Config legacy;
    CHECK(legacy.hidden_size == 2560);
    CHECK(legacy.intermediate_size == 7680);
    CHECK(legacy.num_attention_heads == 32);
    CHECK(legacy.num_key_value_heads == 8);
    CHECK(!legacy.causal);
    CHECK(legacy.block_size == 16);
    CHECK(legacy.max_draft_tokens() == 15);
    CHECK(legacy.conv_width() == 640);
    const int taps[] = {5, 15, 25, 35, 45};
    for (int i = 0; i < 5; ++i) {
        CHECK(legacy.target_layer_ids[size_t(i)] == taps[i]);
        CHECK(uka::dflash2_tap_slot_for_layer(legacy, taps[i]) == i);
    }
    CHECK(uka::dflash2_tap_slot_for_layer(legacy, 19) == -1);
    CHECK(uka::dflash2_tap_slot_for_layer(legacy, 47) == -1);

    // CPU mask oracle: non-causal rows see every block row; causal row q sees
    // exactly keys 0..q and never future rows q+1..B-1.
    for (int q = 0; q < 8; ++q) {
        for (int k = 0; k < 8; ++k) {
            CHECK(uka::dflash2_block_attention_allowed(q, k, false));
            CHECK(uka::dflash2_block_attention_allowed(q, k, true) == (k <= q));
        }
    }
    return 0;
}

} // namespace

int main() {
    if (int rc = test_legacy_defaults_and_mask()) return rc;
    if (int rc = test_qwen4_35b_checkpoint()) return rc;
    std::puts("uka-dflash2-config-test: PASS");
    return 0;
}
