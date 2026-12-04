#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace uka {

// CPU-only DFlash2 checkpoint configuration + safetensors metadata audit.
// Defaults are the legacy 125B/Flash-Next drafter contract and are bit-for-bit
// compatible with checkpoints that ship no config.json.
struct DFlash2Config {
    int num_layers = 5;
    int hidden_size = 2560;
    int intermediate_size = 7680;
    int num_attention_heads = 32;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int sliding_window = 2048;
    int selector_rank = 256;
    int selector_top_k = 16;
    int block_size = 16;
    int vocab_size = 248320;
    int draft_vocab_size = 248320;
    int mask_token_id = 248077;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool causal = false;
    bool has_embed_tokens = false;
    std::vector<int> target_layer_ids{5, 15, 25, 35, 45};

    int tap_count() const { return static_cast<int>(target_layer_ids.size()); }
    int conv_width() const { return 4 * (hidden_size / conv_group_size); }
    int max_draft_tokens() const { return block_size - 1; }
};

struct DFlash2TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;
};

struct DFlash2CheckpointAudit {
    std::unordered_map<std::string, DFlash2TensorInfo> tensors;
    size_t tensor_count = 0;
    uint64_t header_bytes = 0;
    bool selector_present = false;
};

// `path` may be either the checkpoint directory or model.safetensors itself.
// Missing config.json is not an error: defaults preserve the legacy checkpoint.
bool load_dflash2_config(const std::string& path, DFlash2Config& out, std::string& err);
bool audit_dflash2_safetensors(const std::string& path, DFlash2CheckpointAudit& out, std::string& err);
bool validate_dflash2_checkpoint(const DFlash2Config& cfg, const DFlash2CheckpointAudit& audit, std::string& err);

int dflash2_tap_slot_for_layer(const DFlash2Config& cfg, int layer_idx);
inline bool dflash2_block_attention_allowed(int query_row, int key_row, bool causal) {
    return !causal || key_row <= query_row;
}

std::string dflash2_config_summary(const DFlash2Config& cfg);

} // namespace uka
