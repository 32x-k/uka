#pragma once
#include "uka/quant.hpp"
#include "uka/rope.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace uka {

struct GgufTensor {
    std::string name;
    TensorType type = TensorType::F32;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t nbytes = 0;
    uint32_t shard_idx = 0;
    uint64_t data_offset = 0;     // byte offset from start of shard file
    const uint8_t* ptr = nullptr; // mmap'd pointer (zero-copy)
    bool row_view = false;        // zero-copy row-range view derived from a fused tensor
};

using GgufMetaValue = std::variant<
    uint64_t,
    int64_t,
    double,
    bool,
    std::string,
    std::vector<int64_t>,
    std::vector<uint64_t>,
    std::vector<double>
>;

struct MmapShard {
    std::string path;
    int fd = -1;
    void* base = nullptr;
    size_t size = 0;
};

struct Qwen4ExpConfig : RopeConfig {
    bool load_rope(const std::unordered_map<std::string, GgufMetaValue>& meta,
                   const std::string& config_path, std::string& err);

    std::string architecture = "qwen4exp";

    // GGUF qwen4exp.block_count includes the in-file NextN/MTP tail when
    // qwen4exp.nextn_predict_layers is present. `block_count` is always the
    // transformer trunk used by the runtime; `raw_block_count` is the file value.
    uint32_t block_count = 48;
    uint32_t raw_block_count = 48;
    uint32_t nextn_predict_layers = 0;

    uint32_t context_length = 262144;
    uint32_t embedding_length = 2560;
    uint32_t vocab_size = 248320;
    uint32_t head_count = 24;
    uint32_t head_count_kv = 2;
    uint32_t key_length = 256;
    uint32_t value_length = 256;
    float    rms_eps = 1e-6f;
    uint32_t full_attention_interval = 4;

    // MoE
    uint32_t expert_count = 512;
    uint32_t expert_used_count = 10;
    uint32_t expert_ffn_length = 640;
    uint32_t shared_ffn_length = 640;

    // GDN (SSM). time_step_rank is the V-head count; group_count is the Q/K-head count.
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;
    uint32_t ssm_time_step_rank = 48;
    uint32_t ssm_inner_size = 6144;

    // Hyper-Connections
    uint32_t hc_count = 4;
    uint32_t hc_low_rank = 320;

    // QSA Indexer
    uint32_t indexer_head_count = 4;
    uint32_t indexer_key_length = 128;
    uint32_t indexer_top_k = 2048;
    uint32_t indexer_kpool = 4;

    // PLE (Per-Layer Embeddings). Layer indices are GGUF/HF zero-based block ids;
    // Qwen4-35B-A3B's user-facing "layer 2" is therefore blk.1.
    std::vector<int64_t> ple_layers;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_embd_len = 160;
    uint32_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    uint32_t eos_token_id = 248046;
    uint32_t bos_token_id = 248044;

    bool fused_tensor_layout = false;
    bool disable_ple = false;

    uint64_t hc_dim() const { return uint64_t(embedding_length) * hc_count; }
    uint64_t gdn_qkv_width() const {
        return uint64_t(2) * ssm_group_count * ssm_state_size + ssm_inner_size;
    }
    uint64_t qsa_q_width() const { return uint64_t(head_count) * 2 * key_length; }
    uint64_t qsa_kv_width() const { return uint64_t(head_count_kv) * key_length; }
    uint64_t indexer_q_width() const { return uint64_t(indexer_head_count) * indexer_key_length; }
    uint64_t indexer_qk_width() const { return uint64_t(indexer_head_count + 1) * indexer_key_length; }
    uint32_t ple_head_count() const {
        return ple_ngram_size > 0 ? (ple_ngram_size - 1) * ple_heads_per_ngram : 0;
    }
    bool is_qsa_layer(uint32_t layer) const {
        return full_attention_interval != 0 && ((layer + 1) % full_attention_interval) == 0;
    }
    bool is_ple_layer(uint32_t layer) const {
        if (disable_ple) return false;
        if (ple_layers.empty()) return layer == 1; // legacy Qwen3.8 files may omit the array
        for (int64_t v : ple_layers) if (v == int64_t(layer)) return true;
        return false;
    }
    uint32_t qsa_layer_count() const {
        return full_attention_interval ? block_count / full_attention_interval : 0;
    }
    uint32_t gdn_layer_count() const { return block_count - qsa_layer_count(); }
};

struct GgufOpenOptions {
    // Verify each shard against `<shard>.sha256` (first 64 hex digits) or a
    // SHA256SUMS file in the shard directory. Off by default: verification is
    // a multi-GB sequential read and is therefore an explicit load-time choice.
    bool verify_sha256 = false;
    std::string rope_config_path{}; // defaults to config.json beside the first shard
};

class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();
    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

    // Open a single .gguf file, one file of a split GGUF (auto-discovering all
    // `NNNNN-of-MMMMM` siblings), or a directory containing multi-shard .gguf files.
    bool open(const std::string& path, std::string& err,
              const GgufOpenOptions& options = {});
    // Open a standalone output.weight and validate it against the base model.
    bool open_output_head(const std::string& path, const GgufModel& model,
                          uint32_t vocab_size, std::string& err);
    void close();

    const Qwen4ExpConfig& config() const { return cfg_; }
    const std::unordered_map<std::string, GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* find(const std::string& name) const;
    const std::vector<MmapShard>& shards() const { return shards_; }

    const std::string* metadata_string(const std::string& key) const {
        const auto it = meta_.find(key);
        if (it == meta_.end()) return nullptr;
        return std::get_if<std::string>(&it->second);
    }

    uint64_t total_tensor_bytes() const { return total_tensor_bytes_; }

private:
    friend class UkaEngine;
    bool open_impl(const std::string& path, std::string& err,
                   const GgufOpenOptions& options, bool head_only);
    bool parse_shard(uint32_t shard_idx, std::string& err);
    void extract_config();
    bool validate_and_derive_views(std::string& err);

    std::vector<MmapShard> shards_;
    std::unordered_map<std::string, GgufMetaValue> meta_;
    std::unordered_map<std::string, GgufTensor> tensors_;
    Qwen4ExpConfig cfg_{};
    uint64_t total_tensor_bytes_ = 0;
    const uint8_t* token_table_ = nullptr;
    size_t token_table_bytes_ = 0;
};

} // namespace uka
