#pragma once
#include "uka/quant.hpp"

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

struct Qwen4ExpConfig {
    uint32_t block_count = 48;
    uint32_t context_length = 262144;
    uint32_t embedding_length = 2560;
    uint32_t head_count = 24;
    uint32_t head_count_kv = 2;
    uint32_t key_length = 256;
    uint32_t value_length = 256;
    uint32_t rope_dim = 64;
    float    rope_freq_base = 10000000.0f;
    float    rms_eps = 1e-6f;
    uint32_t full_attention_interval = 4;

    // MoE
    uint32_t expert_count = 512;
    uint32_t expert_used_count = 10;
    uint32_t expert_ffn_length = 640;
    uint32_t shared_ffn_length = 640;

    // GDN (SSM)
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

    // PLE (Per-Layer Embeddings)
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
};

class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();
    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

    // Open a single .gguf file or a directory containing multi-shard .gguf files.
    bool open(const std::string& path, std::string& err);
    void close();

    const Qwen4ExpConfig& config() const { return cfg_; }
    const std::unordered_map<std::string, GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* find(const std::string& name) const;
    const std::vector<MmapShard>& shards() const { return shards_; }

    uint64_t total_tensor_bytes() const { return total_tensor_bytes_; }

private:
    bool parse_shard(uint32_t shard_idx, std::string& err);
    void extract_config();

    std::vector<MmapShard> shards_;
    std::unordered_map<std::string, GgufMetaValue> meta_;
    std::unordered_map<std::string, GgufTensor> tensors_;
    Qwen4ExpConfig cfg_{};
    uint64_t total_tensor_bytes_ = 0;
};

} // namespace uka
