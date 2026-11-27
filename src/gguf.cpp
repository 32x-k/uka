#include "uka/gguf.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace uka {

namespace {

enum GgufValType : uint32_t {
    GGUF_UINT8   = 0,
    GGUF_INT8    = 1,
    GGUF_UINT16  = 2,
    GGUF_INT16   = 3,
    GGUF_UINT32  = 4,
    GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL    = 7,
    GGUF_STRING  = 8,
    GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10,
    GGUF_INT64   = 11,
    GGUF_FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;

    bool has(size_t n) const { return static_cast<size_t>(end - p) >= n; }

    template <typename T>
    bool read(T& out) {
        if (!has(sizeof(T))) return false;
        std::memcpy(&out, p, sizeof(T));
        p += sizeof(T);
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !has(len)) return false;
        out.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
        p += len;
        return true;
    }

    bool skip(size_t n) {
        if (!has(n)) return false;
        p += n;
        return true;
    }
};

size_t scalar_size(uint32_t vt) {
    switch (vt) {
        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
        case GGUF_UINT16: case GGUF_INT16: return 2;
        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

bool skip_gguf_value(Cursor& c, uint32_t vt) {
    if (size_t s = scalar_size(vt); s > 0) return c.skip(s);
    if (vt == GGUF_STRING) {
        uint64_t len = 0;
        return c.read(len) && c.skip(static_cast<size_t>(len));
    }
    if (vt == GGUF_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!c.read(et) || !c.read(cnt)) return false;
        if (size_t s = scalar_size(et); s > 0) return c.skip(static_cast<size_t>(cnt) * s);
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_value(c, et)) return false;
        }
        return true;
    }
    return false;
}

bool read_gguf_value(Cursor& c, uint32_t vt, const std::string& key,
                     std::unordered_map<std::string, GgufMetaValue>& meta) {
    // Skip huge tokenizer arrays during model header scan (loaded separately by tokenizer)
    if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
        key == "tokenizer.ggml.scores" || key == "tokenizer.ggml.token_type") {
        return skip_gguf_value(c, vt);
    }

    switch (vt) {
        case GGUF_UINT8:  { uint8_t v;  if (!c.read(v)) return false; meta[key] = uint64_t(v); return true; }
        case GGUF_INT8:   { int8_t v;   if (!c.read(v)) return false; meta[key] = int64_t(v);  return true; }
        case GGUF_UINT16: { uint16_t v; if (!c.read(v)) return false; meta[key] = uint64_t(v); return true; }
        case GGUF_INT16:  { int16_t v;  if (!c.read(v)) return false; meta[key] = int64_t(v);  return true; }
        case GGUF_UINT32: { uint32_t v; if (!c.read(v)) return false; meta[key] = uint64_t(v); return true; }
        case GGUF_INT32:  { int32_t v;  if (!c.read(v)) return false; meta[key] = int64_t(v);  return true; }
        case GGUF_UINT64: { uint64_t v; if (!c.read(v)) return false; meta[key] = v;           return true; }
        case GGUF_INT64:  { int64_t v;  if (!c.read(v)) return false; meta[key] = v;           return true; }
        case GGUF_FLOAT32:{ float v;    if (!c.read(v)) return false; meta[key] = double(v);   return true; }
        case GGUF_FLOAT64:{ double v;   if (!c.read(v)) return false; meta[key] = v;           return true; }
        case GGUF_BOOL:   { uint8_t v;  if (!c.read(v)) return false; meta[key] = bool(v != 0);return true; }
        case GGUF_STRING: { std::string s; if (!c.read_str(s)) return false; meta[key] = std::move(s); return true; }
        case GGUF_ARRAY: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!c.read(et) || !c.read(cnt)) return false;
            if (et == GGUF_INT32 || et == GGUF_INT64) {
                std::vector<int64_t> arr;
                arr.reserve(static_cast<size_t>(cnt));
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (et == GGUF_INT32) { int32_t v; if (!c.read(v)) return false; arr.push_back(v); }
                    else                  { int64_t v; if (!c.read(v)) return false; arr.push_back(v); }
                }
                meta[key] = std::move(arr);
                return true;
            }
            if (et == GGUF_UINT32 || et == GGUF_UINT64) {
                std::vector<uint64_t> arr;
                arr.reserve(static_cast<size_t>(cnt));
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (et == GGUF_UINT32) { uint32_t v; if (!c.read(v)) return false; arr.push_back(v); }
                    else                   { uint64_t v; if (!c.read(v)) return false; arr.push_back(v); }
                }
                meta[key] = std::move(arr);
                return true;
            }
            // Skip other array types (e.g. string arrays)
            if (size_t s = scalar_size(et); s > 0) return c.skip(static_cast<size_t>(cnt) * s);
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_value(c, et)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

} // namespace

GgufModel::~GgufModel() {
    close();
}

void GgufModel::close() {
    tensors_.clear();
    meta_.clear();
    for (auto& s : shards_) {
        if (s.base && s.base != MAP_FAILED) {
            ::munmap(s.base, s.size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
    shards_.clear();
    total_tensor_bytes_ = 0;
}

bool GgufModel::open(const std::string& path, std::string& err) {
    close();

    std::vector<std::string> files;
    if (fs::is_directory(path)) {
        for (const auto& entry : fs::directory_iterator(path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    } else if (fs::is_regular_file(path)) {
        files.push_back(path);
    } else {
        err = "Path not found: " + path;
        return false;
    }

    if (files.empty()) {
        err = "No .gguf files found in: " + path;
        return false;
    }

    shards_.resize(files.size());
    for (size_t i = 0; i < files.size(); ++i) {
        auto& sh = shards_[i];
        sh.path = files[i];
        sh.fd = ::open(sh.path.c_str(), O_RDONLY);
        if (sh.fd < 0) {
            err = "Failed to open: " + sh.path;
            close();
            return false;
        }
        struct stat st{};
        if (::fstat(sh.fd, &st) != 0 || st.st_size <= 0) {
            err = "Failed to stat: " + sh.path;
            close();
            return false;
        }
        sh.size = static_cast<size_t>(st.st_size);
        sh.base = ::mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
        if (sh.base == MAP_FAILED) {
            sh.base = nullptr;
            err = "Failed to mmap: " + sh.path;
            close();
            return false;
        }
        // Hint sequential/random access as needed later; keep cold shards demand-paged.
        ::madvise(sh.base, sh.size, MADV_RANDOM);

        if (!parse_shard(static_cast<uint32_t>(i), err)) {
            close();
            return false;
        }
    }

    extract_config();
    return true;
}

bool GgufModel::parse_shard(uint32_t shard_idx, std::string& err) {
    const auto& sh = shards_[shard_idx];
    const auto* base = static_cast<const uint8_t*>(sh.base);
    Cursor c{base, base + sh.size};

    char magic[4];
    if (!c.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Invalid GGUF magic in " + sh.path;
        return false;
    }

    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!c.read(version) || !c.read(n_tensors) || !c.read(n_kv)) {
        err = "Truncated GGUF header in " + sh.path;
        return false;
    }
    if (version < 2 || version > 3) {
        err = "Unsupported GGUF version " + std::to_string(version);
        return false;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!c.read_str(key) || !c.read(vt)) {
            err = "Failed to read KV key in " + sh.path;
            return false;
        }
        if (!read_gguf_value(c, vt, key, meta_)) {
            err = "Failed to read KV value for " + key;
            return false;
        }
        if (key == "general.alignment") {
            if (auto* u = std::get_if<uint64_t>(&meta_[key])) alignment = *u;
            else if (auto* s = std::get_if<int64_t>(&meta_[key])) alignment = static_cast<uint64_t>(*s);
        }
    }

    std::vector<GgufTensor> shard_tensors;
    shard_tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t{};
        t.shard_idx = shard_idx;
        uint32_t raw_type = 0;
        uint64_t rel_offset = 0;
        if (!c.read_str(t.name) || !c.read(t.ndims) || t.ndims > 4) {
            err = "Invalid tensor header in " + sh.path;
            return false;
        }
        for (uint32_t d = 0; d < t.ndims; ++d) {
            if (!c.read(t.dims[d])) {
                err = "Truncated tensor dims in " + sh.path;
                return false;
            }
        }
        if (!c.read(raw_type) || !c.read(rel_offset)) {
            err = "Truncated tensor type/offset in " + sh.path;
            return false;
        }
        t.type = static_cast<TensorType>(raw_type);
        t.data_offset = rel_offset;
        const uint64_t rows = t.dims[1] * t.dims[2] * t.dims[3];
        t.nbytes = tensor_nbytes(t.type, t.dims[0], rows);
        shard_tensors.push_back(std::move(t));
    }

    const uint64_t header_end = static_cast<uint64_t>(c.p - base);
    const uint64_t data_base = align_up(header_end, alignment);

    for (auto& t : shard_tensors) {
        t.data_offset += data_base;
        if (t.data_offset + t.nbytes > sh.size) {
            err = "Tensor out of bounds: " + t.name + " in " + sh.path;
            return false;
        }
        t.ptr = base + t.data_offset;
        total_tensor_bytes_ += t.nbytes;
        tensors_[t.name] = std::move(t);
    }

    return true;
}

void GgufModel::extract_config() {
    auto get_u32 = [&](const char* k, uint32_t def) -> uint32_t {
        auto it = meta_.find(k);
        if (it == meta_.end()) return def;
        if (auto* u = std::get_if<uint64_t>(&it->second)) return static_cast<uint32_t>(*u);
        if (auto* s = std::get_if<int64_t>(&it->second))  return static_cast<uint32_t>(*s);
        return def;
    };
    auto get_f32 = [&](const char* k, float def) -> float {
        auto it = meta_.find(k);
        if (it == meta_.end()) return def;
        if (auto* d = std::get_if<double>(&it->second)) return static_cast<float>(*d);
        return def;
    };

    cfg_.block_count            = get_u32("qwen4exp.block_count", 48);
    cfg_.context_length         = get_u32("qwen4exp.context_length", 262144);
    cfg_.embedding_length       = get_u32("qwen4exp.embedding_length", 2560);
    cfg_.head_count             = get_u32("qwen4exp.attention.head_count", 24);
    cfg_.head_count_kv          = get_u32("qwen4exp.attention.head_count_kv", 2);
    cfg_.key_length             = get_u32("qwen4exp.attention.key_length", 256);
    cfg_.value_length           = get_u32("qwen4exp.attention.value_length", 256);
    cfg_.rope_dim               = get_u32("qwen4exp.rope.dimension_count", 64);
    cfg_.rope_freq_base         = get_f32("qwen4exp.rope.freq_base", 10000000.0f);
    cfg_.rms_eps                = get_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.full_attention_interval= get_u32("qwen4exp.full_attention_interval", 4);

    cfg_.expert_count           = get_u32("qwen4exp.expert_count", 512);
    cfg_.expert_used_count      = get_u32("qwen4exp.expert_used_count", 10);
    cfg_.expert_ffn_length      = get_u32("qwen4exp.expert_feed_forward_length", 640);
    cfg_.shared_ffn_length      = get_u32("qwen4exp.expert_shared_feed_forward_length", 640);

    cfg_.ssm_conv_kernel        = get_u32("qwen4exp.ssm.conv_kernel", 4);
    cfg_.ssm_state_size         = get_u32("qwen4exp.ssm.state_size", 128);
    cfg_.ssm_group_count        = get_u32("qwen4exp.ssm.group_count", 16);
    cfg_.ssm_time_step_rank     = get_u32("qwen4exp.ssm.time_step_rank", 48);
    cfg_.ssm_inner_size         = get_u32("qwen4exp.ssm.inner_size", 6144);

    cfg_.hc_count               = get_u32("qwen4exp.hyper_connection.count", 4);
    cfg_.hc_low_rank            = get_u32("qwen4exp.hyper_connection.low_rank", 320);

    cfg_.indexer_head_count     = get_u32("qwen4exp.attention.indexer.head_count", 4);
    cfg_.indexer_key_length     = get_u32("qwen4exp.attention.indexer.key_length", 128);
    cfg_.indexer_top_k          = get_u32("qwen4exp.attention.indexer.top_k", 2048);

    cfg_.ple_ngram_size         = get_u32("qwen4exp.ple.ngram_size", 3);
    cfg_.ple_heads_per_ngram    = get_u32("qwen4exp.ple.heads_per_ngram", 8);
    cfg_.ple_conv_kernel        = get_u32("qwen4exp.ple.conv_kernel", 4);
    cfg_.ple_embd_len           = get_u32("qwen4exp.embedding_length_per_layer_input", 160);
    cfg_.ple_eos_token_id       = get_u32("qwen4exp.ple.eos_token_id", 248044);

    cfg_.eos_token_id           = get_u32("tokenizer.ggml.eos_token_id", 248046);
    cfg_.bos_token_id           = get_u32("tokenizer.ggml.bos_token_id", 248044);

    if (auto it = meta_.find("qwen4exp.ple.layers"); it != meta_.end()) {
        if (auto* v = std::get_if<std::vector<int64_t>>(&it->second)) cfg_.ple_layers = *v;
    }
    if (auto it = meta_.find("qwen4exp.ple.layer_multipliers"); it != meta_.end()) {
        if (auto* v = std::get_if<std::vector<uint64_t>>(&it->second)) cfg_.ple_layer_multipliers = *v;
        else if (auto* s = std::get_if<std::vector<int64_t>>(&it->second)) {
            for (auto x : *s) cfg_.ple_layer_multipliers.push_back(static_cast<uint64_t>(x));
        }
    }
    if (auto it = meta_.find("qwen4exp.ple.head_offsets"); it != meta_.end()) {
        if (auto* v = std::get_if<std::vector<uint64_t>>(&it->second)) cfg_.ple_head_offsets = *v;
        else if (auto* s = std::get_if<std::vector<int64_t>>(&it->second)) {
            for (auto x : *s) cfg_.ple_head_offsets.push_back(static_cast<uint64_t>(x));
        }
    }
    if (auto it = meta_.find("qwen4exp.ple.head_vocab_sizes"); it != meta_.end()) {
        if (auto* v = std::get_if<std::vector<uint64_t>>(&it->second)) cfg_.ple_head_vocab_sizes = *v;
        else if (auto* s = std::get_if<std::vector<int64_t>>(&it->second)) {
            for (auto x : *s) cfg_.ple_head_vocab_sizes.push_back(static_cast<uint64_t>(x));
        }
    }
}

const GgufTensor* GgufModel::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

} // namespace uka
