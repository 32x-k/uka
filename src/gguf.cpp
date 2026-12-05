#include "uka/gguf.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <openssl/evp.h>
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

struct SplitName {
    std::string prefix;
    int index = 0;
    int count = 0;
};

bool parse_split_name(const std::string& filename, SplitName& out) {
    const std::string name = fs::path(filename).filename().string();
    const size_t of = name.rfind("-of-");
    if (of == std::string::npos || of < 6) return false;
    if (name.size() != of + 4 + 5 + 5) return false; // -of- + 00000 + .gguf
    if (name.substr(of + 9) != ".gguf") return false;
    const std::string idx = name.substr(of - 5, 5);
    const std::string cnt = name.substr(of + 4, 5);
    auto digits = [](const std::string& s) {
        return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
    };
    if (!digits(idx) || !digits(cnt) || name[of - 6] != '-') return false;
    out.prefix = name.substr(0, of - 6);
    out.index = std::atoi(idx.c_str());
    out.count = std::atoi(cnt.c_str());
    return out.index >= 1 && out.count >= 1 && out.index <= out.count;
}

std::string split_file_name(const SplitName& s, int index) {
    char tail[64];
    std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", index, s.count);
    return s.prefix + tail;
}

bool sha256_file(const std::string& path, std::array<uint8_t, 32>& digest) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1;
    std::array<char, 1 << 20> buf{};
    while (ok && in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize n = in.gcount();
        if (n > 0 && EVP_DigestUpdate(ctx, buf.data(), static_cast<size_t>(n)) != 1) ok = false;
    }
    unsigned int len = 0;
    if (ok && EVP_DigestFinal_ex(ctx, digest.data(), &len) != 1) ok = false;
    EVP_MD_CTX_free(ctx);
    return ok && len == digest.size() && in.eof();
}

std::string hex_lower(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(2 * n, '0');
    for (size_t i = 0; i < n; ++i) {
        out[2 * i] = kHex[p[i] >> 4];
        out[2 * i + 1] = kHex[p[i] & 15];
    }
    return out;
}

bool read_hash_token(std::istream& in, const std::string& want_basename, std::string& hash) {
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.size() < 64) continue;
        const std::string candidate = line.substr(0, 64);
        if (!std::all_of(candidate.begin(), candidate.end(), [](unsigned char c) { return std::isxdigit(c) != 0; })) continue;
        size_t pos = 64;
        while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
        std::string file;
        if (pos < line.size()) {
            file = line.substr(pos);
            if (!file.empty() && file.front() == '*') file.erase(file.begin());
            file = fs::path(file).filename().string();
        }
        if (file.empty() || file == want_basename) {
            hash = candidate;
            for (char& c : hash) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return true;
        }
    }
    return false;
}

bool expected_sha256_for(const std::string& path, std::string& hash) {
    const fs::path p(path);
    const std::string base = p.filename().string();
    for (const std::string suffix : {".sha256", ".sha256sum"}) {
        std::ifstream in(p.string() + suffix);
        if (in && read_hash_token(in, base, hash)) return true;
    }
    for (const char* sums_name : {"SHA256SUMS", "sha256sums", "SHA256SUMS.txt", "sha256sums.txt"}) {
        std::ifstream in((p.parent_path() / sums_name).string());
        if (in && read_hash_token(in, base, hash)) return true;
    }
    return false;
}

bool verify_sha256(const std::string& path, std::string& err) {
    std::string expected;
    if (!expected_sha256_for(path, expected)) {
        err = "SHA-256 verification requested but no checksum for " + path +
              " (<file>.sha256 or SHA256SUMS)";
        return false;
    }
    std::array<uint8_t, 32> digest{};
    if (!sha256_file(path, digest)) {
        err = "Failed to hash GGUF shard " + path;
        return false;
    }
    const std::string actual = hex_lower(digest.data(), digest.size());
    if (actual != expected) {
        err = "SHA-256 mismatch for " + path + ": expected " + expected + ", got " + actual;
        return false;
    }
    return true;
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
    token_table_ = nullptr;
    token_table_bytes_ = 0;
}

bool GgufModel::open(const std::string& path, std::string& err,
                     const GgufOpenOptions& options) {
    return open_impl(path, err, options, false);
}

bool GgufModel::open_impl(const std::string& path, std::string& err,
                          const GgufOpenOptions& options, bool head_only) {
    close();

    std::vector<std::string> files;
    std::error_code ec;
    if (head_only) {
        if (!fs::is_regular_file(path, ec)) {
            err = "Expected a standalone output head GGUF file: " + path;
            return false;
        }
        files.push_back(path);
    } else if (fs::is_directory(path, ec)) {
        std::vector<std::string> all;
        for (const auto& entry : fs::directory_iterator(path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                all.push_back(entry.path().string());
            }
        }
        std::sort(all.begin(), all.end());

        SplitName first{};
        bool have_split = false;
        for (const auto& f : all) {
            SplitName s{};
            if (!parse_split_name(f, s)) continue;
            if (!have_split) {
                first = s;
                have_split = true;
            } else if (s.prefix != first.prefix || s.count != first.count) {
                err = "Ambiguous multiple split-GGUF families in: " + path;
                return false;
            }
        }
        if (have_split) {
            const fs::path dir(path);
            for (int i = 1; i <= first.count; ++i) {
                const fs::path p = dir / split_file_name(first, i);
                if (!fs::is_regular_file(p, ec)) {
                    err = "Missing split-GGUF shard: " + p.string();
                    return false;
                }
                files.push_back(p.string());
            }
        } else {
            files = std::move(all);
        }
    } else if (fs::is_regular_file(path, ec)) {
        SplitName s{};
        if (parse_split_name(path, s)) {
            const fs::path dir = fs::path(path).parent_path();
            for (int i = 1; i <= s.count; ++i) {
                const fs::path p = dir / split_file_name(s, i);
                if (!fs::is_regular_file(p, ec)) {
                    err = "Missing split-GGUF shard: " + p.string();
                    return false;
                }
                files.push_back(p.string());
            }
        } else {
            files.push_back(path);
        }
    } else {
        err = "Path not found: " + path;
        return false;
    }

    if (files.empty()) {
        err = "No .gguf files found in: " + path;
        return false;
    }

    if (options.verify_sha256) {
        for (const auto& f : files) {
            if (!verify_sha256(f, err)) {
                close();
                return false;
            }
        }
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

    if (head_only) return true;
    extract_config();
    if (!validate_and_derive_views(err)) {
        close();
        return false;
    }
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
        const auto* value_start = c.p;
        if (!read_gguf_value(c, vt, key, meta_)) {
            err = "Failed to read KV value for " + key;
            return false;
        }
        if (key == "tokenizer.ggml.tokens" && shard_idx == 0 && vt == GGUF_ARRAY) {
            Cursor tokens{value_start, c.p};
            uint32_t token_type = 0;
            uint64_t count = 0;
            if (tokens.read(token_type) && token_type == GGUF_STRING && tokens.read(count)) {
                token_table_ = tokens.p;
                token_table_bytes_ = static_cast<size_t>(tokens.end - tokens.p);
            }
        }
        if (key == "general.alignment") {
            if (auto* u = std::get_if<uint64_t>(&meta_[key])) alignment = *u;
            else if (auto* s = std::get_if<int64_t>(&meta_[key])) alignment = static_cast<uint64_t>(*s);
        }
    }

    std::vector<GgufTensor> shard_tensors;
    if (n_tensors > static_cast<uint64_t>(c.end - c.p) / 24) {
        err = "Invalid tensor count in " + sh.path;
        return false;
    }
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
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > sh.size) {
        err = "Invalid GGUF alignment in " + sh.path;
        return false;
    }
    const uint64_t data_base = align_up(header_end, alignment);

    for (auto& t : shard_tensors) {
        if (data_base > sh.size || t.data_offset > sh.size - data_base ||
            t.nbytes > sh.size - data_base - t.data_offset) {
            err = "Tensor out of bounds: " + t.name + " in " + sh.path;
            return false;
        }
        t.data_offset += data_base;
        t.ptr = base + t.data_offset;
        total_tensor_bytes_ += t.nbytes;
        const std::string name = t.name;
        if (!tensors_.emplace(name, std::move(t)).second) {
            err = "Duplicate tensor across GGUF shards: " + name;
            return false;
        }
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

    if (auto it = meta_.find("general.architecture"); it != meta_.end()) {
        if (auto* s = std::get_if<std::string>(&it->second)) cfg_.architecture = *s;
    }

    cfg_.raw_block_count        = get_u32("qwen4exp.block_count", 48);
    cfg_.nextn_predict_layers   = get_u32("qwen4exp.nextn_predict_layers", 0);
    cfg_.block_count            = cfg_.raw_block_count;
    if (cfg_.nextn_predict_layers > 0 && cfg_.nextn_predict_layers < cfg_.raw_block_count) {
        cfg_.block_count = cfg_.raw_block_count - cfg_.nextn_predict_layers;
    }
    cfg_.context_length         = get_u32("qwen4exp.context_length", 262144);
    cfg_.embedding_length       = get_u32("qwen4exp.embedding_length", 2560);
    cfg_.vocab_size             = 248320;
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
        else if (auto* u = std::get_if<std::vector<uint64_t>>(&it->second)) {
            for (auto x : *u) cfg_.ple_layers.push_back(static_cast<int64_t>(x));
        }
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
    if (auto it = meta_.find("qwen4exp.attention.compress_ratios"); it != meta_.end()) {
        auto read_ratio = [&](auto arr) {
            for (auto x : *arr) {
                if (x > 0) {
                    cfg_.indexer_kpool = static_cast<uint32_t>(x);
                    break;
                }
            }
        };
        if (auto* v = std::get_if<std::vector<uint64_t>>(&it->second)) read_ratio(v);
        else if (auto* s = std::get_if<std::vector<int64_t>>(&it->second)) read_ratio(s);
    }
    if (const GgufTensor* emb = find("token_embd.weight"); emb && emb->ndims >= 2 && emb->dims[1] > 0) {
        cfg_.vocab_size = static_cast<uint32_t>(emb->dims[1]);
    }
}

bool GgufModel::validate_and_derive_views(std::string& err) {
    if (cfg_.architecture != "qwen4exp") {
        err = "Unsupported GGUF architecture: " + cfg_.architecture;
        return false;
    }
    if (cfg_.block_count == 0 || cfg_.embedding_length == 0 || cfg_.hc_count == 0 ||
        cfg_.ssm_state_size == 0 || cfg_.ssm_group_count == 0 || cfg_.ssm_time_step_rank == 0 ||
        cfg_.ssm_inner_size != cfg_.ssm_state_size * cfg_.ssm_time_step_rank) {
        err = "Invalid qwen4exp geometry metadata";
        return false;
    }

    auto add_row_view = [&](const std::string& fused_name, const std::string& view_name,
                            uint64_t row0, uint64_t rows, bool& missing_required) -> bool {
        if (tensors_.find(view_name) != tensors_.end()) return true;
        auto fit = tensors_.find(fused_name);
        if (fit == tensors_.end()) {
            missing_required = true;
            return true;
        }
        const GgufTensor& src = fit->second;
        if (src.ndims < 2 || row0 + rows > src.dims[1]) {
            err = "Fused tensor has incompatible row count for " + view_name + ": " + fused_name;
            return false;
        }
        const uint64_t row_bytes = tensor_nbytes(src.type, src.dims[0], 1);
        if (row_bytes == 0) {
            err = "Cannot derive row view for unsupported tensor type in " + fused_name;
            return false;
        }
        GgufTensor out{};
        out.name = view_name;
        out.type = src.type;
        out.ndims = 2;
        out.dims[0] = src.dims[0];
        out.dims[1] = rows;
        out.dims[2] = out.dims[3] = 1;
        out.nbytes = tensor_nbytes(src.type, src.dims[0], rows);
        out.shard_idx = src.shard_idx;
        out.data_offset = src.data_offset + row_bytes * row0;
        out.ptr = src.ptr + row_bytes * row0;
        out.row_view = true;
        if (out.data_offset + out.nbytes > shards_[src.shard_idx].size) {
            err = "Derived row view out of bounds: " + view_name;
            return false;
        }
        cfg_.fused_tensor_layout = true;
        tensors_.emplace(view_name, std::move(out));
        return true;
    };

    const uint64_t qkv_rows = cfg_.gdn_qkv_width();
    const uint64_t gate_rows = cfg_.ssm_inner_size;
    const uint64_t hc_lr = cfg_.hc_low_rank;
    const uint64_t hc = cfg_.hc_count;
    for (uint32_t l = 0; l < cfg_.raw_block_count; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        bool missing = false;
        const bool has_qkv = tensors_.find(pfx + "attn_qkv.weight") != tensors_.end();
        const bool has_gate = tensors_.find(pfx + "attn_gate.weight") != tensors_.end();
        const bool has_fused_qkv = tensors_.find(pfx + "attn_qkv_gate.weight") != tensors_.end();
        if (has_fused_qkv && (!has_qkv || !has_gate)) {
            if (!add_row_view(pfx + "attn_qkv_gate.weight", pfx + "attn_qkv.weight", 0, qkv_rows, missing) ||
                !add_row_view(pfx + "attn_qkv_gate.weight", pfx + "attn_gate.weight", qkv_rows, gate_rows, missing)) return false;
        }
        missing = false;
        const bool has_beta = tensors_.find(pfx + "ssm_beta.weight") != tensors_.end();
        const bool has_alpha = tensors_.find(pfx + "ssm_alpha.weight") != tensors_.end();
        const bool has_ba = tensors_.find(pfx + "ssm_beta_alpha.weight") != tensors_.end();
        if (has_ba && (!has_beta || !has_alpha)) {
            const uint64_t hv = cfg_.ssm_time_step_rank;
            // llama.cpp's concatenated layout is [ssm_beta | ssm_alpha].
            if (!add_row_view(pfx + "ssm_beta_alpha.weight", pfx + "ssm_beta.weight", 0, hv, missing) ||
                !add_row_view(pfx + "ssm_beta_alpha.weight", pfx + "ssm_alpha.weight", hv, hv, missing)) return false;
        }
        for (const char* tag : {"hc_attn", "hc_ffn"}) {
            const std::string fused = pfx + tag + "_down_inject.weight";
            const std::string down = pfx + tag + "_down.weight";
            const std::string inject = pfx + tag + "_inject.weight";
            if (tensors_.find(fused) == tensors_.end()) continue;
            missing = false;
            // llama.cpp's concatenated layout is [down | inject].
            if (!add_row_view(fused, down, 0, hc_lr, missing) ||
                !add_row_view(fused, inject, hc_lr, hc, missing)) return false;
        }
    }
    return true;
}

bool GgufModel::open_output_head(const std::string& path, const GgufModel& model,
                                 uint32_t vocab_size, std::string& err) {
    if (this == &model) {
        err = "Output head requires a separate GGUF mapping";
        return false;
    }
    if (!open_impl(path, err, {}, true)) return false;
    const auto reject = [&](const char* reason) {
        err = std::string(reason) + ": " + path;
        close();
        return false;
    };

    const auto* head = find("output.weight");
    const auto* original = model.find("output.weight");
    if (!head || tensors_.size() != 1)
        return reject("External head must contain exactly one output.weight tensor");
    if (!original || original->ndims != 2 || head->ndims != 2 ||
        head->dims[0] == 0 || head->dims[0] != original->dims[0] ||
        head->dims[0] != model.config().embedding_length ||
        head->dims[1] != original->dims[1] || vocab_size == 0 || head->dims[1] != vocab_size)
        return reject("External head shape does not match model hidden width and tokenizer vocabulary");

    switch (head->type) {
        // These types are dispatched by the GGUF LM head GEMV path.
        case TensorType::F32:
        case TensorType::BF16:
        case TensorType::Q8_0:
        case TensorType::Q4_K:
        case TensorType::Q5_1:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
            break;
        default:
            return reject("External head quantization is unsupported by uka");
    }
    if (head->nbytes == 0 || head->dims[0] % quant_spec(head->type).block_elems != 0)
        return reject("External head has an invalid quantization block layout");

    // Locally exported heads include an ordered vocabulary fingerprint.
    // Third-party head-only GGUFs may carry only tensor geometry.
    if (const auto it = meta_.find("uka.output_head.tokenizer_sha256"); it != meta_.end()) {
        const auto* expected = std::get_if<std::string>(&it->second);
        std::array<unsigned char, 32> digest{};
        unsigned int len = 0;
        if (!expected || !model.token_table_ ||
            EVP_Digest(model.token_table_, model.token_table_bytes_, digest.data(), &len,
                       EVP_sha256(), nullptr) != 1 || len != digest.size())
            return reject("External head tokenizer fingerprint could not be verified");
        std::string actual;
        for (auto byte : digest) {
            constexpr char hex[] = "0123456789abcdef";
            actual += hex[byte >> 4];
            actual += hex[byte & 15];
        }
        if (*expected != actual) return reject("External head tokenizer fingerprint mismatch");
    }
    return true;
}

const GgufTensor* GgufModel::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

} // namespace uka
