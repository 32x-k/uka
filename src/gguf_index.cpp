// Shared with the PLE loader for MistVVK/llm-weight-tools (ple_export.py).
// Copyright (c) 2026 MistVVK, 0BSD.

#include "gguf_index.hpp"
#include "float_bits.hpp"

#include <unordered_set>

namespace uka::detail {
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

    bool has(uint64_t n) const { return static_cast<size_t>(end - p) >= n; }

    template <typename T>
    bool read(T& out) {
        if (!has(sizeof(T))) return false;
        out = le<T>(p);
        p += sizeof(T);
        return true;
    }

    bool read_bytes(void* out, size_t n) {
        if (!has(n)) return false;
        std::memcpy(out, p, n);
        p += n;
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !has(len)) return false;
        out.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
        p += len;
        return true;
    }

    bool skip(uint64_t n) {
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
        return c.read(len) && c.skip(len);
    }
    if (vt == GGUF_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!c.read(et) || !c.read(cnt)) return false;
        if (size_t s = scalar_size(et); s > 0) return cnt <= uint64_t(c.end - c.p) / s && c.skip(cnt * s);
        if (et != GGUF_STRING || cnt > uint64_t(c.end - c.p) / sizeof(uint64_t)) return false;
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_value(c, GGUF_STRING)) return false;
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
                if (cnt > uint64_t(c.end - c.p) / scalar_size(et)) return false;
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
                if (cnt > uint64_t(c.end - c.p) / scalar_size(et)) return false;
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
            if (size_t s = scalar_size(et); s > 0) return cnt <= uint64_t(c.end - c.p) / s && c.skip(cnt * s);
            if (et != GGUF_STRING || cnt > uint64_t(c.end - c.p) / sizeof(uint64_t)) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_value(c, GGUF_STRING)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

bool read_gguf_index(std::span<const uint8_t> file, const std::string& path,
                     GgufIndex& index, std::string& err, bool strict) {
    if (file.size() < 24) {
        err = "Truncated GGUF header in " + path;
        return false;
    }
    const auto* base = file.data();
    Cursor c{base, base + file.size()};

    char magic[4];
    if (!c.read_bytes(magic, sizeof(magic)) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Invalid GGUF magic in " + path;
        return false;
    }

    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!c.read(version) || !c.read(n_tensors) || !c.read(n_kv)) {
        err = "Truncated GGUF header in " + path;
        return false;
    }
    if (version < 2 || version > 3) {
        err = "Unsupported GGUF version " + std::to_string(version);
        return false;
    }

    uint64_t alignment = 32;
    std::unordered_set<std::string> keys;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!c.read_str(key) || !c.read(vt)) {
            err = "Failed to read KV key in " + path;
            return false;
        }
        if (strict && (!keys.insert(key).second || key.empty() ||
                       (key == "general.alignment" && vt != GGUF_UINT32))) {
            err = "Invalid or duplicate GGUF metadata key: " + key;
            return false;
        }
        const auto* value_start = c.p;
        if (!read_gguf_value(c, vt, key, index.metadata)) {
            err = "Failed to read KV value for " + key;
            return false;
        }
        if (key == "tokenizer.ggml.tokens" && vt == GGUF_ARRAY) {
            Cursor tokens{value_start, c.p};
            uint32_t token_type = 0;
            uint64_t count = 0;
            if (tokens.read(token_type) && token_type == GGUF_STRING && tokens.read(count)) {
                index.token_table = {tokens.p, tokens.end};
            }
        }
        if (key == "general.alignment") {
            if (auto* u = std::get_if<uint64_t>(&index.metadata[key])) alignment = *u;
            else if (auto* s = std::get_if<int64_t>(&index.metadata[key])) alignment = static_cast<uint64_t>(*s);
        }
    }

    auto& shard_tensors = index.tensors;
    if (n_tensors > static_cast<uint64_t>(c.end - c.p) / 24) {
        err = "Invalid tensor count in " + path;
        return false;
    }
    shard_tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t{};
        uint32_t raw_type = 0;
        uint64_t rel_offset = 0;
        if (!c.read_str(t.name) || !c.read(t.ndims) || t.ndims > 4 || (strict && (!t.ndims || t.name.empty()))) {
            err = "Invalid tensor header in " + path;
            return false;
        }
        for (uint32_t d = 0; d < t.ndims; ++d) {
            if (!c.read(t.dims[d])) {
                err = "Truncated tensor dims in " + path;
                return false;
            }
        }
        if (!c.read(raw_type) || !c.read(rel_offset)) {
            err = "Truncated tensor type/offset in " + path;
            return false;
        }
        t.type = static_cast<TensorType>(raw_type);
        t.data_offset = rel_offset;
        const auto spec = quant_spec(t.type);
        const uint64_t blocks = t.dims[0] / spec.block_elems + (t.dims[0] % spec.block_elems != 0);
        uint64_t bytes = spec.block_bytes;
        for (uint64_t count : {blocks, t.dims[1], t.dims[2], t.dims[3]}) {
            if ((strict && count == 0) || (count != 0 && bytes > UINT64_MAX / count)) {
                err = "Invalid GGUF tensor size: " + t.name;
                return false;
            }
            bytes *= count;
        }
        t.nbytes = bytes;
        shard_tensors.push_back(std::move(t));
    }

    const uint64_t header_end = static_cast<uint64_t>(c.p - base);
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > file.size()) {
        err = "Invalid GGUF alignment in " + path;
        return false;
    }
    const uint64_t padding = (0 - header_end) & (alignment - 1);
    if (padding > file.size() - header_end) {
        err = "Truncated GGUF header padding in " + path;
        return false;
    }
    const uint64_t data_base = header_end + padding;
    index.header_end = header_end;
    index.data_begin = data_base;
    index.alignment = alignment;

    for (auto& t : shard_tensors) {
        if (t.data_offset > file.size() - data_base ||
            t.nbytes > file.size() - data_base - t.data_offset) {
            err = "Tensor out of bounds: " + t.name + " in " + path;
            return false;
        }
        t.data_offset += data_base;
        t.ptr = base + t.data_offset;
    }
    return true;
}

} // namespace uka::detail
