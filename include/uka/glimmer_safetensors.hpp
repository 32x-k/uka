#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// Canonical Muse Glimmer 1.5 30B packed SafeTensors header/index validator.
//
// Scope: the packed INT4 release (fractional_q4 gs256 language weights, vision
// shard 4). No tensor payload is ever read here; the validator only inspects
// the SafeTensors JSON header, the shard index and the repo manifest, which is
// enough to prove that a later mmap/read cannot address out-of-range bytes.
//
// Every failure is reported through ValidationReport::issues and turns
// ValidationReport::ok false. The validator never repairs, clamps, or skips an
// anomaly silently: a model directory either matches the canonical layout or is
// rejected before any allocation.
namespace uka::glimmer {

enum class DType : uint8_t { kU8, kI8, kF16, kBF16, kUnknown };

const char* dtype_name(DType dtype);
bool parse_dtype(std::string_view name, DType& out);
size_t dtype_bytes(DType dtype);

struct TensorHeader {
    std::string name;
    DType dtype = DType::kUnknown;
    std::vector<int64_t> shape;
    uint64_t begin = 0; // byte offset relative to the payload start
    uint64_t end = 0;   // byte offset relative to the payload start
    uint64_t byte_size() const { return end - begin; }
    // Product over shape, or -1 when it overflows int64.
    int64_t element_count() const;
};

struct ShardHeader {
    std::string file;          // shard file name (capture wrapper) or file stem
    std::string revision;      // pinned revision, when captured
    std::string header_sha256; // SHA-256 of the raw header bytes, when captured
    uint64_t file_size = 0;
    uint64_t header_size = 0; // JSON header byte length (without the 8-byte prefix)
    std::vector<TensorHeader> tensors;
    const TensorHeader* find(std::string_view name) const;
};

struct TensorIndex {
    // Tensor name -> shard file name, in index order.
    std::vector<std::pair<std::string, std::string>> weight_map;
    int64_t total_size = -1;
    const std::string* shard_for(std::string_view tensor) const;
};

struct ManifestFile {
    std::string name;
    uint64_t size = 0;
};

struct RepoManifest {
    std::string revision;
    std::vector<ManifestFile> files;
    const ManifestFile* find(std::string_view name) const;
};

struct ModelExpectations {
    int64_t language_layers = 52;
    bool require_language_tensors = true;
    bool require_vision_tensors = false;
    size_t tensor_count = 0;           // 0 disables the exact-total check
    size_t fractional_q4_matrices = 0; // 0 disables the exact-total check
};

struct ValidationIssue {
    std::string code;
    std::string message;
};

struct ValidationReport {
    bool ok = true;
    std::vector<ValidationIssue> issues;
    size_t tensors = 0;
    size_t fractional_q4_matrices = 0;
    size_t skipped_shards = 0;
    uint64_t payload_bytes = 0;
    void fail(std::string code, std::string message);
    std::string summary() const;
};

// Parses a captured metadata JSON (`{file, revision, header_size, header:{...}}`)
// or a raw SafeTensors header object. Fail-closed on duplicates and extra keys.
bool parse_shard_header_json(std::string_view json, ShardHeader& out, std::string& error);

bool parse_index_json(std::string_view json, TensorIndex& out, std::string& error);
bool parse_manifest_json(std::string_view json, RepoManifest& out, std::string& error);

// Reads `<u64 header_len><json>` from a real .safetensors file and validates the
// 8 + header_len + payload arithmetic against the on-disk size.
bool read_safetensors_header(const std::filesystem::path& path, ShardHeader& out,
                             std::string& error);

struct ModelValidationInput {
    std::vector<ShardHeader> shards;
    const TensorIndex* index = nullptr;
    const RepoManifest* manifest = nullptr;
    ModelExpectations expectations;
    // Text-only startup: shards whose tensors are all `model.vision*` are
    // excluded from the load set and from the exact-total checks. A shard that
    // mixes language and vision tensors is still rejected.
    bool text_only = true;
};

ValidationReport validate_model(const ModelValidationInput& input);

// Canonical language-model tensor names for `layers` decoder layers (52 for the
// 30B target, 5 for the DFlash-2 drafter).
std::vector<std::string> canonical_language_tensor_names(int64_t layers);

bool is_vision_tensor(std::string_view name);

} // namespace uka::glimmer
