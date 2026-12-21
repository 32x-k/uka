#include "uka/glimmer_safetensors.hpp"

#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_json.hpp"

#include "../sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace uka::glimmer {
namespace {

constexpr size_t kMaxIssues = 128;
constexpr uint64_t kMaxHeaderBytes = 64ull << 20;

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

template <typename... Parts>
std::string concat(const Parts&... parts) {
    std::string out;
    out.reserve((std::string_view(parts).size() + ... + 0));
    ((out.append(std::string_view(parts))), ...);
    return out;
}

void add_issue(ValidationReport& report, std::string code, std::string message) {
    report.ok = false;
    if (report.issues.size() >= kMaxIssues) {
        if (report.issues.size() == kMaxIssues) {
            report.issues.push_back({"issue_limit", "further validation issues suppressed"});
        }
        return;
    }
    report.issues.push_back({std::move(code), std::move(message)});
}

bool read_string_member(const JsonValue& object, std::string_view key, std::string& out,
                        std::string& error, bool required) {
    const JsonValue* value = object.find(key);
    if (!value) {
        if (required) {
            error = concat("missing required member '", key, "'");
            return false;
        }
        return true;
    }
    if (!value->is_string()) {
        error = concat("member '", key, "' must be a string");
        return false;
    }
    out = value->string;
    return true;
}

bool read_u64_member(const JsonValue& object, std::string_view key, uint64_t& out,
                     std::string& error, bool required) {
    const JsonValue* value = object.find(key);
    if (!value) {
        if (required) {
            error = concat("missing required member '", key, "'");
            return false;
        }
        return true;
    }
    if (!value->is_number() || !value->is_integer || value->integer < 0) {
        error = concat("member '", key, "' must be a non-negative integer");
        return false;
    }
    out = static_cast<uint64_t>(value->integer);
    return true;
}

bool read_int64_member(const JsonValue& object, std::string_view key, int64_t& out,
                       std::string& error) {
    const JsonValue* value = object.find(key);
    if (!value) {
        error = concat("missing required member '", key, "'");
        return false;
    }
    if (!value->is_number() || !value->is_integer) {
        error = concat("member '", key, "' must be an integer");
        return false;
    }
    out = value->integer;
    return true;
}

bool reject_unknown_members(const JsonValue& object, const std::unordered_set<std::string>& allowed,
                            std::string_view where, std::string& error) {
    for (const auto& member : object.object) {
        if (allowed.find(member.first) == allowed.end()) {
            error = concat("unexpected member '", member.first, "' in ", where);
            return false;
        }
    }
    return true;
}

bool parse_tensor_entry(const std::string& name, const JsonValue& value, TensorHeader& out,
                        std::string& error) {
    if (!value.is_object()) {
        error = concat("tensor '", name, "' entry is not an object");
        return false;
    }
    static const std::unordered_set<std::string> kAllowed = {"dtype", "shape", "data_offsets"};
    if (!reject_unknown_members(value, kAllowed, concat("tensor '", name, "'"), error)) return false;

    const JsonValue* dtype = value.find("dtype");
    if (!dtype || !dtype->is_string()) {
        error = concat("tensor '", name, "' has no string dtype");
        return false;
    }
    DType parsed = DType::kUnknown;
    if (!parse_dtype(dtype->string, parsed)) {
        error = concat("tensor '", name, "' has unsupported dtype '", dtype->string, "'");
        return false;
    }
    const JsonValue* shape = value.find("shape");
    if (!shape || !shape->is_array()) {
        error = concat("tensor '", name, "' has no shape array");
        return false;
    }
    std::vector<int64_t> dims;
    dims.reserve(shape->array.size());
    for (const auto& dim : shape->array) {
        if (!dim.is_number() || !dim.is_integer) {
            error = concat("tensor '", name, "' has a non-integer shape entry");
            return false;
        }
        dims.push_back(dim.integer);
    }
    const JsonValue* offsets = value.find("data_offsets");
    if (!offsets || !offsets->is_array() || offsets->array.size() != 2) {
        error = concat("tensor '", name, "' has no two-entry data_offsets array");
        return false;
    }
    for (const auto& offset : offsets->array) {
        if (!offset.is_number() || !offset.is_integer || offset.integer < 0) {
            error = concat("tensor '", name, "' has a non-integer or negative data offset");
            return false;
        }
    }
    out.name = name;
    out.dtype = parsed;
    out.shape = std::move(dims);
    out.begin = static_cast<uint64_t>(offsets->array[0].integer);
    out.end = static_cast<uint64_t>(offsets->array[1].integer);
    return true;
}

void check_shard_structure(const ShardHeader& shard, ValidationReport& report) {
    const std::string where = shard.file.empty() ? std::string("<unnamed shard>") : shard.file;
    if (shard.file.empty()) {
        add_issue(report, "shard_missing_file", "shard header has no file name");
    }
    if (shard.header_size == 0) {
        add_issue(report, "shard_missing_header_size", concat(where, ": header_size is zero"));
    }
    const uint64_t expected_min = 8 + shard.header_size;
    if (shard.file_size < expected_min) {
        add_issue(report, "shard_size_too_small",
                  concat(where, ": file_size ", std::to_string(shard.file_size),
                         " is smaller than 8 + header_size ", std::to_string(expected_min)));
    }

    std::unordered_set<std::string> names;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(shard.tensors.size());
    for (const auto& tensor : shard.tensors) {
        if (!names.insert(tensor.name).second) {
            add_issue(report, "duplicate_tensor", concat(where, ": duplicate tensor '", tensor.name, "'"));
            continue;
        }
        if (tensor.dtype == DType::kUnknown) {
            add_issue(report, "unknown_dtype", concat(where, ": tensor '", tensor.name, "' has unknown dtype"));
            continue;
        }
        const int64_t elements = tensor.element_count();
        if (elements < 0) {
            add_issue(report, "shape_overflow",
                      concat(where, ": tensor '", tensor.name, "' shape product overflows int64"));
            continue;
        }
        for (int64_t dim : tensor.shape) {
            if (dim < 0) {
                add_issue(report, "negative_shape",
                          concat(where, ": tensor '", tensor.name, "' has a negative shape entry"));
            }
        }
        if (tensor.end < tensor.begin) {
            add_issue(report, "offset_reversed",
                      concat(where, ": tensor '", tensor.name, "' has data_offsets end < begin"));
            continue;
        }
        const uint64_t expected_bytes =
            static_cast<uint64_t>(elements) * static_cast<uint64_t>(dtype_bytes(tensor.dtype));
        if (tensor.byte_size() != expected_bytes) {
            add_issue(report, "offset_size_mismatch",
                      concat(where, ": tensor '", tensor.name, "' spans ",
                             std::to_string(tensor.byte_size()), " bytes but dtype*shape requires ",
                             std::to_string(expected_bytes)));
        }
        spans.emplace_back(tensor.begin, tensor.end);
    }

    std::sort(spans.begin(), spans.end());
    uint64_t cursor = 0;
    for (const auto& span : spans) {
        if (span.first != cursor) {
            add_issue(report, "payload_not_contiguous",
                      concat(where, ": payload offset ", std::to_string(span.first),
                             " does not continue at ", std::to_string(cursor)));
            if (span.first > cursor) cursor = span.first;
        }
        if (span.second > cursor) cursor = span.second;
    }
    if (!shard.tensors.empty() && shard.file_size >= expected_min) {
        const uint64_t expected_file_size = 8 + shard.header_size + cursor;
        if (shard.file_size != expected_file_size) {
            add_issue(report, "payload_end_mismatch",
                      concat(where, ": file_size ", std::to_string(shard.file_size),
                             " does not equal 8 + header_size + payload ",
                             std::to_string(expected_file_size)));
        }
    }
}

} // namespace

const char* dtype_name(DType dtype) {
    switch (dtype) {
    case DType::kU8: return "U8";
    case DType::kI8: return "I8";
    case DType::kF16: return "F16";
    case DType::kBF16: return "BF16";
    case DType::kUnknown: break;
    }
    return "UNKNOWN";
}

bool parse_dtype(std::string_view name, DType& out) {
    if (name == "U8") out = DType::kU8;
    else if (name == "I8") out = DType::kI8;
    else if (name == "F16") out = DType::kF16;
    else if (name == "BF16") out = DType::kBF16;
    else return false;
    return true;
}

size_t dtype_bytes(DType dtype) {
    switch (dtype) {
    case DType::kU8:
    case DType::kI8: return 1;
    case DType::kF16:
    case DType::kBF16: return 2;
    case DType::kUnknown: break;
    }
    return 0;
}

int64_t TensorHeader::element_count() const {
    int64_t total = 1;
    for (int64_t dim : shape) {
        if (dim < 0) return -1;
        if (dim == 0) return 0;
        if (total > std::numeric_limits<int64_t>::max() / dim) return -1;
        total *= dim;
    }
    return total;
}

const TensorHeader* ShardHeader::find(std::string_view name) const {
    for (const auto& tensor : tensors) {
        if (tensor.name == name) return &tensor;
    }
    return nullptr;
}

const std::string* TensorIndex::shard_for(std::string_view tensor) const {
    for (const auto& entry : weight_map) {
        if (entry.first == tensor) return &entry.second;
    }
    return nullptr;
}

const ManifestFile* RepoManifest::find(std::string_view name) const {
    for (const auto& file : files) {
        if (file.name == name) return &file;
    }
    return nullptr;
}

void ValidationReport::fail(std::string code, std::string message) {
    ok = false;
    issues.push_back({std::move(code), std::move(message)});
}

std::string ValidationReport::summary() const {
    std::string out = ok ? "PASS" : "FAIL";
    out += " tensors=" + std::to_string(tensors);
    out += " fractional_q4=" + std::to_string(fractional_q4_matrices);
    out += " skipped_shards=" + std::to_string(skipped_shards);
    out += " payload_bytes=" + std::to_string(payload_bytes);
    for (const auto& issue : issues) {
        out += "\n  " + issue.code + ": " + issue.message;
    }
    return out;
}

bool parse_shard_header_json(std::string_view json, ShardHeader& out, std::string& error) {
    JsonValue root;
    if (!parse_json(json, root, error)) return false;
    if (!root.is_object()) {
        error = "safetensors header is not a JSON object";
        return false;
    }
    out = ShardHeader{};
    const JsonValue* header = root.find("header");
    if (header) {
        static const std::unordered_set<std::string> kAllowed = {
            "repo", "revision", "file", "file_size", "content_range",
            "header_size", "header_sha256", "header"};
        if (!reject_unknown_members(root, kAllowed, "captured metadata", error)) return false;
        if (!header->is_object()) {
            error = "captured metadata member 'header' is not an object";
            return false;
        }
        if (!read_string_member(root, "file", out.file, error, true)) return false;
        if (!read_u64_member(root, "file_size", out.file_size, error, true)) return false;
        if (!read_u64_member(root, "header_size", out.header_size, error, true)) return false;
        if (!read_string_member(root, "revision", out.revision, error, false)) return false;
        if (!read_string_member(root, "header_sha256", out.header_sha256, error, false)) return false;
    } else {
        header = &root;
    }

    for (const auto& member : header->object) {
        if (member.first == "__metadata__") {
            if (!member.second.is_object()) {
                error = "safetensors '__metadata__' is not an object";
                return false;
            }
            continue;
        }
        TensorHeader tensor;
        if (!parse_tensor_entry(member.first, member.second, tensor, error)) return false;
        out.tensors.push_back(std::move(tensor));
    }
    return true;
}

bool parse_index_json(std::string_view json, TensorIndex& out, std::string& error) {
    JsonValue root;
    if (!parse_json(json, root, error)) return false;
    if (!root.is_object()) {
        error = "safetensors index is not a JSON object";
        return false;
    }
    out = TensorIndex{};
    const JsonValue* metadata = root.find("metadata");
    if (metadata) {
        if (!metadata->is_object()) {
            error = "safetensors index 'metadata' is not an object";
            return false;
        }
        if (!read_int64_member(*metadata, "total_size", out.total_size, error)) return false;
    }
    const JsonValue* weight_map = root.find("weight_map");
    if (!weight_map || !weight_map->is_object()) {
        error = "safetensors index has no 'weight_map' object";
        return false;
    }
    out.weight_map.reserve(weight_map->object.size());
    for (const auto& member : weight_map->object) {
        if (!member.second.is_string()) {
            error = concat("index entry '", member.first, "' is not a shard name string");
            return false;
        }
        out.weight_map.emplace_back(member.first, member.second.string);
    }
    return true;
}

bool parse_manifest_json(std::string_view json, RepoManifest& out, std::string& error) {
    JsonValue root;
    if (!parse_json(json, root, error)) return false;
    if (!root.is_object()) {
        error = "repo manifest is not a JSON object";
        return false;
    }
    out = RepoManifest{};
    if (!read_string_member(root, "revision", out.revision, error, true)) return false;
    const JsonValue* files = root.find("files");
    if (!files || !files->is_array()) {
        error = "repo manifest has no 'files' array";
        return false;
    }
    out.files.reserve(files->array.size());
    for (const auto& entry : files->array) {
        if (!entry.is_object()) {
            error = "repo manifest 'files' entry is not an object";
            return false;
        }
        ManifestFile file;
        if (!read_string_member(entry, "rfilename", file.name, error, true)) return false;
        if (!read_u64_member(entry, "size", file.size, error, true)) return false;
        out.files.push_back(std::move(file));
    }
    return true;
}

bool read_safetensors_header(const std::filesystem::path& path, ShardHeader& out,
                             std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = concat("cannot open '", path.filename().string(), "'");
        return false;
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    if (size < 8) {
        error = "file is shorter than the 8-byte SafeTensors length prefix";
        return false;
    }
    stream.seekg(0, std::ios::beg);
    uint8_t prefix[8] = {};
    if (!stream.read(reinterpret_cast<char*>(prefix), 8)) {
        error = "cannot read the 8-byte SafeTensors length prefix";
        return false;
    }
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | prefix[i];
    if (header_len == 0 || header_len > kMaxHeaderBytes) {
        error = "SafeTensors header length is zero or above the 64 MiB guard";
        return false;
    }
    if (static_cast<uint64_t>(size) < 8 + header_len) {
        error = "SafeTensors header length exceeds the file size";
        return false;
    }
    std::string json(static_cast<size_t>(header_len), '\0');
    if (!stream.read(json.data(), static_cast<std::streamsize>(header_len))) {
        error = "cannot read the SafeTensors header bytes";
        return false;
    }
    ShardHeader parsed;
    if (!parse_shard_header_json(json, parsed, error)) return false;
    parsed.file = path.filename().string();
    parsed.file_size = static_cast<uint64_t>(size);
    parsed.header_size = header_len;
    char digest[65];
    detail::sha256_hex(json.data(), json.size(), digest);
    parsed.header_sha256 = digest;
    out = std::move(parsed);
    return true;
}

std::vector<std::string> canonical_language_tensor_names(int64_t layers) {
    static const char* kAttn[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"};
    static const char* kMlp[] = {"gate_proj", "up_proj", "down_proj"};
    static const char* kNorms[] = {"input_layernorm.weight", "post_attention_layernorm.weight",
                                   "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"};
    static const char* kTriplet[] = {"weight_packed", "weight_scale", "weight_offset"};
    std::vector<std::string> names;
    if (layers < 0) return names;
    names.reserve(static_cast<size_t>(layers) * 28 + 9);
    for (const char* suffix : kTriplet) {
        names.push_back(concat("lm_head.", suffix));
        names.push_back(concat("model.language_model.embed_tokens.", suffix));
    }
    names.emplace_back("model.language_model.norm.weight");
    for (int64_t layer = 0; layer < layers; ++layer) {
        const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        for (const char* norm : kNorms) names.push_back(prefix + norm);
        for (const char* attn : kAttn) {
            for (const char* suffix : kTriplet) {
                names.push_back(prefix + "self_attn." + attn + "." + suffix);
            }
        }
        for (const char* mlp : kMlp) {
            for (const char* suffix : kTriplet) {
                names.push_back(prefix + "mlp." + mlp + "." + suffix);
            }
        }
    }
    return names;
}

bool is_vision_tensor(std::string_view name) {
    return name.size() >= 13 && name.compare(0, 13, "model.vision_") == 0;
}

ValidationReport validate_model(const ModelValidationInput& input) {
    ValidationReport report;
    std::vector<const ShardHeader*> loaded;
    std::unordered_set<std::string> skipped;
    std::unordered_set<std::string> seen_files;

    for (const auto& shard : input.shards) {
        check_shard_structure(shard, report);
        if (!shard.file.empty() && !seen_files.insert(shard.file).second) {
            add_issue(report, "duplicate_shard", concat("shard '", shard.file, "' appears twice"));
        }
        if (input.manifest) {
            if (const ManifestFile* file = input.manifest->find(shard.file)) {
                if (file->size != shard.file_size) {
                    add_issue(report, "shard_size_mismatch",
                              concat(shard.file, ": manifest size ", std::to_string(file->size),
                                     " != header size ", std::to_string(shard.file_size)));
                }
            } else {
                add_issue(report, "shard_not_in_manifest",
                          concat("shard '", shard.file, "' is absent from the repo manifest"));
            }
            if (!input.manifest->revision.empty() && !shard.revision.empty() &&
                shard.revision != input.manifest->revision) {
                add_issue(report, "shard_revision_mismatch",
                          concat(shard.file, ": revision ", shard.revision, " != manifest ",
                                 input.manifest->revision));
            }
        }

        bool has_vision = false;
        bool has_text = false;
        for (const auto& tensor : shard.tensors) {
            if (is_vision_tensor(tensor.name)) has_vision = true;
            else has_text = true;
        }
        if (input.text_only && has_vision) {
            if (has_text) {
                add_issue(report, "vision_tensor_in_text_shard",
                          concat(shard.file, ": shard mixes vision and language tensors"));
            } else {
                skipped.insert(shard.file);
                ++report.skipped_shards;
                continue;
            }
        }
        loaded.push_back(&shard);
    }

    std::unordered_map<std::string, const ShardHeader*> owner;
    std::unordered_map<std::string, const TensorHeader*> tensors;
    for (const ShardHeader* shard : loaded) {
        report.payload_bytes += shard->file_size - 8 - shard->header_size;
        for (const auto& tensor : shard->tensors) {
            const auto inserted = owner.emplace(tensor.name, shard);
            if (!inserted.second) {
                add_issue(report, "duplicate_tensor_across_shards",
                          concat("tensor '", tensor.name, "' appears in ", inserted.first->second->file,
                                 " and ", shard->file));
                continue;
            }
            tensors.emplace(tensor.name, &tensor);
        }
    }
    report.tensors = tensors.size();

    // Index cross-check: the index is the only authority for shard placement, so
    // a tensor that exists in a shard but not in the index (or vice versa) is a
    // fail-closed condition.
    if (input.index) {
        for (const auto& entry : input.index->weight_map) {
            const std::string& name = entry.first;
            const std::string& file = entry.second;
            if (skipped.count(file)) {
                if (!is_vision_tensor(name)) {
                    add_issue(report, "index_vision_shard_mismatch",
                              concat("tensor '", name, "' maps to skipped shard ", file,
                                     " but is not a vision tensor"));
                }
                continue;
            }
            const auto owned = owner.find(name);
            if (owned == owner.end()) {
                add_issue(report, "index_tensor_missing",
                          concat("index tensor '", name, "' is absent from shard ", file));
                continue;
            }
            if (owned->second->file != file) {
                add_issue(report, "index_shard_mismatch",
                          concat("index maps '", name, "' to ", file, " but the header places it in ",
                                 owned->second->file));
            }
        }
        for (const auto& entry : tensors) {
            const std::string* file = input.index->shard_for(entry.first);
            if (!file) {
                add_issue(report, "tensor_not_in_index",
                          concat("tensor '", entry.first, "' is absent from the index weight_map"));
            }
        }
        if (input.index->total_size >= 0 && skipped.empty()) {
            const uint64_t expected = static_cast<uint64_t>(input.index->total_size);
            if (expected != report.payload_bytes) {
                add_issue(report, "index_total_size_mismatch",
                          concat("index total_size ", std::to_string(expected),
                                 " != summed payload ", std::to_string(report.payload_bytes)));
            }
        }
    }

    // Quantized triplet consistency: packed codes, fp16 scale and the fp16
    // fractional offset (language) or fp16 min (vision affine) must agree on
    // rows and on the group width, otherwise the loader would index past the
    // scale/offset arrays.
    const auto has = [&](const std::string& name) { return tensors.find(name) != tensors.end(); };
    for (const auto& entry : tensors) {
        const TensorHeader& tensor = *entry.second;
        if (ends_with(tensor.name, ".weight_offset")) {
            ++report.fractional_q4_matrices;
            const std::string base = tensor.name.substr(0, tensor.name.size() - 14);
            const TensorHeader* packed = has(base + ".weight_packed") ? tensors.at(base + ".weight_packed") : nullptr;
            const TensorHeader* scale = has(base + ".weight_scale") ? tensors.at(base + ".weight_scale") : nullptr;
            if (!packed || !scale) {
                add_issue(report, "fractional_q4_triplet_incomplete",
                          concat("'", base, "' has no packed/scale/offset triplet"));
                continue;
            }
            if (tensor.dtype != DType::kF16 || scale->dtype != DType::kF16 ||
                packed->dtype != DType::kU8) {
                add_issue(report, "fractional_q4_dtype_mismatch",
                          concat("'", base, "' triplet must be U8 packed + F16 scale/offset"));
            }
            if (tensor.shape != scale->shape) {
                add_issue(report, "fractional_q4_offset_shape_mismatch",
                          concat("'", base, "' offset shape differs from scale shape"));
            }
            if (tensor.shape.size() != 2 || packed->shape.size() != 2) {
                add_issue(report, "fractional_q4_rank_mismatch",
                          concat("'", base, "' packed/scale/offset must be rank 2"));
                continue;
            }
            if (tensor.shape[0] <= 0 || tensor.shape[1] <= 0) {
                add_issue(report, "fractional_q4_empty_matrix",
                          concat("'", base, "' has a non-positive row or group count"));
                continue;
            }
            if (packed->shape[0] != tensor.shape[0] ||
                packed->shape[1] != tensor.shape[1] * kPackedBytesPerFractionalGroup) {
                add_issue(report, "fractional_q4_packed_shape_mismatch",
                          concat("'", base, "' packed shape must be [", std::to_string(tensor.shape[0]),
                                 ", ", std::to_string(tensor.shape[1] * kPackedBytesPerFractionalGroup),
                                 "]"));
            }
        } else if (ends_with(tensor.name, ".weight_min")) {
            const std::string base = tensor.name.substr(0, tensor.name.size() - 11);
            const TensorHeader* packed = has(base + ".weight_packed") ? tensors.at(base + ".weight_packed") : nullptr;
            const TensorHeader* scale = has(base + ".weight_scale") ? tensors.at(base + ".weight_scale") : nullptr;
            if (!packed || !scale) {
                add_issue(report, "vision_affine_triplet_incomplete",
                          concat("'", base, "' has no packed/scale/min triplet"));
                continue;
            }
            if (tensor.dtype != DType::kF16 || scale->dtype != DType::kF16 ||
                packed->dtype != DType::kU8) {
                add_issue(report, "vision_affine_dtype_mismatch",
                          concat("'", base, "' triplet must be U8 packed + F16 scale/min"));
            }
            if (tensor.shape != scale->shape) {
                add_issue(report, "vision_affine_min_shape_mismatch",
                          concat("'", base, "' min shape differs from scale shape"));
            }
            if (packed->shape.size() != 2 || scale->shape.size() != 2) {
                add_issue(report, "vision_affine_rank_mismatch",
                          concat("'", base, "' packed/scale/min must be rank 2"));
                continue;
            }
            if (packed->shape[0] != scale->shape[0] ||
                packed->shape[1] != scale->shape[1] * (kVisionAffineGroupSize / 2)) {
                add_issue(report, "vision_affine_packed_shape_mismatch",
                          concat("'", base, "' packed shape must be [", std::to_string(scale->shape[0]),
                                 ", ", std::to_string(scale->shape[1] * (kVisionAffineGroupSize / 2)), "]"));
            }
        } else if (tensor.dtype == DType::kI8) {
            const TensorHeader* scale = has(tensor.name + "_scale") ? tensors.at(tensor.name + "_scale") : nullptr;
            if (!scale) {
                add_issue(report, "int8_scale_missing",
                          concat("'", tensor.name, "' has no '_scale' companion"));
                continue;
            }
            if (scale->dtype != DType::kF16) {
                add_issue(report, "int8_scale_dtype_mismatch",
                          concat("'", tensor.name, "_scale' must be F16"));
            }
            if (tensor.shape.size() != 2 || scale->shape.size() != 2 ||
                tensor.shape[0] != scale->shape[0] ||
                tensor.shape[1] != scale->shape[1] * kVisionAffineGroupSize) {
                add_issue(report, "int8_group_shape_mismatch",
                          concat("'", tensor.name, "' shape must be [rows, groups*",
                                 std::to_string(kVisionAffineGroupSize), "]"));
            }
        }
    }

    if (input.expectations.require_language_tensors) {
        for (const auto& name : canonical_language_tensor_names(input.expectations.language_layers)) {
            if (!tensors.count(name)) {
                add_issue(report, "required_tensor_missing", concat("missing canonical tensor '", name, "'"));
            }
        }
    }
    if (input.expectations.require_vision_tensors && !skipped.empty()) {
        add_issue(report, "vision_tensors_required_but_skipped",
                  "vision tensors were requested but a vision shard was excluded");
    }
    if (input.expectations.tensor_count != 0 && skipped.empty() &&
        report.tensors != input.expectations.tensor_count) {
        add_issue(report, "tensor_count_mismatch",
                  concat("loaded ", std::to_string(report.tensors), " tensors, expected ",
                         std::to_string(input.expectations.tensor_count)));
    }
    if (input.expectations.fractional_q4_matrices != 0 &&
        report.fractional_q4_matrices != input.expectations.fractional_q4_matrices) {
        add_issue(report, "fractional_q4_count_mismatch",
                  concat("found ", std::to_string(report.fractional_q4_matrices),
                         " fractional_q4 matrices, expected ",
                         std::to_string(input.expectations.fractional_q4_matrices)));
    }
    return report;
}

} // namespace uka::glimmer
