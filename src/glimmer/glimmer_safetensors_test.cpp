#include "uka/glimmer_safetensors.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Fail-closed unit tests for the canonical Muse Glimmer 1.5 30B packed
// SafeTensors header/index validator.
//
// The fixtures are generated in-process and written to a temporary directory as
// real `.safetensors` files (8-byte LE length prefix + JSON header + zero
// payload). No model weight bytes are read, downloaded, or required.
//
// `--handoff <dir>` additionally validates the pinned official header snapshots
// captured in the implementation handoff (`metadata/*.header.json` plus the
// upstream index/manifest). That mode is optional so the test also runs without
// the gitignored handoff directory.

namespace {

using uka::glimmer::DType;
using uka::glimmer::ModelExpectations;
using uka::glimmer::ModelValidationInput;
using uka::glimmer::RepoManifest;
using uka::glimmer::ShardHeader;
using uka::glimmer::TensorIndex;
using uka::glimmer::ValidationReport;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

void print_issues(const ValidationReport& report) {
    for (const auto& issue : report.issues) {
        std::fprintf(stderr, "  issue %s: %s\n", issue.code.c_str(), issue.message.c_str());
    }
}

void expect_ok(const ValidationReport& report, const std::string& what) {
    if (!report.ok) {
        std::fprintf(stderr, "FAIL %s: expected PASS\n", what.c_str());
        print_issues(report);
        ++g_failures;
    }
}

void expect_fail(const ValidationReport& report, std::initializer_list<const char*> codes,
                 const std::string& what) {
    if (report.ok) {
        std::fprintf(stderr, "FAIL %s: expected FAIL, validator accepted the input\n", what.c_str());
        ++g_failures;
        return;
    }
    for (const auto& issue : report.issues) {
        for (const char* code : codes) {
            if (issue.code == code) return;
        }
    }
    std::fprintf(stderr, "FAIL %s: none of the expected issue codes was reported\n", what.c_str());
    print_issues(report);
    ++g_failures;
}

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (char c : text) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

bool replace_once(std::string& text, const std::string& from, const std::string& to,
                  const std::string& what) {
    const size_t pos = text.find(from);
    if (pos == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: patch target '%s' not found\n", what.c_str(), from.c_str());
        ++g_failures;
        return false;
    }
    text.replace(pos, from.size(), to);
    return true;
}

bool read_text_file(const std::filesystem::path& path, std::string& out) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return false;
    out.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    return true;
}

struct Entry {
    std::string name;
    DType dtype = DType::kUnknown;
    std::vector<int64_t> shape;
};

uint64_t byte_size(const Entry& entry) {
    int64_t elements = 1;
    for (int64_t dim : entry.shape) elements *= dim;
    return static_cast<uint64_t>(elements) *
           static_cast<uint64_t>(uka::glimmer::dtype_bytes(entry.dtype));
}

struct Built {
    std::string json;
    uint64_t payload = 0;
    uint64_t file_size = 0;
};

Built make_shard(const std::vector<Entry>& entries) {
    Built out;
    std::string json = "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t cursor = 0;
    for (const auto& entry : entries) {
        const uint64_t bytes = byte_size(entry);
        json += ",\"" + json_escape(entry.name) + "\":{\"dtype\":\"";
        json += uka::glimmer::dtype_name(entry.dtype);
        json += "\",\"shape\":[";
        for (size_t i = 0; i < entry.shape.size(); ++i) {
            if (i) json += ",";
            json += std::to_string(entry.shape[i]);
        }
        json += "],\"data_offsets\":[" + std::to_string(cursor) + "," +
                std::to_string(cursor + bytes) + "]}";
        cursor += bytes;
    }
    json += "}";
    out.json = json;
    out.payload = cursor;
    out.file_size = 8 + out.json.size() + out.payload;
    return out;
}

std::string make_index(const std::vector<std::pair<std::string, std::string>>& weight_map,
                       uint64_t total_size) {
    std::string json =
        "{\"metadata\":{\"total_size\":" + std::to_string(total_size) + "},\"weight_map\":{";
    bool first = true;
    for (const auto& entry : weight_map) {
        if (!first) json += ",";
        first = false;
        json += "\"" + json_escape(entry.first) + "\":\"" + json_escape(entry.second) + "\"";
    }
    json += "}}";
    return json;
}

std::string make_manifest(const std::string& revision,
                          const std::vector<std::pair<std::string, uint64_t>>& files) {
    std::string json = "{\"revision\":\"" + json_escape(revision) + "\",\"files\":[";
    bool first = true;
    for (const auto& file : files) {
        if (!first) json += ",";
        first = false;
        json += "{\"rfilename\":\"" + json_escape(file.first) + "\",\"size\":" +
                std::to_string(file.second) + "}";
    }
    json += "]}";
    return json;
}

constexpr const char* kRevision = "8f3a0b1c2d3e4f5061728394a5b6c7d8e9f00a1b";
const char* const kTextFile = "model-00001-of-00002.safetensors";
const char* const kVisionFile = "model-00002-of-00002.safetensors";

// ---------------------------------------------------------------------------
// Fixture: one decoder layer of the language model plus a vision-only shard
// ---------------------------------------------------------------------------
struct Fixture {
    std::vector<Entry> text;
    std::vector<Entry> vision;
};

Fixture base_fixture() {
    Fixture fixture;
    const auto add_matrix = [&fixture](const std::string& base, int64_t rows, int64_t cols) {
        fixture.text.push_back({base + ".weight_packed", DType::kU8, {rows, cols / 2}});
        fixture.text.push_back({base + ".weight_scale", DType::kF16, {rows, cols / 256}});
        fixture.text.push_back({base + ".weight_offset", DType::kF16, {rows, cols / 256}});
    };
    add_matrix("lm_head", 8, 512);
    add_matrix("model.language_model.embed_tokens", 8, 512);
    fixture.text.push_back({"model.language_model.norm.weight", DType::kBF16, {512}});
    const std::string layer = "model.language_model.layers.0.";
    for (const char* norm : {"input_layernorm.weight", "post_attention_layernorm.weight",
                             "pre_feedforward_layernorm.weight",
                             "post_feedforward_layernorm.weight"}) {
        fixture.text.push_back({layer + norm, DType::kBF16, {512}});
    }
    for (const char* projection :
         {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
          "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
        add_matrix(layer + projection, 8, 512);
    }

    const std::string tower = "model.vision_tower.layers.0.";
    fixture.vision.push_back({tower + "attn.q_proj.weight_packed", DType::kU8, {8, 32}});
    fixture.vision.push_back({tower + "attn.q_proj.weight_scale", DType::kF16, {8, 2}});
    fixture.vision.push_back({tower + "attn.q_proj.weight_min", DType::kF16, {8, 2}});
    fixture.vision.push_back({tower + "attn.v_proj.weight", DType::kI8, {8, 64}});
    fixture.vision.push_back({tower + "attn.v_proj.weight_scale", DType::kF16, {8, 2}});
    fixture.vision.push_back({tower + "norm1.weight", DType::kBF16, {64}});
    return fixture;
}

size_t fractional_q4_count(const Fixture& fixture) {
    size_t count = 0;
    for (const auto& entry : fixture.text) {
        if (entry.name.size() >= 14 &&
            entry.name.compare(entry.name.size() - 14, 14, ".weight_offset") == 0) {
            ++count;
        }
    }
    return count;
}

struct Case {
    std::string text_json;
    std::string vision_json;
    std::string index_json;
    std::string manifest_json;
    std::string text_file = kTextFile;
    std::string vision_file = kVisionFile;
    std::string revision = kRevision;
    uint64_t text_file_size = 0;
    uint64_t vision_file_size = 0;
    uint64_t text_payload = 0;
    uint64_t vision_payload = 0;
};

Case make_case(const Fixture& fixture) {
    const Built text = make_shard(fixture.text);
    const Built vision = make_shard(fixture.vision);
    std::vector<std::pair<std::string, std::string>> weight_map;
    weight_map.reserve(fixture.text.size() + fixture.vision.size());
    for (const auto& entry : fixture.text) weight_map.emplace_back(entry.name, kTextFile);
    for (const auto& entry : fixture.vision) weight_map.emplace_back(entry.name, kVisionFile);

    Case out;
    out.text_json = text.json;
    out.vision_json = vision.json;
    out.text_file_size = text.file_size;
    out.vision_file_size = vision.file_size;
    out.text_payload = text.payload;
    out.vision_payload = vision.payload;
    out.index_json = make_index(weight_map, text.payload + vision.payload);
    out.manifest_json =
        make_manifest(kRevision, {{kTextFile, text.file_size}, {kVisionFile, vision.file_size}});
    return out;
}

ModelExpectations text_expectations(const Fixture& fixture) {
    ModelExpectations expectations;
    expectations.language_layers = 1;
    expectations.require_language_tensors = true;
    expectations.tensor_count = fixture.text.size();
    expectations.fractional_q4_matrices = fractional_q4_count(fixture);
    return expectations;
}

ModelExpectations full_expectations(const Fixture& fixture) {
    ModelExpectations expectations = text_expectations(fixture);
    expectations.require_vision_tensors = true;
    expectations.tensor_count = fixture.text.size() + fixture.vision.size();
    return expectations;
}

ValidationReport run_case(const Case& c, const ModelExpectations& expectations, bool text_only,
                          bool use_index = true, bool use_manifest = true) {
    ValidationReport report;
    ShardHeader text;
    ShardHeader vision;
    std::string error;
    if (!uka::glimmer::parse_shard_header_json(c.text_json, text, error)) {
        report.fail("parse_error", "text shard: " + error);
        return report;
    }
    if (!uka::glimmer::parse_shard_header_json(c.vision_json, vision, error)) {
        report.fail("parse_error", "vision shard: " + error);
        return report;
    }
    text.file = c.text_file;
    text.revision = c.revision;
    text.file_size = c.text_file_size;
    text.header_size = c.text_json.size();
    vision.file = c.vision_file;
    vision.revision = c.revision;
    vision.file_size = c.vision_file_size;
    vision.header_size = c.vision_json.size();

    ModelValidationInput input;
    input.shards = {text, vision};
    TensorIndex index;
    RepoManifest manifest;
    if (use_index) {
        if (!uka::glimmer::parse_index_json(c.index_json, index, error)) {
            report.fail("parse_error", "index: " + error);
            return report;
        }
        input.index = &index;
    }
    if (use_manifest) {
        if (!uka::glimmer::parse_manifest_json(c.manifest_json, manifest, error)) {
            report.fail("parse_error", "manifest: " + error);
            return report;
        }
        input.manifest = &manifest;
    }
    input.expectations = expectations;
    input.text_only = text_only;
    return uka::glimmer::validate_model(input);
}

// ---------------------------------------------------------------------------
// Positive cases
// ---------------------------------------------------------------------------
void run_positive_cases(const Fixture& fixture) {
    const Case c = make_case(fixture);

    const ValidationReport text = run_case(c, text_expectations(fixture), true);
    expect_ok(text, "language-only model with the vision shard excluded");
    check(text.skipped_shards == 1, "vision shard is skipped in text-only mode");
    check(text.tensors == fixture.text.size(), "text-only tensor count");
    check(text.fractional_q4_matrices == fractional_q4_count(fixture), "text-only fractional_q4 count");
    check(text.payload_bytes == c.text_payload, "text-only payload bytes");

    const ValidationReport full = run_case(c, full_expectations(fixture), false);
    expect_ok(full, "full model including the vision shard");
    check(full.skipped_shards == 0, "full mode skips no shard");
    check(full.tensors == fixture.text.size() + fixture.vision.size(), "full tensor count");
    check(full.payload_bytes == c.text_payload + c.vision_payload, "full payload bytes");

    // The index and manifest are optional: header-only validation still works.
    const ValidationReport bare = run_case(c, text_expectations(fixture), true, false, false);
    expect_ok(bare, "header-only validation without index or manifest");
    check(bare.tensors == fixture.text.size(), "header-only tensor count");

    // The capture wrapper produced by the metadata snapshot tool must parse.
    {
        std::string wrapper = "{\"repo\":\"meta-models/test\",\"revision\":\"" + c.revision +
                              "\",\"file\":\"" + kTextFile + "\",\"file_size\":" +
                              std::to_string(c.text_file_size) + ",\"content_range\":\"bytes 0-9/10\"," +
                              "\"header_size\":" + std::to_string(c.text_json.size()) +
                              ",\"header_sha256\":\"00\",\"header\":" + c.text_json + "}";
        ShardHeader parsed;
        std::string error;
        check(uka::glimmer::parse_shard_header_json(wrapper, parsed, error),
              "capture wrapper parses: " + error);
        check(parsed.file == kTextFile, "capture wrapper file name");
        check(parsed.revision == c.revision, "capture wrapper revision");
        check(parsed.file_size == c.text_file_size, "capture wrapper file size");
        check(parsed.header_size == c.text_json.size(), "capture wrapper header size");
        check(parsed.tensors.size() == fixture.text.size(), "capture wrapper tensor count");

        std::string extra = wrapper;
        replace_once(extra, "\"repo\":", "\"unexpected\":1,\"repo\":", "wrapper extra member");
        ShardHeader rejected;
        check(!uka::glimmer::parse_shard_header_json(extra, rejected, error),
              "capture wrapper rejects unknown members");
    }
}

// ---------------------------------------------------------------------------
// Negative cases: every anomaly must be reported, never repaired
// ---------------------------------------------------------------------------
void run_negative_cases(const Fixture& fixture) {
    const Case base = make_case(fixture);
    const ModelExpectations text_exp = text_expectations(fixture);
    const ModelExpectations full_exp = full_expectations(fixture);

    // Byte spans of the first fixture tensors, so the patches below stay valid
    // if the fixture shapes change.
    uint64_t cursor = 0;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const auto& entry : fixture.text) {
        spans.emplace_back(cursor, cursor + byte_size(entry));
        cursor += byte_size(entry);
    }
    const auto span_text = [&spans](size_t index) {
        return "\"data_offsets\":[" + std::to_string(spans[index].first) + "," +
               std::to_string(spans[index].second) + "]";
    };

    // Missing canonical tensor.
    {
        Fixture mutated = fixture;
        mutated.text.erase(
            std::remove_if(mutated.text.begin(), mutated.text.end(),
                           [](const Entry& e) {
                               return e.name == "model.language_model.layers.0.mlp.down_proj.weight_offset";
                           }),
            mutated.text.end());
        expect_fail(run_case(make_case(mutated), text_exp, true), {"required_tensor_missing"},
                    "missing canonical tensor");
    }
    // Duplicate tensor name inside one shard (duplicate JSON key).
    {
        Fixture mutated = fixture;
        mutated.text.push_back(mutated.text.front());
        expect_fail(run_case(make_case(mutated), text_exp, true), {"parse_error", "duplicate_tensor"},
                    "duplicate tensor key");
    }
    // Packed shape inconsistent with the gs256 group count.
    {
        Case c = base;
        replace_once(c.text_json, "\"shape\":[8,256]", "\"shape\":[8,128]", "packed shape");
        expect_fail(run_case(c, text_exp, true), {"fractional_q4_packed_shape_mismatch"},
                    "fractional_q4 packed shape mismatch");
    }
    // Byte span larger than the payload: the offset would read past the file.
    {
        Case c = base;
        replace_once(c.text_json, span_text(0), "\"data_offsets\":[0,999999]", "out of range");
        expect_fail(run_case(c, text_exp, true), {"payload_end_mismatch", "offset_size_mismatch"},
                    "data offset beyond the payload");
    }
    // Overlapping spans.
    {
        Case c = base;
        replace_once(c.text_json, span_text(1), span_text(0), "overlap");
        expect_fail(run_case(c, text_exp, true), {"payload_not_contiguous"}, "overlapping data offsets");
    }
    // Reversed span.
    {
        Case c = base;
        replace_once(c.text_json, span_text(0),
                     "\"data_offsets\":[" + std::to_string(spans[0].second) + ",0]", "reversed");
        expect_fail(run_case(c, text_exp, true), {"offset_reversed"}, "reversed data offsets");
    }
    // A trailing byte after the header object.
    {
        Case c = base;
        c.text_json += "x";
        expect_fail(run_case(c, text_exp, true), {"parse_error"}, "trailing garbage after the header");
    }
    // Unknown dtype.
    {
        Case c = base;
        replace_once(c.text_json, "\"dtype\":\"U8\"", "\"dtype\":\"U4\"", "unknown dtype");
        expect_fail(run_case(c, text_exp, true), {"parse_error", "unknown_dtype"}, "unknown dtype");
    }
    // Index placement disagrees with the header.
    {
        Case c = base;
        replace_once(c.index_json, std::string("\"") + kTextFile + "\"",
                     std::string("\"") + kVisionFile + "\"", "index shard");
        expect_fail(run_case(c, full_exp, false), {"index_shard_mismatch"}, "index shard mismatch");
    }
    // A language tensor mapped onto the skipped vision shard.
    {
        Case c = base;
        replace_once(c.index_json, std::string("\"") + kTextFile + "\"",
                     std::string("\"") + kVisionFile + "\"", "index vision shard");
        expect_fail(run_case(c, text_exp, true), {"index_vision_shard_mismatch"},
                    "language tensor mapped to the skipped vision shard");
    }
    // Tensor present in a shard but absent from the index.
    {
        Case c = base;
        replace_once(c.index_json,
                     "\"lm_head.weight_scale\":\"" + std::string(kTextFile) + "\",", "",
                     "index missing entry");
        expect_fail(run_case(c, text_exp, true), {"tensor_not_in_index"},
                    "tensor absent from the index");
    }
    // Index entry that no shard provides.
    {
        Case c = base;
        const size_t end = c.index_json.rfind("}}");
        c.index_json.insert(end, ",\"ghost.weight\":\"" + std::string(kTextFile) + "\"");
        expect_fail(run_case(c, text_exp, true), {"index_tensor_missing"},
                    "index entry with no shard tensor");
    }
    // Manifest size disagrees with the header arithmetic.
    {
        Case c = base;
        replace_once(c.manifest_json, "\"size\":" + std::to_string(c.text_file_size),
                     "\"size\":" + std::to_string(c.text_file_size + 1), "manifest size");
        expect_fail(run_case(c, text_exp, true), {"shard_size_mismatch"}, "manifest size mismatch");
    }
    // Revision mismatch between the pinned manifest and the captured header.
    {
        Case c = base;
        replace_once(c.manifest_json, kRevision, "0000000000000000000000000000000000000000",
                     "manifest revision");
        expect_fail(run_case(c, text_exp, true), {"shard_revision_mismatch"}, "revision mismatch");
    }
    // Vision tensor mixed into a language shard must never be skipped silently.
    {
        Fixture mutated = fixture;
        mutated.text.push_back({"model.vision_tower.ln_pre.weight", DType::kBF16, {64}});
        expect_fail(run_case(make_case(mutated), text_exp, true), {"vision_tensor_in_text_shard"},
                    "vision tensor inside a language shard");
    }
    // Exact tensor count mismatch.
    {
        Case c = base;
        ModelExpectations expectations = full_exp;
        expectations.tensor_count += 1;
        expect_fail(run_case(c, expectations, false), {"tensor_count_mismatch"},
                    "tensor count mismatch");
    }
    // Exact fractional_q4 matrix count mismatch.
    {
        Case c = base;
        ModelExpectations expectations = text_exp;
        expectations.fractional_q4_matrices += 1;
        expect_fail(run_case(c, expectations, true), {"fractional_q4_count_mismatch"},
                    "fractional_q4 count mismatch");
    }
    // The same shard file listed twice.
    {
        Case c = base;
        c.vision_file = kTextFile;
        expect_fail(run_case(c, text_exp, true), {"duplicate_shard"}, "duplicate shard file");
    }
    // Incomplete fractional_q4 triplet (offset without scale).
    {
        Fixture mutated = fixture;
        mutated.text.erase(
            std::remove_if(mutated.text.begin(), mutated.text.end(),
                           [](const Entry& e) { return e.name == "lm_head.weight_scale"; }),
            mutated.text.end());
        expect_fail(run_case(make_case(mutated), text_exp, true),
                    {"fractional_q4_triplet_incomplete"}, "incomplete fractional_q4 triplet");
    }
    // int8 weight without its fp16 group scale companion.
    {
        Fixture mutated = fixture;
        mutated.vision.erase(
            std::remove_if(mutated.vision.begin(), mutated.vision.end(),
                           [](const Entry& e) {
                               return e.name == "model.vision_tower.layers.0.attn.v_proj.weight_scale";
                           }),
            mutated.vision.end());
        expect_fail(run_case(make_case(mutated), full_exp, false), {"int8_scale_missing"},
                    "int8 weight without a scale companion");
    }
    // Index total_size disagrees with the summed payload.
    {
        Case c = base;
        replace_once(c.index_json, "\"total_size\":" + std::to_string(c.text_payload + c.vision_payload),
                     "\"total_size\":" + std::to_string(c.text_payload + c.vision_payload + 1),
                     "index total_size");
        expect_fail(run_case(c, full_exp, false), {"index_total_size_mismatch"},
                    "index total_size mismatch");
    }
    // Vision tensors requested while a vision shard is excluded.
    {
        Case c = base;
        ModelExpectations expectations = text_exp;
        expectations.require_vision_tensors = true;
        expect_fail(run_case(c, expectations, true), {"vision_tensors_required_but_skipped"},
                    "vision tensors required in text-only mode");
    }
    // Index and manifest parsers reject structural damage.
    {
        TensorIndex index;
        std::string error;
        check(!uka::glimmer::parse_index_json("{\"weight_map\":5}", index, error),
              "index rejects a non-object weight_map");
        RepoManifest manifest;
        check(!uka::glimmer::parse_manifest_json("{\"revision\":\"x\"}", manifest, error),
              "manifest rejects a missing files array");
        check(!uka::glimmer::parse_manifest_json(
                  "{\"revision\":\"x\",\"files\":[{\"rfilename\":\"a\"}]}", manifest, error),
              "manifest rejects a file without a size");
    }
}

// ---------------------------------------------------------------------------
// On-disk SafeTensors reading and truncation
// ---------------------------------------------------------------------------
void write_bytes(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string safetensors_bytes(const Built& shard) {
    std::string out(8, '\0');
    uint64_t length = shard.json.size();
    for (int i = 0; i < 8; ++i) {
        out[static_cast<size_t>(i)] = static_cast<char>(length & 0xFF);
        length >>= 8;
    }
    out += shard.json;
    out.append(static_cast<size_t>(shard.payload), '\0');
    return out;
}

void run_file_cases(const Fixture& fixture) {
    namespace fs = std::filesystem;
    std::string pattern = (fs::temp_directory_path() / "uka-glimmer-safetensors-XXXXXX").string();
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char* created = ::mkdtemp(buffer.data());
    check(created != nullptr, "create temporary directory");
    if (!created) return;
    const fs::path root(created);

    const Built text = make_shard(fixture.text);
    const Built vision = make_shard(fixture.vision);
    write_bytes(root / kTextFile, safetensors_bytes(text));
    write_bytes(root / kVisionFile, safetensors_bytes(vision));

    ShardHeader read_text;
    ShardHeader read_vision;
    std::string error;
    check(uka::glimmer::read_safetensors_header(root / kTextFile, read_text, error),
          "read back the text shard: " + error);
    check(uka::glimmer::read_safetensors_header(root / kVisionFile, read_vision, error),
          "read back the vision shard: " + error);
    check(read_text.file == kTextFile, "read back file name");
    check(read_text.file_size == text.file_size, "read back file size");
    check(read_text.header_size == text.json.size(), "read back header size");
    check(read_text.tensors.size() == fixture.text.size(), "read back tensor count");
    check(read_text.header_sha256.size() == 64, "read back header digest length");

    // A digest that is not derived from the header bytes must differ.
    {
        const std::string digest = read_text.header_sha256;
        Built tampered = text;
        tampered.json = text.json;
        tampered.json.replace(tampered.json.find("\"format\":\"pt\""), 13, "\"format\":\"pX\"");
        write_bytes(root / "tampered.safetensors", safetensors_bytes(tampered));
        ShardHeader other;
        check(uka::glimmer::read_safetensors_header(root / "tampered.safetensors", other, error),
              "read the tampered header");
        check(other.header_sha256 != digest, "header digest changes with the header bytes");
    }

    // Full validation straight from the files on disk.
    {
        ModelValidationInput input;
        input.shards = {read_text, read_vision};
        TensorIndex index;
        RepoManifest manifest;
        check(uka::glimmer::parse_index_json(make_index(
                  [&] {
                      std::vector<std::pair<std::string, std::string>> map;
                      for (const auto& e : fixture.text) map.emplace_back(e.name, kTextFile);
                      for (const auto& e : fixture.vision) map.emplace_back(e.name, kVisionFile);
                      return map;
                  }(),
                  text.payload + vision.payload),
              index, error),
              "index from disk fixture: " + error);
        check(uka::glimmer::parse_manifest_json(
                  make_manifest(kRevision, {{kTextFile, text.file_size}, {kVisionFile, vision.file_size}}),
                  manifest, error),
              "manifest from disk fixture: " + error);
        input.index = &index;
        input.manifest = &manifest;
        input.expectations = full_expectations(fixture);
        input.text_only = false;
        const ValidationReport report = uka::glimmer::validate_model(input);
        expect_ok(report, "validate the model read from disk");
        check(report.payload_bytes == text.payload + vision.payload, "disk payload bytes");
    }

    // Truncated payload: the header parses, the size arithmetic must fail.
    {
        std::string bytes = safetensors_bytes(text);
        bytes.resize(bytes.size() - 64);
        write_bytes(root / "truncated.safetensors", bytes);
        ShardHeader truncated;
        const bool parsed = uka::glimmer::read_safetensors_header(root / "truncated.safetensors",
                                                                  truncated, error);
        check(parsed, "a truncated payload still parses its header");
        ModelValidationInput input;
        input.shards = {truncated};
        input.text_only = false;
        input.expectations.language_layers = 0;
        input.expectations.require_language_tensors = false;
        expect_fail(uka::glimmer::validate_model(input), {"payload_end_mismatch", "shard_size_too_small"},
                    "truncated payload detected");
    }
    // A file shorter than the length prefix.
    {
        write_bytes(root / "tiny.safetensors", "abcd");
        ShardHeader tiny;
        check(!uka::glimmer::read_safetensors_header(root / "tiny.safetensors", tiny, error),
              "file shorter than the length prefix is rejected");
    }
    // A length prefix that runs past the end of the file.
    {
        std::string bytes(8, '\0');
        const uint64_t length = 4096;
        for (int i = 0; i < 8; ++i) bytes[static_cast<size_t>(i)] = static_cast<char>((length >> (8 * i)) & 0xFF);
        bytes += "{}";
        write_bytes(root / "huge.safetensors", bytes);
        ShardHeader huge;
        check(!uka::glimmer::read_safetensors_header(root / "huge.safetensors", huge, error),
              "length prefix beyond the file size is rejected");
    }
    // A zero length prefix.
    {
        std::string bytes(8, '\0');
        bytes += "{}";
        write_bytes(root / "zero.safetensors", bytes);
        ShardHeader zero;
        check(!uka::glimmer::read_safetensors_header(root / "zero.safetensors", zero, error),
              "zero length prefix is rejected");
    }
    // A missing file.
    {
        ShardHeader missing;
        check(!uka::glimmer::read_safetensors_header(root / "absent.safetensors", missing, error),
              "missing shard file is rejected");
    }

    std::error_code ignored;
    fs::remove_all(root, ignored);
}

// ---------------------------------------------------------------------------
// Optional: validate the pinned official header snapshots from the handoff
// ---------------------------------------------------------------------------
struct MetadataModel {
    std::vector<ShardHeader> shards;
    TensorIndex index;
    RepoManifest manifest;
};

std::vector<std::string> list_header_snapshots(const std::filesystem::path& dir,
                                               const std::string& prefix) {
    std::vector<std::string> out;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(dir, error)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) != 0) continue;
        if (name.size() <= 12 || name.compare(name.size() - 12, 12, ".header.json") != 0) continue;
        out.push_back(entry.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool load_metadata_model(const std::filesystem::path& repo_dir, const std::string& prefix,
                         MetadataModel& out, std::string& error) {
    const std::vector<std::string> snapshots =
        list_header_snapshots(repo_dir / "metadata", prefix);
    if (snapshots.empty()) {
        error = "no '" + prefix + "*.header.json' snapshots under " + (repo_dir / "metadata").string();
        return false;
    }
    for (const auto& path : snapshots) {
        std::string json;
        if (!read_text_file(path, json)) {
            error = "cannot read " + path;
            return false;
        }
        ShardHeader shard;
        if (!uka::glimmer::parse_shard_header_json(json, shard, error)) {
            error = path + ": " + error;
            return false;
        }
        out.shards.push_back(std::move(shard));
    }
    std::string json;
    if (!read_text_file(repo_dir / "upstream" / prefix / "model.safetensors.index.json", json)) {
        error = "cannot read the " + prefix + " index";
        return false;
    }
    if (!uka::glimmer::parse_index_json(json, out.index, error)) return false;
    if (!read_text_file(repo_dir / "upstream" / prefix / "repo_manifest.json", json)) {
        error = "cannot read the " + prefix + " manifest";
        return false;
    }
    return uka::glimmer::parse_manifest_json(json, out.manifest, error);
}

void run_handoff_cases(const std::filesystem::path& repo_dir) {
    std::string error;
    {
        MetadataModel target;
        if (!load_metadata_model(repo_dir, "target", target, error)) {
            std::fprintf(stderr, "FAIL handoff target metadata: %s\n", error.c_str());
            ++g_failures;
        } else {
            ModelExpectations expectations;
            expectations.language_layers = 52;
            expectations.require_language_tensors = true;
            expectations.tensor_count = 2772;
            expectations.fractional_q4_matrices = 418;

            ModelValidationInput input;
            input.shards = target.shards;
            input.index = &target.index;
            input.manifest = &target.manifest;
            input.expectations = expectations;
            input.text_only = true;
            const ValidationReport text = uka::glimmer::validate_model(input);
            expect_ok(text, "handoff target, text-only load set");
            check(text.skipped_shards == 1, "handoff target skips exactly one vision shard");
            check(text.fractional_q4_matrices == 418, "handoff target fractional_q4 matrix count");
            // Shards 1-3 hold 1463 language tensors, shard 4 holds 1309 vision
            // tensors (449 + 598 + 416 + 1309 = 2772).
            check(text.tensors == 1463, "handoff target text-only tensor count");

            expectations.require_vision_tensors = true;
            input.expectations = expectations;
            input.text_only = false;
            const ValidationReport full = uka::glimmer::validate_model(input);
            expect_ok(full, "handoff target, full load set");
            check(full.tensors == 2772, "handoff target total tensor count");
            check(full.payload_bytes == 16019885056ull, "handoff target total payload bytes");
            std::printf("handoff target: %zu tensors, %zu fractional_q4, %llu payload bytes\n",
                        full.tensors, full.fractional_q4_matrices,
                        static_cast<unsigned long long>(full.payload_bytes));
        }
    }
    {
        MetadataModel drafter;
        if (!load_metadata_model(repo_dir, "drafter", drafter, error)) {
            std::fprintf(stderr, "FAIL handoff drafter metadata: %s\n", error.c_str());
            ++g_failures;
        } else {
            ModelExpectations expectations;
            expectations.require_language_tensors = false;
            expectations.tensor_count = 153;
            expectations.fractional_q4_matrices = 36;
            ModelValidationInput input;
            input.shards = drafter.shards;
            input.index = &drafter.index;
            input.manifest = &drafter.manifest;
            input.expectations = expectations;
            input.text_only = false;
            const ValidationReport report = uka::glimmer::validate_model(input);
            expect_ok(report, "handoff drafter");
            check(report.tensors == 153, "handoff drafter tensor count");
            check(report.fractional_q4_matrices == 36, "handoff drafter fractional_q4 count");
            std::printf("handoff drafter: %zu tensors, %zu fractional_q4, %llu payload bytes\n",
                        report.tensors, report.fractional_q4_matrices,
                        static_cast<unsigned long long>(report.payload_bytes));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path handoff;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--handoff" && i + 1 < argc) {
            handoff = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--handoff <handoff-dir>]\n", argv[0]);
            return 2;
        }
    }

    const Fixture fixture = base_fixture();
    run_positive_cases(fixture);
    run_negative_cases(fixture);
    run_file_cases(fixture);
    if (!handoff.empty()) run_handoff_cases(handoff);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS glimmer SafeTensors header/index validator (%zu fixture tensors)\n",
                fixture.text.size() + fixture.vision.size());
    return 0;
}
