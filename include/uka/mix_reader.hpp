// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include "uka/mix_abi.hpp"

#include <array>
#include <expected>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace uka::mix {

class MixError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct OpenOptions {
    // Scan quantized payloads and check inverse-transform finiteness.
    bool deep_validate = true;
    // Require the v1 recipe allowlist, even in structural-only mode.
    bool strict_v1 = true;
};

using Bytes = std::span<const uint8_t>;
using MetaValue = std::variant<int64_t, std::string_view, double>;

struct MixEntry {
    size_t index;
    MixDirEntry record;
    std::string_view name, quant, origin;
    size_t rows, cols;
};

struct VocabStep {
    uint32_t kind, flags;
    std::string_view arg0, arg1;
    int64_t iarg;
};

struct MixVocab {
    MixVocabHeader header;
    std::string_view chat_template;
    std::vector<std::string_view> tokens;
    std::vector<float> scores;
    std::vector<uint8_t> types;
    std::vector<std::array<uint32_t, 2>> merges;
    std::vector<VocabStep> steps;
};

struct PlaneDigest {
    std::string role;
    uint64_t offset, bytes;
    std::string sha256;
};

struct EntryDigest {
    std::string name;
    int32_t layer, expert, slot;
    uint64_t offset, bytes;
    std::string sha256;
    std::vector<PlaneDigest> planes;
};

struct MixManifest {
    std::string_view format;
    uint32_t version;
    uint64_t file_bytes;
    std::string file_sha256;
    std::vector<EntryDigest> entries;
};

// Views remain valid while the mapping is owned by a reader. The underlying
// file must stay unchanged while mapped.
class MixReader {
public:
    static std::expected<MixReader, std::string> open(const std::filesystem::path& path,
                                                     OpenOptions options = {});
    ~MixReader();
    MixReader(MixReader&&) noexcept;
    MixReader& operator=(MixReader&&) noexcept;

    const MixHeader& header() const;
    std::string_view string_at(uint64_t offset) const;
    std::span<const MixEntry> entries() const;
    const MixEntry* find_entry(std::string_view name) const;
    const MixEntry* find_expert(int32_t layer, int32_t expert, int32_t slot) const;
    const MixEncoding& encoding(size_t entry) const;
    Bytes plane_span(size_t entry, size_t plane) const;
    Bytes plane_span(size_t entry, std::string_view role) const;
    const std::map<std::string_view, MetaValue>& meta() const;
    const MixVocab* vocab() const;
    std::span<const MixProfileRec> profile() const;
    MixManifest compute_manifest_sha256() const;

private:
    struct Impl;
    explicit MixReader(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Hash QSA blocks in ascending model layer order using the XESTRATA_GGUF
// consumer layout: k_norm (LE FP32 + 1), k_proj (LE BF16), q_norm, q_proj.
std::expected<std::array<uint8_t, 32>, std::string> compute_indexer_sha256_xestrata_gguf(
    const MixReader& reader, std::span<const int32_t> qsa_layers,
    uint32_t indexer_dim, uint32_t indexer_heads, uint32_t embedding_dim);

} // namespace uka::mix
