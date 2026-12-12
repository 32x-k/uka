// TWX1 format from MistVVK/llm-weight-tools (twindex_fit.py).
// Copyright (c) 2026 MistVVK, 0BSD.

#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace uka {

inline constexpr std::array<char, 4> TWX_MAGIC{'T', 'W', 'X', '1'};
inline constexpr uint32_t TWX_VERSION = 1;
inline constexpr size_t TWX_HEADER_SIZE = 64;

struct TwxVerifyOptions {
    std::optional<uint32_t> expected_layers, expected_dim, expected_rot, expected_proj, expected_flags;
    // Supply the digest of the target MIX indexers to bind the fit to that model.
    std::optional<std::array<uint8_t, 32>> expected_indexer_sha256;
};

struct TwxLayer {
    std::span<const float> mean;        // [dim]
    std::span<const float> projection;  // A [proj, dim], row-major
    std::span<const float> synthesis;   // B [dim, proj], row-major
};

class TwxModel {
public:
    static std::expected<TwxModel, std::string> load(const std::filesystem::path& path,
                                                     const TwxVerifyOptions& options);
    uint32_t layers() const { return layers_; }
    uint32_t dim() const { return dim_; }
    uint32_t proj() const { return proj_; }
    uint32_t rot() const { return rot_; }
    uint32_t flags() const { return flags_; }
    const std::array<uint8_t, 32>& indexer_sha256() const { return indexer_sha256_; }

    // Contiguous native float32, interleaved as [mean, A, B] per QSA layer.
    std::span<const float> body() const { return body_; }
    std::optional<TwxLayer> layer(size_t index) const;

private:
    TwxModel() = default;
    uint32_t layers_{}, dim_{}, proj_{}, rot_{}, flags_{};
    std::array<uint8_t, 32> indexer_sha256_{};
    std::vector<float> body_;
};

} // namespace uka
