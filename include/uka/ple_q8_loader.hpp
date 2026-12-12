// PLE GGUF layout from MistVVK/llm-weight-tools (ple_export.py).
// Copyright (c) 2026 MistVVK, 0BSD.

#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace uka {

struct PleQ8Shape {
    size_t columns;
    uint64_t rows;
};

class PleQ8Model {
public:
    // Map a standalone PLE GGUF. The file must stay unchanged while mapped.
    static std::expected<PleQ8Model, std::string> load(const std::filesystem::path& path);
    ~PleQ8Model();
    PleQ8Model(PleQ8Model&&) noexcept;
    PleQ8Model& operator=(PleQ8Model&&) noexcept;

    std::optional<PleQ8Shape> shape(std::string_view tensor) const;

    // Output is row-major in the caller's order, including duplicate row IDs.
    // The span must hold exactly rows.size() * columns elements. Scale
    // finiteness is checked on the requested rows before any output is written.
    std::expected<void, std::string> lookup(std::string_view tensor, std::span<const uint64_t> rows,
                                            std::span<float> output) const;
    std::expected<void, std::string> lookup_bf16(std::string_view tensor, std::span<const uint64_t> rows,
                                                 std::span<uint16_t> output) const;

private:
    struct Impl;
    explicit PleQ8Model(std::unique_ptr<Impl> impl);
    template<class T>
    std::expected<void, std::string> decode(std::string_view tensor, std::span<const uint64_t> rows,
                                            std::span<T> output) const;
    std::unique_ptr<Impl> impl_;
};

} // namespace uka
