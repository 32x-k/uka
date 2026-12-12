// Shared with the PLE loader for MistVVK/llm-weight-tools (ple_export.py).
// Copyright (c) 2026 MistVVK, 0BSD.

#pragma once

#include "uka/gguf.hpp"

#include <span>

namespace uka::detail {

struct GgufIndex {
    std::vector<GgufTensor> tensors;
    std::unordered_map<std::string, GgufMetaValue> metadata;
    std::span<const uint8_t> token_table;
    size_t header_end = 0;
    size_t data_begin = 0;
    size_t alignment = 32;
};

bool read_gguf_index(std::span<const uint8_t> file, const std::string& path,
                     GgufIndex& index, std::string& err, bool strict = false);

} // namespace uka::detail
