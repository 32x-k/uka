#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace uka::glimmer::gpu::detail {

// Device pointers. On success the caller owns the packed buffer, or
// receives nullptr if any row would exceed the inline exception budget.
bool pack_bf16_head(const uint16_t* original, int rows, int cols, uint32_t*& packed,
                     size_t& bytes, std::string& error);

} // namespace uka::glimmer::gpu::detail
