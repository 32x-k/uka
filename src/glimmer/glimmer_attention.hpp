#pragma once

#include "uka/glimmer_gpu.hpp"

#include <span>

namespace uka::glimmer::gpu::detail {

// Multirow prefill at a fixed host position. The two disjoint device
// workspaces are available until attention completes on the same stream.
// A false result leaves the output and workspaces untouched.
bool packed_attention(hipStream_t stream, const Cache& cache, int64_t layer_index,
                      const float* q, int64_t start, int64_t count, float* out,
                      std::span<float> key_tmp, std::span<float> value_tmp);

} // namespace uka::glimmer::gpu::detail
