#pragma once

#include "uka/glimmer_gpu.hpp"

#include <span>

namespace uka::glimmer::gpu::detail {

// Standard PCLQ rows with a common start, including captured one-row decode.
void pclq_attention(hipStream_t stream, Cache& cache, int64_t layer_index, const float* q,
                    int64_t start, int64_t count, float* out, const int64_t* position_dev);

// Evaluate each query as a one-token decode, with its own KV split
// boundaries. The positions of the rows are start through start+count-1.
void verify_attention(hipStream_t stream, Cache& cache, int64_t layer_index,
                      const float* q, int64_t start, int64_t count, float* out);

// Multirow prefill at a fixed host position. The two disjoint device
// workspaces are available until attention completes on the same stream.
// A false result leaves the output and workspaces untouched.
bool packed_attention(hipStream_t stream, const Cache& cache, int64_t layer_index,
                      const float* q, int64_t start, int64_t count, float* out,
                      std::span<float> key_tmp, std::span<float> value_tmp, bool pclq = false);

// Fused PCLQ epilogues. The model dispatch checks for 6656 hidden
// channels, 32 query heads and two KV heads of 128 elements each.
void pclq_residual(hipStream_t stream, int rows, const float* x, const float* post_weight,
                   const float* next_weight, float* residual, float* next,
                   float post_eps, float next_eps);
void pclq_qk(hipStream_t stream, int rows, float* q, float* k, const float* v, bool global,
              bool kv_only, float eps, float q_scale, float theta, int64_t start,
              const int64_t* position_dev, int ring, uint16_t* k_cache, uint16_t* v_cache,
              uint16_t* k_save, uint16_t* v_save);

} // namespace uka::glimmer::gpu::detail
