#pragma once

#include "uka/glimmer_drafter.hpp"
#include "uka/glimmer_gpu.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>
#include <string>

// HIP implementation of the DFlash-2 drafter (Meta Muse Glimmer 1.5 30B
// assistant). It mirrors `drafter_append_context_cpu` / `drafter_propose_cpu`:
// W4A16 projections (the drafter keeps FP32 activations, unlike the target's
// W4A8 path), BF16 dynamic-convolution kernels, BF16 candidate codebooks, and
// the non-causal block attention over the drafter's own BF16 KV cache.
//
// The drafter borrows the target's raw token embedding and lm_head, exactly like
// the reference implementation: no embedding or output matrix is stored here.
namespace uka::glimmer::gpu {

// Device copy of the drafter weights.
struct Drafter;
Drafter* create_drafter(const DrafterWeights& weights, std::string& error);
void destroy_drafter(Drafter* drafter);
size_t drafter_bytes(const Drafter& drafter);

// The default linear cache permits arbitrary truncation. A sequential
// cache holds the live window plus the proposal block. It only supports
// appending committed rows and resetting to zero between requests.
struct DrafterCache;
DrafterCache* create_drafter_cache(const DrafterConfig& config, int64_t capacity,
                                   std::string& error, bool sequential = false);
// Return the first prompt row needed by the drafter, at its absolute
// position. All rows from here through the prompt end must be appended.
int64_t drafter_begin_prompt(DrafterCache& cache, int64_t tokens);
void destroy_drafter_cache(DrafterCache* cache);
size_t drafter_cache_bytes(const DrafterCache& cache);
int64_t drafter_cache_length(const DrafterCache& cache);
void drafter_cache_truncate(DrafterCache& cache, int64_t length);

// Appends `tap_rows.size() / (taps * hidden)` context rows. The rows must be
// laid out [row][tap][hidden] with the taps in `DrafterConfig::target_layer_ids`
// order, and must continue at `drafter_cache_length(cache)`.
bool drafter_append_context(Drafter& drafter, DrafterCache& cache,
                            std::span<const float> tap_rows, std::string& error);

// Proposes `n` tokens after `anchor`, which sits at `drafter_cache_length`.
// `embedding` and `lm_head` are the target's raw matrices (no output multiplier,
// no softcap). The drafter's KV cache is left untouched. `hidden_out`, when
// sized `n * hidden`, receives the trunk rows the head and selector read.
bool drafter_propose(Drafter& drafter, DrafterCache& cache, const MatrixView& embedding,
                     const MatrixView& lm_head, int32_t anchor, int64_t n,
                     std::span<int32_t> proposals, std::string& error,
                     std::span<float> hidden_out = {});

// Convenience accessors for the target model's raw embedding / head matrices.
MatrixView model_embedding(const Model& model);
MatrixView model_lm_head(const Model& model);

} // namespace uka::glimmer::gpu
