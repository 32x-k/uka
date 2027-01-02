#pragma once

#include "uka/glimmer_graph.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>
#include <string>

// HIP implementation of the canonical fractional_q4 W4A8 path (B=1 GEMV and
// batched GEMM), the centered RMSNorm / RoPE / KV store / hybrid attention
// kernels, and the 52-layer text graph executor.
//
// Targets gfx1201 (R9700, 32 GiB GDDR6) and gfx1151 (Radeon 8060S, 96 GiB UMA)
// from the same source. The kernels only depend on wave32 semantics, packed
// 4-byte / 8-byte loads, and the signed 4x8 dot product
// (__builtin_amdgcn_sudot4), with a portable scalar fallback when the builtin is
// unavailable.
//
// Device pointers below are raw `void*`/typed pointers allocated with
// hipMalloc by the caller or by create_model/create_cache.
namespace uka::glimmer::gpu {

bool check_pclq_memory(const GlimmerWeights& weights, int64_t capacity, bool draft,
                       bool r9700, std::string& error);

struct MatrixView {
    int64_t rows = 0;
    int64_t cols = 0;
    const void* packed = nullptr; // uint8  [rows][cols/2]
    const void* scale = nullptr;  // uint16 [rows][cols/256]
    const void* offset = nullptr; // uint16 [rows][cols/256]
    const uint16_t* bf16 = nullptr; // Ordinary BF16 embedding or head.
    const uint32_t* bf16_codes = nullptr; // Losslessly packed BF16 head only.
    bool is_bf16() const { return bf16 || bf16_codes; }
};

// Optional temporary storage holds count * head.cols floats for wide batches.
void bf16_head(hipStream_t stream, MatrixView head, const float* x, int64_t count, float* out,
               float* tmp = nullptr);

// Per-token INT8 activation with one FP16 scale. `codes` uses the internal
// 8-column even/odd interleaved layout consumed by the dot4 kernels (the
// quantizer and both matmul kernels share it). `codes_hi`/`codes_lo` hold the
// same codes split as a = 16*hi + lo, packed two-per-byte in natural column
// order (low nibble = even column); that is the form the 4-bit matrix core
// consumes, and it is only required by the WMMA GEMM. Both are optional: a
// null pair still permits gfx1151 INT8 WMMA or the dot4 fallback.
struct ActivationView {
    int8_t* codes = nullptr;
    int32_t* group_sums = nullptr;
    uint16_t* scale_bits = nullptr;
    int8_t* codes_hi = nullptr;
    int8_t* codes_lo = nullptr;
};

// One block per token computes the FP16 scale; one wave per 256-column group
// quantizes and sums. `codes` must hold tokens*cols bytes, `group_sums`
// tokens*(cols/256) int32 and `scale_bits` tokens uint16. When `codes_hi` and
// `codes_lo` are both non-null they must hold tokens*(cols/2) bytes each.
void quantize_activations(hipStream_t stream, const float* x, int64_t tokens, int64_t cols,
                          ActivationView out);
void quantize_activations_fused_test(hipStream_t stream, const float* x, int64_t tokens,
                                     int64_t cols, ActivationView out);

// y[t][n] = s_a[t] * sum_g s_w[n,g] * (dot_int32(q_w[n,g], q_a[t,g])
//                                      + o_w[n,g] * sum_a[t,g])
// tokens == 1 uses the B=1 GEMV kernel; larger batches use the 32x32 tiled GEMM.
// `out` is [tokens][rows] float.
void w4a8_matmul(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
                 int64_t tokens, float* out);
void w4a8_gemv(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
               float* out);
void w4a8_gemm(hipStream_t stream, const MatrixView& matrix, const ActivationView& activation,
               int64_t tokens, float* out);

// Centered RMSNorm: out = x * rsqrt(mean(x^2)+eps) * post_scale * (1+w).
// `weight` may be null (weightless). `x` may alias `out`.
void rmsnorm(hipStream_t stream, const float* x, const float* weight, int64_t rows, int64_t cols,
             float eps, float post_scale, float* out);

// Half-split rotate_half RoPE applied in place to [rows][heads][head_dim].
// When `position_dev` is non-null the kernels read the start position from that
// device scalar instead of the host argument, which is what lets a captured HIP
// graph replay at a different position.
void apply_rope(hipStream_t stream, float* values, int64_t rows, int64_t heads, int64_t head_dim,
                int64_t start_position, int64_t theta, const int64_t* position_dev = nullptr);

// Packed embedding row dequantization (weight-only, never folded into a norm).
void embedding_lookup(hipStream_t stream, const MatrixView& embed, const int32_t* tokens,
                      int64_t count, float* out);

// ---------------------------------------------------------------------------
// Device-memory helpers used by the tests and the benchmark harness.
// ---------------------------------------------------------------------------
void* alloc_device(size_t bytes, std::string& error, const char* what);
void free_device(void* ptr);
bool copy_to_device(void* dst, const void* src, size_t bytes, std::string& error, const char* what);
bool copy_to_host(void* dst, const void* src, size_t bytes, std::string& error, const char* what);
void synchronize();

// A packed matrix resident on the device (same layout as MatrixView).
struct UploadedMatrix {
    MatrixView view;
    void* packed = nullptr;
    void* scale = nullptr;
    void* offset = nullptr;
};
bool upload_matrix(UploadedMatrix& dst, const FractionalMatrix& src, std::string& error);
void free_matrix(UploadedMatrix& matrix);

// ---------------------------------------------------------------------------
// Hybrid KV cache (device side). `create_cache` allocates BF16 rings for the
// sliding-window layers and gs32 fractional_q4 buffers for the global layers.
// ---------------------------------------------------------------------------
struct Cache;
Cache* create_cache(const GlimmerConfig& config, int64_t capacity, std::string& error);
void destroy_cache(Cache* cache);
size_t cache_bytes(const Cache& cache);
int64_t cache_capacity(const Cache& cache);

// Writes `tokens` rows of K/V (post QK-norm for K, post v_proj for V) into the
// layer cache starting at `start_position`. `k`/`v` are device pointers of
// [tokens][kv_heads*head_dim].
void kv_store(hipStream_t stream, Cache& cache, int64_t layer, int64_t start_position,
              int64_t tokens, const float* k, const float* v,
              const int64_t* position_dev = nullptr);

// Causal attention for `tokens` query rows starting at `start_position`.
// q/out are [tokens][q_heads*head_dim] device pointers.
void attention(hipStream_t stream, Cache& cache, int64_t layer, const float* q,
               int64_t start_position, int64_t tokens, float* out,
               const int64_t* position_dev = nullptr);

// ---------------------------------------------------------------------------
// Full text graph
// ---------------------------------------------------------------------------
struct Model;
Model* create_model(const GlimmerWeights& weights, std::string& error);
void destroy_model(Model* model);
size_t model_bytes(const Model& model);

// Speculative-verify options. `commit_rows` keeps only the first N rows of the
// batch visible to later calls: the remaining rows are written for the attention
// of the batch itself and then restored to their pre-call contents. `tap_layers`
// lists 0-based target layers whose output residual (after the FFN residual add)
// is copied into `tap_rows`, laid out [token][tap][hidden].
struct VerifyOptions {
    int64_t commit_rows = 0;
    std::span<const int64_t> tap_layers;
    std::span<float> tap_rows;
    // Keeps the pre-call contents of every block row on the device so that a
    // suffix of the block can be undone later with `rollback_verify` (a
    // speculative round only learns how many rows to accept after its logits).
    bool keep_rollback_staging = false;
    // Download the exact argmax for every verified row in lieu of full
    // logits. The entire LM head and output transform still run on device.
    std::span<int32_t> greedy_ids{};

};

// Runs `tokens` at `start_position`. When `logit_tokens == 0` every row gets
// logits (tokens*vocab floats); when it is positive only the last
// `logit_tokens` rows are computed; when it is negative the lm_head is skipped
// entirely and `logits` must be empty (prefill chunks that are not the last).
// This mirrors the canonical placement of the lm_head input (final norm) and the
// output multiplier / softcap.
bool forward(Model& model, Cache& cache, std::span<const int32_t> tokens,
             int64_t start_position, int64_t logit_tokens, std::span<float> logits,
             std::string& error);

// Plain M=1 decode fast path. The first call captures the whole 52-layer step
// (including the lm_head) into a HIP graph whose token and position inputs live
// in device memory; later calls only update those two scalars and replay the
// graph, which removes the per-kernel launch gap. Set UKA_GLIMMER_GRAPH=0 to
// force the eager path (useful for bisecting a graph-specific problem).
bool forward_decode(Model& model, Cache& cache, int32_t token, int64_t position,
                    std::span<float> logits, std::string& error);

bool supports_greedy_verify(const Model& model);

// Verify variant: identical math, plus tap capture and a partial commit. A block
// must fit in `GlimmerConfig::slack_rows`; `commit_rows` must be positive.
bool forward_verify(Model& model, Cache& cache, std::span<const int32_t> tokens,
                    int64_t start_position, int64_t logit_tokens, std::span<float> logits,
                    const VerifyOptions& options, std::string& error);

// Undoes the rows at positions >= `keep` of the last `forward_verify` that staged
// its rows, restoring exactly the pre-call contents (the accepted prefix below
// `keep` is untouched). This is what makes a rejected draft unable to influence
// the next round, so the greedy sequence stays bit-identical to a plain decode.
bool rollback_verify(Model& model, Cache& cache, int64_t keep, std::string& error);

} // namespace uka::glimmer::gpu
