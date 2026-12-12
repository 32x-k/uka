#pragma once

// Fused LM-Head + exact argmax: computes
//   logits[t, n] = dot(W[n, :], X[t, :]) then ban/repeat penalties
// and emits the argmax token id per row without materializing the full
// float[T x N] logits tensor. Bit-exact vs the unfused pipeline
// (launch_gemv / launch_gemm -> apply_logit_bias -> argmax) for every
// weight type and T it accepts.
//
// Stage 1 writes one (value, index) LmhPart partial per (block, token) to a
// grow-only device workspace; stage 2 (launch_lmhead_argmax_reduce) folds the
// partials with the same lowest-token-id tie-break as argmax_f32_kernel.

#include "uka/quant.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace uka::kernels {

struct LmhPart {
    float   v;
    int32_t i;
};

// One partial per wave. Each caller owns this storage for the lifetime
// of its captured graphs and reuses it in stream order.
inline constexpr int kArgmaxPartials = 128 * 8;
void launch_logits_argmax(const float* logits, int vocab, LmhPart* parts,
                          int32_t* out, hipStream_t stream,
                          const uint8_t* ban_mask = nullptr, float ban_penalty = 0.0f,
                          const uint32_t* tok_hist = nullptr, float repeat_penalty = 1.0f);

// Grow-only device buffer for fused partials. Pointers stay stable across
// calls (retired buffers are never freed) so the address may be baked into
// captured HIP graphs. Call reserve_lmhead_argmax_ws() before any graph
// capture that records launch_lmhead_argmax.
LmhPart* lmhead_partials(size_t n);
bool     reserve_lmhead_argmax_ws(int vocab, int max_t);

// Stage-2 reduce: out_ids[t] = argmax over parts[t*nbx .. t*nbx+nbx).
void launch_lmhead_argmax_reduce(const LmhPart* parts, int nbx, int T,
                                 int32_t* out_ids, hipStream_t stream);

// GGUF path (UKA_Q8 only for now — the production LM head type).
//   W      : UKA_Q8 packed matrix (int8 qs[N,K] then fp16 scales[N,K/32])
//   X      : fp32 activations [T, K]
//   out_ids: argmax token ids [T] (device)
// ban_mask/ban_penalty are applied first, then tok_hist[] occurrences of the
// repeat penalty — identical order to apply_logit_bias_kernel / the host
// sampler. Pass tok_hist == nullptr for the ban-only verify semantics.
// Returns false when the type/shape is unsupported; the caller must then run
// the unfused path.
bool launch_lmhead_argmax(TensorType type, const void* W, const float* X,
                          int T, int N, int K,
                          const uint8_t* ban_mask, float ban_penalty,
                          const uint32_t* tok_hist, float repeat_penalty,
                          int32_t* out_ids, hipStream_t stream);

} // namespace uka::kernels
