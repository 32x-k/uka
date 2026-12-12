#pragma once

#include "uka/engine.hpp"

namespace uka::engine_detail {

// Row-independent GEMV and GEMM preserve distinct accumulation orders.
enum class DenseRows { Gemm, Gemv };

void project_dense_rows(const DeviceTensor& w, const float* x, float* y,
                        int tokens, int rows, int cols, hipStream_t stream,
                        DenseRows kernel = DenseRows::Gemm);

// Verify/decode-parity variant. launch_gemv_batch is bitwise for the ordinary
// F32/BF16 rows, but the production 512x2560 router has a special single-row
// kernel whose split/reduce order differs. Route that shape through the exact
// serial kernel per token until a preserving batched twin exists.
void project_dense_rows_decode_parity(const DeviceTensor& w, const float* x, float* y,
                                      int tokens, int rows, int cols, hipStream_t stream);

bool project_qsa_qkv_rows(const LayerWeights& w, const float* x, float* q, float* k, float* v,
                          int tokens, int q_rows, int kv_rows, int cols, hipStream_t stream);

hipError_t project_exl3_prefill(const Exl3Matrix& w, const __half* x, float* y, __half* scratch,
                              int tokens, hipStream_t stream, bool shared_prefill = false);

bool project_exl3_verify(const DeviceTensor& w, const __half* x, float* y, __half* scratch,
                        int tokens, hipStream_t stream, std::string& err);
bool project_exl3_verify_pair(const DeviceTensor& w0, const DeviceTensor& w1,
                              const __half* x, float* y0, float* y1, __half* scratch,
                              int tokens, hipStream_t stream, std::string& err);

bool project_verify_rows(const DeviceTensor& w, const float* x32, const __half* x16,
                         float* y, __half* scratch, int tokens, int rows, int cols,
                         hipStream_t stream, std::string& err, bool exl3, DenseRows kernel);

void dispatch_gguf_device_experts(const LayerWeights& weights, const int32_t* ids,
                                  const float* routing_weights, const BlockQ8_1* x_q8,
                                  const __half* x_fp16, float* intermediate, __half* output,
                                  int hidden, int ffn, int top_k, hipStream_t stream,
                                  int tokens = 1, int experts = 0);

} // namespace uka::engine_detail
