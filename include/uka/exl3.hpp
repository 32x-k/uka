#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

namespace uka {

// Minimal EXL3 (Trellis) weight descriptor for Qwen3.8-Flash-Next-exl3.
// Matches safetensors layout: `<prefix>.{trellis,suh,svh,mul1}` (or `mcg`)
// and GPTQModel's RDNA4 `exl3_gemm_hip` interface.
enum class Exl3Codebook : uint8_t {
  ThreeInst = 2,
  MCG = 0,  // 32-bit MCG codebook
  MUL1 = 1, // 32-bit MUL1 codebook (used by Qwen3.8-Flash-Next-exl3)
};

struct Exl3Matrix {
  const void *trellis = nullptr; // packed trellis tiles (uint16_t stream)
  const void *suh = nullptr;     // input Hadamard sign vector [K] (fp16)
  const void *svh = nullptr;     // output Hadamard sign vector [N] (fp16)
  int32_t rows = 0;              // output dim N
  int32_t cols = 0;              // input dim K
  uint8_t bits = 0;              // integer part of bits per weight
  bool half_k = false;           // true for half-bit rates (e.g. 1.5 bpw)
  Exl3Codebook cb = Exl3Codebook::MUL1;
  size_t trellis_bytes = 0;

  __host__ __device__ int bits_x2() const { return 2 * bits + int(half_k); }

  bool valid() const {
    return trellis != nullptr && suh != nullptr && svh != nullptr;
  }
};

// Views returned by matrix() live as long as this checkpoint.
class Exl3Checkpoint {
  struct Impl;
  std::shared_ptr<Impl> impl;

public:
  bool open(const std::string &directory, std::string &error);
  bool dense(const std::string &name, const std::vector<size_t>& shape,
             const void*& data, bool& bf16, std::string& error);
  bool matrix(const std::string &prefix, Exl3Matrix &result,
              std::string &error);
};

void launch_exl3_embed(const uint16_t* row, float* residual, int hidden, int streams, hipStream_t stream);
void launch_exl3_embed_batch(const uint16_t* table, const int32_t* tok_ids, float* out, int T, int hidden, hipStream_t stream);
void launch_exl3_embed_batch_hc(const uint16_t* table, const int32_t* tok_ids, float* out, int T, int hidden, int hc, hipStream_t stream);
void launch_exl3_expand_qk(const float* qk, float* expanded, int groups, int heads, int dim, hipStream_t stream);
void launch_exl3_expand_qk_batch(const float* qk, float* expanded, int groups, int heads, int dim,
                                 int T, size_t in_stride, size_t out_stride, hipStream_t stream);

// Host reference returns row-major [N,K] weights, including both rotations and
// scales.
std::vector<float> exl3_dequantize(const Exl3Matrix &matrix);

// Device buffers: x[M,K] fp16, y[M,N] fp32 and scratch[M,K] fp16.
// All launches are asynchronous on stream. WMMA supports gfx1201 and gfx1151.
hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const _Float16 *x, float *y,
                                _Float16 *scratch, int m,
                                hipStream_t stream = nullptr);
hipError_t launch_exl3_gemm_wmma(Exl3Matrix w, const _Float16 *x, float *y,
                                 _Float16 *scratch, int m,
                                 hipStream_t stream = nullptr);
// Single-token, active experts in router order. All arrays reside on device.
// Matrices must use 2.0 or 2.5 bpw MUL1, gate/up [ffn,hidden], down
// [hidden,ffn], with dimensions divisible by 128. Scratch holds count*ffn
// rotated halves. The second launch overwrites y[hidden] with the weighted
// expert sum.
struct Exl3Expert {
  Exl3Matrix gate, up, down;
};
hipError_t launch_exl3_moe_gate_up_swiglu(const Exl3Expert *experts, int count,
                                          int ffn, const _Float16 *x,
                                          _Float16 *scratch,
                                          hipStream_t stream = nullptr);
hipError_t launch_exl3_moe_down_weighted(const Exl3Expert *experts, int count,
                                         int hidden, const _Float16 *scratch,
                                         const float *router, float *y,
                                         hipStream_t stream = nullptr);
} // namespace uka
