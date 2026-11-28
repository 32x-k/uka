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
  uint8_t bits = 0;    // bits per weight (e.g. 2, 3, 4, 6; half_k for 1.5/2.5)
  bool half_k = false; // true for half-bit rates (e.g. 1.5 bpw)
  Exl3Codebook cb = Exl3Codebook::MUL1;
  size_t trellis_bytes = 0;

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
  bool matrix(const std::string &prefix, Exl3Matrix &result,
              std::string &error);
};

// Host reference returns row-major [N,K] weights, including both rotations and
// scales.
std::vector<float> exl3_dequantize(const Exl3Matrix &matrix);

// Device buffers: x[M,K] fp16, y[M,N] fp32 and scratch[M,K] fp16.
// All launches are asynchronous on stream. WMMA requires gfx1201.
hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const _Float16 *x, float *y,
                                _Float16 *scratch, int m,
                                hipStream_t stream = nullptr);
hipError_t launch_exl3_gemm_wmma(Exl3Matrix w, const _Float16 *x, float *y,
                                 _Float16 *scratch, int m,
                                 hipStream_t stream = nullptr);
} // namespace uka
