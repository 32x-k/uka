#pragma once

#include <cstddef>
#include <cstdint>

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

#if defined(__HIP__)
  __attribute__((host, device))
#endif
  int bits_x2() const { return 2 * bits + int(half_k); }

  size_t packed_bytes() const {
    return trellis_bytes + 2 * (size_t(cols) + size_t(rows));
  }

  bool valid() const {
    return trellis != nullptr && suh != nullptr && svh != nullptr;
  }
};

} // namespace uka
