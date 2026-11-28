#pragma once

#include <cstddef>
#include <cstdint>

namespace uka {

// Minimal EXL3 (Trellis) weight descriptor for Qwen3.8-Flash-Next-exl3.
// Matches safetensors layout: `<prefix>.{trellis,suh,svh,mul1}` (or `mcg`)
// and GPTQModel's RDNA4 `exl3_gemm_hip` interface.
enum class Exl3Codebook : uint8_t {
    MCG  = 0, // 32-bit MCG codebook
    MUL1 = 1, // 32-bit MUL1 codebook (used by Qwen3.8-Flash-Next-exl3)
};

struct Exl3Matrix {
    const void* trellis = nullptr; // packed trellis tiles (uint16_t stream)
    const void* suh     = nullptr; // input Hadamard sign vector [K] (fp16)
    const void* svh     = nullptr; // output Hadamard sign vector [N] (fp16)
    int32_t rows        = 0;       // output dim N
    int32_t cols        = 0;       // input dim K
    uint8_t bits        = 0;       // bits per weight (e.g. 2, 3, 4, 6; half_k for 1.5/2.5)
    bool    half_k      = false;   // true for half-bit rates (e.g. 1.5 bpw)
    Exl3Codebook cb     = Exl3Codebook::MUL1;
    size_t  trellis_bytes = 0;

    bool valid() const { return trellis != nullptr && suh != nullptr && svh != nullptr; }
};

} // namespace uka
