#pragma once
#include <cstddef>
#include <cstdint>

namespace uka {

enum class TensorType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    BF16    = 30,
    Q2_0    = 42, // Strata custom 2-bit block: 64 elems in 18 bytes (2B fp16 d + 16B qs, val=(code-1)*d)

    // Uka environment-specific repacked formats (16-byte aligned, separate scale plane)
    MIX1    = 101, // Engine-owned MIX1 projection descriptor
    UKA_Q8  = 100, // [N, K] int8 qs_plane (16B aligned) followed by [N, K/32] fp16 scale_plane
};

struct QuantSpec {
    uint32_t block_elems;
    uint32_t block_bytes;
    const char* name;
};

inline constexpr QuantSpec quant_spec(TensorType t) {
    switch (t) {
        case TensorType::F32:     return {1,   4,   "F32"};
        case TensorType::F16:     return {1,   2,   "F16"};
        case TensorType::BF16:    return {1,   2,   "BF16"};
        case TensorType::Q4_0:    return {32,  18,  "Q4_0"};
        case TensorType::Q4_1:    return {32,  20,  "Q4_1"};
        case TensorType::Q5_0:    return {32,  22,  "Q5_0"};
        case TensorType::Q5_1:    return {32,  24,  "Q5_1"};
        case TensorType::Q8_0:    return {32,  34,  "Q8_0"};
        case TensorType::Q8_1:    return {32,  36,  "Q8_1"};
        case TensorType::Q2_K:    return {256, 84,  "Q2_K"};
        case TensorType::Q3_K:    return {256, 110, "Q3_K"};
        case TensorType::Q4_K:    return {256, 144, "Q4_K"};
        case TensorType::Q5_K:    return {256, 176, "Q5_K"};
        case TensorType::Q6_K:    return {256, 210, "Q6_K"};
        case TensorType::Q8_K:    return {256, 292, "Q8_K"};
        case TensorType::IQ4_NL:  return {32,  18,  "IQ4_NL"};
        case TensorType::IQ4_XS:  return {256, 136, "IQ4_XS"};
        case TensorType::IQ3_XXS: return {256, 98,  "IQ3_XXS"};
        case TensorType::IQ3_S:   return {256, 110, "IQ3_S"};
        case TensorType::IQ2_XXS: return {256, 66,  "IQ2_XXS"};
        case TensorType::IQ2_XS:  return {256, 74,  "IQ2_XS"};
        case TensorType::IQ2_S:   return {256, 82,  "IQ2_S"};
        case TensorType::IQ1_S:   return {256, 50,  "IQ1_S"};
        case TensorType::IQ1_M:   return {256, 56,  "IQ1_M"};
        case TensorType::Q2_0:    return {64,  18,  "Q2_0"};
        default:                  return {1,   0,   "UNKNOWN"};
    }
}

inline constexpr size_t tensor_nbytes(TensorType t, uint64_t ne0, uint64_t rows) {
    const auto sp = quant_spec(t);
    if (sp.block_bytes == 0) return 0;
    const uint64_t blocks_per_row = (ne0 + sp.block_elems - 1) / sp.block_elems;
    return static_cast<size_t>(blocks_per_row) * sp.block_bytes * static_cast<size_t>(rows);
}

// ---- Exact GGUF block layouts for Qwen3.8-Flash-Next UD-Q4_K_XL ----

struct BlockQ8_0 {
    uint16_t d;      // fp16 scale
    int8_t   qs[32]; // 32 signed 8-bit weights
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ5_1 {
    uint16_t d;      // fp16 scale
    uint16_t m;      // fp16 min
    uint8_t  qh[4];  // 32 high bits (bit 4)
    uint8_t  qs[16]; // 32 low nibbles (bits 0..3)
};
static_assert(sizeof(BlockQ5_1) == 24);

struct BlockQ4_K {
    uint16_t d;          // super-block scale (fp16)
    uint16_t dmin;       // super-block min (fp16)
    uint8_t  scales[12]; // 8 scales + 8 mins (6-bit packed)
    uint8_t  qs[128];    // 256 4-bit weights
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockIQ4_XS {
    uint16_t d;           // super-block scale (fp16)
    uint8_t  scales_h[2]; // top 2 bits of each 32-element group's 6-bit scale
    uint8_t  scales_l[4]; // low 4 bits, two groups per byte
    uint8_t  qs[128];     // 256 4-bit codebook indices
};
static_assert(sizeof(BlockIQ4_XS) == 136);

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct BlockQ2_0 {
    uint16_t d;      // fp16 scale
    uint8_t  qs[16]; // 64 x 2-bit codes (code in 0..3 -> (code - 1) * d)
};
static_assert(sizeof(BlockQ2_0) == 18);

// Dynamic activation quantization block (16-byte aligned qs[32] for 128-bit uint4 + sudot4!)
struct alignas(16) BlockQ8_1 {
    float  d;      // scale = amax / 127.0f
    float  s;      // exact FP32 sum of the 32 elements (for Q4_K / Q5_1 min term)
    float  pad[2]; // keep qs[32] 16-byte aligned
    int8_t qs[32]; // 32 signed 8-bit activations
};
static_assert(sizeof(BlockQ8_1) == 48);

inline constexpr int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

} // namespace uka
