#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>

#if defined(__HIP__)
#define UKA_Q6K_DEVICE __host__ __device__
#else
#define UKA_Q6K_DEVICE
#endif

namespace uka {

inline constexpr int kQ6KBlockElems = 256;
inline constexpr int kQ6KBlockBytes = 210;

UKA_Q6K_DEVICE inline float q6k_fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        const float v = float(mant) * 0x1p-24f;
        return sign ? -v : v;
    }
    const uint32_t bits = sign | ((exp == 31) ? 0x7F800000u : ((exp + 112u) << 23)) | (mant << 13);
    union {
        uint32_t u;
        float f;
    } cvt{bits};
    return cvt.f;
}

UKA_Q6K_DEVICE inline int q6k_packed_code(const uint8_t* blk, int j) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int half = j >> 7;
    const int rem = j & 127;
    const int part = rem >> 5;
    const int l = rem & 31;
    const uint8_t qlo = ql[half * 64 + l + ((part & 1) ? 32 : 0)];
    const uint8_t qhi = qh[half * 32 + l];
    return ((part < 2) ? int(qlo & 0x0F) : int(qlo >> 4)) |
           (int((qhi >> (2 * part)) & 3) << 4);
}

UKA_Q6K_DEVICE inline float q6k_weight_at(const uint8_t* blk, int j) {
    const int half = j >> 7;
    const int rem = j & 127;
    const int part = rem >> 5;
    const int l = rem & 31;
    const int is = half * 8 + (l >> 4) + 2 * part;
    const int8_t scale = reinterpret_cast<const int8_t*>(blk + 192)[is];
    const uint16_t dbits = uint16_t(blk[208]) | (uint16_t(blk[209]) << 8);
    return q6k_fp16_bits_to_f32(dbits) * float(scale) * float(q6k_packed_code(blk, j) - 32);
}

template <typename XLoader>
UKA_Q6K_DEVICE inline float dot_q6_k_lane(const uint8_t* row, XLoader lx, int n_blocks, int lane) {
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + size_t(b) * kQ6KBlockBytes;
        const int base_k = b * kQ6KBlockElems;
        for (int j = lane; j < kQ6KBlockElems; j += 32) {
            acc = fmaf(q6k_weight_at(blk, j), lx(base_k + j), acc);
        }
    }
    return acc;
}

template <typename XLoader>
UKA_Q6K_DEVICE inline float dot_q6_k_lane_multi(const uint8_t* row, XLoader lx, int n_blocks, int lane, float acc) {
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + size_t(b) * kQ6KBlockBytes;
        const int base_k = b * kQ6KBlockElems;
        for (int j = lane; j < kQ6KBlockElems; j += 32) {
            acc = fmaf(q6k_weight_at(blk, j), lx(base_k + j), acc);
        }
    }
    return acc;
}

inline constexpr bool q6k_supported_dims(int64_t cols) {
    return cols > 0 && (cols % kQ6KBlockElems) == 0;
}

} // namespace uka

#undef UKA_Q6K_DEVICE
