#pragma once

#include "uka/env_flags.hpp"
#include "uka/quant.hpp"

namespace uka::kernels {

// Host-side dispatch model for the batched-prefill dense GEMM launcher.
// Keeping this logic header-only lets CPU tests check the exact boundary
// conditions without initializing HIP or a GPU.
enum class PrefillGemmPath {
    Wmma128,
    Wmma64,
    ExactT,
    Tile8,
    Gemv,
};

enum class PrefillGemmV5Path {
    Baseline,
    Wmma64,
    Wmma128Pipeline,
    Tile8Rows4,
};

inline constexpr bool prefill_gemm_wmma_type(TensorType type, int N) {
    return type == TensorType::Q8_0 || type == TensorType::UKA_Q8 ||
           type == TensorType::F32 ||
           (type == TensorType::BF16 && N >= 128);
}

inline constexpr PrefillGemmPath select_prefill_gemm(
    TensorType type, int T, int N, int K) {
    if (type == TensorType::UKA_Q8 && (K & 31) == 0 &&
        (T == 4 || T == 5 || T == 6 || T == 8 || T == 12 || T == 16)) {
        return PrefillGemmPath::ExactT;
    }
    if (T >= 16 && N >= 64 && (K & 31) == 0 && prefill_gemm_wmma_type(type, N)) {
        return N >= 128 ? PrefillGemmPath::Wmma128 : PrefillGemmPath::Wmma64;
    }
    if (type == TensorType::F32 && N <= 512 && (K & 3) == 0 &&
        (T == 4 || T == 5 || T == 6 || T == 8 || T == 12 || T == 16)) {
        return PrefillGemmPath::ExactT;
    }
    if (type == TensorType::UKA_Q8 || type == TensorType::Q8_0 || type == TensorType::F32) {
        return PrefillGemmPath::Tile8;
    }
    return PrefillGemmPath::Gemv;
}

inline constexpr bool prefill_gemm_v5_dense_type(TensorType type) {
    return type == TensorType::BF16 || type == TensorType::F32;
}

// v5 is enabled by default (UKA_PF_GEMM_V5=0 opts out).  The dense path uses:
//   * skinny-N matrices that would pad the 128-wide tile (notably N=320) on
//     the narrower 64x64 WMMA tile for more CTAs and no padding waste (the K
//     reduction order is unchanged);
//   * a software-pipelined 64x128 WMMA tile for wide or exactly-divisible
//     dense matrices;
//   * a four-row register tile for full 16-row FP32 tile8 groups so one
//     activation float4 is reused by four output rows (again with unchanged
//     per-output FMA order).
inline constexpr PrefillGemmV5Path select_prefill_gemm_v5(
    TensorType type, int T, int N, int K) {
    const PrefillGemmPath base = select_prefill_gemm(type, T, N, K);
    if (base == PrefillGemmPath::Wmma128 && prefill_gemm_v5_dense_type(type)) {
        if (T >= 128 && N <= 512 && (N & 127) != 0) return PrefillGemmV5Path::Wmma64;
        return PrefillGemmV5Path::Wmma128Pipeline;
    }
    if (base == PrefillGemmPath::Tile8 && type == TensorType::F32 &&
        N >= 16 && (N & 15) == 0 && (K & 3) == 0) {
        return PrefillGemmV5Path::Tile8Rows4;
    }
    return PrefillGemmV5Path::Baseline;
}

inline constexpr bool prefill_gemm_v5_env_enabled(const char* value) {
    return env_flag_default_on(value);
}

} // namespace uka::kernels
