#include "qsa_topk.cuh"
#include "uka/prefill_gemm_policy.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/q6k.hpp"
#include "uka/moe_quant.hpp"
#include "uka/rdna4_cache_hint.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace uka::kernels {

namespace {

constexpr int kWaves = 4;
constexpr int kTileT = 8;

__device__ __forceinline__ float fp16_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8,  32));
    v = fmaxf(v, __shfl_xor(v, 4,  32));
    v = fmaxf(v, __shfl_xor(v, 2,  32));
    v = fmaxf(v, __shfl_xor(v, 1,  32));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x)    { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float4 load_f4(const float* p, int idx) {
    return *reinterpret_cast<const float4*>(p + idx);
}

__device__ __forceinline__ float4 load_h4(const __half* p, int idx) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p + idx);
    const __half* h = reinterpret_cast<const __half*>(&raw);
    return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
}

using half8  = _Float16 __attribute__((ext_vector_type(8)));
using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

// gfx11 WMMA fragment helper: load 16 consecutive fp16 elements with 2x 128-bit loads.
// Requires p to be 16-byte aligned (e.g., LDS rows with a stride that is a multiple of 8 halfs).
template <typename T>
__device__ __forceinline__ half16 load_h16(const T* p) {
    half16 v;
    uint4* dv = reinterpret_cast<uint4*>(&v);
    dv[0] = *reinterpret_cast<const uint4*>(p);
    dv[1] = *reinterpret_cast<const uint4*>(p + 8);
    return v;
}

// ---- RDNA 4 (gfx1201) & RDNA 3.5 (gfx1151) Native WMMA Quantized GEMM ----
// Tile: BM = 64 (M = T), BN = 64 (N), BK = 32 (exact 1 BlockQ8_0 / UKA_Q8 block!).
// WMode: 0 = F32, 1 = Q8_0, 2 = UKA_Q8 (16B-aligned coalesced qs + scales!)
template <int WMode>
__global__ void gemm_wmma_64x64x32_kernel(
    const void* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[64][40];

    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int wave_m = wave >> 2;   // 0..1 (32 rows each)
    const int wave_n = wave & 3;    // 0..3 (16 cols each)

    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int nb = K >> 5;
    const int load_r = tid >> 2;        // 0..63
    const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gm = m0 + load_r;
        if (gm < T) {
            const float* xp = X + static_cast<size_t>(gm) * K + k0 + load_c;
            const float4 x0 = load_f4(xp, 0);
            const float4 x1 = load_f4(xp, 4);
            s_A[load_r][load_c + 0] = (_Float16)x0.x; s_A[load_r][load_c + 1] = (_Float16)x0.y;
            s_A[load_r][load_c + 2] = (_Float16)x0.z; s_A[load_r][load_c + 3] = (_Float16)x0.w;
            s_A[load_r][load_c + 4] = (_Float16)x1.x; s_A[load_r][load_c + 5] = (_Float16)x1.y;
            s_A[load_r][load_c + 6] = (_Float16)x1.z; s_A[load_r][load_c + 7] = (_Float16)x1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_A[load_r][load_c + i] = (_Float16)0.0f;
        }

        const int gn = n0 + load_r;
        if (gn < N) {
            if constexpr (WMode == 1) {
                const BlockQ8_0& blk = static_cast<const BlockQ8_0*>(W)[static_cast<size_t>(gn) * nb + (k0 >> 5)];
                const float d = fp16_to_f32(blk.d);
                const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + load_c);
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_B[load_r][load_c + i] = (_Float16)(d * float(qp[i]));
            } else if constexpr (WMode == 2) {
                const int8_t* W_qs = static_cast<const int8_t*>(W);
                const uint16_t* W_sc = reinterpret_cast<const uint16_t*>(W_qs + static_cast<size_t>(N) * K);
                const float d = fp16_to_f32(W_sc[static_cast<size_t>(gn) * nb + (k0 >> 5)]);
                const uint2 raw = *reinterpret_cast<const uint2*>(W_qs + static_cast<size_t>(gn) * K + k0 + load_c);
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_B[load_r][load_c + i] = (_Float16)(d * float(qp[i]));
            } else if constexpr (WMode == 3) {
                const uint4 raw = *reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(W) + static_cast<size_t>(gn) * K + k0 + load_c);
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
                    float fv;
                    __builtin_memcpy(&fv, &u, sizeof(float));
                    s_B[load_r][load_c + i] = (_Float16)fv;
                }
            } else {
                const float* wp = static_cast<const float*>(W) + static_cast<size_t>(gn) * K + k0 + load_c;
                const float4 w0 = load_f4(wp, 0);
                const float4 w1 = load_f4(wp, 4);
                s_B[load_r][load_c + 0] = (_Float16)w0.x; s_B[load_r][load_c + 1] = (_Float16)w0.y;
                s_B[load_r][load_c + 2] = (_Float16)w0.z; s_B[load_r][load_c + 3] = (_Float16)w0.w;
                s_B[load_r][load_c + 4] = (_Float16)w1.x; s_B[load_r][load_c + 5] = (_Float16)w1.y;
                s_B[load_r][load_c + 6] = (_Float16)w1.z; s_B[load_r][load_c + 7] = (_Float16)w1.w;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_B[load_r][load_c + i] = (_Float16)0.0f;
        }
        __syncthreads();

        const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn  = wave_n * 16 + (lane & 15);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            half8 a0, a1, b0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a0[i] = s_A[wm0][kh + i];
                a1[i] = s_A[wm1][kh + i];
                b0[i] = s_B[wn][kh + i];
            }
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c1);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 b0 = load_h16(&s_B[wn][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
#endif
        }
        __syncthreads();
    }

    const int col = n0 + wave_n * 16 + (lane & 15);
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r0 = m0 + wave_m * 32 + ((lane >> 4) << 3) + i;
#else
            const int r0 = m0 + wave_m * 32 + i * 2 + (lane >> 4);
#endif
            const int r1 = r0 + 16;
            if (r0 < T) Y[static_cast<size_t>(r0) * N + col] = c0[i];
            if (r1 < T) Y[static_cast<size_t>(r1) * N + col] = c1[i];
        }
    }
}

// High-intensity 64x128x32 WMMA Quantized GEMM: each wave computes 2x2 = 4 WMMAs per 16-K step (8 WMMAs per barrier!)
template <int WMode>
__global__ void gemm_wmma_64x128x32_kernel(
    const void* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[128][40];

    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int wave_m = wave >> 2;   // 0..1 (32 rows each)
    const int wave_n = wave & 3;    // 0..3 (32 cols each)

    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    float8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int nb = K >> 5;
    const int load_r = tid >> 2;        // 0..63
    const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gm = m0 + load_r;
        if (gm < T) {
            const float* xp = X + static_cast<size_t>(gm) * K + k0 + load_c;
            const float4 x0 = load_f4(xp, 0);
            const float4 x1 = load_f4(xp, 4);
            s_A[load_r][load_c + 0] = (_Float16)x0.x; s_A[load_r][load_c + 1] = (_Float16)x0.y;
            s_A[load_r][load_c + 2] = (_Float16)x0.z; s_A[load_r][load_c + 3] = (_Float16)x0.w;
            s_A[load_r][load_c + 4] = (_Float16)x1.x; s_A[load_r][load_c + 5] = (_Float16)x1.y;
            s_A[load_r][load_c + 6] = (_Float16)x1.z; s_A[load_r][load_c + 7] = (_Float16)x1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_A[load_r][load_c + i] = (_Float16)0.0f;
        }

        #pragma unroll
        for (int half_b = 0; half_b < 2; ++half_b) {
            const int br = load_r + half_b * 64;
            const int gn = n0 + br;
            if (gn < N) {
                if constexpr (WMode == 1) {
                    const BlockQ8_0& blk = static_cast<const BlockQ8_0*>(W)[static_cast<size_t>(gn) * nb + (k0 >> 5)];
                    const float d = fp16_to_f32(blk.d);
                    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + load_c);
                    const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_B[br][load_c + i] = (_Float16)(d * float(qp[i]));
                } else if constexpr (WMode == 2) {
                    const int8_t* W_qs = static_cast<const int8_t*>(W);
                    const uint16_t* W_sc = reinterpret_cast<const uint16_t*>(W_qs + static_cast<size_t>(N) * K);
                    const float d = fp16_to_f32(W_sc[static_cast<size_t>(gn) * nb + (k0 >> 5)]);
                    const uint2 raw = *reinterpret_cast<const uint2*>(W_qs + static_cast<size_t>(gn) * K + k0 + load_c);
                    const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_B[br][load_c + i] = (_Float16)(d * float(qp[i]));
                } else if constexpr (WMode == 3) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        static_cast<const uint16_t*>(W) + static_cast<size_t>(gn) * K + k0 + load_c);
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
                        float fv;
                        __builtin_memcpy(&fv, &u, sizeof(float));
                        s_B[br][load_c + i] = (_Float16)fv;
                    }
                } else {
                    const float* wp = static_cast<const float*>(W) + static_cast<size_t>(gn) * K + k0 + load_c;
                    const float4 w0 = load_f4(wp, 0);
                    const float4 w1 = load_f4(wp, 4);
                    s_B[br][load_c + 0] = (_Float16)w0.x; s_B[br][load_c + 1] = (_Float16)w0.y;
                    s_B[br][load_c + 2] = (_Float16)w0.z; s_B[br][load_c + 3] = (_Float16)w0.w;
                    s_B[br][load_c + 4] = (_Float16)w1.x; s_B[br][load_c + 5] = (_Float16)w1.y;
                    s_B[br][load_c + 6] = (_Float16)w1.z; s_B[br][load_c + 7] = (_Float16)w1.w;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_B[br][load_c + i] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        [[maybe_unused]] const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn0 = wave_n * 32 + (lane & 15);
        [[maybe_unused]] const int wn1 = wn0 + 16;

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_B[wn0][kh]);
            const half8 b1 = *reinterpret_cast<const half8*>(&s_B[wn1][kh]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, c11);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 b0 = load_h16(&s_B[wn0][ks]);
            const half16 b1 = load_h16(&s_B[wn1][ks]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
#endif
        }
        __syncthreads();
    }

    const int col0 = n0 + wave_n * 32 + (lane & 15);
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int r0 = m0 + wave_m * 32 + ((lane >> 4) << 3) + i;
#else
        const int r0 = m0 + wave_m * 32 + i * 2 + (lane >> 4);
#endif
        const int r1 = r0 + 16;
        if (r0 < T) {
            if (col0 < N) Y[static_cast<size_t>(r0) * N + col0] = c00[i];
            if (col1 < N) Y[static_cast<size_t>(r0) * N + col1] = c01[i];
        }
        if (r1 < T) {
            if (col0 < N) Y[static_cast<size_t>(r1) * N + col0] = c10[i];
            if (col1 < N) Y[static_cast<size_t>(r1) * N + col1] = c11[i];
        }
    }
}

// Dense-tile payload for the opt-in pipelined WMMA GEMM.  Only the fields
// selected by WMode are live after constant folding.
struct WmmaV5Tile {
    float4 x0, x1;
    uint4 b0, b1;
    float4 w00, w01, w10, w11;
};

__device__ __forceinline__ float4 zero_f4() {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ uint4 zero_u4() {
    return make_uint4(0, 0, 0, 0);
}

// A positive HCWidth groups four streams for a single fused gate.
template <int WMode, int HCWidth>
__device__ __forceinline__ void load_wmma_v5_tile(
    const void* __restrict__ W,
    const float* __restrict__ X,
    int T, int N, int K,
    int m0, int n0, int load_r, int load_c, int k0,
    WmmaV5Tile& t) {
    constexpr bool FuseHC = HCWidth != 0;
    const int gm = m0 + load_r;
    if (gm < T) {
        const float* xp = X + static_cast<size_t>(gm) * K + k0 + load_c;
        t.x0 = load_f4(xp, 0);
        t.x1 = load_f4(xp, 4);
    } else {
        t.x0 = zero_f4();
        t.x1 = zero_f4();
    }

    #pragma unroll
    for (int half_b = 0; half_b < 2; ++half_b) {
        // A fused tile covers the same 32 channels in each of four HC streams.
        const int gn = FuseHC ? n0 / 4 + load_r % 32 + (load_r / 32 + 2 * half_b) * HCWidth
                              : n0 + load_r + half_b * 64;
        const bool valid = gn < N;
        if constexpr (WMode == 3) {
            uint4 raw = zero_u4();
            if (valid) {
                raw = *reinterpret_cast<const uint4*>(
                    static_cast<const uint16_t*>(W) + static_cast<size_t>(gn) * K + k0 + load_c);
            }
            if (half_b == 0) t.b0 = raw; else t.b1 = raw;
        } else {
            float4 w0 = zero_f4(), w1 = zero_f4();
            if (valid) {
                const float* wp = static_cast<const float*>(W) + static_cast<size_t>(gn) * K + k0 + load_c;
                w0 = load_f4(wp, 0);
                w1 = load_f4(wp, 4);
            }
            if (half_b == 0) { t.w00 = w0; t.w01 = w1; }
            else             { t.w10 = w0; t.w11 = w1; }
        }
    }
}

__device__ __forceinline__ void store_h8_from_f32x8(
    _Float16* __restrict__ dst, float4 v0, float4 v1) {
    dst[0] = (_Float16)v0.x; dst[1] = (_Float16)v0.y;
    dst[2] = (_Float16)v0.z; dst[3] = (_Float16)v0.w;
    dst[4] = (_Float16)v1.x; dst[5] = (_Float16)v1.y;
    dst[6] = (_Float16)v1.z; dst[7] = (_Float16)v1.w;
}

__device__ __forceinline__ void store_h8_from_bf16x8(
    _Float16* __restrict__ dst, uint4 raw) {
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
        float fv;
        __builtin_memcpy(&fv, &u, sizeof(float));
        dst[i] = (_Float16)fv;
    }
}

template <int WMode>
__device__ __forceinline__ void store_wmma_v5_tile(
    const WmmaV5Tile& t,
    _Float16 s_A[64][40], _Float16 s_B[128][40],
    int load_r, int load_c) {
    store_h8_from_f32x8(&s_A[load_r][load_c], t.x0, t.x1);
    if constexpr (WMode == 3) {
        store_h8_from_bf16x8(&s_B[load_r][load_c], t.b0);
        store_h8_from_bf16x8(&s_B[load_r + 64][load_c], t.b1);
    } else {
        store_h8_from_f32x8(&s_B[load_r][load_c], t.w00, t.w01);
        store_h8_from_f32x8(&s_B[load_r + 64][load_c], t.w10, t.w11);
    }
}

// Opt-in dense 64x128x32 WMMA GEMM.  The arithmetic sequence is identical to
// gemm_wmma_64x128x32_kernel: each output still consumes contiguous K as two
// ordered 16-K WMMA steps per 32-K tile.  The difference is only scheduling:
// the next tile's global loads are issued before the current tile's WMMAs so
// their latency overlaps tensor-core work instead of sitting between barriers.
template <int WMode, int HCWidth>
__device__ __forceinline__ void gemm_v5_tile(
    const void* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K, const float* xn) {
    constexpr bool FuseHC = HCWidth != 0;
    static_assert(WMode == 0 || WMode == 3);
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[128][40];

    const int tid    = threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int wave_m = FuseHC ? wave >> 1 : wave >> 2;
    const int wave_n = FuseHC ? wave & 1 : wave & 3;

    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    float8 c00 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c01 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c10 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c11 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int load_r = tid >> 2;
    const int load_c = (tid & 3) << 3;

    WmmaV5Tile cur{};
    load_wmma_v5_tile<WMode, HCWidth>(W, X, T, N, K, m0, n0, load_r, load_c, 0, cur);
    store_wmma_v5_tile<WMode>(cur, s_A, s_B, load_r, load_c);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += 32) {
        WmmaV5Tile next{};
        const bool have_next = (k0 + 32) < K;
        if (have_next) {
            load_wmma_v5_tile<WMode, HCWidth>(W, X, T, N, K, m0, n0, load_r, load_c, k0 + 32, next);
        }

        [[maybe_unused]] const int wm0 = wave_m * (FuseHC ? 16 : 32) + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn0 = wave_n * (FuseHC ? 16 : 32) + (lane & 15);
        [[maybe_unused]] const int wn1 = wn0 + (FuseHC ? 32 : 16);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_B[wn0][kh]);
            const half8 b1 = *reinterpret_cast<const half8*>(&s_B[wn1][kh]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, c01);
            if constexpr (FuseHC) {
                const half8 b2 = *reinterpret_cast<const half8*>(&s_B[wn0 + 64][kh]);
                const half8 b3 = *reinterpret_cast<const half8*>(&s_B[wn0 + 96][kh]);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b2, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b3, c11);
            } else {
                const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, c11);
            }
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 b0 = load_h16(&s_B[wn0][ks]);
            const half16 b1 = load_h16(&s_B[wn1][ks]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            if constexpr (FuseHC) {
                const half16 b2 = load_h16(&s_B[wn0 + 64][ks]);
                const half16 b3 = load_h16(&s_B[wn0 + 96][ks]);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, c11);
            } else {
                const half16 a1 = load_h16(&s_A[wm1][ks]);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
            }
#endif
        }
        __syncthreads();
        if (have_next) {
            store_wmma_v5_tile<WMode>(next, s_A, s_B, load_r, load_c);
            __syncthreads();
        }
    }

    if constexpr (FuseHC) {
        // One wave owns all four gates. Preserve gr_pre_gated_batch_kernel's
        // stream order and FP32 sigmoid, without materializing the gate matrix.
        const int col = n0 / 4 + wave_n * 16 + (lane & 15);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int row = m0 + wave_m * 16 + ((lane >> 4) << 3) + i;
#else
            const int row = m0 + wave_m * 16 + i * 2 + (lane >> 4);
#endif
            if (row < T) {
                const auto* x = xn + size_t(row) * (4 * HCWidth) + col;
                float sum = 0.0f;
                sum += x[0] * sigmoid_f(c00[i]);
                sum += x[HCWidth] * sigmoid_f(c01[i]);
                sum += x[2 * HCWidth] * sigmoid_f(c10[i]);
                sum += x[3 * HCWidth] * sigmoid_f(c11[i]);
                Y[size_t(row) * HCWidth + col] = sum * 0.25f;
            }
        }
        return;
    }

    const int col0 = n0 + wave_n * 32 + (lane & 15);
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int r0 = m0 + wave_m * 32 + ((lane >> 4) << 3) + i;
#else
        const int r0 = m0 + wave_m * 32 + i * 2 + (lane >> 4);
#endif
        const int r1 = r0 + 16;
        if (r0 < T) {
            if (col0 < N) Y[static_cast<size_t>(r0) * N + col0] = c00[i];
            if (col1 < N) Y[static_cast<size_t>(r0) * N + col1] = c01[i];
        }
        if (r1 < T) {
            if (col0 < N) Y[static_cast<size_t>(r1) * N + col0] = c10[i];
            if (col1 < N) Y[static_cast<size_t>(r1) * N + col1] = c11[i];
        }
    }
}

template <int WMode>
__global__ void gemm_wmma_64x128x32_v5_kernel(
    const void* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    gemm_v5_tile<WMode, 0>(W, X, Y, T, N, K, nullptr);
}

// Flash-Next HC down has only 320 output channels. A 64x64 tile leaves
// just 20 workgroups at T=256. Give each wave one 16x16 or 16x32 tile
// without staging through LDS. Keep the same half casts and K order.
template<int Columns>
__global__ void flash_hc_down_kernel(const uint16_t* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y, int tokens) {
#if defined(__gfx1201__)
    constexpr int N = 320, K = 10240;
    using words = uint16_t __attribute__((ext_vector_type(8)));
    const int lane = threadIdx.x;
    const int off = lane / 16 * 8;
    const int r0 = blockIdx.y * 16;
    const int row = min(r0 + (lane & 15), tokens - 1);
    const int col = blockIdx.x * (16 * Columns) + (lane & 15);
    float8 acc[Columns]{};
    // Stage four consecutive K fragments before using any of them.
    #pragma unroll 1
    for (int k = 0; k < K; k += 64) {
        float8 a[4];
        words b[4][Columns];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int kk = k + j * 16 + off;
            __builtin_memcpy(&a[j], x + row * K + kk, sizeof(float8));
            #pragma unroll
            for (int h = 0; h < Columns; ++h)
                __builtin_memcpy(&b[j][h], w + (col + 16 * h) * K + kk, sizeof(words));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half8 ax = __builtin_convertvector(a[j], half8);
            #pragma unroll
            for (int h = 0; h < Columns; ++h) {
                half8 bw;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    bw[i] = _Float16(__builtin_bit_cast(float, uint32_t(b[j][h][i]) << 16));
                acc[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ax, bw, acc[h]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < Columns; ++h) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int r = r0 + off + j;
            if (r < tokens) y[r * N + col + h * 16] = acc[h][j];
        }
    }
#endif
}

__global__ void flash_hc_up_gr_kernel(const void* W, const float* lo, const float* xn, float* mixed, int T) {
    gemm_v5_tile<3, 2560>(W, lo, mixed, T, 10240, 320, xn);
}

__global__ void mix_hc_up_gr_kernel(const float* W, const float* lo, const float* xn, float* mixed, int T) {
    gemm_v5_tile<0, 2048>(W, lo, mixed, T, 8192, 256, xn);
}

// ---- 8-Token Register-Tiled Quantized GEMM: Y[T, N] = X[T, K] * W[N, K]^T ----

__global__ void gemm_q8_0_tile8_kernel(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0   = blockIdx.y * kTileT;
    if (row >= N || t0 >= T) return;

    const int nt = min(kTileT, T - t0);
    const int nb = K >> 5;
    const BlockQ8_0* row_ptr = W + static_cast<size_t>(row) * nb;
    const int sub = lane >> 2;
    const int q8  = (lane & 3) << 3;

    float acc[kTileT] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = sub; b < nb; b += 8) {
        const BlockQ8_0& blk = row_ptr[b];
        const float d = fp16_to_f32(blk.d);
        const int8_t* qp = blk.qs + q8;
        const float w0 = d * float(qp[0]), w1 = d * float(qp[1]);
        const float w2 = d * float(qp[2]), w3 = d * float(qp[3]);
        const float w4 = d * float(qp[4]), w5 = d * float(qp[5]);
        const float w6 = d * float(qp[6]), w7 = d * float(qp[7]);
        const int k_off = (b << 5) + q8;

        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            if (ti < nt) {
                const float* xt = X + static_cast<size_t>(t0 + ti) * K + k_off;
                const float4 x0 = load_f4(xt, 0);
                const float4 x1 = load_f4(xt, 4);
                float s = acc[ti];
                s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
                s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
                s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                acc[ti] = s;
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < kTileT; ++ti) {
        if (ti < nt) {
            float v = wave32_sum(acc[ti]);
            if (lane == 0) Y[static_cast<size_t>(t0 + ti) * N + row] = v;
        }
    }
}

__global__ void gemm_f32_tile8_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0   = blockIdx.y * kTileT;
    if (row >= N || t0 >= T) return;

    const int nt = min(kTileT, T - t0);
    const int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);

    float acc[kTileT] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = lane; k < K4; k += 32) {
        const float4 wv = w4[k];
        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            if (ti < nt) {
                const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(t0 + ti) * K)[k];
                float s = acc[ti];
                s = fmaf(wv.x, xv.x, s); s = fmaf(wv.y, xv.y, s);
                s = fmaf(wv.z, xv.z, s); s = fmaf(wv.w, xv.w, s);
                acc[ti] = s;
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < kTileT; ++ti) {
        if (ti < nt) {
            float v = wave32_sum(acc[ti]);
            if (lane == 0) Y[static_cast<size_t>(t0 + ti) * N + row] = v;
        }
    }
}

// Opt-in FP32 tile8 variant.  Each wave owns four rows and loads each X
// float4 once instead of once per row.  For any one output element the FMA
// sequence is unchanged from gemm_f32_tile8_kernel: k lanes keep the same
// stride-32 ownership, x/y/z/w stay in order, and the final wave32 reduction
// is bit-identical.  Only independent rows are interleaved in time.
__global__ void gemm_f32_tile8_v5_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    constexpr int kRows = 4;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * (kWaves * kRows) + wave;
    const int t0   = blockIdx.y * kTileT;
    if (row0 >= N || t0 >= T) return;

    const int nt = min(kTileT, T - t0);
    const int K4 = K >> 2;

    float acc[kRows][kTileT] = {};
    for (int k = lane; k < K4; k += 32) {
        float4 wv[kRows];
        #pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
            const int row = row0 + rr * kWaves;
            wv[rr] = zero_f4();
            if (row < N) {
                wv[rr] = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K)[k];
            }
        }

        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            if (ti < nt) {
                const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(t0 + ti) * K)[k];
                #pragma unroll
                for (int rr = 0; rr < kRows; ++rr) {
                    const int row = row0 + rr * kWaves;
                    if (row < N) {
                        float s = acc[rr][ti];
                        s = fmaf(wv[rr].x, xv.x, s); s = fmaf(wv[rr].y, xv.y, s);
                        s = fmaf(wv[rr].z, xv.z, s); s = fmaf(wv[rr].w, xv.w, s);
                        acc[rr][ti] = s;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
        const int row = row0 + rr * kWaves;
        if (row < N) {
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (ti < nt) {
                    float v = wave32_sum(acc[rr][ti]);
                    if (lane == 0) Y[static_cast<size_t>(t0 + ti) * N + row] = v;
                }
            }
        }
    }
}

// ---- Batched Embedding & Hyper-Connections ----

__global__ void embed_q8_0_to_hc_batch_kernel(
    const BlockQ8_0* __restrict__ emb,
    const int32_t* __restrict__ ids,
    float* __restrict__ R,
    int T, int H, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;
    if (idx >= H || t >= T) return;
    const int32_t tok = ids[t];
    const int nb = H >> 5;
    const BlockQ8_0& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 5)];
    const float val = fp16_to_f32(blk.d) * float(blk.qs[idx & 31]);
    float* Rt = R + static_cast<size_t>(t) * hc * H;
    for (int c = 0; c < hc; ++c) Rt[static_cast<size_t>(c) * H + idx] = val;
}

__device__ __forceinline__ float dequant_q5k_embed_at(const BlockQ5_K& blk, int idx) {
    const int sub = (idx >> 5) & 7;
    const int j = idx & 31;
    uint8_t sc, mn;
    get_scale_min_k4(sub, blk.scales, sc, mn);
    const uint8_t qb = blk.qs[(sub >> 1) * 32 + j];
    const uint32_t code4 = (sub & 1) ? (qb >> 4) : (qb & 0x0Fu);
    const uint32_t hi = ((blk.qh[j] >> sub) & 1u) << 4;
    return fp16_to_f32(blk.d) * float(sc) * float(code4 | hi) - fp16_to_f32(blk.dmin) * float(mn);
}

__global__ void embed_q5_k_to_hc_batch_kernel(
    const BlockQ5_K* __restrict__ emb,
    const int32_t* __restrict__ ids,
    float* __restrict__ R,
    int T, int H, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;
    if (idx >= H || t >= T) return;
    const int32_t tok = ids[t];
    const int nb = H >> 8;
    const BlockQ5_K& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 8)];
    const float val = dequant_q5k_embed_at(blk, idx & 255);
    float* Rt = R + static_cast<size_t>(t) * hc * H;
    for (int c = 0; c < hc; ++c) Rt[static_cast<size_t>(c) * H + idx] = val;
}

__global__ void gr_down_silu_batch_kernel(float* __restrict__ lo, int total, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) lo[i] = silu_f(lo[i] * inv_hc);
}

template<bool mix_only = false>
__global__ void gr_pre_gated_batch_kernel(
    const float* __restrict__ xn,
    float* __restrict__ gate,
    float* __restrict__ mixed,
    int T, int H, int hc) {
    if constexpr (mix_only) hc = 4;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= H || t >= T) return;
    const float* xnt = xn + static_cast<size_t>(t) * hc * H;
    float* gt = gate + static_cast<size_t>(t) * hc * H;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t i = static_cast<size_t>(c) * H + d;
        const float p = xnt[i] * sigmoid_f(gt[i]);
        if constexpr (!mix_only) gt[i] = p;
        sum += p;
    }
    mixed[static_cast<size_t>(t) * H + d] = sum / float(hc);
}

// Same math as gr_pre_gated_batch_kernel plus a fp16 copy of `mixed` — lets
// the caller skip a separate f32_to_fp16 launch; bitwise identical outputs.
__global__ void gr_pre_gated_batch_fp16_kernel(
    const float* __restrict__ xn,
    float* __restrict__ gate,
    float* __restrict__ mixed,
    __half* __restrict__ mixed16,
    __half* __restrict__ exchange, int T, int H, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= H || t >= T) return;
    const float* xnt = xn + static_cast<size_t>(t) * hc * H;
    float* gt = gate + static_cast<size_t>(t) * hc * H;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t i = static_cast<size_t>(c) * H + d;
        const float p = xnt[i] * sigmoid_f(gt[i]);
        gt[i] = p;
        sum += p;
    }
    const float v = sum / float(hc);
    mixed[static_cast<size_t>(t) * H + d]  = v;
    const __half value = __float2half(v);
    mixed16[static_cast<size_t>(t) * H + d] = value;
    if (exchange) exchange[static_cast<size_t>(t) * H + d] = value;
}

// Preserve the 256-thread grouped RMSNorm reduction tree. Each thread
// keeps its eight updated residuals through the block reduction.
__global__ void mix_gr_write_norm_kernel(float* residual, const float* bo, const float* inj,
                                         const float* gamma, float* y, float eps) {
    __shared__ float partial[8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    const int base = row * 2048 + tid;
    const float w = 2.0f * sigmoid_f(inj[row] * 0.25f);
    float v[8], sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = base + i * 256;
        v[i] = fmaf(bo[(row / 4) * 2048 + tid + i * 256], w, residual[j]);
        residual[j] = v[i];
        sum = fmaf(v[i], v[i], sum);
    }
    sum = wave32_sum(sum);
    if (!lane) partial[tid / 32] = sum;
    __syncthreads();
    const float total = wave32_sum(lane < 8 ? partial[lane] : 0.0f);
    const float scale = rsqrtf(total / 2048.0f + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = v[i] * scale;
        y[base + i * 256] = gamma ? x * gamma[(row % 4) * 2048 + tid + i * 256] : x;
    }
}

template<int Streams>
__global__ void gr_write_batch_kernel(
    float* __restrict__ R,
    const float* __restrict__ bo,
    const float* __restrict__ inj,
    int T, int H, int hc) {
    if constexpr (Streams) hc = Streams;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= H || t >= T) return;
    float* Rt = R + static_cast<size_t>(t) * hc * H;
    const float bv = bo[static_cast<size_t>(t) * H + d];
    const float* it = inj + static_cast<size_t>(t) * hc;
    const float inv_hc = 1.0f / float(hc);
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * sigmoid_f(it[c] * inv_hc);
        Rt[static_cast<size_t>(c) * H + d] = fmaf(bv, w, Rt[static_cast<size_t>(c) * H + d]);
    }
}

// ---- Batched PLE PostOps ----

__global__ void ple_gate_batch_kernel(const float* __restrict__ key, const float* __restrict__ qry, float* __restrict__ g, int H, float inv_sqrt_H) {
    __shared__ float s_part[8];
    const int row  = blockIdx.x; // 0 .. T*hc - 1
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;
    for (int d = tid; d < H; d += 256) {
        acc += key[static_cast<size_t>(row) * H + d] * qry[static_cast<size_t>(row) * H + d];
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    __syncthreads();
    float total = wave32_sum((lane < 8) ? s_part[lane] : 0.0f);
    if (tid == 0) {
        const float s = total * inv_sqrt_H;
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        g[row] = sigmoid_f(sign * mag);
    }
}

__global__ void ple_mul_gate_batch_kernel(const float* __restrict__ val, const float* __restrict__ g, float* __restrict__ gated, int T, int H, int hc) {
    const int hc_dim = H * hc;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = blockIdx.y;
    if (idx >= hc_dim || t >= T) return;
    gated[static_cast<size_t>(t) * hc_dim + idx] =
        val[static_cast<size_t>(t) * H + (idx % H)] * g[static_cast<size_t>(t) * hc + (idx / H)];
}

__global__ void ple_dilated_conv_batch_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ norm,
    float* __restrict__ hist, // [hc_dim, 9] updated after computing all T tokens
    const float* __restrict__ w,
    int T, int hc_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;

    float* hcol = hist + static_cast<size_t>(c) * 9;
    const float* wc = w + static_cast<size_t>(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];

    // Load 9-tap history into registers
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = hcol[i];

    for (int t = 0; t < T; ++t) {
        const size_t off = static_cast<size_t>(t) * hc_dim + c;
        const float xn = norm[off];
        // taps: 9 back = h[0], 6 back = h[3], 3 back = h[6], 0 back = xn.
        // Keep the serial kernel's accumulation order (and its FMA contraction
        // opportunities) instead of a reassociated four-term expression.
        float conv = 0.0f;
        conv += h[0] * w0;
        conv += h[3] * w1;
        conv += h[6] * w2;
        conv += xn * w3;
        R[off] = R[off] + (gated[off] + silu_f(conv));
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = xn;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) hcol[i] = h[i];
}

// ---- Fused Chunk-GDN (keeps state in registers across all T tokens!) ----

// Parallel Chunk-GDN Conv1D + SiLU: 4-tap causal conv has NO recurrence, so parallelize across T in 64-tok tiles!
// Grid: ((C + 255) / 256, (T + 63) / 64), Block: (256)
__global__ void gdn_chunk_conv_silu_par_kernel(
    const float* __restrict__ conv_state, // [C, 3]
    const float* __restrict__ qkv,        // [T, C]
    const float* __restrict__ w,          // [C, 4]
    float* __restrict__ h_out,            // [T, C]
    int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t_beg = blockIdx.y * 64;
    const int t_end = min(T, t_beg + 64);
    const float* hs = conv_state + static_cast<size_t>(c) * 3;
    const float* wc = w + static_cast<size_t>(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];

    auto get_qkv = [&](int t) -> float {
        if (t >= 0) return qkv[static_cast<size_t>(t) * C + c];
        return hs[3 + t]; // t in {-3, -2, -1} -> hs[0, 1, 2]
    };
    float v0 = get_qkv(t_beg - 3);
    float v1 = get_qkv(t_beg - 2);
    float v2 = get_qkv(t_beg - 1);
    for (int t = t_beg; t < t_end; ++t) {
        const float v3 = qkv[static_cast<size_t>(t) * C + c];
        const float sum = fmaf(v3, w3, fmaf(v2, w2, fmaf(v1, w1, v0 * w0)));
        h_out[static_cast<size_t>(t) * C + c] = silu_f(sum);
        v0 = v1; v1 = v2; v2 = v3;
    }
}

__global__ void gdn_chunk_conv_save_state_kernel(
    const float* __restrict__ conv_in,  // [C, 3]
    float* __restrict__ conv_out,       // [C, 3]
    const float* __restrict__ qkv,      // [T, C]
    int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* hin = conv_in + static_cast<size_t>(c) * 3;
    float s0 = hin[0], s1 = hin[1], s2 = hin[2];
    auto get_last = [&](int idx) -> float {
        if (idx >= 0) return qkv[static_cast<size_t>(idx) * C + c];
        if (idx == -1) return s2;
        if (idx == -2) return s1;
        return s0;
    };
    float* hout = conv_out + static_cast<size_t>(c) * 3;
    hout[0] = get_last(T - 3);
    hout[1] = get_last(T - 2);
    hout[2] = get_last(T - 1);
}

__global__ void gdn_chunk_l2_norm_kernel(float* __restrict__ h_all, int T, int C, int n_k_heads, int S, float eps) {
    const int head_idx = blockIdx.x; // 0 .. 2*n_k_heads - 1 (q and k)
    const int t        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31, S=128 -> 4 elems/lane
    if (t >= T) return;
    float* r = h_all + static_cast<size_t>(t) * C + static_cast<size_t>(head_idx) * S;
    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = r[i * 32 + lane];
        acc = fmaf(v[i], v[i], acc);
    }
    const float inv = rsqrtf(wave32_sum(acc) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) r[i * 32 + lane] = v[i] * inv;
}

__global__ void gdn_chunk_alpha_beta_gate_kernel(
    const float* __restrict__ alpha,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta,
    float* __restrict__ gate,
    int T, int h_v) {
    const int i = threadIdx.x;
    const int t = blockIdx.x;
    if (i >= h_v || t >= T) return;
    const size_t off = static_cast<size_t>(t) * h_v + i;
    beta[off] = sigmoid_f(beta[off]);
    const float val = alpha[off] + dt[i];
    const float sp = (val > 20.0f) ? val : log1pf(expf(val));
    gate[off] = sp * ssm_a[i];
}

// Each wave keeps its state columns in registers across the token loop.
// Grouping columns lets small verify batches reuse each lane's Q and K loads.
template<int columns_per_wave>
__global__ void gdn_chunk_step_kernel(
    const float* __restrict__ state_in,  // [h_v, S, S]
    float* __restrict__ state_out,       // [h_v, S, S]
    const float* __restrict__ h_all,     // [T, C]
    const float* __restrict__ gate,      // [T, h_v]
    const float* __restrict__ beta,      // [T, h_v]
    float* __restrict__ o_out,           // [T, h_v * S]
    int T, int C, int h_k, int h_v) {
    constexpr int S = 128;
    const int head = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int first_col = (blockIdx.y * 4 + wave) * columns_per_wave;
    const int qh   = head % h_k;
    const int qk   = S * h_k;

    const size_t s_off = (static_cast<size_t>(head) * S + first_col) * S + lane;
    const float* in_base  = state_in  + s_off;
    float*       out_base = state_out + s_off;
    float values[columns_per_wave][4];
    #pragma unroll
    for (int c = 0; c < columns_per_wave; ++c) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) values[c][r] = in_base[c * S + r * 32];
    }

    const float inv_sqrt_s = rsqrtf(float(S));
    for (int t = 0; t < T; ++t) {
        const float* ht = h_all + static_cast<size_t>(t) * C;
        const float* q  = ht;
        const float* k  = ht + qk;
        const float* v  = ht + 2 * qk;

        float k_r[4], q_r[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            k_r[r] = k[qh * S + i];
            q_r[r] = q[qh * S + i];
        }

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];

        #pragma unroll
        for (int c = 0; c < columns_per_wave; ++c) {
            const int col = first_col + c;
            float kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) kv = fmaf(values[c][r], k_r[r], kv);
            kv = wave32_sum(kv);

            const float delta = (v[head * S + col] - g_val * kv) * b_val;
            float att = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                values[c][r] = fmaf(k_r[r], delta, g_val * values[c][r]);
                att = fmaf(values[c][r], q_r[r], att);
            }
            att = wave32_sum(att);
            if (lane == 0) {
                o_out[(static_cast<size_t>(t) * h_v + head) * S + col] = att * inv_sqrt_s;
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < columns_per_wave; ++c) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) out_base[c * S + r * 32] = values[c][r];
    }
}

// Helper: 16x16x16 FP16->FP32 WMMA step C[m,n] += sum_{k=ks..ks+15} A[m,k] * B[n,k]
__device__ __forceinline__ float8 gdn_wmma_step(
    const __half* A_base, int strideA,
    const __half* B_base, int strideB,
    int ks, int lane, float8 acc) {
    const int mn = lane & 15;
    [[maybe_unused]] const __half* a_row = A_base + mn * strideA;
    [[maybe_unused]] const __half* b_row = B_base + mn * strideB;
#if defined(__gfx1201__) || defined(__gfx1200__)
    const int kh = ks + ((lane >> 4) << 3);
    half8 a, b;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = a_row[kh + i];
        b[i] = b_row[kh + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#elif defined(__gfx1151__) || defined(__gfx1100__)
    const half16 a = load_h16(a_row + ks);
    const half16 b = load_h16(b_row + ks);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#else
    return acc;
#endif
}

__device__ __forceinline__ int gdn_wmma_row(int lane, int r) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    return ((lane >> 4) << 3) + r;
#else
    return r * 2 + (lane >> 4);
#endif
}

// Stage 1 of 2-Stage WY Chunkwise GDN (BT = 32, S = 128):
// 100% PARALLEL across all (h_v = 48 heads) x (n_chunks) blocks!
// Computes G_cum, A^{-1}, W = A^{-1}@(beta*exp(G)*K), U = A^{-1}@(beta*V), and M_intra = lower(Q@K^T * exp(G[r]-G[c]))
// using WMMA Tensor Cores!
// Grid: (h_v, n_chunks), Block: (128 = 4 waves)
template<bool ContiguousHeads, bool Pack = false>
__global__ void gdn_wy_prepare_kernel(
    const float* __restrict__ h_all, // [T_sub, C]
    const float* __restrict__ gate,  // [T_sub, h_v]
    const float* __restrict__ beta,  // [T_sub, h_v]
    __half* __restrict__ out_W,      // [h_v, n_chunks, 32, 128]
    __half* __restrict__ out_U,      // [h_v, n_chunks, 32, 128]
    __half* __restrict__ out_M,      // [h_v, n_chunks, 32, 32]
    float*  __restrict__ out_G,      // [h_v, n_chunks, 32]
    int n_chunks, int C, int h_k, int h_v, __half* packed = nullptr) {
    constexpr int S  = 128;
    constexpr int BT = 32;
    const int head = blockIdx.x;
    const int ch   = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int wave = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int wm   = wave >> 1;   // 0 or 1
    const int wn   = wave & 1;    // 0 or 1
    const int qh   = ContiguousHeads ? head / (h_v / h_k) : head % h_k;
    const int qk   = S * h_k;
    const int t0   = ch * BT;
    const float inv_sqrt_s = rsqrtf(float(S));

    __shared__ __half s_K[BT][S];     // 8 KB
    __shared__ __half s_Q[BT][S];     // 8 KB (then reused as s_BT[S][BT] = 8 KB!)
    __shared__ float  s_A[BT][BT];    // 4 KB
    __shared__ __half s_A16[BT][BT];  // 2 KB
    __shared__ float  s_G[BT];
    __shared__ float  s_beta[BT];
    __shared__ float  s_row[BT];

    const size_t hc_idx = static_cast<size_t>(head) * n_chunks + ch;

    // 1. Load gate/beta + prefix-sum G[0..31], and cooperatively load K[32,128] & Q[32,128]
    if (tid < BT) {
        const size_t goff = static_cast<size_t>(t0 + tid) * h_v + head;
        float g_val = gate[goff];
        s_beta[tid] = beta[goff];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float prev = __shfl_up(g_val, d, 32);
            if (tid >= d) g_val += prev;
        }
        s_G[tid] = g_val;
        out_G[hc_idx * BT + tid] = g_val;
    }
    #pragma unroll
    for (int idx = tid; idx < BT * S; idx += 128) {
        const int t = idx >> 7;
        const int i = idx & 127;
        const float* ht = h_all + static_cast<size_t>(t0 + t) * C;
        s_Q[t][i] = __float2half(ht[qh * S + i]);
        s_K[t][i] = __float2half(ht[qk + qh * S + i]);
    }
    __syncthreads();

    // 2. WMMA: K @ K^T -> A[32, 32], AND Q @ K^T -> out_M[32, 32] (fused in the same pass while Q & K are hot!)
    float8 kk = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 qk_m = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int ks = 0; ks < S; ks += 16) {
        kk   = gdn_wmma_step(&s_K[wm * 16][0], S, &s_K[wn * 16][0], S, ks, lane, kk);
        qk_m = gdn_wmma_step(&s_Q[wm * 16][0], S, &s_K[wn * 16][0], S, ks, lane, qk_m);
    }
    {
        const int c = wn * 16 + (lane & 15);
        __half* dst_M = out_M + hc_idx * (BT * BT);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = wm * 16 + gdn_wmma_row(lane, r);
            if (row > c) {
                const float dec = __expf(s_G[row] - s_G[c]);
                s_A[row][c] = s_beta[row] * dec * kk[r];
                dst_M[row * BT + c] = __float2half(inv_sqrt_s * dec * qk_m[r]);
            } else if (row == c) {
                s_A[row][c] = 1.0f;
                dst_M[row * BT + c] = __float2half(inv_sqrt_s * qk_m[r]);
            } else {
                s_A[row][c] = 0.0f;
                dst_M[row * BT + c] = __float2half(0.0f);
            }
        }
    }
    __syncthreads();

    // Each lane owns one column of the inverse. Broadcast the original
    // row from registers and keep the increasing-m FMA order.
    if constexpr (Pack) {
        if (tid < BT) {
            float inv[BT];
            #pragma unroll
            for (int row = 0; row < BT; ++row) {
                const float a = s_A[row][tid];
                float sum = 0.0f;
                #pragma unroll
                for (int m = 0; m < row; ++m) {
                    const float coeff = __shfl(a, m, 32);
                    if (tid <= m) sum = fmaf(coeff, inv[m], sum);
                }
                inv[row] = tid < row ? -sum : a;
                s_A16[row][tid] = __float2half(inv[row]);
            }
        }
        // Reuse the idle attention buffer for Q and transposed K. Apply
        // decay before rounding, once for all eight value-column waves.
        auto* q = packed + hc_idx * 2 * BT * S;
        auto* kt = q + BT * S;
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            const auto* src = h_all + size_t(t0 + t) * C + qh * S + tid;
            q[t * S + tid] = __float2half(src[0] * (inv_sqrt_s * __expf(s_G[t])));
            kt[tid * BT + t] = __float2half(src[qk] * __expf(s_G[BT - 1] - s_G[t]));
        }
    } else {
        // 3. Invert unit-lower-triangular A[32, 32] in-place -> s_A16[32, 32]
        if (tid < BT) {
            const int c = tid;
            for (int row = 1; row < BT; ++row) {
                float sum = 0.0f;
                if (c < row) {
                    for (int m = c; m < row; ++m) {
                        sum = fmaf(s_A[row][m], s_A[m][c], sum);
                    }
                    s_row[c] = -sum;
                }
                if (c < row) {
                    s_A[row][c] = s_row[c];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < BT * BT; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            s_A16[r][c] = __float2half(s_A[r][c]);
        }

    }

    // 4. Build B_k^T[128, 32] = beta[t]*exp(G[t])*K[t,i] in s_Q (reused as [128][32]!) -> WMMA W = A^{-1} @ B_k!
    __half* s_BT_buf = &s_Q[0][0]; // [128, 32]
    #pragma unroll
    for (int idx = tid; idx < BT * S; idx += 128) {
        const int t = idx >> 7;
        const int i = idx & 127;
        s_BT_buf[i * BT + t] = __float2half(s_beta[t] * __expf(s_G[t]) * __half2float(s_K[t][i]));
    }
    __syncthreads();
    {
        // W[32, 128] = s_A16[32, 32] @ B_k^T[128, 32]^T: each wave owns 1 row-tile (16) x 4 col-tiles (64)
        __half* dst_W = out_W + hc_idx * (BT * S);
        const int m_off = wm * 16;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_off = wn * 64 + nt * 16;
            float8 w_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            w_acc = gdn_wmma_step(&s_A16[m_off][0], BT, s_BT_buf + n_off * BT, BT, 0,  lane, w_acc);
            w_acc = gdn_wmma_step(&s_A16[m_off][0], BT, s_BT_buf + n_off * BT, BT, 16, lane, w_acc);
            const int c = n_off + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_off + gdn_wmma_row(lane, r);
                dst_W[row * S + c] = __float2half(w_acc[r]);
            }
        }
    }
    __syncthreads();

    // 5. Build B_v^T[128, 32] = beta[t]*V[t,i] in s_BT_buf -> WMMA U = A^{-1} @ B_v!
    #pragma unroll
    for (int idx = tid; idx < BT * S; idx += 128) {
        const int t = idx >> 7;
        const int i = idx & 127;
        const float v_val = h_all[static_cast<size_t>(t0 + t) * C + 2 * qk + head * S + i];
        s_BT_buf[i * BT + t] = __float2half(s_beta[t] * v_val);
    }
    __syncthreads();
    {
        __half* dst_U = out_U + hc_idx * (BT * S);
        const int m_off = wm * 16;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int n_off = wn * 64 + nt * 16;
            float8 u_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            u_acc = gdn_wmma_step(&s_A16[m_off][0], BT, s_BT_buf + n_off * BT, BT, 0,  lane, u_acc);
            u_acc = gdn_wmma_step(&s_A16[m_off][0], BT, s_BT_buf + n_off * BT, BT, 16, lane, u_acc);
            const int c = n_off + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m_off + gdn_wmma_row(lane, r);
                dst_U[row * S + c] = __float2half(u_acc[r]);
            }
        }
    }
}

// Stage 2 of 2-Stage WY Chunkwise GDN (BT = 32, S = 128):
// Pure WMMA recurrent state sweep! Total LDS = 20 KB -> 3 workgroups/WGP!
// Grid: (h_v, 4), Block: (128 = 4 waves).
template<bool ContiguousHeads>
__global__ void gdn_wy_sweep_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_all, // [T_sub, C]
    const __half* __restrict__ in_W, // [h_v, n_chunks, 32, 128]
    const __half* __restrict__ in_U, // [h_v, n_chunks, 32, 128]
    const __half* __restrict__ in_M, // [h_v, n_chunks, 32, 32]
    const float*  __restrict__ in_G, // [h_v, n_chunks, 32]
    float* __restrict__ o_out,       // [T_sub, h_v * S]
    int n_chunks, int C, int h_k, int h_v) {
    constexpr int S  = 128;
    constexpr int BT = 32;
    const int head = blockIdx.x;
    const int col0 = blockIdx.y * 32;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wave >> 1;
    const int wn   = wave & 1;
    const int qh   = ContiguousHeads ? head / (h_v / h_k) : head % h_k;
    const int qk   = S * h_k;
    const float inv_sqrt_s = rsqrtf(float(S));

    __shared__ __half s_S16[32][S];   // 8 KB: S^T[32, 128]
    __shared__ union {
        __half wq[BT][S];             // 8 KB: W[32,128], then Q_scaled[32,128]
        __half kt[S][BT];             // 8 KB: K_decay^T[128,32]
    } u_buf;
    __shared__ __half s_D16[32][BT];  // 2 KB: Delta^T[32,32]
    __shared__ __half s_M16[BT][BT];  // 2 KB: M_intra[32,32]
    __shared__ float  s_G[BT];

    // Load FP32 S[128, 32] into registers ONCE
    float8 s_reg[4];
    const int s_col_local = wn * 16 + (lane & 15);
    float* s_col_ptr = state + (static_cast<size_t>(head) * S + (col0 + s_col_local)) * S;
    #pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = wm * 64 + ti * 16 + gdn_wmma_row(lane, r);
            s_reg[ti][r] = s_col_ptr[i];
        }
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * BT;
        const size_t hc_idx = static_cast<size_t>(head) * n_chunks + ch;

        // 1. Stage S -> s_S16[col][i], load G[32], load W[32,128] (128-bit coalesced!) and M_intra[32,32]
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int i = wm * 64 + ti * 16 + gdn_wmma_row(lane, r);
                s_S16[s_col_local][i] = __float2half(s_reg[ti][r]);
            }
        }
        if (tid < BT) s_G[tid] = in_G[hc_idx * BT + tid];
        const __half* src_W = in_W + hc_idx * (BT * S);
        #pragma unroll
        for (int v = tid; v < (BT * S) / 8; v += 128) {
            reinterpret_cast<uint4*>(&u_buf.wq[0][0])[v] = reinterpret_cast<const uint4*>(src_W)[v];
        }
        const __half* src_M = in_M + hc_idx * (BT * BT);
        if (tid < (BT * BT) / 8) {
            reinterpret_cast<uint4*>(&s_M16[0][0])[tid] = reinterpret_cast<const uint4*>(src_M)[tid];
        }
        __syncthreads();

        // 2. WMMA 1: WS = W @ S, Delta^T[col][row] = U[row][col0+col] - WS[row][col] -> s_D16
        float8 ws = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < S; ks += 16) {
            ws = gdn_wmma_step(&u_buf.wq[wm * 16][0], S, &s_S16[wn * 16][0], S, ks, lane, ws);
        }
        {
            const __half* src_U = in_U + hc_idx * (BT * S);
            const int c = wn * 16 + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = wm * 16 + gdn_wmma_row(lane, r);
                s_D16[c][row] = __float2half(__half2float(src_U[row * S + col0 + c]) - ws[r]);
            }
        }
        __syncthreads();

        // 3. Load Q_scaled[32,128] into u_buf.wq -> WMMA 2: O = Q_scaled @ S + M_intra @ Delta -> o_out!
        #pragma unroll
        for (int idx = tid; idx < BT * S; idx += 128) {
            const int t = idx >> 7;
            const int i = idx & 127;
            const float q_val = h_all[static_cast<size_t>(t0 + t) * C + qh * S + i];
            u_buf.wq[t][i] = __float2half(q_val * (inv_sqrt_s * __expf(s_G[t])));
        }
        __syncthreads();

        float8 o_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < S; ks += 16) {
            o_acc = gdn_wmma_step(&u_buf.wq[wm * 16][0], S, &s_S16[wn * 16][0], S, ks, lane, o_acc);
        }
        #pragma unroll
        for (int ks = 0; ks < BT; ks += 16) {
            o_acc = gdn_wmma_step(&s_M16[wm * 16][0], BT, &s_D16[wn * 16][0], BT, ks, lane, o_acc);
        }
        {
            const int c = wn * 16 + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = wm * 16 + gdn_wmma_row(lane, r);
                o_out[(static_cast<size_t>(t0 + row) * h_v + head) * S + (col0 + c)] = o_acc[r];
            }
        }
        __syncthreads();

        // 4. Load K_decay^T[128, 32] into u_buf.kt -> WMMA 3: S = exp(G[31]) * S + K_decay^T @ Delta!
        const float g_last = s_G[BT - 1];
        #pragma unroll
        for (int idx = tid; idx < BT * S; idx += 128) {
            const int t = idx >> 7;
            const int i = idx & 127;
            const float k_val = h_all[static_cast<size_t>(t0 + t) * C + qk + qh * S + i];
            u_buf.kt[i][t] = __float2half(k_val * __expf(g_last - s_G[t]));
        }
        __syncthreads();

        const float decay_chunk = __expf(g_last);
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) s_reg[ti][r] *= decay_chunk;
            const int i_base = wm * 64 + ti * 16;
            s_reg[ti] = gdn_wmma_step(&u_buf.kt[i_base][0], BT, &s_D16[wn * 16][0], BT, 0,  lane, s_reg[ti]);
            s_reg[ti] = gdn_wmma_step(&u_buf.kt[i_base][0], BT, &s_D16[wn * 16][0], BT, 16, lane, s_reg[ti]);
        }
        __syncthreads();
    }

    // Store updated FP32 S[128, 32] back to VRAM ONCE
    #pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = wm * 64 + ti * 16 + gdn_wmma_row(lane, r);
            s_col_ptr[i] = s_reg[ti][r];
        }
    }
}

// One wave owns 16 value columns. The RDNA4 accumulator already has
// the B operand layout for the next chunk, including the Delta tile.
__global__ void mix_wy_wave_kernel(float* __restrict__ state, const __half* __restrict__ w,
                                   const __half* __restrict__ u, const __half* __restrict__ m,
                                   const float* __restrict__ g, const __half* __restrict__ qk,
                                   float* __restrict__ out, int chunks, int heads) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int S = 128, BT = 32, tile = BT * S;
    const int head = blockIdx.x, lane = threadIdx.x;
    const int col = blockIdx.y * 16 + (lane & 15), half = (lane >> 4) * 8;
    float* st = state + (head * S + col) * S + half;
    float8 acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        __builtin_memcpy(&acc[i], st + 16 * i, sizeof(float8));

    for (int ch = 0; ch < chunks; ++ch) {
        const size_t hc = size_t(head) * chunks + ch;
        const auto* q = qk + hc * 2 * tile;
        const auto* kt = q + tile;
        auto load = [&](const __half* ptr, int stride, int k) {
            half8 v;
            __builtin_memcpy(&v, ptr + (lane & 15) * stride + k + half, sizeof(v));
            return v;
        };
        half8 delta[2];
        float8 y[2]{};
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float8 ws{};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const half8 b = __builtin_convertvector(acc[i], half8);
                auto a = load(w + hc * tile + r * 16 * S, S, 16 * i);
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, ws);
                a = load(q + r * 16 * S, S, 16 * i);
                y[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, y[r]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                delta[r][j] = _Float16(__half2float(u[hc * tile + (r * 16 + half + j) * S + col]) - ws[j]);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                auto a = load(m + hc * BT * BT + r * 16 * BT, BT, 16 * k);
                y[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, delta[k], y[r]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                out[((size_t(ch) * BT + r * 16 + half + j) * heads + head) * S + col] = y[r][j];
        }
        const float decay = __expf(g[hc * BT + BT - 1]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] *= decay;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                auto a = load(kt + i * 16 * BT, BT, 16 * k);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, delta[k], acc[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        __builtin_memcpy(st + 16 * i, &acc[i], sizeof(float8));
#else
    // The packed MIX1 launcher requires RDNA4.
    __builtin_trap();
#endif
}

__global__ void gdn_chunk_out_norm_sigmoid_kernel(
    float* __restrict__ o_inout,
    const float* __restrict__ z,
    const float* __restrict__ gamma,
    int T, int h_v, int S, float eps) {
    const int head = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const size_t off = (static_cast<size_t>(t) * h_v + head) * S;
    float* oh = o_inout + off;
    const float* zh = z + off;

    float v[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = oh[i * 32 + lane];
        acc = fmaf(v[i], v[i], acc);
    }
    const float inv = rsqrtf(wave32_sum(acc) / float(S) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 32 + lane;
        oh[idx] = (v[i] * inv * gamma[idx]) * sigmoid_f(zh[idx]);
    }
}

// ---- Batched QSA (RoPE + KV Append + Causal GQA FlashAttention) ----

__device__ __forceinline__ void rms_norm_neox_rope_row_batch(
    const float* in_row, const float* gamma, __half* out_fp16,
    int hd, int n_rot, int pos, RopeParams rope, float eps, int lane) {
    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        vals[i] = (c < hd) ? in_row[c] : 0.0f;
        sq = fmaf(vals[i], vals[i], sq);
    }
    const float inv = rsqrtf(wave32_sum(sq) / float(hd) + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) vals[i] = vals[i] * inv * gamma[c];
    }
    const int half = n_rot >> 1;
    if (lane < half) {
        float s, c;
        rope.sincos(pos, lane, n_rot, s, c);
        const float x0 = vals[0], x1 = vals[1];
        vals[0] = x0 * c - x1 * s;
        vals[1] = x0 * s + x1 * c;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) out_fp16[c] = __float2half(vals[i]);
    }
}

__global__ void qsa_k_norm_rope_append_batch_kernel(
    const float* __restrict__ k_raw, const float* __restrict__ v_raw, const float* __restrict__ k_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int T, int n_kv, int hd, int n_rot, int pos0, int max_seq, RopeParams rope, float eps) {
    const int kvh = blockIdx.x;
    const int t   = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const int pos = pos0 + t;
    const float* k_in = k_raw + (static_cast<size_t>(t) * n_kv + kvh) * hd;
    const float* v_in = v_raw + (static_cast<size_t>(t) * n_kv + kvh) * hd;
    __half* k_dst = k_cache + (static_cast<size_t>(kvh) * max_seq + pos) * hd;
    __half* v_dst = v_cache + (static_cast<size_t>(kvh) * max_seq + pos) * hd;
    rms_norm_neox_rope_row_batch(k_in, k_norm, k_dst, hd, n_rot, pos, rope, eps, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) v_dst[c] = __float2half(v_in[c]);
    }
}

__global__ void qsa_q_norm_rope_batch_kernel(
    const float* __restrict__ q_full, const float* __restrict__ q_norm, __half* __restrict__ q_out_fp16,
    int T, int n_head, int hd, int n_rot, int pos0, RopeParams rope, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const float* in_row = q_full + (static_cast<size_t>(t) * n_head + h) * (2 * hd);
    __half* out_row = q_out_fp16 + (static_cast<size_t>(t) * n_head + h) * hd;
    rms_norm_neox_rope_row_batch(in_row, q_norm, out_row, hd, n_rot, pos0 + t, rope, eps, lane);
}

// Causal GQA-Fused FlashAttention for Prefill: Grid (n_kv, T), Block (gqa * 32 = 384)
// 8-token KV-tiled LDS (8 KiB): 8x fewer __syncthreads() barriers and full cooperative 128-bit loads!
__global__ void qsa_prefill_attn_gated_kernel(
    const __half* __restrict__ q_fp16,
    const float* __restrict__ q_full,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq, float scale) {
    constexpr int kTileKV = 8;
    const int kvh  = blockIdx.x;
    const int tok  = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa  = n_head / n_kv;
    const int qh   = kvh * gqa + wave;
    const int seq_len = pos0 + tok + 1;

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(tok) * n_head + qh) * hd;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * hd;

    float q_reg[8], o_reg[8];
    const int vec_off = lane * 8;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __half2float(q_h[i]) * scale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x; // 0 .. 383

    // 8 KV vectors * 32 uint4s = 256 uint4s for K, 256 uint4s for V = 512 uint4s total.
    // 384 threads -> 2 iterations covers all 512 uint4s cleanly!
    for (int s0 = 0; s0 < seq_len; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, seq_len - s0);
        for (int idx = tid; idx < n_kv_tile * 64; idx += blockDim.x) {
            const int is_v = idx & 1;
            const int v_idx = idx >> 1;
            const int ti = v_idx >> 5;   // 0..7
            const int c  = v_idx & 31;   // 0..31 (uint4 index)
            if (is_v == 0) {
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(s0 + ti) * hd) + c);
            } else {
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(s0 + ti) * hd) + c);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);

            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float* gate_ptr = q_full + (static_cast<size_t>(tok) * n_head + qh) * (2 * hd) + hd + vec_off;
    float* out_ptr = out_f32 + (static_cast<size_t>(tok) * n_head + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_ptr[i] = (o_reg[i] * inv_l) * sigmoid_f(gate_ptr[i]);
}

// ---- Batched Router & Shared Gate ----

__global__ void router_top10_batch_kernel(const float* __restrict__ logits_all, int32_t* __restrict__ ids_all, float* __restrict__ w_all, int T, int n_expert, int k) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= T) return;

    const float* logits = logits_all + static_cast<size_t>(t) * n_expert;
    int32_t* ids = ids_all + static_cast<size_t>(t) * k;
    float* weights = w_all + static_cast<size_t>(t) * k;

    float vals[16];
    float mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = lane + i * 32;
        vals[i] = (idx < n_expert) ? logits[idx] : -1e30f;
        mx = fmaxf(mx, vals[i]);
    }
    mx = wave32_max(mx);

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = lane + i * 32;
        vals[i] = (idx < n_expert) ? expf(vals[i] - mx) : 0.0f;
        sum += vals[i];
    }
    const float inv_sum = 1.0f / wave32_sum(sum);
    #pragma unroll
    for (int i = 0; i < 16; ++i) vals[i] *= inv_sum;

    uint32_t picked = 0;
    float sel_w = 0.0f, sel_sum = 0.0f;
    for (int rank = 0; rank < k; ++rank) {
        float best = -1e30f;
        int best_e = 1 << 20;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (((picked >> i) & 1u) == 0 && vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(best, mask, 32);
            int oe   = __shfl_xor(best_e, mask, 32);
            if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
        }
        if ((best_e & 31) == lane) {
            picked |= (1u << (best_e >> 5));
            ids[rank] = best_e;
            sel_sum += best;
        }
        if (rank == lane) sel_w = best;
    }
    sel_sum = fmaxf(wave32_sum(sel_sum), 6.103515625e-5f);
    if (lane < k) weights[lane] = sel_w / sel_sum;
}

__global__ void shared_gate_scale_batch_kernel(const float* __restrict__ X, const float* __restrict__ wg, float* __restrict__ sh, int T, int H) {
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (t >= T) return;
    const float* xt = X + static_cast<size_t>(t) * H;
    float* sht = sh + static_cast<size_t>(t) * H;
    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) dot = fmaf(xt[i], wg[i], dot);
    dot = wave32_sum(dot);
    if (lane == 0) s_part[wave] = dot;
    __syncthreads();
    const float sc = sigmoid_f(wave32_sum((lane < 8) ? s_part[lane] : 0.0f));
    for (int i = tid; i < H; i += 256) sht[i] *= sc;
}

// ---- Grouped Batched MoE Experts (Reads each expert weight ONCE for all routed tokens in the group!) ----

template <TensorType TType>
__device__ __forceinline__ void tile_dot_q_fp16(
    const void* row_ptr,
    const __half* X_fp16,
    const int32_t* tok_ids,
    int m, int K, int lane, float acc[kTileT]) {
    if constexpr (TType == TensorType::Q4_K) {
        const int nb = K >> 8;
        const int blk_sub = lane >> 3;
        const int q16     = lane & 7;
        const int p       = q16 >> 1;
        const int h       = (q16 & 1) << 4;
        const int x0_rel  = (p << 6) + h;
        const int x1_rel  = x0_rel + 32;
        const auto* row = static_cast<const BlockQ4_K*>(row_ptr);
        for (int b = blk_sub; b < nb; b += 4) {
            const BlockQ4_K& blk = row[b];
            const float d = fp16_to_f32(blk.d);
            const float dmin = fp16_to_f32(blk.dmin);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
            get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
            const float d0 = d * float(sc0), mn0 = dmin * float(m0);
            const float d1 = d * float(sc1), mn1 = dmin * float(m1);
            const uint4 raw = reinterpret_cast<const uint4*>(blk.qs)[q16];
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            const int base_k = b << 8;

            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (ti >= m) break;
                const __half* xt = X_fp16 + static_cast<size_t>(tok_ids[ti]) * K;
                float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t q4 = words[w];
                    const float4 x0 = load_h4(xt, base_k + x0_rel + (w << 2));
                    const float4 x1 = load_h4(xt, base_k + x1_rel + (w << 2));
                    s0 = fmaf(float((q4 >>  0) & 0x0Fu), x0.x, s0);
                    s0 = fmaf(float((q4 >>  8) & 0x0Fu), x0.y, s0);
                    s0 = fmaf(float((q4 >> 16) & 0x0Fu), x0.z, s0);
                    s0 = fmaf(float((q4 >> 24) & 0x0Fu), x0.w, s0);
                    s1 = fmaf(float((q4 >>  4) & 0x0Fu), x1.x, s1);
                    s1 = fmaf(float((q4 >> 12) & 0x0Fu), x1.y, s1);
                    s1 = fmaf(float((q4 >> 20) & 0x0Fu), x1.z, s1);
                    s1 = fmaf(float((q4 >> 28) & 0x0Fu), x1.w, s1);
                    sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                    sx1 += (x1.x + x1.y) + (x1.z + x1.w);
                }
                acc[ti] = fmaf(d0, s0, fmaf(-mn0, sx0, acc[ti]));
                acc[ti] = fmaf(d1, s1, fmaf(-mn1, sx1, acc[ti]));
            }
        }
    } else if constexpr (TType == TensorType::IQ4_XS) {
        const int nb = K >> 8;
        const auto* row = static_cast<const BlockIQ4_XS*>(row_ptr);
        const int j = lane & 15;
        const bool hi = lane >= 16;
        for (int b = 0; b < nb; ++b) {
            const BlockIQ4_XS& blk = row[b];
            const float d = fp16_to_f32(blk.d);
            const uint32_t sh = uint32_t(blk.scales_h[0]) | (uint32_t(blk.scales_h[1]) << 8);
            const int base_k = b << 8;
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t sl = blk.scales_l[ib >> 1];
                const uint32_t ls = ((sl >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4);
                const float dl = d * (float(ls) - 32.0f);
                const uint8_t qb = blk.qs[ib * 16 + j];
                const uint32_t code = hi ? (qb >> 4) : (qb & 0x0Fu);
                const float w = dl * float(kIQ4NLValues[code]);
                #pragma unroll
                for (int ti = 0; ti < kTileT; ++ti) {
                    if (ti >= m) break;
                    const __half* xt = X_fp16 + static_cast<size_t>(tok_ids[ti]) * K;
                    acc[ti] = fmaf(w, __half2float(xt[base_k + ib * 32 + lane]), acc[ti]);
                }
            }
        }
    } else if constexpr (TType == TensorType::Q5_K) {
        const int nb = K >> 8;
        const auto* row = static_cast<const BlockQ5_K*>(row_ptr);
        for (int b = 0; b < nb; ++b) {
            const BlockQ5_K& blk = row[b];
            const float d = fp16_to_f32(blk.d);
            const float dmin = fp16_to_f32(blk.dmin);
            const int base_k = b << 8;
            const uint8_t qh_b = blk.qh[lane];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
                get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
                const uint8_t qb = blk.qs[p * 32 + lane];
                const float w0 = d * float(sc0) * float((qb & 0x0Fu) | (((qh_b >> (2 * p)) & 1u) << 4)) - dmin * float(m0);
                const float w1 = d * float(sc1) * float((qb >> 4)    | (((qh_b >> (2 * p + 1)) & 1u) << 4)) - dmin * float(m1);
                #pragma unroll
                for (int ti = 0; ti < kTileT; ++ti) {
                    if (ti >= m) break;
                    const __half* xt = X_fp16 + static_cast<size_t>(tok_ids[ti]) * K;
                    acc[ti] = fmaf(w0, __half2float(xt[base_k + p * 64 + lane]), acc[ti]);
                    acc[ti] = fmaf(w1, __half2float(xt[base_k + p * 64 + 32 + lane]), acc[ti]);
                }
            }
        }
    } else { // Q6_K correctness-first scalar path
        const int nb = K >> 8;
        const auto* row = static_cast<const uint8_t*>(row_ptr);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + size_t(b) * kQ6KBlockBytes;
            const int base_k = b << 8;
            for (int j = lane; j < kQ6KBlockElems; j += 32) {
                const float w = q6k_weight_at(blk, j);
                #pragma unroll
                for (int ti = 0; ti < kTileT; ++ti) {
                    if (ti >= m) break;
                    const __half* xt = X_fp16 + static_cast<size_t>(tok_ids[ti]) * K;
                    acc[ti] = fmaf(w, __half2float(xt[base_k + j]), acc[ti]);
                }
            }
        }
    }
}

template <TensorType TType>
__device__ __forceinline__ const void* moe_k_row_ptr(const void* base, size_t row, int nb) {
    constexpr size_t block_bytes = (TType == TensorType::Q4_K) ? sizeof(BlockQ4_K) :
                                   (TType == TensorType::Q5_K) ? sizeof(BlockQ5_K) :
                                   (TType == TensorType::IQ4_XS) ? sizeof(BlockIQ4_XS) : size_t(kQ6KBlockBytes);
    return static_cast<const uint8_t*>(base) + row * size_t(nb) * block_bytes;
}


// Correctness-first ordered MoE path.  These kernels intentionally use one
// routed pair per wave iteration instead of the eight-row tiles used by the
// performance path: the ordered path is opt-in, and the small fixed register
// footprint keeps every instantiation inside the native HSACO scratch-free
// allowlist.  Bit-exactness is required only between HIP and native executions
// of this same kernel, not against the default unordered pipeline.
template <TensorType T>
__device__ __forceinline__ float ordered_moe_weight_at(const void* row, int b, int j) {
    if constexpr (T == TensorType::Q4_K) {
        const auto& blk = static_cast<const BlockQ4_K*>(row)[b];
        const int sub = j >> 5;
        const int l = j & 31;
        const int p = sub >> 1;
        const bool hi = (sub & 1) != 0;
        uint8_t sc, mn;
        get_scale_min_k4(sub, blk.scales, sc, mn);
        const uint8_t q = blk.qs[p * 32 + l];
        const uint32_t code = hi ? (q >> 4) : (q & 0x0Fu);
        return fp16_to_f32(blk.d) * float(sc) * float(code) -
               fp16_to_f32(blk.dmin) * float(mn);
    } else if constexpr (T == TensorType::Q5_K) {
        const auto& blk = static_cast<const BlockQ5_K*>(row)[b];
        const int sub = j >> 5;
        const int l = j & 31;
        const int p = sub >> 1;
        const bool hi = (sub & 1) != 0;
        uint8_t sc, mn;
        get_scale_min_k4(sub, blk.scales, sc, mn);
        const uint8_t q = blk.qs[p * 32 + l];
        const uint32_t low = hi ? (q >> 4) : (q & 0x0Fu);
        const uint32_t high = uint32_t((blk.qh[l] >> sub) & 1u) << 4;
        return fp16_to_f32(blk.d) * float(sc) * float(low | high) -
               fp16_to_f32(blk.dmin) * float(mn);
    } else if constexpr (T == TensorType::IQ4_XS) {
        const auto& blk = static_cast<const BlockIQ4_XS*>(row)[b];
        const int sub = j >> 5;
        const int l = j & 31;
        const int qj = l & 15;
        const bool hi = l >= 16;
        const uint32_t sh = uint32_t(blk.scales_h[0]) | (uint32_t(blk.scales_h[1]) << 8);
        const uint32_t sl = blk.scales_l[sub >> 1];
        const uint32_t ls = ((sl >> (4 * (sub & 1))) & 0x0Fu) |
                            (((sh >> (2 * sub)) & 3u) << 4);
        const uint8_t q = blk.qs[sub * 16 + qj];
        const uint32_t code = hi ? (q >> 4) : (q & 0x0Fu);
        return fp16_to_f32(blk.d) * (float(ls) - 32.0f) * float(kIQ4NLValues[code]);
    } else if constexpr (T == TensorType::Q6_K) {
        return q6k_weight_at(static_cast<const uint8_t*>(row) + size_t(b) * kQ6KBlockBytes, j);
    } else if constexpr (T == TensorType::Q5_1) {
        const auto& blk = static_cast<const BlockQ5_1*>(row)[b];
        const int l = j & 31;
        const bool hi = l >= 16;
        const int qj = l & 15;
        const uint8_t q = blk.qs[qj];
        const uint32_t low = hi ? (q >> 4) : (q & 0x0Fu);
        const uint32_t qh = uint32_t(blk.qh[l >> 3]);
        const uint32_t high = ((qh >> (l & 7)) & 1u) << 4;
        return fp16_to_f32(blk.d) * float(low | high) + fp16_to_f32(blk.m);
    } else { // Q8_0
        const auto& blk = static_cast<const BlockQ8_0*>(row)[b];
        return fp16_to_f32(blk.d) * float(blk.qs[j & 31]);
    }
}

template <TensorType T, typename XLoader>
__device__ __forceinline__ float ordered_moe_dot(const void* row, XLoader lx, int K, int lane) {
    float acc = 0.0f;
    if constexpr (T == TensorType::Q4_K || T == TensorType::Q5_K ||
                  T == TensorType::IQ4_XS || T == TensorType::Q6_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const int base = b << 8;
            for (int j = lane; j < 256; j += 32)
                acc = fmaf(ordered_moe_weight_at<T>(row, b, j), lx(base + j), acc);
        }
    } else {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const int base = b << 5;
            acc = fmaf(ordered_moe_weight_at<T>(row, b, lane), lx(base + lane), acc);
        }
    }
    return wave32_sum(acc);
}

template <TensorType GateT, TensorType UpT>
__global__ void grouped_moe_stage1_ordered_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ pair_tok_idx,
    const __half* __restrict__ X_fp16,
    float* __restrict__ inter_buf,
    int n_active, int H, int FFN) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y;
    if (row >= FFN || g >= n_active) return;
    const int nb = H >> 8;
    const void* g_row = moe_k_row_ptr<GateT>(gate_ptrs[g], static_cast<size_t>(row), nb);
    const void* u_row = moe_k_row_ptr<UpT>(up_ptrs[g], static_cast<size_t>(row), nb);
    for (int p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
        const __half* x = X_fp16 + static_cast<size_t>(pair_tok_idx[p]) * H;
        const auto lx = [&](int k) { return __half2float(x[k]); };
        const float gv = ordered_moe_dot<GateT>(g_row, lx, H, lane);
        const float uv = ordered_moe_dot<UpT>(u_row, lx, H, lane);
        if (lane == 0)
            inter_buf[static_cast<size_t>(p) * FFN + row] = silu_f(gv) * uv;
    }
}

template <TensorType DownT>
__global__ void grouped_moe_stage2_ordered_kernel(
    const void* const* __restrict__ down_ptrs,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    const float* __restrict__ inter_buf,
    float* __restrict__ out_accum_f32,
    int n_active, int H, int FFN) {
    const int row = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= H) return;
    const int nb = (DownT == TensorType::Q5_1 || DownT == TensorType::Q8_0) ? (FFN >> 5) : (FFN >> 8);
    constexpr size_t block_bytes = (DownT == TensorType::Q5_1) ? sizeof(BlockQ5_1) :
                                   (DownT == TensorType::Q8_0) ? sizeof(BlockQ8_0) :
                                   (DownT == TensorType::Q4_K) ? sizeof(BlockQ4_K) :
                                   (DownT == TensorType::Q5_K) ? sizeof(BlockQ5_K) : size_t(kQ6KBlockBytes);
    const int lane0_token = pair_tok_idx[group_offsets[0]];
    float acc = 0.0f;
    bool have_acc = false;
    int current_token = 0;
    if (lane == 0 && group_offsets[0] < group_offsets[n_active]) {
        current_token = lane0_token;
        acc = out_accum_f32[static_cast<size_t>(current_token) * H + row];
        have_acc = true;
    }
    for (int g = 0; g < n_active; ++g) {
        const void* row_ptr = static_cast<const uint8_t*>(down_ptrs[g]) +
                              static_cast<size_t>(row) * nb * block_bytes;
        for (int p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
            const float* x = inter_buf + static_cast<size_t>(p) * FFN;
            const auto lx = [&](int k) { return x[k]; };
            const float v = ordered_moe_dot<DownT>(row_ptr, lx, FFN, lane);
            if (lane == 0) {
                const int token = pair_tok_idx[p];
                if (!have_acc) {
                    current_token = token;
                    acc = out_accum_f32[static_cast<size_t>(token) * H + row];
                    have_acc = true;
                } else if (token != current_token) {
                    out_accum_f32[static_cast<size_t>(current_token) * H + row] = acc;
                    current_token = token;
                    acc = out_accum_f32[static_cast<size_t>(token) * H + row];
                }
                acc = __fadd_rn(acc, __fmul_rn(pair_weights[p], v));
            }
        }
    }
    if (lane == 0 && have_acc)
        out_accum_f32[static_cast<size_t>(current_token) * H + row] = acc;
}

__device__ __forceinline__ void dequant_q4k_8(
    const BlockQ4_K& blk, int sub, int load_c, _Float16* dst) {
    const float d    = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    uint8_t sc, mn;
    get_scale_min_k4(sub, blk.scales, sc, mn);
    const float scale = d * float(sc);
    const float min_v = dmin * float(mn);
    const int p  = sub >> 1;
    const int hi = sub & 1;
    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + p * 32 + load_c);
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
    if (hi == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = (_Float16)fmaf(scale, float(qp[i] & 0x0Fu), -min_v);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = (_Float16)fmaf(scale, float(qp[i] >> 4), -min_v);
    }
}

__device__ __forceinline__ void dequant_q5k_8(
    const BlockQ5_K& blk, int sub, int load_c, _Float16* dst) {
    const float d    = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    uint8_t sc, mn;
    get_scale_min_k4(sub, blk.scales, sc, mn);
    const float scale = d * float(sc);
    const float min_v = dmin * float(mn);
    const int p  = sub >> 1;
    const int hi = sub & 1;
    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + p * 32 + load_c);
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
    const uint2 qh_raw = *reinterpret_cast<const uint2*>(blk.qh + load_c);
    const uint8_t* qhp = reinterpret_cast<const uint8_t*>(&qh_raw);
    if (hi == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = (qp[i] & 0x0Fu) | (((qhp[i] >> sub) & 1u) << 4);
            dst[i] = (_Float16)fmaf(scale, float(q), -min_v);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = (qp[i] >> 4) | (((qhp[i] >> sub) & 1u) << 4);
            dst[i] = (_Float16)fmaf(scale, float(q), -min_v);
        }
    }
}

__device__ __forceinline__ void dequant_iq4xs_8(
    const BlockIQ4_XS& blk, int sub, int load_c, _Float16* dst) {
    const float d = fp16_to_f32(blk.d);
    const uint32_t sh = uint32_t(blk.scales_h[0]) | (uint32_t(blk.scales_h[1]) << 8);
    const uint32_t sl = blk.scales_l[sub >> 1];
    const uint32_t ls = ((sl >> (4 * (sub & 1))) & 0x0Fu) | (((sh >> (2 * sub)) & 3u) << 4);
    const float dl = d * (float(ls) - 32.0f);
    const bool hi = load_c >= 16;
    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + sub * 16 + (hi ? (load_c - 16) : load_c));
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
    if (!hi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = (_Float16)(dl * float(kIQ4NLValues[qp[i] & 0x0Fu]));
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = (_Float16)(dl * float(kIQ4NLValues[qp[i] >> 4]));
    }
}


__device__ __forceinline__ void dequant_q6k_8(
    const void* __restrict__ w_ptr,
    size_t blk_idx, int sub, int load_c,
    _Float16* __restrict__ out) {
    const uint8_t* blk = static_cast<const uint8_t*>(w_ptr) + blk_idx * kQ6KBlockBytes;
    const uint16_t d_bits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    const float d = fp16_to_f32(d_bits);

    const int sc_idx = (sub << 1) | (load_c >> 4);
    const float scale = d * static_cast<float>(static_cast<int8_t>(blk[192 + sc_idx]));

    const int half = sub >> 2;          // 0 or 1
    const int q    = sub & 3;           // 0, 1, 2, 3
    const uint8_t* ql = blk + half * 64 + (q & 1) * 32 + load_c;
    const uint8_t* qh = blk + 128 + half * 32 + load_c;
    const int ql_shift = (q >> 1) << 2; // 0 or 4
    const int qh_shift = q << 1;        // 0, 2, 4, 6

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q4 = (ql[i] >> ql_shift) & 0x0F;
        const int q2 = (qh[i] >> qh_shift) & 0x03;
        const int q6 = (q4 | (q2 << 4)) - 32;
        out[i] = static_cast<_Float16>(scale * static_cast<float>(q6));
    }
}

template <TensorType T>
__device__ __forceinline__ void dequant_k_8(
    const void* base_ptr, size_t blk_idx, int sub, int load_c, _Float16* dst) {
    if constexpr (T == TensorType::Q4_K) {
        dequant_q4k_8(static_cast<const BlockQ4_K*>(base_ptr)[blk_idx], sub, load_c, dst);
    } else if constexpr (T == TensorType::IQ4_XS) {
        dequant_iq4xs_8(static_cast<const BlockIQ4_XS*>(base_ptr)[blk_idx], sub, load_c, dst);
    } else {
        dequant_q5k_8(static_cast<const BlockQ5_K*>(base_ptr)[blk_idx], sub, load_c, dst);
    }
}

// One wave computes all routed tokens for 16 output columns. Decode both
// nibbles of each packed byte before advancing to the next 64 K values.
__device__ __forceinline__ void fewrow_q4k_wmma(
    const void* gate, const void* up, const int32_t* tok, const __half* x,
    float* out, int m, int H, int FFN, int col0) {
    if (col0 >= FFN) return;
    const int lane = threadIdx.x & 31;
    const int col = col0 + (lane & 15);
    const int nb = H / 256;
    const size_t row = size_t(min(col, FFN - 1)) * nb;
    const __half* a = x + size_t(tok[min(lane & 15, m - 1)]) * H;
    float8 cg{}, cu{};
    for (int b = 0; b < nb; ++b) {
        const auto& g = static_cast<const BlockQ4_K*>(gate)[row + b];
        const auto& u = static_cast<const BlockQ4_K*>(up)[row + b];
        for (int p = 0; p < 4; ++p) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            // Each lane consumes only one half-fragment on RDNA4. Select
            // that half in the load address so no thread-private array
            // is needed to index through 16 bytes with a variable offset.
            const uint2* gq = reinterpret_cast<const uint2*>(g.qs + 32 * p) + (lane >> 4);
            const uint2* uq = reinterpret_cast<const uint2*>(u.qs + 32 * p) + (lane >> 4);
            const uint2 rg[2] = {gq[0], gq[2]};
            const uint2 ru[2] = {uq[0], uq[2]};
#else
            const uint4* gq = reinterpret_cast<const uint4*>(g.qs + 32 * p);
            const uint4* uq = reinterpret_cast<const uint4*>(u.qs + 32 * p);
            const uint4 rg[2] = {gq[0], gq[1]};
            const uint4 ru[2] = {uq[0], uq[1]};
#endif
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                uint8_t gs, gm, us, um;
                get_scale_min_k4(2*p + hi, g.scales, gs, gm);
                get_scale_min_k4(2*p + hi, u.scales, us, um);
                const float dg = fp16_to_f32(g.d) * gs, mg = fp16_to_f32(g.dmin) * gm;
                const float du = fp16_to_f32(u.d) * us, mu = fp16_to_f32(u.dmin) * um;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
#if defined(__gfx1201__) || defined(__gfx1200__)
                    using Fragment = half8;
                    constexpr int width = 8;
                    const int offset = (lane >> 4) * 8;
#else
                    using Fragment = half16;
                    constexpr int width = 16;
                    const int offset = 0;
#endif
                    Fragment bg, bu;
                    #pragma unroll
                    for (int j = 0; j < width; ++j) {
                        int qg = reinterpret_cast<const uint8_t*>(&rg[k])[j];
                        int qu = reinterpret_cast<const uint8_t*>(&ru[k])[j];
                        bg[j] = fmaf(dg, (qg >> (4*hi)) & 15, -mg);
                        bu[j] = fmaf(du, (qu >> (4*hi)) & 15, -mu);
                    }
                    [[maybe_unused]] const __half* ap = a + b*256 + p*64 + hi*32 + k*16 + offset;
#if defined(__gfx1201__) || defined(__gfx1200__)
                    const half8 av = *reinterpret_cast<const half8*>(ap);
                    cg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bg, cg);
                    cu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bu, cu);
#elif defined(__gfx1151__) || defined(__gfx1100__)
                    const half16 av = load_h16(ap);
                    cg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bg, cg);
                    cu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bu, cu);
#endif
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = gdn_wmma_row(lane, j);
        if (r < m && col < FFN) out[size_t(r)*FFN + col] = silu_f(cg[j]) * cu[j];
    }
}

// Native RDNA 4 (gfx1201) & RDNA 3.5 (gfx1151) 32x64x32 FP16 WMMA Grouped MoE Stage 1 (Fused Gate + Up + SiLU*Up)
template <TensorType GateT, TensorType UpT>
__global__ void grouped_moe_stage1_wmma_q4k_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const MoeWmmaTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_idx,
    const __half* __restrict__ X_fp16,
    float* __restrict__ inter_buf,
    int n_tasks, int H, int FFN) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_Bg[64][40];
    __shared__ _Float16 s_Bu[64][40];
    __shared__ int32_t  s_tok[64];

    const int task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    const MoeWmmaTask task = tasks[task_idx];
    const int g  = task.g;
    const int p0 = task.p0;
    const int m  = task.m; // 1..64

    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int wave_m = wave >> 2;   // 0..1 (32 rows each = 2x 16x16 tiles!)
    const int wave_n = wave & 3;    // 0..3 (16 cols each)
    const int n0     = blockIdx.x * 64;

    if constexpr (GateT == TensorType::Q4_K && UpT == TensorType::Q4_K) {
        if (m <= 16) {
            if (wave < 4) fewrow_q4k_wmma(gate_ptrs[g], up_ptrs[g], pair_tok_idx + p0, X_fp16,
                                          inter_buf + size_t(p0)*FFN, m, H, FFN, n0 + wave*16);
            return;
        }
    }
    if (tid < 64) {
        s_tok[tid] = (tid < m) ? pair_tok_idx[p0 + tid] : 0;
    }
    __syncthreads();

    const void* gate_w = gate_ptrs[g];
    const void* up_w   = up_ptrs[g];
    const int nb = H >> 8;

    float8 cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 cu1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int load_r = tid >> 2;        // 0..63
    const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24
    const int gn     = n0 + load_r;

    for (int k0 = 0; k0 < H; k0 += 32) {
        // 1. Load A tile: 128-bit uint4 load (8 halfs/thread -> 64x32 in 1 step!)
        if (load_r < m) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                X_fp16 + static_cast<size_t>(s_tok[load_r]) * H + k0 + load_c);
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = raw;
        } else {
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Dequant Gate & Up Q4_K blocks -> s_Bg, s_Bu
        if (gn < FFN) {
            const int b   = k0 >> 8;
            const int sub = (k0 >> 5) & 7;
            const size_t blk_idx = static_cast<size_t>(gn) * nb + b;
            dequant_k_8<GateT>(gate_w, blk_idx, sub, load_c, &s_Bg[load_r][load_c]);
            dequant_k_8<UpT>(up_w,     blk_idx, sub, load_c, &s_Bu[load_r][load_c]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_Bg[load_r][load_c + i] = (_Float16)0.0f;
                s_Bu[load_r][load_c + i] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 3. WMMA for both Gate and Up: 2 M-tiles x 2 matrices = 4 WMMAs per 16-K step (2x weight reuse!)
        [[maybe_unused]] const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn  = wave_n * 16 + (lane & 15);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
            const half8 bg = *reinterpret_cast<const half8*>(&s_Bg[wn][kh]);
            const half8 bu = *reinterpret_cast<const half8*>(&s_Bu[wn][kh]);
            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg, cg0);
            cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg, cg1);
            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu, cu0);
            cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu, cu1);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 bg = load_h16(&s_Bg[wn][ks]);
            const half16 bu = load_h16(&s_Bu[wn][ks]);
            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
            cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
            cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
#endif
        }
        __syncthreads();
    }

    const int col = n0 + wave_n * 16 + (lane & 15);
    if (col < FFN) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r0 = wave_m * 32 + ((lane >> 4) << 3) + i;
#else
            const int r0 = wave_m * 32 + i * 2 + (lane >> 4);
#endif
            const int r1 = r0 + 16;
            if (r0 < m) inter_buf[static_cast<size_t>(p0 + r0) * FFN + col] = silu_f(cg0[i]) * cu0[i];
            if (r1 < m) inter_buf[static_cast<size_t>(p0 + r1) * FFN + col] = silu_f(cg1[i]) * cu1[i];
        }
    }
}

__device__ __forceinline__ void moe_stage2_emit(
    float* __restrict__ out_accum_f32,
    float* __restrict__ slot_scratch,
    int n_tokens, int H, int tok, int router_slot, int col, float value) {
    if (slot_scratch) {
        if (tok >= 0 && tok < n_tokens && router_slot >= 0) {
            slot_scratch[(static_cast<size_t>(router_slot) * n_tokens + tok) * H + col] = value;
        }
    } else {
        atomicAdd(out_accum_f32 + static_cast<size_t>(tok) * H + col, value);
    }
}

// Native RDNA 4 (gfx1201) & RDNA 3.5 (gfx1151) 64x64x32 FP16 WMMA Grouped MoE Stage 2 (Down Q5_1 / Q8_0)
template <TensorType DownT>
__global__ void grouped_moe_stage2_wmma_kernel(
    const void* const* __restrict__ down_ptrs,
    const MoeWmmaTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    const float* __restrict__ inter_buf,
    float* __restrict__ out_accum_f32,
    const int32_t* __restrict__ pair_router_slot,
    float* __restrict__ slot_scratch,
    int n_tokens,
    int n_tasks, int H, int FFN) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[64][40];
    __shared__ int32_t  s_tok[64];
    __shared__ int32_t  s_slot[64];
    __shared__ float    s_wt[64];

    const int task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    const MoeWmmaTask task = tasks[task_idx];
    const int g  = task.g;
    const int p0 = task.p0;
    const int m  = task.m; // 1..64

    const int tid    = threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const int n0     = blockIdx.x * 64;

    if (tid < 64) {
        s_tok[tid]  = (tid < m) ? pair_tok_idx[p0 + tid] : 0;
        s_slot[tid] = (tid < m && pair_router_slot) ? pair_router_slot[p0 + tid] : -1;
        s_wt[tid]   = (tid < m) ? pair_weights[p0 + tid] : 0.0f;
    }
    __syncthreads();

    const void* down_w = down_ptrs[g];
    const int nb = FFN >> 5;

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int load_r = tid >> 2;       // 0..63
    const int load_c = (tid & 3) << 3; // 0, 8, 16, 24
    const int gn     = n0 + load_r;

    for (int k0 = 0; k0 < FFN; k0 += 32) {
        // 1. Load A tile: inter_buf[p0 + load_r, k0 + load_c .. +7] -> s_A (2x float4 = 8 floats/thread!)
        if (load_r < m) {
            const float* ip = inter_buf + static_cast<size_t>(p0 + load_r) * FFN + k0 + load_c;
            const float4 x0 = load_f4(ip, 0);
            const float4 x1 = load_f4(ip, 4);
            s_A[load_r][load_c + 0] = (_Float16)x0.x; s_A[load_r][load_c + 1] = (_Float16)x0.y;
            s_A[load_r][load_c + 2] = (_Float16)x0.z; s_A[load_r][load_c + 3] = (_Float16)x0.w;
            s_A[load_r][load_c + 4] = (_Float16)x1.x; s_A[load_r][load_c + 5] = (_Float16)x1.y;
            s_A[load_r][load_c + 6] = (_Float16)x1.z; s_A[load_r][load_c + 7] = (_Float16)x1.w;
        } else {
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Dequant Down block (Q5_1 or Q8_0) -> s_B
        if (gn < H) {
            const size_t blk_idx = static_cast<size_t>(gn) * nb + (k0 >> 5);
            if constexpr (DownT == TensorType::Q5_1) {
                const BlockQ5_1& blk = static_cast<const BlockQ5_1*>(down_w)[blk_idx];
                const float d  = fp16_to_f32(blk.d);
                const float mn = fp16_to_f32(blk.m);
                const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
                if (load_c < 16) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + load_c);
                    const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
                    const uint32_t hb = qh >> load_c;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t q = (qp[i] & 0x0Fu) | (((hb >> i) & 1u) << 4);
                        s_B[load_r][load_c + i] = (_Float16)fmaf(d, float(q), mn);
                    }
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + (load_c - 16));
                    const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
                    const uint32_t hb = qh >> load_c;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t q = (qp[i] >> 4) | (((hb >> i) & 1u) << 4);
                        s_B[load_r][load_c + i] = (_Float16)fmaf(d, float(q), mn);
                    }
                }
            } else { // Q8_0
                const BlockQ8_0& blk = static_cast<const BlockQ8_0*>(down_w)[blk_idx];
                const float d = fp16_to_f32(blk.d);
                const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + load_c);
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_B[load_r][load_c + i] = (_Float16)(d * float(qp[i]));
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_B[load_r][load_c + i] = (_Float16)0.0f;
        }
        __syncthreads();

        // 3. WMMA (2 M-tiles reusing b0!)
        [[maybe_unused]] const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn  = wave_n * 16 + (lane & 15);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_B[wn][kh]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c1);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 b0 = load_h16(&s_B[wn][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
#endif
        }
        __syncthreads();
    }

    const int col = n0 + wave_n * 16 + (lane & 15);
    if (col < H) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r0 = wave_m * 32 + ((lane >> 4) << 3) + i;
#else
            const int r0 = wave_m * 32 + i * 2 + (lane >> 4);
#endif
            const int r1 = r0 + 16;
            if (r0 < m) moe_stage2_emit(out_accum_f32, slot_scratch, n_tokens, H, s_tok[r0], s_slot[r0], col, s_wt[r0] * c0[i]);
            if (r1 < m) moe_stage2_emit(out_accum_f32, slot_scratch, n_tokens, H, s_tok[r1], s_slot[r1], col, s_wt[r1] * c1[i]);
        }
    }
}


template <TensorType DownT>
__global__ void __launch_bounds__(256, 2) grouped_moe_stage2_wmma_k_kernel(
    const void* const* __restrict__ down_ptrs,
    const MoeWmmaTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    const float* __restrict__ inter_buf,
    const int32_t* __restrict__ pair_router_slot,
    float* __restrict__ slot_scratch,
    int n_tokens,
    int n_tasks, int H, int FFN) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[64][40];
    __shared__ int32_t  s_tok[64];
    __shared__ int32_t  s_slot[64];
    __shared__ float    s_rw[64];

    const int task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    const MoeWmmaTask task = tasks[task_idx];
    const int g  = task.g;
    const int p0 = task.p0;
    const int m  = task.m; // 1..64

    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int wave_m = wave >> 2;   // 0..1 (各 32 行 = 2 x 16x16)
    const int wave_n = wave & 3;    // 0..3 (各 16 列)
    const int n0     = blockIdx.x * 64;

    if (tid < 64) {
        s_tok[tid]  = (tid < m) ? pair_tok_idx[p0 + tid] : 0;
        s_slot[tid] = (tid < m) ? pair_router_slot[p0 + tid] : -1;
        s_rw[tid]   = (tid < m) ? pair_weights[p0 + tid] : 0.0f;
    }
    __syncthreads();

    const void* down_w = down_ptrs[g];
    const int nb = FFN >> 8;

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int load_r = tid >> 2;       // 0..63
    const int load_c = (tid & 3) << 3; // 0, 8, 16, 24
    const int gn     = n0 + load_r;

    for (int k0 = 0; k0 < FFN; k0 += 32) {
        if (load_r < m) {
            const float* src = inter_buf + static_cast<size_t>(p0 + load_r) * FFN + k0 + load_c;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
            s_A[load_r][load_c + 0] = static_cast<_Float16>(f0.x);
            s_A[load_r][load_c + 1] = static_cast<_Float16>(f0.y);
            s_A[load_r][load_c + 2] = static_cast<_Float16>(f0.z);
            s_A[load_r][load_c + 3] = static_cast<_Float16>(f0.w);
            s_A[load_r][load_c + 4] = static_cast<_Float16>(f1.x);
            s_A[load_r][load_c + 5] = static_cast<_Float16>(f1.y);
            s_A[load_r][load_c + 6] = static_cast<_Float16>(f1.z);
            s_A[load_r][load_c + 7] = static_cast<_Float16>(f1.w);
        } else {
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (gn < H) {
            const int b   = k0 >> 8;
            const int sub = (k0 >> 5) & 7;
            const size_t blk_idx = static_cast<size_t>(gn) * nb + b;
            if constexpr (DownT == TensorType::Q6_K) {
                dequant_q6k_8(down_w, blk_idx, sub, load_c, &s_B[load_r][load_c]);
            } else {
                dequant_k_8<DownT>(down_w, blk_idx, sub, load_c, &s_B[load_r][load_c]);
            }
        } else {
            *reinterpret_cast<uint4*>(&s_B[load_r][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        [[maybe_unused]] const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn  = wave_n * 16 + (lane & 15);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
            const half8 b  = *reinterpret_cast<const half8*>(&s_B[wn][kh]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, c1);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 b  = load_h16(&s_B[wn][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, c1);
#endif
        }
        __syncthreads();
    }

    const int col = n0 + wave_n * 16 + (lane & 15);
    if (col < H) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r0 = wave_m * 32 + ((lane >> 4) << 3) + i;
#else
            const int r0 = wave_m * 32 + i * 2 + (lane >> 4);
#endif
            const int r1 = r0 + 16;
            if (r0 < m) {
                const int tok = s_tok[r0];
                const int rs = s_slot[r0];
                if (tok >= 0 && tok < n_tokens && rs >= 0) {
                    slot_scratch[(static_cast<size_t>(rs) * n_tokens + tok) * H + col] = s_rw[r0] * c0[i];
                }
            }
            if (r1 < m) {
                const int tok = s_tok[r1];
                const int rs = s_slot[r1];
                if (tok >= 0 && tok < n_tokens && rs >= 0) {
                    slot_scratch[(static_cast<size_t>(rs) * n_tokens + tok) * H + col] = s_rw[r1] * c1[i];
                }
            }
        }
    }
}


__global__ void test_dequant_q6k_8_kernel(
    const void* __restrict__ w_ptr, size_t blk_idx, _Float16* __restrict__ out) {
    const int tid = threadIdx.x;
    if (tid >= 32) return;
    const int sub = tid >> 2;
    const int load_c = (tid & 3) << 3;
    dequant_q6k_8(w_ptr, blk_idx, sub, load_c, out + tid * 8);
}

// Packed variant: two experts' <=32-row slices share one 64-row CTA.
// rows 0..31 = expert0's pairs (task.p0..+m0), rows 32..63 = expert1's (task.p1..+m1).
// Weight tiles doubled: s_Bg/s_Bu rows 0..63 = expert0 cols, rows 64..127 = expert1 cols.
template <TensorType GateT, TensorType UpT>
__global__ void grouped_moe_stage1_wmma_q4k_packed_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const MoeWmmaPairTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_idx,
    const __half* __restrict__ X_fp16,
    float* __restrict__ inter_buf,
    int n_tasks, int H, int FFN) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_Bg[128][40];
    __shared__ _Float16 s_Bu[128][40];
    __shared__ int32_t  s_tok[64];

    const int task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    const MoeWmmaPairTask task = tasks[task_idx];
    const int m0 = task.m0, m1 = task.m1;

    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int wave_m = wave >> 2;   // 0..1 (32 rows each = 2x 16x16 tiles!)
    const int wave_n = wave & 3;    // 0..3 (16 cols each)
    const int n0     = blockIdx.x * 64;

    if constexpr (GateT == TensorType::Q4_K && UpT == TensorType::Q4_K) {
        if (m0 <= 16 && m1 <= 16) {
            const int g = wave_m ? task.g1 : task.g0;
            const int p = wave_m ? task.p1 : task.p0;
            fewrow_q4k_wmma(gate_ptrs[g], up_ptrs[g], pair_tok_idx + p, X_fp16,
                            inter_buf + size_t(p)*FFN, wave_m ? m1 : m0, H, FFN, n0 + wave_n*16);
            return;
        }
    }
    if (tid < 32) {
        s_tok[tid] = (tid < m0) ? pair_tok_idx[task.p0 + tid] : 0;
    } else if (tid < 64) {
        const int r = tid - 32;
        s_tok[tid] = (r < m1) ? pair_tok_idx[task.p1 + r] : 0;
    }
    __syncthreads();

    const void* gate_w0 = gate_ptrs[task.g0];
    const void* up_w0   = up_ptrs[task.g0];
    const void* gate_w1 = gate_ptrs[task.g1];
    const void* up_w1   = up_ptrs[task.g1];
    const int nb = H >> 8;

    float8 cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 cu1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int load_r = tid >> 2;        // 0..63
    const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24
    const int gn     = n0 + load_r;
    const int row_mm = (load_r < 32) ? m0 : m1;

    for (int k0 = 0; k0 < H; k0 += 32) {
        // 1. Load A tile: 128-bit uint4 load (8 halfs/thread -> 64x32 in 1 step!)
        if (load_r < (row_mm + (load_r & ~31))) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                X_fp16 + static_cast<size_t>(s_tok[load_r]) * H + k0 + load_c);
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = raw;
        } else {
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Dequant Gate & Up Q4_K blocks for BOTH experts -> s_Bg, s_Bu (128 rows)
        if (gn < FFN) {
            const int b   = k0 >> 8;
            const int sub = (k0 >> 5) & 7;
            const size_t blk_idx = static_cast<size_t>(gn) * nb + b;
            dequant_k_8<GateT>(gate_w0, blk_idx, sub, load_c, &s_Bg[load_r][load_c]);
            dequant_k_8<UpT>(up_w0,     blk_idx, sub, load_c, &s_Bu[load_r][load_c]);
            dequant_k_8<GateT>(gate_w1, blk_idx, sub, load_c, &s_Bg[64 + load_r][load_c]);
            dequant_k_8<UpT>(up_w1,     blk_idx, sub, load_c, &s_Bu[64 + load_r][load_c]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_Bg[load_r][load_c + i]      = (_Float16)0.0f;
                s_Bu[load_r][load_c + i]      = (_Float16)0.0f;
                s_Bg[64 + load_r][load_c + i] = (_Float16)0.0f;
                s_Bu[64 + load_r][load_c + i] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 3. WMMA: wave_m=0 -> expert0 B rows [0..63], wave_m=1 -> expert1 B rows [64..127]
        [[maybe_unused]] const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn  = wave_m * 64 + wave_n * 16 + (lane & 15);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
            const half8 bg = *reinterpret_cast<const half8*>(&s_Bg[wn][kh]);
            const half8 bu = *reinterpret_cast<const half8*>(&s_Bu[wn][kh]);
            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg, cg0);
            cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg, cg1);
            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu, cu0);
            cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu, cu1);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 bg = load_h16(&s_Bg[wn][ks]);
            const half16 bu = load_h16(&s_Bu[wn][ks]);
            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
            cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
            cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
#endif
        }
        __syncthreads();
    }

    const int col = n0 + wave_n * 16 + (lane & 15);
    if (col < FFN) {
        const int mm = wave_m ? m1 : m0;
        const int pb = wave_m ? task.p1 : task.p0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int rr0 = ((lane >> 4) << 3) + i;
#else
            const int rr0 = i * 2 + (lane >> 4);
#endif
            const int rr1 = rr0 + 16;
            if (rr0 < mm) inter_buf[static_cast<size_t>(pb + rr0) * FFN + col] = silu_f(cg0[i]) * cu0[i];
            if (rr1 < mm) inter_buf[static_cast<size_t>(pb + rr1) * FFN + col] = silu_f(cg1[i]) * cu1[i];
        }
    }
}

// Packed Stage 2 (Down): same row split, single s_B[128].
template <TensorType DownT>
__global__ void grouped_moe_stage2_wmma_packed_kernel(
    const void* const* __restrict__ down_ptrs,
    const MoeWmmaPairTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    const float* __restrict__ inter_buf,
    float* __restrict__ out_accum_f32,
    const int32_t* __restrict__ pair_router_slot,
    float* __restrict__ slot_scratch,
    int n_tokens,
    int n_tasks, int H, int FFN) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[128][40];
    __shared__ int32_t  s_tok[64];
    __shared__ int32_t  s_slot[64];
    __shared__ float    s_wt[64];

    const int task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    const MoeWmmaPairTask task = tasks[task_idx];
    const int m0 = task.m0, m1 = task.m1;

    const int tid    = threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const int n0     = blockIdx.x * 64;

    if (tid < 32) {
        s_tok[tid]  = (tid < m0) ? pair_tok_idx[task.p0 + tid] : 0;
        s_slot[tid] = (tid < m0 && pair_router_slot) ? pair_router_slot[task.p0 + tid] : -1;
        s_wt[tid]   = (tid < m0) ? pair_weights[task.p0 + tid] : 0.0f;
    } else if (tid < 64) {
        const int r = tid - 32;
        s_tok[tid]  = (r < m1) ? pair_tok_idx[task.p1 + r] : 0;
        s_slot[tid] = (r < m1 && pair_router_slot) ? pair_router_slot[task.p1 + r] : -1;
        s_wt[tid]   = (r < m1) ? pair_weights[task.p1 + r] : 0.0f;
    }
    __syncthreads();

    const void* down_w0 = down_ptrs[task.g0];
    const void* down_w1 = down_ptrs[task.g1];
    const int nb = FFN >> 5;

    float8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int load_r = tid >> 2;       // 0..63
    const int load_c = (tid & 3) << 3; // 0, 8, 16, 24
    const int gn     = n0 + load_r;
    const int row_mm = (load_r < 32) ? m0 : m1;
    const int row_pp = (load_r < 32) ? task.p0 : task.p1;

    for (int k0 = 0; k0 < FFN; k0 += 32) {
        // 1. Load A tile from inter_buf (row -> pair index split at 32)
        if (load_r < (row_mm + (load_r & ~31))) {
            const float* ip = inter_buf + static_cast<size_t>(row_pp + (load_r & 31)) * FFN + k0 + load_c;
            const float4 x0 = load_f4(ip, 0);
            const float4 x1 = load_f4(ip, 4);
            s_A[load_r][load_c + 0] = (_Float16)x0.x; s_A[load_r][load_c + 1] = (_Float16)x0.y;
            s_A[load_r][load_c + 2] = (_Float16)x0.z; s_A[load_r][load_c + 3] = (_Float16)x0.w;
            s_A[load_r][load_c + 4] = (_Float16)x1.x; s_A[load_r][load_c + 5] = (_Float16)x1.y;
            s_A[load_r][load_c + 6] = (_Float16)x1.z; s_A[load_r][load_c + 7] = (_Float16)x1.w;
        } else {
            *reinterpret_cast<uint4*>(&s_A[load_r][load_c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Dequant Down block for BOTH experts -> s_B rows 0..63 (e0) and 64..127 (e1)
        if (gn < H) {
            const size_t blk_idx = static_cast<size_t>(gn) * nb + (k0 >> 5);
            if constexpr (DownT == TensorType::Q5_1) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const BlockQ5_1& blk = static_cast<const BlockQ5_1*>(e ? down_w1 : down_w0)[blk_idx];
                    const float d  = fp16_to_f32(blk.d);
                    const float mn = fp16_to_f32(blk.m);
                    const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
                    if (load_c < 16) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + load_c);
                        const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
                        const uint32_t hb = qh >> load_c;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t q = (qp[i] & 0x0Fu) | (((hb >> i) & 1u) << 4);
                            s_B[e * 64 + load_r][load_c + i] = (_Float16)fmaf(d, float(q), mn);
                        }
                    } else {
                        const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + (load_c - 16));
                        const uint8_t* qp = reinterpret_cast<const uint8_t*>(&raw);
                        const uint32_t hb = qh >> load_c;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t q = (qp[i] >> 4) | (((hb >> i) & 1u) << 4);
                            s_B[e * 64 + load_r][load_c + i] = (_Float16)fmaf(d, float(q), mn);
                        }
                    }
                }
            } else { // Q8_0
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const BlockQ8_0& blk = static_cast<const BlockQ8_0*>(e ? down_w1 : down_w0)[blk_idx];
                    const float d = fp16_to_f32(blk.d);
                    const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + load_c);
                    const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s_B[e * 64 + load_r][load_c + i] = (_Float16)(d * float(qp[i]));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_B[load_r][load_c + i]      = (_Float16)0.0f;
                s_B[64 + load_r][load_c + i] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        // 3. WMMA (2 M-tiles; wave_m selects expert half of s_B)
        [[maybe_unused]] const int wm0 = wave_m * 32 + (lane & 15);
        [[maybe_unused]] const int wm1 = wm0 + 16;
        [[maybe_unused]] const int wn  = wave_m * 64 + wave_n * 16 + (lane & 15);
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_A[wm0][kh]);
            const half8 a1 = *reinterpret_cast<const half8*>(&s_A[wm1][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_B[wn][kh]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c1);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_A[wm0][ks]);
            const half16 a1 = load_h16(&s_A[wm1][ks]);
            const half16 b0 = load_h16(&s_B[wn][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c1);
#endif
        }
        __syncthreads();
    }

    const int col = n0 + wave_n * 16 + (lane & 15);
    if (col < H) {
        const int mm = wave_m ? m1 : m0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int rr0 = ((lane >> 4) << 3) + i;
#else
            const int rr0 = i * 2 + (lane >> 4);
#endif
            const int rr1 = rr0 + 16;
            const int r0 = wave_m * 32 + rr0;
            const int r1 = wave_m * 32 + rr1;
            if (rr0 < mm) moe_stage2_emit(out_accum_f32, slot_scratch, n_tokens, H, s_tok[r0], s_slot[r0], col, s_wt[r0] * c0[i]);
            if (rr1 < mm) moe_stage2_emit(out_accum_f32, slot_scratch, n_tokens, H, s_tok[r1], s_slot[r1], col, s_wt[r1] * c1[i]);
        }
    }
}

// Fixed accumulator counts keep the routed token tile in VGPRs. Gate and up
// use the same activation values and the same activation sums for the minima.
template <int Rows>
__device__ __forceinline__ void fewrow_q4k_dot(
    const BlockQ4_K* gate, const BlockQ4_K* up, const int32_t* tok, const __half* x,
    float* out, int m, int H, int FFN, int col) {
    const int lane = threadIdx.x & 31;
    const int part = (lane & 7) >> 1;
    const int k = part * 64 + (lane & 1) * 16;
    float ag[Rows]{}, au[Rows]{};
    const __half* a[Rows];
    #pragma unroll
    for (int t = 0; t < Rows; ++t) a[t] = x + size_t(tok[min(t, m - 1)]) * H + k;
    for (int b = lane >> 3; b < H / 256; b += 4) {
        const auto& g = gate[b];
        const auto& u = up[b];
        const uint4 gq = reinterpret_cast<const uint4*>(g.qs)[lane & 7];
        const uint4 uq = reinterpret_cast<const uint4*>(u.qs)[lane & 7];
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            uint8_t gs, gm, us, um;
            get_scale_min_k4(2 * part + hi, g.scales, gs, gm);
            get_scale_min_k4(2 * part + hi, u.scales, us, um);
            const float dg = fp16_to_f32(g.d) * gs, mg = fp16_to_f32(g.dmin) * gm;
            const float du = fp16_to_f32(u.d) * us, mu = fp16_to_f32(u.dmin) * um;
            #pragma unroll
            for (int t = 0; t < Rows; ++t) {
                float sg = 0, su = 0, sx = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float4 av = load_h4(a[t], b * 256 + hi * 32 + w * 4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = 4 * w + j;
                        const float v = reinterpret_cast<const float*>(&av)[j];
                        sg = fmaf((reinterpret_cast<const uint8_t*>(&gq)[idx] >> (hi * 4)) & 15, v, sg);
                        su = fmaf((reinterpret_cast<const uint8_t*>(&uq)[idx] >> (hi * 4)) & 15, v, su);
                    }
                    sx += (av.x + av.y) + (av.z + av.w);
                }
                ag[t] = fmaf(dg, sg, fmaf(-mg, sx, ag[t]));
                au[t] = fmaf(du, su, fmaf(-mu, sx, au[t]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        if (t >= m) break;
        const float g = wave32_sum(ag[t]), u = wave32_sum(au[t]);
        if (lane == 0) out[size_t(t) * FFN + col] = silu_f(g) * u;
    }
}

template <TensorType GateT, TensorType UpT>
__global__ __launch_bounds__(kWaves * 32) void grouped_moe_stage1_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ pair_tok_idx,
    const __half* __restrict__ X_fp16,
    float* __restrict__ inter_buf,
    int n_active, int H, int FFN, int max_m_exclusive) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.y;
    if constexpr (GateT == TensorType::Q4_K && UpT == TensorType::Q4_K) {
        const int start = group_offsets[g];
        const int count = group_offsets[g+1] - start;
        if (count >= 3 && count <= 7 && count < max_m_exclusive) {
            if (row >= FFN) return;
            const int nb = H / 256;
            const size_t offset = size_t(row) * nb;
            const auto* gate = static_cast<const BlockQ4_K*>(gate_ptrs[g]) + offset;
            const auto* up = static_cast<const BlockQ4_K*>(up_ptrs[g]) + offset;
            if (count <= 4) {
                fewrow_q4k_dot<4>(gate, up, pair_tok_idx + start, X_fp16,
                                  inter_buf + size_t(start) * FFN, count, H, FFN, row);
            } else if (count <= 6) {
                fewrow_q4k_dot<6>(gate, up, pair_tok_idx + start, X_fp16,
                                  inter_buf + size_t(start) * FFN, count, H, FFN, row);
            } else {
                fewrow_q4k_dot<7>(gate, up, pair_tok_idx + start, X_fp16,
                                  inter_buf + size_t(start) * FFN, count, H, FFN, row);
            }
            return;
        }
    }
    if (row >= FFN || g >= n_active) return;

    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    if (end - beg >= max_m_exclusive) return;
    const int nb  = H >> 8;
    const void* g_row = moe_k_row_ptr<GateT>(gate_ptrs[g], static_cast<size_t>(row), nb);
    const void* u_row = moe_k_row_ptr<UpT>(up_ptrs[g], static_cast<size_t>(row), nb);

    for (int p0 = beg; p0 < end; p0 += kTileT) {
        const int m = min(kTileT, end - p0);
        float ag[kTileT] = {0, 0, 0, 0, 0, 0, 0, 0};
        float au[kTileT] = {0, 0, 0, 0, 0, 0, 0, 0};
        tile_dot_q_fp16<GateT>(g_row, X_fp16, pair_tok_idx + p0, m, H, lane, ag);
        tile_dot_q_fp16<UpT>(u_row,   X_fp16, pair_tok_idx + p0, m, H, lane, au);
        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            if (ti >= m) break;
            float gv = wave32_sum(ag[ti]);
            float uv = wave32_sum(au[ti]);
            if (lane == 0) {
                inter_buf[static_cast<size_t>(p0 + ti) * FFN + row] = silu_f(gv) * uv;
            }
        }
    }
}

template <TensorType DownT>
__global__ void grouped_moe_stage2_kernel(
    const void* const* __restrict__ down_ptrs,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    const float* __restrict__ inter_buf,
    float* __restrict__ out_accum_f32,
    const int32_t* __restrict__ pair_router_slot,
    float* __restrict__ slot_scratch,
    int n_tokens,
    int n_active, int H, int FFN, int max_m_exclusive) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.y;
    if (row >= H || g >= n_active) return;

    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    if (end - beg >= max_m_exclusive) return;

    for (int p0 = beg; p0 < end; p0 += kTileT) {
        const int m = min(kTileT, end - p0);
        float acc[kTileT] = {0, 0, 0, 0, 0, 0, 0, 0};

        if constexpr (DownT == TensorType::Q5_1) {
            const int nb = FFN >> 5;
            const auto* rptr = static_cast<const BlockQ5_1*>(down_ptrs[g]) + static_cast<size_t>(row) * nb;
            const int sub = lane >> 2, q4 = lane & 3, off = q4 << 2;
            for (int b = sub; b < nb; b += 8) {
                const BlockQ5_1& blk = rptr[b];
                const float d = fp16_to_f32(blk.d), mn = fp16_to_f32(blk.m);
                const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
                const uint32_t qs4 = reinterpret_cast<const uint32_t*>(blk.qs)[q4];
                const uint32_t h0 = qh >> off, h1 = qh >> (16 + off);
                const float w0 = fmaf(d, float(((qs4 >>  0) & 0x0Fu) | (((h0 >> 0) & 1u) << 4)), mn);
                const float w1 = fmaf(d, float(((qs4 >>  8) & 0x0Fu) | (((h0 >> 1) & 1u) << 4)), mn);
                const float w2 = fmaf(d, float(((qs4 >> 16) & 0x0Fu) | (((h0 >> 2) & 1u) << 4)), mn);
                const float w3 = fmaf(d, float(((qs4 >> 24) & 0x0Fu) | (((h0 >> 3) & 1u) << 4)), mn);
                const float w4 = fmaf(d, float(((qs4 >>  4) & 0x0Fu) | (((h1 >> 0) & 1u) << 4)), mn);
                const float w5 = fmaf(d, float(((qs4 >> 12) & 0x0Fu) | (((h1 >> 1) & 1u) << 4)), mn);
                const float w6 = fmaf(d, float(((qs4 >> 20) & 0x0Fu) | (((h1 >> 2) & 1u) << 4)), mn);
                const float w7 = fmaf(d, float(((qs4 >> 28) & 0x0Fu) | (((h1 >> 3) & 1u) << 4)), mn);
                const int base_k = b << 5;
                #pragma unroll
                for (int ti = 0; ti < kTileT; ++ti) {
                    if (ti >= m) break;
                    const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN;
                    const float4 x0 = load_f4(inp, base_k + off);
                    const float4 x1 = load_f4(inp, base_k + 16 + off);
                    float s = acc[ti];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s); s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s); s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[ti] = s;
                }
            }
        } else if constexpr (DownT == TensorType::Q8_0) {
            const int nb = FFN >> 5;
            const auto* rptr = static_cast<const BlockQ8_0*>(down_ptrs[g]) + static_cast<size_t>(row) * nb;
            const int sub = lane >> 2, q8 = (lane & 3) << 3;
            for (int b = sub; b < nb; b += 8) {
                const BlockQ8_0& blk = rptr[b];
                const float d = fp16_to_f32(blk.d);
                const int8_t* qp = blk.qs + q8;
                const float w0 = d * float(qp[0]), w1 = d * float(qp[1]), w2 = d * float(qp[2]), w3 = d * float(qp[3]);
                const float w4 = d * float(qp[4]), w5 = d * float(qp[5]), w6 = d * float(qp[6]), w7 = d * float(qp[7]);
                const int k_off = (b << 5) + q8;
                #pragma unroll
                for (int ti = 0; ti < kTileT; ++ti) {
                    if (ti >= m) break;
                    const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN + k_off;
                    const float4 x0 = load_f4(inp, 0), x1 = load_f4(inp, 4);
                    float s = acc[ti];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s); s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s); s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[ti] = s;
                }
            }
        } else if constexpr (DownT == TensorType::Q6_K) {
            const int nb = FFN >> 8;
            const auto* rptr = static_cast<const uint8_t*>(down_ptrs[g]) + static_cast<size_t>(row) * nb * kQ6KBlockBytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = rptr + size_t(b) * kQ6KBlockBytes;
                const int base_k = b << 8;
                for (int j = lane; j < kQ6KBlockElems; j += 32) {
                    const float w = q6k_weight_at(blk, j);
                    #pragma unroll
                    for (int ti = 0; ti < kTileT; ++ti) {
                        if (ti >= m) break;
                        const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN;
                        acc[ti] = fmaf(w, inp[base_k + j], acc[ti]);
                    }
                }
            }
        } else if constexpr (DownT == TensorType::Q4_K) {
            const int nb = FFN >> 8;
            const auto* rptr = static_cast<const BlockQ4_K*>(down_ptrs[g]) + static_cast<size_t>(row) * nb;
            for (int b = 0; b < nb; ++b) {
                const BlockQ4_K& blk = rptr[b];
                const float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
                const int base_k = b << 8;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * p, blk.scales, sc0, m0);
                    get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
                    const uint8_t qb = blk.qs[p * 32 + lane];
                    const float w0 = d * float(sc0) * float(qb & 0x0F) - dmin * float(m0);
                    const float w1 = d * float(sc1) * float(qb >> 4)   - dmin * float(m1);
                    #pragma unroll
                    for (int ti = 0; ti < kTileT; ++ti) {
                        if (ti >= m) break;
                        const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN;
                        acc[ti] = fmaf(w0, inp[base_k + p * 64 + lane], acc[ti]);
                        acc[ti] = fmaf(w1, inp[base_k + p * 64 + 32 + lane], acc[ti]);
                    }
                }
            }
        } else { // Q5_K
            const int nb = FFN >> 8;
            const auto* rptr = static_cast<const BlockQ5_K*>(down_ptrs[g]) + static_cast<size_t>(row) * nb;
            for (int b = 0; b < nb; ++b) {
                const BlockQ5_K& blk = rptr[b];
                const float d = fp16_to_f32(blk.d), dmin = fp16_to_f32(blk.dmin);
                const int base_k = b << 8;
                const uint8_t qh_b = blk.qh[lane];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * p, blk.scales, sc0, m0);
                    get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
                    const uint8_t qb = blk.qs[p * 32 + lane];
                    const float w0 = d * float(sc0) * float((qb & 0x0Fu) | (((qh_b >> (2 * p)) & 1u) << 4)) - dmin * float(m0);
                    const float w1 = d * float(sc1) * float((qb >> 4)    | (((qh_b >> (2 * p + 1)) & 1u) << 4)) - dmin * float(m1);
                    #pragma unroll
                    for (int ti = 0; ti < kTileT; ++ti) {
                        if (ti >= m) break;
                        const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN;
                        acc[ti] = fmaf(w0, inp[base_k + p * 64 + lane], acc[ti]);
                        acc[ti] = fmaf(w1, inp[base_k + p * 64 + 32 + lane], acc[ti]);
                    }
                }
            }
        }

        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            if (ti >= m) break;
            float v = wave32_sum(acc[ti]);
            if (lane == 0) {
                const int tok = pair_tok_idx[p0 + ti];
                const int rs = pair_router_slot ? pair_router_slot[p0 + ti] : -1;
                const float rw = pair_weights[p0 + ti];
                moe_stage2_emit(out_accum_f32, slot_scratch, n_tokens, H, tok, rs, row, rw * v);
            }
        }
    }
}

__global__ void grouped_moe_slot_reduce_kernel(
    const float* __restrict__ slot_scratch,
    float* __restrict__ out_accum_f32,
    int n_tokens, int H, int top_k) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (col >= H || tok >= n_tokens) return;
    const size_t slot_stride = static_cast<size_t>(n_tokens) * H;
    size_t idx = static_cast<size_t>(tok) * H + col;
    float acc = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        acc += slot_scratch[idx];
        idx += slot_stride;
    }
    out_accum_f32[static_cast<size_t>(tok) * H + col] = acc;
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void f32_to_fp16_batch_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void f32_to_q8_32_batch_kernel(const float* __restrict__ src, int8_t* __restrict__ dst_q, __half* __restrict__ dst_sc, int n) {
    const int blk  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int idx  = (blk << 5) + lane;
    const float v  = (idx < n) ? src[idx] : 0.0f;
    const float amax = wave32_max(fabsf(v));
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (idx < n) {
        dst_q[idx] = static_cast<int8_t>(__float2int_rn(v * inv_sc));
    }
    if (lane == 0 && (blk << 5) < n) {
        dst_sc[blk] = __float2half(amax * (1.0f / 127.0f));
    }
}

__global__ void q8_32_add_to_fp32_kernel(float* __restrict__ dst, const int8_t* __restrict__ src_q, const __half* __restrict__ src_sc, int n) {
    const int i8 = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (i8 + 8 <= n) {
        const float sc = __half2float(src_sc[i8 >> 5]);
        const uint2 raw = *reinterpret_cast<const uint2*>(src_q + i8);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        float4 d0 = *reinterpret_cast<const float4*>(dst + i8);
        float4 d1 = *reinterpret_cast<const float4*>(dst + i8 + 4);
        d0.x = fmaf(float(q[0]), sc, d0.x); d0.y = fmaf(float(q[1]), sc, d0.y);
        d0.z = fmaf(float(q[2]), sc, d0.z); d0.w = fmaf(float(q[3]), sc, d0.w);
        d1.x = fmaf(float(q[4]), sc, d1.x); d1.y = fmaf(float(q[5]), sc, d1.y);
        d1.z = fmaf(float(q[6]), sc, d1.z); d1.w = fmaf(float(q[7]), sc, d1.w);
        *reinterpret_cast<float4*>(dst + i8)     = d0;
        *reinterpret_cast<float4*>(dst + i8 + 4) = d1;
    } else if (i8 < n) {
        const float sc = __half2float(src_sc[i8 >> 5]);
        for (int i = i8; i < n; ++i) dst[i] = fmaf(float(src_q[i]), sc, dst[i]);
    }
}

} // namespace


void launch_test_dequant_q6k_8(
    const void* w_ptr, size_t blk_idx, __half* out, hipStream_t stream) {
    hipLaunchKernelGGL(test_dequant_q6k_8_kernel, dim3(1), dim3(32), 0, stream,
                       w_ptr, blk_idx, reinterpret_cast<_Float16*>(out));
}

void launch_test_grouped_moe_stage2_wmma_k(
    TensorType down_type,
    const void* const* down_ptrs,
    const MoeWmmaTask* tasks,
    const int32_t* pair_tok_idx,
    const float* pair_weights,
    const float* inter_buf,
    const int32_t* pair_router_slot,
    float* slot_scratch,
    float* out_accum_f32,
    int n_tasks, int H, int FFN, int n_tokens, int top_k, hipStream_t stream) {
    dim3 grid((H + 63) / 64, n_tasks);
    dim3 block(256);
    if (down_type == TensorType::Q5_K) {
        hipLaunchKernelGGL((grouped_moe_stage2_wmma_k_kernel<TensorType::Q5_K>), grid, block, 0, stream,
                           down_ptrs, tasks, pair_tok_idx, pair_weights, inter_buf,
                           pair_router_slot, slot_scratch, n_tokens, n_tasks, H, FFN);
    } else if (down_type == TensorType::Q6_K) {
        hipLaunchKernelGGL((grouped_moe_stage2_wmma_k_kernel<TensorType::Q6_K>), grid, block, 0, stream,
                           down_ptrs, tasks, pair_tok_idx, pair_weights, inter_buf,
                           pair_router_slot, slot_scratch, n_tokens, n_tasks, H, FFN);
    }
    hipLaunchKernelGGL(grouped_moe_slot_reduce_kernel, dim3((H + 255) / 256, n_tokens), dim3(256), 0, stream,
                       slot_scratch, out_accum_f32, n_tokens, H, top_k);
}

void launch_test_grouped_moe_stage2_scalar(
    TensorType down_type,
    const void* const* down_ptrs,
    const int32_t* group_offsets,
    const int32_t* pair_tok_idx,
    const float* pair_weights,
    const float* inter_buf,
    float* out_accum_f32,
    int n_active, int H, int FFN, hipStream_t stream) {
    dim3 grid((H + kWaves - 1) / kWaves, n_active);
    dim3 block(kWaves * 32);
    if (down_type == TensorType::Q5_K) {
        hipLaunchKernelGGL((grouped_moe_stage2_kernel<TensorType::Q5_K>), grid, block, 0, stream,
                           down_ptrs, group_offsets, pair_tok_idx, pair_weights, inter_buf,
                           out_accum_f32, nullptr, nullptr, 0, n_active, H, FFN, 1000000);
    } else if (down_type == TensorType::Q6_K) {
        hipLaunchKernelGGL((grouped_moe_stage2_kernel<TensorType::Q6_K>), grid, block, 0, stream,
                           down_ptrs, group_offsets, pair_tok_idx, pair_weights, inter_buf,
                           out_accum_f32, nullptr, nullptr, 0, n_active, H, FFN, 1000000);
    }
}

__global__ void gemm_uka_q8_tile8_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int T, int N, int K) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0   = blockIdx.y * kTileT;
    if (row >= N || t0 >= T) return;

    const int nt = min(kTileT, T - t0);
    const int nb = K >> 5;
    const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
    const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;

    float acc[kTileT] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const uint4 raw = *reinterpret_cast<const uint4*>(w_qs_row + base_k);
        const float d   = fp16_to_f32(w_sc_row[b]);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);

        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            if (ti < nt) {
                const float* xt = X + static_cast<size_t>(t0 + ti) * K + base_k;
                const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
                float s = 0.0f;
                s = fmaf(float(q[ 0]), x0.x, s); s = fmaf(float(q[ 1]), x0.y, s);
                s = fmaf(float(q[ 2]), x0.z, s); s = fmaf(float(q[ 3]), x0.w, s);
                s = fmaf(float(q[ 4]), x1.x, s); s = fmaf(float(q[ 5]), x1.y, s);
                s = fmaf(float(q[ 6]), x1.z, s); s = fmaf(float(q[ 7]), x1.w, s);
                s = fmaf(float(q[ 8]), x2.x, s); s = fmaf(float(q[ 9]), x2.y, s);
                s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
                s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s);
                s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
                acc[ti] = fmaf(d, s, acc[ti]);
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < kTileT; ++ti) {
        if (ti < nt) {
            float v = wave32_sum(acc[ti]);
            if (lane == 0) Y[static_cast<size_t>(t0 + ti) * N + row] = v;
        }
    }
}

// Exact T-specialized (T=4,5,6) 8-wave/block UKA_Q8 GEMM (zero branch, 512B contiguous wave load, inspired by shelf lm_head_int8!)
template <int kT>
__global__ void gemm_uka_q8_exact_t_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;

    const int nb = K >> 5;
    const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
    const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;

    float acc[kT];
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) acc[ti] = 0.0f;

    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const uint4 raw = *reinterpret_cast<const uint4*>(w_qs_row + base_k);
        const float d   = fp16_to_f32(w_sc_row[b]);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);

        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            const float* xt = X + static_cast<size_t>(ti) * K + base_k;
            const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
            float s = 0.0f;
            s = fmaf(float(q[0]), x0.x, s); s = fmaf(float(q[1]), x0.y, s); s = fmaf(float(q[2]), x0.z, s); s = fmaf(float(q[3]), x0.w, s);
            s = fmaf(float(q[4]), x1.x, s); s = fmaf(float(q[5]), x1.y, s); s = fmaf(float(q[6]), x1.z, s); s = fmaf(float(q[7]), x1.w, s);
            s = fmaf(float(q[8]), x2.x, s); s = fmaf(float(q[9]), x2.y, s); s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
            s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s); s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
            acc[ti] = fmaf(d, s, acc[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) {
        float v = wave32_sum(acc[ti]);
        if (lane == 0) Y[static_cast<size_t>(ti) * N + row] = v;
    }
}

// Small-N Split-K (8 waves/row) exact T-specialized UKA_Q8 GEMM
template <int kT>
__global__ void gemm_uka_q8_small_n_t_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    __shared__ float s_w[kT][8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int nb = K >> 5;
    const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
    const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;

    float acc[kT];
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) acc[ti] = 0.0f;

    for (int b = wave * 16 + blk_sub; b < nb; b += 128) {
        const int base_k = (b << 5) + half_b;
        const uint4 raw = *reinterpret_cast<const uint4*>(w_qs_row + base_k);
        const float d   = fp16_to_f32(w_sc_row[b]);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            const float* xt = X + static_cast<size_t>(ti) * K + base_k;
            const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
            float s = 0.0f;
            s = fmaf(float(q[0]), x0.x, s); s = fmaf(float(q[1]), x0.y, s); s = fmaf(float(q[2]), x0.z, s); s = fmaf(float(q[3]), x0.w, s);
            s = fmaf(float(q[4]), x1.x, s); s = fmaf(float(q[5]), x1.y, s); s = fmaf(float(q[6]), x1.z, s); s = fmaf(float(q[7]), x1.w, s);
            s = fmaf(float(q[8]), x2.x, s); s = fmaf(float(q[9]), x2.y, s); s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
            s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s); s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
            acc[ti] = fmaf(d, s, acc[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) {
        float v = wave32_sum(acc[ti]);
        if (lane == 0) s_w[ti][wave] = v;
    }
    __syncthreads();
    if (wave < kT) {
        float v = wave32_sum((lane < 8) ? s_w[wave][lane] : 0.0f);
        if (lane == 0) Y[static_cast<size_t>(wave) * N + row] = v;
    }
}

// Small-N Split-K (8 waves/row) exact T-specialized F32 GEMM
template <int kT>
__global__ void gemm_f32_small_n_t_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    __shared__ float s_w[kT][8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= N) return;

    const int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);

    float acc[kT];
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) acc[ti] = 0.0f;

    for (int k = tid; k < K4; k += 256) {
        const float4 wv = w4[k];
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(ti) * K)[k];
            acc[ti] = fmaf(wv.x, xv.x, acc[ti]);
            acc[ti] = fmaf(wv.y, xv.y, acc[ti]);
            acc[ti] = fmaf(wv.z, xv.z, acc[ti]);
            acc[ti] = fmaf(wv.w, xv.w, acc[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) {
        float v = wave32_sum(acc[ti]);
        if (lane == 0) s_w[ti][wave] = v;
    }
    __syncthreads();
    if (wave < kT) {
        float v = wave32_sum((lane < 8) ? s_w[wave][lane] : 0.0f);
        if (lane == 0) Y[static_cast<size_t>(wave) * N + row] = v;
    }
}

template <int kT>
static void dispatch_exact_t_gemm(TensorType type, const void* W, const float* X, float* Y, int N, int K, hipStream_t stream) {
    if (type == TensorType::UKA_Q8) {
        const int8_t* wq = static_cast<const int8_t*>(W);
        const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(N) * K);
        if (N <= 512 && K >= 2048) {
            hipLaunchKernelGGL((gemm_uka_q8_small_n_t_kernel<kT>), dim3(N), dim3(256), 0, stream, wq, ws, X, Y, N, K);
        } else {
            hipLaunchKernelGGL((gemm_uka_q8_exact_t_kernel<kT>), dim3((N + 7) / 8), dim3(256), 0, stream, wq, ws, X, Y, N, K);
        }
    } else if (type == TensorType::F32 && N <= 512) {
        hipLaunchKernelGGL((gemm_f32_small_n_t_kernel<kT>), dim3(N), dim3(256), 0, stream,
                           static_cast<const float*>(W), X, Y, N, K);
    }
}

void launch_mix_hc_up_gr(const float* w, const float* lo, const float* xn, float* mixed,
                         int T, hipStream_t stream) {
    hipLaunchKernelGGL(mix_hc_up_gr_kernel, dim3(64, (T + 63) / 64), dim3(256), 0, stream,
                       w, lo, xn, mixed, T);
}

void launch_flash_hc_down(const void* w, const float* x, float* y, int T, hipStream_t stream) {
    const auto* bf = static_cast<const uint16_t*>(w);
    const int tiles = (T + 15) / 16;
    if (T <= 192)
        flash_hc_down_kernel<1><<<dim3(20, tiles), 32, 0, stream>>>(bf, x, y, T);
    else
        flash_hc_down_kernel<2><<<dim3(10, tiles), 32, 0, stream>>>(bf, x, y, T);
}

void launch_flash_hc_up_gr(const void* w, const float* lo, const float* xn, float* mixed,
                            int T, hipStream_t stream) {
    flash_hc_up_gr_kernel<<<dim3(80, (T + 63) / 64), 256, 0, stream>>>(w, lo, xn, mixed, T);
}

void launch_gemm(TensorType type, const void* W, const float* X, float* Y, int T, int N, int K, hipStream_t stream) {
    static const bool v5_enabled = prefill_gemm_v5_env_enabled(std::getenv("UKA_PF_GEMM_V5"));
    const PrefillGemmPath base_path = select_prefill_gemm(type, T, N, K);
    const PrefillGemmV5Path v5_path = v5_enabled
        ? select_prefill_gemm_v5(type, T, N, K)
        : PrefillGemmV5Path::Baseline;

    if (base_path == PrefillGemmPath::Wmma128 || base_path == PrefillGemmPath::Wmma64) {
        dim3 block(256);
        const bool force_narrow = v5_path == PrefillGemmV5Path::Wmma64;
        if (base_path == PrefillGemmPath::Wmma128 && !force_narrow) {
            dim3 grid((N + 127) / 128, (T + 63) / 64);
            if (v5_path == PrefillGemmV5Path::Wmma128Pipeline) {
                if (type == TensorType::BF16) {
                    hipLaunchKernelGGL((gemm_wmma_64x128x32_v5_kernel<3>), grid, block, 0, stream, W, X, Y, T, N, K);
                } else {
                    hipLaunchKernelGGL((gemm_wmma_64x128x32_v5_kernel<0>), grid, block, 0, stream, W, X, Y, T, N, K);
                }
            } else if (type == TensorType::Q8_0) {
                hipLaunchKernelGGL((gemm_wmma_64x128x32_kernel<1>), grid, block, 0, stream, W, X, Y, T, N, K);
            } else if (type == TensorType::UKA_Q8) {
                hipLaunchKernelGGL((gemm_wmma_64x128x32_kernel<2>), grid, block, 0, stream, W, X, Y, T, N, K);
            } else if (type == TensorType::BF16) {
                hipLaunchKernelGGL((gemm_wmma_64x128x32_kernel<3>), grid, block, 0, stream, W, X, Y, T, N, K);
            } else {
                hipLaunchKernelGGL((gemm_wmma_64x128x32_kernel<0>), grid, block, 0, stream, W, X, Y, T, N, K);
            }
        } else {
            dim3 grid((N + 63) / 64, (T + 63) / 64);
            if (type == TensorType::Q8_0) {
                hipLaunchKernelGGL((gemm_wmma_64x64x32_kernel<1>), grid, block, 0, stream, W, X, Y, T, N, K);
            } else if (type == TensorType::UKA_Q8) {
                hipLaunchKernelGGL((gemm_wmma_64x64x32_kernel<2>), grid, block, 0, stream, W, X, Y, T, N, K);
            } else if (type == TensorType::BF16) {
                hipLaunchKernelGGL((gemm_wmma_64x64x32_kernel<3>), grid, block, 0, stream, W, X, Y, T, N, K);
            } else {
                hipLaunchKernelGGL((gemm_wmma_64x64x32_kernel<0>), grid, block, 0, stream, W, X, Y, T, N, K);
            }
        }
        return;
    }
    if (base_path == PrefillGemmPath::ExactT) {
        if (T == 4) dispatch_exact_t_gemm<4>(type, W, X, Y, N, K, stream);
        else if (T == 5) dispatch_exact_t_gemm<5>(type, W, X, Y, N, K, stream);
        else if (T == 6) dispatch_exact_t_gemm<6>(type, W, X, Y, N, K, stream);
        else if (T == 8) dispatch_exact_t_gemm<8>(type, W, X, Y, N, K, stream);
        else if (T == 12) dispatch_exact_t_gemm<12>(type, W, X, Y, N, K, stream);
        else dispatch_exact_t_gemm<16>(type, W, X, Y, N, K, stream);
        return;
    }
    dim3 block(kWaves * 32);
    dim3 grid((N + kWaves - 1) / kWaves, (T + kTileT - 1) / kTileT);
    if (type == TensorType::UKA_Q8) {
        const int8_t* wq = static_cast<const int8_t*>(W);
        const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(N) * K);
        hipLaunchKernelGGL(gemm_uka_q8_tile8_kernel, grid, block, 0, stream, wq, ws, X, Y, T, N, K);
    } else if (type == TensorType::Q8_0) {
        hipLaunchKernelGGL(gemm_q8_0_tile8_kernel, grid, block, 0, stream,
                           static_cast<const BlockQ8_0*>(W), X, Y, T, N, K);
    } else if (type == TensorType::F32) {
        if (v5_path == PrefillGemmV5Path::Tile8Rows4) {
            constexpr int rows_v5 = 4;
            dim3 grid_v5((N + kWaves * rows_v5 - 1) / (kWaves * rows_v5),
                         (T + kTileT - 1) / kTileT);
            hipLaunchKernelGGL(gemm_f32_tile8_v5_kernel, grid_v5, block, 0, stream,
                               static_cast<const float*>(W), X, Y, T, N, K);
        } else {
            hipLaunchKernelGGL(gemm_f32_tile8_kernel, grid, block, 0, stream,
                               static_cast<const float*>(W), X, Y, T, N, K);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            launch_gemv(type, W, X + static_cast<size_t>(t) * K, Y + static_cast<size_t>(t) * N, N, K, stream);
        }
    }
}

void launch_embed_q8_0_to_hc_batch(const void* token_embd_q8_0, const int32_t* token_ids_dev, float* R_out, int T, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q8_0_to_hc_batch_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       static_cast<const BlockQ8_0*>(token_embd_q8_0), token_ids_dev, R_out, T, H, hc);
}

void launch_embed_q5_k_to_hc_batch(const void* token_embd_q5_k, const int32_t* token_ids_dev, float* R_out, int T, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q5_k_to_hc_batch_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       static_cast<const BlockQ5_K*>(token_embd_q5_k), token_ids_dev, R_out, T, H, hc);
}

void launch_gr_down_silu_batch(float* lo, int T, int hc_lr, int hc, hipStream_t stream) {
    const int total = T * hc_lr;
    hipLaunchKernelGGL(gr_down_silu_batch_kernel, dim3((total + 255) / 256), dim3(256), 0, stream, lo, total, 1.0f / float(hc));
}

void launch_gr_pre_gated_batch(const float* xn, float* gate, float* mixed, int T, int H, int hc, hipStream_t stream, bool discard_gate) {
    if (discard_gate && hc == 4) {
        hipLaunchKernelGGL(gr_pre_gated_batch_kernel<true>, dim3((H + 255) / 256, T), dim3(256),
                           0, stream, xn, gate, mixed, T, H, hc);
        return;
    }
    hipLaunchKernelGGL(gr_pre_gated_batch_kernel<false>, dim3((H + 255) / 256, T), dim3(256), 0, stream, xn, gate, mixed, T, H, hc);
}

void launch_gr_pre_gated_batch_fp16(const float* xn, float* gate, float* mixed, __half* mixed16, int T, int H, int hc, hipStream_t stream) {
    launch_gr_pre_gated_batch_fp16(xn, gate, mixed, mixed16, nullptr, T, H, hc, stream);
}

void launch_gr_pre_gated_batch_fp16(const float* xn, float* gate, float* mixed, __half* mixed16,
                                    __half* exchange, int T, int H, int hc, hipStream_t stream) {
    hipLaunchKernelGGL(gr_pre_gated_batch_fp16_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream, xn, gate, mixed, mixed16, exchange, T, H, hc);
}

void launch_mix_gr_write_norm(float* residual, const float* bo, const float* inj, const float* gamma,
                              float* y, int T, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(mix_gr_write_norm_kernel, dim3(T * 4), dim3(256), 0, stream,
                       residual, bo, inj, gamma, y, eps);
}

void launch_gr_write_batch(float* R, const float* block_out, const float* inject, int T, int H, int hc, hipStream_t stream) {
    const dim3 grid((H + 255) / 256, T);
    if (hc == 4 && T >= 64)
        hipLaunchKernelGGL(gr_write_batch_kernel<4>, grid, dim3(256), 0, stream, R, block_out, inject, T, H, hc);
    else
        hipLaunchKernelGGL(gr_write_batch_kernel<0>, grid, dim3(256), 0, stream, R, block_out, inject, T, H, hc);
}

void launch_ple_postops_batch(
    float* R_inout, float* key, float* qry, const float* val, float* g, float* gated, float* norm_out, float* hist,
    const float* w_nk, const float* w_nq, const float* w_nc, const float* w_conv,
    int T, int H, int hc, float eps, hipStream_t stream) {
    const int rows = T * hc;
    const int hc_dim = H * hc;
    launch_rms_norm_grouped(key,     w_nk, key,      H, rows, hc, eps, stream);
    launch_rms_norm_grouped(R_inout, w_nq, qry,      H, rows, hc, eps, stream);
    hipLaunchKernelGGL(ple_gate_batch_kernel, dim3(rows), dim3(256), 0, stream, key, qry, g, H, 1.0f / std::sqrt(float(H)));
    hipLaunchKernelGGL(ple_mul_gate_batch_kernel, dim3((hc_dim + 255) / 256, T), dim3(256), 0, stream, val, g, gated, T, H, hc);
    launch_rms_norm_grouped(gated, w_nc, norm_out, H, rows, hc, eps, stream);
    hipLaunchKernelGGL(ple_dilated_conv_batch_kernel, dim3((hc_dim + 255) / 256), dim3(256), 0, stream,
                       R_inout, gated, norm_out, hist, w_conv, T, hc_dim);
}

void launch_gdn_chunk_conv_silu_l2(const float* conv_in, float* conv_out, const float* qkv, const float* conv_w, float* h_out, int T, int C, int n_k_heads, int S, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(gdn_chunk_conv_silu_par_kernel, dim3((C + 255) / 256, (T + 63) / 64), dim3(256), 0, stream,
                       conv_in, qkv, conv_w, h_out, T, C);
    hipLaunchKernelGGL(gdn_chunk_conv_save_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       conv_in, conv_out, qkv, T, C);
    hipLaunchKernelGGL(gdn_chunk_l2_norm_kernel, dim3(2 * n_k_heads, T), dim3(32), 0, stream, h_out, T, C, n_k_heads, S, eps);
}

void launch_gdn_chunk_alpha_beta_gate(const float* alpha, const float* dt_bias, const float* ssm_a, float* beta_inout, float* gate_out, int T, int h_v, hipStream_t stream) {
    hipLaunchKernelGGL(gdn_chunk_alpha_beta_gate_kernel, dim3(T), dim3(64), 0, stream, alpha, dt_bias, ssm_a, beta_inout, gate_out, T, h_v);
}

namespace {
struct GdnWyScratch {
    __half* d_W = nullptr;
    __half* d_U = nullptr;
    __half* d_M = nullptr;
    float*  d_G = nullptr;
    int cap_hv = 0;
    int cap_chunks = 0;
    bool ensure(int h_v, int n_chunks) {
        if (d_W && h_v <= cap_hv && n_chunks <= cap_chunks) return true;
        if (d_W) { hipFree(d_W); d_W = nullptr; }
        const size_t n_wu = static_cast<size_t>(h_v) * n_chunks * 32 * 128;
        const size_t n_m  = static_cast<size_t>(h_v) * n_chunks * 32 * 32;
        const size_t n_g  = static_cast<size_t>(h_v) * n_chunks * 32;
        const size_t total_bytes = (2 * n_wu + n_m) * sizeof(__half) + n_g * sizeof(float) + 256;
        void* base = nullptr;
        if (hipMalloc(&base, total_bytes) != hipSuccess) return false;
        if (const char* fe = getenv("UKA_ALLOC_FILL"); fe && atoi(fe) >= 0) {
            const char* t255 = getenv("UKA_ALLOC_FILL255");
            hipMemset(base, t255 && strstr("gdn_wy", t255) ? 255 : atoi(fe),
                      total_bytes);
            hipDeviceSynchronize();
        }
        d_W = static_cast<__half*>(base);
        d_U = d_W + n_wu;
        d_M = d_U + n_wu;
        uintptr_t g_addr = (reinterpret_cast<uintptr_t>(d_M + n_m) + 15ULL) & ~15ULL;
        d_G = reinterpret_cast<float*>(g_addr);
        cap_hv = h_v;
        cap_chunks = n_chunks;
        return true;
    }
};
GdnWyScratch g_gdn_wy_scratch;
} // namespace

bool launch_mix_gdn_wy(float* state, const float* h, const float* gate, const float* beta,
                       const float* z, const float* norm, float* y, float* dead_qkv,
                       int T, int C, int h_k, int h_v, float eps, hipStream_t stream, float* attention) {
    constexpr int S = 128, BT = 32;
    if (T < BT || T % BT) return false;
    // Prep consumed QKV on this stream. Reuse its T*C floats for W, U,
    // M and FP32 cumulative log gates, with no per-process shared scratch.
    const size_t rows = size_t(T) * h_v;
    if (rows * ((2 * S + BT) * sizeof(__half) + sizeof(float)) > size_t(T) * C * sizeof(float))
        return false;
    auto* w = reinterpret_cast<__half*>(dead_qkv);
    auto* u = w + rows * S;
    auto* m = u + rows * S;
    auto* g = reinterpret_cast<float*>(m + rows * BT);
    const int chunks = T / BT;
    if (attention) {
        auto* packed = reinterpret_cast<__half*>(attention);
        hipLaunchKernelGGL((gdn_wy_prepare_kernel<true, true>), dim3(h_v, chunks), dim3(128), 0, stream,
                           h, gate, beta, w, u, m, g, chunks, C, h_k, h_v, packed);
        hipLaunchKernelGGL(mix_wy_wave_kernel, dim3(h_v, 8), dim3(32), 0, stream,
                           state, w, u, m, g, packed, y, chunks, h_v);
    } else {
        hipLaunchKernelGGL(gdn_wy_prepare_kernel<true>, dim3(h_v, chunks), dim3(128), 0, stream,
                           h, gate, beta, w, u, m, g, chunks, C, h_k, h_v);
        hipLaunchKernelGGL(gdn_wy_sweep_kernel<true>, dim3(h_v, 4), dim3(128), 0, stream,
                           state, h, w, u, m, g, y, chunks, C, h_k, h_v);
    }
    hipLaunchKernelGGL(gdn_chunk_out_norm_sigmoid_kernel, dim3(h_v, T), dim3(32), 0, stream,
                       y, z, norm, T, h_v, S, eps);
    return true;
}

void launch_gdn_chunk_step_out_norm(const float* state_in, float* state_out, const float* h_all, const float* gate, const float* beta, const float* z, const float* ssm_norm, float* y_out, int T, int C, int h_k, int h_v, int S, float eps, hipStream_t stream) {
    static const bool use_wy = (std::getenv("UKA_NO_GDN_WY") == nullptr);
    int max_sub = 64; // 2048 tokens/sub-batch -> 54.4 MiB scratch, 1 single S load/store per 2K chunk!
    bool wy_ok = use_wy && S == 128 && T >= 32;
    if (wy_ok && !g_gdn_wy_scratch.ensure(h_v, max_sub)) {
        max_sub = 16;
        wy_ok = g_gdn_wy_scratch.ensure(h_v, max_sub);
    }
    // The WY sweep keeps the running state in-place across sub-chunks; for an
    // out-of-place (parity pool) call, seed state_out once and run it in-place.
    // The register-resident step kernels handle out-of-place natively instead.
    const float* st_in = state_in;
    if (wy_ok && state_in != state_out) {
        hipMemcpyAsync(state_out, state_in, size_t(h_v) * S * S * sizeof(float), hipMemcpyDeviceToDevice, stream);
        st_in = state_out;
    }
    if (wy_ok) {
        const int total_chunks = T / 32;
        int ch_done = 0;
        while (ch_done < total_chunks) {
            const int n_ch = std::min(max_sub, total_chunks - ch_done);
            const int t_off = ch_done * 32;
            const float* h_sub = h_all + static_cast<size_t>(t_off) * C;
            const float* g_sub = gate  + static_cast<size_t>(t_off) * h_v;
            const float* b_sub = beta  + static_cast<size_t>(t_off) * h_v;
            float*       y_sub = y_out + static_cast<size_t>(t_off) * h_v * S;

            hipLaunchKernelGGL(gdn_wy_prepare_kernel<false>, dim3(h_v, n_ch), dim3(128), 0, stream,
                               h_sub, g_sub, b_sub,
                               g_gdn_wy_scratch.d_W, g_gdn_wy_scratch.d_U, g_gdn_wy_scratch.d_M, g_gdn_wy_scratch.d_G,
                               n_ch, C, h_k, h_v);
            hipLaunchKernelGGL(gdn_wy_sweep_kernel<false>, dim3(h_v, 4), dim3(128), 0, stream,
                               state_out, h_sub,
                               g_gdn_wy_scratch.d_W, g_gdn_wy_scratch.d_U, g_gdn_wy_scratch.d_M, g_gdn_wy_scratch.d_G,
                               y_sub, n_ch, C, h_k, h_v);
            ch_done += n_ch;
            st_in = state_out; // subsequent sub-chunks continue in-place
        }
        const int T_main = total_chunks * 32;
        if (T > T_main) {
            const int T_rem = T - T_main;
            hipLaunchKernelGGL(gdn_chunk_step_kernel<1>, dim3(h_v, S / 4), dim3(4 * 32), 0, stream,
                               st_in, state_out,
                               h_all + static_cast<size_t>(T_main) * C,
                               gate  + static_cast<size_t>(T_main) * h_v,
                               beta  + static_cast<size_t>(T_main) * h_v,
                               y_out + static_cast<size_t>(T_main) * h_v * S,
                               T_rem, C, h_k, h_v);
        }
    } else if (S == 128 && T >= 2 && T <= 16) {
        constexpr int columns_per_wave = 4;
        hipLaunchKernelGGL(gdn_chunk_step_kernel<columns_per_wave>, dim3(h_v, S / (4 * columns_per_wave)),
                           dim3(4 * 32), 0, stream, state_in, state_out, h_all, gate, beta, y_out, T, C, h_k, h_v);
    } else {
        dim3 grid(h_v, S / 4);
        dim3 block(4 * 32);
        hipLaunchKernelGGL(gdn_chunk_step_kernel<1>, grid, block, 0, stream, state_in, state_out, h_all, gate, beta, y_out, T, C, h_k, h_v);
    }
    hipLaunchKernelGGL(gdn_chunk_out_norm_sigmoid_kernel, dim3(h_v, T), dim3(32), 0, stream, y_out, z, ssm_norm, T, h_v, S, eps);
}

// ---- Fully-fused GDN Verify prep (T <= 16): Conv1D + SiLU + Q/K L2 norm +
//      gate/beta preprocessing + all rollback snapshots in ONE launch ----
//
// Block ranges (grid.x = row_blocks + ab_blocks, block = 256 = 8 waves):
//   [0, row_blocks): one wave per 128-channel row. Each wave owns its channels
//     exclusively across the whole t-loop (serial per-channel 3-tap history in
//     registers -> conv_state updated in place, no cross-wave races). Conv math
//     is the same nested-fmaf chain as gdn_chunk_conv_silu_par_kernel; the q/k
//     L2 norm reuses the gdn_chunk_l2_norm_kernel 4-elem/lane + wave32_sum order
//     so outputs are bit-identical. Raw qkv is echoed to qkv_save (exact conv
//     replay on rollback) and h is written to the packed [T,C] and/or expanded
//     [T,3*h_v*S] layouts directly (replaces expand_qk + the v-row memcpy2d).
//   [row_blocks, gridDim.x): gate/beta preprocessing. Element-wise mode
//     (alpha_in != nullptr, bit-identical to gdn_chunk_alpha_beta_gate_kernel)
//     or fused F32 GEMV mode (W_alpha != nullptr, one block per (t, head),
//     bit-identical to gdn_fused_ab_gate_batch_kernel). Block row_blocks also
//     zeroes done_ctr for launch_gdn_verify_step_norm.
template <bool exl3_conv, bool tiled = false, bool tile_ab = false>
__global__ void gdn_verify_prep_kernel(
    const float* conv_in,  // [C,3] input window
    float* conv_out,       // [C,3] receives the shifted window
    const float* __restrict__ qkv,    // [T,C]
    const float* __restrict__ conv_w, // [C,4]
    float* __restrict__ qkv_save,     // [T,C] or nullptr
    float* __restrict__ h_packed,     // [T,C] or nullptr
    float* __restrict__ h_expanded,   // [T,3*h_v*S] or nullptr
    const float* __restrict__ alpha_in, // [T,h_v] or nullptr
    const float* __restrict__ beta_in,  // [T,h_v] or nullptr
    const float* __restrict__ W_alpha,  // [h_v,H] or nullptr
    const float* __restrict__ W_beta,   // [h_v,H] or nullptr
    const float* __restrict__ x_ab,     // [T,H] or nullptr
    const float* __restrict__ dt_bias,  // [h_v]
    const float* __restrict__ ssm_a,    // [h_v]
    float* __restrict__ gate_out,       // [T,h_v]
    float* __restrict__ beta_out,       // [T,h_v]
    unsigned* __restrict__ done_ctr,    // [h_v]
    int row_blocks,
    int T, int C, int h_k, int h_v, int H, float eps) {
    constexpr int S = 128;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (static_cast<int>(blockIdx.x) < row_blocks) {
        // Tile zero owns the history for in-place updates. Every other
        // tile reads its three preceding samples from immutable QKV.
        const int blocks = (C / S + 7) / 8;
        const int start = tiled ? int(blockIdx.x) / blocks * 8 : 0;
        const int end = tiled ? min(start + 8, T) : T;
        const int row = (tiled ? blockIdx.x % blocks : blockIdx.x) * 8 + wave;
        if (row * S >= C) return;
        const int c0 = row * S;
        const bool normed = row < 2 * h_k;
        const int rep = (h_expanded != nullptr) ? (h_v / h_k) : 1;
        // q/k rows replicate rep times in the expanded layout; v rows do not.
        const int nwr = (row < 2 * h_k) ? rep : 1;
        // Expanded-layout destination row for this source row:
        //   q row r        -> [rep*r .. rep*r+rep)
        //   k row r (>=h_k)-> h_v + [rep*(r-h_k) .. )
        //   v row r        -> 2*h_v + (r-2*h_k)
        const int e_row = (row < h_k) ? row * rep
                        : (row < 2 * h_k) ? h_v + (row - h_k) * rep
                                          : 2 * h_v + (row - 2 * h_k);

        float v0[4], v1[4], v2[4], w0[4], w1[4], w2[4], w3[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i * 32 + lane;
            const float* hs = conv_in + static_cast<size_t>(c) * 3;
            if (start) {
                v0[i] = qkv[size_t(start - 3) * C + c];
                v1[i] = qkv[size_t(start - 2) * C + c];
                v2[i] = qkv[size_t(start - 1) * C + c];
            } else {
                v0[i] = hs[0]; v1[i] = hs[1]; v2[i] = hs[2];
            }
            const float* wc = conv_w + static_cast<size_t>(c) * 4;
            w0[i] = wc[0]; w1[i] = wc[1]; w2[i] = wc[2]; w3[i] = wc[3];
        }
        const size_t exp_pitch = static_cast<size_t>(3) * h_v * S;
        for (int t = start; t < end; ++t) {
            float hv[4];
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = c0 + i * 32 + lane;
                const float x = qkv[static_cast<size_t>(t) * C + c];
                if (qkv_save) qkv_save[static_cast<size_t>(t) * C + c] = x;
                // Bit-identical conv sum: exl3_conv matches the single-token
                // gdn_conv_silu_kernel contraction (v1*w1 innermost); otherwise
                // matches gdn_chunk_conv_silu_par_kernel (v0*w0 innermost).
                const float sum = exl3_conv
                    ? fmaf(x, w3[i], fmaf(v2[i], w2[i], fmaf(v0[i], w0[i], v1[i] * w1[i])))
                    : fmaf(x, w3[i], fmaf(v2[i], w2[i], fmaf(v1[i], w1[i], v0[i] * w0[i])));
                hv[i] = silu_f(sum);
                v0[i] = v1[i]; v1[i] = v2[i]; v2[i] = x;
                acc = fmaf(hv[i], hv[i], acc);
            }
            const float inv = normed ? rsqrtf(wave32_sum(acc) + eps) : 1.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = i * 32 + lane;
                const float out = hv[i] * inv;
                if (h_packed) h_packed[static_cast<size_t>(t) * C + c0 + d] = out;
                if (h_expanded) {
                    const size_t base = static_cast<size_t>(t) * exp_pitch + static_cast<size_t>(e_row) * S + d;
                    #pragma unroll
                    for (int j = 0; j < nwr; ++j) h_expanded[base + static_cast<size_t>(j) * S] = out;
                }
            }
        }
        if (start) return;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + i * 32 + lane;
            float* hs = conv_out + static_cast<size_t>(c) * 3;
            if constexpr (tiled) {
                for (int j = 0; j < 3; ++j) hs[j] = qkv[size_t(T - 3 + j) * C + c];
            } else {
                hs[0] = v0[i]; hs[1] = v1[i]; hs[2] = v2[i];
            }
        }
        return;
    }

    // ---- gate/beta preprocessing + step-kernel counter reset ----
    const int ab = static_cast<int>(blockIdx.x) - row_blocks;
    if (ab == 0 && tid < h_v) done_ctr[tid] = 0;
    if constexpr (tile_ab) {
        // Four tokens share each weight load and four heads share each
        // input load. Preserve both the nested FMAs and the 256-way tree.
        constexpr int K4 = 2048 / 4;
        const int t0 = ab / 8 * 4, h0 = ab % 8 * 4;
        __shared__ float2 partial[16][8];
        float2 sums[4][4]{};
        #pragma unroll
        for (int k = tid; k < K4; k += 256) {
            float4 x[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                x[t] = reinterpret_cast<const float4*>(x_ab)[(t0 + t) * K4 + k];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int idx = (h0 + h) * K4 + k;
                const float4 a = reinterpret_cast<const float4*>(W_alpha)[idx];
                const float4 b = reinterpret_cast<const float4*>(W_beta)[idx];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    auto dot = [&](float4 w, float v) {
                        return fmaf(w.x, x[t].x, fmaf(w.y, x[t].y, fmaf(w.z, x[t].z, fmaf(w.w, x[t].w, v))));
                    };
                    sums[t][h].x = dot(a, sums[t][h].x);
                    sums[t][h].y = dot(b, sums[t][h].y);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float2 v = sums[i / 4][i % 4];
            const float a = wave32_sum(v.x), b = wave32_sum(v.y);
            if (lane == 0) partial[i][wave] = make_float2(a, b);
        }
        __syncthreads();
        #pragma unroll
        for (int i = wave; i < 16; i += 8) {
            const float2 v = lane < 8 ? partial[i][lane] : make_float2(0, 0);
            const float a = wave32_sum(v.x), b = wave32_sum(v.y);
            if (lane == 0) {
                const int h = h0 + i % 4, d = (t0 + i / 4) * 32 + h;
                beta_out[d] = sigmoid_f(b);
                const float val = a + dt_bias[h];
                gate_out[d] = (val > 20.f ? val : log1pf(expf(val))) * ssm_a[h];
            }
        }
    } else if (W_alpha != nullptr) {
        // Fused F32 alpha/beta GEMV: one block per (t, head) pair.
        const int t    = ab / h_v;
        const int head = ab % h_v;
        if (t >= T) return;
        __shared__ float s_a[8], s_b[8];
        const int H4 = H >> 2;
        const float4* wa4 = reinterpret_cast<const float4*>(W_alpha + static_cast<size_t>(head) * H);
        const float4* wb4 = reinterpret_cast<const float4*>(W_beta  + static_cast<size_t>(head) * H);
        const float4* x4  = reinterpret_cast<const float4*>(x_ab + static_cast<size_t>(t) * H);

        float aa = 0.0f, bb = 0.0f;
        for (int k = tid; k < H4; k += 256) {
            const float4 xv = x4[k];
            const float4 av = wa4[k];
            const float4 bv = wb4[k];
            aa = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, aa))));
            bb = fmaf(bv.x, xv.x, fmaf(bv.y, xv.y, fmaf(bv.z, xv.z, fmaf(bv.w, xv.w, bb))));
        }
        aa = wave32_sum(aa);
        bb = wave32_sum(bb);
        if (lane == 0) { s_a[wave] = aa; s_b[wave] = bb; }
        __syncthreads();
        if (wave == 0) {
            float ta = wave32_sum((lane < 8) ? s_a[lane] : 0.0f);
            float tb = wave32_sum((lane < 8) ? s_b[lane] : 0.0f);
            if (lane == 0) {
                beta_out[size_t(t) * h_v + head] = sigmoid_f(tb);
                const float val = ta + dt_bias[head];
                const float sp = (val > 20.0f) ? val : log1pf(expf(val));
                gate_out[size_t(t) * h_v + head] = sp * ssm_a[head];
            }
        }
    } else if (alpha_in != nullptr) {
        const int g = ab * 256 + tid;
        if (g >= T * h_v) return;
        const int i = g % h_v;
        beta_out[g] = sigmoid_f(beta_in[g]);
        const float val = alpha_in[g] + dt_bias[i];
        const float sp = (val > 20.0f) ? val : log1pf(expf(val));
        gate_out[g] = sp * ssm_a[i];
    }
}

void launch_gdn_verify_prep(
    const float* conv_in, float* conv_out, const float* qkv, const float* conv_w,
    float* qkv_save, float* h_packed, float* h_expanded,
    const float* alpha_in, const float* beta_in,
    const float* W_alpha, const float* W_beta, const float* x_ab, int H,
    const float* dt_bias, const float* ssm_a,
    float* gate_out, float* beta_out, unsigned* done_ctr,
    int T, int C, int h_k, int h_v, float eps, bool exl3_conv, hipStream_t stream, bool mix_prefill) {
    const bool tiled = exl3_conv && h_packed && !h_expanded && T >= 64;
    const int row_blocks = ((C / 128 + 7) / 8) * (tiled ? (T + 7) / 8 : 1);
    int ab_blocks = 1; // always >= 1 so done_ctr gets zeroed
    const bool tile_ab = mix_prefill && tiled && W_alpha && H == 2048 && h_v == 32 && T % 4 == 0;
    if (W_alpha != nullptr) ab_blocks = tile_ab ? T * h_v / 16 : T * h_v;
    else if (alpha_in != nullptr) ab_blocks = (T * h_v + 255) / 256;
    const dim3 grid(row_blocks + ab_blocks), block(256);
    if (tile_ab) {
        hipLaunchKernelGGL((gdn_verify_prep_kernel<true, true, true>), grid, block, 0, stream,
                           conv_in, conv_out, qkv, conv_w, qkv_save, h_packed, h_expanded,
                           alpha_in, beta_in, W_alpha, W_beta, x_ab,
                           dt_bias, ssm_a, gate_out, beta_out, done_ctr,
                           row_blocks, T, C, h_k, h_v, H, eps);
    } else if (tiled) {
        hipLaunchKernelGGL((gdn_verify_prep_kernel<true, true>), grid, block, 0, stream,
                           conv_in, conv_out, qkv, conv_w, qkv_save, h_packed, h_expanded,
                           alpha_in, beta_in, W_alpha, W_beta, x_ab,
                           dt_bias, ssm_a, gate_out, beta_out, done_ctr,
                           row_blocks, T, C, h_k, h_v, H, eps);
    } else if (exl3_conv) {
        hipLaunchKernelGGL(gdn_verify_prep_kernel<true>, grid, block, 0, stream,
                           conv_in, conv_out, qkv, conv_w, qkv_save, h_packed, h_expanded,
                           alpha_in, beta_in, W_alpha, W_beta, x_ab,
                           dt_bias, ssm_a, gate_out, beta_out, done_ctr,
                           row_blocks, T, C, h_k, h_v, H, eps);
    } else {
        hipLaunchKernelGGL(gdn_verify_prep_kernel<false>, grid, block, 0, stream,
                           conv_in, conv_out, qkv, conv_w, qkv_save, h_packed, h_expanded,
                           alpha_in, beta_in, W_alpha, W_beta, x_ab,
                           dt_bias, ssm_a, gate_out, beta_out, done_ctr,
                           row_blocks, T, C, h_k, h_v, H, eps);
    }
}

// Register-resident GDN verify scan + fused output RMSNorm/sigmoid(z) gate.
// Same per-column register-resident scan as gdn_chunk_step_kernel (bit-identical
// o = att*rsqrt(S) and state update), then a threadfence+ticket handoff: the
// last block to finish for each v-head re-reads the [T,S] rows and applies the
// gdn_chunk_out_norm_sigmoid_kernel math in place (bit-identical).
// done_ctr[head] must start at 0 (launch_gdn_verify_prep resets it).
template <int columns_per_wave, bool separate_norm = false>
__global__ void gdn_verify_step_norm_kernel(
    const float* __restrict__ state_in,  // [h_v,S,S]
    float* __restrict__ state_out,       // [h_v,S,S] (may alias state_in)
    const float* __restrict__ q,     // [T,stride] rows, interleaved or contiguous Q/K groups
    const float* __restrict__ k,
    const float* __restrict__ v,
    size_t stride,
    int qk_heads, int qk_group_size,
    const float* __restrict__ gate,  // [T,h_v]
    const float* __restrict__ beta,  // [T,h_v]
    const float* __restrict__ z,     // [T,h_v*S]
    const float* __restrict__ gamma, // [S]
    float* __restrict__ y_out,       // [T,h_v*S]
    unsigned* __restrict__ done_ctr, // [h_v]
    int T, int h_v, float eps) {
    constexpr int S = 128;
    const int head = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int first_col = (blockIdx.y * 4 + wave) * columns_per_wave;
    const int qh = qk_group_size ? head / qk_group_size : head % qk_heads;

    const size_t col_off = (static_cast<size_t>(head) * S + first_col) * S + lane;
    const float* base = state_in + col_off;
    float* out_base = state_out + col_off;
    float values[columns_per_wave][4];
    #pragma unroll
    for (int c = 0; c < columns_per_wave; ++c) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) values[c][r] = base[c * S + r * 32];
    }

    const float inv_sqrt_s = rsqrtf(float(S));
    for (int t = 0; t < T; ++t) {
        const size_t t_off = static_cast<size_t>(t) * stride;
        const float* qr = q + t_off + static_cast<size_t>(qh) * S;
        const float* kr = k + t_off + static_cast<size_t>(qh) * S;
        const float* vr = v + t_off + static_cast<size_t>(head) * S;

        float k_r[4], q_r[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            k_r[r] = kr[i];
            q_r[r] = qr[i];
        }

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];

        #pragma unroll
        for (int c = 0; c < columns_per_wave; ++c) {
            const int col = first_col + c;
            float kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) kv = fmaf(values[c][r], k_r[r], kv);
            kv = wave32_sum(kv);

            const float delta = (vr[col] - g_val * kv) * b_val;
            float att = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                values[c][r] = fmaf(k_r[r], delta, g_val * values[c][r]);
                att = fmaf(values[c][r], q_r[r], att);
            }
            att = wave32_sum(att);
            if (lane == 0) {
                y_out[(static_cast<size_t>(t) * h_v + head) * S + col] = att * inv_sqrt_s;
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < columns_per_wave; ++c) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) out_base[c * S + r * 32] = values[c][r];
    }

    if constexpr (separate_norm) return;

    // Handoff: release this block's writes, then the last block of this head
    // normalizes all T rows in place (same math as
    // gdn_chunk_out_norm_sigmoid_kernel: 4 elems/lane + wave32_sum).
    __threadfence();
    __syncthreads();
    __shared__ unsigned s_last;
    if (threadIdx.x == 0) s_last = (atomicAdd(done_ctr + head, 1u) == gridDim.y - 1) ? 1u : 0u;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int t = wave; t < T; t += 4) {
        const size_t off = (static_cast<size_t>(t) * h_v + head) * S;
        float* oh = y_out + off;
        const float* zh = z + off;
        float vv[4];
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vv[i] = oh[i * 32 + lane];
            acc = fmaf(vv[i], vv[i], acc);
        }
        const float inv = rsqrtf(wave32_sum(acc) / float(S) + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            oh[idx] = (vv[i] * inv * gamma[idx]) * sigmoid_f(zh[idx]);
        }
    }
}

void launch_gdn_verify_step_norm(
    const float* state_in, float* state_out, const float* q, const float* k, const float* v,
    size_t stride, int qk_heads,
    const float* gate, const float* beta, const float* z,
    const float* ssm_norm, float* y_out, unsigned* done_ctr,
    int T, int h_v, int S, float eps, hipStream_t stream, int qk_group_size) {
    constexpr int columns_per_wave = 4;
    if (T >= 64 && qk_group_size) {
        hipLaunchKernelGGL((gdn_verify_step_norm_kernel<columns_per_wave, true>),
                           dim3(h_v, S / (4 * columns_per_wave)), dim3(4 * 32), 0, stream,
                           state_in, state_out, q, k, v, stride, qk_heads, qk_group_size,
                           gate, beta, z, ssm_norm, y_out, done_ctr, T, h_v, eps);
        hipLaunchKernelGGL(gdn_chunk_out_norm_sigmoid_kernel, dim3(h_v, T), dim3(32), 0, stream,
                           y_out, z, ssm_norm, T, h_v, S, eps);
        return;
    }
    hipLaunchKernelGGL(gdn_verify_step_norm_kernel<columns_per_wave>,
                       dim3(h_v, S / (4 * columns_per_wave)), dim3(4 * 32), 0, stream,
                       state_in, state_out, q, k, v, stride, qk_heads, qk_group_size,
                       gate, beta, z, ssm_norm, y_out, done_ctr, T, h_v, eps);
}

void launch_qsa_k_norm_rope_append_batch(const float* k_raw, const float* v_raw, const float* k_norm, __half* k_cache, __half* v_cache, int T, int n_kv, int hd, int n_rot, int pos0, int max_seq, RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_k_norm_rope_append_batch_kernel, dim3(n_kv, T), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_cache, v_cache, T, n_kv, hd, n_rot, pos0, max_seq, rope, eps);
}

void launch_qsa_q_norm_rope_batch(const float* q_full, const float* q_norm, __half* q_out_fp16, int T, int n_head, int hd, int n_rot, int pos0, RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_q_norm_rope_batch_kernel, dim3(n_head, T), dim3(32), 0, stream,
                       q_full, q_norm, q_out_fp16, T, n_head, hd, n_rot, pos0, rope, eps);
}

// Native RDNA 4 (gfx1201) & RDNA 3.5 (gfx1151) WMMA FlashAttention-2 for Prefill (BQ=64 or 4 Q-heads x 16 tokens, BKV=32, HD=256)!
// 128-bit vectorized LDS loads (ds_load_b128) for Q, K, P, and transposed V_T + 256-thread fast __expf softmax!
template <bool Gqa4, bool Mix = false, bool Window = false>
__global__ void qsa_prefill_flash_wmma_kernel(
    const __half* __restrict__ q_fp16,
    const float* __restrict__ q_full,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq, float scale,
    int start = 0, float* saved_m = nullptr, float* saved_l = nullptr) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr bool CacheQ = Mix;
#else
    constexpr bool CacheQ = false;
#endif
    __shared__ _Float16 s_Q[CacheQ ? 1 : 64][264];
    __shared__ _Float16 s_KV[32][264];
    __shared__ float    s_S[64][32];
    __shared__ _Float16 s_P[64][32];
    __shared__ float    s_m[64];
    __shared__ float    s_l[64];
    __shared__ float    s_alpha[64];

    const int qh0    = Gqa4 ? (blockIdx.x * 4) : blockIdx.x;
    const int q0     = Gqa4 ? (blockIdx.y * 16) : (blockIdx.y * 64);
    const int gqa    = n_head / n_kv;
    const int kvh    = qh0 / gqa;
    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;    // 0..7
    const int lane   = tid & 31;    // 0..31
    const int wave_m = wave >> 1;   // 0..3 (16 Q rows each -> 64 Q rows total)
    const int wave_k = wave & 1;    // 0..1 (16 KV cols for S, 128 HD cols for O)

    // Window boundaries are multiples of 32. Continue the same online
    // recurrence, including the unnormalized FP32 output, across launches.
    if constexpr (Window) {
        if (pos0 + q0 + min(16, T - q0) <= start) return;
    }
    // Each wave reuses the same 16 scaled Q fragments for every KV tile.
    static_assert(!CacheQ || Gqa4);
    half8 query[16];
    if constexpr (CacheQ) {
        const int gt = q0 + (lane & 15);
        const int qh = qh0 + wave_m;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            half8 raw{};
            if (gt < T)
                __builtin_memcpy(&raw, q_fp16 + (size_t(gt) * n_head + qh) * hd +
                                 k * 16 + (lane >> 4) * 8, sizeof(raw));
            #pragma unroll
            for (int i = 0; i < 8; ++i) query[k][i] = _Float16(float(raw[i]) * scale);
        }
    } else {
        // 1. Load Q into s_Q (scaled by scale) ONCE!
        for (int idx = tid; idx < 64 * 32; idx += 256) {
            const int r  = idx >> 5;
            const int c8 = (idx & 31) << 3;
            const int gt = q0 + (Gqa4 ? (r & 15) : r);
            const int qh = qh0 + (Gqa4 ? (r >> 4) : 0);
            if (gt < T) {
                const uint4 raw = *reinterpret_cast<const uint4*>(
                    q_fp16 + (static_cast<size_t>(gt) * n_head + qh) * hd + c8);
                const __half* h = reinterpret_cast<const __half*>(&raw);
                half8 qv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = (_Float16)(__half2float(h[i]) * scale);
                *reinterpret_cast<half8*>(&s_Q[r][c8]) = qv;
            } else {
                *reinterpret_cast<uint4*>(&s_Q[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    if (tid < 64) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        if constexpr (Window) {
            const int t = q0 + (tid & 15);
            if (start && t < T) {
                const int row = t * n_head + qh0 + (tid >> 4);
                s_m[tid] = saved_m[row];
                s_l[tid] = saved_l[row];
            }
        }
    }
    __syncthreads();

    float8 o[8] = {
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}
    };

    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const int n_q_valid  = min(Gqa4 ? 16 : 64, T - q0);
    const int max_kv     = pos0 + q0 + n_q_valid;

    [[maybe_unused]] const int wm    = wave_m * 16 + (lane & 15);
    [[maybe_unused]] const int wn_kv = wave_k * 16 + (lane & 15);

    if constexpr (Window) {
        if (start) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
                const int t = q0 + (lane >> 4) * 8 + i;
#else
                const int t = q0 + i * 2 + (lane >> 4);
#endif
                if (t < T) {
                    const int row = t * n_head + qh0 + wave_m;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d)
                        o[d][i] = out_f32[row * 256 + wave_k * 128 + d * 16 + (lane & 15)];
                }
            }
        }
    }
    const int limit = Window ? min(max_kv - start, max_seq) : max_kv;
    for (int kv0 = 0; kv0 < limit; kv0 += 32) {
        // A. Load K[kv0..kv0+31, 0..255] into s_KV (128-bit coalesced)
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int r  = idx >> 5;
            const int c8 = (idx & 31) << 3;
            const int ks = kv0 + r;
            if (Window || ks < max_kv) {
                *reinterpret_cast<uint4*>(&s_KV[r][c8]) =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(ks) * hd + c8));
            } else {
                *reinterpret_cast<uint4*>(&s_KV[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // B. Full S = Q * K^T over all HD=256 per wave using 128-bit ds_load_b128!
        float8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 256; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = CacheQ ? query[ks / 16] : *reinterpret_cast<const half8*>(&s_Q[wm][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_KV[wn_kv][kh]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, s_acc);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_Q[wm][ks]);
            const half16 b0 = load_h16(&s_KV[wn_kv][ks]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, s_acc);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int sr = ((lane >> 4) << 3) + i;
#else
            const int sr = i * 2 + (lane >> 4);
#endif
            s_S[wave_m * 16 + sr][wave_k * 16 + (lane & 15)] = s_acc[i];
        }
        __syncthreads();

        // C. Parallel 256-thread Online Softmax (4 threads/row x 64 rows, 8 cols/thread, fast __expf!)
        {
            const int r     = tid >> 2;         // 0..63
            const int sub   = tid & 3;          // 0..3 (8 cols each)
            const int c0    = sub << 3;
            const int t_loc = Gqa4 ? (r & 15) : r;
            const int q_pos = pos0 + q0 + t_loc;
            float sc[8];
            float local_max = -1e30f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_pos = (Window ? start : 0) + kv0 + c0 + i;
                if (t_loc < n_q_valid && k_pos <= q_pos && k_pos < max_kv) {
                    const float v = s_S[r][c0 + i];
                    sc[i] = v;
                    local_max = fmaxf(local_max, v);
                } else {
                    sc[i] = -1e30f;
                }
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
            const float m_old   = s_m[r];
            const float row_max = fmaxf(m_old, local_max);
            const float alpha   = (row_max > -1e29f && m_old > -1e29f) ? __expf(m_old - row_max) : 0.0f;

            float local_sum = 0.0f;
            half8 pv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = (sc[i] > -1e29f) ? __expf(sc[i] - row_max) : 0.0f;
                local_sum += p;
                pv[i] = (_Float16)p;
            }
            *reinterpret_cast<half8*>(&s_P[r][c0]) = pv;

            local_sum += __shfl_xor(local_sum, 1, 32);
            local_sum += __shfl_xor(local_sum, 2, 32);
            if (sub == 0) {
                s_m[r]     = row_max;
                s_l[r]     = s_l[r] * alpha + local_sum;
                s_alpha[r] = alpha;
            }
        }
        // Load V[kv0..kv0+31, 0..255] into s_KV (128-bit coalesced, bank-conflict-free!)
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int r  = idx >> 5;
            const int c8 = (idx & 31) << 3;
            const int ks = kv0 + r;
            if (Window || ks < max_kv) {
                *reinterpret_cast<uint4*>(&s_KV[r][c8]) =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(ks) * hd + c8));
            } else {
                *reinterpret_cast<uint4*>(&s_KV[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // D. Rescale O by alpha and accumulate O += P * V using 2x8 WMMAs per wave!
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r_loc = wave_m * 16 + ((lane >> 4) << 3) + i;
#else
            const int r_loc = wave_m * 16 + i * 2 + (lane >> 4);
#endif
            const float al = s_alpha[r_loc];
            o[0][i] *= al; o[1][i] *= al; o[2][i] *= al; o[3][i] *= al;
            o[4][i] *= al; o[5][i] *= al; o[6][i] *= al; o[7][i] *= al;
        }

        #pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            [[maybe_unused]] const int k_step = pk * 16;
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = k_step + ((lane >> 4) << 3);
            const half8 p_vec = *reinterpret_cast<const half8*>(&s_P[wm][kh]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = wave_k * 128 + dt * 16 + (lane & 15);
                half8 v_vec;
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_vec[i] = s_KV[kh + i][d_col];
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p_vec, v_vec, o[dt]);
            }
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 p_vec = load_h16(&s_P[wm][k_step]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = wave_k * 128 + dt * 16 + (lane & 15);
                half16 v_vec;
                #pragma unroll
                for (int i = 0; i < 16; ++i) v_vec[i] = s_KV[k_step + i][d_col];
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_vec, v_vec, o[dt]);
            }
#endif
        }
        __syncthreads();
    }

    const bool more = Window && start + max_seq < max_kv;
    if (more && tid < 64 && q0 + (tid & 15) < T) {
        const int row = (q0 + (tid & 15)) * n_head + qh0 + (tid >> 4);
        saved_m[row] = s_m[tid];
        saved_l[row] = s_l[tid];
    }

    // 5. Store final gated output: (O / l) * sigmoid(gate)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int r_loc = wave_m * 16 + ((lane >> 4) << 3) + i;
#else
        const int r_loc = wave_m * 16 + i * 2 + (lane >> 4);
#endif
        const int gt = q0 + (Gqa4 ? (r_loc & 15) : r_loc);
        const int qh = qh0 + (Gqa4 ? (r_loc >> 4) : 0);
        if (gt < T) {
            const float inv_l = (s_l[r_loc] > 0.0f) ? (1.0f / s_l[r_loc]) : 0.0f;
            const float* gate_row = q_full + (static_cast<size_t>(gt) * n_head + qh) * (2 * hd) + hd;
            float* out_row        = out_f32 + (static_cast<size_t>(gt) * n_head + qh) * hd;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = wave_k * 128 + dt * 16 + (lane & 15);
                out_row[d_col] = more ? o[dt][i] : (o[dt][i] * inv_l) * sigmoid_f(gate_row[d_col]);
            }
        }
    }
}

// One wave per FP16 row. The output stride is the exact compact length,
// including a possible partial last tile. Source offsets can exceed 32 bits.
__global__ void gather_qsa_prefill_kernel(const uint4* k, const uint4* v, uint4* sk, uint4* sv,
                                          const int32_t* ids, int selected, int stride,
                                          int chunk_start, int packed) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= packed) return;
    const int lane = threadIdx.x % 32;
    const int src_row = row < selected * 32 ? ids[row / 32] * 32 + row % 32
                                           : chunk_start + row - selected * 32;
    const size_t src = (size_t(blockIdx.y) * stride + src_row) * 32 + lane;
    const size_t dst = (size_t(blockIdx.y) * packed + row) * 32 + lane;
    sk[dst] = k[src];
    sv[dst] = v[src];
}

void launch_qsa_prefill_gather(const __half* k, const __half* v, __half* sk, __half* sv,
                               const int32_t* ids, int selected, int kv, int stride,
                               int chunk_start, int length, hipStream_t stream) {
    const int packed = selected * 32 + length - chunk_start;
    gather_qsa_prefill_kernel<<<dim3((packed + 7) / 8, kv), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(k), reinterpret_cast<const uint4*>(v),
        reinterpret_cast<uint4*>(sk), reinterpret_cast<uint4*>(sv), ids, selected,
        stride, chunk_start, packed);
}

// Copy one causal prefix window for all Q blocks. Pad the last tile so
// that the WMMA loop can issue unconditional vector loads even at the tail.
__global__ void stage_qsa_window(const uint4* k, const uint4* v, uint4* sk, uint4* sv,
                                 int stride, int window, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst = blockIdx.y * window * 32 + i;
    const int src = blockIdx.y * stride * 32 + i;
    sk[dst] = i < count * 32 ? k[src] : uint4{};
    sv[dst] = i < count * 32 ? v[src] : uint4{};
}

void launch_qsa_prefill_windowed(const __half* q, const float* full, const __half* k, const __half* v,
                                 float* out, __half* stage_k, __half* stage_v, float* m, float* l,
                                 int T, int heads, int kv, int pos, int stride, int window, hipStream_t stream) {
    for (int start = 0; start < pos + T; start += window) {
        const int count = std::min(pos + T - start, window);
        stage_qsa_window<<<dim3(((count + 31) / 32) * 4, kv), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(k + size_t(start) * 256),
            reinterpret_cast<const uint4*>(v + size_t(start) * 256),
            reinterpret_cast<uint4*>(stage_k), reinterpret_cast<uint4*>(stage_v), stride, window, count);
        qsa_prefill_flash_wmma_kernel<true, true, true><<<dim3(heads / 4, (T + 15) / 16), 256, 0, stream>>>(
            q, full, stage_k, stage_v, out, T, heads, kv, 256, pos, window, 0.0625f, start, m, l);
    }
}

void launch_qsa_prefill_attn_gated(const __half* q_fp16, const float* q_full, const __half* k_cache, const __half* v_cache, float* out_f32, int T, int n_head, int n_kv, int hd, int pos0, int max_seq, float scale, hipStream_t stream, bool mix) {
    const int gqa = n_head / n_kv;
    if (T >= 16 && hd == 256) {
        if ((gqa & 3) == 0 && gqa >= 4) {
            auto launch = [&]<bool Mix>() {
                hipLaunchKernelGGL((qsa_prefill_flash_wmma_kernel<true, Mix>),
                                   dim3(n_head / 4, (T + 15) / 16), dim3(256), 0, stream,
                                   q_fp16, q_full, k_cache, v_cache, out_f32, T, n_head, n_kv, hd, pos0, max_seq, scale, 0, nullptr, nullptr);
            };
            if (mix) launch.template operator()<true>();
            else launch.template operator()<false>();
        } else {
            hipLaunchKernelGGL((qsa_prefill_flash_wmma_kernel<false>), dim3(n_head, (T + 63) / 64), dim3(256), 0, stream,
                               q_fp16, q_full, k_cache, v_cache, out_f32, T, n_head, n_kv, hd, pos0, max_seq, scale, 0, nullptr, nullptr);
        }
        return;
    }
    hipLaunchKernelGGL(qsa_prefill_attn_gated_kernel, dim3(n_kv, T), dim3(gqa * 32), 0, stream,
                       q_fp16, q_full, k_cache, v_cache, out_f32, T, n_head, n_kv, hd, pos0, max_seq, scale);
}

namespace {

__global__ void qsa_k_norm_rope_append_batch_devpos_kernel(
    const float* __restrict__ k_raw, const float* __restrict__ v_raw, const float* __restrict__ k_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int T, int n_kv, int hd, int n_rot, const int32_t* __restrict__ pos0_ptr, int max_seq, RopeParams rope, float eps) {
    const int kvh  = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const int pos = (*pos0_ptr) + t;
    const float* k_in = k_raw + (static_cast<size_t>(t) * n_kv + kvh) * hd;
    const float* v_in = v_raw + (static_cast<size_t>(t) * n_kv + kvh) * hd;
    __half* k_dst = k_cache + (static_cast<size_t>(kvh) * max_seq + pos) * hd;
    __half* v_dst = v_cache + (static_cast<size_t>(kvh) * max_seq + pos) * hd;
    rms_norm_neox_rope_row_batch(k_in, k_norm, k_dst, hd, n_rot, pos, rope, eps, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) v_dst[c] = __float2half(v_in[c]);
    }
}

__global__ void qsa_q_norm_rope_batch_devpos_kernel(
    const float* __restrict__ q_full, const float* __restrict__ q_norm, __half* __restrict__ q_out_fp16,
    int T, int n_head, int hd, int n_rot, const int32_t* __restrict__ pos0_ptr, RopeParams rope, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const float* in_row = q_full + (static_cast<size_t>(t) * n_head + h) * (2 * hd);
    __half* out_row = q_out_fp16 + (static_cast<size_t>(t) * n_head + h) * hd;
    rms_norm_neox_rope_row_batch(in_row, q_norm, out_row, hd, n_rot, (*pos0_ptr) + t, rope, eps, lane);
}

// 16-Split 8-KV-Tiled FlashDecoding for Speculative Verify (T <= 8):
// Grid (n_kv, T, kVerifyQsaSplits) = (2, 4, 16) = 128 blocks -> saturates all 64 CUs on R9700 at 2K..128K!
__global__ void qsa_verify_splitk_devpos_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_o, // [T, kVerifyQsaSplits, n_head, hd]
    float* __restrict__ part_m, // [T, kVerifyQsaSplits, n_head]
    float* __restrict__ part_l, // [T, kVerifyQsaSplits, n_head]
    int T, int n_head, int n_kv, int hd, const int32_t* __restrict__ pos0_ptr, int max_seq, float scale) {
    constexpr int kTileKV = 8;
    const int kvh   = blockIdx.x;
    const int tok   = blockIdx.y;
    const int split = blockIdx.z;
    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gqa   = n_head / n_kv;
    const int qh    = kvh * gqa + wave;
    const int seq_len = (*pos0_ptr) + tok + 1;

    const int chunk = (seq_len + kVerifyQsaSplits - 1) / kVerifyQsaSplits;
    const int s_beg = split * chunk;
    const int s_end = min(seq_len, s_beg + chunk);

    const size_t ml_idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + split) * n_head + qh;
    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(tok) * n_head + qh) * hd;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * hd;

    float q_reg[8], o_reg[8];
    const int vec_off = lane * 8;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __half2float(q_h[i]) * scale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x;

    for (int s0 = s_beg; s0 < s_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, s_end - s0);
        for (int idx = tid; idx < n_kv_tile * 64; idx += blockDim.x) {
            const int is_v  = idx & 1;
            const int v_idx = idx >> 1;
            const int ti    = v_idx >> 5;
            const int c     = v_idx & 31;
            if (is_v == 0) {
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(s0 + ti) * hd) + c);
            } else {
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(s0 + ti) * hd) + c);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);

            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    float* po = part_o + ml_idx * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) po[i] = o_reg[i];
    if (lane == 0) {
        part_m[ml_idx] = m;
        part_l[ml_idx] = l;
    }
}

// kT-Token KV-Shared 32-Split FlashDecoding for Speculative Verify (kT in {2, 3, 4, 6, 8}):
// Reads the entire KV cache ONCE across all kT draft tokens -> up to 8x LESS KV VRAM traffic!
// Grid (n_kv, kVerifyQsaSplits) = (2, 32) = 64 blocks (1:1 match for R9700's 64 CUs!)
template <int kT>
__global__ void qsa_verify_splitk_tN_devpos_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_o, // [kT, kVerifyQsaSplits, n_head, hd]
    float* __restrict__ part_m, // [kT, kVerifyQsaSplits, n_head]
    float* __restrict__ part_l, // [kT, kVerifyQsaSplits, n_head]
    int n_head, int n_kv, int hd, const int32_t* __restrict__ pos0_ptr, int max_seq, float scale) {
    constexpr int kTileKV = 8;
    const int kvh   = blockIdx.x;
    const int split = blockIdx.y;
    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gqa   = n_head / n_kv;
    const int qh    = kvh * gqa + wave;
    const int pos0  = *pos0_ptr;
    const int seq_len_max = pos0 + kT;

    const int chunk = (seq_len_max + kVerifyQsaSplits - 1) / kVerifyQsaSplits;
    const int s_beg = split * chunk;
    const int s_end = min(seq_len_max, s_beg + chunk);

    if (s_beg >= s_end) {
        if (lane == 0) {
            #pragma unroll
            for (int tok = 0; tok < kT; ++tok) {
                const size_t ml_idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + split) * n_head + qh;
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];

    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const int vec_off = lane * 8;

    float q_reg[kT][8];
    float o_reg[kT][8];
    float m[kT], l[kT];
    #pragma unroll
    for (int tok = 0; tok < kT; ++tok) {
        const __half* q_ptr = q_fp16 + (static_cast<size_t>(tok) * n_head + qh) * hd;
        const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
        const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[tok][i] = __half2float(q_h[i]) * scale;
            o_reg[tok][i] = 0.0f;
        }
        m[tok] = -1e30f;
        l[tok] = 0.0f;
    }

    const int tid = threadIdx.x;
    for (int s0 = s_beg; s0 < s_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, s_end - s0);
        for (int idx = tid; idx < n_kv_tile * 64; idx += blockDim.x) {
            const int vector = idx >> 1;
            const int ti = vector >> 5;
            const int c = vector & 31;
            if ((idx & 1) == 0) {
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(s0 + ti) * hd) + c);
            } else {
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(s0 + ti) * hd) + c);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const int k_pos = s0 + ti;
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            float kv[8], vv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv[i] = __half2float(k_h[i]);
                vv[i] = __half2float(v_h[i]);
            }

            #pragma unroll
            for (int tok = 0; tok < kT; ++tok) {
                if (k_pos <= pos0 + tok) {
                    float qk = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[tok][i], kv[i], qk);
                    const float score = wave32_sum(qk);
                    const float m_new = fmaxf(m[tok], score);
                    const float alpha = __expf(m[tok] - m_new);
                    const float p     = __expf(score - m_new);
                    l[tok] = l[tok] * alpha + p;
                    m[tok] = m_new;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_reg[tok][i] = fmaf(p, vv[i], o_reg[tok][i] * alpha);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tok = 0; tok < kT; ++tok) {
        const size_t ml_idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + split) * n_head + qh;
        float* po = part_o + ml_idx * hd + vec_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) po[i] = o_reg[tok][i];
        if (lane == 0) {
            part_m[ml_idx] = m[tok];
            part_l[ml_idx] = l[tok];
        }
    }
}

__global__ void qsa_verify_splitk_merge_gated_devpos_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ q_full,
    float* __restrict__ out_f32,
    int T, int n_head, int hd) {
    const int qh   = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;
    const int vec_off = lane * 8;

    // Keep one (m, l) pair per lane to reduce scalar register pressure.
    // Visit all 32 splits in the original order.
    static_assert(kVerifyQsaSplits == 32);
    const size_t own = (static_cast<size_t>(tok) * kVerifyQsaSplits + lane) * n_head + qh;
    const float own_m = part_m[own];
    const float own_l = part_l[own];
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < kVerifyQsaSplits; ++s) {
        const float ms = __shfl(own_m, s);
        const float ls = __shfl(own_l, s);
        if (ls > 0.0f) m_max = fmaxf(m_max, ms);
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < kVerifyQsaSplits; ++s) {
        const float ls_i = __shfl(own_l, s);
        const float ms_i = __shfl(own_m, s);
        if (ls_i > 0.0f) {
            const float sc = expf(ms_i - m_max);
            l_tot += ls_i * sc;
            const size_t idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + s) * n_head + qh;
            const float* po = part_o + idx * hd + vec_off;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(po[i], sc, acc[i]);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float* gate_ptr = q_full + (static_cast<size_t>(tok) * n_head + qh) * (2 * hd) + hd + vec_off;
    float* out_ptr = out_f32 + (static_cast<size_t>(tok) * n_head + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_ptr[i] = (acc[i] * inv_l) * sigmoid_f(gate_ptr[i]);
}

__global__ void qsa_prefill_decode_merge_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ q_full,
    float* __restrict__ out_f32,
    int T, int n_head, int hd) {
    const int qh   = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;
    const int vec_off = lane * 8;

    float m_max = -1e30f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float l_tot = 0.0f;
    constexpr int Splits = kQsaDecodeSplits;
    const size_t base = size_t(tok) * Splits * n_head + qh;
    // Decode merge order with two streaming passes over the split stats.
    #pragma nounroll
    for (int s = 0; s < Splits; ++s) {
        const float ms = part_m[base + size_t(s) * n_head];
        if (ms > m_max) m_max = ms;
    }
    #pragma nounroll
    for (int s = 0; s < Splits; ++s) {
        const size_t idx = base + size_t(s) * n_head;
        const float ls = part_l[idx];
        if (ls <= 0.0f) continue;
        const float sc = expf(part_m[idx] - m_max);
        l_tot += ls * sc;
        const float* po = part_o + idx * hd + vec_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(sc, po[i], acc[i]);
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float* gate_ptr = q_full + (static_cast<size_t>(tok) * n_head + qh) * (2 * hd) + hd + vec_off;
    float* out_ptr = out_f32 + (static_cast<size_t>(tok) * n_head + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_ptr[i] = (acc[i] * inv_l) * sigmoid_f(gate_ptr[i]);
}

} // namespace

void launch_qsa_k_norm_rope_append_batch_devpos(const float* k_raw, const float* v_raw, const float* k_norm, __half* k_cache, __half* v_cache, int T, int n_kv, int hd, int n_rot, const int32_t* pos0_ptr, int max_seq, RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_k_norm_rope_append_batch_devpos_kernel, dim3(n_kv, T), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_cache, v_cache, T, n_kv, hd, n_rot, pos0_ptr, max_seq, rope, eps);
}

void launch_qsa_q_norm_rope_batch_devpos(const float* q_full, const float* q_norm, __half* q_out_fp16, int T, int n_head, int hd, int n_rot, const int32_t* pos0_ptr, RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_q_norm_rope_batch_devpos_kernel, dim3(n_head, T), dim3(32), 0, stream,
                       q_full, q_norm, q_out_fp16, T, n_head, hd, n_rot, pos0_ptr, rope, eps);
}

void launch_qsa_verify_attn_gated_splitk_devpos(
    const __half* q_fp16, const float* q_full,
    const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, const int32_t* pos0_ptr, int max_seq,
    float scale, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    if (T == 2) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_kernel<2>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 3) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_kernel<3>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 4) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_kernel<4>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 6) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_kernel<6>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 8) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_kernel<8>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_cache, v_cache, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else {
        hipLaunchKernelGGL(qsa_verify_splitk_devpos_kernel, dim3(n_kv, T, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_cache, v_cache, part_o, part_m, part_l, T, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    }
    hipLaunchKernelGGL(qsa_verify_splitk_merge_gated_devpos_kernel, dim3(n_head, T), dim3(32), 0, stream,
                       part_o, part_m, part_l, q_full, out_f32, T, n_head, hd);
}

// Use decode's per-position split boundaries, including the short final split.
void launch_qsa_prefill_decode_order(
    const __half* q_fp16, const float* q_full, const __half* k_cache, const __half* v_cache,
    float* part_o, float* part_m, float* part_l, float* out_f32,
    int T, int n_head, int n_kv, int hd, const int32_t* pos0_ptr, int max_seq,
    float scale, hipStream_t stream) {
    constexpr int splits = kQsaDecodeSplits;
    static_assert(kVerifyQsaSplits == splits);
    hipLaunchKernelGGL(qsa_verify_splitk_devpos_kernel,
                       dim3(n_kv, T, splits), dim3((n_head / n_kv) * 32), 0, stream,
                       q_fp16, k_cache, v_cache, part_o, part_m, part_l, T, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    hipLaunchKernelGGL(qsa_prefill_decode_merge_kernel,
                       dim3(n_head, T), dim3(32), 0, stream,
                       part_o, part_m, part_l, q_full, out_f32, T, n_head, hd);
}

void launch_router_top10_batch(const float* logits, int32_t* ids_out, float* weights_out, int T, int n_expert, int k, hipStream_t stream) {
    hipLaunchKernelGGL(router_top10_batch_kernel, dim3(T), dim3(32), 0, stream, logits, ids_out, weights_out, T, n_expert, k);
}

void launch_shared_gate_scale_batch(const float* x, const float* w_ginp, float* shared_inout, int T, int H, hipStream_t stream) {
    hipLaunchKernelGGL(shared_gate_scale_batch_kernel, dim3(T), dim3(256), 0, stream, x, w_ginp, shared_inout, T, H);
}

template <typename F>
inline void dispatch_moe_stage1_types(TensorType gate, TensorType up, F&& f) {
    if (gate == TensorType::IQ4_XS && up == TensorType::IQ4_XS) f(std::integral_constant<TensorType, TensorType::IQ4_XS>{}, std::integral_constant<TensorType, TensorType::IQ4_XS>{});
    if (gate == TensorType::Q4_K && up == TensorType::Q4_K) f(std::integral_constant<TensorType, TensorType::Q4_K>{}, std::integral_constant<TensorType, TensorType::Q4_K>{});
    if (gate == TensorType::Q4_K && up == TensorType::Q5_K) f(std::integral_constant<TensorType, TensorType::Q4_K>{}, std::integral_constant<TensorType, TensorType::Q5_K>{});
    if (gate == TensorType::Q4_K && up == TensorType::Q6_K) f(std::integral_constant<TensorType, TensorType::Q4_K>{}, std::integral_constant<TensorType, TensorType::Q6_K>{});
    if (gate == TensorType::Q5_K && up == TensorType::Q4_K) f(std::integral_constant<TensorType, TensorType::Q5_K>{}, std::integral_constant<TensorType, TensorType::Q4_K>{});
    if (gate == TensorType::Q5_K && up == TensorType::Q5_K) f(std::integral_constant<TensorType, TensorType::Q5_K>{}, std::integral_constant<TensorType, TensorType::Q5_K>{});
    if (gate == TensorType::Q5_K && up == TensorType::Q6_K) f(std::integral_constant<TensorType, TensorType::Q5_K>{}, std::integral_constant<TensorType, TensorType::Q6_K>{});
    if (gate == TensorType::Q6_K && up == TensorType::Q4_K) f(std::integral_constant<TensorType, TensorType::Q6_K>{}, std::integral_constant<TensorType, TensorType::Q4_K>{});
    if (gate == TensorType::Q6_K && up == TensorType::Q5_K) f(std::integral_constant<TensorType, TensorType::Q6_K>{}, std::integral_constant<TensorType, TensorType::Q5_K>{});
    if (gate == TensorType::Q6_K && up == TensorType::Q6_K) f(std::integral_constant<TensorType, TensorType::Q6_K>{}, std::integral_constant<TensorType, TensorType::Q6_K>{});
}

template <typename F>
inline void dispatch_moe_down_type(TensorType down, F&& f) {
    if (down == TensorType::Q5_1) f(std::integral_constant<TensorType, TensorType::Q5_1>{});
    if (down == TensorType::Q8_0) f(std::integral_constant<TensorType, TensorType::Q8_0>{});
    if (down == TensorType::Q4_K) f(std::integral_constant<TensorType, TensorType::Q4_K>{});
    if (down == TensorType::Q5_K) f(std::integral_constant<TensorType, TensorType::Q5_K>{});
    if (down == TensorType::Q6_K) f(std::integral_constant<TensorType, TensorType::Q6_K>{});
}

void launch_grouped_moe_experts(
    TensorType gate_type, const void* const* gate_ptrs,
    TensorType up_type,   const void* const* up_ptrs,
    TensorType down_type, const void* const* down_ptrs,
    const int32_t* group_offsets, const int32_t* pair_tok_idx, const float* pair_weights,
    const MoeWmmaTask* wmma_tasks, int n_wmma_tasks,
    const MoeWmmaPairTask* pair_tasks, int n_pair_tasks, int wmma_min_m,
    const __half* X_fp16, float* inter_buf, float* out_accum_f32,
    int n_active, int H, int FFN, hipStream_t stream,
    const int32_t* pair_router_slot, float* slot_scratch, int n_tokens, int top_k) {
    if (n_active <= 0) return;

    const bool ordered_accum = []() {
        const char* e = std::getenv("UKA_GGUF_PF_ORDERED");
        return e && e[0] != '0';
    }();
    if (ordered_accum) {
        dim3 ordered_block(kWaves * 32);
        dim3 ordered_grid1((FFN + kWaves - 1) / kWaves, n_active);
        dispatch_moe_stage1_types(gate_type, up_type, [&](auto gt, auto ut) {
            constexpr TensorType GT = decltype(gt)::value;
            constexpr TensorType UT = decltype(ut)::value;
            hipLaunchKernelGGL((grouped_moe_stage1_ordered_kernel<GT, UT>), ordered_grid1, ordered_block, 0, stream,
                               gate_ptrs, up_ptrs, group_offsets, pair_tok_idx, X_fp16, inter_buf, n_active, H, FFN);
        });
        dim3 ordered_grid2((H + kWaves - 1) / kWaves, 1);
        dispatch_moe_down_type(down_type, [&](auto dt) {
            constexpr TensorType DT = decltype(dt)::value;
            hipLaunchKernelGGL((grouped_moe_stage2_ordered_kernel<DT>), ordered_grid2, ordered_block, 0, stream,
                               down_ptrs, group_offsets, pair_tok_idx, pair_weights, inter_buf,
                               out_accum_f32, n_active, H, FFN);
        });
        return;
    }

    const bool s1_iq4_mixed = (gate_type == TensorType::IQ4_XS || up_type == TensorType::IQ4_XS) && gate_type != up_type;
    const bool s1_q45_ok = !s1_iq4_mixed &&
                           ((gate_type == TensorType::Q4_K || gate_type == TensorType::Q5_K || gate_type == TensorType::IQ4_XS) &&
                            (up_type   == TensorType::Q4_K || up_type   == TensorType::Q5_K || up_type   == TensorType::IQ4_XS));
    const bool use_wmma_s1 = (n_wmma_tasks > 0 && s1_q45_ok);
    const bool use_packed_s1 = (n_pair_tasks > 0 && s1_q45_ok);
    const int s1_max_m = (use_wmma_s1 || use_packed_s1) ? wmma_min_m : 1000000;
    if (use_wmma_s1) {
        dim3 block_w(256);
        dim3 grid_w((FFN + 63) / 64, n_wmma_tasks);
        if (gate_type == TensorType::IQ4_XS && up_type == TensorType::IQ4_XS) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_kernel<TensorType::IQ4_XS, TensorType::IQ4_XS>), grid_w, block_w, 0, stream,
                               gate_ptrs, up_ptrs, wmma_tasks, pair_tok_idx, X_fp16, inter_buf, n_wmma_tasks, H, FFN);
        } else if (gate_type == TensorType::Q4_K && up_type == TensorType::Q4_K) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_kernel<TensorType::Q4_K, TensorType::Q4_K>), grid_w, block_w, 0, stream,
                               gate_ptrs, up_ptrs, wmma_tasks, pair_tok_idx, X_fp16, inter_buf, n_wmma_tasks, H, FFN);
        } else if (gate_type == TensorType::Q5_K && up_type == TensorType::Q5_K) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_kernel<TensorType::Q5_K, TensorType::Q5_K>), grid_w, block_w, 0, stream,
                               gate_ptrs, up_ptrs, wmma_tasks, pair_tok_idx, X_fp16, inter_buf, n_wmma_tasks, H, FFN);
        } else if (gate_type == TensorType::Q5_K) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_kernel<TensorType::Q5_K, TensorType::Q4_K>), grid_w, block_w, 0, stream,
                               gate_ptrs, up_ptrs, wmma_tasks, pair_tok_idx, X_fp16, inter_buf, n_wmma_tasks, H, FFN);
        } else {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_kernel<TensorType::Q4_K, TensorType::Q5_K>), grid_w, block_w, 0, stream,
                               gate_ptrs, up_ptrs, wmma_tasks, pair_tok_idx, X_fp16, inter_buf, n_wmma_tasks, H, FFN);
        }
    }
    if (use_packed_s1) {
        dim3 block_w(256);
        dim3 grid_pw((FFN + 63) / 64, n_pair_tasks);
        if (gate_type == TensorType::IQ4_XS && up_type == TensorType::IQ4_XS) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_packed_kernel<TensorType::IQ4_XS, TensorType::IQ4_XS>), grid_pw, block_w, 0, stream,
                               gate_ptrs, up_ptrs, pair_tasks, pair_tok_idx, X_fp16, inter_buf, n_pair_tasks, H, FFN);
        } else if (gate_type == TensorType::Q4_K && up_type == TensorType::Q4_K) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_packed_kernel<TensorType::Q4_K, TensorType::Q4_K>), grid_pw, block_w, 0, stream,
                               gate_ptrs, up_ptrs, pair_tasks, pair_tok_idx, X_fp16, inter_buf, n_pair_tasks, H, FFN);
        } else if (gate_type == TensorType::Q5_K && up_type == TensorType::Q5_K) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_packed_kernel<TensorType::Q5_K, TensorType::Q5_K>), grid_pw, block_w, 0, stream,
                               gate_ptrs, up_ptrs, pair_tasks, pair_tok_idx, X_fp16, inter_buf, n_pair_tasks, H, FFN);
        } else if (gate_type == TensorType::Q5_K) {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_packed_kernel<TensorType::Q5_K, TensorType::Q4_K>), grid_pw, block_w, 0, stream,
                               gate_ptrs, up_ptrs, pair_tasks, pair_tok_idx, X_fp16, inter_buf, n_pair_tasks, H, FFN);
        } else {
            hipLaunchKernelGGL((grouped_moe_stage1_wmma_q4k_packed_kernel<TensorType::Q4_K, TensorType::Q5_K>), grid_pw, block_w, 0, stream,
                               gate_ptrs, up_ptrs, pair_tasks, pair_tok_idx, X_fp16, inter_buf, n_pair_tasks, H, FFN);
        }
    }

    dim3 block(kWaves * 32);
    dim3 grid1((FFN + kWaves - 1) / kWaves, n_active);
    dispatch_moe_stage1_types(gate_type, up_type, [&](auto gt, auto ut) {
        constexpr TensorType GT = decltype(gt)::value;
        constexpr TensorType UT = decltype(ut)::value;
        hipLaunchKernelGGL((grouped_moe_stage1_kernel<GT, UT>), grid1, block, 0, stream,
                           gate_ptrs, up_ptrs, group_offsets, pair_tok_idx, X_fp16, inter_buf, n_active, H, FFN, s1_max_m);
    });

    // The engine supplies slot buffers only when Stage 2 WMMA is enabled and eligible.
    const bool use_slot_reduce = pair_router_slot && slot_scratch && n_tokens > 0 && top_k > 0;
    const bool s2_k_ok = use_slot_reduce &&
                         (down_type == TensorType::Q5_K || down_type == TensorType::Q6_K) && (FFN % 256 == 0);
    const bool use_wmma_s2 = (n_wmma_tasks > 0 && (moe_wmma_stage2_type(down_type) || s2_k_ok));
    const bool use_packed_s2 = (n_pair_tasks > 0 && moe_wmma_stage2_type(down_type));
    const int s2_max_m = (use_wmma_s2 || use_packed_s2) ? wmma_min_m : 1000000;
    if (use_wmma_s2) {
        dim3 block_w(256);
        dim3 grid_w((H + 63) / 64, n_wmma_tasks);
        if (down_type == TensorType::Q5_1) {
            hipLaunchKernelGGL((grouped_moe_stage2_wmma_kernel<TensorType::Q5_1>), grid_w, block_w, 0, stream,
                               down_ptrs, wmma_tasks, pair_tok_idx, pair_weights, inter_buf, out_accum_f32,
                               pair_router_slot, use_slot_reduce ? slot_scratch : nullptr, n_tokens, n_wmma_tasks, H, FFN);
        } else if (down_type == TensorType::Q8_0) {
            hipLaunchKernelGGL((grouped_moe_stage2_wmma_kernel<TensorType::Q8_0>), grid_w, block_w, 0, stream,
                               down_ptrs, wmma_tasks, pair_tok_idx, pair_weights, inter_buf, out_accum_f32,
                               pair_router_slot, use_slot_reduce ? slot_scratch : nullptr, n_tokens, n_wmma_tasks, H, FFN);
        } else if (down_type == TensorType::Q5_K) {
            hipLaunchKernelGGL((grouped_moe_stage2_wmma_k_kernel<TensorType::Q5_K>), dim3((H + 63) / 64, n_wmma_tasks), block_w, 0, stream,
                               down_ptrs, wmma_tasks, pair_tok_idx, pair_weights, inter_buf,
                               pair_router_slot, slot_scratch, n_tokens, n_wmma_tasks, H, FFN);
        } else {
            hipLaunchKernelGGL((grouped_moe_stage2_wmma_k_kernel<TensorType::Q6_K>), dim3((H + 63) / 64, n_wmma_tasks), block_w, 0, stream,
                               down_ptrs, wmma_tasks, pair_tok_idx, pair_weights, inter_buf,
                               pair_router_slot, slot_scratch, n_tokens, n_wmma_tasks, H, FFN);
        }
    }
    if (use_packed_s2) {
        dim3 block_w(256);
        dim3 grid_pw((H + 63) / 64, n_pair_tasks);
        if (down_type == TensorType::Q5_1) {
            hipLaunchKernelGGL((grouped_moe_stage2_wmma_packed_kernel<TensorType::Q5_1>), grid_pw, block_w, 0, stream,
                               down_ptrs, pair_tasks, pair_tok_idx, pair_weights, inter_buf, out_accum_f32,
                               pair_router_slot, use_slot_reduce ? slot_scratch : nullptr, n_tokens, n_pair_tasks, H, FFN);
        } else {
            hipLaunchKernelGGL((grouped_moe_stage2_wmma_packed_kernel<TensorType::Q8_0>), grid_pw, block_w, 0, stream,
                               down_ptrs, pair_tasks, pair_tok_idx, pair_weights, inter_buf, out_accum_f32,
                               pair_router_slot, use_slot_reduce ? slot_scratch : nullptr, n_tokens, n_pair_tasks, H, FFN);
        }
    }

    dim3 grid2((H + kWaves - 1) / kWaves, n_active);
    dispatch_moe_down_type(down_type, [&](auto dt) {
        constexpr TensorType DT = decltype(dt)::value;
        hipLaunchKernelGGL((grouped_moe_stage2_kernel<DT>), grid2, block, 0, stream,
                           down_ptrs, group_offsets, pair_tok_idx, pair_weights, inter_buf, out_accum_f32,
                           pair_router_slot, use_slot_reduce ? slot_scratch : nullptr, n_tokens, n_active, H, FFN, s2_max_m);
    });
    if (use_slot_reduce) {
        hipLaunchKernelGGL(grouped_moe_slot_reduce_kernel, dim3((H + 255) / 256, n_tokens), dim3(256), 0, stream,
                           slot_scratch, out_accum_f32, n_tokens, H, top_k);
    }
}

void launch_add_fp32_to_fp32(float* dst, const float* src, int n, hipStream_t stream) {
    hipLaunchKernelGGL(add_f32_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, dst, src, n);
}

void launch_f32_to_fp16_batch(const float* src, __half* dst, int n, hipStream_t stream) {
    hipLaunchKernelGGL(f32_to_fp16_batch_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, src, dst, n);
}

void launch_f32_to_q8_32_batch(const float* src, int8_t* dst_q, __half* dst_sc, int n, hipStream_t stream) {
    hipLaunchKernelGGL(f32_to_q8_32_batch_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, src, dst_q, dst_sc, n);
}

void launch_q8_32_add_to_fp32(float* dst, const int8_t* src_q, const __half* src_sc, int n, hipStream_t stream) {
    const int n8 = (n + 7) >> 3;
    hipLaunchKernelGGL(q8_32_add_to_fp32_kernel, dim3((n8 + 255) / 256), dim3(256), 0, stream, dst, src_q, src_sc, n);
}

// ============================================================================
// Fused T in {2, 3, 4, 6, 8} Speculative Verify Kernels (eliminates ~450 barriers + gate VRAM!)
// ============================================================================

namespace {

template <int kT>
__device__ __forceinline__ void dot_uka_q8_tN_w32(
    const int8_t* __restrict__ w_qs_row,
    const uint16_t* __restrict__ w_sc_row,
    const float* __restrict__ X,
    int K, int lane, float out[kT]) {
    const int nb = K >> 5;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;
    float acc[kT];
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) acc[ti] = 0.0f;
    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const uint4 raw = *reinterpret_cast<const uint4*>(w_qs_row + base_k);
        const float d   = fp16_to_f32(w_sc_row[b]);
        const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
        float w[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = d * float(q[i]);
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            const float* xt = X + static_cast<size_t>(ti) * K + base_k;
            const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
            float s = 0.0f;
            s = fmaf(w[ 0], x0.x, s); s = fmaf(w[ 1], x0.y, s); s = fmaf(w[ 2], x0.z, s); s = fmaf(w[ 3], x0.w, s);
            s = fmaf(w[ 4], x1.x, s); s = fmaf(w[ 5], x1.y, s); s = fmaf(w[ 6], x1.z, s); s = fmaf(w[ 7], x1.w, s);
            s = fmaf(w[ 8], x2.x, s); s = fmaf(w[ 9], x2.y, s); s = fmaf(w[10], x2.z, s); s = fmaf(w[11], x2.w, s);
            s = fmaf(w[12], x3.x, s); s = fmaf(w[13], x3.y, s); s = fmaf(w[14], x3.z, s); s = fmaf(w[15], x3.w, s);
            acc[ti] += s;
        }
    }
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) out[ti] = wave32_sum(acc[ti]);
}

template <int kT>
__global__ void hc_down_silu_inject_uka_q8_tN_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ W_inj,
    const float* __restrict__ X, // [kT, hc_dim]
    float* __restrict__ lo_out,  // [kT, hc_lr]
    float* __restrict__ inj_out, // [kT, hc]
    int hc_lr, int hc_dim, int hc, float inv_hc) {
    __shared__ float s_w[kT][8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (row < hc_lr) {
        const int nb = hc_dim >> 5;
        const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * hc_dim;
        const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
        const int blk_sub = lane >> 1;
        const int half_b  = (lane & 1) << 4;
        float acc[kT];
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) acc[ti] = 0.0f;
        for (int b = wave * 16 + blk_sub; b < nb; b += 128) {
            const int base_k = (b << 5) + half_b;
            const uint4 raw = *reinterpret_cast<const uint4*>(w_qs_row + base_k);
            const float d   = fp16_to_f32(w_sc_row[b]);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            float w[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = d * float(q[i]);
            #pragma unroll
            for (int ti = 0; ti < kT; ++ti) {
                const float* xt = X + static_cast<size_t>(ti) * hc_dim + base_k;
                const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
                float s = 0.0f;
                s = fmaf(w[ 0], x0.x, s); s = fmaf(w[ 1], x0.y, s); s = fmaf(w[ 2], x0.z, s); s = fmaf(w[ 3], x0.w, s);
                s = fmaf(w[ 4], x1.x, s); s = fmaf(w[ 5], x1.y, s); s = fmaf(w[ 6], x1.z, s); s = fmaf(w[ 7], x1.w, s);
                s = fmaf(w[ 8], x2.x, s); s = fmaf(w[ 9], x2.y, s); s = fmaf(w[10], x2.z, s); s = fmaf(w[11], x2.w, s);
                s = fmaf(w[12], x3.x, s); s = fmaf(w[13], x3.y, s); s = fmaf(w[14], x3.z, s); s = fmaf(w[15], x3.w, s);
                acc[ti] += s;
            }
        }
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            float v = wave32_sum(acc[ti]);
            if (lane == 0) s_w[ti][wave] = v;
        }
        __syncthreads();
        if (wave < kT) {
            float v = wave32_sum((lane < 8) ? s_w[wave][lane] : 0.0f);
            if (lane == 0) lo_out[static_cast<size_t>(wave) * hc_lr + row] = silu_f(v * inv_hc);
        }
    } else if (W_inj != nullptr) {
        const int c = row - hc_lr;
        if (c >= hc) return;
        const int K4 = hc_dim >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(W_inj + static_cast<size_t>(c) * hc_dim);
        float acc[kT];
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) acc[ti] = 0.0f;
        for (int k = tid; k < K4; k += 256) {
            const float4 wv = r4[k];
            #pragma unroll
            for (int ti = 0; ti < kT; ++ti) {
                const float4 vt = reinterpret_cast<const float4*>(X + static_cast<size_t>(ti) * hc_dim)[k];
                acc[ti] = fmaf(wv.x, vt.x, fmaf(wv.y, vt.y, fmaf(wv.z, vt.z, fmaf(wv.w, vt.w, acc[ti]))));
            }
        }
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            float v = wave32_sum(acc[ti]);
            if (lane == 0) s_w[ti][wave] = v;
        }
        __syncthreads();
        if (wave < kT) {
            float v = wave32_sum((lane < 8) ? s_w[wave][lane] : 0.0f);
            if (lane == 0) inj_out[static_cast<size_t>(wave) * hc + c] = v;
        }
    }
}

template <int kT>
__global__ void hc_up_pre_gated_uka_q8_tN_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ lo,   // [kT, hc_lr]
    const float* __restrict__ xn,   // [kT, hc * H]
    float* __restrict__ mixed_out,  // [kT, H]
    int H, int hc, int hc_lr) {
    const int d    = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (d >= H) return;

    const int nb = hc_lr >> 5;
    const int hc_dim = H * hc;
    float sum[kT];
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) sum[ti] = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            const size_t row = static_cast<size_t>(c) * H + d;
            float g[kT];
            dot_uka_q8_tN_w32<kT>(W_qs + row * hc_lr, W_sc + row * nb, lo, hc_lr, lane, g);
            if (lane == 0) {
                #pragma unroll
                for (int ti = 0; ti < kT; ++ti) {
                    sum[ti] = fmaf(xn[static_cast<size_t>(ti) * hc_dim + row], sigmoid_f(g[ti]), sum[ti]);
                }
            }
        }
    }
    if (lane == 0) {
        const float inv_hc = 1.0f / float(hc);
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) mixed_out[static_cast<size_t>(ti) * H + d] = sum[ti] * inv_hc;
    }
}

template <int kT>
__global__ void gemm_uka_q8_pair_tN_kernel(
    const int8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_sc, float* __restrict__ Y0, int N0,
    const int8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_sc, float* __restrict__ Y1, int N1,
    const float* __restrict__ X, int K) {
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 5;
    float v[kT];
    if (row < N0) {
        dot_uka_q8_tN_w32<kT>(W0_qs + static_cast<size_t>(row) * K, W0_sc + static_cast<size_t>(row) * nb, X, K, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int ti = 0; ti < kT; ++ti) Y0[static_cast<size_t>(ti) * N0 + row] = v[ti];
        }
    } else {
        const int r1 = row - N0;
        if (r1 < N1) {
            dot_uka_q8_tN_w32<kT>(W1_qs + static_cast<size_t>(r1) * K, W1_sc + static_cast<size_t>(r1) * nb, X, K, lane, v);
            if (lane == 0) {
                #pragma unroll
                for (int ti = 0; ti < kT; ++ti) Y1[static_cast<size_t>(ti) * N1 + r1] = v[ti];
            }
        }
    }
}

template <int kT>
__global__ void gemm_uka_q8_triple_tN_kernel(
    const int8_t* __restrict__ W0_qs, const uint16_t* __restrict__ W0_sc, float* __restrict__ Y0, int N0,
    const int8_t* __restrict__ W1_qs, const uint16_t* __restrict__ W1_sc, float* __restrict__ Y1, int N1,
    const int8_t* __restrict__ W2_qs, const uint16_t* __restrict__ W2_sc, float* __restrict__ Y2, int N2,
    const float* __restrict__ X, int K) {
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 5;
    float v[kT];
    if (row < N0) {
        dot_uka_q8_tN_w32<kT>(W0_qs + static_cast<size_t>(row) * K, W0_sc + static_cast<size_t>(row) * nb, X, K, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int ti = 0; ti < kT; ++ti) Y0[static_cast<size_t>(ti) * N0 + row] = v[ti];
        }
    } else if (row < N0 + N1) {
        const int r1 = row - N0;
        dot_uka_q8_tN_w32<kT>(W1_qs + static_cast<size_t>(r1) * K, W1_sc + static_cast<size_t>(r1) * nb, X, K, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int ti = 0; ti < kT; ++ti) Y1[static_cast<size_t>(ti) * N1 + r1] = v[ti];
        }
    } else {
        const int r2 = row - N0 - N1;
        if (r2 < N2) {
            dot_uka_q8_tN_w32<kT>(W2_qs + static_cast<size_t>(r2) * K, W2_sc + static_cast<size_t>(r2) * nb, X, K, lane, v);
            if (lane == 0) {
                #pragma unroll
                for (int ti = 0; ti < kT; ++ti) Y2[static_cast<size_t>(ti) * N2 + r2] = v[ti];
            }
        }
    }
}

template <int kT>
__global__ void shared_gate_up_swiglu_uka_q8_exact_tN_kernel(
    const int8_t* __restrict__ Wg_qs, const uint16_t* __restrict__ Wg_sc,
    const int8_t* __restrict__ Wu_qs, const uint16_t* __restrict__ Wu_sc,
    const float* __restrict__ X, float* __restrict__ out, int FFN, int H) {
    // Row results are bitwise identical to repeated single-row
    // shared_gate_up_swiglu_uka_q8_kernel calls: integer q*x products are
    // accumulated first and each 32-wide block is scaled with fmaf(d, s, acc).
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= FFN) return;
    const int nb = H >> 5;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;
    const int8_t* wg_row = Wg_qs + static_cast<size_t>(row) * H;
    const int8_t* wu_row = Wu_qs + static_cast<size_t>(row) * H;
    const uint16_t* sg_row = Wg_sc + static_cast<size_t>(row) * nb;
    const uint16_t* su_row = Wu_sc + static_cast<size_t>(row) * nb;
    float gacc[kT], uacc[kT];
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) { gacc[ti] = 0.0f; uacc[ti] = 0.0f; }
    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const uint4 rawg = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(wg_row + base_k));
        const uint4 rawu = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(wu_row + base_k));
        const float dg = fp16_to_f32(sg_row[b]);
        const float du = fp16_to_f32(su_row[b]);
        const int8_t* qg = reinterpret_cast<const int8_t*>(&rawg);
        const int8_t* qu = reinterpret_cast<const int8_t*>(&rawu);
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            const float* xt = X + static_cast<size_t>(ti) * H + base_k;
            const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
            float sg = 0.0f, su = 0.0f;
            sg = fmaf(float(qg[ 0]), x0.x, sg); sg = fmaf(float(qg[ 1]), x0.y, sg);
            sg = fmaf(float(qg[ 2]), x0.z, sg); sg = fmaf(float(qg[ 3]), x0.w, sg);
            sg = fmaf(float(qg[ 4]), x1.x, sg); sg = fmaf(float(qg[ 5]), x1.y, sg);
            sg = fmaf(float(qg[ 6]), x1.z, sg); sg = fmaf(float(qg[ 7]), x1.w, sg);
            sg = fmaf(float(qg[ 8]), x2.x, sg); sg = fmaf(float(qg[ 9]), x2.y, sg);
            sg = fmaf(float(qg[10]), x2.z, sg); sg = fmaf(float(qg[11]), x2.w, sg);
            sg = fmaf(float(qg[12]), x3.x, sg); sg = fmaf(float(qg[13]), x3.y, sg);
            sg = fmaf(float(qg[14]), x3.z, sg); sg = fmaf(float(qg[15]), x3.w, sg);
            su = fmaf(float(qu[ 0]), x0.x, su); su = fmaf(float(qu[ 1]), x0.y, su);
            su = fmaf(float(qu[ 2]), x0.z, su); su = fmaf(float(qu[ 3]), x0.w, su);
            su = fmaf(float(qu[ 4]), x1.x, su); su = fmaf(float(qu[ 5]), x1.y, su);
            su = fmaf(float(qu[ 6]), x1.z, su); su = fmaf(float(qu[ 7]), x1.w, su);
            su = fmaf(float(qu[ 8]), x2.x, su); su = fmaf(float(qu[ 9]), x2.y, su);
            su = fmaf(float(qu[10]), x2.z, su); su = fmaf(float(qu[11]), x2.w, su);
            su = fmaf(float(qu[12]), x3.x, su); su = fmaf(float(qu[13]), x3.y, su);
            su = fmaf(float(qu[14]), x3.z, su); su = fmaf(float(qu[15]), x3.w, su);
            gacc[ti] = fmaf(dg, sg, gacc[ti]);
            uacc[ti] = fmaf(du, su, uacc[ti]);
        }
    }
    #pragma unroll
    for (int ti = 0; ti < kT; ++ti) {
        const float g = wave32_sum(gacc[ti]);
        const float u = wave32_sum(uacc[ti]);
        if (lane == 0) out[static_cast<size_t>(ti) * FFN + row] = silu_f(g) * u;
    }
}

template <int kT>
__global__ void shared_gate_up_swiglu_uka_q8_tN_kernel(
    const int8_t* __restrict__ Wg_qs, const uint16_t* __restrict__ Wg_sc,
    const int8_t* __restrict__ Wu_qs, const uint16_t* __restrict__ Wu_sc,
    const float* __restrict__ X, float* __restrict__ out, int FFN, int H) {
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= FFN) return;
    const int nb = H >> 5;
    float g[kT], u[kT];
    dot_uka_q8_tN_w32<kT>(Wg_qs + static_cast<size_t>(row) * H, Wg_sc + static_cast<size_t>(row) * nb, X, H, lane, g);
    dot_uka_q8_tN_w32<kT>(Wu_qs + static_cast<size_t>(row) * H, Wu_sc + static_cast<size_t>(row) * nb, X, H, lane, u);
    if (lane == 0) {
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) out[static_cast<size_t>(ti) * FFN + row] = silu_f(g[ti]) * u[ti];
    }
}

} // namespace

#define UKA_DISPATCH_TN(T_VAL, KERN, GRID, BLK, STRM, ...) do { \
    if ((T_VAL) == 2)      hipLaunchKernelGGL((KERN<2>), GRID, BLK, 0, STRM, __VA_ARGS__); \
    else if ((T_VAL) == 3) hipLaunchKernelGGL((KERN<3>), GRID, BLK, 0, STRM, __VA_ARGS__); \
    else if ((T_VAL) == 4) hipLaunchKernelGGL((KERN<4>), GRID, BLK, 0, STRM, __VA_ARGS__); \
    else if ((T_VAL) == 6) hipLaunchKernelGGL((KERN<6>), GRID, BLK, 0, STRM, __VA_ARGS__); \
    else if ((T_VAL) == 8) hipLaunchKernelGGL((KERN<8>), GRID, BLK, 0, STRM, __VA_ARGS__); \
    else if ((T_VAL) == 12) hipLaunchKernelGGL((KERN<12>), GRID, BLK, 0, STRM, __VA_ARGS__); \
    else if ((T_VAL) == 16) hipLaunchKernelGGL((KERN<16>), GRID, BLK, 0, STRM, __VA_ARGS__); \
} while (0)

void launch_hc_down_silu_inject_uka_q8_tN(
    const void* W_down_uka_q8, const float* W_inject_f32,
    const float* xn_f32, float* lo_out, float* inject_out,
    int T, int hc_lr, int hc_dim, int hc, hipStream_t stream) {
    const int8_t* wq = static_cast<const int8_t*>(W_down_uka_q8);
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(hc_lr) * hc_dim);
    const int n_blocks = W_inject_f32 ? (hc_lr + hc) : hc_lr;
    UKA_DISPATCH_TN(T, hc_down_silu_inject_uka_q8_tN_kernel, dim3(n_blocks), dim3(256), stream,
                    wq, ws, W_inject_f32, xn_f32, lo_out, inject_out, hc_lr, hc_dim, hc, 1.0f / float(hc));
}

void launch_hc_up_pre_gated_uka_q8_tN(
    const void* W_up_uka_q8, const float* lo, const float* xn, float* mixed_out,
    int T, int H, int hc, int hc_lr, hipStream_t stream) {
    const int8_t* wq = static_cast<const int8_t*>(W_up_uka_q8);
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(H) * hc * hc_lr);
    UKA_DISPATCH_TN(T, hc_up_pre_gated_uka_q8_tN_kernel, dim3((H + 7) / 8), dim3(256), stream,
                    wq, ws, lo, xn, mixed_out, H, hc, hc_lr);
}

void launch_gemm_uka_q8_pair_tN(
    const void* W0, float* Y0, int N0,
    const void* W1, float* Y1, int N1,
    const float* X, int T, int K, hipStream_t stream) {
    const int8_t* w0q = static_cast<const int8_t*>(W0);
    const uint16_t* w0s = reinterpret_cast<const uint16_t*>(w0q + static_cast<size_t>(N0) * K);
    const int8_t* w1q = static_cast<const int8_t*>(W1);
    const uint16_t* w1s = reinterpret_cast<const uint16_t*>(w1q + static_cast<size_t>(N1) * K);
    UKA_DISPATCH_TN(T, gemm_uka_q8_pair_tN_kernel, dim3((N0 + N1 + 7) / 8), dim3(256), stream,
                    w0q, w0s, Y0, N0, w1q, w1s, Y1, N1, X, K);
}

void launch_gemm_uka_q8_triple_tN(
    const void* W0, float* Y0, int N0,
    const void* W1, float* Y1, int N1,
    const void* W2, float* Y2, int N2,
    const float* X, int T, int K, hipStream_t stream) {
    const int8_t* w0q = static_cast<const int8_t*>(W0);
    const uint16_t* w0s = reinterpret_cast<const uint16_t*>(w0q + static_cast<size_t>(N0) * K);
    const int8_t* w1q = static_cast<const int8_t*>(W1);
    const uint16_t* w1s = reinterpret_cast<const uint16_t*>(w1q + static_cast<size_t>(N1) * K);
    const int8_t* w2q = static_cast<const int8_t*>(W2);
    const uint16_t* w2s = reinterpret_cast<const uint16_t*>(w2q + static_cast<size_t>(N2) * K);
    UKA_DISPATCH_TN(T, gemm_uka_q8_triple_tN_kernel, dim3((N0 + N1 + N2 + 7) / 8), dim3(256), stream,
                    w0q, w0s, Y0, N0, w1q, w1s, Y1, N1, w2q, w2s, Y2, N2, X, K);
}

void launch_shared_gate_up_swiglu_uka_q8_exact_tN(
    const void* W_gate_uka_q8, const void* W_up_uka_q8,
    const float* X, float* out, int T, int FFN, int H, hipStream_t stream) {
    const int8_t* wgq = static_cast<const int8_t*>(W_gate_uka_q8);
    const uint16_t* wgs = reinterpret_cast<const uint16_t*>(wgq + static_cast<size_t>(FFN) * H);
    const int8_t* wuq = static_cast<const int8_t*>(W_up_uka_q8);
    const uint16_t* wus = reinterpret_cast<const uint16_t*>(wuq + static_cast<size_t>(FFN) * H);
    const auto launch = [&]<int Rows>() {
        shared_gate_up_swiglu_uka_q8_exact_tN_kernel<Rows><<<dim3((FFN + 7) / 8), 256, 0, stream>>>(
            wgq, wgs, wuq, wus, X, out, FFN, H);
    };
    switch (T) {
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
        case 9: launch.template operator()<9>(); break;
        case 10: launch.template operator()<10>(); break;
        case 11: launch.template operator()<11>(); break;
        case 12: launch.template operator()<12>(); break;
        case 13: launch.template operator()<13>(); break;
        case 14: launch.template operator()<14>(); break;
        case 15: launch.template operator()<15>(); break;
        case 16: launch.template operator()<16>(); break;
    }
}

void launch_shared_gate_up_swiglu_uka_q8_tN(
    const void* W_gate_uka_q8, const void* W_up_uka_q8,
    const float* X, float* out, int T, int FFN, int H, hipStream_t stream) {
    const int8_t* wgq = static_cast<const int8_t*>(W_gate_uka_q8);
    const uint16_t* wgs = reinterpret_cast<const uint16_t*>(wgq + static_cast<size_t>(FFN) * H);
    const int8_t* wuq = static_cast<const int8_t*>(W_up_uka_q8);
    const uint16_t* wus = reinterpret_cast<const uint16_t*>(wuq + static_cast<size_t>(FFN) * H);
    UKA_DISPATCH_TN(T, shared_gate_up_swiglu_uka_q8_tN_kernel, dim3((FFN + 7) / 8), dim3(256), stream,
                    wgq, wgs, wuq, wus, X, out, FFN, H);
}

#undef UKA_DISPATCH_TN

namespace {

__device__ __forceinline__ void tile4_dot_q4k_q8_1(
    const BlockQ4_K* __restrict__ row,
    const BlockQ8_1* __restrict__ X_q8_1,
    const int32_t* tok_ids,
    int m, int H, int lane, float acc[4]) {
    const int nb      = H >> 8;
    const int nb_x    = H >> 5;
    const int blk_sub = lane >> 3;
    const int q16     = lane & 7;
    const int p       = q16 >> 1;
    const int h       = (q16 & 1) << 4;
    for (int b = blk_sub; b < nb; b += 4) {
        const BlockQ4_K& blk = row[b];
        const float d    = fp16_to_f32(blk.d);
        const float dmin = fp16_to_f32(blk.dmin);
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * p,     blk.scales, sc0, m0);
        get_scale_min_k4(2 * p + 1, blk.scales, sc1, m1);
        const float ds0 = d * float(sc0), dm0 = -dmin * float(m0);
        const float ds1 = d * float(sc1), dm1 = -dmin * float(m1);
        const uint4 raw = reinterpret_cast<const uint4*>(blk.qs)[q16];
        const uint32_t lo0 = raw.x & 0x0F0F0F0Fu, lo1 = raw.y & 0x0F0F0F0Fu, lo2 = raw.z & 0x0F0F0F0Fu, lo3 = raw.w & 0x0F0F0F0Fu;
        const uint32_t hi0 = (raw.x >> 4) & 0x0F0F0F0Fu, hi1 = (raw.y >> 4) & 0x0F0F0F0Fu, hi2 = (raw.z >> 4) & 0x0F0F0F0Fu, hi3 = (raw.w >> 4) & 0x0F0F0F0Fu;
        const int xblk0 = (b << 3) + (p << 1);
        const int xblk1 = xblk0 + 1;

        for (int ti = 0; ti < m; ++ti) {
            const BlockQ8_1* xt = X_q8_1 + static_cast<size_t>(tok_ids[ti]) * nb_x;
            const BlockQ8_1& xb0 = xt[xblk0];
            const BlockQ8_1& xb1 = xt[xblk1];
            const uint4 x0 = *reinterpret_cast<const uint4*>(xb0.qs + h);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xb1.qs + h);
            int32_t is0 = 0, is1 = 0;
            is0 = __builtin_amdgcn_sudot4(false, lo0, true, x0.x, is0, false);
            is0 = __builtin_amdgcn_sudot4(false, lo1, true, x0.y, is0, false);
            is0 = __builtin_amdgcn_sudot4(false, lo2, true, x0.z, is0, false);
            is0 = __builtin_amdgcn_sudot4(false, lo3, true, x0.w, is0, false);
            is1 = __builtin_amdgcn_sudot4(false, hi0, true, x1.x, is1, false);
            is1 = __builtin_amdgcn_sudot4(false, hi1, true, x1.y, is1, false);
            is1 = __builtin_amdgcn_sudot4(false, hi2, true, x1.z, is1, false);
            is1 = __builtin_amdgcn_sudot4(false, hi3, true, x1.w, is1, false);
            float a = acc[ti];
            a = fmaf(ds0 * xb0.d, float(is0), a);
            a = fmaf(ds1 * xb1.d, float(is1), a);
            if (h == 0) {
                a = fmaf(dm0, xb0.s, a);
                a = fmaf(dm1, xb1.s, a);
            }
            acc[ti] = a;
        }
    }
}

__global__ void grouped_moe_stage1_t4_q4k_q8_1_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ pair_tok_idx,
    const BlockQ8_1* __restrict__ X_q8_1,
    float* __restrict__ inter_buf,
    int n_active, int H, int FFN) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.y;
    if (row >= FFN || g >= n_active) return;

    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const int nb  = H >> 8;
    const BlockQ4_K* g_row = static_cast<const BlockQ4_K*>(gate_ptrs[g]) + static_cast<size_t>(row) * nb;
    const BlockQ4_K* u_row = static_cast<const BlockQ4_K*>(up_ptrs[g])   + static_cast<size_t>(row) * nb;

    for (int p0 = beg; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        float ag[4] = {0, 0, 0, 0};
        float au[4] = {0, 0, 0, 0};
        tile4_dot_q4k_q8_1(g_row, X_q8_1, pair_tok_idx + p0, m, H, lane, ag);
        tile4_dot_q4k_q8_1(u_row, X_q8_1, pair_tok_idx + p0, m, H, lane, au);
        for (int ti = 0; ti < m; ++ti) {
            float gv = wave32_sum(ag[ti]);
            float uv = wave32_sum(au[ti]);
            if (lane == 0) inter_buf[static_cast<size_t>(p0 + ti) * FFN + row] = silu_f(gv) * uv;
        }
    }
}

template <TensorType DownT>
__global__ void grouped_moe_stage2_t4_kernel(
    const void* const* __restrict__ down_ptrs,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    const float* __restrict__ inter_buf,
    float* __restrict__ out_accum_f32,
    int n_active, int H, int FFN) {
    const int row  = blockIdx.x * kWaves + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.y;
    if (row >= H || g >= n_active) return;

    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];

    for (int p0 = beg; p0 < end; p0 += 4) {
        const int m = min(4, end - p0);
        float acc[4] = {0, 0, 0, 0};
        if constexpr (DownT == TensorType::Q5_1) {
            const int nb = FFN >> 5;
            const auto* rptr = static_cast<const BlockQ5_1*>(down_ptrs[g]) + static_cast<size_t>(row) * nb;
            const int sub = lane >> 2, q4 = lane & 3, off = q4 << 2;
            for (int b = sub; b < nb; b += 8) {
                const BlockQ5_1& blk = rptr[b];
                const float d = fp16_to_f32(blk.d), mn = fp16_to_f32(blk.m);
                const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk.qh);
                const uint32_t qs4 = reinterpret_cast<const uint32_t*>(blk.qs)[q4];
                const uint32_t h0 = qh >> off, h1 = qh >> (16 + off);
                const float w0 = fmaf(d, float(((qs4 >>  0) & 0x0Fu) | (((h0 >> 0) & 1u) << 4)), mn);
                const float w1 = fmaf(d, float(((qs4 >>  8) & 0x0Fu) | (((h0 >> 1) & 1u) << 4)), mn);
                const float w2 = fmaf(d, float(((qs4 >> 16) & 0x0Fu) | (((h0 >> 2) & 1u) << 4)), mn);
                const float w3 = fmaf(d, float(((qs4 >> 24) & 0x0Fu) | (((h0 >> 3) & 1u) << 4)), mn);
                const float w4 = fmaf(d, float(((qs4 >>  4) & 0x0Fu) | (((h1 >> 0) & 1u) << 4)), mn);
                const float w5 = fmaf(d, float(((qs4 >> 12) & 0x0Fu) | (((h1 >> 1) & 1u) << 4)), mn);
                const float w6 = fmaf(d, float(((qs4 >> 20) & 0x0Fu) | (((h1 >> 2) & 1u) << 4)), mn);
                const float w7 = fmaf(d, float(((qs4 >> 28) & 0x0Fu) | (((h1 >> 3) & 1u) << 4)), mn);
                const int base_k = b << 5;
                for (int ti = 0; ti < m; ++ti) {
                    const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN;
                    const float4 x0 = load_f4(inp, base_k + off);
                    const float4 x1 = load_f4(inp, base_k + 16 + off);
                    float s = acc[ti];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s); s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s); s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[ti] = s;
                }
            }
        } else { // Q8_0
            const int nb = FFN >> 5;
            const auto* rptr = static_cast<const BlockQ8_0*>(down_ptrs[g]) + static_cast<size_t>(row) * nb;
            const int sub = lane >> 2, q8 = (lane & 3) << 3;
            for (int b = sub; b < nb; b += 8) {
                const BlockQ8_0& blk = rptr[b];
                const float d = fp16_to_f32(blk.d);
                const uint2 raw = *reinterpret_cast<const uint2*>(blk.qs + q8);
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                const float w0 = d * float(qp[0]), w1 = d * float(qp[1]), w2 = d * float(qp[2]), w3 = d * float(qp[3]);
                const float w4 = d * float(qp[4]), w5 = d * float(qp[5]), w6 = d * float(qp[6]), w7 = d * float(qp[7]);
                const int k_off = (b << 5) + q8;
                for (int ti = 0; ti < m; ++ti) {
                    const float* inp = inter_buf + static_cast<size_t>(p0 + ti) * FFN + k_off;
                    const float4 x0 = load_f4(inp, 0), x1 = load_f4(inp, 4);
                    float s = acc[ti];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s); s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s); s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[ti] = s;
                }
            }
        }
        for (int ti = 0; ti < m; ++ti) {
            float v = wave32_sum(acc[ti]);
            if (lane == 0) {
                const int tok = pair_tok_idx[p0 + ti];
                const float rw = pair_weights[p0 + ti];
                atomicAdd(out_accum_f32 + static_cast<size_t>(tok) * H + row, rw * v);
            }
        }
    }
}

} // namespace

void launch_grouped_moe_experts_t4_q8_1(
    TensorType gate_type, const void* const* gate_ptrs,
    TensorType up_type,   const void* const* up_ptrs,
    TensorType down_type, const void* const* down_ptrs,
    const int32_t* group_offsets, const int32_t* pair_tok_idx, const float* pair_weights,
    const BlockQ8_1* X_q8_1, const __half* X_fp16,
    float* inter_buf, float* out_accum_f32,
    int n_active, int H, int FFN, hipStream_t stream) {
    if (n_active <= 0) return;
    if (gate_type != TensorType::Q4_K || up_type != TensorType::Q4_K ||
        (down_type != TensorType::Q5_1 && down_type != TensorType::Q8_0)) {
        launch_grouped_moe_experts(gate_type, gate_ptrs, up_type, up_ptrs, down_type, down_ptrs,
                                   group_offsets, pair_tok_idx, pair_weights, nullptr, 0, nullptr, 0, 1000000,
                                   X_fp16, inter_buf, out_accum_f32, n_active, H, FFN, stream);
        return;
    }
    dim3 block(kWaves * 32);
    hipLaunchKernelGGL(grouped_moe_stage1_t4_q4k_q8_1_kernel, dim3((FFN + kWaves - 1) / kWaves, n_active), block, 0, stream,
                       gate_ptrs, up_ptrs, group_offsets, pair_tok_idx, X_q8_1, inter_buf, n_active, H, FFN);
    if (down_type == TensorType::Q5_1) {
        hipLaunchKernelGGL((grouped_moe_stage2_t4_kernel<TensorType::Q5_1>), dim3((H + kWaves - 1) / kWaves, n_active), block, 0, stream,
                           down_ptrs, group_offsets, pair_tok_idx, pair_weights, inter_buf, out_accum_f32, n_active, H, FFN);
    } else {
        hipLaunchKernelGGL((grouped_moe_stage2_t4_kernel<TensorType::Q8_0>), dim3((H + kWaves - 1) / kWaves, n_active), block, 0, stream,
                           down_ptrs, group_offsets, pair_tok_idx, pair_weights, inter_buf, out_accum_f32, n_active, H, FFN);
    }
}

namespace {

template <bool DevPos>
__global__ void qsa_k_norm_rope_append_batch_q8_kernel(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ k_q8,
    __half* __restrict__ k_sc,
    int8_t* __restrict__ v_q8,
    __half* __restrict__ v_sc,
    int T, int n_kv, int hd, int n_rot, int pos0_val, const int32_t* __restrict__ pos0_ptr, int max_seq, RopeParams rope, float eps) {
    const int kvh  = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (t >= T || kvh >= n_kv) return;
    const int pos = (DevPos ? *pos0_ptr : pos0_val) + t;
    const float* kin = k_raw + (static_cast<size_t>(t) * n_kv + kvh) * hd;
    const float* vin = v_raw + (static_cast<size_t>(t) * n_kv + kvh) * hd;

    float kv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float x = kin[b * 32 + lane];
        kv[b] = x;
        sq = fmaf(x, x, sq);
    }
    const float inv_rms = rsqrtf(wave32_sum(sq) / float(hd) + eps);
    #pragma unroll
    for (int b = 0; b < 8; ++b) kv[b] *= inv_rms * k_norm[b * 32 + lane];

    if (n_rot == 64) {
        float s, c;
        rope.sincos(pos, lane, n_rot, s, c);
        const float x0 = kv[0], x1 = kv[1];
        kv[0] = x0 * c - x1 * s;
        kv[1] = x1 * c + x0 * s;
    }

    const size_t row_idx = static_cast<size_t>(kvh) * max_seq + pos;
    int8_t* kq_dst = k_q8 + row_idx * hd;
    __half* ks_dst = k_sc + row_idx * 8;
    int8_t* vq_dst = v_q8 + row_idx * hd;
    __half* vs_dst = v_sc + row_idx * 8;

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float ka = wave32_max(fabsf(kv[b]));
        const __half kd_h = __float2half(ka / 127.0f);
        const float kdf = __half2float(kd_h);
        const float kinv = (kdf > 0.0f) ? (1.0f / kdf) : 0.0f;
        kq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kv[b] * kinv))));
        if (lane == 0) ks_dst[b] = kd_h;

        const float vv = vin[b * 32 + lane];
        const float va = wave32_max(fabsf(vv));
        const __half vd_h = __float2half(va / 127.0f);
        const float vdf = __half2float(vd_h);
        const float vinv = (vdf > 0.0f) ? (1.0f / vdf) : 0.0f;
        vq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv * vinv))));
        if (lane == 0) vs_dst[b] = vd_h;
    }
}

// BQ=64 (or 4 Q-heads x 16 tokens when Gqa4=true), BKV=32 WMMA FlashAttention-2 reading Per-32-block INT8 KV Cache!
// When Sparse=true, iterates only over the active 32-token KV tiles selected by the QSA Indexer.
template <bool Gqa4, bool Sparse = false>
__global__ __launch_bounds__(256) void qsa_prefill_flash_wmma_q8_kernel(
    const __half* __restrict__ q_fp16,
    const float* __restrict__ q_full,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    const int32_t* __restrict__ tile_ids,
    const int32_t* __restrict__ tile_cnt,
    int max_tiles_per_q,
    float* __restrict__ out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq, float scale) {
    __shared__ _Float16 s_Q[64][264];
    __shared__ _Float16 s_KV[32][264];
    __shared__ float    s_S[64][32];
    __shared__ _Float16 s_P[64][32];
    __shared__ float    s_m[64];
    __shared__ float    s_l[64];
    __shared__ float    s_alpha[64];
    __shared__ int      s_any_active;

    const int qh0    = Gqa4 ? (blockIdx.x * 4) : blockIdx.x;
    const int q0     = Gqa4 ? (blockIdx.y * 16) : (blockIdx.y * 64);
    const int gqa    = n_head / n_kv;
    const int kvh    = qh0 / gqa;
    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int wave_m = wave >> 1;
    const int wave_k = wave & 1;

    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int r  = idx >> 5;
        const int c8 = (idx & 31) << 3;
        const int gt = q0 + (Gqa4 ? (r & 15) : r);
        const int qh = qh0 + (Gqa4 ? (r >> 4) : 0);
        if (gt < T) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                q_fp16 + (static_cast<size_t>(gt) * n_head + qh) * hd + c8);
            const __half* h = reinterpret_cast<const __half*>(&raw);
            half8 qv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = (_Float16)(__half2float(h[i]) * scale);
            *reinterpret_cast<half8*>(&s_Q[r][c8]) = qv;
        } else {
            *reinterpret_cast<uint4*>(&s_Q[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 64) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    float8 o[8] = {
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}
    };

    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int n_q_valid = min(Gqa4 ? 16 : 64, T - q0);
    const int max_kv    = pos0 + q0 + n_q_valid;

    [[maybe_unused]] const int wm    = wave_m * 16 + (lane & 15);
    [[maybe_unused]] const int wn_kv = wave_k * 16 + (lane & 15);

    const int n_tiles_loop = Sparse ? tile_cnt[blockIdx.y] : ((max_kv + 31) >> 5);
    const int32_t* my_tiles = Sparse ? (tile_ids + static_cast<size_t>(blockIdx.y) * max_tiles_per_q) : nullptr;
    for (int ti = 0; ti < n_tiles_loop; ++ti) {
        const int kv0 = Sparse ? (my_tiles[ti] << 5) : (ti << 5);
        // A. Load & dequant K[kv0..kv0+31, 0..255]: 32 rows * 16 uint4s = 512 uint4s / 256 threads = 2 iters!
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r   = idx >> 4;
            const int c16 = (idx & 15) << 4;
            const int ks  = kv0 + r;
            if (ks < max_kv) {
                const float d = __half2float(ks_base[static_cast<size_t>(ks) * 8 + (c16 >> 5)]);
                const uint4 raw = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(kq_base + static_cast<size_t>(ks) * hd + c16));
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                half8 h0, h1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0[i] = (_Float16)(d * float(qp[i]));
                    h1[i] = (_Float16)(d * float(qp[8 + i]));
                }
                *reinterpret_cast<half8*>(&s_KV[r][c16])     = h0;
                *reinterpret_cast<half8*>(&s_KV[r][c16 + 8]) = h1;
            } else {
                *reinterpret_cast<uint4*>(&s_KV[r][c16])     = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_KV[r][c16 + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1151__)
        #pragma unroll 2
#else
        #pragma unroll
#endif
        for (int ks = 0; ks < 256; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_Q[wm][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_KV[wn_kv][kh]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, s_acc);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_Q[wm][ks]);
            const half16 b0 = load_h16(&s_KV[wn_kv][ks]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, s_acc);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int sr = ((lane >> 4) << 3) + i;
#else
            const int sr = i * 2 + (lane >> 4);
#endif
            s_S[wave_m * 16 + sr][wave_k * 16 + (lane & 15)] = s_acc[i];
        }
        __syncthreads();

        // C. Parallel 256-thread Online Softmax (with dynamic V-tile skip for negligible blocks)
        if (tid == 0) s_any_active = (kv0 < 256 || kv0 + 2048 >= max_kv) ? 1 : 0;
        __syncthreads();
        {
            const int r     = tid >> 2;
            const int sub   = tid & 3;
            const int c0    = sub << 3;
            const int t_loc = Gqa4 ? (r & 15) : r;
            const int q_pos = pos0 + q0 + t_loc;
            float sc[8];
            float local_max = -1e30f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_pos = kv0 + c0 + i;
                if (t_loc < n_q_valid && k_pos <= q_pos && k_pos < max_kv) {
                    const float v = s_S[r][c0 + i];
                    sc[i] = v;
                    local_max = fmaxf(local_max, v);
                } else {
                    sc[i] = -1e30f;
                }
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
            const float m_old = s_m[r];
            // Skip V load/dequant/PV if this block contributes < exp(-10) (~4.5e-5) to every row
            if (sub == 0 && local_max > m_old - 10.0f) {
                s_any_active = 1;
            }
            __syncthreads();
            if (s_any_active == 0) continue;

            const float row_max = fmaxf(m_old, local_max);
            const float alpha   = (row_max > -1e29f && m_old > -1e29f) ? __expf(m_old - row_max) : 0.0f;
            float local_sum = 0.0f;
            half8 pv;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = (sc[i] > -1e29f) ? __expf(sc[i] - row_max) : 0.0f;
                local_sum += p;
                pv[i] = (_Float16)p;
            }
            *reinterpret_cast<half8*>(&s_P[r][c0]) = pv;
            local_sum += __shfl_xor(local_sum, 1, 32);
            local_sum += __shfl_xor(local_sum, 2, 32);
            if (sub == 0) {
                s_m[r]     = row_max;
                s_l[r]     = s_l[r] * alpha + local_sum;
                s_alpha[r] = alpha;
            }
        }
        // Load & dequant V[kv0..kv0+31, 0..255]
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r   = idx >> 4;
            const int c16 = (idx & 15) << 4;
            const int ks  = kv0 + r;
            if (ks < max_kv) {
                const float d = __half2float(vs_base[static_cast<size_t>(ks) * 8 + (c16 >> 5)]);
                const uint4 raw = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(vq_base + static_cast<size_t>(ks) * hd + c16));
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                half8 h0, h1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    h0[i] = (_Float16)(d * float(qp[i]));
                    h1[i] = (_Float16)(d * float(qp[8 + i]));
                }
                *reinterpret_cast<half8*>(&s_KV[r][c16])     = h0;
                *reinterpret_cast<half8*>(&s_KV[r][c16 + 8]) = h1;
            } else {
                *reinterpret_cast<uint4*>(&s_KV[r][c16])     = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_KV[r][c16 + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int r_loc = wave_m * 16 + ((lane >> 4) << 3) + i;
#else
            const int r_loc = wave_m * 16 + i * 2 + (lane >> 4);
#endif
            const float al = s_alpha[r_loc];
            o[0][i] *= al; o[1][i] *= al; o[2][i] *= al; o[3][i] *= al;
            o[4][i] *= al; o[5][i] *= al; o[6][i] *= al; o[7][i] *= al;
        }
        #pragma unroll
        for (int pk = 0; pk < 2; ++pk) {
            [[maybe_unused]] const int k_step = pk * 16;
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = k_step + ((lane >> 4) << 3);
            const half8 p_vec = *reinterpret_cast<const half8*>(&s_P[wm][kh]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = wave_k * 128 + dt * 16 + (lane & 15);
                half8 v_vec;
                #pragma unroll
                for (int i = 0; i < 8; ++i) v_vec[i] = s_KV[kh + i][d_col];
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p_vec, v_vec, o[dt]);
            }
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 p_vec = load_h16(&s_P[wm][k_step]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = wave_k * 128 + dt * 16 + (lane & 15);
                half16 v_vec;
                #pragma unroll
                for (int i = 0; i < 16; ++i) v_vec[i] = s_KV[k_step + i][d_col];
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_vec, v_vec, o[dt]);
#if defined(__gfx1151__)
                // Keep both halves of the V fragment from occupying
                // registers together with all 64 live output accumulators.
                if (dt == 3) __builtin_amdgcn_sched_barrier(0);
#endif
            }
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const int r_loc = wave_m * 16 + ((lane >> 4) << 3) + i;
#else
        const int r_loc = wave_m * 16 + i * 2 + (lane >> 4);
#endif
        const int gt = q0 + (Gqa4 ? (r_loc & 15) : r_loc);
        const int qh = qh0 + (Gqa4 ? (r_loc >> 4) : 0);
        if (gt < T) {
            const float inv_l = (s_l[r_loc] > 0.0f) ? (1.0f / s_l[r_loc]) : 0.0f;
            const float* gate_row = q_full + (static_cast<size_t>(gt) * n_head + qh) * (2 * hd) + hd;
            float* out_row        = out_f32 + (static_cast<size_t>(gt) * n_head + qh) * hd;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d_col = wave_k * 128 + dt * 16 + (lane & 15);
                out_row[d_col] = (o[dt][i] * inv_l) * sigmoid_f(gate_row[d_col]);
            }
        }
    }
}

// kT-Token KV-Shared 32-Split FlashDecoding for INT8 KV Cache (kT in {2, 3, 4, 6, 8})
template <int kT>
__global__ void qsa_verify_splitk_tN_devpos_q8_kernel(
    const __half* __restrict__ q_fp16,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_head, int n_kv, int hd, const int32_t* __restrict__ pos0_ptr, int max_seq, float scale) {
    constexpr int kTileKV = 8;
    const int kvh   = blockIdx.x;
    const int split = blockIdx.y;
    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gqa   = n_head / n_kv;
    const int qh    = kvh * gqa + wave;
    const int pos0  = *pos0_ptr;
    const int seq_len_max = pos0 + kT;

    const int chunk = (seq_len_max + kVerifyQsaSplits - 1) / kVerifyQsaSplits;
    const int s_beg = split * chunk;
    const int s_end = min(seq_len_max, s_beg + chunk);

    if (s_beg >= s_end) {
        if (lane == 0) {
            #pragma unroll
            for (int tok = 0; tok < kT; ++tok) {
                const size_t ml_idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + split) * n_head + qh;
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    __shared__ int8_t s_k[kTileKV][256];
    __shared__ int8_t s_v[kTileKV][256];
    __shared__ float  s_ks[kTileKV][8];
    __shared__ float  s_vs[kTileKV][8];

    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int vec_off = lane * 8;
    const int blk     = lane >> 2;

    int32_t q_i0[kT], q_i1[kT];
    float q_d[kT], o_reg[kT][8], m[kT], l[kT];
    #pragma unroll
    for (int tok = 0; tok < kT; ++tok) {
        const __half* q_ptr = q_fp16 + (static_cast<size_t>(tok) * n_head + qh) * hd;
        const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
        const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
        float qf[8];
        float q_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qf[i] = __half2float(q_h[i]) * scale;
            q_amax = fmaxf(q_amax, fabsf(qf[i]));
            o_reg[tok][i] = 0.0f;
        }
        q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
        q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
        q_d[tok] = q_amax * (1.0f / 127.0f);
        const float q_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
        auto pack4_i8 = [&](float a, float b, float c, float d) -> int32_t {
            uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * q_inv)))));
            uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * q_inv)))));
            uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * q_inv)))));
            uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * q_inv)))));
            return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        q_i0[tok] = pack4_i8(qf[0], qf[1], qf[2], qf[3]);
        q_i1[tok] = pack4_i8(qf[4], qf[5], qf[6], qf[7]);
        m[tok] = -1e30f; l[tok] = 0.0f;
    }

    const int tid = threadIdx.x;
    for (int s0 = s_beg; s0 < s_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, s_end - s0);
        if (tid < 192) {
            if (tid < n_kv_tile * 16) {
                const int ti = tid >> 4;
                const int c16 = (tid & 15) << 4;
                const size_t pos = static_cast<size_t>(s0 + ti);
                *reinterpret_cast<uint4*>(&s_k[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(kq_base + pos * hd + c16));
                if ((c16 & 31) == 0) s_ks[ti][c16 >> 5] = __half2float(ks_base[pos * 8 + (c16 >> 5)]);
            }
        } else {
            const int vtid = tid - 192;
            if (vtid < n_kv_tile * 16) {
                const int ti = vtid >> 4;
                const int c16 = (vtid & 15) << 4;
                const size_t pos = static_cast<size_t>(s0 + ti);
                *reinterpret_cast<uint4*>(&s_v[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(vq_base + pos * hd + c16));
                if ((c16 & 31) == 0) s_vs[ti][c16 >> 5] = __half2float(vs_base[pos * 8 + (c16 >> 5)]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const int k_pos = s0 + ti;
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_k[ti][vec_off]);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_v[ti][vec_off]);
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
            const float ks = s_ks[ti][blk];
            const float vs = s_vs[ti][blk];
            float vf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) vf[i] = float(v_i8[i]) * vs;
            #pragma unroll
            for (int tok = 0; tok < kT; ++tok) {
                if (k_pos <= pos0 + tok) {
                    int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0[tok], true, static_cast<int32_t>(k_u2.x), 0, false);
                    dot_i = __builtin_amdgcn_sudot4(true, q_i1[tok], true, static_cast<int32_t>(k_u2.y), dot_i, false);
                    const float score = wave32_sum(float(dot_i) * (q_d[tok] * ks));
                    const float m_new = fmaxf(m[tok], score);
                    const float alpha = __expf(m[tok] - m_new);
                    const float p     = __expf(score - m_new);
                    l[tok] = l[tok] * alpha + p;
                    m[tok] = m_new;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_reg[tok][i] = fmaf(p, vf[i], o_reg[tok][i] * alpha);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tok = 0; tok < kT; ++tok) {
        const size_t ml_idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + split) * n_head + qh;
        float* po = part_o + ml_idx * hd + vec_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) po[i] = o_reg[tok][i];
        if (lane == 0) { part_m[ml_idx] = m[tok]; part_l[ml_idx] = l[tok]; }
    }
}

// General T Split-K FlashDecoding for INT8 KV Cache (used for T != 4 in DFlash2 / adaptive verify!)
__global__ void qsa_verify_splitk_devpos_q8_kernel(
    const __half* __restrict__ q_fp16,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int T, int n_head, int n_kv, int hd, const int32_t* __restrict__ pos0_ptr, int max_seq, float scale) {
    constexpr int kTileKV = 8;
    const int kvh   = blockIdx.x;
    const int tok   = blockIdx.y;
    const int split = blockIdx.z;
    const int wave  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gqa   = n_head / n_kv;
    const int qh    = kvh * gqa + wave;
    const int seq_len = (*pos0_ptr) + tok + 1;

    const int chunk = (seq_len + kVerifyQsaSplits - 1) / kVerifyQsaSplits;
    const int s_beg = split * chunk;
    const int s_end = min(seq_len, s_beg + chunk);

    const size_t ml_idx = (static_cast<size_t>(tok) * kVerifyQsaSplits + split) * n_head + qh;
    if (s_beg >= s_end) {
        if (lane == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
        return;
    }

    __shared__ int8_t s_k[kTileKV][256];
    __shared__ int8_t s_v[kTileKV][256];
    __shared__ float  s_ks[kTileKV][8];
    __shared__ float  s_vs[kTileKV][8];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(tok) * n_head + qh) * hd;
    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;

    float qf[8], o_reg[8];
    const int vec_off = lane * 8;
    const int blk     = lane >> 2;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    float q_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = __half2float(q_h[i]) * scale;
        q_amax = fmaxf(q_amax, fabsf(qf[i]));
        o_reg[i] = 0.0f;
    }
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
    const float q_d   = q_amax * (1.0f / 127.0f);
    const float q_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    auto pack4_i8 = [&](float a, float b, float c, float d) -> int32_t {
        uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * q_inv)))));
        uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * q_inv)))));
        uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * q_inv)))));
        uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * q_inv)))));
        return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };
    const int32_t q_i0 = pack4_i8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q_i1 = pack4_i8(qf[4], qf[5], qf[6], qf[7]);

    float m = -1e30f, l = 0.0f;
    const int tid = threadIdx.x;
    for (int s0 = s_beg; s0 < s_end; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, s_end - s0);
        if (tid < 192) {
            if (tid < n_kv_tile * 16) {
                const int ti = tid >> 4;
                const int c16 = (tid & 15) << 4;
                const size_t pos = static_cast<size_t>(s0 + ti);
                *reinterpret_cast<uint4*>(&s_k[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(kq_base + pos * hd + c16));
                if ((c16 & 31) == 0) s_ks[ti][c16 >> 5] = __half2float(ks_base[pos * 8 + (c16 >> 5)]);
            }
        } else {
            const int vtid = tid - 192;
            if (vtid < n_kv_tile * 16) {
                const int ti = vtid >> 4;
                const int c16 = (vtid & 15) << 4;
                const size_t pos = static_cast<size_t>(s0 + ti);
                *reinterpret_cast<uint4*>(&s_v[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(vq_base + pos * hd + c16));
                if ((c16 & 31) == 0) s_vs[ti][c16 >> 5] = __half2float(vs_base[pos * 8 + (c16 >> 5)]);
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_k[ti][vec_off]);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_v[ti][vec_off]);
            int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0, true, static_cast<int32_t>(k_u2.x), 0, false);
            dot_i = __builtin_amdgcn_sudot4(true, q_i1, true, static_cast<int32_t>(k_u2.y), dot_i, false);
            const float score = wave32_sum(float(dot_i) * (q_d * s_ks[ti][blk]));
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            const float pv = p * s_vs[ti][blk];
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(pv, float(v_i8[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    float* po = part_o + ml_idx * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) po[i] = o_reg[i];
    if (lane == 0) { part_m[ml_idx] = m; part_l[ml_idx] = l; }
}

} // namespace

void launch_qsa_k_norm_rope_append_batch_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    int T, int n_kv, int hd, int n_rot, int pos0, int max_seq,
    RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL((qsa_k_norm_rope_append_batch_q8_kernel<false>), dim3(n_kv, T), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_q8, k_sc, v_q8, v_sc, T, n_kv, hd, n_rot, pos0, nullptr, max_seq, rope, eps);
}

void launch_qsa_k_norm_rope_append_batch_devpos_q8(
    const float* k_raw, const float* v_raw, const float* k_norm,
    int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc,
    int T, int n_kv, int hd, int n_rot, const int32_t* pos0_ptr, int max_seq,
    RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL((qsa_k_norm_rope_append_batch_q8_kernel<true>), dim3(n_kv, T), dim3(32), 0, stream,
                       k_raw, v_raw, k_norm, k_q8, k_sc, v_q8, v_sc, T, n_kv, hd, n_rot, 0, pos0_ptr, max_seq, rope, eps);
}

void launch_qsa_prefill_attn_gated_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq,
    float scale, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    if ((gqa & 3) == 0 && gqa >= 4) {
        hipLaunchKernelGGL((qsa_prefill_flash_wmma_q8_kernel<true, false>), dim3(n_head / 4, (T + 15) / 16), dim3(256), 0, stream,
                           q_fp16, q_full, k_q8, k_sc, v_q8, v_sc, nullptr, nullptr, 0, out_f32, T, n_head, n_kv, hd, pos0, max_seq, scale);
    } else {
        hipLaunchKernelGGL((qsa_prefill_flash_wmma_q8_kernel<false, false>), dim3(n_head, (T + 63) / 64), dim3(256), 0, stream,
                           q_fp16, q_full, k_q8, k_sc, v_q8, v_sc, nullptr, nullptr, 0, out_f32, T, n_head, n_kv, hd, pos0, max_seq, scale);
    }
}

namespace {

// QSA Indexer K: RMSNorm + NeoX RoPE + 4-token average pooling into idx_k_cache[pos_blk, 128]
__global__ void qsa_idx_k_norm_rope_pool_batch_kernel(
    const float* __restrict__ k_raw, const float* __restrict__ k_norm, __half* __restrict__ idx_k_cache,
    int T, int hd, int n_rot, int pos0, RopeParams rope, float eps) {
    __shared__ __half s_tmp[128];
    const int b_loc = blockIdx.x;
    const int lane  = threadIdx.x; // 0..31
    const int t0    = b_loc * 4;
    if (t0 >= T) return;
    const int pos_blk = (pos0 + t0) >> 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int cnt = 0;
    for (int sub = 0; sub < 4; ++sub) {
        const int t = t0 + sub;
        if (t >= T) break;
        rms_norm_neox_rope_row_batch(k_raw + static_cast<size_t>(t) * hd, k_norm, s_tmp, hd, n_rot, pos0 + t, rope, eps, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = i * 32 + lane;
            acc[i] += __half2float(s_tmp[c]);
        }
        cnt++;
    }
    const float inv = (cnt > 0) ? (1.0f / float(cnt)) : 0.0f;
    __half* dst = idx_k_cache + static_cast<size_t>(pos_blk) * hd;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + lane;
        dst[c] = __float2half(acc[i] * inv);
    }
}

// QSA Indexer Q: RMSNorm + NeoX RoPE -> idx_q_fp16[T, 4, 128]
__global__ void qsa_idx_q_norm_rope_batch_kernel(
    const float* __restrict__ q_raw, const float* __restrict__ q_norm, __half* __restrict__ idx_q_fp16,
    int T, int n_idx_head, int hd, int n_rot, int pos0, RopeParams rope, float eps,
    const int32_t* pos_ptr) {
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const float* in_row = q_raw + (static_cast<size_t>(t) * n_idx_head + h) * hd;
    __half* out_row     = idx_q_fp16 + (static_cast<size_t>(t) * n_idx_head + h) * hd;
    const int pos = pos_ptr ? *pos_ptr : pos0;
    rms_norm_neox_rope_row_batch(in_row, q_norm, out_row, hd, n_rot, pos + t, rope, eps, lane);
}

// Ascending bitonic sort of s[0..n) in LDS (n <= 128). The caller must have all
// s[0..n) writes visible before entering; s[n..npad) is padded internally.
__device__ __forceinline__ void bitonic_sort_i32_asc(int32_t* s, int n, int tid) {
    int npad = 1;
    while (npad < n) npad <<= 1;
    for (int i = n + tid; i < npad; i += blockDim.x) s[i] = 0x7fffffff;
    __syncthreads();
    for (int size = 2; size <= npad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < npad; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = ((i & size) == 0);
                    const int32_t a = s[i], b = s[j];
                    if ((a > b) == up) { s[i] = b; s[j] = a; }
                }
            }
            __syncthreads();
        }
    }
}

// QSA Indexer Tile Selector: WMMA 64x32 scoring over 4-token compressed keys + parallel Top-K 32-token tile selection
template<bool WaveTopK>
__global__ void qsa_idx_select_tiles_kernel(
    const __half* __restrict__ idx_q_fp16,
    const __half* __restrict__ idx_k_cache,
    int32_t* __restrict__ tile_ids,
    int32_t* __restrict__ tile_cnt,
    int T, int pos0, int top_k_tiles, int sink_tiles, int local_tiles, int max_tiles_per_q,
    int sort_asc) {
    constexpr int kMaxScoreTiles = 4096; // covers up to 131,072 tokens (128K)
    __shared__ _Float16 s_IQ[64][136];
    __shared__ _Float16 s_IK[32][136];
    __shared__ float    s_S[64][32];
    __shared__ float    s_tile_scores[kMaxScoreTiles];
    __shared__ float    s_wmax[8];
    __shared__ int32_t  s_widx[8];
    __shared__ int32_t  s_sel[kMaxSparseTiles];

    const int q_tile = blockIdx.x;
    const int q0     = q_tile * 16;
    const int tid    = threadIdx.x; // 0..255
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int wave_m = wave >> 1;
    const int wave_k = wave & 1;

    const int n_q_valid = min(16, T - q0);
    const int q_max_kv  = pos0 + q0 + n_q_valid;
    const int n_tiles   = (q_max_kv + 31) >> 5;
    int32_t* my_tiles   = tile_ids + static_cast<size_t>(q_tile) * max_tiles_per_q;

    // Fast path: all tiles fit within budget (sink + local + top_k)
    const int budget_tiles = min(max_tiles_per_q, sink_tiles + local_tiles + top_k_tiles);
    if (n_tiles <= budget_tiles) {
        for (int i = tid; i < n_tiles; i += 256) my_tiles[i] = i;
        if (tid == 0) tile_cnt[q_tile] = n_tiles;
        return;
    }

    // 1. Load 16 Q-tokens x 4 indexer heads = 64 rows x 128 dims into s_IQ[64][136]
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int r  = idx >> 4;        // 0..63 (t_loc*4 + h)
        const int c8 = (idx & 15) << 3; // 0..120
        const int gt = q0 + (r >> 2);
        if (gt < T) {
            *reinterpret_cast<uint4*>(&s_IQ[r][c8]) = *reinterpret_cast<const uint4*>(
                idx_q_fp16 + (static_cast<size_t>(gt) * 4 + (r & 3)) * 128 + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_IQ[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int local_start = max(sink_tiles, n_tiles - local_tiles);
    const int score_end   = min(local_start, kMaxScoreTiles);

    [[maybe_unused]] const int wm    = wave_m * 16 + (lane & 15);
    [[maybe_unused]] const int wn_kv = wave_k * 16 + (lane & 15);

    // 2. Score middle tiles [sink_tiles .. score_end) in groups of 4 tiles (= 32 compressed 4-tok blocks)
    for (int t0 = sink_tiles; t0 < score_end; t0 += 4) {
        const int blk0 = t0 * 8;
        const int max_blk = score_end * 8;
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r  = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int b  = blk0 + r;
            if (b < max_blk) {
                *reinterpret_cast<uint4*>(&s_IK[r][c8]) = *reinterpret_cast<const uint4*>(
                    idx_k_cache + static_cast<size_t>(b) * 128 + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_IK[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int kh = ks + ((lane >> 4) << 3);
            const half8 a0 = *reinterpret_cast<const half8*>(&s_IQ[wm][kh]);
            const half8 b0 = *reinterpret_cast<const half8*>(&s_IK[wn_kv][kh]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, s_acc);
#elif defined(__gfx1151__) || defined(__gfx1100__)
            const half16 a0 = load_h16(&s_IQ[wm][ks]);
            const half16 b0 = load_h16(&s_IK[wn_kv][ks]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, s_acc);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__gfx1201__) || defined(__gfx1200__)
            const int sr = ((lane >> 4) << 3) + i;
#else
            const int sr = i * 2 + (lane >> 4);
#endif
            s_S[wave_m * 16 + sr][wave_k * 16 + (lane & 15)] = s_acc[i];
        }
        __syncthreads();

        // Reduce 4 tiles in parallel (64 threads = 2 waves per tile)
        const int u      = tid >> 6;        // 0..3 (tile offset)
        const int lt     = tid & 63;        // 0..63
        const int t_loc  = lt >> 2;         // 0..15 (Q token)
        const int sub_hi = lt & 3;          // 0..3 (pairs of 4-tok blocks)
        float tmax = -1e30f;
        if (t_loc < n_q_valid && (t0 + u) < score_end) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int j = u * 8 + sub_hi * 2 + p;
                float sum_relu = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    sum_relu += fmaxf(0.0f, s_S[t_loc * 4 + h][j]);
                }
                tmax = fmaxf(tmax, sum_relu);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor(tmax, off, 32));
        }
        if (lane == 0) s_wmax[wave] = tmax;
        __syncthreads();
        if (tid < 4 && (t0 + tid) < score_end) {
            s_tile_scores[t0 + tid] = fmaxf(s_wmax[tid * 2], s_wmax[tid * 2 + 1]);
        }
        // The next iteration's key-load barrier also protects s_wmax reuse.
        if (!WaveTopK || t0 + 4 >= score_end) __syncthreads();
    }

    // 3. Emit sink tiles [0 .. sink_tiles)
    for (int i = tid; i < sink_tiles; i += 256) my_tiles[i] = i;
    int out_cnt = sink_tiles;

    // 4. Parallel Top-K selection over [sink_tiles .. score_end)
    const int k_sel = min(top_k_tiles, max(0, max_tiles_per_q - sink_tiles - (n_tiles - local_start)));
    if constexpr (WaveTopK) {
        qsa_select_tiles_wave32(s_tile_scores, sink_tiles, score_end, k_sel, -1e30f, s_sel);
        out_cnt += k_sel;
    } else {
        for (int k = 0; k < k_sel; ++k) {
            float best_v = -1e30f;
            int32_t best_i = -1;
            for (int i = sink_tiles + tid; i < score_end; i += 256) {
                const float v = s_tile_scores[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 32);
                const int32_t oi = __shfl_xor(best_i, off, 32);
                if (ov > best_v) { best_v = ov; best_i = oi; }
            }
            if (lane == 0) { s_wmax[wave] = best_v; s_widx[wave] = best_i; }
            __syncthreads();
            if (tid == 0) {
                float gv = s_wmax[0];
                int32_t gi = s_widx[0];
                for (int w = 1; w < 8; ++w) {
                    if (s_wmax[w] > gv) { gv = s_wmax[w]; gi = s_widx[w]; }
                }
                s_sel[k] = (gi >= 0) ? gi : 0;
                if (gi >= 0) s_tile_scores[gi] = -1e30f;
            }
            out_cnt++;
            __syncthreads();
        }
    }

    // Sinks (< sink_tiles), selected tiles (>= sink_tiles), and local tiles
    // (>= local_start) occupy disjoint index ranges, so sorting only the
    // selected segment makes the whole emitted list ascending -> monotonic KV
    // cache reads in the tile-sparse attention kernel.
    if (sort_asc) bitonic_sort_i32_asc(s_sel, k_sel, tid);
    else if constexpr (WaveTopK) __syncthreads();
    for (int i = tid; i < k_sel; i += 256) my_tiles[sink_tiles + i] = s_sel[i];

    // 5. Emit local window tiles [local_start .. n_tiles)
    const int n_loc = n_tiles - local_start;
    for (int i = tid; i < n_loc; i += 256) {
        if (out_cnt + i < max_tiles_per_q) my_tiles[out_cnt + i] = local_start + i;
    }
    if (tid == 0) tile_cnt[q_tile] = min(max_tiles_per_q, out_cnt + n_loc);
}

} // namespace

void launch_qsa_idx_k_norm_rope_pool_batch(
    const float* k_raw, const float* k_norm, __half* idx_k_cache,
    int T, int hd, int n_rot, int pos0, RopeParams rope, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qsa_idx_k_norm_rope_pool_batch_kernel, dim3((T + 3) / 4), dim3(32), 0, stream,
                       k_raw, k_norm, idx_k_cache, T, hd, n_rot, pos0, rope, eps);
}

void launch_qsa_idx_q_norm_rope_batch(
    const float* q_raw, const float* q_norm, __half* idx_q_fp16,
    int T, int n_idx_head, int hd, int n_rot, int pos0, RopeParams rope, float eps, hipStream_t stream,
    const int32_t* pos_ptr) {
    hipLaunchKernelGGL(qsa_idx_q_norm_rope_batch_kernel, dim3(n_idx_head, T), dim3(32), 0, stream,
                       q_raw, q_norm, idx_q_fp16, T, n_idx_head, hd, n_rot, pos0, rope, eps, pos_ptr);
}

void launch_qsa_idx_select_tiles(
    const __half* idx_q_fp16, const __half* idx_k_cache,
    int32_t* tile_ids, int32_t* tile_cnt,
    int T, int pos0, int top_k_tiles, int sink_tiles, int local_tiles,
    int max_tiles_per_q, hipStream_t stream) {
    // UKA_NO_SPARSE_REORDER=1 disables the ascending tile-id reorder for A/B.
    static const int sort_asc = (std::getenv("UKA_NO_SPARSE_REORDER") == nullptr);
    static const bool wave_topk = std::getenv("UKA_QSA_LEGACY_TOPK") == nullptr;
    auto launch = [&]<bool WaveTopK>() {
        hipLaunchKernelGGL(qsa_idx_select_tiles_kernel<WaveTopK>, dim3((T + 15) / 16), dim3(256), 0, stream,
                           idx_q_fp16, idx_k_cache, tile_ids, tile_cnt,
                           T, pos0, top_k_tiles, sink_tiles, local_tiles, max_tiles_per_q, sort_asc);
    };
    if (wave_topk) launch.template operator()<true>();
    else launch.template operator()<false>();
}

void launch_qsa_prefill_attn_gated_q8_sparse(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    const int32_t* tile_ids, const int32_t* tile_cnt, int max_tiles_per_q,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, int pos0, int max_seq,
    float scale, hipStream_t stream) {
    hipLaunchKernelGGL((qsa_prefill_flash_wmma_q8_kernel<true, true>), dim3(n_head / 4, (T + 15) / 16), dim3(256), 0, stream,
                       q_fp16, q_full, k_q8, k_sc, v_q8, v_sc, tile_ids, tile_cnt, max_tiles_per_q,
                       out_f32, T, n_head, n_kv, hd, pos0, max_seq, scale);
}

void launch_qsa_verify_attn_gated_splitk_devpos_q8(
    const __half* q_fp16, const float* q_full,
    const int8_t* k_q8, const __half* k_sc, const int8_t* v_q8, const __half* v_sc,
    float* part_o, float* part_m, float* part_l,
    float* out_f32,
    int T, int n_head, int n_kv, int hd, const int32_t* pos0_ptr, int max_seq,
    float scale, hipStream_t stream) {
    const int gqa = n_head / n_kv;
    if (T == 2) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_q8_kernel<2>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 3) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_q8_kernel<3>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 4) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_q8_kernel<4>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 6) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_q8_kernel<6>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else if (T == 8) {
        hipLaunchKernelGGL((qsa_verify_splitk_tN_devpos_q8_kernel<8>), dim3(n_kv, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    } else {
        hipLaunchKernelGGL(qsa_verify_splitk_devpos_q8_kernel, dim3(n_kv, T, kVerifyQsaSplits), dim3(gqa * 32), 0, stream,
                           q_fp16, k_q8, k_sc, v_q8, v_sc, part_o, part_m, part_l, T, n_head, n_kv, hd, pos0_ptr, max_seq, scale);
    }
    hipLaunchKernelGGL(qsa_verify_splitk_merge_gated_devpos_kernel, dim3(n_head, T), dim3(32), 0, stream,
                       part_o, part_m, part_l, q_full, out_f32, T, n_head, hd);
}

} // namespace uka::kernels
