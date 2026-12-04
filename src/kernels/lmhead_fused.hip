#include "uka/lmhead_fused.hpp"
#include "uka/rdna4_cache_hint.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Fused LM-Head + exact argmax kernels. Each stage-1 kernel replicates the
// dot-product accumulation order of the unfused kernel it replaces (per-row
// results are placement-independent, so only the epilogue differs), applies
// ban_mask + repeat_penalty in apply_logit_bias_kernel order, then reduces
// the block's rows to a single (value, index) partial with the same
// "greater wins, lowest index on ties" rule as argmax_f32_kernel.

namespace uka::kernels {
namespace {

constexpr int kLmhWaves = 8; // rows per stage-1 block (one wave each)
constexpr int kLmhTileT = 8; // tokens per block.y tile, matches prefill kTileT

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

__device__ __forceinline__ float4 load_f4(const float* p, int idx) {
    return *reinterpret_cast<const float4*>(p + idx);
}

__device__ __forceinline__ uint32_t f32_sortable_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float sortable_key_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    return __uint_as_float(u);
}

// ban penalty first, then one repeat-penalty step per histogram occurrence —
// identical order to apply_logit_bias_kernel / argmax_f32_kernel.
__device__ __forceinline__ float lmh_penalize(float v, int idx,
                                              const uint8_t* __restrict__ ban_mask, float ban_penalty,
                                              const uint32_t* __restrict__ tok_hist, float repeat_penalty) {
    if (ban_mask && ban_mask[idx]) v += ban_penalty;
    if (tok_hist) {
        for (uint32_t c = tok_hist[idx]; c; --c)
            v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
    }
    return v;
}

// (value, index): greater wins, lowest index on exact ties (argmax_f32_kernel).
__device__ __forceinline__ void lmh_best(float& best, int32_t& best_i, float v, int32_t i) {
    if (v > best || (v == best && i < best_i)) { best = v; best_i = i; }
}

// ------------------------- Stage-1 kernels ----------------------------------

// T = 1 decode: row-blocked UKA_Q8 GEMV + fused exact argmax epilogue.
// Each row keeps the same b-order and same wave reduction as
// gemv_uka_q8_f32_kernel; row blocking only reuses activation loads across
// independent rows, so per-row logits remain bit-identical.
template <int RROWS>
__global__ void lmh_gemv_uka_q8_argmax_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ x,
    const uint8_t* __restrict__ ban_mask, float ban_penalty,
    const uint32_t* __restrict__ tok_hist, float repeat_penalty,
    LmhPart* __restrict__ part, int N, int K) {
    constexpr int kRowsPerBlock = kLmhWaves * RROWS;
    __shared__ float   s_val[kRowsPerBlock];
    __shared__ int32_t s_idx[kRowsPerBlock];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kLmhWaves + wave) * RROWS;
    const int nb = K >> 5;
    const int blk_sub = lane >> 1;
    const int half_b  = (lane & 1) << 4;
    float acc[RROWS];
    #pragma unroll
    for (int r = 0; r < RROWS; ++r) acc[r] = 0.0f;

    for (int b = blk_sub; b < nb; b += 16) {
        const int base_k = (b << 5) + half_b;
        const float4 x0 = load_f4(x, base_k + 0);
        const float4 x1 = load_f4(x, base_k + 4);
        const float4 x2 = load_f4(x, base_k + 8);
        const float4 x3 = load_f4(x, base_k + 12);
        #pragma unroll
        for (int r = 0; r < RROWS; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
            const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
            const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(reinterpret_cast<const uint4*>(w_qs_row + base_k));
            const float d   = fp16_to_f32(w_sc_row[b]);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            float s = 0.0f;
            s = fmaf(float(q[ 0]), x0.x, s); s = fmaf(float(q[ 1]), x0.y, s);
            s = fmaf(float(q[ 2]), x0.z, s); s = fmaf(float(q[ 3]), x0.w, s);
            s = fmaf(float(q[ 4]), x1.x, s); s = fmaf(float(q[ 5]), x1.y, s);
            s = fmaf(float(q[ 6]), x1.z, s); s = fmaf(float(q[ 7]), x1.w, s);
            s = fmaf(float(q[ 8]), x2.x, s); s = fmaf(float(q[ 9]), x2.y, s);
            s = fmaf(float(q[10]), x2.z, s); s = fmaf(float(q[11]), x2.w, s);
            s = fmaf(float(q[12]), x3.x, s); s = fmaf(float(q[13]), x3.y, s);
            s = fmaf(float(q[14]), x3.z, s); s = fmaf(float(q[15]), x3.w, s);
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < RROWS; ++r) {
        const float red = wave32_sum(acc[r]);
        const int row = row0 + r;
        if (lane == 0) {
            const int slot = wave * RROWS + r;
            if (row < N) {
                s_val[slot] = lmh_penalize(red, row, ban_mask, ban_penalty, tok_hist, repeat_penalty);
                s_idx[slot] = row;
            } else {
                s_val[slot] = __int_as_float(0xFF800000); // -inf: never wins a real slot
                s_idx[slot] = 0x7FFFFFFF;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best = s_val[0]; int32_t bi = s_idx[0];
        #pragma unroll
        for (int w = 1; w < kRowsPerBlock; ++w) lmh_best(best, bi, s_val[w], s_idx[w]);
        part[blockIdx.x].v = best;
        part[blockIdx.x].i = bi;
    }
}

// T = 2..15 (and any T when the WMMA/exact-t paths do not apply): one wave per
// row, 8 rows x up to 8 tokens per block. Inner loop identical to
// gemm_uka_q8_tile8_kernel.
__global__ void lmh_gemm_uka_q8_tile8_argmax_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ X,
    const uint8_t* __restrict__ ban_mask, float ban_penalty,
    const uint32_t* __restrict__ tok_hist, float repeat_penalty,
    LmhPart* __restrict__ part, int nbx, int T, int N, int K) {
    __shared__ float   s_val[kLmhWaves][kLmhTileT];
    __shared__ int32_t s_idx[kLmhWaves][kLmhTileT];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * kLmhWaves + wave;
    const int t0   = blockIdx.y * kLmhTileT;
    const int nt   = min(kLmhTileT, T - t0);
    if (row < N) {
        const int nb = K >> 5;
        const int8_t* w_qs_row = W_qs + static_cast<size_t>(row) * K;
        const uint16_t* w_sc_row = W_sc + static_cast<size_t>(row) * nb;
        const int blk_sub = lane >> 1;
        const int half_b  = (lane & 1) << 4;
        float acc[kLmhTileT] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b = blk_sub; b < nb; b += 16) {
            const int base_k = (b << 5) + half_b;
            const uint4 raw = *reinterpret_cast<const uint4*>(w_qs_row + base_k);
            const float d   = fp16_to_f32(w_sc_row[b]);
            const int8_t* q = reinterpret_cast<const int8_t*>(&raw);
            #pragma unroll
            for (int ti = 0; ti < kLmhTileT; ++ti) {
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
        for (int ti = 0; ti < kLmhTileT; ++ti) {
            if (ti < nt) {
                const float v = wave32_sum(acc[ti]); // warp-collective: all lanes
                if (lane == 0) {
                    s_val[wave][ti] = lmh_penalize(v, row,
                                                   ban_mask, ban_penalty, tok_hist, repeat_penalty);
                    s_idx[wave][ti] = row;
                }
            }
        }
    } else if (lane == 0) {
        #pragma unroll
        for (int ti = 0; ti < kLmhTileT; ++ti) {
            s_val[wave][ti] = __int_as_float(0xFF800000);
            s_idx[wave][ti] = 0x7FFFFFFF;
        }
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < nt) {
        const int ti = static_cast<int>(threadIdx.x);
        float best = s_val[0][ti]; int32_t bi = s_idx[0][ti];
        #pragma unroll
        for (int w = 1; w < kLmhWaves; ++w) lmh_best(best, bi, s_val[w][ti], s_idx[w][ti]);
        part[static_cast<size_t>(t0 + ti) * nbx + blockIdx.x].v = best;
        part[static_cast<size_t>(t0 + ti) * nbx + blockIdx.x].i = bi;
    }
}

// T = 4/5/6: same accumulation order as gemm_uka_q8_exact_t_kernel (weights
// pre-scaled into w[] before the fma chain, matching that kernel bit-exactly).
template <int kT>
__global__ void lmh_gemm_uka_q8_exact_t_argmax_kernel(
    const int8_t* __restrict__ W_qs,
    const uint16_t* __restrict__ W_sc,
    const float* __restrict__ X,
    const uint8_t* __restrict__ ban_mask, float ban_penalty,
    const uint32_t* __restrict__ tok_hist, float repeat_penalty,
    LmhPart* __restrict__ part, int nbx, int N, int K) {
    __shared__ float   s_val[kLmhWaves][kT];
    __shared__ int32_t s_idx[kLmhWaves][kT];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * kLmhWaves + wave;
    if (row < N) {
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
            float w[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = d * float(q[i]);
            #pragma unroll
            for (int ti = 0; ti < kT; ++ti) {
                const float* xt = X + static_cast<size_t>(ti) * K + base_k;
                const float4 x0 = load_f4(xt, 0), x1 = load_f4(xt, 4), x2 = load_f4(xt, 8), x3 = load_f4(xt, 12);
                float s = acc[ti];
                s = fmaf(w[ 0], x0.x, s); s = fmaf(w[ 1], x0.y, s); s = fmaf(w[ 2], x0.z, s); s = fmaf(w[ 3], x0.w, s);
                s = fmaf(w[ 4], x1.x, s); s = fmaf(w[ 5], x1.y, s); s = fmaf(w[ 6], x1.z, s); s = fmaf(w[ 7], x1.w, s);
                s = fmaf(w[ 8], x2.x, s); s = fmaf(w[ 9], x2.y, s); s = fmaf(w[10], x2.z, s); s = fmaf(w[11], x2.w, s);
                s = fmaf(w[12], x3.x, s); s = fmaf(w[13], x3.y, s); s = fmaf(w[14], x3.z, s); s = fmaf(w[15], x3.w, s);
                acc[ti] = s;
            }
        }
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            const float v = wave32_sum(acc[ti]); // warp-collective: all lanes
            if (lane == 0) {
                s_val[wave][ti] = lmh_penalize(v, row,
                                               ban_mask, ban_penalty, tok_hist, repeat_penalty);
                s_idx[wave][ti] = row;
            }
        }
    } else if (lane == 0) {
        #pragma unroll
        for (int ti = 0; ti < kT; ++ti) {
            s_val[wave][ti] = __int_as_float(0xFF800000);
            s_idx[wave][ti] = 0x7FFFFFFF;
        }
    }
    __syncthreads();
    if (threadIdx.x < kT) {
        const int ti = threadIdx.x;
        float best = s_val[0][ti]; int32_t bi = s_idx[0][ti];
        #pragma unroll
        for (int w = 1; w < kLmhWaves; ++w) lmh_best(best, bi, s_val[w][ti], s_idx[w][ti]);
        part[static_cast<size_t>(ti) * nbx + blockIdx.x].v = best;
        part[static_cast<size_t>(ti) * nbx + blockIdx.x].i = bi;
    }
}

using half8  = _Float16 __attribute__((ext_vector_type(8)));
using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

template <typename T>
__device__ __forceinline__ half16 load_h16(const T* p) {
    half16 v;
    uint4* dv = reinterpret_cast<uint4*>(&v);
    dv[0] = *reinterpret_cast<const uint4*>(p);
    dv[1] = *reinterpret_cast<const uint4*>(p + 8);
    return v;
}

// T >= 16 verify path: identical staging + WMMA accumulation to
// gemm_wmma_64x128x32_kernel<WMode=2> (UKA_Q8). The Y store is replaced by a
// penalized packed-key (sortable float << 32 | ~col) shared-memory atomicMax
// per row, emitting one partial per (128-col tile, token).
__global__ void lmh_wmma_uka_q8_argmax_kernel(
    const int8_t* __restrict__ W,
    const float* __restrict__ X,
    const uint8_t* __restrict__ ban_mask, float ban_penalty,
    const uint32_t* __restrict__ tok_hist, float repeat_penalty,
    LmhPart* __restrict__ part, int nbx, int T, int N, int K) {
    __shared__ _Float16 s_A[64][40];
    __shared__ _Float16 s_B[128][40];
    __shared__ unsigned long long s_pack[64];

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
    const uint16_t* W_sc = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * K);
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
                const float d = fp16_to_f32(W_sc[static_cast<size_t>(gn) * nb + (k0 >> 5)]);
                const uint2 raw = *reinterpret_cast<const uint2*>(W + static_cast<size_t>(gn) * K + k0 + load_c);
                const int8_t* qp = reinterpret_cast<const int8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_B[br][load_c + i] = (_Float16)(d * float(qp[i]));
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

    for (int i = tid; i < 64; i += 256) s_pack[i] = 0ull;
    __syncthreads();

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
        const auto commit = [&](int r, int col, float v) {
            if (r >= T || col >= N) return;
            const float pv = lmh_penalize(v, col, ban_mask, ban_penalty, tok_hist, repeat_penalty);
            atomicMax(&s_pack[r - m0],
                      (static_cast<unsigned long long>(f32_sortable_key(pv)) << 32) |
                      (0xFFFFFFFFull - static_cast<unsigned>(col)));
        };
        commit(r0, col0, c00[i]);
        commit(r0, col1, c01[i]);
        commit(r1, col0, c10[i]);
        commit(r1, col1, c11[i]);
    }
    __syncthreads();
    const int rows_here = min(64, T - m0);
    for (int lr = tid; lr < rows_here; lr += 256) {
        const unsigned long long key = s_pack[lr];
        LmhPart& p = part[static_cast<size_t>(m0 + lr) * nbx + blockIdx.x];
        p.v = sortable_key_f32(static_cast<uint32_t>(key >> 32));
        p.i = static_cast<int32_t>(0xFFFFFFFFull - (key & 0xFFFFFFFFull));
    }
}

// ------------------------- Stage-2 reduce -----------------------------------

// grid = T blocks, 256 threads: fold the nbx partials of one token with the
// same tie-break and init semantics as argmax_f32_kernel.
__global__ void lmh_argmax_reduce_kernel(const LmhPart* __restrict__ part,
                                       int nbx, int32_t* __restrict__ out_id) {
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    const LmhPart* row = part + static_cast<size_t>(blockIdx.x) * nbx;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float best = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < nbx; i += 256) {
        const float v = row[i].v;
        const int32_t idx = row[i].i;
        if (v > best || (v == best && idx < best_i)) { best = v; best_i = idx; }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor(best, mask, 32);
        int32_t oi = __shfl_xor(best_i, mask, 32);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wave] = best; s_idx[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        int32_t idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = __shfl_xor(v, mask, 32);
            int32_t oi = __shfl_xor(idx, mask, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_id[blockIdx.x] = idx;
    }
}

// Grow-only device workspace. Retired buffers stay allocated: kernel args
// baked into captured HIP graphs hold their addresses (same rule as the MoE
// partial buffer in exl3_ops.hip).
LmhPart* g_lmh_part = nullptr;
size_t   g_lmh_part_cap = 0;
LmhPart* g_lmh_retired[64];
int      g_lmh_nretired = 0;

} // namespace

LmhPart* lmhead_partials(size_t n) {
    if (g_lmh_part && g_lmh_part_cap >= n) return g_lmh_part;
    void* p = nullptr;
    if (hipMalloc(&p, n * sizeof(LmhPart)) != hipSuccess) return nullptr;
    if (const char* fe = getenv("UKA_ALLOC_FILL"); fe && atoi(fe) >= 0) {
        const char* t255 = getenv("UKA_ALLOC_FILL255");
        hipMemset(p, t255 && strstr("lmh_part", t255) ? 255 : atoi(fe),
                  n * sizeof(LmhPart));
        hipDeviceSynchronize();
    }
    if (g_lmh_part && g_lmh_nretired < 64) g_lmh_retired[g_lmh_nretired++] = g_lmh_part;
    g_lmh_part = static_cast<LmhPart*>(p);
    g_lmh_part_cap = n;
    return g_lmh_part;
}

bool reserve_lmhead_argmax_ws(int vocab, int max_t) {
    if (vocab < 1 || max_t < 1) return false;
    return lmhead_partials(size_t(max_t) * size_t((vocab + kLmhWaves - 1) / kLmhWaves)) != nullptr;
}

void launch_lmhead_argmax_reduce(const LmhPart* parts, int nbx, int T,
                                 int32_t* out_ids, hipStream_t stream) {
    hipLaunchKernelGGL(lmh_argmax_reduce_kernel, dim3(T), dim3(256), 0, stream,
                       parts, nbx, out_ids);
}

bool launch_lmhead_argmax(TensorType type, const void* W, const float* X,
                          int T, int N, int K,
                          const uint8_t* ban_mask, float ban_penalty,
                          const uint32_t* tok_hist, float repeat_penalty,
                          int32_t* out_ids, hipStream_t stream) {
    if (type != TensorType::UKA_Q8 || !W || !X || !out_ids || T < 1 || N < 1 || (K & 31) != 0)
        return false;
    const int8_t* wq = static_cast<const int8_t*>(W);
    const uint16_t* ws = reinterpret_cast<const uint16_t*>(wq + static_cast<size_t>(N) * K);

    // Mirror launch_gemv / launch_gemm dispatch so the epilogue always wraps
    // bit-identical dot math; shapes that would take a different kernel in the
    // unfused path (small-N split-K, 64x64 WMMA tile) fall back instead.
    if (T == 1) {
        if (N <= 512 && K >= 2048) return false; // gemv_uka_q8_f32_small_n path
        constexpr int kDecodeRows = 2;
        const int nbx = (N + kLmhWaves * kDecodeRows - 1) / (kLmhWaves * kDecodeRows);
        LmhPart* part = lmhead_partials(size_t(T) * nbx);
        if (!part) return false;
        hipLaunchKernelGGL((lmh_gemv_uka_q8_argmax_kernel<kDecodeRows>), dim3(nbx), dim3(kLmhWaves * 32), 0, stream,
                           wq, ws, X, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, N, K);
        launch_lmhead_argmax_reduce(part, nbx, 1, out_ids, stream);
        return true;
    }
    if (T >= 16 && N >= 64 && (K & 31) == 0) {
        if (N < 128) return false; // unfused path would use gemm_wmma_64x64x32_kernel
        const int nbx = (N + 127) / 128;
        LmhPart* part = lmhead_partials(size_t(T) * nbx);
        if (!part) return false;
        hipLaunchKernelGGL(lmh_wmma_uka_q8_argmax_kernel, dim3(nbx, (T + 63) / 64), dim3(256), 0, stream,
                           wq, X, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, nbx, T, N, K);
        launch_lmhead_argmax_reduce(part, nbx, T, out_ids, stream);
        return true;
    }
    if (T == 4 || T == 5 || T == 6) {
        if (N <= 512 && K >= 2048) return false; // small-N split-K exact-t path
        const int nbx = (N + kLmhWaves - 1) / kLmhWaves;
        LmhPart* part = lmhead_partials(size_t(T) * nbx);
        if (!part) return false;
        const dim3 grid(nbx);
        if (T == 4) {
            hipLaunchKernelGGL((lmh_gemm_uka_q8_exact_t_argmax_kernel<4>), grid, dim3(kLmhWaves * 32), 0, stream,
                               wq, ws, X, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, nbx, N, K);
        } else if (T == 5) {
            hipLaunchKernelGGL((lmh_gemm_uka_q8_exact_t_argmax_kernel<5>), grid, dim3(kLmhWaves * 32), 0, stream,
                               wq, ws, X, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, nbx, N, K);
        } else {
            hipLaunchKernelGGL((lmh_gemm_uka_q8_exact_t_argmax_kernel<6>), grid, dim3(kLmhWaves * 32), 0, stream,
                               wq, ws, X, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, nbx, N, K);
        }
        launch_lmhead_argmax_reduce(part, nbx, T, out_ids, stream);
        return true;
    }
    const int nbx = (N + kLmhWaves - 1) / kLmhWaves;
    LmhPart* part = lmhead_partials(size_t(T) * nbx);
    if (!part) return false;
    hipLaunchKernelGGL(lmh_gemm_uka_q8_tile8_argmax_kernel, dim3(nbx, (T + kLmhTileT - 1) / kLmhTileT),
                       dim3(kLmhWaves * 32), 0, stream,
                       wq, ws, X, ban_mask, ban_penalty, tok_hist, repeat_penalty, part, nbx, T, N, K);
    launch_lmhead_argmax_reduce(part, nbx, T, out_ids, stream);
    return true;
}

} // namespace uka::kernels
