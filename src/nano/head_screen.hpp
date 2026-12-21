#pragma once
#include "kernels.hpp"

// The output head is a 262144 by 3072 BF16 GEMV, so a single decode step reads
// 1.6 GiB of weights to produce one token. Screening replaces that read with an
// 8-bit copy of the head and an exact recomputation of the few rows that can
// still win.
//
// Stage 1 computes s_i = q_i . x from a per-32 int8 copy of every row and keeps
// the row when
//   s_i + rad_i*|x|_2 + eps*l1_i*|x|_inf >= max_j (s_j - rad_j*|x|_2 - eps*l1_j*|x|_inf)
// where rad_i is the L2 norm of the row's int8 rounding error and l1_i its L1
// norm. |w_i.x - s_i| <= rad_i*|x|_2 bounds the weight rounding, and the FP32
// accumulation of either dot product stays within eps*l1_i*|x|_inf of the exact
// value, so every row that the full head could rank first survives. Stage 2
// then runs the same kernel the full head uses on those rows, which makes the
// reported top-1 index identical to the full head's, not merely close.
//
// 4 bits is not enough for this head: its int4 rounding error is about seven
// times the spread of the scores themselves, so the bound keeps every row.
// Eight bits bring it to about 0.4 sigma, which selects a handful of rows.
struct HeadRow {
  float rad, l1;
};
struct HeadNorm {
  float l2[4], inf[4];
};
// 96 lane-local additions plus the five-step wave reduction, doubled for the
// two dot products and rounded up.
static constexpr float head_eps = 4e-5f;

// One warp per row: every lane owns whole 32-weight groups, so the group scale
// is a plain scalar and the 32 packed bytes of a group are two 16-byte stores.
__global__ void head_quantize(const BF *w, byte *packed, BF *scale,
                              HeadRow *rows, int cols) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  int groups = cols / 32;
  float rad = 0, l1 = 0;
  for (int g = lane; g < groups; g += 32) {
    const BF *src = w + size_t(row) * cols + g * 32;
    float peak = 0;
    for (int k = 0; k < 32; k++)
      peak = fmaxf(peak, fabsf(expand(src[k])));
    // 255 levels in -127..127 with a linear scale.
    float s = peak / 127.f;
    BF stored = bf(s);
    scale[size_t(row) * groups + g] = stored;
    float d = expand(stored), inv = d > 0 ? 1.f / d : 0.f;
    // Build the two 16-byte stores in registers: a byte array would land in
    // scratch and the load-time pass would no longer be scratch free.
    unsigned words[8] = {};
    for (int k = 0; k < 32; k++) {
      float v = expand(src[k]);
      int c = max(-127, min(127, int(rintf(v * inv))));
      words[k / 4] |= unsigned(byte(c + 128)) << (8 * (k % 4));
      float e = v - c * d;
      rad += e * e;
      l1 += fabsf(v);
    }
    byte *dst = packed + size_t(row) * cols + g * 32;
    *reinterpret_cast<uint4 *>(dst) =
        uint4{words[0], words[1], words[2], words[3]};
    *reinterpret_cast<uint4 *>(dst + 16) =
        uint4{words[4], words[5], words[6], words[7]};
  }
  for (int o = 16; o; o /= 2) {
    rad += __shfl_down(rad, o);
    l1 += __shfl_down(l1, o);
  }
  if (!lane)
    rows[row] = {sqrtf(rad), l1};
}
// Stage 1. Each lane owns three 32-weight groups of its row and reads them as
// two 16-byte loads, so the 8-bit copy streams at full width while the lane to
// K order (lane, lane+32, ...) still bounds the accumulation error the same way
// the exact kernel does.
template <int M>
__global__ void head_screen(const byte *packed, const BF *scale, const float *x,
                            float *scores, int cols) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  int groups = cols / 32;
  float a[M] = {};
  for (int g = lane; g < groups; g += 32) {
    float s = expand(scale[size_t(row) * groups + g]);
    const byte *src = packed + size_t(row) * cols + g * 32;
    for (int h = 0; h < 2; h++) {
      uint4 v = *reinterpret_cast<const uint4 *>(src + h * 16);
      unsigned word[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        float code[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
          code[k] = float(int((word[q] >> (8 * k)) & 255) - 128) * s;
#pragma unroll
        for (int m = 0; m < M; m++) {
          const float4 *xs = reinterpret_cast<const float4 *>(
              x + size_t(m) * cols + g * 32 + h * 16 + q * 4);
          float4 xv = xs[0];
          a[m] += code[0] * xv.x;
          a[m] += code[1] * xv.y;
          a[m] += code[2] * xv.z;
          a[m] += code[3] * xv.w;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = sum32(a[m]);
    if (!lane)
      scores[size_t(m) * gridDim.x * 8 + row] = v;
  }
}
// Order preserving float key: monotone in the float and comparable as a
// signed int, so atomicMax and a single pass of the bound stay exact.
__host__ __device__ int head_key(float f) {
  unsigned u = __builtin_bit_cast(unsigned, f);
  return int(((u & 0x80000000u) ? ~u : (u | 0x80000000u)) ^ 0x80000000u);
}
__host__ __device__ float head_unkey(int k) {
  unsigned u = unsigned(k) ^ 0x80000000u;
  return bits((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}
template <int M>
__global__ void head_reset(int *lower) {
  if (threadIdx.x < M)
    lower[threadIdx.x] = head_key(-INFINITY);
}
// Lower bound on the best exact score: every row satisfies B_i >= score_i -
// pad_i, so the maximum of that expression is a bound the winner must reach.
template <int M>
__global__ void head_lower(const float *scores, const HeadRow *rows, int n,
                           HeadNorm norm, int *lower) {
  float best[M];
#pragma unroll
  for (int m = 0; m < M; m++)
    best[m] = -INFINITY;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    HeadRow r = rows[i];
#pragma unroll
    for (int m = 0; m < M; m++)
      best[m] = fmaxf(best[m], scores[size_t(m) * n + i] -
                                   (r.rad * norm.l2[m] +
                                    head_eps * r.l1 * norm.inf[m]));
  }
  __shared__ float shared[M][8];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int m = 0; m < M; m++) {
    for (int o = 16; o; o /= 2)
      best[m] = fmaxf(best[m], __shfl_down(best[m], o));
    if (!lane)
      shared[m][warp] = best[m];
  }
  __syncthreads();
  if (threadIdx.x < M) {
    float v = shared[threadIdx.x][0];
    for (int w = 1; w < 8; w++)
      v = fmaxf(v, shared[threadIdx.x][w]);
    atomicMax(lower + threadIdx.x, head_key(v));
  }
}
template <int M>
__global__ void head_select(const float *scores, const HeadRow *rows, int n,
                            HeadNorm norm, const int *lower, int *list,
                            int *count, int cap) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    HeadRow r = rows[i];
#pragma unroll
    for (int m = 0; m < M; m++) {
      float pad = r.rad * norm.l2[m] + head_eps * r.l1 * norm.inf[m];
      if (scores[size_t(m) * n + i] + pad >= head_unkey(lower[m])) {
        int slot = atomicAdd(count, 1);
        if (slot < cap)
          list[slot] = i;
        break;
      }
    }
  }
}
// Stage 2. Same lane to K order, same BF16 expansion and the same wave
// reduction as the full head, so a surviving row keeps its exact score.
template <int M>
__global__ void head_exact(const BF *w, const int *list, const int *count,
                           const float *x, float *scores, int cols, int cap) {
  int k = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  int n = min(*count, cap), row = k < n ? list[k] : -1;
  float a[M] = {};
  if (row >= 0) {
    const BF *src = w + size_t(row) * cols;
#pragma unroll 8
    for (int j = lane; j < cols; j += 32) {
      float v = expand(src[j]);
#pragma unroll
      for (int m = 0; m < M; m++)
        a[m] += v * x[size_t(m) * cols + j];
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = sum32(a[m]);
    if (!lane)
      scores[size_t(m) * cap + k] = row >= 0 ? v : -INFINITY;
  }
}
// The full head keeps the first maximum, so a tie is resolved on the row index.
template <int M>
__global__ void head_best(const float *scores, const int *list,
                          const int *count, int *best, int cap) {
  int m = blockIdx.x, lane = threadIdx.x, n = min(*count, cap);
  float bv = -INFINITY;
  int bi = INT32_MAX;
  for (int k = lane; k < n; k += blockDim.x) {
    float v = scores[size_t(m) * cap + k];
    int r = list[k];
    if (v > bv || (v == bv && r < bi)) {
      bv = v;
      bi = r;
    }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[lane] = bv;
  si[lane] = bi;
  __syncthreads();
  for (int s = blockDim.x / 2; s; s /= 2) {
    if (lane < s && (sv[lane + s] > sv[lane] ||
                     (sv[lane + s] == sv[lane] && si[lane + s] < si[lane]))) {
      sv[lane] = sv[lane + s];
      si[lane] = si[lane + s];
    }
    __syncthreads();
  }
  if (!lane)
    best[m] = si[0];
}
