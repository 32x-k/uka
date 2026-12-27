#pragma once
#include "exl3_kernels.hpp"

// Greedy-only index for the fixed Int8W32 vocabulary head. The original
// table is always resident. Cache its upper bit planes to rule out rows
// that cannot win, then compute every surviving logit with int8w32_dot.
// This buffer cannot be used for sampling, logit dumps or probabilities.
namespace nano::head_index {
static_assert(D == 3072);
struct State {
  float norm[2];
  int lower[2];
  int invalid;
};
// Signed ordering for atomicMax. The key is monotone on finite values.
__device__ __forceinline__ int key(float x) {
  unsigned u = __float_as_uint(x);
  return int((u >> 31) ? (u ^ 0x7fffffff) : u);
}

// If u is the biased high nibble, the midpoint c is 16*u - 120.5.
// For each channel the residual r = (q - c)*s has magnitude between
// 0.5*|s| and 7.5*|s|. Products by the binary16 scale s are exact in
// binary32. Cauchy-Schwarz bounds the real dot error by ||r|| * ||x||.
//
// The full dot has 96 FMAs and five reduction steps. The midpoint dot
// has a shorter dependency chain. Both coefficient norms are <= 256*||r||,
// so even allowing 128 roundings each gives a combined error below
// 2 * 256 * gamma(128) < 0.004 times ||r|| * ||x||, with
// gamma(n) = n*2^-24/(1-n*2^-24). Use 1.012 for both dots, the two
// norms (<=101 additions each), and the final upper-bound addition.
// A floor on ||x||^2 and an absolute guard also cover tiny inputs.
__global__ void pack(const int8_t *q, const __half *s, uint32_t *hi, float *rad,
                     State *ws, int local) {
  const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  // A nonfinite suffix can also change argmax partition validity.
  // Validate it even though it is evaluated in full on the peer.
  if (r >= local) {
    for (int g = lane; g < 96; g += 32)
      if (!isfinite(float(s[r * 96 + g])))
        atomicExch(&ws->invalid, 1);
    return;
  }
  float sq = 0;
#pragma unroll
  for (int g = 0; g < 3; g++) {
    int j = r * 96 + g * 32 + lane;
    uint4 a = reinterpret_cast<const uint4 *>(q)[j * 2];
    uint4 b = reinterpret_cast<const uint4 *>(q)[j * 2 + 1];
    float scale = float(s[j]);
    uint4 p;
    if (!isfinite(scale))
      atomicExch(&ws->invalid, 1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      p[i] = (((a[i] >> 4) & 0x0f0f0f0fu) | (b[i] & 0xf0f0f0f0u)) ^ 0x88888888u;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        float lo = (float((a[i] >> (8 * k)) & 15) - 7.5f) * scale;
        float up = (float((b[i] >> (8 * k)) & 15) - 7.5f) * scale;
        sq = fmaf(lo, lo, sq);
        sq = fmaf(up, up, sq);
      }
    }
    reinterpret_cast<uint4 *>(hi)[j] = p;
  }
  sq = uka::rdna::sum32_lane0(sq);
  if (!lane)
    rad[r] = sqrtf(sq) * 1.012f;
}

template <int M> __global__ void start(const float *x, State *ws) {
  int t = threadIdx.x % 32, m = threadIdx.x / 32;
  float sum = 0;
#pragma unroll 8
  for (int i = t; i < D; i += 32) {
    float a = x[m * D + i];
    sum = fmaf(a, a, sum);
  }
  sum = uka::rdna::sum32_lane0(sum);
  if (!t) {
    // Keep the whole row for exceptional inputs. Below this limit
    // ||x|| < 2^51, far from overflow even at the largest FP16 scale.
    ws->norm[m] =
        !ws->invalid && sum < 0x1p100f ? sqrtf(sum + 1e-23f) : INFINITY;
    ws->lower[m] = key(-INFINITY);
  }
}

template <int M>
__global__ void score(const uint32_t *__restrict__ hi,
                      const __half *__restrict__ s, const float *__restrict__ x,
                      float *__restrict__ y, int n) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float a[M]{};
#pragma unroll 1
  for (int g = 0; g < 3; g++) {
    int group = g * 32 + lane, ix = row * 96 + group;
    uint4 p = reinterpret_cast<const uint4 *>(hi)[ix];
    float scale = float(s[ix]);
    float b[M][2]{};
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          float v = float((p[i] >> (8 * k + 4 * h)) & 15) * 16.f - 120.5f;
#pragma unroll
          for (int m = 0; m < M; m++)
            b[m][h] =
                fmaf(v, x[m * D + group * 32 + h * 16 + i * 4 + k], b[m][h]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; m++)
      a[m] = fmaf(scale, b[m][0] + b[m][1], a[m]);
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float t = uka::rdna::sum32_lane0(a[m]);
    if (!lane)
      y[m * n + row] = t;
  }
}

// Select one row per 128 on the inexpensive scores. Its exact score
// is a lower bound on the winning score regardless of seed quality.
template <int M>
__global__ void seed(const int8_t *q, const __half *scales, const float *x,
                     const float *y, int n, State *ws) {
  int lane = threadIdx.x % 32, m = blockIdx.y;
  int start = (blockIdx.x * 4 + threadIdx.x / 32) * 128;
  int k = start + lane;
  float a = y[m * n + k];
#pragma unroll
  for (int i = 1; i < 4; i++) {
    int j = start + lane + i * 32;
    float b = y[m * n + j];
    if (b > a) {
      k = j;
      a = b;
    }
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) {
    float b = __shfl_down(a, i);
    int j = __shfl_down(k, i);
    if (b > a) {
      k = j;
      a = b;
    }
  }
  int row = __shfl(k, 0);
  float out[1];
  int8w32_dot<1>(q, scales, x + m * D, row, D, out);
  if (!lane && isfinite(out[0]) && isfinite(ws->norm[m]))
    atomicMax(ws->lower + m, key(out[0]));
}

// Retain ties and the union of the candidate sets across both rows.
// Every other logit is strictly below a known, retained score.
template <int M>
__global__ void refine(const int8_t *q, const __half *scales, const float *x,
                       float *y, const float *rad, int n, State *ws) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  bool keep = false;
#pragma unroll
  for (int m = 0; m < M; m++) {
    float z = (lane ? 0.f : y[m * n + row]) + (rad[row] * ws->norm[m] + 1.e-9f);
    keep = keep || !isfinite(z) || key(z) >= ws->lower[m];
  }
  float out[M];
  keep = __shfl(int(keep), 0);
  if (keep)
    int8w32_dot<M>(q, scales, x, row, D, out);
  if (!lane) {
#pragma unroll
    for (int m = 0; m < M; m++)
      y[m * n + row] = keep ? out[m] : -INFINITY;
  }
}

template <int M>
void launch(const int8_t *q, const __half *scales, const uint32_t *hi,
            const float *rad, const float *x, float *y, int local, int n,
            State *ws, hipStream_t s) {
  static_assert(M == 1 || M == 2);
  require(local > 0 && local <= n && local % 512 == 0);
  start<M><<<1, M * 32, 0, s>>>(x, ws);
  score<M><<<local / 4, 128, 0, s>>>(hi, scales, x, y, n);
  seed<M><<<dim3(local / 512, M), 128, 0, s>>>(q, scales, x, y, n, ws);
  refine<M><<<local / 4, 128, 0, s>>>(q, scales, x, y, rad, n, ws);
}
} // namespace nano::head_index
