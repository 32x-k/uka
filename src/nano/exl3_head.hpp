#pragma once
#include "exl3_kernels.hpp"

// Exact selection index for the fixed Int8W32 vocabulary head. The original
// table is always resident. Cache its upper bit planes to rule out rows
// that cannot win, then compute every surviving logit with int8w32_dot.
// Full-logit consumers and sampling with masks bypass this index.
namespace nano::head_index {
static_assert(D == 3072);
constexpr int bins = 256;
constexpr int capacity = 256;
constexpr int max_k = 128;

struct Entry {
  int32_t id;
  float score;
};
struct Shortlist {
  unsigned count;
  Entry entries[capacity];
};

struct State {
  float norm[4];
  int lower[4];
  int invalid;
  int witness[bins];
  Shortlist list;
  int32_t history[128];
  uint32_t marked[262144 / 32];
  alignas(16) float tile[4 * D];
};

// Index only unadjusted rows. Every recent token, whether penalized or
// boosted, is evaluated in full and passed to the original host sampler.
__global__ void mark_history(State *ws, int count, int n) {
  int i = threadIdx.x;
  for (int w = i; w < (n + 31) / 32; w += blockDim.x)
    ws->marked[w] = 0;
  __syncthreads();
  if (i < count) {
    const uint32_t id = ws->history[i];
    if (id < uint32_t(n))
      atomicOr(ws->marked + id / 32, 1u << (id % 32));
  }
}

__device__ __forceinline__ bool recent(const State *ws, int id) {
  return ws->marked[id / 32] & (1u << (id % 32));
}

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
//
// Top-k has a lower cutoff. An optional fifth bit gives a narrower
// interval: midpoint 8*u - 124.5 and residual magnitude in [.5, 3.5]
// times |s|. The coefficient ratio and rounding bounds still hold.
__global__ void pack(const int8_t *q, const __half *s, uint32_t *hi, float *rad,
                     State *ws, int local, uint32_t *fifth = nullptr,
                     float *radius5 = nullptr) {
  const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  // A nonfinite suffix can also change argmax partition validity.
  // Validate it even though it is evaluated in full on the peer.
  if (r >= local) {
    for (int g = lane; g < 96; g += 32)
      if (!isfinite(float(s[r * 96 + g])))
        atomicExch(&ws->invalid, 1);
    return;
  }
  float sq = 0, sq5 = 0;
#pragma unroll
  for (int g = 0; g < 3; g++) {
    int j = r * 96 + g * 32 + lane;
    uint4 a = reinterpret_cast<const uint4 *>(q)[j * 2];
    uint4 b = reinterpret_cast<const uint4 *>(q)[j * 2 + 1];
    float scale = float(s[j]);
    uint4 p;
    unsigned bits = 0;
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
        if (fifth) {
          unsigned u = (a[i] >> (8 * k)) & 15;
          unsigned v = (b[i] >> (8 * k)) & 15;
          bits |= (u >> 3) << (4 * i + k);
          bits |= (v >> 3) << (4 * i + k + 16);
          float l5 = (float(u & 7) - 3.5f) * scale;
          float h5 = (float(v & 7) - 3.5f) * scale;
          sq5 = fmaf(l5, l5, sq5);
          sq5 = fmaf(h5, h5, sq5);
        }
      }
    }
    reinterpret_cast<uint4 *>(hi)[j] = p;
    if (fifth)
      fifth[j] = bits;
  }
  sq = uka::rdna::sum32_lane0(sq);
  if (!lane)
    rad[r] = sqrtf(sq) * 1.012f;
  if (fifth) {
    sq5 = uka::rdna::sum32_lane0(sq5);
    if (!lane)
      radius5[r] = sqrtf(sq5) * 1.012f;
  }
}

template <int M> __global__ void start(const float *x, State *ws, int k) {
  if (k)
    for (int i = threadIdx.x; i < bins; i += blockDim.x) ws->witness[i] = key(-INFINITY);
  int t = threadIdx.x % 32, m = threadIdx.x / 32;
  float sum = 0;
#pragma unroll 8
  for (int i = t; i < D; i += 32) {
    float a = x[m * D + i];
    if constexpr (M == 4) {
      // Transpose each 32 x 32 block in groups of four FP32 values.
      int off = m * (D / 4) + (i / 1024) * 256 + (t / 4) * 32 + i / 32 % 32;
      ws->tile[off * 4 + t % 4] = a;
    }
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

template <int M, bool Fine>
__global__ void score(const uint32_t *__restrict__ hi,
                      const __half *__restrict__ s, const float *__restrict__ x,
                      float *__restrict__ y, int n,
                      const uint32_t *__restrict__ fifth) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float a[M]{};
#pragma unroll 1
  for (int g = 0; g < 3; g++) {
    int group = g * 32 + lane, ix = row * 96 + group;
    uint4 p = reinterpret_cast<const uint4 *>(hi)[ix];
    const unsigned bits = Fine ? fifth[ix] : 0;
    float scale = float(s[ix]);
    float b[M][2]{};
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          unsigned u = (p[i] >> (8 * k + 4 * h)) & 15;
          float v;
          if constexpr (Fine) {
            unsigned lo = (bits >> (4 * i + k + 16 * h)) & 1;
            v = float(2 * u + lo) * 8.f - 124.5f;
          } else {
            v = float(u) * 16.f - 120.5f;
          }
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

// Four adjacent vocabulary rows share the same 16-byte activation loads.
// Keep each midpoint dot's original two sums per scale and lane reduction.
__global__ void score_four(const uint32_t *__restrict__ hi,
                           const __half *__restrict__ s,
                           const float4 *__restrict__ x,
                           float *__restrict__ y, int n) {
  const int first = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
  const int lane = threadIdx.x % 32;
  float a[4][4]{};
#pragma unroll 1
  for (int g = 0; g < 3; ++g) {
    uint4 p[4];
    float scale[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int j = (first + r) * 96 + g * 32 + lane;
      p[r] = reinterpret_cast<const uint4 *>(hi)[j];
      scale[r] = float(s[j]);
    }
    float b[4][4][2]{};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float4 tile[4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
          tile[m] = x[m * (D / 4) + g * 256 + (4 * h + i) * 32 + lane];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            unsigned u = (p[r][i] >> (8 * k + 4 * h)) & 15;
            float v = float(u) * 16.f - 120.5f;
#pragma unroll
            for (int m = 0; m < 4; ++m)
              b[r][m][h] = fmaf(v, tile[m][k], b[r][m][h]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int m = 0; m < 4; ++m)
        a[r][m] = fmaf(scale[r], b[r][m][0] + b[r][m][1], a[r][m]);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      float t = uka::rdna::sum32_lane0(a[r][m]);
      if (!lane)
        y[m * n + first + r] = t;
    }
}

// Select one row per 128 on the inexpensive scores. Its exact score
// is a lower bound on the winning score regardless of seed quality.
template <int M, bool History = false>
__global__ void seed(const int8_t *q, const __half *scales, const float *x,
                     const float *y, int n, State *ws, int top_k) {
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
  if (!lane && (!History || !recent(ws, row)) && isfinite(out[0]) && isfinite(ws->norm[m]))
    atomicMax(top_k ? ws->witness + (start / 128) % bins : ws->lower + m,
              key(out[0] == 0 ? 0.f : out[0]));
}

// One exact witness per disjoint bin. Taking the kth largest of those
// witnesses gives a lower bound on the kth largest full-table score.
// The bound stays valid even if the inexpensive ranking was arbitrary.
__global__ void select_lower(State *ws, int k) {
  __shared__ int scores[bins];
  const int i = threadIdx.x;
  int value = ws->witness[i];
  scores[i] = value;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int j = 0; j < bins; ++j)
    rank += scores[j] > value || (scores[j] == value && j < i);
  if (rank == k - 1)
    ws->lower[0] = value;
  if (i == 0)
    ws->list.count = 0;
}

// Includes the peer tail, which was computed in full. Retain *all* ties.
// On overflow, the host reads the dense row with its certified losers
// marked -infinity. An invalid bound leaves that entire row untouched.
__global__ void collect(const float *y, int n, State *ws, bool history = false) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || ws->lower[0] == key(-INFINITY))
    return;
  float value = y[i];
  if ((history && recent(ws, i)) || key(value == 0 ? 0.f : value) >= ws->lower[0]) {
    unsigned slot = atomicAdd(&ws->list.count, 1u);
    if (slot < capacity)
      ws->list.entries[slot] = {i, value};
  }
}

// Retain ties and the union of the candidate sets across both rows.
// Every other logit is strictly below a known, retained score.
template <int M, bool History = false>
__global__ void refine(const int8_t *q, const __half *scales, const float *x,
                       float *y, const float *rad, int n, State *ws) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  bool keep = History && !lane && recent(ws, row);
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
            State *ws, hipStream_t s, int top_k = 0,
            const uint32_t *fifth = nullptr, int history = 0) {
  static_assert(M == 1 || M == 2 || M == 4);
  require(local > 0 && local <= n && local % 512 == 0);
  require(!top_k || (M == 1 && top_k > 0 && top_k <= max_k));
  if (history) {
    require(M == 1 && top_k && history > 0 && history <= 128 && n <= 262144);
    mark_history<<<1, 256, 0, s>>>(ws, history, n);
  }
  start<M><<<1, M * 32, 0, s>>>(x, ws, top_k);
  if constexpr (M == 4)
    score_four<<<local / 16, 128, 0, s>>>(
        hi, scales, reinterpret_cast<const float4 *>(ws->tile), y, n);
  else if (M == 1 && top_k && fifth)
    score<1, true><<<local / 4, 128, 0, s>>>(hi, scales, x, y, n, fifth);
  else
    score<M, false><<<local / 4, 128, 0, s>>>(hi, scales, x, y, n, nullptr);
  if (history) {
    seed<1, true><<<local / 512, 128, 0, s>>>(q, scales, x, y, n, ws, top_k);
    select_lower<<<1, bins, 0, s>>>(ws, top_k);
    refine<1, true><<<local / 4, 128, 0, s>>>(q, scales, x, y, rad, n, ws);
    return;
  }
  seed<M><<<dim3(local / 512, M), 128, 0, s>>>(q, scales, x, y, n, ws, top_k);
  if (top_k)
    select_lower<<<1, bins, 0, s>>>(ws, top_k);
  refine<M><<<local / 4, 128, 0, s>>>(q, scales, x, y, rad, n, ws);
}
} // namespace nano::head_index

namespace nano {

// First index of the maximum, the answer std::max_element gives. A row with no
// finite value reports -1 instead of index 0: a non-finite head means the row
// cannot be decoded, and picking an arbitrary token would hide it. Every
// comparison ignores a NaN, so the check is a separate pass over the value.
__global__ void argmax_part(const float *__restrict__ s, int n, int pitch,
                            float *__restrict__ val, int *__restrict__ idx) {
  const float *p = s + size_t(blockIdx.y) * pitch;
  const int stride = gridDim.x * blockDim.x;
  float bv = -INFINITY;
  int bi = n;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    float v = p[i];
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int step = 1; step < 256; step *= 2) {
    if (!(threadIdx.x & (2 * step - 1))) {
      float ov = sv[threadIdx.x + step];
      int oi = si[threadIdx.x + step];
      if (ov > sv[threadIdx.x] ||
          (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  float *vo = val + size_t(blockIdx.y) * gridDim.x;
  int *io = idx + size_t(blockIdx.y) * gridDim.x;
  if (!threadIdx.x) {
    const bool finite = sv[0] - sv[0] == 0.f && si[0] < n;
    vo[blockIdx.x] = sv[0];
    io[blockIdx.x] = finite ? si[0] : -1;
  }
}

// With first != 0, the primary values are followed by the peer values
// and indices, each a [rows][64] matrix. first is the first peer ID.
__global__ void argmax_final(const float *__restrict__ val,
                             const int *__restrict__ idx, int first,
                             int *__restrict__ best) {
  const int n = blockDim.x;
  val += size_t(blockIdx.y) * n;
  idx += size_t(blockIdx.y) * n;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = val[i];
    int k = idx[i];
    // The split is aligned to the 64 x 256 stride. Match the original
    // partition before rejecting nonfinite maxima. A +Inf invalidates
    // the whole partition and equal values prefer the lower prefix ID.
    if (first) {
      const float *pv = val + gridDim.y * n;
      const int *pi = reinterpret_cast<const int *>(pv + gridDim.y * n);
      if (pv[i] > v) {
        v = pv[i];
        k = pi[i] < 0 ? -1 : first + pi[i];
      }
    }
    if (k < 0)
      continue; // that partial had no finite value
    if (v > bv || (v == bv && k < bi)) {
      bv = v;
      bi = k;
    }
  }
  __shared__ float sv[64];
  __shared__ int si[64];
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int step = 1; step < 64; step *= 2) {
    if (!(threadIdx.x & (2 * step - 1))) {
      float ov = sv[threadIdx.x + step];
      int oi = si[threadIdx.x + step];
      if (ov > sv[threadIdx.x] ||
          (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (!threadIdx.x)
    best[blockIdx.y] =
        (si[0] != 0x7fffffff && sv[0] - sv[0] == 0.f) ? si[0] : -1;
}

} // namespace nano
