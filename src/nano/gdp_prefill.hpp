#pragma once
#include "kernels.hpp"
#include "uka/rdna_wave.hpp"

struct GdpParams {
  float taps[4 * Conv4::width], log_a[H], bias[H], gain[H * V];
};

// One workgroup per Q/K/V vector. Read causal taps directly from the
// projection-major buffer and the three positions preceding this block.
template <int M>
__global__ void prepare_gdp(const float *p, const float *history,
                            const GdpParams *params, Token *tokens) {
  int m = blockIdx.y, group = blockIdx.x, i = threadIdx.x;
  bool query = group < H, value = group >= H * (1 + R);
  int start = query ? 0 : value ? D * (1 + R) : D;
  int width = query ? D : value ? R * H * V : R * D;
  int index = query ? group : (group - H) % (H * R);
  int h = query ? index : index / R;
  int dst = query ? h : (index % R) * H + h;
  int dim = value ? V : K;
  int col = index * dim + i, ch = start + col;
  Token &t = tokens[m];
  float a = 0;
  if (i < dim) {
    auto w = params->taps + 4 * ch;
    auto x = p + M * start + col;
    a = x[m * width] * w[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      int pos = m + j - 3;
      float v =
          pos < 0 ? history[(pos + 3) * Conv4::width + ch] : x[pos * width];
      a += v * w[j];
    }
    a /= 1.f + expf(-a);
  }
  auto beta = p + M * Conv4::width;
  auto decay = beta + M * H * R;
  auto gate = decay + M * H;
  if (value) {
    if (i < V)
      t.v[dst * V + i] = a;
    return;
  }
  __shared__ float partial[4], norm;
  float sq = sum32(a * a);
  if (!(i % 32))
    partial[i / 32] = sq;
  __syncthreads();
  if (!i) {
    norm = sqrtf(partial[0] + partial[1] + partial[2] + partial[3] + 1e-6f);
    if (query) {
      float u = decay[m * H + h] + params->bias[h];
      t.decay[h] = expf(-expf(params->log_a[h]) *
                        (fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)))));
    } else
      t.beta[dst] = 1.f / (1.f + expf(-beta[m * H * R + index]));
  }
  __syncthreads();
  if (query) {
    t.q[h * K + i] = a / norm;
    if (i < V) {
      int j = h * V + i;
      float g = gate[m * H * V + j];
      t.gate[j] = g / (1.f + expf(-g));
    }
  } else
    t.k[dst * K + i] = a / norm;
}

__device__ __forceinline__ float gdp_history_value(const float *p, int pitch,
                                                   int row, int i) {
  int start = i < D ? 0 : i < D * (1 + R) ? D : D * (1 + R);
  int width = start == 0 ? D : start == D ? R * D : R * H * V;
  return p[start * pitch + row * width + i - start];
}

template <int M>
__global__ void save_gdp_history(const float *p, float *history) {
  static_assert(M >= 3);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  history[blockIdx.y * Conv4::width + i] =
      gdp_history_value(p, M, M - 3 + blockIdx.y, i);
}

// Each 16-lane subgroup owns one state column throughout the chunk.
// There are no inter-column dependencies until the final RMS normalization.
__device__ __forceinline__ void gdp_scan_rows(const Token *tokens, float *state,
                                               float *raw, int rows,
                                               int cut = 0, float *saved = nullptr) {
  int lane = threadIdx.x % 16;
  int j = blockIdx.x * 8 + threadIdx.x / 16, h = j / V;
  float st[K / 16];
#pragma unroll
  for (int i = 0; i < K / 16; i++)
    st[i] = state[j * K + 16 * i + lane];
#pragma unroll 1
  for (int m = 0; m < rows; m++) {
    const auto &t = tokens[m];
#pragma unroll
    for (int i = 0; i < K / 16; i++)
      st[i] *= t.decay[h];
#pragma unroll
    for (int r = 0; r < R; r++) {
      int b = r * H + h;
      float dot = 0;
#pragma unroll
      for (int i = 0; i < K / 16; i++)
        dot += st[i] * t.k[b * K + 16 * i + lane];
      float d = (t.v[r * H * V + j] - uka::rdna::sum16(dot)) * t.beta[b];
#pragma unroll
      for (int i = 0; i < K / 16; i++)
        st[i] += d * t.k[b * K + 16 * i + lane];
    }
    float a = 0;
#pragma unroll
    for (int i = 0; i < K / 16; i++)
      a += st[i] * t.q[h * K + 16 * i + lane];
    a = uka::rdna::sum16(a) * 0.08838834764831845f * t.gate[j];
    if (!lane)
      raw[m * H * V + j] = a;
    if (saved && m + 1 == cut) {
#pragma unroll
      for (int i = 0; i < K / 16; i++)
        saved[j * K + 16 * i + lane] = st[i];
    }
  }
#pragma unroll
  for (int i = 0; i < K / 16; i++)
    state[j * K + 16 * i + lane] = st[i];
}

template <int M>
__global__ void gdp_chunk(const Token *tokens, float *state, float *raw) {
  gdp_scan_rows(tokens, state, raw, M);
}

// Only the last projection tile can be short. Its padding must never
// update the recurrent state, even if a padding row were all zeros.
__global__ void gdp_tail(const Token *tokens, float *state, float *raw,
                         int rows) {
  gdp_scan_rows(tokens, state, raw, rows);
}

// One interior checkpoint per prompt. The incoming history has already
// been consumed by preparation, so the cut needs only projected rows.
__global__ void gdp_checkpoint(const Token *tokens, float *state, float *raw,
                               int live, int cut, float *saved, const float *p,
                               int pitch, float *history) {
  gdp_scan_rows(tokens, state, raw, live, cut, saved);
  constexpr int width = Conv4::width;
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < 3 * width;
       e += gridDim.x * blockDim.x) {
    history[e] = gdp_history_value(p, pitch, cut - 3 + e / width, e % width);
  }
}

template <int M = 1>
__global__ void gdp_norm(float *raw, const GdpParams *params,
                         const float *p = nullptr, float *history = nullptr) {
  int i = threadIdx.x, j = blockIdx.x * V + i;
  float a = raw[j];
  __shared__ float sq[V], inv;
  sq[i] = a * a;
  __syncthreads();
  if (!i) {
    double z = 0;
    for (int k = 0; k < V; k++)
      z += sq[k];
    inv = float(1.0 / sqrt(z / V + double(1e-5f)));
  }
  __syncthreads();
  raw[j] = a * inv * params->gain[j % (H * V)];
  // This grid runs after the chunk consumed the old causal tail, so it can
  // also save the next one without a second launch.
  if constexpr (M >= 3) {
    if (p && history) {
      int stride = gridDim.x * blockDim.x;
      for (int e = blockIdx.x * blockDim.x + threadIdx.x;
           e < 3 * Conv4::width; e += stride) {
        int row = e / Conv4::width, idx = e % Conv4::width;
        history[e] = gdp_history_value(p, M, M - 3 + row, idx);
      }
    }
  }
}
