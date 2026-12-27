#pragma once
#include "kernels.hpp"
#include "uka/rdna_wave.hpp"

namespace nano {

// One GDP layer's host tail on the device: the causal convolution of the
// projected q/k/v, the convolution history shift and the token preparation
// (RMS norms, sigmoid, decay and gate). One block per row. This mirrors
// Conv4::step and Token::prepare, so the four projections of a layer are
// consumed where they land and the layer needs a single host round trip
// instead of two.
// Evaluate expf through double precision on device (0.5 ULP accurate, no
// external lookup table required).
__device__ __forceinline__ float host_expf(float x) {
  return (float)exp((double)x);
}
__device__ __forceinline__ float gdp_sigmoid(float x) {
  return 1.f / (1.f + host_expf(-x));
}
// Table entries are 2^(i/64) rounded to binary64. Use this path only
// on the devices checked against host_expf for every binary32 input.
#if defined(__gfx1201__) || defined(__gfx1151__)
static __device__ __constant__ double gdp_pow2[64] = {
    0x1.0000000000000p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0,
    0x1.0874518759bc8p+0, 0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0,
    0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0, 0x1.172b83c7d517bp+0,
    0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
    0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0,
    0x1.2d285a6e4030bp+0, 0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0,
    0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0, 0x1.3dea64c123422p+0,
    0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
    0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0,
    0x1.56f4736b527dap+0, 0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0,
    0x1.6247eb03a5585p+0, 0x1.6623882552225p+0, 0x1.6a09e667f3bcdp+0,
    0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
    0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0,
    0x1.868d99b4492edp+0, 0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0,
    0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0, 0x1.9c49182a3f090p+0,
    0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
    0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0,
    0x1.bcc1e904bc1d2p+0, 0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0,
    0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0, 0x1.d5818dcfba487p+0,
    0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
    0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e4540p+0,
    0x1.fa7c1819e90d8p+0};
#endif

__device__ __forceinline__ float gdp_prefill_exp(float x) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  // Outside this interval keep all special cases, underflow and
  // overflow on the original path. Scaling here is exact in float.
  if (!(fabsf(x) <= 86.f))
    return host_expf(x);
  // Nearest multiple of log(2)/64. |r| < .00542, so the float
  // polynomial error is attenuated by r^2 before the final rounding.
  float n = __builtin_rintf(x * 0x1.715476p+6f);
  double r = fma(double(n), -0x1.62e42fefa39efp-7, double(x));
  float z = float(r);
  double a = gdp_pow2[int(n) & 63];
  float t = 1.f / 720;
  t = fmaf(t, z, 1.f / 120);
  t = fmaf(t, z, 1.f / 24);
  t = fmaf(t, z, 1.f / 6);
  t = fmaf(t, z, .5f);
  double y = fma(fma(double(t), r, 1.), r, 1.) * a;
  // The bottom 29 bits of the significand disappear on conversion
  // to float. Re-evaluate near a rounding midpoint: the margin is
  // >= 7e-12 (65536 binary64 ulps), over twice the propagated error.
  constexpr unsigned gap = 65536u;
  auto bits = __builtin_bit_cast(uint64_t, y);
  if (((uint32_t(bits) & 0x1fffffffu) - (0x10000000u - gap)) <= 2 * gap)
    return host_expf(x);
  return __uint_as_float(__float_as_uint(float(y)) +
                         (unsigned(int(n) >> 6) << 23));
#else
  return host_expf(x);
#endif
}

// `hist_src` and `hist_dst` are deliberately not `__restrict__`: the
// non-speculative path passes the same bank for both, and a restrict promise
// would let the compiler sink the load of `hist_src[width + i]` past the store
// of `hist_dst[width + i]`, which is the same address. The shift is per index
// (thread i reads and writes index i, width + i and 2 * width + i, read first),
// so the alias is safe as long as the compiler is told it may exist.
// One row's projection slot inside the block-major layout.
__device__ __forceinline__ const float *gdp_proj_at(const float *proj, int ko,
                                                    int vo, int p, int i) {
  if (i < D)
    return proj + size_t(p) * D + i;
  if (i < D + R * D)
    return proj + ko + size_t(p) * R * D + (i - D);
  return proj + vo + size_t(p) * R * H * V + (i - D - R * D);
}

// `Chunk` selects the block-parallel spelling used by prefill: block m handles
// row m and reads the rows before it from `proj` instead of the bank the
// sequential form shifts after every row, so the M rows run in one launch.
// The taps are still combined in the same order, so the result is identical.
// A chunk launch leaves the bank update to gdp_norm or gdp_shift.
// The non-chunk specialization is the reference for decode and verify.
template <bool Chunk>
__global__ __launch_bounds__(512) void gdp_prepare(
    const float *__restrict__ proj, const float *__restrict__ meta,
    const float *hist_src, float *hist_dst, Token *__restrict__ out, int m,
    int M) {
  constexpr int width = Conv4::width;
  if constexpr (Chunk)
    m = int(blockIdx.x);
  const float *taps = meta;
  const float *log_a = meta + 4 * width;
  const float *bias = meta + 4 * width + H;
  const float *gain = meta + 4 * width + 2 * H;
  // Block-major projection layout, the same order gdp() pushes the jobs in.
  const int ko = M * D, vo = M * (D + R * D),
            bo = M * (D + R * D + R * H * V), dof = bo + M * H * R,
            go = dof + M * H;
  const float *q = proj + size_t(m) * D;
  const float *k = proj + ko + size_t(m) * R * D;
  const float *v = proj + vo + size_t(m) * R * H * V;
  auto sigmoid = [](float x) {
    if constexpr (Chunk)
      return 1.f / (1.f + gdp_prefill_exp(-x));
    return gdp_sigmoid(x);
  };
  Token &t = out[m];
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float x;
    if (i < D)
      x = q[i];
    else if (i < D + R * D)
      x = k[i - D];
    else
      x = v[i - D - R * D];
    float v0, v1, v2;
    if constexpr (Chunk) {
      const int p0 = m - 3, p1 = m - 2, p2 = m - 1;
      v0 = p0 < 0 ? hist_src[(p0 + 3) * width + i]
                  : *gdp_proj_at(proj, ko, vo, p0, i);
      v1 = p1 < 0 ? hist_src[(p1 + 3) * width + i]
                  : *gdp_proj_at(proj, ko, vo, p1, i);
      v2 = p2 < 0 ? hist_src[(p2 + 3) * width + i]
                  : *gdp_proj_at(proj, ko, vo, p2, i);
    } else {
      v0 = hist_src[i];
      v1 = hist_src[width + i];
      v2 = hist_src[2 * width + i];
    }
    float a = x * taps[4 * i + 3] + v0 * taps[4 * i] +
              v1 * taps[4 * i + 1] + v2 * taps[4 * i + 2];
    float y = a * sigmoid(a);
    if (i < D)
      t.q[i] = y;
    else if (i < D + R * D) {
      int j = i - D, src = j / K, c = j - src * K;
      int h = src / R, r = src - h * R;
      t.k[(r * H + h) * K + c] = y;
    } else {
      int j = i - D - R * D, src = j / V, c = j - src * V;
      int h = src / R, r = src - h * R;
      t.v[(r * H + h) * V + c] = y;
    }
    // The shift copies each index inside its own thread, so it is safe in
    // place: index i is read and written by the thread that owns i, and both
    // the read and the write happen before the next index is touched.
    if constexpr (!Chunk) {
      hist_dst[i] = hist_src[width + i];
      hist_dst[width + i] = hist_src[2 * width + i];
      hist_dst[2 * width + i] = x;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < H * R; i += blockDim.x) {
    int h = i / R, r = i - h * R;
    t.beta[r * H + h] = proj[bo + size_t(m) * H * R + i];
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x)
    t.decay[i] = proj[dof + size_t(m) * H + i];
  for (int i = threadIdx.x; i < H * V; i += blockDim.x)
    t.gate[i] = proj[go + size_t(m) * H * V + i];
  __syncthreads();
  // The norms and the transcendentals follow the host reference bit for bit:
  // Token::prepare sums each K-wide row in order in FP32. Decay and
  // beta still evaluate the transcendentals through double precision.
  if (threadIdx.x < H) {
    float *p = t.q + threadIdx.x * K;
    float s = 0;
    for (int i = 0; i < K; i++)
      s += p[i] * p[i];
    float z = sqrtf(s + 1e-6f);
    for (int i = 0; i < K; i++)
      p[i] /= z;
  }
  if (threadIdx.x < R * H) {
    float *p = t.k + threadIdx.x * K;
    float s = 0;
    for (int i = 0; i < K; i++)
      s += p[i] * p[i];
    float z = sqrtf(s + 1e-6f);
    for (int i = 0; i < K; i++)
      p[i] /= z;
    t.beta[threadIdx.x] = gdp_sigmoid(t.beta[threadIdx.x]);
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float x = t.decay[i] + bias[i];
    float l1 = (float)log1p((double)host_expf(-fabsf(x)));
    float e1 = host_expf(log_a[i]);
    t.decay[i] = host_expf(-e1 * (fmaxf(x, 0.f) + l1));
  }
  for (int i = threadIdx.x; i < H * V; i += blockDim.x) {
    t.gate[i] *= sigmoid(t.gate[i]);
    t.gain[i] = gain[i];
  }
}

// One block per head for single-step and speculative rows. A head owns
// disjoint ranges of Q, K, V and all three history banks. Each thread reads
// its three history values before shifting, including for in-place decode.
__global__ __launch_bounds__(256) void gdp_prepare_decode(
    const float *__restrict__ proj, const float *__restrict__ meta,
    const float *hist_src, float *hist_dst, Token *__restrict__ out, int m,
    int M) {
  constexpr int width = Conv4::width, qk = (R + 1) * K;
  int h = blockIdx.x, tid = threadIdx.x;
  Token &t = out[m];
  const int ko = M * D, vo = M * (D + R * D);
  const float *log_a = meta + 4 * width;
  const float *bias = log_a + H;
  const float *gain = bias + H;
  __shared__ float values[qk], norm[R + 1];
  for (int j = tid; j < qk + R * V; j += 256) {
    int i = j < K ? h * K + j
                  : j < qk ? D + h * R * K + (j - K)
                           : D + R * D + h * R * V + (j - qk);
    float x = *gdp_proj_at(proj, ko, vo, m, i);
    float x0 = hist_src[i], x1 = hist_src[width + i],
          x2 = hist_src[2 * width + i];
    float a = x * meta[4 * i + 3] + x0 * meta[4 * i] +
              x1 * meta[4 * i + 1] + x2 * meta[4 * i + 2];
    float y = a * gdp_sigmoid(a);
    if (j < qk)
      values[j] = y;
    else
      t.v[((j - qk) / V * H + h) * V + (j - qk) % V] = y;
    hist_dst[i] = x1;
    hist_dst[width + i] = x2;
    hist_dst[2 * width + i] = x;
  }
  __syncthreads();
  // Normalize each K-vector in the original serial float order. The
  // elementwise divisions can run in parallel once the four sums are ready.
  if (tid <= R) {
    float sum = 0;
#pragma unroll 8
    for (int i = 0; i < K; i++) {
      float y = values[tid * K + i];
      sum += y * y;
    }
    norm[tid] = sqrtf(sum + 1e-6f);
  }
  const float *beta = proj + M * width;
  const float *decay = beta + M * H * R;
  const float *gate = decay + M * H;
  if (tid < R)
    t.beta[tid * H + h] = gdp_sigmoid(beta[(m * H + h) * R + tid]);
  if (!tid) {
    float x = decay[m * H + h] + bias[h];
    float l1 = (float)log1p((double)host_expf(-fabsf(x)));
    t.decay[h] = host_expf(-host_expf(log_a[h]) * (fmaxf(x, 0.f) + l1));
  }
  if (tid < V) {
    int i = h * V + tid;
    float g = gate[m * H * V + i];
    t.gate[i] = g * gdp_sigmoid(g);
    t.gain[i] = gain[i];
  }
  __syncthreads();
  for (int j = tid; j < qk; j += 256) {
    float y = values[j] / norm[j / K];
    if (j < K)
      t.q[h * K + j] = y;
    else
      t.k[((j / K - 1) * H + h) * K + j % K] = y;
  }
}

// One CTA owns every state column and all three causal taps of a head.
// State and history banks alias on the single-row path only. The threads
// reading those elements also own the corresponding writes.
template <int M, int Banks, int Layers = 32>
__global__ __launch_bounds__(1024) void gdp_step(
    const float *__restrict__ proj, const float *__restrict__ meta, float *hist,
    float *state, float *__restrict__ out, int conv_live, int live_slot,
    const float *__restrict__ x, const BF *__restrict__ wb,
    const BF *__restrict__ wd) {
  constexpr int width = Conv4::width, qk = (R + 1) * K;
  constexpr int groups = M == 1 ? 1 : 2;
  constexpr int qkv = qk + R * V, end = qkv + groups * (R + 1) * 32;
  constexpr int hc = Layers * 3 * width, sc = Layers * H * V * K;
  static_assert(R == 3 && K == 128 && V == 64 && end + V <= 1024);
  static_assert((M == 1 && Banks == 1) || ((M == 2 || M == 4) && Banks > M));
  const int h = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % 16, col = tid / 16, j = h * V + col;
  const float *log_a = meta + 4 * width;
  const float *bias = log_a + H, *gain = bias + H;
  __shared__ float values[M][qkv], norm[M][R + 1], gate[M][V], coeff[M][R + 1];
  // Hundreds of lanes prepare taps and gates together. The table
  // reproduces host_expf on these targets, including its slow fallback.
  auto sigmoid = [](float x) { return 1.f / (1.f + gdp_prefill_exp(-x)); };
  float st[K / 16];
#pragma unroll
  for (int i = 0; i < K / 16; i++)
    st[i] = state[live_slot * sc + j * K + i * 16 + lane];
  // Advance the taps in registers, but retain every intermediate bank.
  // Rejection can commit any prefix of the speculative rows.
  if (tid < qkv) {
    int i = tid < K    ? h * K + tid
            : tid < qk ? D + h * R * K + (tid - K)
                       : D + R * D + h * R * V + (tid - qk);
    auto hist_src = hist + conv_live * hc;
    float x0 = hist_src[i], x1 = hist_src[width + i],
          x2 = hist_src[2 * width + i];
#pragma unroll
    for (int m = 0; m < M; m++) {
      float p = *gdp_proj_at(proj, M * D, M * (R + 1) * D, m, i);
      float a = p * meta[4 * i + 3] + x0 * meta[4 * i] + x1 * meta[4 * i + 1] +
                x2 * meta[4 * i + 2];
      values[m][tid] = a * sigmoid(a);
      auto dst = hist + (conv_live + m + 1) % Banks * hc;
      dst[i] = x1;
      dst[width + i] = x2;
      dst[2 * width + i] = p;
      x0 = x1;
      x1 = x2;
      x2 = p;
    }
  } else if (tid < end) {
    int g = (tid - qkv) / 32;
    int r = g % (R + 1);
    const BF *w = r < R ? wb + (h * R + r) * D : wd + h * D;
#pragma unroll 1
    for (int m = g / (R + 1); m < M; m += groups) {
      float acc[1]{};
      dense_bf16_accumulate<1, D>(w, x + m * D, acc);
      float v = uka::rdna::sum32_lane0(acc[0]);
      if (!(tid % 32))
        coeff[m][r] = v;
    }
  } else if (tid < end + V) {
#pragma unroll
    for (int m = 0; m < M; m++) {
      float g = proj[M * (width + H * R + H) + (m * H + h) * V + tid - end];
      gate[m][tid - end] = g * sigmoid(g);
    }
  }
  __syncthreads();
  if (tid < (R + 1) * M) {
    int t = tid / (R + 1), r = tid % (R + 1);
    float sum = 0;
#pragma unroll 32
    for (int i = 0; i < K; i++) {
      float y = values[t][r * K + i];
      sum += y * y;
    }
    norm[t][r] = sqrtf(sum + 1e-6f);
  }
  if (tid >= 32 && tid < 32 + R * M) {
    int t = (tid - 32) / R, r = (tid - 32) % R;
    coeff[t][r] = gdp_sigmoid(coeff[t][r]);
  }
  if (tid >= 64 && tid < 64 + M) {
    int t = tid - 64;
    float z = coeff[t][R] + bias[h];
    float l1 = (float)log1p((double)host_expf(-fabsf(z)));
    coeff[t][R] = host_expf(-host_expf(log_a[h]) * (fmaxf(z, 0.f) + l1));
  }
  __syncthreads();
#pragma unroll
  for (int i = tid; i < M * qk; i += 1024)
    values[i / qk][i % qk] /= norm[i / qk][i % qk / K];
  __syncthreads();
  // Keep the recurrence in row order. Only the per-row norms and
  // coefficient projections can run ahead of it.
  __shared__ float sq[M][V], inv[M];
  float a[M]{};
#pragma unroll
  for (int m = 0; m < M; m++) {
#pragma unroll
    for (int i = 0; i < K / 16; i++)
      st[i] *= coeff[m][R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      float dot = 0;
      auto key = values[m] + (r + 1) * K;
#pragma unroll
      for (int i = 0; i < K / 16; i++)
        dot += st[i] * key[i * 16 + lane];
      float d =
          (values[m][qk + r * V + col] - uka::rdna::sum16(dot)) * coeff[m][r];
#pragma unroll
      for (int i = 0; i < K / 16; i++)
        st[i] += d * key[i * 16 + lane];
    }
    auto next = state + (live_slot + m + 1) % Banks * sc;
#pragma unroll
    for (int i = 0; i < K / 16; i++) {
      next[j * K + i * 16 + lane] = st[i];
      a[m] += st[i] * values[m][i * 16 + lane];
    }
    a[m] = uka::rdna::row_sum(a[m]) * 0.08838834764831845f * gate[m][col];
    if (!lane)
      sq[m][col] = a[m] * a[m];
  }
  __syncthreads();
  if (tid < M) {
    double z = 0;
#pragma unroll
    for (int i = 0; i < V; i++)
      z += sq[tid][i];
    inv[tid] = float(1.0 / sqrt(z / V + double(1e-5f)));
  }
  __syncthreads();
  if (!lane) {
#pragma unroll
    for (int m = 0; m < M; m++)
      out[m * H * V + j] = a[m] * inv[m] * gain[j];
  }
}
}
