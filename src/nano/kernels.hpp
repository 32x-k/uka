#pragma once
#include "reference.hpp"
#include <cstdio>
#include <hip/hip_runtime.h>
#include <random>
#include <string>
using namespace nano;
using BF = uint16_t;
#define HIP(call)                                                              \
  do {                                                                         \
    hipError_t status = (call);                                                \
    if (status != hipSuccess) {                                                \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status));           \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)
__host__ __device__ float bits(unsigned x) {
  return __builtin_bit_cast(float, x);
}
__host__ __device__ BF bf(float x) {
  unsigned u = __builtin_bit_cast(unsigned, x);
  return (u + 32767 + ((u >> 16) & 1)) >> 16;
}
__host__ __device__ float expand(BF x) { return bits(unsigned(x) << 16); }

// A wave owns one BF16 row. Preserve the grouping of eight contiguous
// products per lane and the order across groups of 256 input channels.
template <int M, int Cols>
__device__ __forceinline__ void dense_bf16_accumulate(
    const BF *weights, const float *input, float (&acc)[M]) {
  static_assert(Cols % 256 == 0);
  const int lane = threadIdx.x % 32;
  // Bound live vector loads for the two-row, 3072-column projection.
  constexpr int tiles_per_pass = M == 2 && Cols == D ? 4 : Cols / 256;
#pragma unroll tiles_per_pass
  for (int tile = 0; tile < Cols / 256; tile++) {
    int c = tile * 256 + lane * 8;
    uint4 raw = *reinterpret_cast<const uint4 *>(weights + c);
    const auto *b = reinterpret_cast<const BF *>(&raw);
#pragma unroll
    for (int m = 0; m < M; m++) {
      auto x = reinterpret_cast<const float4 *>(input + m * Cols + c);
#pragma unroll
      for (int i = 0; i < 8; i++)
        acc[m] = fmaf(expand(b[i]), x[i / 4][i % 4], acc[m]);
    }
  }
}

__device__ float e4(unsigned x) {
  unsigned m = x & 127;
  float v = m < 8 ? m * (1.f / 512) : bits((m << 20) + (120u << 23));
  return x & 128 ? -v : v;
}
// E2M1 pairs represented as two exact BF16 values.
__device__ unsigned pairs[256];
__device__ float exponent(byte x) {
  return x ? bits(unsigned(x) << 23) : bits(1u << 22);
}
__device__ float sum32(float a) {
  for (int i = 16; i; i /= 2)
    a += __shfl_down(a, i, 32);
  return a;
}

// Offline layout: stripe consecutive wave iterations into each lane's
// aligned vector. Scales stay in native order. Preserve the original FP32
// accumulation order, including both nibbles of each routed weight byte.
template <int Width> void stripe(std::vector<byte> &w) {
  constexpr int tile = Width * 32;
  require(w.size() % tile == 0);
  for (size_t base = 0; base < w.size(); base += tile) {
    byte tmp[tile];
    std::copy_n(w.data() + base, tile, tmp);
    for (int i = 0; i < tile; i++)
      w[base + i] = tmp[(i % Width) * 32 + i / Width];
  }
}
template <int Width> struct alignas(Width) Pack {
  unsigned words[Width / 4];
  __device__ unsigned at(int i) const {
    return (words[i / 4] >> (8 * (i % 4))) & 255;
  }
};

__global__ void expand_input(const byte *x, const byte *xs, float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = e4(x[i]) * exponent(xs[i / 32]);
}
template <int M>
__global__ void trunk(const byte *w, const byte *s, const float *x, float *y,
                      int rows) {
  int lane = threadIdx.x % 32,
      row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  float acc[M] = {};
  constexpr int W = 16;
#pragma unroll 1
  for (int i = 0; i < D; i += 32 * W) {
    int j = row * D + i;
    auto p = reinterpret_cast<const Pack<W> *>(w + j)[lane];
#pragma unroll
    for (int t = 0; t < W; t++) {
      float v = e4(p.at(t)) * exponent(s[j / 32 + t]);
#pragma unroll
      for (int m = 0; m < M; m++)
        acc[m] += v * x[m * D + i + t * 32 + lane];
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float a = sum32(acc[m]);
    if (!lane)
      y[m * rows + row] = a;
  }
}
// In-place 16x32 transpose of one 512-byte tile. The decode GEMV wants
// lane-owned packs; the WMMA prefills want plain row-major bytes, so a matrix
// flips layout when the calling path changes instead of keeping two copies.
__global__ void stripe_tile(byte *w, bool inverse) {
  int base = blockIdx.x * 512;
  __shared__ byte tmp[512];
  for (int i = threadIdx.x; i < 512; i += blockDim.x)
    tmp[i] = w[base + i];
  __syncthreads();
  for (int i = threadIdx.x; i < 512; i += blockDim.x) {
    int at = (i % 16) * 32 + i / 16;
    if (inverse)
      w[base + at] = tmp[i];
    else
      w[base + i] = tmp[at];
  }
}
// Same lane-to-K order as `matvec<true>` (lane, lane+32, ...) but reading the
// striped 16-byte packs, so a wave instruction moves 512 bytes instead of 32.
// The FP8 code, the exponent and the accumulation order are unchanged, so the
// result is bit-identical to the unstrided kernel.
template <int M>
__global__ void matvec_striped(const byte *w, const float *s, const float *x,
                               float *y, int rows, int cols) {
  int lane = threadIdx.x % 32,
      row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= rows)
    return;
  constexpr int W = 16;
  float acc[M] = {};
  for (int i = 0; i < cols; i += 32 * W) {
    int j = row * cols + i;
    auto p = reinterpret_cast<const Pack<W> *>(w + j)[lane];
#pragma unroll
    for (int t = 0; t < W; t++) {
      float v = e4(p.at(t)) * s[j / 32 + t];
#pragma unroll
      for (int m = 0; m < M; m++)
        acc[m] += v * x[m * cols + i + t * 32 + lane];
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float a = sum32(acc[m]);
    if (!lane)
      y[m * rows + row] = a;
  }
}
// Two-bit packed scales keep a row's exponents as a base byte plus the deltas,
// which costs a third of one byte per group instead of one. The block expands
// the handful of exponents it needs into shared memory once, so the inner loop
// reads the same byte either way.
template <int N>
__device__ __forceinline__ void unpack_scales(const byte *s, int row, int mode,
                                              byte *out) {
  constexpr int groups = N / 32;
  for (int g = int(threadIdx.x) % 32; g < groups; g += 32) {
    const byte *rec = s + size_t(row) * (mode ? 1 + groups / 4 : groups);
    out[g] = mode ? byte(rec[0] + ((rec[1 + g / 4] >> (2 * (g & 3))) & 3))
                  : rec[g];
  }
}
template <int N, bool up, class Out, int tokens = 1>
__device__ __forceinline__ void routed_body(const byte *w, const byte *s,
                                            const BF *x, Out *y, int mode = 0) {
  constexpr int rows = up ? 2 : 1;
  int lane = threadIdx.x % 32,
      row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * rows;
  int warp = int(threadIdx.x) / 32;
  __shared__ unsigned table[256];
  __shared__ byte expo[32][rows][N / 32];
  table[threadIdx.x] = pairs[threadIdx.x];
#pragma unroll
  for (int r = 0; r < rows; r++)
    unpack_scales<N>(s, row + r, mode, expo[warp][r]);
  __syncthreads();
  constexpr int W = up ? 4 : 16;
  static_assert(N % (64 * W) == 0);
  x += up ? 0 : row / L * N;
  float acc[tokens][rows] = {};
  for (int i = 0; i < N / 2; i += 32 * W) {
#pragma unroll
    for (int r = 0; r < rows; r++) {
      int j = (row + r) * (N / 2) + i;
      auto pack = reinterpret_cast<const Pack<W> *>(w + j)[lane];
#pragma unroll
      for (int t = 0; t < W; t++) {
        unsigned p = pack.at(t);
        float z = exponent(expo[warp][r][2 * (i / 32 + t) + lane / 16]);
        unsigned decoded = table[p];
        float lo = bits(decoded << 16) * z;
        float hi = bits(decoded & 0xffff0000u) * z;
#pragma unroll
        for (int m = 0; m < tokens; ++m) {
          unsigned pair =
              reinterpret_cast<const unsigned *>(x + m * N)[i + t * 32 + lane];
          acc[m][r] += lo * bits(pair << 16);
          acc[m][r] += hi * bits(pair & 0xffff0000u);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < tokens; m++)
#pragma unroll
    for (int r = 0; r < rows; r++) {
      float a = sum32(acc[m][r]);
      if (!lane) {
        if constexpr (up)
          y[m * F + row + r] = a;
        else
          y[m * L + row + r] = bf(a);
      }
    }
}
template <int N, bool up, class Out>
__global__ void routed(const byte *w, const byte *s, const BF *x, Out *y,
                       int mode = 0) {
  routed_body<N, up>(w, s, x, y, mode);
}
struct ExpertBatch {
  struct Entry {
    const byte *w1, *s1, *w2, *s2;
    int slot, m1, m2;
  } entries[A];
};
template <bool up, class Out>
__global__ void grouped(ExpertBatch batch, const BF *x, Out *y) {
  auto e = batch.entries[blockIdx.y];
  if constexpr (up)
    routed_body<L, true>(e.w1, e.s1, x, y + blockIdx.y * F, e.m1);
  else
    routed_body<F, false>(e.w2, e.s2, x + blockIdx.y * F, y + e.slot * L,
                          e.m2);
}
// Keep full precision until activation and execute tanh on all lanes.
__global__ void activate(const float *in, BF *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = float(16.0 * tanh(double(fmaxf(in[i], 0.f)) / 16));
  out[i] = bf(a * a);
}
__global__ void combine(const BF *x, BF *y, int n, float weight) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = 0;
  for (int j = 0; j < n; j++)
    a += expand(x[j * L + i]) * weight;
  y[i] = bf(a);
}
// 16 lanes per value, 8 FP32 state elements per lane across all three updates.
__device__ float reduce16(float x) {
  for (int step = 8; step; step /= 2)
    x += __shfl_down(x, step, 16);
  return __shfl(x, 0, 16);
}
__global__ __launch_bounds__(1024) void recurrent(const Token *t,
                                                  const float *initial,
                                                  float *next, float *y) {
  int h = blockIdx.x, lane = threadIdx.x % 16, col = threadIdx.x / 16,
      j = h * V + col;
  float st[K / 16];
#pragma unroll
  for (int i = 0; i < K / 16; i++)
    st[i] = initial[j * K + 16 * i + lane] * t->decay[h];
  for (int r = 0; r < R; r++) {
    int b = r * H + h;
    float dot = 0;
#pragma unroll
    for (int i = 0; i < K / 16; i++)
      dot += st[i] * t->k[b * K + 16 * i + lane];
    float d = (t->v[r * H * V + j] - reduce16(dot)) * t->beta[b];
#pragma unroll
    for (int i = 0; i < K / 16; i++)
      st[i] += d * t->k[b * K + 16 * i + lane];
  }
  float a = 0;
#pragma unroll
  for (int i = 0; i < K / 16; i++) {
    next[j * K + 16 * i + lane] = st[i];
    a += st[i] * t->q[h * K + 16 * i + lane];
  }
  a = reduce16(a) * 0.08838834764831845f * t->gate[j];
  __shared__ float sq[V], inv;
  if (!lane)
    sq[col] = a * a;
  __syncthreads();
  if (!threadIdx.x) {
    double z = 0;
    for (int i = 0; i < V; i++)
      z += sq[i];
    inv = float(1.0 / sqrt(z / V + double(1e-5f)));
  }
  __syncthreads();
  if (!lane)
    y[j] = a * inv * t->gain[j];
}

template <class T> struct Buffer {
  T *p = nullptr;
  size_t n;
  explicit Buffer(size_t count) : n(count) {
    HIP(hipMalloc(&p, n * sizeof(T)));
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() { HIP(hipFree(p)); }
  void put(const T *x) {
    HIP(hipMemcpy(p, x, n * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> get() {
    std::vector<T> x(n);
    HIP(hipMemcpy(x.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return x;
  }
};
