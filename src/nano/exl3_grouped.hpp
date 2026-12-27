#pragma once
#include "exl3_kernels.hpp"

namespace nano {
// The source lane of each trellis word depends only on the rate and
// the destination lane within a 16-lane row. Pack the sixteen selectors
// into two immediate operands so the shuffle does not need LDS.
template <int Rate, int N>
__host__ __device__ constexpr uint32_t exl3_lane_selectors(int offset) {
  static_assert(Rate == 6 || Rate == 7);
  static_assert(N >= 0 && N <= (Rate == 6 ? 1 : 2));
  uint32_t v = 0;
  for (int k = 0; k < 8; k++) {
    int pos = ((8 * (k + offset) + 1) * Rate) / 2 + 16;
    v |= uint32_t((pos >> 5) + N) << (k * 4);
  }
  return v;
}
template <int Rate, int N>
__device__ __forceinline__ uint32_t exl3_permute_word(uint32_t x) {
  return __builtin_amdgcn_permlane16(0, x, exl3_lane_selectors<Rate, N>(0),
                                     exl3_lane_selectors<Rate, N>(8), false,
                                     true);
}
template <int Rate>
__device__ __forceinline__ uint64_t exl3_group_span(uint32_t w, int lane) {
  uint32_t a = exl3_permute_word<Rate, 0>(w), b = exl3_permute_word<Rate, 1>(w),
           c = 0;
  if constexpr (Rate == 7)
    c = exl3_permute_word<Rate, 2>(w);
  int pos = ((lane * 8 + 1) * Rate) / 2 + 16;
  // The eight code windows span at most 41 bits. Both rates
  // have odd starting offsets, so the alignment shift is in [1,31].
  auto hi = __builtin_amdgcn_alignbit(a, b, 32 - (pos & 31));
  auto lo = __builtin_amdgcn_alignbit(b, c, 32 - (pos & 31));
  return (uint64_t(hi) << 32) | lo;
}

// A workgroup computes M tokens by 128 channels. Each of its four
// waves owns one consecutive K split at a time. Keeping the running
// sum on chip avoids a full trip through raw for every split.
template <int M, int Rate>
__global__ __launch_bounds__(128) void grouped_split_tile(
    const Exl3Job *__restrict__ jobs, const Exl3Job *down, float *out,
    const int *slots, const float *pre) {
  constexpr int Threads = 32, tokens = M / 4, rows = 4, cols = 8;
  static_assert(Rate == 6 || Rate == 7);
  constexpr int Rows = Rate == 6 ? F : L, Cols = Rate == 6 ? L : F;
  const auto &j = jobs[blockIdx.z];
  int t = threadIdx.x % 32, lx = t % 8, ly = t / 8;
  int base = blockIdx.x * 128;
  int wave = threadIdx.x / 32;
  constexpr int per = (Cols / 16 + exl3_splits(Rows) - 1) / exl3_splits(Rows);
  static_assert(M == 32 || M == 16);
  constexpr int W = 4, depth = 2, splits = exl3_splits(Rows),
                live = Rate == 6 ? splits : grouped_live;
  constexpr int stride = 8 * (M + 4 + 128);
  __shared__ __align__(16) float sh[W * stride];
  auto x = reinterpret_cast<float (*)[M + 4]>(sh + wave * stride);
  auto w = reinterpret_cast<float (*)[128]>(sh + wave * stride + 8 * (M + 4));
  // Reuse the panels for a split exchange after all four waves
  // finish reading their private activations and weights.
  auto buf = reinterpret_cast<float4(*)[W][W][32]>(sh);
  static_assert(sizeof(sh) >= depth * W * W * 32 * sizeof(float4));
  static_assert((live + W - 1) / W * W <= splits);
  float4 total[tokens]{};
#pragma unroll 1
  for (int base_split = 0; base_split < live; base_split += W) {
    int split = base_split + wave;
    int first = split * per, last = min(Cols / 16, first + per);
    float4 acc[tokens][4]{};
    // Each lane loads one word per trellis row, and one float4
    // per 16 tokens. Only live splits may load the first half tile.
    struct Tile {
      uint32_t word[128 / Threads];
      float4 q[M * 2 / Threads];
    };
    auto load = [&](int h) {
      int kt = h / 2;
      Tile v;
#pragma unroll
      for (int i = 0; i < 128 / Threads; i++) {
        int row = base + t + i * Threads;
        auto p = j.trellis + (kt * (Rows / 16) + row / 16) * Rate * 4;
        v.word[i] = p[exl3_wave_word<Rate>(t & 15, (h & 1) * Rate * 2)];
      }
#pragma unroll
      for (int i = 0; i < M * 2 / Threads; i++)
        v.q[i] = *reinterpret_cast<const float4 *>(
            j.xh + ((t + Threads * i) / 2) * Cols + h * 8 + t % 2 * 4);
      return v;
    };
    Tile v{};
    if (first < last)
      v = load(2 * first);
#pragma unroll 1
    for (int h = 2 * first; h < 2 * last; h++) {
#pragma unroll
      for (int i = 0; i < M * 2 / Threads; i++)
#pragma unroll
        for (int c = 0; c < 4; c++)
          x[t % 2 * 4 + c][(t + Threads * i) / 2] = v.q[i][c];
#pragma unroll
      for (int i = 0; i < 128 / Threads; i++) {
#pragma unroll
        for (int c = 0; c < 8; c += 2) {
          auto code = [&](int k) {
            int d = ((k + 1) * Rate) / 2 - Rate / 2;
            return uint16_t(exl3_group_span<Rate>(v.word[i], t % 16) >>
                            (48 - d)) *
                   exl3_mul1;
          };
          uint32_t b = __builtin_amdgcn_sad_u8(code(c), 0, 0x64006400u);
          asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(b) : "v"(code(c + 1)), "v"(b));
          __half2 pair = __builtin_bit_cast(__half2, b);
          float2 a = __half22float2(
              __hfma2(pair, __half2half2(__ushort_as_half(0x1eee)),
                      __half2half2(__ushort_as_half(0xc931))));
          w[c][t + i * Threads] = a.x;
          w[c + 1][t + i * Threads] = a.y;
        }
      }
      __syncwarp();
      // A final redundant preload stays within the current split.
      v = load(min(h + 1, 2 * last - 1));
      __builtin_amdgcn_sched_barrier(0);
      struct Panel {
        float4 x[M / 16], w[4];
      };
      auto read = [&](int c) {
        auto *a = reinterpret_cast<float4 *>(&x[c][0]);
        auto *b = reinterpret_cast<float4 *>(&w[c][0]);
        Panel p;
#pragma unroll
        for (int i = 0; i < M / 16; i++)
          p.x[i] = a[ly + i * rows];
#pragma unroll
        for (int i = 0; i < 4; i++)
          p.w[i] = b[lx + i * cols];
        return p;
      };
      Panel q = read(0);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int c = 0; c < 8; c++) {
        float4 x0 = q.x[0], x1{};
        if constexpr (M == 32)
          x1 = q.x[1];
        auto *a = reinterpret_cast<float4 *>(&x[(c + 1) & 7][0]);
        auto *b = reinterpret_cast<float4 *>(&w[(c + 1) & 7][0]);
        if (c < 7) {
          q.x[0] = a[ly];
          if constexpr (M == 32)
            q.x[1] = a[ly + rows];
        }
        float4 data[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
          data[k] = q.w[k];
#pragma unroll
        for (int k = 0; k < 4; k++) {
          if (c < 7 && k % 2 == 0) {
#pragma unroll
            for (int i = 0; i < 2; i++)
              q.w[k + i] = b[lx + (k + i) * cols];
          }
          __builtin_amdgcn_sched_barrier(0);
          // The last LDS read has issued. Release the tile before
          // finishing the remaining register-only products.
          if (c == 6 && k == 2)
            __syncwarp();
#pragma unroll
          for (int m = 0; m < M / 4; m++)
#pragma unroll
            for (int n = 0; n < 4; n++)
              acc[m][k][n] =
                  fmaf((m < 4 ? x0 : x1)[m % 4], data[k][n], acc[m][k][n]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }

    // Producers span columns in four stripes. Transpose the stripe
    // and split indices so every consumer owns 128 consecutive
    // channels across the wave. Visit splits in scalar order.
#pragma unroll
    for (int p = 0; p < tokens; p += depth) {
      __syncthreads();
#pragma unroll
      for (int m = 0; m < depth; m++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          buf[m][i][wave][t] = acc[m + p][i];
      __syncthreads();
#pragma unroll
      for (int m = 0; m < depth; m++)
#pragma unroll
        for (int z = 0; z < 4; z++)
          total[m + p] += buf[m][ly][z][wave * 8 + lx];
    }
    __syncthreads();
  }
  // Padded splits in the last group already contributed +0.
  // Complete any remaining empty splits before the butterfly.
#pragma unroll
  for (int m = 0; m < tokens; m++) {
    int token = wave * 4 + (m / 4) * 16 + m % 4;
    int col = base + t * 4;
    float *dst = j.y + token * Rows;
    if constexpr (Rate == 7) {
      if (slots) {
        int slot = slots[int((j.x - pre) / F) + token];
        if (slot < 0)
          continue;
        dst = out + slot * Rows;
      }
    }
    float4 v = total[m];
#pragma unroll
    for (int k = (live + 3) / 4 * 4; k < splits; k++)
      v += float4{};
    v = exl3_rotate128(v, t);
#pragma unroll
    for (int i = 0; i < 4; i++)
      v[i] = (v[i] * float(j.svh[col + i])) * exl3_hscale;
    if constexpr (Rate == 6)
      v = exl3_activation_input(v, down[blockIdx.z].suh + col, t);
    *reinterpret_cast<float4 *>(dst + col) = v;
  }
}

template <int M>
inline void grouped_split_pair(const Exl3Job *up, const Exl3Job *down, int n,
                               const float *src, const int *idx,
                               const float *pre, float *out, const int *slots,
                               hipStream_t stream) {
  grouped_input<<<dim3(L / 128, M, n), 32, 0, stream>>>(up, src, idx, pre);
  grouped_split_tile<M, 6><<<dim3(F / 128, 1, n), 128, 0, stream>>>(
      up, down, nullptr, nullptr, nullptr);
  grouped_split_tile<M, 7>
      <<<dim3(L / 128, 1, n), 128, 0, stream>>>(down, nullptr, out, slots, pre);
}
} // namespace nano
