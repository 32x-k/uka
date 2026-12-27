#pragma once
#include "dsa_sieve.hpp"

namespace nano::dsa {
// One block per query. Keep short rows in registers over all four radix
// passes. Stream longer rows and compact in chronological tiles, carrying
// two 32-bit ranks across tiles. Only the within-tile counts are 16-bit.
template <int Items, bool Tiled = false, bool Filtered = false>
__global__ void choose_local(const float *scores, int n, int *ids, int stride,
                             const Sieve *work = nullptr) {
  constexpr int Threads = 1024, Copies = 16;
  constexpr int words = Items * (Threads / 32);
  static_assert(words <= Threads && Threads * Items < 65536);
  __shared__ unsigned hist[256][Copies], needed, prefix;
  __shared__ unsigned totals[32], offsets[words], total;
  int t = threadIdx.x, lane = t % 32, wave = t / 32;
  n += blockIdx.x;
  scores += blockIdx.x * stride;
  ids += blockIdx.x * top;
  if constexpr (Filtered) {
    work += blockIdx.x;
    // Exactly one refinement runs for each row. Both keep the original
    // full-key ordering; overflow takes the unfiltered tiled path.
    if (Tiled != (work->count > Sieve::capacity))
      return;
    if (!Tiled)
      n = work->count;
  }
  auto position = [&](int j) {
    if constexpr (Filtered && !Tiled)
      return work->pos[j];
    else
      return j;
  };
  if (n <= top) {
    for (int j = t; j < n; j += Threads)
      ids[j] = position(j);
    return;
  }
  // Pad only at the end of the row. Zero ranks below finite scores.
  unsigned v[Items];
  if constexpr (!Tiled) {
#pragma unroll
    for (int i = 0; i < Items; i++) {
      int j = t + Threads * i;
      if constexpr (Filtered)
        v[i] = j < n ? work->keys[j] : 0;
      else
        v[i] = j < n ? key(scores[j]) : 0;
    }
  }
  unsigned mask = 0, cut = 0, take = top;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    // Stripe the histogram across lanes to limit contention on the
    // sign/exponent byte and repeated keys. All counters are integral.
    for (int j = t; j < 256 * Copies; j += Threads)
      hist[j / Copies][j % Copies] = 0;
    __syncthreads();
    auto count = [&](unsigned x) {
      if ((x & mask) == cut)
        atomicAdd(&hist[(x >> shift) & 255][t % Copies], 1u);
    };
    if constexpr (Tiled) {
#pragma unroll 4
      for (int j = t; j < n; j += Threads)
        count(key(scores[j]));
    } else {
#pragma unroll
      for (int i = 0; i < Items; i++)
        count(v[i]);
    }
    __syncthreads();
    unsigned sum = 0, end = 0;
    if (t < 256) {
#pragma unroll
      for (int i = 0; i < Copies; i++)
        sum += hist[255 - t][i];
      end = inclusive_count(sum);
      if (lane == 31)
        totals[wave] = end;
    }
    __syncthreads();
    if (t < 256) {
#pragma unroll
      for (int i = 0; i < 8; i++)
        if (wave > i)
          end += totals[i];
      if (end - sum < take && take <= end) {
        needed = take - (end - sum);
        prefix = cut | (unsigned(255 - t) << shift);
      }
    }
    __syncthreads();
    mask |= 255u << shift;
    take = needed;
    cut = prefix;
  }
  unsigned greater = 0, equal = 0;
  for (int start = 0; start < (Tiled ? n : 1); start += Threads * Items) {
    if constexpr (Tiled) {
#pragma unroll
      for (int i = 0; i < Items; i++) {
        int j = start + t + i * Threads;
        v[i] = j < n ? key(scores[j]) : 0;
      }
    }
    // Work out the rank of every 32-token run in chronological order.
#pragma unroll
    for (int i = 0; i < Items; i++) {
      unsigned g = __ballot(v[i] > cut), e = __ballot(v[i] == cut);
      if (!lane)
        offsets[wave + i * (Threads / 32)] = __popc(g) + (__popc(e) << 16);
    }
    __syncthreads();
    unsigned x = t < words ? offsets[t] : 0;
    unsigned end = inclusive_count(x);
    if (lane == 31)
      totals[wave] = end;
    __syncthreads();
    if (!wave) {
      unsigned z = totals[lane];
      unsigned inclusive = inclusive_count(z);
      totals[lane] = inclusive - z;
      if constexpr (Tiled)
        if (lane == 31)
          total = inclusive;
    }
    __syncthreads();
    if (t < words)
      offsets[t] = end - x + totals[wave];
    __syncthreads();
    unsigned lower = (1u << lane) - 1;
#pragma unroll
    for (int i = 0; i < Items; i++) {
      unsigned g = __ballot(v[i] > cut), e = __ballot(v[i] == cut);
      unsigned base = offsets[wave + i * (Threads / 32)];
      unsigned ng = greater + (base & 65535) + __popc(g & lower);
      unsigned ne = equal + (base >> 16) + __popc(e & lower);
      int j = start + t + i * Threads;
      if (j < n && (v[i] > cut || (v[i] == cut && ne < take)))
        ids[ng + min(ne, take)] = position(j);
    }
    if constexpr (Tiled) {
      greater += total & 65535;
      equal += total >> 16;
      __syncthreads();
    }
  }
}

inline constexpr int local_keys = 20 * 1024;

inline void choose_causal(const float *scores, int n, int *ids, int stride,
                          int rows, hipStream_t stream = nullptr,
                          Sieve *work = nullptr) {
  int len = n + rows - 1;
  if (work && n >= 32768 && len <= Sieve::tile * Sieve::tiles) {
    static_assert(Sieve::capacity == 8 * 1024);
    int tiles = (len + Sieve::tile - 1) / Sieve::tile;
    dim3 grid(tiles, rows);
    sieve_count<<<grid, 512, 0, stream>>>(scores, n, stride, work);
    sieve_choose<<<rows, 1024, 0, stream>>>(work, tiles);
    sieve_gather<<<grid, 256, 0, stream>>>(scores, n, stride, work);
    choose_local<8, false, true><<<rows, 1024, 0, stream>>>(
        scores, n, ids, stride, work);
    choose_local<16, true, true><<<rows, 1024, 0, stream>>>(
        scores, n, ids, stride, work);
  } else if (len > top && len <= 8192)
    choose_local<8><<<rows, 1024, 0, stream>>>(scores, n, ids, stride);
  else if (len > 8192 && len <= local_keys)
    choose_local<20><<<rows, 1024, 0, stream>>>(scores, n, ids, stride);
  else if (len > local_keys)
    choose_local<16, true><<<rows, 1024, 0, stream>>>(scores, n, ids, stride);
  else
    choose<<<rows, 256, 0, stream>>>(scores, n, ids, stride);
}
} // namespace nano::dsa
