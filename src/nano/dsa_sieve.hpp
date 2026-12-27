#pragma once
#include "dsa_gpu.hpp"

namespace nano::dsa {
__device__ __forceinline__ unsigned inclusive_count(unsigned x) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    unsigned a = __shfl_up(x, d, 32);
    if (int(threadIdx.x % 32) >= d)
      x += a;
  }
  return x;
}

// This temporary view fits in a single query's gathered KV scratch.
// Candidate slots are ordered by position. Oversized windows never write
// the compact arrays, so the original scores remain available for fallback.
struct Sieve {
  static constexpr int tile = 2048, tiles = 512, bins = 512, capacity = 8192;
  unsigned cut, count, base[tiles];
  unsigned hist[tiles][bins];
  unsigned keys[capacity];
  int pos[capacity];
};

// Compress a sortable float key to 512 monotonically ordered bins.
// Clipping the exponent can only widen the set; it cannot reorder keys.
// Keep the sign and use three high fraction bits for each of the 32
// exponents around unity. Reflect negative magnitudes just as key() does.
__host__ __device__ constexpr unsigned bin_for(unsigned key) {
  unsigned x = key >> 31 ? key : ~key;
  int bucket = int(x >> 20) - (2048 + (127 - 16) * 8);
  unsigned mag = bucket < 0 ? 0 : bucket > 255 ? 255 : bucket;
  return key >> 31 ? mag + 256 : 255 - mag;
}

__global__ void sieve_count(const float *__restrict__ scores, int n, int stride,
                            Sieve *__restrict__ work) {
  constexpr int copies = 4;
  __shared__ unsigned hist[Sieve::bins][copies];
  int t = threadIdx.x, tile = blockIdx.x;
  n += blockIdx.y;
  scores += blockIdx.y * stride;
#pragma unroll
  for (int i = 0; i < copies; i++)
    hist[t][i] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Sieve::tile; i += 512) {
    int j = tile * Sieve::tile + i + t;
    if (j < n)
      atomicAdd(&hist[bin_for(key(scores[j]))][t % copies], 1u);
  }
  __syncthreads();
  unsigned count = 0;
#pragma unroll
  for (int i = 0; i < copies; i++)
    count += hist[t][i];
  work[blockIdx.y].hist[tile][t] = count;
}

// Find the highest cutoff whose inclusive count reaches top. If the
// window fits, scan the contributing tile counts in chronological order.
__global__ __launch_bounds__(1024) void sieve_choose(Sieve *work, int tiles) {
  __shared__ unsigned partial[512], totals[16], selected, size;
  int t = threadIdx.x, lane = t % 32, wave = t / 32;
  auto &row = work[blockIdx.x];
  unsigned sum = 0;
#pragma unroll 8
  for (int k = t / 512; k < tiles; k += 2)
    sum += row.hist[k][511 - t % 512];
  if (t >= 512)
    partial[t - 512] = sum;
  __syncthreads();
  unsigned end = 0;
  if (t < 512) {
    sum += partial[t];
    end = inclusive_count(sum);
    if (lane == 31)
      totals[wave] = end;
  }
  __syncthreads();
  if (t < 512) {
#pragma unroll
    for (int i = 0; i < 16; i++)
      if (wave > i)
        end += totals[i];
    if (end - sum < top && top <= end) {
      size = end;
      selected = 511 - t;
    }
  }
  __syncthreads();
  if (!t) {
    row.count = size;
    row.cut = selected;
  }
  if (size > Sieve::capacity)
    return;
  for (int tile = wave; tile < tiles; tile += 32) {
    unsigned count = 0;
    for (int k = selected + lane; k < Sieve::bins; k += 32)
      count += row.hist[tile][k];
    count = inclusive_count(count);
    if (lane == 31)
      partial[tile] = count;
  }
  __syncthreads();
  if (!wave) {
    unsigned offset = 0;
    for (int i = 0; i < tiles; i += 32) {
      int ti = i + lane;
      unsigned v = ti < tiles ? partial[ti] : 0;
      auto a = inclusive_count(v);
      if (ti < tiles)
        row.base[ti] = offset + a - v;
      offset += __shfl(a, 31, 32);
    }
  }
}

// Use the same bins for compaction. A ballot covers 32 consecutive
// positions, and the per-tile ranks preserve the order of all ties.
__global__ void sieve_gather(const float *__restrict__ scores, int n, int stride,
                             Sieve *__restrict__ work) {
  constexpr int items = Sieve::tile / 256;
  static_assert(items % 4 == 0);
  auto &row = work[blockIdx.y];
  if (row.count > Sieve::capacity)
    return;
  int t = threadIdx.x, lane = t % 32, tile = blockIdx.x;
  n += blockIdx.y;
  scores += blockIdx.y * stride;
  unsigned start = row.base[tile];
  unsigned cut = row.cut;
  __shared__ unsigned offsets[8 * items];
  int first = tile * Sieve::tile + t;
  unsigned v[items], mask[items];
#pragma unroll
  for (int i = 0; i < items; i++) {
    int j = first + i * 256;
    v[i] = j < n ? key(scores[j]) : 0;
    mask[i] = __ballot(j < n && bin_for(v[i]) >= cut);
    if (!lane)
      offsets[i * 8 + t / 32] = __popc(mask[i]);
  }
  __syncthreads();
  if (t < 32) {
    unsigned a = start;
#pragma unroll
    for (int i = 0; i < 8 * items; i += 32) {
      unsigned x = offsets[t + i];
      unsigned y = inclusive_count(x);
      offsets[t + i] = a + y - x;
      a += __shfl(y, 31, 32);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < items; i++) {
    if (mask[i] & (1u << lane)) {
      unsigned k = offsets[i * 8 + t / 32] + __popc(mask[i] & ((1u << lane) - 1));
      row.keys[k] = v[i];
      row.pos[k] = first + i * 256;
    }
  }
}

} // namespace nano::dsa
