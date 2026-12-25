#pragma once
#include "dsa_dosa.hpp"
#include "dsa_exec.hpp"
#include "dsa_stream.hpp"

namespace nano::dsa::dosa {
struct Expanded {
  float4 head[ih][32];
};
inline size_t scratch(int rows, Config cfg) {
  if (cfg.selector == Selector::Plus)
    return rows * sizeof(Expanded);
  return cfg.selector == Selector::Dosa ? rows * sizeof(unsigned) : 0;
}

__device__ inline float exact(const Query8 &q, const Block8 &k) {
  float s = 0;
  for (int h = 0; h < ih; ++h)
    s += q.mix[h] * fmaxf(0.f, wave_dot<idim>(q.heads[h].codes, k.codes) *
                                   q.heads[h].scale * k.scale);
  return s;
}

__global__ void seed_floor(const float *scores, int stride, unsigned *cut) {
  int m = blockIdx.x;
  radix_row<top>(scores + m * stride, pool, nullptr, cut + m);
}

// One workgroup builds the box once for all queries. Each wave evaluates
// its own causal row. Including future keys in the box can only widen it.
template <class Key>
__global__ void prune(const Query8 *queries, const Key *cache, float *scores,
                      int stride, int n, int rows, const unsigned *cut) {
  __shared__ Range box[idim], scales;
  int base = pool + blockIdx.x * block, t = threadIdx.x;
  int end = min(base + block, n + rows - 1);
  Range r{INFINITY, -INFINITY}, ks = r;
  for (int j = base; j < end; ++j) {
    r.add(e4(cache[j].key.codes[t]));
    if (!t)
      ks.add(cache[j].key.scale);
  }
  box[t] = r;
  if (!t)
    scales = ks;
  __syncthreads();
  int lane = t % 32;
  for (int m = t / 32; m < rows; m += idim / 32) {
    const auto &q = queries[m];
    float upper = 0;
    for (int h = 0; h < ih; ++h) {
      float a = 0;
      for (int i = lane; i < idim; i += 32)
        a += bound_term(e4(q.heads[h].codes[i]), box[i], q.mix[h]);
      upper += contribution(sum32(a), q.heads[h].scale, q.mix[h], scales);
    }
    bool skip = __shfl(key(upper), 0, 32) <= cut[m];
    for (int j = base; j < min(end, n + m); ++j) {
      float s = skip ? -INFINITY : exact(q, cache[j].key);
      if (!lane)
        scores[m * stride + j] = s;
    }
  }
}

// Decode once per query. Each vector holds the four products' query
// operands in the original wave_dot accumulation order.
__global__ void unpack_queries(const Query8 *queries, Expanded *out) {
  int m = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto &q = queries[m].heads[h];
  out[m].head[h][lane] =
      make_float4(e4(q.codes[lane]), e4(q.codes[lane + 32]),
                  e4(q.codes[lane + 64]), e4(q.codes[lane + 96]));
}

// Eight physical lanes emulate a wave per key. Reuse the decoded key
// across queries, but never share scores, head activations or cutoffs.
template <class Key>
__global__ void rank_tile(const Query8 *queries, const Expanded *expanded,
                          const Key *cache, float *scores, int stride, int n,
                          int rows) {
  int j = blockIdx.x * 16 + threadIdx.x / 8, lane = threadIdx.x % 8;
  int first = blockIdx.y * 16, end = min(first + 16, rows);
  if (j >= n + end - 1)
    return;
  const auto &k = cache[j].key;
  float4 v[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    auto b = k.codes + lane + 8 * t;
    v[t] = make_float4(e4(b[0]), e4(b[32]), e4(b[64]), e4(b[96]));
  }
#pragma unroll 1
  for (int m = first; m < end; ++m) {
    float s = 0;
#pragma unroll
    for (int h = 0; h < ih; ++h) {
      float a[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        auto x = expanded[m].head[h][lane + 8 * t];
        a[t] = x.x * v[t].x + x.y * v[t].y + x.z * v[t].z + x.w * v[t].w;
      }
      float d = fold(a);
#pragma unroll
      for (int step = 4; step; step /= 2)
        d += __shfl_down(d, step, 8);
      const auto &q = queries[m];
      s += q.mix[h] * fmaxf(0.f, d * q.heads[h].scale * k.scale);
    }
    if (!lane && j < n + m)
      scores[m * stride + j] = s;
  }
}

template <class Key>
inline void rank(Selector mode, const Query8 *q, const Key *cache,
                 float *scores, int stride, int n, int rows, void *work,
                 hipStream_t st = nullptr) {
  int len = n + rows - 1;
  if (mode == Selector::Plus && use_tile(rows, len)) {
    auto expanded = static_cast<Expanded *>(work);
    unpack_queries<<<rows, idim, 0, st>>>(q, expanded);
    rank_tile<<<dim3((len + 15) / 16, (rows + 15) / 16), 128, 0, st>>>(
        q, expanded, cache, scores, stride, n, rows);
  } else if (mode == Selector::Dosa && n >= pool && len > pool) {
    auto cut = static_cast<unsigned *>(work);
    rank_keys<<<dim3(pool / 4, rows), 128, 0, st>>>(q, cache, scores, stride,
                                                    n);
    seed_floor<<<rows, 256, 0, st>>>(scores, stride, cut);
    prune<<<(len - pool + block - 1) / block, idim, 0, st>>>(
        q, cache, scores, stride, n, rows, cut);
  } else {
    rank_keys<<<dim3((len + 3) / 4, rows), 128, 0, st>>>(q, cache, scores,
                                                         stride, n);
  }
}
} // namespace nano::dsa::dosa
