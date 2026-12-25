#pragma once
// Long-context DSA support for the EXL3-INT8 trunk. The short path keeps the
// existing float KV cache and short_mqa; once the causal prefix can exceed the
// 2048-key top-k, the same indexer/top-k/gather kernels the MXFP4 path uses are
// driven here against an FP8 Row8 cache. The two paths share the codebook and
// the scale rule, so a position that still fits the short window selects every
// key and reduces to the same arithmetic.
#include "long_mqa.hpp"

namespace nano {

// The draft layer keeps full float K/V (it is one layer, and its rows are
// written one at a time during prefill), but its indexer key uses the same
// FP8 block as the trunk cache.
struct DraftRow {
  Block8 key;
  float kv[512];
};

// One device block holding the long-context cache and the scratch the indexer
// needs. A single Arena allocation keeps the 128 MiB allocator chunk that the
// short path already pays for, instead of fragmenting it into several chunks.
struct DsaLong {
  static constexpr int norm_stride = 2 * D + 2 * 128;

  Row8 *rows = nullptr;
  DraftRow *draft_rows = nullptr;
  Query8 *queries = nullptr;
  float *scores = nullptr, *selected = nullptr;
  int *ids = nullptr;
  float *z = nullptr, *q_raw = nullptr, *key_raw = nullptr, *key_norm = nullptr,
        *mix_raw = nullptr, *norm = nullptr;

  static size_t bytes(int limit, bool with_draft, int rows_cap) {
    size_t n = 0;
    auto add = [&](size_t b) { n += (b + 255) & ~size_t(255); };
    add(8ull * size_t(limit) * sizeof(Row8));
    if (with_draft)
      add(size_t(limit) * sizeof(DraftRow));
    add(size_t(rows_cap) * sizeof(Query8));
    add(size_t(Device::chunk) * size_t(limit) * sizeof(float));
    add(size_t(Device::chunk) * size_t(dsa::top) * 512 * sizeof(float));
    add(size_t(Device::chunk) * size_t(dsa::top) * sizeof(int));
    add(size_t(rows_cap) * size_t(D) * sizeof(float));
    add(size_t(rows_cap) * 512 * sizeof(float));
    add(size_t(rows_cap) * 128 * sizeof(float));
    add(size_t(rows_cap) * 128 * sizeof(float));
    add(size_t(rows_cap) * 4 * sizeof(float));
    add(size_t(with_draft ? 9 : 8) * size_t(norm_stride) * sizeof(float));
    return n;
  }

  // The short path's float cache and the long block both land in one 128 MiB
  // Arena chunk for every limit up to about 8K, so only the bytes past that
  // chunk displace a hot expert from the R9700. The 16-row score/selected
  // scratch is 64 MiB of that total and does not grow with the limit.
  static size_t workspace_extra(int limit, bool with_draft, int rows_cap) {
    if (limit <= dsa::top)
      return 0;
    constexpr size_t chunk = size_t(128) << 20;
    const size_t short_bytes =
        std::max(size_t(9) * size_t(dsa::top) * 512 * sizeof(float), chunk);
    const size_t long_bytes = std::max(bytes(limit, with_draft, rows_cap), chunk);
    return long_bytes > short_bytes ? long_bytes - short_bytes : 0;
  }

  void init(Arena &g, int limit, bool with_draft, int rows_cap) {
    byte *p = (byte *)g.alloc(bytes(limit, with_draft, rows_cap));
    auto take = [&](size_t b) {
      byte *r = p;
      p += (b + 255) & ~size_t(255);
      return r;
    };
    rows = (Row8 *)take(8ull * size_t(limit) * sizeof(Row8));
    if (with_draft)
      draft_rows = (DraftRow *)take(size_t(limit) * sizeof(DraftRow));
    queries = (Query8 *)take(size_t(rows_cap) * sizeof(Query8));
    scores = (float *)take(size_t(Device::chunk) * size_t(limit) *
                           sizeof(float));
    selected = (float *)take(size_t(Device::chunk) * size_t(dsa::top) * 512 *
                             sizeof(float));
    ids = (int *)take(size_t(Device::chunk) * size_t(dsa::top) * sizeof(int));
    z = (float *)take(size_t(rows_cap) * size_t(D) * sizeof(float));
    q_raw = (float *)take(size_t(rows_cap) * 512 * sizeof(float));
    key_raw = (float *)take(size_t(rows_cap) * 128 * sizeof(float));
    key_norm = (float *)take(size_t(rows_cap) * 128 * sizeof(float));
    mix_raw = (float *)take(size_t(rows_cap) * 4 * sizeof(float));
    norm = (float *)take(size_t(with_draft ? 9 : 8) * size_t(norm_stride) *
                         sizeof(float));
  }
};

// Quantise one 128-wide group with the same power-of-two scale kv_store uses.
// The caller supplies the four groups in Row8 order: k[0:128], k[128:256],
// v[0:128], v[128:256].
__device__ __forceinline__ void pack_block_dev(Block8 &dst, const float *p) {
  __shared__ float peak[128];
  float m = 0;
  for (int i = threadIdx.x; i < 128; i += blockDim.x)
    m = fmaxf(m, fabsf(p[i]));
  peak[threadIdx.x] = m;
  __syncthreads();
  for (int step = 64; step; step /= 2) {
    if (int(threadIdx.x) < step)
      peak[threadIdx.x] = fmaxf(peak[threadIdx.x], peak[threadIdx.x + step]);
    __syncthreads();
  }
  const float z = peak[0] ? exp2f(ceilf(log2f(peak[0] / 448.f))) : 1.f;
  for (int i = threadIdx.x; i < 128; i += blockDim.x)
    dst.codes[i] = encode8(p[i] / z);
  if (!threadIdx.x)
    dst.scale = z;
}

__global__ __launch_bounds__(128) void store_kv_rows(Row8 *__restrict__ rows,
                                                     const float *__restrict__ qkv,
                                                     int M, int pos) {
  const int r = blockIdx.x;
  const float *k = qkv + size_t(M) * 4096 + size_t(r) * 256;
  const float *v = qkv + size_t(M) * 4352 + size_t(r) * 256;
  for (int g = 0; g < 4; g++)
    pack_block_dev(rows[pos + r].kv[g], (g < 2 ? k : v) + (g % 2) * 128);
}

__global__ __launch_bounds__(256) void store_draft_kv(DraftRow *__restrict__ rows,
                                                      int pos,
                                                      const float *__restrict__ qkv,
                                                      int kbase, int vbase) {
  const int r = blockIdx.x;
  const float *k = qkv + kbase + size_t(r) * 256;
  const float *v = qkv + vbase + size_t(r) * 256;
  for (int t = threadIdx.x; t < 512; t += blockDim.x)
    rows[pos + r].kv[t] = t < 256 ? k[t] : v[t - 256];
}

template <class T>
__global__ __launch_bounds__(128) void pack_key_rows_t(T *__restrict__ rows,
                                                       const float *__restrict__ keys) {
  const int r = blockIdx.x;
  pack_block_dev(rows[r].key, keys + size_t(r) * 128);
}

__global__ __launch_bounds__(128) void pack_queries(Query8 *__restrict__ q,
                                                    const float *__restrict__ raw,
                                                    const float *__restrict__ mix) {
  const int r = blockIdx.y, h = blockIdx.x;
  pack_block_dev(q[r].heads[h], raw + size_t(r) * 512 + size_t(h) * 128);
  if (!h && threadIdx.x < 4)
    q[r].mix[threadIdx.x] = mix[size_t(r) * 4 + threadIdx.x];
}

__global__ __launch_bounds__(256) void layernorm_rows(
    float *__restrict__ dst, const float *__restrict__ gain,
    const float *__restrict__ bias, const float *__restrict__ x, int width,
    int out_width) {
  __shared__ float s[256];
  const int r = blockIdx.x;
  const float *p = x + size_t(r) * width;
  float mean = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    mean += p[i];
  s[threadIdx.x] = mean;
  __syncthreads();
  for (int step = blockDim.x / 2; step; step /= 2) {
    if (int(threadIdx.x) < step)
      s[threadIdx.x] += s[threadIdx.x + step];
    __syncthreads();
  }
  mean = s[0] / width;
  __syncthreads();
  float var = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    var += (p[i] - mean) * (p[i] - mean);
  s[threadIdx.x] = var;
  __syncthreads();
  for (int step = blockDim.x / 2; step; step /= 2) {
    if (int(threadIdx.x) < step)
      s[threadIdx.x] += s[threadIdx.x + step];
    __syncthreads();
  }
  const float inv = rsqrtf(s[0] / width + 1e-6f);
  float *o = dst + size_t(r) * out_width;
  for (int i = threadIdx.x; i < out_width; i += blockDim.x)
    o[i] = (p[i] - mean) * inv * gain[i] + bias[i];
}

// The same indexer dot as rank_keys, but the key rows are DraftRow (float KV)
// rather than Row8, so the stride differs even though the key block is first.
__global__ void rank_keys_draft(const Query8 *queries, const DraftRow *cache,
                                float *scores, int stride, int n) {
  int m = blockIdx.y, j = blockIdx.x * 4 + threadIdx.x / 32;
  if (j >= n + m)
    return;
  auto &q = queries[m];
  auto &k = cache[j].key;
  float s = 0;
  for (int h = 0; h < 4; h++)
    s += q.mix[h] * fmaxf(0.f, dsa::wave_dot<128>(q.heads[h].codes, k.codes) *
                                   q.heads[h].scale * k.scale);
  if (threadIdx.x % 32 == 0)
    scores[m * stride + j] = s;
}

__global__ void gather_draft(const DraftRow *rows, const int *ids, float *dst,
                             int n) {
  int m = blockIdx.y, i = blockIdx.x, t = threadIdx.x;
  if (i >= n + m)
    return;
  int offset = m * dsa::top + i;
  dst[offset * 512 + t] = rows[ids[offset]].kv[t];
}

} // namespace nano
