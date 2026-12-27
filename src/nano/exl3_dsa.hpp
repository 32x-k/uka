#pragma once
#include <cassert>
// Long-context DSA support for the EXL3-INT8 trunk. The short path keeps the
// existing float KV cache and short_mqa; once the causal prefix can exceed the
// 2048-key top-k, the same indexer/top-k/gather kernels the MXFP4 path uses are
// driven here against an FP8 Row8 cache. The two paths share the codebook and
// the scale rule, so a position that still fits the short window selects every
// key and reduces to the same arithmetic.
#include "dsa_exec.hpp"
#include "long_mqa.hpp"
#include "dsa_shards.hpp"

namespace nano {

// The single draft layer keeps full float K/V. Its indexer key uses
// the same FP8 block as the trunk cache.
struct DraftRow {
  Block8 key;
  float kv[512];
};

// Match each successor embedding with the preceding target hidden row.
// A final block may have fewer pairs. A valid duplicate keeps the
// projection tile full, and only the real pairs reach the cache.
__global__ void draft_join(const float *__restrict__ src, int pairs,
                            float *__restrict__ dst) {
  const int row = blockIdx.x, i = min(row, pairs - 1);
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    dst[2 * row * D + c] = src[i * D + c];
    dst[(2 * row + 1) * D + c] = src[(pairs + i) * D + c];
  }
}

// Fused MQA for the draft layer: its KV is already float, so the gather buffer
// is pure overhead. Same lane order and softmax as short_mqa, so it is bit
// identical to gather_draft + short_mqa.
__global__ void short_mqa_draft(const float *q, const DraftRow *rows,
                                const int *ids, int count, float *out) {
  int m = blockIdx.y;
  q += m * 4096;
  out += m * 4096;
  const int *sel = ids + m * dsa::top;
  count = min(count + m, dsa::top);
  __shared__ float scores[dsa::top];
  int t = threadIdx.x, base = blockIdx.x * 256;
  for (int j = t / 32; j < count; j += 8) {
    const float *kv = rows[sel[j]].kv;
    float a = 0;
    for (int k = t % 32; k < 256; k += 32)
      a += q[base + k] * kv[k];
    a = sum32(a);
    if (t % 32 == 0)
      scores[j] = a / 16;
  }
  __syncthreads();
  if (!t) {
    float peak = scores[0];
    for (int j = 1; j < count; j++)
      peak = fmaxf(scores[j], peak);
    float mass = 0;
    for (int j = 0; j < count; j++) {
      scores[j] = expf(scores[j] - peak);
      mass += scores[j];
    }
    for (int j = 0; j < count; j++)
      scores[j] /= mass;
  }
  __syncthreads();
  float a = 0;
  for (int j = 0; j < count; j++)
    a += scores[j] * rows[sel[j]].kv[256 + t];
  out[base + t] = a;
}

inline void short_mqa_draft_launch(const float *q, const DraftRow *rows,
                                   const int *ids, int count, float *out,
                                   int tokens = 1) {
  short_mqa_draft<<<dim3(dsa::heads, tokens), 256, 0, 0>>>(q, rows, ids, count,
                                                           out);
  HIP(hipGetLastError());
}

// One device block holding the long-context cache and the scratch the indexer
// needs. A single Arena allocation keeps the 128 MiB allocator chunk that the
// short path already pays for, instead of fragmenting it into several chunks.
struct DsaLong {
  static constexpr int norm_stride = 2 * D + 2 * 128;

  Cache8 cache;
  dsa::Shards shards{};
  DraftRow *draft_rows = nullptr;
  Query8 *queries = nullptr;
  float *scores = nullptr, *selected = nullptr;
  int *ids = nullptr;
  float *z = nullptr, *q_raw = nullptr, *key_raw = nullptr, *key_norm = nullptr,
        *mix_raw = nullptr, *norm = nullptr;
  // Opt-in GVR / streaming candidate window. The two paths are never active
  // together, so one window serves both.
  unsigned *cand_keys = nullptr, *threshold = nullptr, *count = nullptr;
  int *cand_ids = nullptr;
  float *sample = nullptr;
  void *dosa_work = nullptr;
  dsa::Config cfg;

  static size_t window_bytes(dsa::Config config) {
    return dsa::window_size(Device::chunk, config);
  }

  static size_t bytes(int limit, bool with_draft, int rows_cap, dsa::Config config, int cut = 0) {
    size_t n = 0;
    auto add = [&](size_t b) { n += dsa::aligned_bytes(b); };
    add(8ull * (size_t(limit) * sizeof(Payload8) +
                size_t(cut ? cut : limit) * sizeof(Index8)));
    if (with_draft)
      add(size_t(limit) * sizeof(DraftRow));
    add(size_t(rows_cap) * sizeof(Query8));
    add(size_t(Device::chunk) * size_t(limit) * sizeof(float));
    add(dsa::attention_bytes(Device::chunk, dsa::top, config));
    add(size_t(Device::chunk) * size_t(dsa::top) * sizeof(int));
    add(size_t(rows_cap) * size_t(D) * sizeof(float));
    add(size_t(rows_cap) * 512 * sizeof(float));
    add(size_t(rows_cap) * 128 * sizeof(float));
    add(size_t(rows_cap) * 128 * sizeof(float));
    add(size_t(rows_cap) * 4 * sizeof(float));
    add(size_t(with_draft ? 9 : 8) * size_t(norm_stride) * sizeof(float));
    add(window_bytes(config));
    add(dsa::dosa::scratch(Device::chunk, config));
    return n;
  }

  // The short path's float cache and the long block both land in one 128 MiB
  // Arena chunk for every limit up to about 8K, so only the bytes past that
  // chunk displace a hot expert from the R9700. The 16-row score/selected
  // scratch is 64 MiB of that total and does not grow with the limit.
  static size_t workspace_extra(int limit, bool with_draft, int rows_cap,
                                dsa::Config plan) {
    if (limit <= dsa::top)
      return 0;
    constexpr size_t chunk = size_t(128) << 20;
    const size_t short_bytes =
        std::max(size_t(9) * size_t(dsa::top) * 512 * sizeof(float), chunk);
    // Hold the expert placement fixed across gather and fused A/B runs.
    plan.fp8_fusion = false;
    const size_t long_bytes =
        std::max(bytes(limit, with_draft, rows_cap, plan), chunk);
    return long_bytes > short_bytes ? long_bytes - short_bytes : 0;
  }

  void init(Arena &g, Arena &peer, int limit, bool with_draft, int rows_cap) {
    // Keep the original expert placement budget for controlled comparisons.
    int cut = 0;
    if (const char *v = std::getenv("UKA_NANO_DSA_PREFIX")) {
      char *end = nullptr;
      long prefix = std::strtol(v, &end, 10);
      require(end != v && !*end && prefix >= dsa::top + Device::chunk &&
              prefix < limit && !cfg.stream);
      cut = int(prefix);
      shards.init(peer, g.id, cut, limit, Device::chunk, 8,
                  dsa::env_flag("UKA_NANO_DSA_QUORUM"));
    }
    static_assert(dsa::gvr_sample_max == dsa::gvr::sample_default);
    const size_t capacity = bytes(limit, with_draft, rows_cap, cfg, cut);
    byte *start = (byte *)g.alloc(capacity);
    byte *p = start;
    auto take = [&](size_t b) {
      byte *r = p;
      assert(dsa::aligned_bytes(b) <= capacity - size_t(p - start));
      p += dsa::aligned_bytes(b);
      return r;
    };
    const size_t count_rows = 8ull * limit;
    if (cut) {
      auto base = take(8ull * cut * sizeof(Index8) + count_rows * sizeof(Payload8));
      cache.bind(base, 8ull * cut, true);
    } else {
      cache.bind(take(count_rows * sizeof(Row8)), count_rows,
                 dsa::env_flag("UKA_NANO_DSA_SOA"));
    }
    if (with_draft)
      draft_rows = (DraftRow *)take(size_t(limit) * sizeof(DraftRow));
    queries = (Query8 *)take(size_t(rows_cap) * sizeof(Query8));
    scores =
        (float *)take(size_t(Device::chunk) * size_t(limit) * sizeof(float));
    selected =
        (float *)take(dsa::attention_bytes(Device::chunk, dsa::top, cfg));
    ids = (int *)take(size_t(Device::chunk) * size_t(dsa::top) * sizeof(int));
    z = (float *)take(size_t(rows_cap) * size_t(D) * sizeof(float));
    q_raw = (float *)take(size_t(rows_cap) * 512 * sizeof(float));
    key_raw = (float *)take(size_t(rows_cap) * 128 * sizeof(float));
    key_norm = (float *)take(size_t(rows_cap) * 128 * sizeof(float));
    mix_raw = (float *)take(size_t(rows_cap) * 4 * sizeof(float));
    norm = (float *)take(size_t(with_draft ? 9 : 8) * size_t(norm_stride) *
                         sizeof(float));
    if (auto size = dsa::dosa::scratch(Device::chunk, cfg))
      dosa_work = take(size);
    if (cfg.reuse_attention()) {
      // GVR finishes before gather or FP8 normalization writes selected.
      constexpr size_t hist = Device::chunk * dsa::bins;
      static_assert((hist + 2 * Device::chunk) * sizeof(unsigned) <=
                    Device::chunk * dsa::top * 16 * sizeof(float));
      cand_keys = reinterpret_cast<unsigned *>(selected);
      threshold = cand_keys + hist;
      count = threshold + Device::chunk;
    } else if (cfg.gvr || cfg.stream) {
      cand_keys =
          (unsigned *)take(size_t(Device::chunk) *
                           size_t(dsa::gvr::cap_default) * sizeof(unsigned));
      cand_ids = (int *)take(size_t(Device::chunk) *
                             size_t(dsa::gvr::cap_default) * sizeof(int));
      threshold = (unsigned *)take(size_t(Device::chunk) * sizeof(unsigned));
      count = (unsigned *)take(size_t(Device::chunk) * sizeof(unsigned));
      sample = (float *)take(size_t(Device::chunk) *
                             size_t(dsa::gvr_sample_max) * sizeof(float));
    }
    assert(size_t(p - start) == capacity);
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
  const float maximum = peak[0];
  // All waves must snapshot the reduction before the next KV group reuses it.
  __syncthreads();
  const float z = maximum ? exp2f(ceilf(log2f(maximum / 448.f))) : 1.f;
  for (int i = threadIdx.x; i < 128; i += blockDim.x)
    dst.codes[i] = encode8(p[i] / z);
  if (!threadIdx.x)
    dst.scale = z;
}

template <class KV>
__global__ __launch_bounds__(128) void store_kv_rows(
    KV *__restrict__ rows, const float *__restrict__ qkv, int M, int pos) {
  const int r = blockIdx.x;
  const float *k = qkv + size_t(M) * 4096 + size_t(r) * 256;
  const float *v = qkv + size_t(M) * 4352 + size_t(r) * 256;
  for (int g = 0; g < 4; g++)
    pack_block_dev(rows[pos + r].kv[g], (g < 2 ? k : v) + (g % 2) * 128);
}

__global__
__launch_bounds__(256) void store_draft_kv(DraftRow *__restrict__ rows, int pos,
                                           const float *__restrict__ qkv,
                                           int kbase, int vbase) {
  const int r = blockIdx.x;
  const float *k = qkv + kbase + size_t(r) * 256;
  const float *v = qkv + vbase + size_t(r) * 256;
  for (int t = threadIdx.x; t < 512; t += blockDim.x)
    rows[pos + r].kv[t] = t < 256 ? k[t] : v[t - 256];
}

template <class T>
__global__
__launch_bounds__(128) void pack_key_rows_t(T *__restrict__ rows,
                                            const float *__restrict__ keys) {
  const int r = blockIdx.x;
  pack_block_dev(rows[r].key, keys + size_t(r) * 128);
}

__global__
__launch_bounds__(128) void pack_queries(Query8 *__restrict__ q,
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
