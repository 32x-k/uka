#pragma once
#include "device.hpp"
#include "dsa_exec.hpp"
#include "dsa_dosa_gpu.hpp"
#include "dsa_local.hpp"
#include "short_mqa.hpp"
#include "uka/rdna_wave.hpp"

namespace gvr = nano::dsa::gvr;

// FP8-fused MQA. The old path expands the selected 2048 rows into a 4 MiB
// float buffer (gather_kv) and then reads it back. These kernels read the
// packed Row8 and its per-128 scale directly. Every e4()*scale product is
// exact in float and the accumulation order is the same as the float path, so
// the output is bit-identical. With fusion off, strict prefill can still stage V alone.
template <class KV>
__device__ __forceinline__ float row8_kv(const KV &r, int c) {
  const Block8 &b = r.kv[c >> 7];
  return e4(b.codes[c & 127]) * b.scale;
}

__device__ __forceinline__ float4 expand_kv4(const Block8 &b, int lane) {
  uint32_t codes;
  __builtin_memcpy(&codes, b.codes + lane * 4, sizeof(codes));
  float4 v;
#pragma unroll
  for (int k = 0; k < 4; k++)
    v[k] = e4(byte(codes >> (k * 8))) * b.scale;
  return v;
}

// One wave decodes a selected key once for all heads. During strict
// prefill the same wave also expands V, so the later weighted sum reads
// contiguous values without materializing or rereading the K matrix.
template <class KV, bool ExpandV = false, int Keys = 1>
__global__ void fp8_logits(const float *q, const KV *rows, const int *ids,
                           int count, float *weights, float *values = nullptr) {
  static_assert(Keys == 1 || (Keys == 4 && ExpandV && dsa::top % 32 == 0));
  int m = blockIdx.y, lane = threadIdx.x % 32;
  int j = blockIdx.x * (8 * Keys) + threadIdx.x / 32;
  // Multiple keys share the query registers only for a full top-k.
  if (j + 8 * (Keys - 1) >= min(count + m, dsa::top))
    return;
  float k[Keys][8];
#pragma unroll
  for (int b = 0; b < Keys; b++) {
    int at = m * dsa::top + j + b * 8;
    const auto &row = rows[ids[at]];
    if constexpr (ExpandV) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        int index = at * 64 + i * 32 + lane;
        reinterpret_cast<float4 *>(values)[index] =
            expand_kv4(row.kv[2 + i], lane);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
      k[b][i] = row8_kv(row, lane + 32 * i);
  }
  for (int h = 0; h < dsa::heads; h++) {
    int head = m * dsa::heads + h;
    float a[Keys]{};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = q[head * 256 + lane + 32 * i];
#pragma unroll
      for (int b = 0; b < Keys; b++)
        a[b] += v * k[b][i];
    }
#pragma unroll
    for (int b = 0; b < Keys; b++) {
      float dot = ExpandV ? uka::rdna::sum32_lane0(a[b]) : sum32(a[b]);
      if (!lane)
        weights[head * dsa::top + j + b * 8] = dot / 16;
    }
  }
}

template <int Heads, int Pitch = 256, int Unroll = 8, bool Full = false>
__global__ void selected_values(const float *logits, const float *values,
                                int count, float *out) {
  int m = blockIdx.y, base = m * dsa::heads + blockIdx.x * Heads;
  count = Full ? dsa::top : min(count + m, dsa::top);
  __shared__ float scores[Heads][dsa::top];
  for (int j = threadIdx.x; j < count; j += 256)
    for (int h = 0; h < Heads; h++)
      scores[h][j] = logits[(base + h) * dsa::top + j];
  // Selected V is private to each query. A contiguous cache interleaves
  // K and V, and all queries start at the same value row.
  static_assert(Pitch == 256 || Pitch == 512);
  if constexpr (Pitch == 256)
    values += m * dsa::top * 256;
  prefill_weighted<Pitch, Unroll>(scores, values, count, out + base * 256);
}

// One wave owns a key and reuses it across heads. Retain the original
// eight products per lane and the 16, 8, 4, 2, 1 reduction order.
__global__ void contiguous_logits(const float *q, const float *kv, int count,
                                  float *scores) {
  int m = blockIdx.y, lane = threadIdx.x % 32;
  int j = blockIdx.x * 8 + threadIdx.x / 32;
  if (j >= count + m)
    return;
  float k[8];
#pragma unroll
  for (int i = 0; i < 8; i++)
    k[i] = kv[j * 512 + lane + i * 32];
  for (int h = 0; h < dsa::heads; h++) {
    int head = m * dsa::heads + h;
    float dot = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
      dot += q[head * 256 + lane + i * 32] * k[i];
    dot = uka::rdna::sum32_lane0(dot);
    if (!lane)
      scores[head * dsa::top + j] = dot / 16;
  }
}

inline void contiguous_mqa(const float *q, const float *kv, int count,
                           float *out, int tokens, float *scores) {
  require(count > 0 && count + tokens - 1 <= dsa::top);
  for (int g = 0; g < tokens; g += Device::chunk) {
    int n = std::min(Device::chunk, tokens - g), first = count + g;
    contiguous_logits<<<dim3((first + n - 1 + 7) / 8, n), 256>>>(
        q + g * 4096, kv, first, scores);
    HIP(hipGetLastError());
    if (n == Device::chunk)
      selected_values<2, 512><<<dim3(dsa::heads / 2, n), 256>>>(
          scores, kv + 256, first, out + g * 4096);
    else
      selected_values<1, 512, 32><<<dim3(dsa::heads, n), 256>>>(
          scores, kv + 256, first, out + g * 4096);
    HIP(hipGetLastError());
  }
}

// For a complete top-k a wave reuses two keys across two heads at
// a time. Each lane owns both halves of the original dot. Their sum
// is the first (+16) reduction, followed by the same +8, +4, +2, +1.
template <class KV>
__global__ void
selected_logits_pair(const float *__restrict__ q, const KV *__restrict__ rows,
                     const int *__restrict__ ids, float *__restrict__ weights,
                     float *__restrict__ values) {
  constexpr int Heads = 2, Keys = 2, Width = 32 / Heads;
  int t = threadIdx.x, lane = t % 32, m = blockIdx.y;
  int j = blockIdx.x * (8 * Keys) + t / 32;
  float k[Keys][8][Heads];
#pragma unroll
  for (int b = 0; b < Keys; b++) {
    int at = m * dsa::top + j + b * 8;
    const auto &row = rows[ids[at]];
    for (int z = 0; z < 2; z++)
      reinterpret_cast<float4 *>(values)[at * 64 + z * 32 + lane] =
          expand_kv4(row.kv[2 + z], lane);
#pragma unroll
    for (int c = 0; c < 8; c++)
#pragma unroll
      for (int i = 0; i < Heads; i++)
        k[b][c][i] = row8_kv(row, (t % Width) + i * Width + c * 32);
  }
  for (int h = lane / Width; h < dsa::heads; h += Heads) {
    int head = m * dsa::heads + h;
    float z[Keys][Heads]{};
#pragma unroll
    for (int c = 0; c < 8; c++)
#pragma unroll
      for (int i = 0; i < Heads; i++) {
        float y = q[head * 256 + (t % Width) + i * Width + c * 32];
#pragma unroll
        for (int b = 0; b < Keys; b++)
          z[b][i] += y * k[b][c][i];
      }
#pragma unroll
    for (int b = 0; b < Keys; b++) {
      float p = uka::rdna::row_sum(z[b][0] + z[b][1]);
      if (t % Width == 0)
        weights[head * dsa::top + j + b * 8] = p / 16;
    }
  }
}

// Normalize in place. Only the elementwise operations run in parallel.
__global__ void selected_normalize(float *logits) {
  int t = threadIdx.x;
  logits += blockIdx.x * dsa::top;
  __shared__ float peaks[8], peak, mass, exps[dsa::top];
  float x[8], mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    x[j] = logits[t + 256 * j];
    mx = fmaxf(mx, x[j]);
  }
  mx = short_mqa_max32(mx);
  if (!(t % 32))
    peaks[t / 32] = mx;
  __syncthreads();
  if (!t) {
    float p = peaks[0];
    for (int w = 1; w < 8; w++)
      p = fmaxf(p, peaks[w]);
    peak = p;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; j++)
    exps[t + j * 256] = expf(x[j] - peak);
  __syncthreads();
  if (!t) {
    float z = 0;
#pragma unroll 64
    for (int j = 0; j < dsa::top; j++)
      z += exps[j];
    mass = z;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; j++)
    logits[t + j * 256] = exps[t + j * 256] / mass;
}

// Four adjacent heads share a load of V. Each thread still walks all
// normalized coefficients in ascending key order.
__global__ void selected_readout(const float4 *__restrict__ weights,
                                 const float *__restrict__ values, float *out) {
  constexpr int H = 4, C = 64;
  int t = threadIdx.x + blockIdx.z * C;
  int base = blockIdx.y * dsa::heads + blockIdx.x * H;
  weights += base * (dsa::top / 4);
  values += blockIdx.y * dsa::top * 256 + t;
  float a[H]{};
#pragma unroll 4
  for (int j = 0; j < dsa::top / 4; j++) {
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
      v[k] = values[(j * 4 + k) * 256];
#pragma unroll
    for (int h = 0; h < H; h++) {
      float4 w = weights[h * (dsa::top / 4) + j];
#pragma unroll
      for (int k = 0; k < 4; k++)
        a[h] += v[k] * w[k];
    }
  }
#pragma unroll
  for (int h = 0; h < H; h++)
    out[(base + h) * 256 + t] = a[h];
}

template <class KV>
inline void selected_prefill(const float *q, const KV *rows, const int *ids,
                             int count, float *out, int tokens, float *work) {
  // Reuse the selected K/V scratch. No extra allocation or cache format.
  static_assert(dsa::heads + 256 <= 512);
  float *values = work + tokens * dsa::heads * dsa::top;
  int n = std::min(count + tokens - 1, dsa::top);
  if (tokens >= 16 && count >= dsa::top) {
    static_assert(dsa::top == 2048 && dsa::heads % 4 == 0);
    selected_logits_pair<<<dim3(dsa::top / 16, tokens), 256>>>(
        q, rows, ids, work, values);
    selected_normalize<<<tokens * dsa::heads, 256>>>(work);
    selected_readout<<<dim3(dsa::heads / 4, tokens, 4), 64>>>(
        reinterpret_cast<const float4 *>(work), values, out);
    HIP(hipGetLastError());
    return;
  }
  fp8_logits<KV, true><<<dim3((n + 7) / 8, tokens), 256>>>(
      q, rows, ids, count, work, values);
  HIP(hipGetLastError());
  // Share the V load across heads on full query batches. Smaller
  // batches need all the available blocks for parallelism.
  static_assert(dsa::heads % 2 == 0);
  if (tokens >= 16)
    selected_values<2><<<dim3(dsa::heads / 2, tokens), 256>>>(
        work, values, count, out);
  // With few independent heads, issue more V reads ahead of the ordered
  // sum. Only the shortest causal row can establish a full top-k.
  else if (count >= dsa::top)
    selected_values<1, 256, 64, true><<<dim3(dsa::heads, tokens), 256>>>(
        work, values, count, out);
  else if (count >= dsa::top / 2)
    selected_values<1, 256, 32><<<dim3(dsa::heads, tokens), 256>>>(
        work, values, count, out);
  else
    selected_values<1><<<dim3(dsa::heads, tokens), 256>>>(
        work, values, count, out);
  HIP(hipGetLastError());
}

__global__ void fp8_normalize(float *weights, int count, float *peaks,
                              float *masses, int splits) {
  int h = blockIdx.x, m = blockIdx.y, s = blockIdx.z;
  int t = threadIdx.x, w = t / 32, lane = t % 32;
  int n = min(count + m, dsa::top);
  int lo = n * s / splits, len = n * (s + 1) / splits - lo;
  auto dst = weights + (m * dsa::heads + h) * dsa::top + lo;
  __shared__ float scores[dsa::top], reduced[8], peak;
  for (int i = t; i < len; i += 256)
    scores[i] = dst[i];
  __syncthreads();
  if (splits == 1) {
    if (!t) {
      float p = scores[0], mass = 0;
      for (int i = 1; i < len; i++)
        p = fmaxf(scores[i], p);
      for (int i = 0; i < len; i++) {
        scores[i] = expf(scores[i] - p);
        mass += scores[i];
      }
      for (int i = 0; i < len; i++)
        scores[i] /= mass;
    }
    __syncthreads();
    for (int i = t; i < len; i += 256)
      dst[i] = scores[i];
    return;
  }
  float mx = -INFINITY;
  for (int i = t; i < len; i += 256)
    mx = fmaxf(mx, scores[i]);
  mx = short_mqa_max32(mx);
  if (!lane)
    reduced[w] = mx;
  __syncthreads();
  if (!t) {
    float p = reduced[0];
    for (int i = 1; i < 8; i++)
      p = fmaxf(p, reduced[i]);
    peak = p;
  }
  __syncthreads();
  float mass = 0;
  for (int i = t; i < len; i += 256) {
    float e = expf(scores[i] - peak);
    scores[i] = e;
    mass += e;
  }
  mass = sum32(mass);
  __syncthreads();
  if (!lane)
    reduced[w] = mass;
  __syncthreads();
  int base = (m * 16 + h) * splits + s;
  if (!t) {
    float total = 0;
    for (int i = 0; i < 8; i++)
      total += reduced[i];
    peaks[base] = peak;
    masses[base] = total;
  }
  for (int i = t; i < len; i += 256)
    dst[i] = scores[i];
}

// One thread owns a value channel across all heads. Broadcast each
// decoded value from a register and stage a tile of weights in LDS.
template <class KV>
__global__ void fp8_values(const KV *rows, const int *ids, int count,
                           const float *weights, float *out, int splits) {
  int m = blockIdx.y, s = blockIdx.z, t = threadIdx.x;
  int n = min(count + m, dsa::top), lo = n * s / splits,
      hi = n * (s + 1) / splits;
  float acc[dsa::heads] = {};
  constexpr int tile = 32;
  __shared__ float w[tile][dsa::heads];
  for (int start = lo; start < hi; start += tile) {
    for (int i = t; i < tile * dsa::heads; i += 256) {
      int h = i / tile, j = i % tile;
      if (start + j < hi)
        w[j][h] = weights[(m * dsa::heads + h) * dsa::top + start + j];
    }
    __syncthreads();
    for (int j = 0; j < min(tile, hi - start); j++) {
      float v = row8_kv(rows[ids[m * dsa::top + start + j]], 256 + t);
#pragma unroll
      for (int h = 0; h < dsa::heads; h++)
        acc[h] += w[j][h] * v;
    }
    __syncthreads();
  }
#pragma unroll
  for (int h = 0; h < dsa::heads; h++)
    out[((m * dsa::heads + h) * splits + s) * 256 + t] = acc[h];
}

template <class KV>
inline void short_mqa_fp8_launch(const float *q, const KV *rows,
                                 const int *ids, int count, float *out,
                                 int tokens, float *weights) {
  int keys = std::min(count + tokens - 1, dsa::top);
  int splits = short_mqa_parallel_enabled() ? short_mqa_splits(keys) : 1;
  float *peaks = nullptr, *masses = nullptr, *partial = out;
  if (splits > 1) {
    static ShortMqaWorkspace<float> cached[8];
    int device = 0;
    HIP(hipGetDevice(&device));
    auto &workspace = cached[device & 7];
    workspace.reserve(tokens, splits);
    peaks = workspace.peaks;
    masses = workspace.masses;
    partial = workspace.partial;
  }
  fp8_logits<<<dim3((keys + 7) / 8, tokens), 256>>>(q, rows, ids, count,
                                                    weights);
  fp8_normalize<<<dim3(dsa::heads, tokens, splits), 256>>>(
      weights, count, peaks, masses, splits);
  fp8_values<<<dim3(1, tokens, splits), 256>>>(rows, ids, count, weights,
                                               partial, splits);
  if (splits > 1)
    short_mqa_merge<float><<<dim3(dsa::heads, tokens), 256>>>(peaks, masses, partial,
                                                       splits, out);
  HIP(hipGetLastError());
}

// Materialize only selected rows in causal order for the scalar MQA reduction.
template <class KV>
__global__ void gather_kv(const KV *rows, const int *ids, float *dst, int n) {
  int m = blockIdx.y, i = blockIdx.x, t = threadIdx.x;
  if (i >= n + m)
    return;
  int offset = m * dsa::top + i;
  auto &b = rows[ids[offset]].kv[t / 128];
  dst[offset * 512 + t] = e4(b.codes[t % 128]) * b.scale;
}

// One wave expands a full 128-byte E4M3 block. Each lane reads
// four adjacent codes and stores the four FP32 products.
template <class KV>
__global__ void gather_kv_prefill(const KV *rows, const int *ids, float *dst,
                                  int n) {
  int m = blockIdx.y, i = blockIdx.x, t = threadIdx.x;
  if (i >= n + m)
    return;
  int offset = m * dsa::top + i;
  const auto &b = rows[ids[offset]].kv[t / 32];
  reinterpret_cast<float4 *>(dst)[offset * 128 + t] = expand_kv4(b, t % 32);
}

struct LongCache {
  Cache8 storage;
  Query8 *queries;
  float *scores, *selected;
  int *ids;
  // GVR / streaming workspace. Both opt-in paths share the window because
  // they are never active at the same time.
  unsigned *cand_keys, *threshold, *count;
  int *cand_ids;
  float *sample;
  void *dosa_work = nullptr;
  dsa::Config cfg;
  static int slots(int limit) {
    if (limit <= dsa::top)
      return 233;
    // Reserve the full cache and batch workspace. Each displaced expert ID
    // frees two MXFP4 matrices and scales in each of the 28 routed layers.
    constexpr size_t per_id = 28ull * F * L * 34 / 32;
    const auto config = dsa::execution_config(limit);
    // Arena rounds every allocation separately, including odd score strides.
    size_t bytes = dsa::aligned_bytes(8ull * limit * sizeof(Row8)) +
                   dsa::aligned_bytes(Device::chunk * sizeof(Query8)) +
                   dsa::aligned_bytes(Device::chunk * limit * sizeof(float)) +
                   dsa::aligned_bytes(Device::chunk * dsa::top * sizeof(int)) +
                   dsa::attention_bytes(Device::chunk, dsa::top, config) +
                   dsa::window_size(Device::chunk, config) +
                   dsa::aligned_bytes(dsa::dosa::scratch(Device::chunk, config));
    return 233 - int((bytes + per_id - 1) / per_id);
  }
  void init(Arena &g, int limit) {
    cfg = dsa::execution_config(limit);
    storage.bind(g.alloc(8ull * limit * sizeof(Row8)), 8ull * limit,
                 dsa::env_flag("UKA_NANO_DSA_SOA"));
    queries = (Query8 *)g.alloc(Device::chunk * sizeof(Query8));
    scores = (float *)g.alloc(Device::chunk * limit * sizeof(float));
    selected =
        (float *)g.alloc(dsa::attention_bytes(Device::chunk, dsa::top, cfg));
    ids = (int *)g.alloc(Device::chunk * dsa::top * sizeof(int));
    if (auto size = dsa::dosa::scratch(Device::chunk, cfg))
      dosa_work = g.alloc(size);
    if (cfg.reuse_attention()) {
      // GVR finishes before gather or FP8 normalization writes selected.
      constexpr size_t hist = Device::chunk * dsa::bins;
      static_assert((hist + 2 * Device::chunk) * sizeof(unsigned) <=
                    Device::chunk * dsa::top * 16 * sizeof(float));
      cand_keys = reinterpret_cast<unsigned *>(selected);
      threshold = cand_keys + hist;
      count = threshold + Device::chunk;
    } else if (cfg.gvr || cfg.stream) {
      cand_keys = (unsigned *)g.alloc(Device::chunk * size_t(gvr::cap_default) *
                                      sizeof(unsigned));
      cand_ids = (int *)g.alloc(Device::chunk * size_t(gvr::cap_default) *
                                sizeof(int));
      threshold = (unsigned *)g.alloc(Device::chunk * sizeof(unsigned));
      count = (unsigned *)g.alloc(Device::chunk * sizeof(unsigned));
      sample = (float *)g.alloc(Device::chunk * size_t(dsa::gvr_sample_max) *
                                sizeof(float));
    }
  }
  static void norm(Vec &x, int width, const Vec &gain, const Vec &bias) {
    for (size_t i = 0; i < x.size(); i += width) {
      float *p = x.data() + i;
      float mean = std::accumulate(p, p + width, 0.f) / width;
      float var = 0;
      for (int j = 0; j < width; j++)
        var += (p[j] - mean) * (p[j] - mean);
      float inv = 1 / std::sqrt(var / width + 1e-6f);
      for (int j = 0; j < width; j++)
        p[j] = (p[j] - mean) * inv * gain[j] + bias[j];
    }
  }
  template <int M>
  Vec attend(Device &dev, const std::string &base, const Vec &x, int layer,
             int pos, int limit, bool prefill = false) {
    auto b = base + "indexer.";
    auto keys = dev.project<M>(b, {"wk"}, x);
    norm(keys, 128, dev.vectors.at(b + "k_norm.weight"),
         dev.vectors.at(b + "k_norm.bias"));
    auto qkv = dev.project<M>(base, {"wq", "wk", "wv"}, x, true);
    Row8 block[M];
    for (int m = 0; m < M; m++) {
      block[m].key.pack(keys.data() + 128 * m);
      for (int j = 0; j < 4; j++)
        block[m].kv[j].pack(qkv.data() + 4096 * M + (j / 2 * M + m) * 256 +
                            j % 2 * 128);
    }
    const size_t offset = size_t(layer) * limit;
    if (storage.keys) {
      Index8 index[M];
      Payload8 payload[M];
      for (int m = 0; m < M; ++m) {
        index[m].key = block[m].key;
        std::copy_n(block[m].kv, 4, payload[m].kv);
      }
      HIP(hipMemcpy(storage.keys + offset + pos, index, sizeof(index),
                    hipMemcpyHostToDevice));
      HIP(hipMemcpy(storage.values + offset + pos, payload, sizeof(payload),
                    hipMemcpyHostToDevice));
      return attend_cache<M>(dev, base, x, pos, limit, prefill, qkv,
                             storage.keys + offset, storage.values + offset);
    }
    auto cache = storage.rows + offset;
    HIP(hipMemcpy(cache + pos, block, sizeof(block), hipMemcpyHostToDevice));
    return attend_cache<M>(dev, base, x, pos, limit, prefill, qkv, cache, cache);
  }

  template <int M, class Key, class KV>
  Vec attend_cache(Device &dev, const std::string &base, const Vec &x, int pos,
                   int limit, bool prefill, const Vec &qkv, Key *cache,
                   KV *values) {
    auto b = base + "indexer.";
    const bool select = dsa::needs_selection(pos, M, dsa::top);
    if (select) {
      Vec z = x;
      norm(z, D, dev.vectors.at(b + "q_input_norm.weight"),
           dev.vectors.at(b + "q_input_norm.bias"));
      auto q = dev.project<M>(b, {"wq_b"}, std::move(z), true);
      auto mix = dev.project<M>(b, {"weights_proj"}, x);
      Query8 batch[M];
      for (int m = 0; m < M; m++)
        for (int h = 0; h < 4; h++) {
          batch[m].heads[h].pack(q.data() + (m * 4 + h) * 128);
          batch[m].mix[h] = mix[m * 4 + h];
        }
      HIP(hipMemcpy(queries, batch, sizeof(batch), hipMemcpyHostToDevice));
      if (cfg.stream) {
        HIP(hipMemsetAsync(count, 0, M * sizeof(unsigned)));
        int sample_count = dsa::batch_samples(pos, M);
        rank_keys_sample<<<dim3((sample_count + 3) / 4, M), 128>>>(
            queries, cache, sample, dsa::gvr_sample_max, pos + 1,
            gvr::sample_default);
        HIP(hipGetLastError());
        gvr_estimate_sample<<<M, 256>>>(sample, dsa::gvr_sample_max, pos + 1,
                                        dsa::top, gvr::sample_default,
                                        threshold);
        HIP(hipGetLastError());
        rank_keys_stream<<<dim3((pos + M + 3) / 4, M), 128>>>(
            queries, cache, cand_keys, cand_ids, count, threshold, limit,
            pos + 1, gvr::cap_default);
        HIP(hipGetLastError());
      } else {
        dsa::dosa::rank(cfg.for_pass(prefill), queries, cache, scores, limit,
                        pos + 1, M, dosa_work);
        HIP(hipGetLastError());
      }
    }
    if (cfg.stream) {
      // The finalizer also covers the short-context case (len <= top), where
      // it fills 0..len-1 without reading the candidate window.
      stream_finalize(queries, cache, scores, cand_keys, cand_ids, count, ids,
                      limit, pos + 1, gvr::cap_default, M);
      HIP(hipGetLastError());
    } else if (select && cfg.use_gvr(pos + 1)) {
      dsa::radix_launcher(cfg.radix)(
          scores, limit, pos + 1, M, ids, cand_keys, threshold, count, nullptr);
      HIP(hipGetLastError());
    } else {
      dsa::choose<<<M, 256>>>(scores, pos + 1, ids, limit);
      HIP(hipGetLastError());
    }
    dev.put(Input(qkv).first(M * 4096));
    if (cfg.fp8_fusion) {
      short_mqa_fp8_launch(dev.input, values, ids, pos + 1, dev.output, M,
                           selected);
    } else {
      gather_kv<<<dim3(std::min(pos + M, dsa::top), M), 512>>>(
          values, ids, selected, pos + 1);
      HIP(hipGetLastError());
      short_mqa_launch(dev.input, selected, pos + 1, dev.output, dsa::top * 512,
                       M);
    }
    HIP(hipGetLastError());
    return dev.gemv<M>(base + "wo", dev.get(M * 4096));
  }
};
