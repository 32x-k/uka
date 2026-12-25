#pragma once
#include "device.hpp"
#include "dsa_exec.hpp"
#include "dsa_stream.hpp"
#include "short_mqa.hpp"

namespace gvr = nano::dsa::gvr;

// FP8-fused MQA. The old path expands the selected 2048 rows into a 4 MiB
// float buffer (gather_kv) and then reads it back. These kernels read the
// packed Row8 and its per-128 scale directly. Every e4()*scale product is
// exact in float and the accumulation order is the same as the float path, so
// the output is bit-identical; `UKA_NANO_DSA_FP8=0` keeps the gather path.
__device__ __forceinline__ float row8_kv(const Row8 &r, int c) {
  const Block8 &b = r.kv[c >> 7];
  return e4(b.codes[c & 127]) * b.scale;
}

__global__ void short_mqa_fp8(const float *q, const Row8 *rows, const int *ids,
                              int count, float *out) {
  int m = blockIdx.y;
  q += m * 4096;
  out += m * 4096;
  const int *sel = ids + m * dsa::top;
  count = min(count + m, dsa::top);
  __shared__ float scores[dsa::top];
  int t = threadIdx.x, base = blockIdx.x * 256;
  for (int j = t / 32; j < count; j += 8) {
    const Row8 &r = rows[sel[j]];
    float a = 0;
    for (int k = t % 32; k < 256; k += 32)
      a += q[base + k] * row8_kv(r, k);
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
    a += scores[j] * row8_kv(rows[sel[j]], 256 + t);
  out[base + t] = a;
}

__global__ void short_mqa_fp8_split(const float *q, const Row8 *rows,
                                    const int *ids, int count, float *peaks,
                                    float *masses, float *partial, int splits) {
  int h = blockIdx.x, m = blockIdx.y, s = blockIdx.z;
  int t = threadIdx.x, w = t / 32, lane = t % 32;
  q += m * 4096 + h * 256;
  const int *sel = ids + m * dsa::top;
  int n = min(count + m, dsa::top);
  int lo = int((long long)n * s / splits);
  int hi = int((long long)n * (s + 1) / splits);
  int len = hi - lo;
  __shared__ float scores[dsa::top];
  __shared__ float reduced[8];
  __shared__ float peak;
  for (int j = w; j < len; j += 8) {
    const Row8 &r = rows[sel[lo + j]];
    float a = 0;
    for (int k = lane; k < 256; k += 32)
      a += q[k] * row8_kv(r, k);
    a = sum32(a);
    if (!lane)
      scores[j] = a / 16;
  }
  __syncthreads();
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
  float acc = 0;
  for (int i = 0; i < len; i++)
    acc += scores[i] * row8_kv(rows[sel[lo + i]], 256 + t);
  partial[size_t(base) * 256 + t] = acc;
}

inline void short_mqa_fp8_launch(const float *q, const Row8 *rows,
                                 const int *ids, int count, float *out,
                                 int tokens = 1) {
  int splits = short_mqa_splits(std::min(count + tokens - 1, dsa::top));
  if (short_mqa_parallel_enabled() && splits > 1) {
    static ShortMqaWorkspace cached[8];
    int device = 0;
    HIP(hipGetDevice(&device));
    auto &workspace = cached[device & 7];
    workspace.reserve(tokens, splits);
    short_mqa_fp8_split<<<dim3(dsa::heads, tokens, splits), 256, 0, 0>>>(
        q, rows, ids, count, workspace.peaks, workspace.masses,
        workspace.partial, splits);
    HIP(hipGetLastError());
    short_mqa_merge<<<dim3(dsa::heads, tokens), 256, 0, 0>>>(
        workspace.peaks, workspace.masses, workspace.partial, splits, out);
    HIP(hipGetLastError());
    return;
  }
  short_mqa_fp8<<<dim3(dsa::heads, tokens), 256, 0, 0>>>(q, rows, ids, count,
                                                         out);
  HIP(hipGetLastError());
}

// Materialize only selected rows in causal order for the scalar MQA reduction.
__global__ void gather_kv(const Row8 *rows, const int *ids, float *dst, int n) {
  int m = blockIdx.y, i = blockIdx.x, t = threadIdx.x;
  if (i >= n + m)
    return;
  int offset = m * dsa::top + i;
  auto &b = rows[ids[offset]].kv[t / 128];
  dst[offset * 512 + t] = e4(b.codes[t % 128]) * b.scale;
}

struct LongCache {
  Row8 *rows;
  Query8 *queries;
  float *scores, *selected;
  int *ids;
  // GVR / streaming workspace. Both opt-in paths share the window because
  // they are never active at the same time.
  unsigned *cand_keys, *threshold, *count;
  int *cand_ids;
  float *sample;
  dsa::Config cfg;
  static int slots(int limit) {
    if (limit <= dsa::top)
      return 233;
    // Reserve the full cache and batch workspace. Each displaced expert ID
    // frees two MXFP4 matrices and scales in each of the 28 routed layers.
    constexpr size_t per_id = 28ull * F * L * 34 / 32;
    // The window is opt-in so the default path keeps its original budget.
    size_t window = 0;
    if (dsa::window_requested())
      window = Device::chunk *
               (size_t(gvr::cap_default) * (sizeof(unsigned) + sizeof(int)) +
                size_t(dsa::gvr_sample_max) * sizeof(float) +
                2 * sizeof(unsigned));
    size_t sel = dsa::fusion_requested()
                     ? 0
                     : Device::chunk * dsa::top * 512ull * 4;
    size_t bytes = 8ull * limit * sizeof(Row8) +
                   Device::chunk * (limit * 4ull + sel) + window;
    return 233 - int((bytes + per_id - 1) / per_id);
  }
  void init(Arena &g, int limit) {
    int device = 0;
    hipDeviceProp_t props{};
    if (hipGetDevice(&device) == hipSuccess &&
        hipGetDeviceProperties(&props, device) == hipSuccess)
      cfg = dsa::select(limit, dsa::arch_from_name(props.gcnArchName));
    else
      cfg = dsa::select(limit, 0);
    rows = (Row8 *)g.alloc(8ull * limit * sizeof(Row8));
    queries = (Query8 *)g.alloc(Device::chunk * sizeof(Query8));
    scores = (float *)g.alloc(Device::chunk * limit * sizeof(float));
    if (!cfg.fp8_fusion)
      selected = (float *)g.alloc(Device::chunk * dsa::top * 512 * sizeof(float));
    ids = (int *)g.alloc(Device::chunk * dsa::top * sizeof(int));
    if (cfg.gvr || cfg.stream) {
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
             int pos, int limit) {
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
    auto cache = rows + size_t(layer) * limit;
    HIP(hipMemcpy(cache + pos, block, sizeof(block), hipMemcpyHostToDevice));
    if (pos + M > dsa::top) {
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
        int sample_count = std::min(pos + 1, dsa::gvr_sample_max);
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
        rank_keys<<<dim3((pos + M + 3) / 4, M), 128>>>(
            queries, cache, scores, limit, pos + 1);
        HIP(hipGetLastError());
      }
    }
    if (cfg.stream) {
      // The finalizer also covers the short-context case (len <= top), where
      // it fills 0..len-1 without reading the candidate window.
      stream_finalize<<<M, 256>>>(queries, cache, scores, cand_keys, cand_ids,
                                  count, ids, limit, pos + 1,
                                  gvr::cap_default, cfg.approximate);
      HIP(hipGetLastError());
    } else if (cfg.gvr) {
      HIP(hipMemsetAsync(count, 0, M * sizeof(unsigned)));
      dsa::gvr_estimate<<<M, 256>>>(scores, limit, pos + 1, dsa::top, threshold,
                               gvr::sample_default);
      HIP(hipGetLastError());
      int blocks = std::min(64, (pos + 255) / 256);
      dsa::gvr_gather<<<dim3(blocks, M), 256>>>(scores, limit, pos + 1, threshold,
                                           cand_keys, cand_ids, count,
                                           gvr::cap_default);
      HIP(hipGetLastError());
      dsa::gvr_finalize<<<M, 256>>>(scores, limit, pos + 1, cand_keys, cand_ids,
                               count, ids, gvr::cap_default);
      HIP(hipGetLastError());
    } else {
      dsa::choose<<<M, 256>>>(scores, pos + 1, ids, limit);
      HIP(hipGetLastError());
    }
    dev.put(Input(qkv).first(M * 4096));
    if (cfg.fp8_fusion) {
      short_mqa_fp8_launch(dev.input, cache, ids, pos + 1, dev.output, M);
    } else {
      gather_kv<<<dim3(std::min(pos + M, dsa::top), M), 512>>>(
          cache, ids, selected, pos + 1);
      HIP(hipGetLastError());
      short_mqa_launch(dev.input, selected, pos + 1, dev.output,
                       dsa::top * 512, M);
    }
    HIP(hipGetLastError());
    return dev.gemv<M>(base + "wo", dev.get(M * 4096));
  }
};
