#pragma once
#include "device.hpp"
#include "dsa_gpu.hpp"
#include "short_mqa.hpp"

// One power-of-two scale per 128 E4M3 elements, as in quantize(k,128).
struct Block8 {
  byte codes[128];
  float scale;
  void pack(const float *p) {
    float peak = 0;
    for (int i = 0; i < 128; i++)
      peak = std::max(peak, std::abs(p[i]));
    scale = peak ? std::exp2(std::ceil(std::log2(peak / 448.f))) : 1;
    for (int i = 0; i < 128; i++)
      codes[i] = encode8(p[i] / scale);
  }
};
struct Row8 {
  Block8 key, kv[4];
};
struct Query8 {
  Block8 heads[4];
  float mix[4];
};

__global__ void rank_keys(const Query8 *queries, const Row8 *cache,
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
  static int slots(int limit) {
    if (limit <= dsa::top)
      return 233;
    // Reserve the full cache and batch workspace. Each displaced expert ID
    // frees two MXFP4 matrices and scales in each of the 28 routed layers.
    constexpr size_t per_id = 28ull * F * L * 34 / 32;
    size_t bytes = 8ull * limit * sizeof(Row8) +
                   Device::chunk * (limit * 4ull + dsa::top * 512ull * 4);
    return 233 - int((bytes + per_id - 1) / per_id);
  }
  void init(Arena &g, int limit) {
    rows = (Row8 *)g.alloc(8ull * limit * sizeof(Row8));
    queries = (Query8 *)g.alloc(Device::chunk * sizeof(Query8));
    scores = (float *)g.alloc(Device::chunk * limit * sizeof(float));
    selected = (float *)g.alloc(Device::chunk * dsa::top * 512 * sizeof(float));
    ids = (int *)g.alloc(Device::chunk * dsa::top * sizeof(int));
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
      rank_keys<<<dim3((pos + M + 3) / 4, M), 128>>>(queries, cache, scores,
                                                     limit, pos + 1);
      HIP(hipGetLastError());
    }
    dsa::choose<<<M, 256>>>(scores, pos + 1, ids, limit);
    HIP(hipGetLastError());
    gather_kv<<<dim3(std::min(pos + M, dsa::top), M), 512>>>(cache, ids,
                                                             selected, pos + 1);
    HIP(hipGetLastError());
    dev.put(Input(qkv).first(M * 4096));
    short_mqa<<<dim3(16, M), 256>>>(dev.input, selected, pos + 1, dev.output,
                                    dsa::top * 512);
    HIP(hipGetLastError());
    return dev.gemv<M>(base + "wo", dev.get(M * 4096));
  }
};
