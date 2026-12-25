#pragma once
#include "device.hpp"
#include "dsa_dosa_gpu.hpp"

namespace nano::dsa {
// Position-contiguous shards: all prefix ids precede every suffix id.
// A local discard has at least K better (score, -position) pairs on that
// shard alone. Concatenating the shortlists preserves the original tie order.
struct Candidate {
  float score;
  int position;
};
static_assert(sizeof(Candidate) * top == 16384);

__global__ void shard_rank(const Query8 *queries, const Index8 *keys,
                           float *scores, int stride, int n, int offset) {
  int m = blockIdx.y, j = blockIdx.x * 4 + threadIdx.x / 32;
  if (j >= min(stride, n + m - offset))
    return;
  float score = dosa::exact(queries[m], keys[j].key);
  if (!(threadIdx.x % 32))
    scores[m * stride + j] = score;
}

__global__ void shortlist(const float *scores, int stride, int n, int offset,
                          Candidate *out, unsigned *floor) {
  int m = blockIdx.x;
  int len = max(0, min(stride, n + m - offset));
  scores += m * stride;
  out += m * top;
  __shared__ int ids[top];
  radix_row<top>(scores, len, ids);
  __syncthreads();
  unsigned low = ~0u;
  for (int i = threadIdx.x; i < min(len, top); i += 256) {
    int j = ids[i];
    out[i] = {scores[j], offset + j};
    low = min(low, key(scores[j]));
  }
  if (floor) {
    __shared__ unsigned bound;
    if (!threadIdx.x)
      bound = ~0u;
    __syncthreads();
    atomicMin(&bound, low);
    __syncthreads();
    if (!threadIdx.x)
      floor[m] = bound;
  }
}

// The prefix's Kth score certifies K earlier positions at or above it.
// The suffix can drop equality too. Compact stably to preserve position ties.
__global__ void filter_suffix(const Candidate *input, Candidate *out,
                              const unsigned *floor, int n, int *counts) {
  int m = blockIdx.x;
  if (threadIdx.x)
    return;
  int count = 0;
  for (int j = 0; j < min(top, n + m); ++j) {
    auto item = input[m * top + j];
    if (key(item.score) > floor[m])
      out[m * top + count++] = item;
  }
  counts[m] = count;
}

__global__ void merge_shortlists(const Candidate *left, const Candidate *right,
                                 int n, const int *counts, int *result) {
  int m = blockIdx.x;
  int len = counts ? counts[m] : max(0, min(top, n + m));
  left += m * top;
  right += m * top;
  __shared__ float scores[2 * top];
  __shared__ int ids[top];
  for (int i = threadIdx.x; i < top; i += 256) {
    scores[i] = left[i].score;
    if (i < len)
      scores[top + i] = right[i].score;
  }
  __syncthreads();
  radix_row<top>(scores, top + len, ids);
  __syncthreads();
  for (int i = threadIdx.x; i < top; i += 256) {
    int j = ids[i];
    result[m * top + i] = (j < top ? left[j] : right[j - top]).position;
  }
}

struct Shards {
  int primary, peer, cut = 0, suffix;
  Index8 *remote;
  Query8 *queries;
  float *scores;
  Candidate *packet, *filtered;
  unsigned *bound;
  int *counts;
  bool quorum;

  // HIP submits peer copies on the source stream. The native shim selects
  // the destination queue for a null stream. Fence both before consuming.
  static void transfer(void *dst, int to, const void *src, int from, size_t bytes) {
    HIP(hipSetDevice(from));
    HIP(hipStreamSynchronize(nullptr));
    HIP(hipMemcpyPeerAsync(dst, to, src, from, bytes, nullptr));
    HIP(hipStreamSynchronize(nullptr));
    HIP(hipSetDevice(to));
    HIP(hipStreamSynchronize(nullptr));
  }

  void init(Arena &g, int owner, int split, int limit, int rows, int layers,
            bool threshold) {
    require(split >= top + rows && split < limit && rows <= Device::chunk);
    primary = owner;
    peer = g.id;
    cut = split;
    suffix = limit - split;
    quorum = threshold;
    g.select();
    remote = (Index8 *)g.alloc(size_t(layers) * suffix * sizeof(Index8));
    queries = (Query8 *)g.alloc(rows * sizeof(Query8));
    scores = (float *)g.alloc(size_t(rows) * suffix * sizeof(float));
    packet = (Candidate *)g.alloc(rows * top * sizeof(Candidate));
    HIP(hipMemset(packet, 0, rows * top * sizeof(Candidate)));
    if (quorum) {
      filtered = (Candidate *)g.alloc(rows * top * sizeof(Candidate));
      bound = (unsigned *)g.alloc(rows * sizeof(unsigned));
      counts = (int *)g.alloc(rows * sizeof(int));
    }
    HIP(hipSetDevice(primary));
  }

  // Only freshly packed suffix keys cross the link. Scratch can be reused by
  // attention once the destination queue has consumed it.
  void append(int layer, int start, const Index8 *packed, int rows) {
    transfer(remote + size_t(layer) * suffix + start, peer, packed, primary,
             rows * sizeof(Index8));
    HIP(hipSetDevice(primary));
  }

  size_t select(int layer, const Query8 *q, const Index8 *keys, int n, int rows,
                float *local, int *ids, float *scratch) {
    // Even the fused attention allocation holds 16 floats/key/query.
    static_assert(2 * sizeof(Candidate) * top + 8 <= 16 * sizeof(float) * top);
    auto left = reinterpret_cast<Candidate *>(scratch);
    auto right = left + rows * top;
    auto floor = reinterpret_cast<unsigned *>(right + rows * top);
    auto lengths = reinterpret_cast<int *>(floor + rows);
    int remote_n = n - cut;
    require(remote_n + rows > 1 && remote_n + rows - 1 <= suffix);
    transfer(queries, peer, q, primary, rows * sizeof(Query8));
    shard_rank<<<dim3((remote_n + rows + 2) / 4, rows), 128>>>(
        queries, remote + size_t(layer) * suffix, scores, suffix, n, cut);
    shortlist<<<rows, 256>>>(scores, suffix, n, cut, packet, nullptr);
    HIP(hipGetLastError());
    HIP(hipSetDevice(primary));
    shard_rank<<<dim3((cut + 3) / 4, rows), 128>>>(q, keys, local, cut, n, 0);
    shortlist<<<rows, 256>>>(local, cut, n, 0, left, quorum ? floor : nullptr);
    HIP(hipGetLastError());
    int host[Device::chunk];
    size_t bytes = 0;
    if (quorum) {
      transfer(bound, peer, floor, primary, rows * sizeof(unsigned));
      filter_suffix<<<rows, 32>>>(packet, filtered, bound, remote_n, counts);
      HIP(hipGetLastError());
      HIP(hipMemcpy(host, counts, rows * sizeof(int), hipMemcpyDeviceToHost));
      HIP(hipSetDevice(primary));
      HIP(hipMemcpy(lengths, host, rows * sizeof(int), hipMemcpyHostToDevice));
      for (int m = 0; m < rows; ++m) {
        require(host[m] >= 0 && host[m] <= top);
        if (host[m]) {
          size_t size = host[m] * sizeof(Candidate);
          transfer(right + m * top, primary, filtered + m * top, peer, size);
          bytes += size;
        }
      }
    } else {
      bytes = rows * top * sizeof(Candidate);
      transfer(right, primary, packet, peer, bytes);
    }
    merge_shortlists<<<rows, 256>>>(left, right, remote_n,
                                    quorum ? lengths : nullptr, ids);
    HIP(hipGetLastError());
    return bytes;
  }
};
} // namespace nano::dsa
