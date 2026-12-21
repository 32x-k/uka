#pragma once
#include "checkpoint.hpp"
#include "head_screen.hpp"
#include "kernels.hpp"
#include <iostream>

// Round to E4M3 with saturation, including subnormals and ties to even.
__host__ __device__ inline byte encode8(float x) {
  float a = fminf(448.f, fabsf(x));
  unsigned b = __builtin_bit_cast(unsigned, a);
  unsigned code = a < 0.015625f ? unsigned(nearbyintf(a * 512.f))
                                : ((b + 0x7ffff + ((b >> 20) & 1)) >> 20) - 960;
  return byte(code | (x < 0 ? 128 : 0));
}
__global__ void pack8(const BF *w, const float *scales, byte *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = encode8(expand(w[i]) / scales[i / 32]);
}
template <bool mx, int M = 1, bool batch = false>
__global__ void matvec(const byte *w, const float *scales, const float *input,
                       float *output, int cols) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if constexpr (batch) {
    input += blockIdx.y * M * cols;
    output += blockIdx.y * M * gridDim.x * (blockDim.x / 32);
  }
  float a[M] = {};
#pragma unroll 8
  for (int j = lane; j < cols; j += 32) {
    int i = row * cols + j;
    float v = mx ? e4(w[i]) * scales[i / 32]
                 : expand(reinterpret_cast<const BF *>(w)[i]);
#pragma unroll
    for (int m = 0; m < M; m++)
      a[m] += v * input[m * cols + j];
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = sum32(a[m]);
    if (!lane)
      output[m * gridDim.x * (blockDim.x / 32) + row] = v;
  }
}
// Decode issues several projections over the same activation. Each one is a
// small grid on its own, so the tail of one leaves the SMs idle before the
// next starts. Packing them into a single grid keeps the lane-to-K order and
// the output offsets of the separate launches while filling those tails.
struct Segment {
  const byte *w;
  const float *scales;
  int blocks, rows, offset;
  // Activation this segment reads. Decode packs independent projections into
  // one grid, so each segment may point at its own staging region and carry
  // its own input width.
  const float *input;
  int cols;
};
template <bool mx, int M = 1>
__global__ void matvec_segments(const Segment *segments, float *output) {
  int block = blockIdx.x, segment = 0;
  while (block >= segments[segment].blocks)
    block -= segments[segment++].blocks;
  int row = block * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  const byte *w = segments[segment].w;
  const float *src = segments[segment].input;
  float *out = output + segments[segment].offset;
  int rows = segments[segment].rows, cols = segments[segment].cols;
  float a[M] = {};
#pragma unroll 8
  for (int j = lane; j < cols; j += 32) {
    int i = row * cols + j;
    float v = mx ? e4(w[i]) * segments[segment].scales[i / 32]
                 : expand(reinterpret_cast<const BF *>(w)[i]);
#pragma unroll
    for (int m = 0; m < M; m++)
      a[m] += v * src[m * cols + j];
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = sum32(a[m]);
    if (!lane)
      out[m * rows + row] = v;
  }
}
// Keep the scalar lane-to-K assignment for projections that affect
// routing. One wave accumulates four output channels for eight tokens.
template <bool mx>
__global__ void bulk_projection(const byte *w, const float *scales,
                                const float *x, float *y, int cols) {
  int row = blockIdx.x * 32 + threadIdx.x / 32 * 4;
  int lane = threadIdx.x % 32;
  int pos = blockIdx.y * 8;
  float acc[4][8]{};
#pragma unroll 2
  for (int j = lane; j < cols; j += 32) {
    float a[8];
#pragma unroll
    for (int m = 0; m < 8; ++m)
      a[m] = x[(pos + m) * cols + j];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int k = (row + r) * cols + j;
      float v = mx ? e4(w[k]) * scales[k / 32]
                   : expand(reinterpret_cast<const BF *>(w)[k]);
#pragma unroll
      for (int m = 0; m < 8; ++m)
        acc[r][m] += v * a[m];
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      float v = sum32(acc[r][m]);
      if (!lane)
        y[(pos + m) * gridDim.x * 32 + row + r] = v;
    }
}
// Eight gfx12 waves share a 16-token by 16-channel tile. MX activations
// are already E4M3 times a power of two. For unquantized input include
// two residual products to retain FP32 activation precision.
template <bool mx>
__global__ void prefill_wmma(const byte *w, const float *scales, const float *x,
                             float *y, int cols) {
#if defined(__gfx1201__)
  using Frag = short __attribute__((ext_vector_type(8)));
  using Acc = float __attribute__((ext_vector_type(8)));
  int lane = threadIdx.x % 16, half_k = (threadIdx.x / 16 % 2) * 8;
  int row = blockIdx.x * 16 + lane;
  int wave = threadIdx.x / 32;
  x += blockIdx.y * 16 * cols;
  y += blockIdx.y * 16 * gridDim.x * 16;
  Acc c{};
#pragma unroll 1
  for (int k = wave * 16; k < cols; k += 8 * 16) {
    int j = row * cols + k + half_k;
    Frag a, b, residual, low;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = x[lane * cols + k + half_k + i];
      BF hi = bf(v);
      a[i] = hi;
      if constexpr (!mx) {
        float r = v - expand(hi);
        BF mid = bf(r);
        residual[i] = mid;
        low[i] = bf(r - expand(mid));
      }
      if constexpr (mx)
        b[i] = bf(e4(w[j + i]) * scales[j / 32]);
      else
        b[i] = reinterpret_cast<const BF *>(w)[j + i];
    }
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    if constexpr (!mx) {
      c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(residual, b, c);
      c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(low, b, c);
    }
  }
  // Reduce in wave order. Each thread stores one output, with no atomics.
  __shared__ float partial[8][256];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    partial[wave][(half_k + i) * 16 + lane] = c[i];
  __syncthreads();
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    sum += partial[i][threadIdx.x];
  y[(threadIdx.x / 16) * gridDim.x * 16 + row] = sum;
#else
  (void)w;
  (void)scales;
  (void)x;
  (void)y;
  (void)cols;
  __builtin_trap();
#endif
}
// Share each decoded MX weight fragment across 32 positions and each
// activation fragment across 32 channels. Preserve the eight-way K split
// and ordered FP32 reduction of prefill_wmma.
__global__ void bulk_mx(const byte *w, const float *scales, const float *x,
                        float *y, int cols) {
#if defined(__gfx1201__)
  using Frag = short __attribute__((ext_vector_type(8)));
  using Acc = float __attribute__((ext_vector_type(8)));
  int lane = threadIdx.x % 16, half = (threadIdx.x / 16 % 2) * 8;
  int wave = threadIdx.x / 32;
  int row = blockIdx.x * 32, pos = blockIdx.y * 32;
  Acc c[2][2]{};
#pragma unroll 1
  for (int k = wave * 16 + half; k < cols; k += 128) {
    Frag a[2], b[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      int j = (row + t * 16 + lane) * cols + k;
      float scale = scales[j / 32];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[t][i] = bf(x[(pos + t * 16 + lane) * cols + k + i]);
        b[t][i] = bf(e4(w[j + i]) * scale);
      }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int n = 0; n < 2; ++n)
        c[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[m], b[n],
                                                                    c[m][n]);
  }
  __shared__ float partial[8][512];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    if (m)
      __syncthreads();
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        partial[wave][(half + i) * 32 + n * 16 + lane] = c[m][n][i];
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      int j = threadIdx.x + z * 256;
      float sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sum += partial[i][j];
      y[(pos + m * 16 + j / 32) * gridDim.x * 32 + row + j % 32] = sum;
    }
  }
#else
  (void)w;
  (void)scales;
  (void)x;
  (void)y;
  (void)cols;
  __builtin_trap();
#endif
}
inline void finite(Input x) {
  for (float a : x)
    if (!std::isfinite(a))
      throw std::runtime_error("nonfinite activation");
}
inline void quantize(Vec &x, int group = 32) {
  static const auto lut = [] {
    std::array<float, 256> table;
    for (int i = 0; i < 256; i++)
      table[i] = fp8(i);
    return table;
  }();
  require(x.size() % group == 0);
  for (size_t i = 0; i < x.size(); i += group) {
    float peak = 0;
    for (int j = 0; j < group; j++)
      peak = std::max(peak, std::abs(x[i + j]));
    if (!peak)
      continue;
    float z = std::exp2(std::ceil(std::log2(peak / 448.f)));
    for (int j = 0; j < group; j++)
      x[i + j] = lut[encode8(x[i + j] / z)] * z;
  }
}
struct Arena {
  int id = -1, primary = -1;
  std::vector<byte *> buffers;
  size_t remaining = 0, total = 0, peak = 0;
  byte *cursor = nullptr;
  void select() const { HIP(hipSetDevice(id)); }
  size_t sample() {
    select();
    size_t free, cap;
    HIP(hipMemGetInfo(&free, &cap));
    peak = std::max(peak, cap - free);
    return free;
  }
  byte *alloc(size_t n) {
    n = (n + 255) & ~size_t(255);
    if (n > remaining) {
      remaining = std::max(n, size_t(128) << 20);
      require(sample() > remaining + (512ull << 20));
      if (id == primary)
        require(peak + remaining <= 31 * GiB);
      HIP(hipMalloc(&cursor, remaining));
      buffers.push_back(cursor);
      total += remaining;
    }
    auto p = cursor;
    cursor += n;
    remaining -= n;
    return p;
  }
  ~Arena() {
    if (id >= 0) {
      select();
      for (auto p : buffers)
        HIP(hipFree(p));
    }
  }
};
struct Matrix {
  byte *ptr;
  int rows, cols;
  const float *scales = nullptr;
  // scale_mode 1: expert exponents packed two bits per group.
  // scale_mode 2: striped FP8 weight, scale_mode 3: the same weight in the
  // row-major layout the WMMA prefills read.
  int scale_mode = 0;
};
struct Device {
  static constexpr int chunk = 16;
  static constexpr int large = 512;
  bool use_wmma = false;
  bool pinned_decode = false;
  std::map<std::string, std::vector<ExpertBatch::Entry>> expert_addresses;
  static constexpr int input_capacity = chunk * 4 * D;
  const int input_size, output_size;
  Arena gpu[2];
  std::map<std::string, Matrix> matrices;
  std::map<std::string, Vec> vectors;
  float *input, *output;
  float *upload, *download;
  void put(Input x) {
    require(x.size() <= size_t(input_size));
    finite(x);
    std::copy(x.begin(), x.end(), upload);
    HIP(hipMemcpyAsync(input, upload, x.size_bytes(), hipMemcpyHostToDevice,
                       0));
  }
  Vec get(int n) {
    require(n <= output_size);
    HIP(hipMemcpyAsync(download, output, n * sizeof(float),
                       hipMemcpyDeviceToHost, 0));
    HIP(hipStreamSynchronize(0));
    Vec y(download, download + n);
    finite(y);
    return y;
  }
  // Matrices with the same input share a single host round trip.
  template <int M = 1>
  Vec project(const std::string &base,
              std::initializer_list<const char *> names, Vec x,
              bool mx = false) {
    if (mx) {
      finite(x);
      quantize(x);
    }
    put(x);
    return get(project_device<M>(base, names, x.size(), mx));
  }
  // Fuse two independent BF16 projections that read different activations
  // into one grid and one host round trip. Used for the GDP scan input and the
  // shortcut router, which both depend only on the layer input.
  template <int M>
  Vec project_pair(const std::string &baseA,
                   std::initializer_list<const char *> namesA, const Vec &xA,
                   const std::string &baseB,
                   std::initializer_list<const char *> namesB, const Vec &xB,
                   int &split) {
    int nA = int(xA.size()), nB = int(xB.size());
    int colsA = nA / M, colsB = nB / M;
    require(colsA * M == nA && colsB * M == nB);
    require(nA + nB <= input_size &&
            int(namesA.size()) + int(namesB.size()) <= 8);
    finite(xA);
    finite(xB);
    std::copy(xA.begin(), xA.end(), upload);
    std::copy(xB.begin(), xB.end(), upload + nA);
    HIP(hipMemcpyAsync(input, upload, (nA + nB) * sizeof(float),
                       hipMemcpyHostToDevice, 0));
    Segment segments[8];
    int tail = 0, rows = 0;
    auto add = [&](const std::string &base,
                   std::initializer_list<const char *> names,
                   const float *src, int cols) {
      for (auto suffix : names) {
        auto &w = matrices.at(base + suffix + ".weight");
        require(w.cols == cols && !w.scales && w.rows % 8 == 0);
        segments[tail++] = {w.ptr, nullptr, w.rows / 8, w.rows, rows, src,
                            cols};
        rows += M * w.rows;
      }
    };
    add(baseA, namesA, input, colsA);
    split = rows;
    add(baseB, namesB, input + nA, colsB);
    require(rows <= output_size);
    auto &staging = segment_staging[segment_next++ % 8];
    std::copy_n(segments, tail, staging);
    HIP(hipMemcpyAsync(segment_device, staging, tail * sizeof(Segment),
                       hipMemcpyHostToDevice, 0));
    matvec_segments<false, M>
        <<<rows / 8 / M, 256>>>(segment_device, output);
    HIP(hipGetLastError());
    return get(rows);
  }
  // Take the layout from the stored matrix so callers do not repeat it.
  template <int M>
  int project_device(const std::string &base,
                     std::initializer_list<const char *> names, size_t count) {
    auto &first = matrices.at(base + *names.begin() + ".weight");
    return project_device<M>(base, names, count,
                             bool(first.scales) || first.scale_mode == 2);
  }
  template <int M>
  int project_device(const std::string &base,
                     std::initializer_list<const char *> names, size_t count,
                     bool mx) {
    int offset = 0;
    if constexpr (M == 1) {
      // Decode: several projections read the same activation, so pack the
      // ones that share a layout into a single grid.
      Segment segments[8];
      int tail = 0, rows = 0, cols = 0;
      bool uniform = true;
      for (auto suffix : names) {
        auto &w = matrices.at(base + suffix + ".weight");
        if (w.rows % 8 || w.rows == 4 || w.cols != int(count) ||
            bool(w.scales) != mx || w.scale_mode >= 2 ||
            (tail && w.cols != cols) || tail == 8) {
          uniform = false;
          break;
        }
        cols = w.cols;
        segments[tail++] = {w.ptr, w.scales, w.rows / 8, w.rows, rows, input,
                            cols};
        rows += w.rows;
      }
      if (uniform && tail > 1 && rows <= output_size) {
        // Rotate the staging slots so a queued copy never reads host memory
        // that the next projection has already overwritten.
        auto &staging = segment_staging[segment_next++ % 8];
        std::copy_n(segments, tail, staging);
        HIP(hipMemcpyAsync(segment_device, staging, tail * sizeof(Segment),
                           hipMemcpyHostToDevice, 0));
        if (mx)
          matvec_segments<true><<<rows / 8, 256>>>(segment_device, output);
        else
          matvec_segments<false><<<rows / 8, 256>>>(segment_device, output);
        HIP(hipGetLastError());
        return rows;
      }
    }
    for (auto suffix : names) {
      auto &w = matrices.at(base + suffix + ".weight");
      require(M * w.cols == int(count) &&
              (bool(w.scales) || w.scale_mode == 2) == mx &&
              (w.rows % 8 == 0 || w.rows == 4) &&
              offset + M * w.rows <= output_size);
      if (w.scale_mode >= 2) {
        size_t n = size_t(w.rows) * w.cols;
        if constexpr (M <= 8) {
          if (w.scale_mode == 3) {
            stripe_tile<<<n / 512, 128>>>(w.ptr, false);
            HIP(hipGetLastError());
            w.scale_mode = 2;
          }
          matvec_striped<M><<<(w.rows + 3) / 4, 128>>>(
              w.ptr, w.scales, input, output + offset, w.rows, w.cols);
          HIP(hipGetLastError());
          offset += M * w.rows;
          continue;
        }
        // Prefill keeps reading the row-major bytes, so flip the layout once
        // instead of carrying a second copy.
        if (w.scale_mode == 2) {
          stripe_tile<<<n / 512, 128>>>(w.ptr, true);
          HIP(hipGetLastError());
          w.scale_mode = 3;
        }
      }
      // Only full Plain prefill blocks reach this path on the primary GPU.
      if constexpr (M % 16 == 0) {
        // Keep the scalar reduction order for router logits, the indexer
        // key and the projections that feed the recurrent state.
        bool latent = w.rows == L || w.cols == L;
        if (use_wmma && (mx || latent) && w.rows % 16 == 0 &&
            w.cols % 32 == 0) {
          if (mx && M == large && w.rows % 32 == 0)
            bulk_mx<<<dim3(w.rows / 32, M / 32), 256>>>(
                w.ptr, w.scales, input, output + offset, w.cols);
          else if (mx)
            prefill_wmma<true><<<dim3(w.rows / 16, M / 16), 256>>>(
                w.ptr, w.scales, input, output + offset, w.cols);
          else
            prefill_wmma<false><<<dim3(w.rows / 16, M / 16), 256>>>(
                w.ptr, nullptr, input, output + offset, w.cols);
          HIP(hipGetLastError());
          offset += M * w.rows;
          continue;
        }
      }
      if constexpr (M == large) {
        if (w.rows % 32 == 0) {
          dim3 grid(w.rows / 32, M / 8);
          if (mx)
            bulk_projection<true><<<grid, 256>>>(w.ptr, w.scales, input,
                                                 output + offset, w.cols);
          else
            bulk_projection<false>
                <<<grid, 256>>>(w.ptr, nullptr, input, output + offset, w.cols);
          HIP(hipGetLastError());
          offset += M * w.rows;
          continue;
        }
      }
      // Eight output channels per block, up to eight tokens per
      // decoded weight. Keep the scalar lane order along K.
      constexpr int tile = M > 8 ? 8 : M;
      static_assert(M % tile == 0);
      {
        auto in = input;
        auto out = output + offset;
        dim3 grid((w.rows + 7) / 8, M / tile);
        if (mx)
          matvec<true, tile, (M > tile)><<<grid, w.rows == 4 ? 128 : 256>>>(
              w.ptr, w.scales, in, out, w.cols);
        else
          matvec<false, tile, (M > tile)><<<grid, w.rows == 4 ? 128 : 256>>>(
              w.ptr, nullptr, in, out, w.cols);
        HIP(hipGetLastError());
      }
      offset += M * w.rows;
    }
    return offset;
  }
  Segment *segment_device = nullptr;
  Segment *segment_staging[8]{};
  unsigned segment_next = 0;
  BF *latent[2], *mid[2], *result[2];
  float *pre[2];
  const int hot;
  // Per-layer expert residency. An empty map keeps the ID-order split that
  // `hot` describes; a filled one carries the measured Hot Expert sets.
  std::map<std::string, std::array<bool, E>> expert_hot;
  std::map<std::string, std::array<uint64_t, E>> expert_hits;
  bool record_hits = false;
  bool on_primary(const std::string &base, int id) const {
    auto it = expert_hot.find(base);
    return it == expert_hot.end() ? id < hot : it->second[id];
  }
  hipStream_t streams[2];
  BF *host[2];
  static constexpr int slot_size = (A + 1) * L;
  struct Ticket {
    std::array<Choice, A> choices;
    bool used[2]{};
  };
  ~Device() {
    HIP(hipHostFree(upload));
    HIP(hipHostFree(download));
    for (auto &staging : segment_staging)
      if (staging)
        HIP(hipHostFree(staging));
    for (int d : {1, 0}) {
      gpu[d].select();
      HIP(hipStreamDestroy(streams[d]));
      HIP(hipHostFree(host[d]));
    }
  }
  Device(Checkpoint &ck, int slots = 233, bool bulk = false,
         const std::map<std::string, std::array<bool, E>> *placement = nullptr)
      : input_size(bulk ? large * 4 * D : input_capacity),
        output_size(bulk ? large * (Conv4::width + H * (R + 1 + V))
                         : 4 * 262144),
        hot(slots) {
    int n;
    if (placement)
      expert_hot = *placement;
    for (auto &[base, set] : expert_hot)
      require(int(std::count(set.begin(), set.end(), true)) == hot);
    HIP(hipGetDeviceCount(&n));
    for (int i = 0; i < n; i++) {
      hipDeviceProp_t prop{};
      HIP(hipGetDeviceProperties(&prop, i));
      std::string arch = prop.gcnArchName;
      if (arch.starts_with("gfx1201"))
        gpu[0].id = i;
      if (arch.starts_with("gfx1151"))
        gpu[1].id = i;
    }
    for (int d = 0; d < 2; d++) {
      auto &g = gpu[d];
      require(g.id >= 0);
      g.select();
      if (!d)
        g.primary = g.id;
      HIP(hipStreamCreateWithFlags(&streams[d], hipStreamNonBlocking));
      HIP(hipHostMalloc(&host[d], 4 * slot_size * sizeof(BF),
                        hipHostMallocPortable));
      unsigned lut[256];
      for (unsigned i = 0; i < 256; i++)
        lut[i] = bf(fp4(i)) | (unsigned(bf(fp4(i >> 4))) << 16);
      HIP(hipMemcpyToSymbol(HIP_SYMBOL(pairs), lut, sizeof lut));
      latent[d] = (BF *)g.alloc(L * 2);
      mid[d] = (BF *)g.alloc(A * F * 2);
      result[d] = (BF *)g.alloc(A * L * 2);
      pre[d] = (float *)g.alloc(A * F * 4);
    }
    gpu[0].select();
    HIP(hipHostMalloc(&upload, input_size * sizeof(float)));
    segment_device = (Segment *)gpu[0].alloc(8 * sizeof(Segment));
    for (auto &staging : segment_staging)
      HIP(hipHostMalloc(&staging, 8 * sizeof(Segment), hipHostMallocPortable));
    HIP(hipHostMalloc(&download, output_size * sizeof(float)));
    input = (float *)gpu[0].alloc(input_size * sizeof(float));
    output = (float *)gpu[0].alloc(output_size * sizeof(float));
    auto scratch = (BF *)gpu[0].alloc(4 * D * D * 2);
    std::vector<byte> buf;
    size_t loaded = 0;
    for (auto &[key, w] : ck.weights) {
      if (w.shape.size() == 1 || w.shape.back() == 4) {
        auto &v = vectors[key];
        v.resize(w.bytes / (w.type == "F32" ? 4 : 2));
        if (w.type == "F32")
          ck.read(w, v.data());
        else {
          std::vector<BF> raw(v.size());
          ck.read(w, raw.data());
          std::transform(raw.begin(), raw.end(), v.begin(), expand);
        }
        finite(v);
        continue;
      }
      if (key.ends_with(".qscale_weight"))
        continue;
      auto &g = gpu[w.expert < 0 || on_primary(
                                    key.substr(0, key.find("experts.")),
                                    w.expert)
                            ? 0
                            : 1];
      g.select();
      auto scaleKey = key.substr(0, key.rfind('.')) + ".qscale_weight";
      bool mx = ck.weights.contains(scaleKey);
      auto &m = matrices[key];
      m.rows = w.shape[0];
      m.cols = w.shape[1];
      if (w.expert >= 0) {
        buf.resize(w.bytes);
        ck.read(w, buf.data());
        size_t bytes = w.bytes;
        if (key.ends_with(".weight")) {
          if (key.ends_with("w1.weight"))
            stripe<4>(buf);
          else
            stripe<16>(buf);
        } else {
          require(std::find(buf.begin(), buf.end(), 255) == buf.end());
          int rows = w.shape[0], groups = w.shape[1];
          bool packable = !getenv("UKA_NANO_NO_SCALE_PACK");
          for (int r = 0; r < rows && packable; r++) {
            auto row = buf.data() + size_t(r) * groups;
            int lo = 255, hi = 0;
            for (int c = 0; c < groups; c++) {
              lo = std::min(lo, int(row[c]));
              hi = std::max(hi, int(row[c]));
            }
            packable = hi - lo <= 3;
          }
          if (packable) {
            int record = 1 + groups / 4;
            std::vector<byte> packed(size_t(rows) * record);
            for (int r = 0; r < rows; r++) {
              auto row = buf.data() + size_t(r) * groups;
              auto dst = packed.data() + size_t(r) * record;
              byte lo = 255;
              for (int c = 0; c < groups; c++)
                lo = std::min(lo, row[c]);
              dst[0] = lo;
              for (int c = 0; c < groups; c++)
                dst[1 + c / 4] |= byte((row[c] - lo) << (2 * (c & 3)));
            }
            for (int r = 0; r < rows; r++) {
              auto row = buf.data() + size_t(r) * groups;
              auto dst = packed.data() + size_t(r) * record;
              for (int c = 0; c < groups; c++)
                require(dst[0] + ((dst[1 + c / 4] >> (2 * (c & 3))) & 3) ==
                        row[c]);
            }
            buf.swap(packed);
            bytes = buf.size();
            m.scale_mode = 1;
          }
        }
        m.ptr = g.alloc(bytes);
        HIP(hipMemcpy(m.ptr, buf.data(), bytes, hipMemcpyHostToDevice));
      } else if (mx && m.cols % 512 == 0 &&
                 (size_t(m.rows) * m.cols) % 512 == 0 &&
                 !getenv("UKA_NANO_NO_STRIPE")) {
        // Lane-owned 16-byte packs: a decode wave then reads 512 bytes per
        // instruction instead of 32. The FP8 code and the scale are the values
        // pack8 and the float scale produce, so the result does not change.
        auto &scale = ck.weights.at(scaleKey);
        Vec scales(scale.bytes / 4);
        ck.read(scale, scales.data());
        for (float v : scales)
          require(v > 0 && std::isfinite(v));
        auto p = (float *)g.alloc(scale.bytes);
        m.scales = p;
        HIP(hipMemcpy(p, scales.data(), scale.bytes, hipMemcpyHostToDevice));
        std::vector<BF> raw(w.bytes / 2);
        ck.read(w, raw.data());
        std::vector<byte> codes(raw.size());
        for (size_t i = 0; i < codes.size(); i++)
          codes[i] = encode8(expand(raw[i]) / scales[i / 32]);
        std::vector<BF>().swap(raw);
        stripe<16>(codes);
        m.ptr = g.alloc(codes.size());
        m.scale_mode = 2;
        HIP(hipMemcpy(m.ptr, codes.data(), codes.size(), hipMemcpyHostToDevice));
      } else {
        m.ptr = g.alloc(mx ? w.bytes / 2 : w.bytes);
        auto &in = ck.files[w.shard];
        in.seekg(w.pos);
        for (size_t i = 0; i < w.bytes;) {
          size_t len = std::min<size_t>(64 << 20, w.bytes - i);
          buf.resize(len);
          in.read((char *)buf.data(), len);
          HIP(hipMemcpy((mx ? (byte *)scratch : m.ptr) + i, buf.data(), len,
                        hipMemcpyHostToDevice));
          i += len;
        }
        if (mx) {
          auto &scale = ck.weights.at(scaleKey);
          Vec scales(scale.bytes / 4);
          ck.read(scale, scales.data());
          for (float v : scales)
            require(v > 0 && std::isfinite(v));
          auto p = (float *)g.alloc(scale.bytes);
          m.scales = p;
          HIP(hipMemcpy(p, scales.data(), scale.bytes, hipMemcpyHostToDevice));
          pack8<<<w.bytes / 512, 256>>>(scratch, p, m.ptr);
          HIP(hipGetLastError());
        }
      }
      if (++loaded % 8192 == 0)
        std::cerr << "loaded " << loaded << " tensors\n";
    }
    gpu[0].select();
    HIP(hipDeviceSynchronize());
    if (!getenv("UKA_NANO_NO_HEAD_SCREEN"))
      build_head_screen();
  }
  // 8-bit copy of the output head plus the buffers the screen reduces into.
  struct HeadScreen {
    static constexpr int cap = 4096;
    bool enabled = false;
    byte *packed = nullptr;
    BF *scale = nullptr;
    HeadRow *rows = nullptr;
    float *scores = nullptr;
    int *lower = nullptr;
    int *list = nullptr, *count = nullptr, *best = nullptr;
    int *staging = nullptr;
  };
  HeadScreen head;
  void build_head_screen() {
    auto &m = matrices.at("output.weight");
    require(!m.scales && m.cols % 32 == 0 && m.rows % 8 == 0);
    gpu[0].select();
    head.packed = (byte *)gpu[0].alloc(size_t(m.rows) * m.cols);
    head.scale = (BF *)gpu[0].alloc(size_t(m.rows) * (m.cols / 32) * sizeof(BF));
    head.rows = (HeadRow *)gpu[0].alloc(size_t(m.rows) * sizeof(HeadRow));
    head.scores = (float *)gpu[0].alloc(4 * size_t(m.rows) * sizeof(float));
    head.lower = (int *)gpu[0].alloc(4 * sizeof(int));
    head.list = (int *)gpu[0].alloc(HeadScreen::cap * sizeof(int));
    head.count = (int *)gpu[0].alloc(sizeof(int));
    head.best = (int *)gpu[0].alloc(4 * sizeof(int));
    HIP(hipHostMalloc(&head.staging, 8 * sizeof(int)));
    head_quantize<<<m.rows / 8, 256>>>((const BF *)m.ptr, head.packed,
                                       head.scale, head.rows, m.cols);
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    head.enabled = true;
  }
  // Two-stage screened top-1 of the output head. Falls back to the full read
  // when a row count beyond the survivor cap is selected, which the bound
  // makes rare but never allows a wrong answer.
  template <int M> std::array<int, M> head_argmax_full(const Vec &x) {
    auto &m = matrices.at("output.weight");
    auto scores = gemv<M>("output", Vec(x));
    std::array<int, M> out{};
    for (int i = 0; i < M; i++) {
      auto first = scores.begin() + i * m.rows;
      out[i] = int(std::max_element(first, first + m.rows) - first);
    }
    return out;
  }
  // The screen only pays off for the small decode batches; a prefill batch
  // reads the whole head once anyway, so it keeps the plain GEMV and none of
  // the screen kernels are instantiated for it.
  template <int M> std::array<int, M> head_argmax(const Vec &x) {
    if constexpr (M > 4)
      return head_argmax_full<M>(x);
    else if (head.enabled)
      return head_argmax_screen<M>(x);
    else
      return head_argmax_full<M>(x);
  }
  template <int M> std::array<int, M> head_argmax_screen(const Vec &x) {
    auto &m = matrices.at("output.weight");
    HeadNorm norm{};
    for (int i = 0; i < M; i++) {
      double sum = 0;
      float peak = 0;
      for (int j = 0; j < m.cols; j++) {
        float v = x[size_t(i) * m.cols + j];
        sum += double(v) * v;
        peak = fmaxf(peak, fabsf(v));
      }
      norm.l2[i] = float(std::sqrt(sum));
      norm.inf[i] = peak;
    }
    put(x);
    head_screen<M><<<m.rows / 8, 256>>>(head.packed, head.scale, input,
                                        head.scores, m.cols);
    HIP(hipGetLastError());
    head_reset<M><<<1, 32>>>(head.lower);
    head_lower<M><<<64, 256>>>(head.scores, head.rows, m.rows, norm,
                               head.lower);
    HIP(hipMemsetAsync(head.count, 0, sizeof(int), 0));
    head_select<M><<<64, 256>>>(head.scores, head.rows, m.rows, norm,
                                head.lower, head.list, head.count,
                                HeadScreen::cap);
    head_exact<M><<<HeadScreen::cap / 8, 256>>>(
        (const BF *)m.ptr, head.list, head.count, input, head.scores, m.cols,
        HeadScreen::cap);
    HIP(hipGetLastError());
    head_best<M><<<M, 256>>>(head.scores, head.list, head.count, head.best,
                             HeadScreen::cap);
    HIP(hipGetLastError());
    HIP(hipMemcpyAsync(head.staging, head.count, sizeof(int),
                       hipMemcpyDeviceToHost, 0));
    HIP(hipMemcpyAsync(head.staging + 1, head.best, M * sizeof(int),
                       hipMemcpyDeviceToHost, 0));
    HIP(hipStreamSynchronize(0));
    if (head.staging[0] > HeadScreen::cap)
      return head_argmax_full<M>(x);
    std::array<int, M> out{};
    std::copy_n(head.staging + 1, M, out.begin());
    return out;
  }
  template <int M = 1> Vec gemv(const std::string &key, Vec x) {
    auto &m = matrices.at(key + ".weight");
    require(M * m.cols == int(x.size()) && m.rows % 8 == 0);
    return project<M>(key, {""}, std::move(x), bool(m.scales));
  }
  ExpertBatch::Entry expert_entry(const std::string &base, int id) const {
    auto prefix = base + "experts." + std::to_string(id) + ".";
    auto ptr = [&](const char *key) { return matrices.at(prefix + key).ptr; };
    auto mode = [&](const char *key) {
      return matrices.at(prefix + key).scale_mode;
    };
    return {ptr("w1.weight"), ptr("w1.weight_scale"), ptr("w2.weight"),
            ptr("w2.weight_scale"), 0, mode("w1.weight_scale"),
            mode("w2.weight_scale")};
  }
  void cache_experts(const std::string &base) {
    auto &entries = expert_addresses[base];
    entries.reserve(E);
    for (int id = 0; id < E; ++id)
      entries.push_back(expert_entry(base, id));
  }
  Ticket submit(const std::string &base, const Vec &shortcut, int slot) {
    auto projections =
        project(base, {"gate", "routed_expert_down_proj"}, shortcut);
    return submit_from(base, projections, slot);
  }
  Ticket submit_from(const std::string &base, Input projections, int slot) {
    auto choices =
        route(projections.first(E), vectors.at(base + "router_biases"));
    if (record_hits) {
      auto &hits = expert_hits[base];
      for (int j = 0; j < A; j++)
        ++hits[choices[j].id];
    }
    auto z = projections.subspan(E, L);
    Ticket ticket{choices};
    const auto *cached =
        pinned_decode ? expert_addresses.at(base).data() : nullptr;
    for (int d : {1, 0}) {
      gpu[d].select();
      auto stream = streams[d];
      ExpertBatch batch{};
      int n = 0;
      for (int j = 0; j < A; j++) {
        int id = choices[j].id;
        if (on_primary(base, id) != (d == 0))
          continue;
        auto e = cached ? cached[id] : expert_entry(base, id);
        e.slot = j;
        batch.entries[n++] = e;
      }
      if (!n)
        continue;
      ticket.used[d] = true;
      auto staging = host[d] + slot * slot_size;
      std::transform(z.begin(), z.end(), staging, bf);
      HIP(hipMemcpyAsync(latent[d], staging, L * sizeof(BF),
                         hipMemcpyHostToDevice, stream));
      grouped<true>
          <<<dim3(F / 16, n), 256, 0, stream>>>(batch, latent[d], pre[d]);
      HIP(hipGetLastError());
      activate<<<n * F / 256, 256, 0, stream>>>(pre[d], mid[d]);
      HIP(hipGetLastError());
      grouped<false>
          <<<dim3(L / 8, n), 256, 0, stream>>>(batch, mid[d], result[d]);
      HIP(hipGetLastError());
      HIP(hipMemcpyAsync(staging + L, result[d], A * L * sizeof(BF),
                         hipMemcpyDeviceToHost, stream));
    }
    return ticket;
  }
  Vec collect(const std::string &base, const Ticket &ticket, int slot) {
    auto &choices = ticket.choices;
    for (int d : {1, 0}) {
      gpu[d].select();
      if (ticket.used[d])
        HIP(hipStreamSynchronize(streams[d]));
    }
    // Keep the original 210 boundary for FP32 addition regardless of placement.
    Vec sum(L);
    for (int group : {1, 0})
      for (int j = 0; j < A; j++)
        if ((choices[j].id >= 210) == group) {
          auto y = host[on_primary(base, choices[j].id) ? 0 : 1] + slot *
                  slot_size + L;
          for (int i = 0; i < L; i++)
            sum[i] += expand(y[j * L + i]) * choices[j].weight;
        }
    rms(sum, vectors.at(base + "routed_expert_norm.weight"));
    return gemv(base + "routed_expert_up_proj", sum);
  }
};
