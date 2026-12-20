#pragma once
#include "checkpoint.hpp"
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
template <bool mx, int M = 1>
__global__ void matvec(const byte *w, const float *scales, const float *input,
                       float *output, int cols) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float a[M] = {};
#pragma unroll 4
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
};
struct Device {
  static constexpr int chunk = 16;
  static constexpr int input_capacity = chunk * 4 * D;
  Arena gpu[2];
  std::map<std::string, Matrix> matrices;
  std::map<std::string, Vec> vectors;
  float *input, *output;
  float *upload, *download;
  void put(Input x) {
    require(x.size() <= input_capacity);
    finite(x);
    std::copy(x.begin(), x.end(), upload);
    HIP(hipMemcpyAsync(input, upload, x.size_bytes(), hipMemcpyHostToDevice,
                       0));
  }
  Vec get(int n) {
    require(n <= 4 * 262144);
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
    int offset = 0;
    for (auto suffix : names) {
      auto &w = matrices.at(base + suffix + ".weight");
      require(M * w.cols == int(x.size()) && bool(w.scales) == mx &&
              (w.rows % 8 == 0 || w.rows == 4) &&
              offset + M * w.rows <= 4 * 262144);
      // Eight output channels per block, up to eight tokens per
      // decoded weight. Keep the scalar lane order along K.
      constexpr int tile = M > 8 ? 8 : M;
      static_assert(M % tile == 0);
      for (int m = 0; m < M; m += tile) {
        auto in = input + m * w.cols;
        auto out = output + offset + m * w.rows;
        if (mx)
          matvec<true, tile><<<(w.rows + 7) / 8, w.rows == 4 ? 128 : 256>>>(
              w.ptr, w.scales, in, out, w.cols);
        else
          matvec<false, tile><<<(w.rows + 7) / 8, w.rows == 4 ? 128 : 256>>>(
              w.ptr, nullptr, in, out, w.cols);
        HIP(hipGetLastError());
      }
      offset += M * w.rows;
    }
    return get(offset);
  }
  BF *latent[2], *mid[2], *result[2];
  float *pre[2];
  const int hot;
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
    for (int d : {1, 0}) {
      gpu[d].select();
      HIP(hipStreamDestroy(streams[d]));
      HIP(hipHostFree(host[d]));
    }
  }
  Device(Checkpoint &ck, int slots = 233) : hot(slots) {
    int n;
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
    HIP(hipHostMalloc(&upload, input_capacity * sizeof(float)));
    HIP(hipHostMalloc(&download, 4 * 262144 * sizeof(float)));
    input = (float *)gpu[0].alloc(input_capacity * sizeof(float));
    output = (float *)gpu[0].alloc(262144 * 4 * 4);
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
      auto &g = gpu[w.expert >= hot];
      g.select();
      auto scaleKey = key.substr(0, key.rfind('.')) + ".qscale_weight";
      bool mx = ck.weights.contains(scaleKey);
      auto &m = matrices[key];
      m = {g.alloc(mx ? w.bytes / 2 : w.bytes), w.shape[0], w.shape[1]};
      if (w.expert >= 0) {
        buf.resize(w.bytes);
        ck.read(w, buf.data());
        if (key.ends_with(".weight")) {
          if (key.ends_with("w1.weight"))
            stripe<4>(buf);
          else
            stripe<16>(buf);
        } else
          require(std::find(buf.begin(), buf.end(), 255) == buf.end());
        HIP(hipMemcpy(m.ptr, buf.data(), w.bytes, hipMemcpyHostToDevice));
      } else {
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
  }
  template <int M = 1> Vec gemv(const std::string &key, Vec x) {
    auto &m = matrices.at(key + ".weight");
    require(M * m.cols == int(x.size()) && m.rows % 8 == 0);
    return project<M>(key, {""}, std::move(x), bool(m.scales));
  }
  Ticket submit(const std::string &base, const Vec &shortcut, int slot) {
    auto projections =
        project(base, {"gate", "routed_expert_down_proj"}, shortcut);
    auto choices =
        route(Input(projections).first(E), vectors.at(base + "router_biases"));
    auto z = Input(projections).subspan(E, L);
    Ticket ticket{choices};
    for (int d : {1, 0}) {
      gpu[d].select();
      auto stream = streams[d];
      ExpertBatch batch{};
      int n = 0;
      for (int j = 0; j < A; j++) {
        int id = choices[j].id;
        if ((id >= hot) != d)
          continue;
        auto prefix = base + "experts." + std::to_string(id) + ".";
        auto ptr = [&](std::string k) { return matrices.at(prefix + k).ptr; };
        batch.entries[n++] = {ptr("w1.weight"), ptr("w1.weight_scale"),
                              ptr("w2.weight"), ptr("w2.weight_scale"), j};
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
          auto y = host[choices[j].id >= hot] + slot * slot_size + L;
          for (int i = 0; i < L; i++)
            sum[i] += expand(y[j * L + i]) * choices[j].weight;
        }
    rms(sum, vectors.at(base + "routed_expert_norm.weight"));
    return gemv(base + "routed_expert_up_proj", sum);
  }
};
