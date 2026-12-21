#pragma once
#include "device.hpp"
#include <future>

// Only CPU work on independent positions. Propagate worker exceptions
// before handing the pinned buffers back to HIP.
template <class Fn> void parallel_rows(Fn fn) {
  constexpr int workers = 12;

  auto run = [&](int i) {
    fn(i * Device::large / workers, (i + 1) * Device::large / workers);
  };
  std::array<std::future<void>, workers - 1> tasks;
  for (int i = 0; i < workers - 1; ++i)
    tasks[i] = std::async(std::launch::async, run, i);
  run(workers - 1);
  for (auto &task : tasks)
    task.get();
}

// Each descriptor covers a power-of-two tile within a single expert.
// All rows in a tile reuse the same decoded MXFP4 values and scales.
template <bool up, int rows, class Out>
__global__ void expert_tiles(const ExpertBatch::Entry *entries, const BF *x,
                             Out *y) {
  auto e = entries[blockIdx.y];
  if constexpr (up)
    routed_body<L, true, Out, rows>(e.w1, e.s1, x + e.slot * L, y + e.slot * F,
                                    e.m1);
  else
    routed_body<F, false, Out, rows>(e.w2, e.s2, x + e.slot * F,
                                     y + e.slot * L, e.m2);
}

// For a fixed scale, activation followed by E4M3 rounding is a step
// function. Compute its transitions with the same host libm as Decode.
// Even a one-code difference before top-k can change later expert IDs.
struct ActivationCuts {
  static constexpr int low = -126;
  float scale_min[1 - low], code_min[1 - low][128];
  static ActivationCuts make() {
    ActivationCuts cuts{};
    auto first = [](auto pred) {
      unsigned l = 0, r = 0x7f800000;
      while (l < r) {
        unsigned m = l + (r - l) / 2;
        if (pred(bits(m)))
          r = m;
        else
          l = m + 1;
      }
      return bits(l);
    };
    for (int e = low; e <= 0; ++e) {
      float z = std::ldexp(1.f, e);
      cuts.scale_min[e - low] = first([&](float x) {
        return std::ceil(std::log2(activation(x) / 448.f)) >= e;
      });
      for (int k = 1; k <= 127; ++k)
        cuts.code_min[e - low][k] =
            first([&](float x) { return encode8(activation(x) / z) >= k; });
    }
    return cuts;
  }
};

__global__ void quantize_hidden(const float *src, float *dst,
                                const ActivationCuts *cuts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = fmaxf(src[i], 0.f), peak = x;
  for (int d = 16; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  int e = 0;
  for (int d = 64; d; d /= 2) {
    int next = e + d;
    if (next <= -ActivationCuts::low && peak >= cuts->scale_min[next])
      e = next;
  }
  int code = 0;
  for (int d = 64; d; d /= 2)
    if (x >= cuts->code_min[e][code + d])
      code += d;
  dst[i] = e4(code) * bits(unsigned(e + 127 + ActivationCuts::low) << 23);
}

__global__ void gather_embeddings(const BF *table, const int *ids,
                                  float *rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  rows[i] = expand(table[ids[i / D] * D + i % D]);
}

struct PrefillDevice : Device {
  static constexpr int capacity = large * A;
  struct Work {
    ExpertBatch::Entry *entries;
    BF *x, *h, *y;
    float *tmp;
    int n = 0;
    std::vector<ExpertBatch::Entry> tiles;
    BF *inputs = nullptr, *results = nullptr;
    ExpertBatch::Entry *descriptors = nullptr;
  } work[2]{};
  ActivationCuts *cuts = nullptr;
  Ticket routes[large];
  int packed[capacity];
  explicit PrefillDevice(Checkpoint &ck, bool mtp, int slots = 233,
                         bool bulk = false,
                         const std::map<std::string, std::array<bool, E>>
                             *placement = nullptr)
      : Device(ck, slots, bulk && !mtp, placement) {
    if (bulk || mtp) {
      gpu[0].select();
      cuts = (ActivationCuts *)gpu[0].alloc(sizeof(ActivationCuts));
      auto thresholds = ActivationCuts::make();
      HIP(hipMemcpy(cuts, &thresholds, sizeof(thresholds),
                    hipMemcpyHostToDevice));
    }
    // MTP Verify batches its four rows through the same grouped expert
    // path as Prefill, so the work buffers are needed in both modes.
    int count = (!mtp && bulk ? large : chunk) * A;
    for (int d : {1, 0}) {
      auto &g = gpu[d];
      g.select();
      auto &b = work[d];
      b.entries =
          (ExpertBatch::Entry *)g.alloc(count * sizeof(ExpertBatch::Entry));
      b.x = (BF *)g.alloc(count * L * sizeof(BF));
      b.h = (BF *)g.alloc(count * F * sizeof(BF));
      b.y = (BF *)g.alloc(count * L * sizeof(BF));
      b.tmp = (float *)g.alloc(count * F * sizeof(float));
      HIP(hipHostMalloc(&b.inputs, count * L * sizeof(BF),
                        hipHostMallocPortable));
      HIP(hipHostMalloc(&b.results, count * L * sizeof(BF),
                        hipHostMallocPortable));
      HIP(hipHostMalloc(&b.descriptors, count * sizeof(ExpertBatch::Entry),
                        hipHostMallocPortable));
    }
  }
  ~PrefillDevice() {
    for (auto &b : work) {
      if (b.inputs)
        HIP(hipHostFree(b.inputs));
      if (b.results)
        HIP(hipHostFree(b.results));
      if (b.descriptors)
        HIP(hipHostFree(b.descriptors));
    }
  }
  Vec bulk_ffn(const std::string &base, const Vec &x) {
    parallel_rows([&](int first, int last) {
      Vec block(x.begin() + first * D, x.begin() + last * D);
      finite(block);
      quantize(block);
      std::copy(block.begin(), block.end(), upload + first * D);
    });
    HIP(hipMemcpyAsync(input, upload, x.size() * sizeof(float),
                       hipMemcpyHostToDevice, 0));
    return finish_ffn<large>(base);
  }
  template <int M> Vec finish_ffn(const std::string &base) {
    int size = project_device<M>(base, {"w1"}, M * D, true);
    quantize_hidden<<<size / 256, 256>>>(output, input, cuts);
    HIP(hipGetLastError());
    return get(project_device<M>(base, {"w2"}, size, true));
  }

  template <bool up, int rows>
  void launch(Work &b, int offset, int n, hipStream_t stream) {
    if (!n)
      return;
    dim3 grid(up ? F / 16 : L / 8, n);
    if constexpr (up)
      expert_tiles<true, rows>
          <<<grid, 256, 0, stream>>>(b.entries + offset, b.x, b.tmp);
    else
      expert_tiles<false, rows>
          <<<grid, 256, 0, stream>>>(b.entries + offset, b.h, b.y);
    HIP(hipGetLastError());
  }
  template <int M> void submit_chunk(const std::string &base, Vec x) {
    static_assert(M <= large);
    auto proj =
        project<M>(base, {"gate", "routed_expert_down_proj"}, std::move(x));
    submit_chunk_from<M>(base, proj);
  }
  template <int M> void submit_chunk_from(const std::string &base, Input proj) {
    static_assert(M <= large);
    const auto &addresses = expert_addresses.at(base);
    std::array<std::vector<int>, E> groups;
    const auto &bias = vectors.at(base + "router_biases");
    auto select = [&](int begin, int end) {
      for (int m = begin; m < end; ++m)
        routes[m].choices = route(Input(proj).subspan(m * E, E), bias);
    };
    if constexpr (M == large)
      parallel_rows(select);
    else
      select(0, M);
    for (int m = 0; m < M; m++) {
      auto &choices = routes[m].choices;
      for (int j = 0; j < A; j++)
        groups[choices[j].id].push_back(m * A + j);
    }
    for (int d : {1, 0}) {
      gpu[d].select();
      auto &b = work[d];
      b.n = 0;
      b.tiles.clear();
      std::array<std::vector<ExpertBatch::Entry>, 5> buckets;
      for (int id = 0; id < E; id++) {
        auto &slots = groups[id];
        if (slots.empty() || on_primary(base, id) != !d)
          continue;
        auto e = addresses[id];
        int first = b.n;
        for (int k = 4; k >= 0; --k) {
          while (first + (1 << k) <= b.n + int(slots.size())) {
            e.slot = first;
            buckets[k].push_back(e);
            first += 1 << k;
          }
        }
        for (size_t i = 0; i < slots.size(); i++) {
          int slot = slots[i];
          packed[slot] = b.n;
          auto z = proj.data() + M * E + (slot / A) * L;
          std::transform(z, z + L, b.inputs + b.n * L, bf);
          ++b.n;
        }
      }
      if (!b.n)
        continue;
      int offsets[5];
      for (int k = 0; k <= 4; ++k) {
        offsets[k] = b.tiles.size();
        b.tiles.insert(b.tiles.end(), buckets[k].begin(), buckets[k].end());
      }
      auto stream = streams[d];
      std::copy(b.tiles.begin(), b.tiles.end(), b.descriptors);
      HIP(hipMemcpyAsync(b.entries, b.descriptors,
                         b.tiles.size() * sizeof(ExpertBatch::Entry),
                         hipMemcpyHostToDevice, stream));
      HIP(hipMemcpyAsync(b.x, b.inputs, b.n * L * sizeof(BF),
                         hipMemcpyHostToDevice, stream));
      auto dispatch = [&]<bool up>() {
        launch<up, 16>(b, offsets[4], buckets[4].size(), stream);
        launch<up, 8>(b, offsets[3], buckets[3].size(), stream);
        launch<up, 4>(b, offsets[2], buckets[2].size(), stream);
        launch<up, 2>(b, offsets[1], buckets[1].size(), stream);
        launch<up, 1>(b, offsets[0], buckets[0].size(), stream);
      };
      dispatch.template operator()<true>();
      activate<<<b.n * F / 256, 256, 0, stream>>>(b.tmp, b.h);
      HIP(hipGetLastError());
      dispatch.template operator()<false>();
      HIP(hipMemcpyAsync(b.results, b.y, b.n * L * sizeof(BF),
                         hipMemcpyDeviceToHost, stream));
    }
  }
  template <int M> Vec collect_chunk(const std::string &base) {
    for (int d : {1, 0}) {
      gpu[d].select();
      if (work[d].n)
        HIP(hipStreamSynchronize(streams[d]));
    }
    Vec x(M * L);
    const auto &gain = vectors.at(base + "routed_expert_norm.weight");
    auto combine_rows = [&](int first, int last) {
      for (int m = first; m < last; m++) {
        auto sum = std::span(x).subspan(m * L, L);
        for (int group : {1, 0})
          for (int j = 0; j < A; j++) {
            auto choice = routes[m].choices[j];
            if ((choice.id >= 210) != group)
              continue;
            auto y = work[on_primary(base, choice.id) ? 0 : 1].results +
                     packed[m * A + j] * L;
            for (int i = 0; i < L; i++)
              sum[i] += expand(y[i]) * choice.weight;
          }
        rms(sum, gain);
      }
    };
    if constexpr (M == large)
      parallel_rows(combine_rows);
    else
      combine_rows(0, M);
    return gemv<M>(base + "routed_expert_up_proj", std::move(x));
  }
};
