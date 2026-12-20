#pragma once
#include "device.hpp"

// Each descriptor covers one or two consecutive rows of the packed batch.
// Adjacent rows in a pair use the same weights and scales.
template <bool up, int rows, class Out>
__global__ void expert_tiles(const ExpertBatch::Entry *entries, const BF *x,
                             Out *y) {
  auto e = entries[blockIdx.y];
  if constexpr (up)
    routed_body<L, true, Out, rows>(e.w1, e.s1, x + e.slot * L, y + e.slot * F);
  else
    routed_body<F, false, Out, rows>(e.w2, e.s2, x + e.slot * F,
                                     y + e.slot * L);
}

struct PrefillDevice : Device {
  static constexpr int capacity = chunk * A;
  struct Work {
    ExpertBatch::Entry *entries;
    BF *x, *h, *y;
    float *tmp;
    int n = 0;
    std::vector<ExpertBatch::Entry> tiles;
    std::vector<BF> inputs, results;
  } work[2]{};
  Ticket routes[chunk];
  int packed[capacity];
  explicit PrefillDevice(Checkpoint &ck, bool mtp, int slots = 233)
      : Device(ck, slots) {
    if (mtp)
      return;
    for (int d : {1, 0}) {
      auto &g = gpu[d];
      g.select();
      auto &b = work[d];
      b.entries =
          (ExpertBatch::Entry *)g.alloc(capacity * sizeof(ExpertBatch::Entry));
      b.x = (BF *)g.alloc(capacity * L * sizeof(BF));
      b.h = (BF *)g.alloc(capacity * F * sizeof(BF));
      b.y = (BF *)g.alloc(capacity * L * sizeof(BF));
      b.tmp = (float *)g.alloc(capacity * F * sizeof(float));
      b.inputs.resize(capacity * L);
      b.results.resize(capacity * L);
    }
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
    static_assert(M <= chunk);
    auto proj =
        project<M>(base, {"gate", "routed_expert_down_proj"}, std::move(x));
    std::array<std::vector<int>, E> groups;
    for (int m = 0; m < M; m++) {
      auto &choices = routes[m].choices;
      choices = route(Input(proj).subspan(m * E, E),
                      vectors.at(base + "router_biases"));
      for (int j = 0; j < A; j++)
        groups[choices[j].id].push_back(m * A + j);
    }
    for (int d : {1, 0}) {
      gpu[d].select();
      auto &b = work[d];
      b.n = 0;
      b.tiles.clear();
      std::vector<ExpertBatch::Entry> singles;
      for (int id = d ? hot : 0; id < (d ? E : hot); id++) {
        auto &slots = groups[id];
        if (slots.empty())
          continue;
        auto prefix = base + "experts." + std::to_string(id) + ".";
        auto ptr = [&](std::string k) { return matrices.at(prefix + k).ptr; };
        ExpertBatch::Entry e{ptr("w1.weight"), ptr("w1.weight_scale"),
                             ptr("w2.weight"), ptr("w2.weight_scale"), 0};
        for (size_t i = 0; i < slots.size(); i++) {
          if (i % 2 == 0) {
            e.slot = b.n;
            (i + 1 < slots.size() ? b.tiles : singles).push_back(e);
          }
          int slot = slots[i];
          packed[slot] = b.n;
          auto z = proj.data() + M * E + (slot / A) * L;
          std::transform(z, z + L, b.inputs.data() + b.n * L, bf);
          ++b.n;
        }
      }
      if (!b.n)
        continue;
      int pairs = b.tiles.size();
      b.tiles.insert(b.tiles.end(), singles.begin(), singles.end());
      auto stream = streams[d];
      HIP(hipMemcpyAsync(b.entries, b.tiles.data(),
                         b.tiles.size() * sizeof(ExpertBatch::Entry),
                         hipMemcpyHostToDevice, stream));
      HIP(hipMemcpyAsync(b.x, b.inputs.data(), b.n * L * sizeof(BF),
                         hipMemcpyHostToDevice, stream));
      launch<true, 2>(b, 0, pairs, stream);
      launch<true, 1>(b, pairs, singles.size(), stream);
      activate<<<b.n * F / 256, 256, 0, stream>>>(b.tmp, b.h);
      HIP(hipGetLastError());
      launch<false, 2>(b, 0, pairs, stream);
      launch<false, 1>(b, pairs, singles.size(), stream);
      HIP(hipMemcpyAsync(b.results.data(), b.y, b.n * L * sizeof(BF),
                         hipMemcpyDeviceToHost, stream));
    }
  }
  template <int M> Vec collect_chunk(const std::string &base) {
    for (int d : {1, 0}) {
      gpu[d].select();
      if (work[d].n)
        HIP(hipStreamSynchronize(streams[d]));
    }
    Vec x;
    for (int m = 0; m < M; m++) {
      Vec sum(L);
      for (int group : {1, 0})
        for (int j = 0; j < A; j++) {
          auto choice = routes[m].choices[j];
          if ((choice.id >= 210) != group)
            continue;
          auto y =
              work[choice.id >= hot].results.data() + packed[m * A + j] * L;
          for (int i = 0; i < L; i++)
            sum[i] += expand(y[i]) * choice.weight;
        }
      rms(sum, vectors.at(base + "routed_expert_norm.weight"));
      x.insert(x.end(), sum.begin(), sum.end());
    }
    return gemv<M>(base + "routed_expert_up_proj", std::move(x));
  }
};
