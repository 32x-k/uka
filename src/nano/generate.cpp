#include "exl3_checkpoint.hpp"
#include "exl3_model.hpp"
#include "gdp_prefill.hpp"
#include "long_mqa.hpp"
#include "mtp_depth_cache.hpp"
#include "prefill.hpp"
#include "serve.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sys/stat.h>
#include <vector>

#ifdef UKA_NANO_ACCESS
// Closed list of flat kernels. Each character describes one explicit argument:
// r = read, w = write, m = read/modify/write, - = scalar. Never infer absence
// of indirect accesses from the HSACO pointer annotations alone.
std::string_view nano_kernel_access(const void *function) {
  if (function == reinterpret_cast<const void *>(&nano::wide_read))
    return "rrrm-w";
  if (function == reinterpret_cast<const void *>(&nano::wide_write))
    return "mrrr-";
  if (function == reinterpret_cast<const void *>(&nano::wide_init))
    return "wr-";
  if (function == reinterpret_cast<const void *>(&nano::rms_from))
    return "rrw";
  if (function == reinterpret_cast<const void *>(&nano::rms_norm) ||
      function == reinterpret_cast<const void *>(&nano::add_inplace))
    return "mr-";
  if (function == reinterpret_cast<const void *>(&nano::add2_inplace))
    return "mrr-";
  if (function == reinterpret_cast<const void *>(&nano::argmax_part))
    return "r--ww";
  if (function == reinterpret_cast<const void *>(&nano::argmax_final))
    return "rr-w";
  return {};
}
#endif

#ifdef UKA_NATIVE_PROCESS
// The native backend's perf dump covers the whole process unless the runner
// marks where the decode starts, and a whole-process dump cannot separate a
// per-token idle from the weight load that precedes it. main.cpp does this.
extern "C" void uka_native_perf_reset();
extern "C" void uka_native_perf_dump(int generated_tokens);
#endif

struct Model : PrefillDevice {
  uka::sampling::Sampler sampler;
  std::string pattern;
  std::array<Conv4, 32> history;
  std::array<Vec, 32> filters;
  static constexpr int stride = H * V * K;
  static constexpr int state_size = 32 * stride;
  float *state, *cache;
  std::array<std::array<Conv4, 32>, 4> pending;
  std::array<Vec, 4> hidden;
  bool mtp;
  EngramSidecar *engram = nullptr;
  EngramTokens engram_tokens{};
  int proposed = 0, accepted = 0;
  std::array<int, 3> accepted_by_depth{};
  Token *token;
  GdpParams *params = nullptr;
  float *conv_history = nullptr;
  static constexpr size_t history_size = 3 * Conv4::width;
  bool device_history = false;
  bool bulk_prompt = false;
  Token *prepared_rows = nullptr;
  float *kv_staging = nullptr;
  ~Model() {
    if (prepared_rows)
      HIP(hipHostFree(prepared_rows));
    if (kv_staging)
      HIP(hipHostFree(kv_staging));
  }
  // Preserve the original reductions in the first half, before small
  // activation differences can propagate through many top-k decisions.
  static constexpr int fast_start = 36;
  int host_layers;
  int position = 0;
  // Logical live GDP bank. Verify writes candidate rows into rotating physical
  // banks and accepts by moving this index, so an accepted prefix never has to
  // copy the 24 MiB recurrent state.
  int live_slot = 0;
  LongCache sparse{};
  int limit;
  // Adaptive speculation keeps MTP only while the drafts of the last rounds
  // still pay for the extra Verify row.
  static constexpr int auto_window = 8;
  std::array<int, auto_window> recent{};
  int recent_at = 0, recent_n = 0;
  double mtp_rate() const {
    int total = 0;
    for (int i = 0; i < recent_n; i++)
      total += recent[i];
    return recent_n ? double(total) / recent_n : 3;
  }
  // Speculation is a per-prompt decision: one window of rounds is enough to
  // tell a draft-friendly workload from one that never commits the extra
  // rows, and freezing it keeps the two paths from alternating.
  //
  // The window counts committed rows, the same unit as the trellis engine's
  // threshold, so a round that commits n rows is recorded as n and the two
  // engines' break-even values mean the same thing.
  bool auto_on = true, auto_decided = false;
  bool want_mtp() {
    if (!auto_decided && recent_n == auto_window) {
      auto_decided = true;
      auto_on = mtp_rate() >= 2.2;
    }
    return auto_on;
  }
  void note_round(int committed_rows) {
    recent[recent_at] = committed_rows;
    recent_at = (recent_at + 1) % auto_window;
    recent_n = std::min(recent_n + 1, auto_window);
  }
  explicit Model(Checkpoint &ck, bool enabled, int capacity,
                 const std::map<std::string, std::array<bool, E>>
                     *placement = nullptr)
      : PrefillDevice(ck, enabled, LongCache::slots(capacity),
                      capacity >= large, placement),
        pattern(ck.cfg.pattern), mtp(enabled), limit(capacity) {
    host_layers =
        std::count(pattern.begin(), pattern.begin() + fast_start, 'M');
    state = (float *)gpu[0].alloc(state_size * (mtp ? 5 : 1) * 4);
    if (limit > dsa::top)
      sparse.init(gpu[0], limit);
    else
      cache = (float *)gpu[0].alloc((8 + mtp) * dsa::top * 512 * 4);
    token = (Token *)gpu[0].alloc((!mtp && limit >= large ? large : chunk) *
                                  sizeof(Token));
    HIP(hipHostMalloc(&kv_staging, large * 512 * sizeof(float),
                      hipHostMallocPortable));
    for (int i = 1; i < 72; ++i)
      if (pattern[i] == 'E')
        cache_experts("layers." + std::to_string(i - 1) + ".");
    if (mtp)
      cache_experts("mtp_layers.0.");
    if (!mtp) {
      if (limit >= large)
        HIP(hipHostMalloc(&prepared_rows, large * sizeof(Token)));
      params = (GdpParams *)gpu[0].alloc(32 * sizeof(GdpParams));
      conv_history = (float *)gpu[0].alloc(32 * history_size * sizeof(float));
      int layer = 0;
      for (int i = 0; i < 72; ++i) {
        if (pattern[i] != 'M')
          continue;
        auto base = "layers." + std::to_string(i) + ".attention.";
        GdpParams p;
        auto copy = [&](std::string name, float *dst, size_t n) {
          const auto &v = vectors.at(base + name);
          require(v.size() == n);
          std::copy(v.begin(), v.end(), dst);
        };
        copy("q_conv1d.weight", p.taps, 4 * D);
        copy("k_conv1d.weight", p.taps + 4 * D, 4 * R * D);
        copy("v_conv1d.weight", p.taps + 4 * D * (1 + R), 4 * R * H * V);
        copy("decay.A_log", p.log_a, H);
        copy("decay.dt_bias", p.bias, H);
        copy("o_norm.weight", p.gain, H * V);
        require(layer < 32);
        HIP(hipMemcpy(params + layer++, &p, sizeof(p), hipMemcpyHostToDevice));
      }
      require(layer == 32);
    }
    require(gpu[0].total <= 31 * GiB);
  }
  // Optional Layer 1 Stream 2 hook; see exl3_model.hpp.
  void attach_engram(EngramSidecar *sidecar, EngramTokens tokens) {
    require(!mtp || sidecar == nullptr);
    if (sidecar)
      require(sidecar->adapter().recipient_dim == uint32_t(D));
    engram = sidecar;
    engram_tokens = tokens;
    if (engram)
      engram->reset_suffix();
  }
  void reset() {
    HIP(hipMemset(state, 0, 32 * H * V * K * 4));
    for (auto &c : history)
      std::fill(c.history.begin(), c.history.end(), 0);
    if (conv_history)
      HIP(hipMemset(conv_history, 0, 32 * history_size * sizeof(float)));
    device_history = false;
    pinned_decode = false;
    live_slot = 0;
    position = proposed = accepted = 0;
    accepted_by_depth.fill(0);
    recent.fill(0);
    recent_at = recent_n = 0;
    auto_on = true;
    auto_decided = false;
    if (engram)
      engram->reset_suffix();
  }
  Triple triple(const std::string &key) {
    auto &x = vectors.at(key);
    return {x[0], x[1], x[2]};
  }
  template <int M>
  Vec batch_gdp(const std::string &base, const Vec &x, int layer) {
    put(x);
    project_device<M>(base, {"wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"},
                      x.size(), false);
    auto hist = conv_history + layer * history_size;
    auto p = params + layer;
    prepare_gdp<M><<<dim3(H * (1 + 2 * R), M), K>>>(output, hist, p, token);
    HIP(hipGetLastError());
    device_history = true;
    return finish_gdp<M>(base, layer);
  }

  template <int M> Vec finish_gdp(const std::string &base, int layer) {
    auto p = params + layer;
    gdp_chunk<M><<<H * V / 8, 128>>>(token, state + layer * stride, input);
    HIP(hipGetLastError());
    gdp_norm<M><<<M * H, V>>>(input, p, output,
                              conv_history + layer * history_size);
    HIP(hipGetLastError());
    return get(project_device<M>(base, {"wo"}, M * H * V, false));
  }

  // Transfer the causal tail once when handing off to scalar prefill/decode.
  void restore_history() {
    if (!device_history)
      return;
    for (int i = host_layers; i < 32; ++i)
      HIP(hipMemcpy(history[i].history.data(), conv_history + i * history_size,
                    history_size * sizeof(float), hipMemcpyDeviceToHost));
    device_history = false;
  }

  template <int M, bool batch>
  Vec gdp(const std::string &base, const Vec &x, int layer,
          Input precomputed = {}) {
    if constexpr (batch)
      // Short prompts never enter the approximate path. Once a full
      // block has run, keep its device history through four-token tails.
      if (!bulk_prompt && layer >= host_layers &&
          (M == chunk || device_history))
        return batch_gdp<M>(base, x, layer);
    Vec storage;
    Input proj;
    if (!precomputed.empty()) {
      // Fused with the shortcut router in a single projection grid.
      proj = precomputed;
    } else if constexpr (M == large) {
      put(x);
      int n = project_device<M>(
          base, {"wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"}, x.size(),
          false);
      HIP(hipMemcpyAsync(download, output, n * sizeof(float),
                         hipMemcpyDeviceToHost, 0));
      HIP(hipStreamSynchronize(0));
      proj = Input(download, n);
    } else {
      storage = project<M>(
          base, {"wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"}, x);
      proj = storage;
    }
    auto &taps = filters[layer];
    if (taps.empty()) {
      taps.reserve(4 * Conv4::width);
      for (std::string c : {"q", "k", "v"}) {
        auto &w = vectors.at(base + c + "_conv1d.weight");
        taps.insert(taps.end(), w.begin(), w.end());
      }
    }
    if constexpr (M == large) {
      // Seed each independent interval with its preceding three rows.
      // State updates still execute in causal order on the device.
      auto &log_a = vectors.at(base + "decay.A_log");
      auto &bias = vectors.at(base + "decay.dt_bias");
      auto gather = [&](int m, float *dst) {
        int start = 0;
        for (int n : {D, R * D, R * H * V}) {
          std::copy_n(proj.data() + M * start + m * n, n, dst + start);
          start += n;
        }
      };
      parallel_rows([&](int first, int last) {
        Conv4 conv;
        if (!first)
          conv = history[layer];
        else
          for (int j = 0; j < 3; ++j)
            gather(first - 3 + j, conv.history.data() + j * Conv4::width);
        Vec projected(Conv4::width);
        for (int m = first; m < last; ++m) {
          gather(m, projected.data());
          finite(projected);
          auto mixed = conv.step(projected, taps);
          auto &t = prepared_rows[m];
          std::copy_n(mixed.data(), D, t.q);
          auto beta = proj.data() + M * Conv4::width;
          auto decay = beta + M * H * R;
          auto gate = decay + M * H;
          for (int j = 0; j < R * H; ++j) {
            int dst = j % R * H + j / R;
            std::copy_n(mixed.data() + D + j * K, K, t.k + dst * K);
            std::copy_n(mixed.data() + D * (1 + R) + j * V, V, t.v + dst * V);
            t.beta[dst] = beta[m * H * R + j];
          }
          std::copy_n(decay + m * H, H, t.decay);
          std::copy_n(gate + m * H * V, H * V, t.gate);
          t.prepare(log_a, bias);
        }
      });
      for (int j = 0; j < 3; ++j)
        gather(M - 3 + j, history[layer].history.data() + j * Conv4::width);
      HIP(hipMemcpyAsync(token, prepared_rows, M * sizeof(Token),
                         hipMemcpyHostToDevice, 0));
      return finish_gdp<M>(base, layer);
    }
    Vec y(M * H * V);
    std::vector<Token> prepared(batch ? M : 0);
    for (int m = 0; m < M; m++) {
      int start = 0;
      auto take = [&](int n) {
        auto p = proj.data() + start + m * n;
        start += M * n;
        return p;
      };
      Vec projected;
      projected.reserve(Conv4::width);
      for (int n : {D, R * D, R * H * V}) {
        auto p = take(n);
        projected.insert(projected.end(), p, p + n);
      }
      auto &conv = M == 1 || batch ? history[layer] : pending[m][layer];
      if constexpr (M > 1 && !batch)
        conv = m ? pending[m - 1][layer] : history[layer];
      auto mixed = conv.step(projected, taps);
      auto beta = take(H * R);
      Token t{};
      std::copy_n(mixed.begin(), D, t.q);
      // Native weights are head-major. The recurrent kernel consumes step-major
      // K/V.
      for (int h = 0; h < H; h++)
        for (int r = 0; r < R; r++) {
          int src = h * R + r, dst = r * H + h;
          std::copy_n(mixed.data() + D + src * K, K, t.k + dst * K);
          std::copy_n(mixed.data() + D * (1 + R) + src * V, V, t.v + dst * V);
          t.beta[dst] = beta[src];
        }
      std::copy_n(take(H), H, t.decay);
      std::copy_n(take(H * V), H * V, t.gate);
      std::copy_n(vectors.at(base + "o_norm.weight").data(), H * V, t.gain);
      t.prepare(vectors.at(base + "decay.A_log"),
                vectors.at(base + "decay.dt_bias"));
      if constexpr (batch) {
        prepared[m] = t;
        continue;
      }
      // project() has synchronized the default stream. Its pinned upload
      // buffer is free until the readback immediately below completes.
      // Each position needs its own host slot until the async copy finishes.
      // The device slot is reused in stream order after each recurrent op.
      if (pinned_decode) {
        static_assert(batch ||
                      M * sizeof(Token) <= input_capacity * sizeof(float));
        auto src = reinterpret_cast<std::byte *>(upload) + m * sizeof(Token);
        std::memcpy(src, &t, sizeof(t));
        HIP(hipMemcpyAsync(token, src, sizeof(t), hipMemcpyHostToDevice, 0));
      } else
        HIP(hipMemcpy(token, &t, sizeof(t), hipMemcpyHostToDevice));
      // Bank layout is [slot][layer]. A single decode row updates the live
      // bank in place; Verify rows advance through the remaining four banks
      // and accept later by moving the live index instead of copying.
      int slot = (live_slot + m) % 5;
      auto s = state + slot * state_size + layer * stride;
      int next_slot = M == 1 ? slot : (slot + 1) % 5;
      // The QKV readback freed input. Keep all Verify rows there for
      // the output projection, without changing the per-row state slots.
      float *dst = pinned_decode ? input : output;
      recurrent<<<H, 1024>>>(token, s,
                             state + next_slot * state_size + layer * stride,
                             dst + m * H * V);
      HIP(hipGetLastError());
    }
    if constexpr (batch) {
      HIP(hipMemcpy(token, prepared.data(), M * sizeof(Token),
                    hipMemcpyHostToDevice));
      return finish_gdp<M>(base, layer);
    }
    if (pinned_decode)
      return get(project_device<M>(base, {"wo"}, M * H * V, false));
    HIP(hipMemcpy(y.data(), output, y.size() * 4, hipMemcpyDeviceToHost));
    return gemv<M>(base + "wo", std::move(y));
  }
  Vec attention(const std::string &base, const Vec &x, int layer, int pos) {
    if (limit > dsa::top)
      return sparse.attend<1>(*this, base, x, layer, pos, limit);
    auto qkv = project(base, {"wq", "wk", "wv"}, x, true);
    Vec k(qkv.begin() + 4096, qkv.end());
    if (layer < 8)
      quantize(k, 128);
    auto kv = cache + layer * dsa::top * 512;
    std::copy(k.begin(), k.end(), kv_staging);
    HIP(hipMemcpyAsync(kv + pos * 512, kv_staging, 512 * 4,
                       hipMemcpyHostToDevice, 0));
    put(Input(qkv).first(4096));
    short_mqa_launch(input, kv, pos + 1, output);
    HIP(hipGetLastError());
    Vec y(4096);
    HIP(hipMemcpy(y.data(), output, y.size() * 4, hipMemcpyDeviceToHost));
    return gemv(base + "wo", std::move(y));
  }
  template <int M>
  Vec attention_chunk(const std::string &base, const Vec &x, int layer,
                      bool prefill) {
    if (limit > dsa::top) {
      if constexpr (M <= chunk)
        return sparse.attend<M>(*this, base, x, layer, position, limit, prefill);
      else {
        // Bound the selected KV workspace independently of the GEMM batch.
        Vec result;
        result.reserve(M * D);
        for (int m = 0; m < M; m += chunk) {
          Vec part(x.begin() + m * D, x.begin() + (m + chunk) * D);
          auto y = sparse.attend<chunk>(*this, base, part, layer, position + m,
                                        limit, prefill);
          result.insert(result.end(), y.begin(), y.end());
        }
        return result;
      }
    }
    auto qkv = project<M>(base, {"wq", "wk", "wv"}, x, true);
    Vec k(M * 512);
    for (int m = 0; m < M; m++) {
      std::copy_n(qkv.data() + M * 4096 + m * 256, 256, k.data() + m * 512);
      std::copy_n(qkv.data() + M * 4352 + m * 256, 256,
                  k.data() + m * 512 + 256);
    }
    quantize(k, 128);
    auto kv = cache + layer * dsa::top * 512;
    std::copy(k.begin(), k.end(), kv_staging);
    HIP(hipMemcpyAsync(kv + position * 512, kv_staging,
                       k.size() * sizeof(float), hipMemcpyHostToDevice, 0));
    put(Input(qkv).first(M * 4096));
    short_mqa_launch(input, kv, position + 1, output, 0, M);
    HIP(hipGetLastError());
    return gemv<M>(base + "wo", get(M * 4096));
  }
  Vec embed(int id) {
    require(id >= 0 && id < 262144);
    BF raw[D];
    HIP(hipMemcpy(raw,
                  matrices.at("tok_embeddings.weight").ptr + size_t(id) * D * 2,
                  D * 2, hipMemcpyDeviceToHost));
    Vec embedding(D);
    std::transform(raw, raw + D, embedding.begin(), expand);
    return embedding;
  }
  static Vec slice(const Vec &x, int m, int width = D) {
    return Vec(x.begin() + m * width, x.begin() + (m + 1) * width);
  }
  // Each read logit is shared across all D channels.
  static Vec read_streams(const Wide &wide, Triple logits) {
    Vec x(D);
    for (int s = 0; s < 3; s++) {
      const float w = sigmoid(logits[s]);
      for (int j = 0; j < D; j++)
        x[j] += w * wide.streams[s][j];
    }
    return x;
  }
  static Vec normalized(const Wide &wide, Triple logits, Input gain) {
    auto x = read_streams(wide, logits);
    rms(x, gain);
    return x;
  }
  template <int M, bool batch = false>
  std::array<int, M> forward(std::array<int, M> ids, bool logits = true) {
    require(position + M <= limit);
    std::vector<Wide> wide;
    if constexpr (M == large) {
      for (int id : ids)
        require(id >= 0 && id < 262144);
      std::memcpy(upload, ids.data(), M * sizeof(int));
      HIP(hipMemcpyAsync(input, upload, M * sizeof(int), hipMemcpyHostToDevice,
                         0));
      auto table = reinterpret_cast<const BF *>(
          matrices.at("tok_embeddings.weight").ptr);
      gather_embeddings<<<M * D / 256, 256>>>(
          table, reinterpret_cast<const int *>(input), output);
      HIP(hipGetLastError());
      auto rows = get(M * D);
      wide.reserve(M);
      for (int m = 0; m < M; ++m)
        wide.emplace_back(slice(rows, m));
    } else
      for (auto id : ids)
        wide.emplace_back(embed(id));
    std::array<std::string_view, M> engram_pieces{};
    if (engram)
      for (int m = 0; m < M; ++m)
        engram_pieces[size_t(m)] = engram_tokens(ids[size_t(m)]);
    // The shortcut reads the pre-attention residual. Its independent
    // streams can run through the mixer and the shared MLP.
    std::array<Ticket, M> tickets{};
    int g = 0, a = 0;
    for (int i = 0; i < 72; i++) {
      // For long prompts retain scalar projections through the last
      // routed layer, including the 16/4-position remainder.
      if constexpr (batch)
        use_wmma = bulk_prompt ? i >= 68 : i >= fast_start;
      char kind = pattern[i];
      auto base = "layers." + std::to_string(i - (kind == 'E')) + ".";
      bool mixer = kind == 'M' || kind == '*';
      auto part = base + (mixer ? "attention" : "ffn");
      auto conn = part + "_connection.";
      // Verify's four rows share one grouped expert pass: deduplicate experts
      // across rows and reuse each decoded weight tile for up to four rows.
      constexpr bool multi = batch || M == 4;
      // Single-row decode and four-row Verify can also fuse the GDP input
      // projection with the independent shortcut router projection.
      constexpr bool pair = !batch && (M == 1 || M == 4);
      bool fused = pair && kind == 'M' && pattern[i + 1] == 'E';
      Vec x, shortcuts;
      if constexpr (M == large) {
        auto read = [&](Vec &dst, Triple logits, Input gain) {
          dst.resize(M * D);
          parallel_rows([&](int first, int last) {
            for (int m = first; m < last; ++m) {
              auto row = std::span(dst).subspan(m * D, D);
              for (int j = 0; j < 3; ++j) {
                float weight = sigmoid(logits[j]);
                for (int k = 0; k < D; ++k)
                  row[k] += weight * wide[m].streams[j][k];
              }
              rms(row, gain);
            }
          });
        };
        read(x, triple(conn + "reader.read_logit"),
             vectors.at(part + "_norm.weight"));
        if (mixer && pattern[i + 1] == 'E')
          read(shortcuts, triple(base + "shortcut_moe_reader.read_logit"),
               vectors.at(base + "shortcut_moe_pre_norm.weight"));
      } else
        for (int m = 0; m < M; m++) {
          auto v = normalized(wide[m], triple(conn + "reader.read_logit"),
                              vectors.at(part + "_norm.weight"));
          x.insert(x.end(), v.begin(), v.end());
          if (mixer && pattern[i + 1] == 'E') {
            auto shortcut = normalized(
                wide[m], triple(base + "shortcut_moe_reader.read_logit"),
                vectors.at(base + "shortcut_moe_pre_norm.weight"));
            if (fused || multi)
              shortcuts.insert(shortcuts.end(), shortcut.begin(),
                               shortcut.end());
            else
              tickets[m] = submit(base, shortcut, m);
          }
        }
      Vec fused_proj;
      int split = 0;
      if constexpr (pair)
        if (fused)
          fused_proj = project_pair<M>(
              part + ".",
              {"wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"}, x, base,
              {"gate", "routed_expert_down_proj"}, shortcuts, split);
      if constexpr (multi) {
        if (!shortcuts.empty()) {
          if (fused)
            submit_chunk_from<M>(base, Input(fused_proj).subspan(split));
          else
            submit_chunk<M>(base, std::move(shortcuts));
        }
      } else if (fused)
        tickets[0] = submit_from(base, Input(fused_proj).subspan(split), 0);
      Vec y;
      if (kind == 'M') {
        if (fused)
          y = gdp<M, batch>(part + ".", x, g++, Input(fused_proj).first(split));
        else
          y = gdp<M, batch>(part + ".", x, g++);
      } else if (kind == '*') {
        if constexpr (batch || M == 4)
          y = attention_chunk<M>(part + ".", x, a, batch);
        else
          for (int m = 0; m < M; m++) {
            auto v = attention(part + ".", slice(x, m), a, position + m);
            y.insert(y.end(), v.begin(), v.end());
          }
        a++;
      } else {
        auto mlp = base + (kind == 'E' ? "shared_experts." : "ffn.ffn.");
        if constexpr (batch && M == large)
          y = bulk_ffn(mlp, x);
        else if (pinned_decode && cuts) {
          // Same host-defined activation cuts as bulk Prefill. Keep the
          // intermediate hidden vector on device between the two GEMVs.
          finite(x);
          quantize(x);
          put(x);
          y = finish_ffn<M>(mlp);
        } else {
          auto h = gemv<M>(mlp + "w1", std::move(x));
          for (auto &v : h)
            v = activation(v);
          y = gemv<M>(mlp + "w2", std::move(h));
        }
        if (kind == 'E') {
          if constexpr (multi) {
            auto r = collect_chunk<M>(base);
            for (int j = 0; j < M * D; j++)
              y[j] += r[j];
          } else
            for (int m = 0; m < M; m++) {
              auto r = collect(base, tickets[m], m);
              for (int j = 0; j < D; j++)
                y[m * D + j] += r[j];
            }
        }
      }
      const auto write = triple(conn + "writer.write_logit");
      const auto retention = triple(conn + "writer.discount.retention_logit");
      auto update = [&](int first, int last) {
        for (int m = first; m < last; m++)
          wide[m].write(Input(y).subspan(m * D, D), write, retention);
      };
      if constexpr (M == large)
        parallel_rows(update);
      else
        update(0, M);
      // Layer 1 mHC Stream 2 isolation. Skipped when --engram is absent.
      if (engram && i == 1)
        for (int m = 0; m < M; m++) {
          std::array<std::span<float>, 3> streams{
              wide[size_t(m)].streams[0], wide[size_t(m)].streams[1],
              wide[size_t(m)].streams[2]};
          engram->inject_with(
              std::span<const std::string_view>(engram_pieces.data(),
                                                size_t(m)),
              streams);
        }
    }
    if (engram)
      for (int m = 0; m < M; m++)
        engram->append(engram_pieces[size_t(m)]);
    if constexpr (M == 1)
      ++position;
    std::array<int, M> result{};
    if constexpr (batch) {
      use_wmma = false;
      position += M;
      if (logits) {
        auto h =
            normalized(wide.back(), triple("wide_residual_readout.read_logit"),
                       vectors.at("norm.weight"));
        auto scores = gemv("output", std::move(h));
        result.back() = sampler.active()
                            ? sampler.next(scores)
                            : int(std::max_element(scores.begin(), scores.end()) - scores.begin());
        require(result.back() >= 0);
      }
      return result;
    }
    if (!logits && !mtp)
      return result;
    Vec all;
    auto read = triple("wide_residual_readout.read_logit");
    for (int m = 0; m < M; m++) {
      // The target activation for MTP is the same normalized wide
      // readout consumed by the output head, including during KV seeding.
      auto &h = hidden[m];
      h = normalized(wide[m], read, vectors.at("norm.weight"));
      if (logits)
        all.insert(all.end(), h.begin(), h.end());
    }
    if (logits) {
      if (sampler.active()) {
        require(M == 1);
        auto scores = gemv("output", std::move(all));
        result.back() = sampler.next(scores);
        require(result.back() >= 0);
        return result;
      }
      auto best = head_argmax<M>(all);
      std::copy_n(best.begin(), M, result.begin());
    }
    return result;
  }
  template <int M> int consume(std::span<const int> ids) {
    std::array<int, M> block;
    std::copy_n(ids.begin(), M, block.begin());
    return forward<M, true>(block, ids.size() == M).back();
  }
  int prefill_prompt(std::span<const int> ids, bool serial) {
    bulk_prompt = !mtp && !serial && ids.size() >= large;
    int next = -1;
    while (position < int(ids.size())) {
      if (ids.size() >= 65536 && position % 8192 == 0)
        std::cerr << "prefill " << position << "/" << ids.size() << "\n";
      if (http::stopping)
        return -1;
      auto rest = ids.subspan(position);
      if (!mtp && !serial && rest.size() >= large)
        next = consume<large>(rest);
      else if (!mtp && !serial && rest.size() >= chunk)
        next = consume<chunk>(rest);
      else if (!mtp && !serial && rest.size() >= 4)
        next = consume<4>(rest);
      else {
        restore_history();
        next = forward<1>({rest.front()}, rest.size() == 1)[0];
        if (mtp && rest.size() > 1)
          draft(hidden[0], rest[1], position - 1, true);
      }
    }
    restore_history();
    pinned_decode = mtp || !serial;
    return next;
  }
  Vec draft(Vec h, int id, int pos, bool cache_only = false) {
    auto e = embed(id);
    rms(e, vectors.at("mtp_norm_e.weight"));
    rms(h, vectors.at("mtp_norm_h.weight"));
    e.insert(e.end(), h.begin(), h.end());
    auto x = gemv("mtp_linear", std::move(e));
    const std::string b = "mtp_layers.0.";
    auto shortcut = x, q = x;
    rms(shortcut, vectors.at(b + "shortcut_moe_pre_norm.weight"));
    rms(q, vectors.at(b + "attention_norm.weight"));
    if (cache_only) {
      auto kv = project(b + "attention.", {"wk", "wv"}, std::move(q), true);
      HIP(hipMemcpy(cache + (8 * dsa::top + pos) * 512, kv.data(),
                    512 * sizeof(float), hipMemcpyHostToDevice));
      return {};
    }
    auto ticket = submit(b, shortcut, 0);
    auto a = attention(b + "attention.", q, 8, pos);
    for (int j = 0; j < D; j++)
      x[j] += a[j];
    auto u = x;
    rms(u, vectors.at(b + "ffn_norm.weight"));
    u = gemv(b + "shared_experts.w1", std::move(u));
    for (auto &v : u)
      v = activation(v);
    u = gemv(b + "shared_experts.w2", std::move(u));
    auto r = collect(b, ticket, 0);
    for (int j = 0; j < D; j++)
      x[j] += u[j] + r[j];
    // Feed the final draft norm to both the head and the next step.
    // The next step applies its separate Megatron input norm_h.
    rms(x, vectors.at("mtp_norm.weight"));
    return x;
  }
  void verify(std::vector<int> &out, bool repeat) {
    std::array<int, 4> ids{out.back()};
    Vec h = hidden[0];
    for (int m = 0; m < 3; m++) {
      h = draft(std::move(h), ids[m], position - 1 + m);
      auto scores = gemv("output", h);
      ids[m + 1] =
          std::max_element(scores.begin(), scores.end()) - scores.begin();
    }
    proposed += 3;
    auto target = forward<4>(ids);
    int n = 0;
    do {
      out.push_back(target[n++]);
      if (n == 4 || out.back() != ids[n])
        break;
      ++accepted_by_depth[n - 1];
      accepted++;
    } while (repeat || out.back() != Tekken::eos);
    note_round(n);
    // KV is append-only. Rebuild only committed draft keys with target
    // activations. Later speculative keys are masked and overwritten on reuse.
    for (int m = 1; m < n; m++)
      draft(hidden[m - 1], ids[m], position - 1 + m, true);
    hidden[0] = hidden[n - 1];
    history.swap(pending[n - 1]);
    // The accepted row already lives in bank n; promote it by moving the
    // logical index. Rejected candidate banks are reused by the next round.
    live_slot = (live_slot + n) % 5;
    position += n;
  }
};
// Expert access frequency per routed layer, as produced by --record-experts
// and consumed by --expert-profile. The text form keeps the file reviewable
// and independent of the machine that recorded it.
using ExpertSets = std::map<std::string, std::array<bool, E>>;
static std::vector<std::string> expert_layer_keys(const std::string &pattern,
                                                 bool mtp) {
  std::vector<std::string> keys;
  for (int i = 1; i < 72; ++i)
    if (pattern[i] == 'E')
      keys.push_back("layers." + std::to_string(i - 1) + ".");
  if (mtp)
    keys.push_back("mtp_layers.0.");
  return keys;
}
using ExpertHits = std::map<std::string, std::array<uint64_t, E>>;
static ExpertHits read_expert_hits(const std::string &path) {
  std::ifstream in(path);
  require(bool(in));
  std::string magic;
  int version = 0;
  in >> magic >> version;
  require(magic == "uka-nano-expert-hits" && version == 1);
  ExpertHits hits;
  std::string key;
  while (in >> key) {
    auto &row = hits[key];
    for (int i = 0; i < E; ++i)
      require(bool(in >> row[i]));
  }
  return hits;
}
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
static std::string_view engram_piece(const void *context, int id) {
  return static_cast<const Tekken *>(context)->piece(id);
}
// ---- MTP depth cache identity (mtp_depth_cache.hpp) ----
// Everything a measured depth depends on is folded into one key, so a cache
// line can only match the run that produced it.
static uint64_t hash_file(const std::string &path, uint64_t h) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return h;
  std::string buf(1 << 20, '\0');
  while (in) {
    in.read(buf.data(), std::streamsize(buf.size()));
    h = nano::mtp_depth::hash_bytes(
        std::string_view(buf.data(), size_t(in.gcount())), h);
  }
  return h;
}
// The checkpoint: its path, the metadata a build reads, and every shard by
// name, size and mtime. A replaced or rebuilt checkpoint changes one of them.
static uint64_t mtp_cache_model_id(const std::string &dir) {
  namespace fs = std::filesystem;
  uint64_t h = nano::mtp_depth::hash_bytes(dir);
  for (const char *name : {"params.json", "config.json",
                          "quantization_config.json",
                          "model.safetensors.index.json"})
    h = hash_file((fs::path(dir) / name).string(), h);
  std::error_code ec;
  std::vector<fs::directory_entry> shards;
  for (const auto &e : fs::directory_iterator(dir, ec))
    if (e.path().extension() == ".safetensors")
      shards.push_back(e);
  std::sort(shards.begin(), shards.end(), [](const auto &a, const auto &b) {
    return a.path().filename() < b.path().filename();
  });
  for (const auto &e : shards) {
    h = nano::mtp_depth::hash_bytes(e.path().filename().string(), h);
    const auto size = fs::file_size(e.path(), ec);
    h = nano::mtp_depth::hash_bytes(
        std::to_string(ec ? 0 : size), h);
    const auto mtime = fs::last_write_time(e.path(), ec);
    h = nano::mtp_depth::hash_bytes(
        std::to_string(ec ? 0 : int64_t(mtime.time_since_epoch().count())), h);
  }
  return h;
}
// Both devices, by name and architecture: the same depth is not assumed to be
// the same choice on another card.
static uint64_t mtp_cache_gpu_id(const Exl3Model &model) {
  uint64_t h = 1469598103934665603ull;
  for (int d = 0; d < 2; ++d) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, model.gpu[d].id) != hipSuccess)
      return 0;
    h = nano::mtp_depth::hash_bytes(prop.name, h);
    h = nano::mtp_depth::hash_bytes(prop.gcnArchName, h);
  }
  return h;
}
// The running executable, so a rebuild invalidates every line.
static uint64_t mtp_cache_binary_id() {
  return hash_file("/proc/self/exe", 1469598103934665603ull);
}
// The EXL3-INT8 checkpoint has the same module layout, prompts and flags as
// the MXFP4 build, so the one-shot generator drives it through the same
// report format.
static int exl3_generate(const std::string &dir, int count,
                         std::span<char *> prompts, bool repeat, bool mtp,
                         bool auto_mtp, bool fixed, bool serial, int limit,
                         const std::string &profile,
                         const std::string &record,
                         const std::string &dump, EngramSidecar *engram,
                         hcp::Mode hcp_mode, int mtp_depth,
                         const uka::reasoning::Options &options,
                         const uka::SamplingParams &sampling,
                         const vision::Config &vision_config,
                         const std::vector<std::string> &image_paths) {
  auto start = Clock::now();
  Exl3Checkpoint ck(dir);
  ExpertHits hits;
  if (!profile.empty())
    hits = read_expert_hits(profile);
  Exl3Model model(ck, mtp, limit, hits.empty() ? nullptr : &hits, hcp_mode);
  // The depth is the deepest a round may run at. --mtp-auto lets the model
  // replace it with the depth the request measured (mtp_depth.hpp); --mtp keeps
  // exactly the configured shape.
  model.depth_max = model.depth = mtp_depth;
  model.auto_depth = auto_mtp;
  model.serial = serial;
  Tekken t(dir + "/tekken.json");
  // The engine has to know which id ends a turn, or a speculative block that
  // commits its end-of-sequence row mid-block keeps going: the rows after it
  // are real tokens nobody asked for. Fixed-count and --repeat-check runs keep
  // the length they were asked for.
  model.eos = Tekken::eos;
  if (engram)
    model.attach_engram(engram, {&t, engram_piece});
  model.gpu[0].sample();
  // A depth measured by an earlier launch is reused when the checkpoint, the
  // GPU, the binary, the prompt row count, the token budget and the hcp mode
  // all match (mtp_depth_cache.hpp). Only --mtp-auto consults it: a fixed depth
  // is a configured shape, not a measurement.
  const nano::mtp_depth::DepthCache depth_cache =
      auto_mtp ? nano::mtp_depth::DepthCache::from_env()
               : nano::mtp_depth::DepthCache{};
  const uint64_t cache_model =
      depth_cache.enabled() ? mtp_cache_model_id(dir) : 0;
  const uint64_t cache_gpu =
      depth_cache.enabled() ? mtp_cache_gpu_id(model) : 0;
  const uint64_t cache_binary =
      depth_cache.enabled() ? mtp_cache_binary_id() : 0;
  std::cout << "max_seq=" << limit << " hot=" << model.hot
            << " hot_total=" << model.hot_total;
  if (hits.size())
    std::cout << " expert_profile=" << profile;
  std::cout << std::endl;
  std::cout << "load_s=" << elapsed(start) << std::endl;
  require(model.gpu[0].peak <= 31 * GiB);
  if (record.size())
    model.record_hits = true;
  // --dump-logits is a comparison aid: it writes the head's rows so two runs
  // can be scored as distributions, and it is closed before the exit paths.
  if (!dump.empty()) {
    model.logit_dump = std::fopen(dump.c_str(), "wb");
    require(model.logit_dump != nullptr);
  }
  for (auto raw : prompts) {
    std::string prompt = raw;
    if (prompt == "-")
      prompt.assign(std::istreambuf_iterator<char>(std::cin), {});
    auto ids = t.cli_chat(prompt, options);
    std::vector<uka::VisionInjection> injections;
    if (!image_paths.empty()) {
      auto inst = std::find(ids.begin(), ids.end(), 3);
      require(inst != ids.end());
      std::vector<vision::Image> images;
      for (const auto &path : image_paths)
        images.push_back(vision::file(size_t(inst - ids.begin()) + 1, path));
      injections = vision::prepare(vision_config, ids, std::move(images), limit - count + 1);
    }
    require(ids.size() + count - 1 <= size_t(limit));
    std::cout << "prompt_tokens=" << ids.size() << std::endl;
    std::cout << "prompt=" << raw << " ids=";
    for (int id : ids)
      std::cout << id << ',';
    std::cout << std::endl;
    std::vector<int> first;
    // The cache is keyed per request: the depth a 1,911-row prompt measured is
    // not offered to a 27-row one.
    nano::mtp_depth::DepthCacheKey cache_key{};
    int cached_depth = -1;
    if (depth_cache.enabled()) {
      cache_key = {cache_model, cache_gpu, cache_binary, int(ids.size()), count,
                   int(hcp_mode)};
      cached_depth = depth_cache.lookup(cache_key);
    }
    if (auto_mtp) {
      std::cout << "depth_cache="
                << (!depth_cache.enabled() ? "off"
                    : cached_depth >= 0     ? "hit"
                                            : "miss");
      if (cached_depth >= 0)
        std::cout << '(' << cached_depth << ')';
      std::cout << std::endl;
    }
    for (int run = 0; run <= repeat; run++) {
      model.reset();
      model.sampler.reset(sampling, ids);
      auto begin = Clock::now();
#ifdef UKA_NATIVE_PROCESS
      const bool prefill_profile =
          std::getenv("UKA_NATIVE_PREFILL_PROFILE") != nullptr;
      if (prefill_profile)
        uka_native_perf_reset();
#endif
      int next = injections.empty() ? model.prefill(ids)
                                    : model.prefill_images(ids, injections);
      auto prefill = elapsed(begin);
      std::vector<int> out{next};
#ifdef UKA_NATIVE_PROCESS
      if (prefill_profile)
        uka_native_perf_dump(int(ids.size()));
      uka_native_perf_reset();
#endif
      auto decoding = Clock::now();
      // UKA_ITL records the per-token interval of the decode, which a mean
      // decode_tps hides: a step that commits four rows is one interval but
      // four tokens, so each step is divided by the rows it committed. Off by
      // default, and it only prints.
      const bool want_itl = std::getenv("UKA_ITL") != nullptr;
      std::vector<double> itl;
      auto last_step = Clock::now();
      size_t last_rows = out.size();
      // The depth policy is armed per request: the probes only pay for
      // themselves when the answer is long enough to use what they learn. A
      // cached decision starts the request at the measured depth instead.
      if (auto_mtp)
        model.arm_depth(count - 1, cached_depth);
      while (int(out.size()) < count &&
             (fixed || repeat || out.back() != Tekken::eos)) {
        // 0 means the next step is Plain: MTP is off, the answer is too short
        // for the scheduled depth, or the measurement chose Plain.
        const int d = mtp ? model.next_depth(count - int(out.size())) : 0;
        if (d > 0)
          model.verify(out, repeat || fixed, count - int(out.size()));
        else
          model.plain_step(out, count - int(out.size()), repeat || fixed);
        if (want_itl) {
          auto now = Clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(now - last_step).count();
          const size_t rows = out.size() - last_rows;
          for (size_t r = 0; r < rows; r++)
            itl.push_back(ms / double(rows));
          last_step = now;
          last_rows = out.size();
        }
      }
      auto decode = elapsed(decoding);
      // Keep a decision this run measured. A request that adopted a cached depth
      // has nothing new to say, and one that never decided (too short for the
      // probes) has no answer to keep.
      if (auto_mtp && cached_depth < 0 && model.depth_policy.decided())
        depth_cache.store(cache_key, model.chosen_depth());
#ifdef UKA_NATIVE_PROCESS
      // Close the native perf window with the token count: the counters are
      // reset at the start of the decode, so this dump is the decode only and
      // its per-token figures are the ones a report can quote.
      uka_native_perf_dump(int(out.size()));
#endif
      // Join the expert passes with the job counts their routers published, so
      // the weight bytes line up with the per-dispatch table above. No-op
      // unless UKA_NATIVE_KERNEL_BYTES is set.
      model.dump_moe_bytes();
      auto end = std::find(out.begin(), out.end(), Tekken::eos);
      std::cout << "run=" << run << " ttft_s=" << prefill
                << " prefill_tps=" << ids.size() / prefill << " decode_tps="
                << (out.size() > 1 ? (out.size() - 1) / decode : 0)
                << " accepted=" << model.accepted
                << " proposed=" << model.proposed;
      if (mtp)
        std::cout << " accepted_by_depth=" << model.accepted_by_depth[0] << ','
                  << model.accepted_by_depth[1] << ','
                  << model.accepted_by_depth[2]
                  << " rounds=" << model.rounds
                  << " plain_steps=" << model.plain
                  << " mtp_depth=" << model.chosen_depth();
      if (mtp && auto_mtp)
        std::cout << ' ' << model.depth_status();
      if (want_itl && !itl.empty()) {
        std::vector<double> s_itl = itl;
        std::sort(s_itl.begin(), s_itl.end());
        auto q = [&](double f) {
          return s_itl[std::min(s_itl.size() - 1, size_t(f * s_itl.size()))];
        };
        std::cout << " itl_ms=" << q(0.50) << '/' << q(0.95) << '/' << q(0.99)
                  << " itl_n=" << s_itl.size();
      }
      std::cout << " visible_tokens=" << (end - out.begin())
                << " finish=" << (end == out.end() ? "length" : "eos");
      if (hcp_mode != hcp::Mode::Off || model.hcp_prompt_done)
        std::cout << " hcp=" << model.hcp_status();
      std::cout << "\n"
                << t.decode(std::span(out.begin(), end), true) << "\nids=";
      for (int id : out)
        std::cout << id << ',';
      std::cout << std::endl;
      if (!run)
        first = out;
      else {
        require(first == out && int(out.size()) == count);
        std::cout << "matched=" << count << std::endl;
      }
      for (auto &g : model.gpu) {
        g.sample();
        if (g.id == g.primary)
          require(g.peak <= 31 * GiB);
        std::cout << "device=" << g.id << " arena_GiB=" << double(g.total) / GiB
                  << " sampled_used_peak_GiB=" << double(g.peak) / GiB
                  << std::endl;
      }
      model.gpu[0].select();
      model.current = 0;
    }
  }
  if (record.size()) {
    std::ofstream file(record);
    require(bool(file));
    file << "uka-nano-expert-hits 1\n";
    for (auto &layer : expert_layer_keys(model.pattern, mtp)) {
      file << layer;
      auto it = model.hits.find(layer);
      for (int i = 0; i < E; ++i)
        file << ' ' << (it == model.hits.end() ? 0 : it->second[size_t(i)]);
      file << '\n';
    }
    std::cout << "expert_profile=" << record << std::endl;
  }
  if (model.logit_dump)
    std::fclose(model.logit_dump);
  return 0;
}
// Expert access frequency per routed layer, as produced by --record-experts
// and consumed by --expert-profile. The text form keeps the file reviewable
// and independent of the machine that recorded it.
static ExpertSets load_expert_profile(const std::string &path,
                                      const std::string &pattern, bool mtp,
                                      int hot) {
  auto hits = read_expert_hits(path);
  ExpertSets sets;
  for (const auto &layer : expert_layer_keys(pattern, mtp)) {
    std::array<bool, E> set{};
    if (auto it = hits.find(layer); it != hits.end()) {
      // Descending hits, ascending ID on ties: the same order the loader
      // reports, so a profile replays identically.
      std::array<int, E> order;
      for (int i = 0; i < E; ++i)
        order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return it->second[a] > it->second[b];
      });
      for (int i = 0; i < hot; ++i)
        set[order[i]] = true;
    } else
      for (int i = 0; i < hot; ++i)
        set[i] = true;
    sets[layer] = set;
  }
  return sets;
}
int main(int argc, char **argv) try {
  const auto exe = std::filesystem::path(argv[0]).filename();
  const bool server_alias = exe == "uka-nano-serve" || exe == "uka-nano-serve-native";
  if (argc < (server_alias ? 2 : 3)) {
    std::cerr << "usage: uka-nano-generate DIR COUNT PROMPT... "
                 "[--mtp|--no-mtp] [--repeat-check] [--serial-prefill] "
                 "[--fixed-count] [--max-seq N] [--mtp-auto] "
                 "[--expert-profile=PATH] [--record-experts=PATH] "
                 "[--dump-logits=PATH] [--image FILE] [--vision-model DIR] "
                 "[--engram PATH --engram-adapter PATH] "
                 "[--engram-tau F] [--engram-alpha F] [--engram-shuffled] "
                 "[--hcp=off|probe|dispatch|auto]  (default dispatch: the "
                 "8060S carries the routed experts; off when the probe fails)\n"
                 "uka-nano --serve DIR [--port "
                 "N] [--max-seq N] [--hcp=off|probe|dispatch|auto] "
                 "[--vision-model DIR] [--reuse-prefix] (one trusted client only) "
                 "[--mtp-auto] (--mtp-auto is off by default and re-decides "
                 "the depth for every request)\n";
    return 2;
  }
  int limit = dsa::top;
  std::string engram_path, engram_adapter_path;
  float engram_tau = 0.05f, engram_alpha = 0.80f;
  bool engram_shuffled = false;
  uint64_t engram_offset = 0;
  uint32_t engram_rows = 0, engram_dim = 0;
  bool serving = server_alias || std::string(argv[1]) == "--serve";
  const int model_arg = serving && !server_alias ? 2 : 1;
  vision::Config vision_config{argv[model_arg], {}};
  std::vector<std::string> image_paths;
  int port = 18080;
  // Serving accepts the depth policy as an opt-in: without --mtp-auto the
  // served engine is the Plain forward<1> path it has always been. The shape
  // the policy starts from is the same --mtp-depth the generator takes.
  bool serve_mtp = false, reuse_prefix = false;
  int serve_depth = 3;
  // The control plane is a per-run choice in every mode, `--serve` included:
  // an explicit flag wins, then the environment, then dispatch.
  // dispatch is the default because the two-card plane is the measured fast
  // path on this machine; admission is fail-closed, so an absent or unusable
  // 8060S leaves the supervisor inactive and the run on the host path.
  // --hcp=auto still measures Plain and MTP in chronological ABBA order and
  // keeps the host path unless dispatch wins by a sign-test margin.
  hcp::Mode hcp_mode = hcp::nano_default;
  bool hcp_cli = false;
  uka::reasoning::Options options;
  uka::SamplingParams sampling;
  int dest = model_arg + 1;
  for (int i = dest; i < argc; i++) {
    std::string option = argv[i];
    const auto name = option.substr(0, option.find('='));
    if (name == "--image" || name == "--vision-model") {
      require(name != option || ++i < argc);
      std::string value = name == option ? argv[i] : option.substr(name.size() + 1);
      require(!value.empty());
      if (name == "--image") {
        require(!serving);
        image_paths.push_back(value);
      } else {
        require(vision_config.weights.empty());
        vision_config.weights = value;
      }
    } else if (uka::sampling::option(name)) {
      const bool pair = name == option;
      require(!pair || ++i < argc);
      require(uka::sampling::set_option(sampling, name, pair ? argv[i] : option.substr(name.size() + 1)));
    } else if (option == "--reasoning-effort") {
      require(!serving && ++i < argc && !options.effort);
      options.effort = argv[i];
    } else if (option == "--max-seq") {
      require(++i < argc);
      size_t used;
      limit = std::stoi(argv[i], &used);
      require(used == std::string(argv[i]).size() && limit > 0 &&
              limit <= 1048576);
    } else if (serving && option == "--port") {
      require(++i < argc);
      size_t used;
      port = std::stoi(argv[i], &used);
      require(used == std::string(argv[i]).size() && port > 0 && port <= 65535);
    } else if (serving && option.rfind("--hcp=", 0) == 0) {
      bool ok = true;
      hcp_mode = hcp::parse_mode(option.substr(6), ok);
      if (!ok)
        throw std::invalid_argument("--hcp takes off|probe|dispatch|auto");
      hcp_cli = true;
    } else if (serving && option == "--reuse-prefix") {
      reuse_prefix = true;
    } else if (serving && option == "--mtp-auto") {
      serve_mtp = true;
    } else if (serving && option.rfind("--mtp-depth=", 0) == 0) {
      serve_depth = std::stoi(option.substr(12));
      if (serve_depth != 1 && serve_depth != 3)
        throw std::invalid_argument("--mtp-depth takes 1 or 3");
    } else if (serving)
      // Everything else is a leftover option from the generator's argv. Reject
      // it by name here instead of letting it break the argv shape later with
      // a message that says nothing about what was wrong.
      throw std::invalid_argument(
          "--serve takes DIR [--port N] [--max-seq N] [--vision-model DIR] "
          "[--hcp=off|probe|dispatch|auto] [--mtp-auto] "
          "[--mtp-depth=1|3] [--reuse-prefix]; got " +
          option);
    else
      argv[dest++] = argv[i];
  }
  argc = dest;
  if (serving && !hcp_cli)
    if (const char *e = std::getenv("UKA_HCP")) {
      bool ok = true;
      hcp_mode = hcp::parse_mode(e, ok);
      if (!ok)
        throw std::invalid_argument("UKA_HCP takes off|probe|dispatch|auto");
    }
  if (serving) {
    require(argc == model_arg + 1);
    std::string dir = argv[model_arg];
    Tekken t(dir + "/tekken.json");
    // The EXL3-INT8 checkpoint keeps its projections in the trellis format, so
    // the server runs the trellis engine. Past dsa::top the model owns the FP8
    // long-context cache and selects the top-k causal keys per row.
    if (detect_format(dir) == Exl3Format::Exl3Int8) {
      int capacity = limit;
      Exl3Checkpoint ck(dir);
      // The MTP draft layer is loaded only when the policy was asked for: a
      // served run that does not opt in keeps the Plain path and its memory.
      Exl3Model model(ck, serve_mtp, capacity, nullptr, hcp_mode);
      model.eos = Tekken::eos;
      model.depth_max = model.depth = serve_depth;
      model.auto_depth = serve_mtp;
      if (reuse_prefix) {
        model.enable_prefix_reuse();
        std::cout << "prefix reuse enabled for one trusted client" << std::endl;
      }
      model.gpu[0].sample();
      std::cout << "max_seq=" << capacity << " hot=" << model.hot
                << " mtp=" << (serve_mtp ? "auto" : "off")
                << " hcp=" << model.hcp_status()
                << " peak_GiB=" << double(model.gpu[0].peak) / GiB << std::endl;
      require(model.gpu[0].peak <= 31 * GiB);
      return http::serve(model, t, port, sampling, &vision_config);
    }
    if (reuse_prefix)
      throw std::invalid_argument(
          "--serve --reuse-prefix needs the EXL3-INT8 checkpoint");
    // The MXFP4 engine has no draft layer, so the policy cannot be served
    // there. Say so by name instead of silently ignoring the flag.
    if (serve_mtp)
      throw std::invalid_argument(
          "--serve --mtp-auto needs the EXL3-INT8 checkpoint");
    Checkpoint ck(dir);
    require(limit <= int(ck.cfg.context));
    Model model(ck, false, limit);
    model.gpu[0].sample();
    std::cout << "max_seq=" << limit << " hot=" << model.hot
              << " peak_GiB=" << double(model.gpu[0].peak) / GiB << std::endl;
    require(model.gpu[0].peak <= 31 * GiB);
    return http::serve(model, t, port, sampling);
  }
  require(argc >= 4);
  int count = std::stoi(argv[2]);
  bool repeat = false, mtp = false, serial = false, fixed = false,
       auto_mtp = false;
  // The deepest depth a speculative round may draft, 0 to 3. --mtp-auto is what
  // turns the depth into a measured choice; this is the shape it starts from.
  int mtp_depth = 3;
  std::string profile, record, dump;
  auto engram_pair = [](const std::string &s) {
    return s == "--engram" || s == "--engram-adapter" ||
           s == "--engram-tau" || s == "--engram-alpha" ||
           s == "--engram-offset" || s == "--engram-rows" ||
           s == "--engram-dim";
  };
  while (argc > 3) {
    std::string option = argv[argc - 1];
    // Two-token engram options put their value last, so the pair is consumed
    // from the tail before the single-token option dispatch. At least one
    // prompt must remain at argv[3..argc-3].
    if (argc >= 6 && engram_pair(argv[argc - 2])) {
      const std::string name = argv[argc - 2];
      const std::string value = option;
      if (name == "--engram")
        engram_path = value;
      else if (name == "--engram-adapter")
        engram_adapter_path = value;
      else {
        size_t used = 0;
        if (name == "--engram-tau" || name == "--engram-alpha") {
          const float parsed = std::stof(value, &used);
          require(used == value.size() && std::isfinite(parsed) &&
                  parsed >= 0.f);
          if (name == "--engram-tau")
            engram_tau = parsed;
          else
            engram_alpha = parsed;
        } else {
          require(!value.empty() && value[0] != '-');
          const unsigned long long parsed = std::stoull(value, &used);
          require(used == value.size());
          require(name == "--engram-offset" || parsed <= 0xffffffffull);
          if (name == "--engram-offset")
            engram_offset = uint64_t(parsed);
          else if (name == "--engram-rows")
            engram_rows = uint32_t(parsed);
          else
            engram_dim = uint32_t(parsed);
        }
      }
      argc -= 2;
      continue;
    }
    if (option.rfind("--hcp=", 0) == 0) {
      bool ok = true;
      hcp_mode = hcp::parse_mode(option.substr(6), ok);
      if (!ok)
        throw std::invalid_argument("--hcp takes off|probe|dispatch|auto");
      // An explicit flag is the operator's decision, so the environment cannot
      // override it: `--hcp=off` with UKA_HCP=dispatch has to stay off.
      hcp_cli = true;
    } else if (option == "--repeat-check")
      repeat = true;
    else if (option == "--serial-prefill")
      serial = true;
    else if (option == "--fixed-count")
      fixed = true;
    else if (option == "--mtp-auto")
      mtp = auto_mtp = true;
    else if (option.rfind("--mtp-depth=", 0) == 0) {
      mtp_depth = std::stoi(option.substr(12));
      // A Verify block is 2 or 4 rows wide: those are the shapes the kernels
      // run, so those are the depths a round can take.
      if (mtp_depth != 1 && mtp_depth != 3)
        throw std::invalid_argument("--mtp-depth takes 1 or 3");
    }
    else if (option.rfind("--expert-profile=", 0) == 0)
      profile = option.substr(17);
    else if (option.rfind("--record-experts=", 0) == 0)
      record = option.substr(17);
    else if (option.rfind("--dump-logits=", 0) == 0)
      dump = option.substr(14);
    else if (option == "--mtp")
      mtp = true;
    else if (option == "--no-mtp")
      mtp = false;
    else if (option == "--engram-shuffled")
      engram_shuffled = true;
    else
      break;
    --argc;
  }
  require(count > 0 && count <= limit && argc > 3);
  if (!sampling.plain_argmax()) {
    mtp = auto_mtp = false;
    mtp_depth = 3;
  }
  require(engram_path.empty() || !mtp);
  if (!hcp_cli)
    if (const char *e = std::getenv("UKA_HCP")) {
      bool ok = true;
      auto m = hcp::parse_mode(e, ok);
      if (!ok)
        throw std::invalid_argument("UKA_HCP takes off|probe|dispatch|auto");
      hcp_mode = m;
    }
  std::unique_ptr<EngramSidecar> engram;
  if (!engram_path.empty()) {
    require(!engram_adapter_path.empty());
    auto adapter = EngramAdapter::load(engram_adapter_path);
    const uint32_t dim = engram_dim ? engram_dim : adapter.donor_dim;
    uint32_t rows = engram_rows;
    if (rows == 0) {
      struct stat st {};
      require(::stat(engram_path.c_str(), &st) == 0 && st.st_size >= 0);
      const uint64_t file_size = uint64_t(st.st_size);
      require(engram_offset <= file_size &&
              dim % uint32_t(engram_block) == 0);
      const size_t row_bytes =
          size_t(dim / uint32_t(engram_block)) * engram_block_bytes;
      require(row_bytes > 0 && (file_size - engram_offset) % row_bytes == 0);
      const uint64_t inferred = (file_size - engram_offset) / row_bytes;
      require(inferred > 0 && inferred <= 0xffffffffull);
      rows = uint32_t(inferred);
    }
    EngramTableConfig table_config{engram_path, engram_offset, rows, dim,
                                   engram_shuffled};
    engram = std::make_unique<EngramSidecar>(
        EngramTable(table_config), std::move(adapter),
        EngramOptions{engram_tau, engram_alpha, engram_shuffled});
  }
  auto start = Clock::now();
  if (detect_format(argv[1]) == Exl3Format::Exl3Int8) {
    return exl3_generate(argv[1], count, std::span<char *>(argv + 3, argc - 3),
                         repeat, mtp, auto_mtp, fixed, serial, limit, profile,
                         record, dump, engram.get(), hcp_mode, mtp_depth, options, sampling,
                         vision_config, image_paths);
  }
  if (!image_paths.empty())
    throw std::invalid_argument("--image requires EXL3-INT8");
  // The depth is a property of the EXL3 draft layer this path runs; the other
  // checkpoint format has one fixed shape, so asking for another is a mistake
  // rather than something to ignore.
  if (mtp_depth != 3)
    throw std::invalid_argument(
        "--mtp-depth is only available on the EXL3-INT8 path");
  if (!dump.empty())
    throw std::invalid_argument(
        "--dump-logits is only available on the EXL3-INT8 path");
  Tekken t(std::string(argv[1]) + "/tekken.json");
  Checkpoint ck(argv[1], mtp);
  require(!mtp || !ck.cfg.draft_fp8);
  require(limit <= int(ck.cfg.context) && (!mtp || limit <= dsa::top));
  ExpertSets placement;
  if (!profile.empty())
    placement = load_expert_profile(profile, ck.cfg.pattern, mtp,
                                    LongCache::slots(limit));
  Model model(ck, mtp, limit, placement.empty() ? nullptr : &placement);
  if (engram)
    model.attach_engram(engram.get(), {&t, engram_piece});
  if (record.size())
    model.record_hits = true;
  std::cout << "max_seq=" << limit << " hot=" << model.hot;
  if (placement.size())
    std::cout << " expert_profile=" << profile;
  std::cout << std::endl;
  std::cout << "load_s=" << elapsed(start) << std::endl;
  for (int i = 3; i < argc; i++) {
    std::string prompt = argv[i];
    if (prompt == "-")
      prompt.assign(std::istreambuf_iterator<char>(std::cin), {});
    auto ids = t.cli_chat(prompt, options);
    require(ids.size() + count - 1 <= size_t(limit));
    std::cout << "prompt_tokens=" << ids.size() << std::endl;
    std::cout << "prompt=" << argv[i] << " ids=";
    for (int id : ids)
      std::cout << id << ',';
    std::cout << std::endl;
    std::vector<int> first;
    for (int run = 0; run <= repeat; run++) {
      model.reset();
      model.sampler.reset(sampling, ids);
      auto begin = Clock::now();
      int next = model.prefill_prompt(ids, serial);
      auto prefill = elapsed(begin);
      std::vector<int> out{next};
#ifdef UKA_NATIVE_PROCESS
      uka_native_perf_reset();
#endif
      auto decoding = Clock::now();
      // UKA_ITL records the per-token interval of the decode, which a mean
      // decode_tps hides: a step that commits four rows is one interval but
      // four tokens, so each step is divided by the rows it committed. Off by
      // default, and it only prints.
      const bool want_itl = std::getenv("UKA_ITL") != nullptr;
      std::vector<double> itl;
      auto last_step = Clock::now();
      size_t last_rows = out.size();
      // Drafts only pay off while the recent rounds still commit rows, so
      // --mtp-auto follows the measured rate instead of a fixed choice.
      int speculative = 0, plain = 0;
      while (int(out.size()) < count &&
             (fixed || repeat || out.back() != Tekken::eos)) {
        bool draft_rows = mtp && count - int(out.size()) >= 4 &&
                          (!auto_mtp || model.want_mtp());
        if (draft_rows) {
          model.verify(out, repeat || fixed);
          ++speculative;
        } else {
          out.push_back(model.forward<1>({out.back()})[0]);
          ++plain;
        }
        if (want_itl) {
          auto now = Clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(now - last_step).count();
          const size_t rows = out.size() - last_rows;
          for (size_t r = 0; r < rows; r++)
            itl.push_back(ms / double(rows));
          last_step = now;
          last_rows = out.size();
        }
      }
      auto decode = elapsed(decoding);
#ifdef UKA_NATIVE_PROCESS
      // Close the native perf window with the token count: the counters are
      // reset at the start of the decode, so this dump is the decode only and
      // its per-token figures are the ones a report can quote.
      uka_native_perf_dump(int(out.size()));
#endif
      auto end = std::find(out.begin(), out.end(), Tekken::eos);
      std::cout << "run=" << run << " ttft_s=" << prefill
                << " prefill_tps=" << ids.size() / prefill << " decode_tps="
                << (out.size() > 1 ? (out.size() - 1) / decode : 0)
                << " accepted=" << model.accepted
                << " proposed=" << model.proposed;
      if (mtp)
        std::cout << " accepted_by_depth=" << model.accepted_by_depth[0] << ','
                  << model.accepted_by_depth[1] << ','
                  << model.accepted_by_depth[2] << " rounds=" << speculative
                  << " plain_steps=" << plain;
      if (want_itl && !itl.empty()) {
        std::vector<double> s_itl = itl;
        std::sort(s_itl.begin(), s_itl.end());
        auto q = [&](double f) {
          return s_itl[std::min(s_itl.size() - 1, size_t(f * s_itl.size()))];
        };
        std::cout << " itl_ms=" << q(0.50) << '/' << q(0.95) << '/' << q(0.99)
                  << " itl_n=" << s_itl.size();
      }
      if (record.size()) {
        // The recorded stream is only useful if the hottest experts of each
        // layer can carry most of the accesses, so report that share.
        auto hits = model.expert_hits;
        std::ofstream file(record);
        require(bool(file));
        file << "uka-nano-expert-hits 1\n";
        uint64_t captured = 0, total = 0;
        for (const auto &layer : expert_layer_keys(ck.cfg.pattern, mtp)) {
          file << layer;
          auto it = hits.find(layer);
          std::array<uint64_t, E> row{};
          if (it != hits.end())
            row = it->second;
          for (int i = 0; i < E; ++i)
            file << ' ' << row[i];
          file << '\n';
          std::array<uint64_t, E> ranked = row;
          std::sort(ranked.begin(), ranked.end(), std::greater<uint64_t>());
          for (int i = 0; i < E; ++i) {
            total += row[i];
            if (i < model.hot)
              captured += ranked[i];
          }
        }
        std::cout << "expert_profile=" << record << " layers="
                  << expert_layer_keys(ck.cfg.pattern, mtp).size()
                  << " hot=" << model.hot << " captured="
                  << (total ? double(captured) / total : 0)
                  << " accesses=" << total << std::endl;
      }
      std::cout << " visible_tokens=" << (end - out.begin())
                << " finish=" << (end == out.end() ? "length" : "eos") << "\n"
                << t.decode(std::span(out.begin(), end), true) << "\nids=";
      for (int id : out)
        std::cout << id << ',';
      std::cout << std::endl;
      if (!run)
        first = out;
      else {
        require(first == out && int(out.size()) == count);
        std::cout << "matched=" << count << std::endl;
      }
      for (auto &g : model.gpu) {
        g.sample();
        if (g.id == g.primary)
          require(g.peak <= 31 * GiB);
        std::cout << "device=" << g.id << " arena_GiB=" << double(g.total) / GiB
                  << " sampled_used_peak_GiB=" << double(g.peak) / GiB
                  << std::endl;
      }
      model.gpu[0].select();
    }
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
