#include "long_mqa.hpp"
#include "prefill.hpp"
#include "serve.hpp"

struct Model : PrefillDevice {
  std::string pattern;
  std::array<Conv4, 32> history;
  std::array<Vec, 32> filters;
  static constexpr int stride = H * V * K;
  static constexpr int state_size = 32 * stride;
  float *state, *cache;
  std::array<std::array<Conv4, 32>, 4> pending;
  std::array<Vec, 4> hidden;
  bool mtp;
  int proposed = 0, accepted = 0;
  Token *token;
  int position = 0;
  LongCache sparse{};
  int limit;
  explicit Model(Checkpoint &ck, bool enabled, int capacity)
      : PrefillDevice(ck, enabled, LongCache::slots(capacity)),
        pattern(ck.cfg.pattern), mtp(enabled), limit(capacity) {
    state = (float *)gpu[0].alloc(state_size * (mtp ? 5 : 1) * 4);
    if (limit > dsa::top)
      sparse.init(gpu[0], limit);
    else
      cache = (float *)gpu[0].alloc((8 + mtp) * dsa::top * 512 * 4);
    token = (Token *)gpu[0].alloc(chunk * sizeof(Token));
    require(gpu[0].total <= 31 * GiB);
  }
  void reset() {
    HIP(hipMemset(state, 0, 32 * H * V * K * 4));
    for (auto &c : history)
      std::fill(c.history.begin(), c.history.end(), 0);
    position = proposed = accepted = 0;
  }
  Triple triple(const std::string &key) {
    auto &x = vectors.at(key);
    return {x[0], x[1], x[2]};
  }
  // Upload each block once for the six GDP projections. The output layout
  // is projection-major, then position-major within each projection.
  template <int M, bool batch>
  Vec gdp(const std::string &base, const Vec &x, int layer) {
    auto proj =
        project<M>(base, {"wq", "wk", "wv", "w_beta", "w_decay", "wo_gate"}, x);
    auto &taps = filters[layer];
    if (taps.empty()) {
      taps.reserve(4 * Conv4::width);
      for (std::string c : {"q", "k", "v"}) {
        auto &w = vectors.at(base + c + "_conv1d.weight");
        taps.insert(taps.end(), w.begin(), w.end());
      }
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
      HIP(hipMemcpy(token, &t, sizeof(t), hipMemcpyHostToDevice));
      auto s = state + layer * stride + m * state_size;
      recurrent<<<H, 1024>>>(token, s, M == 1 ? s : s + state_size,
                             output + m * H * V);
      HIP(hipGetLastError());
    }
    if constexpr (batch) {
      HIP(hipMemcpy(token, prepared.data(), M * sizeof(Token),
                    hipMemcpyHostToDevice));
      auto s = state + layer * stride;
      for (int m = 0; m < M; m++) {
        recurrent<<<H, 1024>>>(token + m, s, s, output + m * H * V);
        HIP(hipGetLastError());
      }
    }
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
    HIP(hipMemcpy(kv + pos * 512, k.data(), 512 * 4, hipMemcpyHostToDevice));
    put(Input(qkv).first(4096));
    short_mqa<<<16, 256>>>(input, kv, pos + 1, output);
    HIP(hipGetLastError());
    Vec y(4096);
    HIP(hipMemcpy(y.data(), output, y.size() * 4, hipMemcpyDeviceToHost));
    return gemv(base + "wo", std::move(y));
  }
  template <int M>
  Vec attention_chunk(const std::string &base, const Vec &x, int layer) {
    if (limit > dsa::top)
      return sparse.attend<M>(*this, base, x, layer, position, limit);
    auto qkv = project<M>(base, {"wq", "wk", "wv"}, x, true);
    Vec k(M * 512);
    for (int m = 0; m < M; m++) {
      std::copy_n(qkv.data() + M * 4096 + m * 256, 256, k.data() + m * 512);
      std::copy_n(qkv.data() + M * 4352 + m * 256, 256,
                  k.data() + m * 512 + 256);
    }
    quantize(k, 128);
    auto kv = cache + layer * dsa::top * 512;
    HIP(hipMemcpy(kv + position * 512, k.data(), k.size() * sizeof(float),
                  hipMemcpyHostToDevice));
    put(Input(qkv).first(M * 4096));
    short_mqa<<<dim3(16, M), 256>>>(input, kv, position + 1, output);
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
    for (auto id : ids)
      wide.emplace_back(embed(id));
    // The shortcut reads the pre-attention residual. Its independent
    // streams can run through the mixer and the shared MLP.
    std::array<Ticket, M> tickets{};
    int g = 0, a = 0;
    for (int i = 0; i < 72; i++) {
      char kind = pattern[i];
      auto base = "layers." + std::to_string(i - (kind == 'E')) + ".";
      bool mixer = kind == 'M' || kind == '*';
      auto part = base + (mixer ? "attention" : "ffn");
      auto conn = part + "_connection.";
      Vec x, shortcuts;
      for (int m = 0; m < M; m++) {
        auto v = normalized(wide[m], triple(conn + "reader.read_logit"),
                            vectors.at(part + "_norm.weight"));
        x.insert(x.end(), v.begin(), v.end());
        if (mixer && pattern[i + 1] == 'E') {
          auto shortcut = normalized(
              wide[m], triple(base + "shortcut_moe_reader.read_logit"),
              vectors.at(base + "shortcut_moe_pre_norm.weight"));
          if constexpr (batch)
            shortcuts.insert(shortcuts.end(), shortcut.begin(), shortcut.end());
          else
            tickets[m] = submit(base, shortcut, m);
        }
      }
      if constexpr (batch)
        if (!shortcuts.empty())
          submit_chunk<M>(base, std::move(shortcuts));
      Vec y;
      if (kind == 'M')
        y = gdp<M, batch>(part + ".", x, g++);
      else if (kind == '*') {
        if constexpr (batch)
          y = attention_chunk<M>(part + ".", x, a);
        else
          for (int m = 0; m < M; m++) {
            auto v = attention(part + ".", slice(x, m), a, position + m);
            y.insert(y.end(), v.begin(), v.end());
          }
        a++;
      } else {
        auto mlp = base + (kind == 'E' ? "shared_experts." : "ffn.ffn.");
        auto h = gemv<M>(mlp + "w1", std::move(x));
        for (auto &v : h)
          v = activation(v);
        y = gemv<M>(mlp + "w2", std::move(h));
        if (kind == 'E') {
          if constexpr (batch) {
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
      for (int m = 0; m < M; m++)
        wide[m].write(Input(y).subspan(m * D, D),
                      triple(conn + "writer.write_logit"),
                      triple(conn + "writer.discount.retention_logit"));
    }
    if constexpr (M == 1)
      ++position;
    std::array<int, M> result{};
    if constexpr (batch) {
      position += M;
      if (logits) {
        auto h =
            normalized(wide.back(), triple("wide_residual_readout.read_logit"),
                       vectors.at("norm.weight"));
        auto scores = gemv("output", std::move(h));
        result.back() =
            std::max_element(scores.begin(), scores.end()) - scores.begin();
      }
      return result;
    }
    if (!logits && !mtp)
      return result;
    Vec all;
    auto read = triple("wide_residual_readout.read_logit");
    for (int m = 0; m < M; m++) {
      auto &h = hidden[m];
      h = read_streams(wide[m], read);
      if (logits) {
        auto v = h;
        rms(v, vectors.at("norm.weight"));
        all.insert(all.end(), v.begin(), v.end());
      }
    }
    if (logits) {
      auto scores = gemv<M>("output", std::move(all));
      for (int m = 0; m < M; m++) {
        auto first = scores.begin() + m * 262144;
        result[m] = std::max_element(first, first + 262144) - first;
      }
    }
    return result;
  }
  template <int M> int consume(std::span<const int> ids) {
    std::array<int, M> block;
    std::copy_n(ids.begin(), M, block.begin());
    return forward<M, true>(block, ids.size() == M).back();
  }
  int prefill_prompt(std::span<const int> ids, bool serial) {
    int next = -1;
    while (position < int(ids.size())) {
      if (ids.size() >= 65536 && position % 8192 == 0)
        std::cerr << "prefill " << position << "/" << ids.size() << "\n";
      if (http::stopping)
        return -1;
      auto rest = ids.subspan(position);
      if (!mtp && !serial && rest.size() >= chunk)
        next = consume<chunk>(rest);
      else if (!mtp && !serial && rest.size() >= 4)
        next = consume<4>(rest);
      else {
        next = forward<1>({rest.front()}, rest.size() == 1)[0];
        if (mtp && rest.size() > 1)
          draft(hidden[0], rest[1], position - 1, true);
      }
    }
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
    return x;
  }
  void verify(std::vector<int> &out, bool repeat) {
    std::array<int, 4> ids{out.back()};
    Vec h = hidden[0];
    for (int m = 0; m < 3; m++) {
      h = draft(std::move(h), ids[m], position - 1 + m);
      auto v = h;
      rms(v, vectors.at("mtp_norm.weight"));
      auto scores = gemv("output", std::move(v));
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
      accepted++;
    } while (repeat || out.back() != Tekken::eos);
    // KV is append-only. Rebuild only committed draft keys with target
    // activations. Later speculative keys are masked and overwritten on reuse.
    for (int m = 1; m < n; m++)
      draft(hidden[m - 1], ids[m], position - 1 + m, true);
    hidden[0] = hidden[n - 1];
    history.swap(pending[n - 1]);
    HIP(hipMemcpy(state, state + n * state_size, state_size * sizeof(float),
                  hipMemcpyDeviceToDevice));
    position += n;
  }
};
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
int main(int argc, char **argv) try {
  if (argc < 3) {
    std::cerr << "usage: uka-nano-generate DIR COUNT PROMPT... "
                 "[--mtp|--no-mtp] [--repeat-check] [--serial-prefill] "
                 "[--fixed-count] [--max-seq N]\nuka-nano --serve DIR [--port "
                 "N] [--max-seq N]\n";
    return 2;
  }
  int limit = dsa::top;
  bool serving = std::string(argv[1]) == "--serve";
  int port = 18080;
  int dest = serving ? 3 : 2;
  for (int i = dest; i < argc; i++) {
    std::string option = argv[i];
    if (option == "--max-seq") {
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
    } else
      argv[dest++] = argv[i];
  }
  argc = dest;
  if (serving) {
    require(argc == 3);
    Tekken t(std::string(argv[2]) + "/tekken.json");
    Checkpoint ck(argv[2]);
    require(limit <= int(ck.cfg.context));
    Model model(ck, false, limit);
    model.gpu[0].sample();
    std::cout << "max_seq=" << limit << " hot=" << model.hot
              << " peak_GiB=" << double(model.gpu[0].peak) / GiB << std::endl;
    require(model.gpu[0].peak <= 31 * GiB);
    return http::serve(model, t, port);
  }
  require(argc >= 4);
  int count = std::stoi(argv[2]);
  bool repeat = false, mtp = false, serial = false, fixed = false;
  while (argc > 3) {
    std::string option = argv[argc - 1];
    if (option == "--repeat-check")
      repeat = true;
    else if (option == "--serial-prefill")
      serial = true;
    else if (option == "--fixed-count")
      fixed = true;
    else if (option == "--mtp")
      mtp = true;
    else if (option == "--no-mtp")
      mtp = false;
    else
      break;
    --argc;
  }
  require(count > 0 && count <= limit && argc > 3);
  auto start = Clock::now();
  Tekken t(std::string(argv[1]) + "/tekken.json");
  Checkpoint ck(argv[1], mtp);
  require(!mtp || !ck.cfg.draft_fp8);
  require(limit <= int(ck.cfg.context) && (!mtp || limit <= dsa::top));
  Model model(ck, mtp, limit);
  std::cout << "max_seq=" << limit << " hot=" << model.hot << std::endl;
  std::cout << "load_s=" << elapsed(start) << std::endl;
  for (int i = 3; i < argc; i++) {
    std::string prompt = argv[i];
    if (prompt == "-")
      prompt.assign(std::istreambuf_iterator<char>(std::cin), {});
    auto ids = t.chat(prompt);
    require(ids.size() + count - 1 <= size_t(limit));
    std::cout << "prompt_tokens=" << ids.size() << std::endl;
    std::cout << "prompt=" << argv[i] << " ids=";
    for (int id : ids)
      std::cout << id << ',';
    std::cout << std::endl;
    std::vector<int> first;
    for (int run = 0; run <= repeat; run++) {
      model.reset();
      auto begin = Clock::now();
      int next = model.prefill_prompt(ids, serial);
      auto prefill = elapsed(begin);
      std::vector<int> out{next};
      auto decoding = Clock::now();
      while (int(out.size()) < count &&
             (fixed || repeat || out.back() != Tekken::eos)) {
        if (mtp && count - int(out.size()) >= 4)
          model.verify(out, repeat || fixed);
        else
          out.push_back(model.forward<1>({out.back()})[0]);
      }
      auto decode = elapsed(decoding);
      auto end = std::find(out.begin(), out.end(), Tekken::eos);
      std::cout << "run=" << run << " ttft_s=" << prefill
                << " prefill_tps=" << ids.size() / prefill << " decode_tps="
                << (out.size() > 1 ? (out.size() - 1) / decode : 0)
                << " accepted=" << model.accepted
                << " proposed=" << model.proposed
                << " visible_tokens=" << (end - out.begin())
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
