#include "dsa.hpp"
#include "native.hpp"
#include "pipeline.hpp"
#include <cstdio>
#include <sstream>
using namespace nano;
static void near(float a, float b) {
  if (!(std::abs(a - b) < 1e-5f)) {
    fprintf(stderr, "got %.9g expected %.9g\n", a, b);
    require(false);
  }
}
template <class T> void rejects(T f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::logic_error("accepted malformed input");
}
static void native_test() {
  const std::string config = R"({
    "dim":3072,"hidden_dim":12288,"n_layers":72,"n_heads":16,"n_kv_heads":1,
    "head_dim":256,"max_position_embeddings":1048576,
    "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,
      "expert_latent_dim":768,"routed_scale":3.16,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4"},
    "gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,
      "conv_kernel_size":4,"num_householder":3},
    "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"fp8_indexer":true,"fp8_kv_cache":true},
    "mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true,
      "target_activation_layers":"-1","norm_strategy":"megatron",
      "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"fp8_indexer":true,"fp8_kv_cache":false}},
    "residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
    "quantization":{"qformat_weight":"fp8_e4m3","qformat_act":"fp8_e4m3",
      "block_size_in":32,"block_size_out":1,"use_ue8m0_for_qscales":true},
    "converted":{"PackMxfp4RoutedExperts":true}
  })";
  std::istringstream params(config);
  auto cfg = Native::read(params);
  int last = E * 29;
  for (int ctx : {32768, 131072, 262144, 524288, 1048576}) {
    auto p = plan(cfg, ctx);
    int hot = std::accumulate(p.hot.begin(), p.hot.end(), 0);
    require(hot < last && p.hot.size() == 73 && p.hot.back() > 0 &&
            p.vram <= 31 * GiB && p.uma <= 96 * GiB);
    for (int i = 0; i < 72; i++)
      require((p.hot[i] > 0) == (cfg.pattern[i] == 'E'));
    printf("context=%d hot=%d cold=%d vram=%.4f uma=%.4f GiB\n", ctx, hot,
           E * 29 - hot, double(p.vram) / GiB, double(p.uma) / GiB);
    std::array<uint64_t, E> hits{};
    hits.back() = 1;
    auto placement = p.assign(72, hits);
    require(placement.back() && placement[0] && !placement[E - 2] &&
            std::count(placement.begin(), placement.end(), true) ==
                p.hot.back());
    require(!p.assign(72).back());
    last = hot;
  }
  rejects([&] { plan(cfg, 1048577); });
  rejects([&] { plan(cfg, 1, GiB); });
  rejects([&] { plan(cfg, 1, 31 * GiB, GiB); });
  for (auto key : {"M-M", "2048", "mxfp4", "fp8_e4m3", "num_householder",
                   "wide_residual", "depth", "-1", "megatron"}) {
    auto bad = config;
    bad[bad.find(key)] = '?';
    std::istringstream input(bad);
    rejects([&] { Native::read(input); });
  }
  std::string h =
      R"({"s":{"dtype":"U8","shape":[1],"data_offsets":[16,17]},"w":{"dtype":"U8","shape":[1,16],"data_offsets":[0,16]}})";
  h.resize((h.size() + 7) / 8 * 8, ' ');
  std::string data(8, 0);
  data[0] = char(h.size());
  data += h + std::string(16, 0x22) + char(127);
  std::istringstream input(data);
  auto t = read_tensors(input);
  require(MX{32, true, t.at("w").data, t.at("s").data}.gemv(Vec(32, 1))[0] ==
          32);
  for (auto bad : {data.substr(0, data.size() - 1), data + "x",
                   std::string(data).replace(data.find("16,17"), 5, "15,16")}) {
    std::istringstream f(bad);
    rejects([&] { read_tensors(f); });
  }
}
static void sparse_test() {
  dsa::Cache c(3);
  std::fill(c.v.begin(), c.v.end(), 56);
  auto r = dsa::reference(c);
  require(r.output == Vec(4096, 1) && r.ids == std::vector<int>({0, 1, 2}));
  Vec s(2050, -1);
  s.back() = 2;
  auto ids = dsa::select(s);
  require(ids.size() == 2048 && ids[2046] == 2046 && ids.back() == 2049);
  rejects([] { dsa::select(Vec{NAN}); });
  c.k.clear();
  rejects([&] { dsa::reference(c); });
}
int main() {
  native_test();
  sparse_test();
  Vec x(32);
  for (int i = 0; i < 32; i++)
    x[i] = fp4(i % 16);
  auto p = pack(x);
  require(p.exponent == 127 && p.data[0] == 0x10 && p.data[7] == 0xfe);
  MX w{32, true, p.data, {&p.exponent, 1}};
  for (int i = 0; i < 32; i++)
    require(std::bit_cast<unsigned>(w[i]) == std::bit_cast<unsigned>(x[i]));
  near(w.gemv(x)[0], 274);
  x[0] = .25;
  x[1] = .75;
  require(pack(x).data[0] == 0x20);
  rejects([&] { pack(Vec(31)); });
  rejects([&] { w.gemv(Vec(1)); });
  require(fp8(1) == 1.f / 512 && fp8(126) == 448 && fp8(184) == -1 &&
          std::isnan(fp8(255)) && std::isnan(scale(255)));
  std::vector<byte> m(64, 56), s{126, 128};
  auto y = MX{32, false, m, s}.gemv(Vec(32, 1));
  require(y == Vec({16, 64}));
  near(activation(-1), 0);
  near(activation(16), 148.48657f);
  near(activation(1000), 256);
  Wide wide(Vec(D, 2));
  wide.write(Vec(D, 1), {}, {0, 100, -100});
  near(wide.streams[0][0], 2.9);
  near(wide.streams[1][0], 3);
  near(wide.streams[2][0], 2.8);
  near(wide.read({}, Vec(D, 2))[0], 2);
  Token t{};
  t.q[0] = 1;
  t.gate[0] = 1;
  t.gain[0] = 1;
  for (int r = 0; r < R; r++) {
    t.k[r * H * K] = 1;
    t.v[r * H * V] = r + 1;
  }
  t.prepare(Vec(H), Vec(H));
  Verify v;
  Vec a(Conv4::width, 1), b(4 * a.size(), 1);
  near(v.trial.conv.step(a, b)[0], sigmoid(1));
  auto first = v.trial.step(t);
  near(v.trial.state[0], 2.125);
  float expected = 2.125f * sigmoid(1) / std::sqrt(128.f);
  near(first[0], expected / std::sqrt(expected * expected / 64 + 1e-5f));
  v.commit();
  auto second = v.trial.step(t);
  auto after = v.trial.state;
  near(after[0], 2.2578125);
  v.trial.conv.step(a, b);
  v.rollback();
  require(v.trial.conv.history == v.committed.conv.history);
  require(second == v.trial.step(t) && v.trial.state == after);
  Vec bias(E);
  bias.back() = 1;
  auto top = route(Vec(E), bias);
  require(top[0].id == 511 && top[9].id == 8);
  near(top[0].weight, .316);
  rejects([&] { route(Vec(1), bias); });
  std::vector<byte> data(L * F / 2), sc(L * F / 32, 127);
  data[0] = 2;
  auto e = expert(Vec(L, 1), {L, true, data, sc}, {F, true, data, sc});
  near(e[0], activation(1));
  near(e[1], 0);
  for (auto mode : {Layout::Shortcut, Layout::LatentFirst}) {
    int count = 0;
    auto out = moe(
        Vec(D, 1), Vec(D, 3), Vec(L, 1), bias,
        [](Input x) { return Vec(L, 2 * x[0]); },
        [&](Input z) {
          require(z.size() == (mode == Layout::Shortcut ? D : L));
          return Vec(E);
        },
        [&](int id, Input z) {
          require(id == top[count++].id);
          return Vec(L, z[0]);
        },
        [](Input z) { return Vec(D, z[0]); }, mode);
    require(count == A);
    near(out[0], mode == Layout::Shortcut ? 4 : 6.159996f);
  }
  // Exercise the actual matrix path with sparse synthetic MX weights.
  std::vector<byte> weights(D * F), scales(D * F / 32, 127);
  weights[0] = 56;
  auto matrix = [&](int rows, int cols) {
    return MX{cols,
              false,
              {weights.data(), size_t(rows * cols)},
              {scales.data(), size_t(rows * cols / 32)}};
  };
  Vec gain(L, 1);
  ShortcutMoE block{matrix(L, D), matrix(E, D),
                    matrix(D, L), {matrix(F, D), matrix(D, F)},
                    gain,         bias};
  int seen = 0;
  auto result = block.step(Vec(D, 1), Vec(D, 2), [&](int id) {
    require(id == top[seen++].id);
    return Pair{{L, true, data, sc}, {F, true, data, sc}};
  });
  require(seen == A);
  float routed = activation(1) * 3.16f;
  near(result[0],
       activation(2) + routed / std::sqrt(routed * routed / L + 1e-5f));
  near(result[1], 0);
  Verify seq;
  auto advance = [&] {
    return decode(seq.trial, a, b, Vec(H * R), Vec(H), Vec(H), Vec(H),
                  Vec(H * V, 1), Vec(H * V, 1));
  };
  require(advance()[0] > 0);
  seq.commit();
  auto next = advance();
  auto state = seq.trial.state;
  seq.rollback();
  require(advance() == next && state == seq.trial.state);
  puts("Nano synthetic reference passed");
}
