#include "commit.hpp"
#include "dsa.hpp"
#include "dsa_block.hpp"
#include "exl3_checkpoint.hpp"
#include "hcp.hpp"
#include "hcp_plan.hpp"
#include "exl3_int8.hpp"
#include "native.hpp"
#include "pipeline.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
using namespace nano;
// The published architecture. The EXL3 fixtures reuse it because the loader
// derives the layer schema from params.json, while their tensors stay small.
static const std::string config = R"({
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
// The long-context path keeps its cache in the packed Row8 form the device
// kernels read. Build the same rows from a synthetic cache whose blocks all
// carry scale 1, so the packed path and the scalar reference consume identical
// E4M3 codes, and check the indexer scores, the top-k and the gathered MQA on a
// sequence that is longer than top-k.
static void dsa_long_test() {
  constexpr int n = dsa::top + 17;
  std::mt19937 gen(35030);
  auto code = [&] { return byte((gen() % 57) | ((gen() & 1) << 7)); };
  dsa::Cache c(n);
  for (auto *v : {&c.iq, &c.ik, &c.q, &c.k, &c.v})
    for (auto &b : *v)
      b = code();
  c.mix = {.5f, -.25f, 1.f, -.75f};
  auto ref = dsa::reference(c);
  std::vector<Row8> rows(n);
  for (int j = 0; j < n; j++) {
    std::copy(c.ik.begin() + j * dsa::idim,
              c.ik.begin() + (j + 1) * dsa::idim, rows[j].key.codes);
    rows[j].key.scale = 1;
    for (int b = 0; b < 4; b++) {
      const auto &src = b < 2 ? c.k : c.v;
      const int off = (b & 1) * 128;
      std::copy(src.begin() + j * dsa::dim + off,
                src.begin() + j * dsa::dim + off + 128,
                rows[j].kv[b].codes);
      rows[j].kv[b].scale = 1;
    }
  }
  Query8 q{};
  for (int h = 0; h < dsa::ih; h++) {
    std::copy(c.iq.begin() + h * dsa::idim,
              c.iq.begin() + (h + 1) * dsa::idim, q.heads[h].codes);
    q.heads[h].scale = 1;
    q.mix[h] = c.mix[h];
  }
  Vec scores(n);
  for (int j = 0; j < n; j++) {
    float s = 0;
    for (int h = 0; h < dsa::ih; h++)
      s += q.mix[h] *
           std::max(0.f, dsa::dot(q.heads[h].codes, rows[j].key.codes,
                                  dsa::idim) *
                             q.heads[h].scale * rows[j].key.scale);
    scores[j] = s;
    require(std::bit_cast<unsigned>(scores[j]) ==
            std::bit_cast<unsigned>(ref.scores[j]));
  }
  auto ids = dsa::select(scores);
  require(ids == ref.ids);
  const int count = int(ids.size());
  Vec out;
  byte kk[dsa::dim];
  for (int h = 0; h < dsa::heads; h++) {
    Vec logits(count);
    for (int i = 0; i < count; i++) {
      const int j = ids[i];
      std::copy(rows[j].kv[0].codes, rows[j].kv[0].codes + 128, kk);
      std::copy(rows[j].kv[1].codes, rows[j].kv[1].codes + 128, kk + 128);
      logits[i] = dsa::dot(c.q.data() + h * dsa::dim, kk, dsa::dim) / 16;
    }
    float peak = *std::max_element(logits.begin(), logits.end());
    float mass[32] = {};
    for (int i = 0; i < count; i++) {
      logits[i] = float(std::exp(double(logits[i] - peak)));
      mass[i % 32] += logits[i];
    }
    float inv = float(1. / dsa::sum(mass));
    for (int d = 0; d < dsa::dim; d++) {
      float lane[32] = {};
      for (int i = 0; i < count; i++) {
        const int j = ids[i];
        const float v = d < 128 ? fp8(rows[j].kv[2].codes[d])
                                : fp8(rows[j].kv[3].codes[d - 128]);
        lane[i % 32] += logits[i] * v;
      }
      out.push_back(dsa::sum(lane) * inv);
    }
  }
  require(out == ref.output);
  // A full tie keeps token order, so the 17 dropped keys are the newest ones.
  Vec ties(n, 1.f);
  auto tied = dsa::select(ties);
  require(tied.size() == size_t(dsa::top));
  for (int i = 0; i < dsa::top; i++)
    require(tied[i] == i);
}
// ---------------------------------------------------------------------------
// EXL3-INT8
// ---------------------------------------------------------------------------
static bool close(float a, float b, float tol = 2e-4f) {
  return std::abs(a - b) <=
         tol * std::max(1.f, std::max(std::abs(a), std::abs(b)));
}
static bool close(const Vec &a, const Vec &b, float tol = 2e-4f) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); i++)
    if (!close(a[i], b[i], tol))
      return false;
  return true;
}
static uint16_t bf16_of(float f) {
  uint32_t u = std::bit_cast<uint32_t>(f);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
// Packs random codes into a flat bit ring and from there into `tiles` on-disk
// tiles, checking every code's 16-bit window against the ring. The flat ring is
// an independent implementation of the same layout, so this covers the tail
// wrap and the alternating three and four bit codes of 3.5 bpw.
static std::vector<uint16_t> pack_states(std::mt19937 &rng, int rate,
                                        int tiles) {
  int ring = exl3_words(rate) * 32;
  std::vector<uint16_t> trellis;
  trellis.reserve(size_t(tiles) * exl3_units(rate));
  for (int t = 0; t < tiles; t++) {
    int bit = 0;
    std::vector<uint8_t> bits(size_t(ring), 0);
    for (int p = 0; p < exl3_codes; p++) {
      int nbits = ((p + 1) * rate) / 2 - (p * rate) / 2;
      int code = int(rng()) & ((1 << nbits) - 1);
      for (int b = nbits - 1; b >= 0; b--, bit++)
        bits[size_t(bit)] = uint8_t((code >> b) & 1);
    }
    require(bit == ring);
    std::vector<uint16_t> tile(size_t(exl3_units(rate)), 0);
    for (int i = 0; i < ring; i++)
      if (bits[size_t(i)])
        tile[size_t((i / 16) ^ 1)] |= uint16_t(1u << (15 - i % 16));
    for (int p = 0; p < exl3_codes; p++) {
      int end = ((p + 1) * rate) / 2, w = 0;
      for (int i = end - 16; i < end; i++)
        w = (w << 1) | bits[size_t((i % ring + ring) % ring)];
      require(exl3_window(tile.data(), rate, p) == uint32_t(w));
    }
    trellis.insert(trellis.end(), tile.begin(), tile.end());
  }
  return trellis;
}
// A one-shard safetensors tree the loader can open.
struct Shard {
  struct Entry {
    std::string dtype;
    std::vector<uint64_t> shape;
    std::string data;
  };
  std::map<std::string, Entry> entries;

  void add(const std::string &name, const std::string &dtype,
           std::vector<uint64_t> shape, const void *data, size_t bytes) {
    entries[name] = Entry{dtype, std::move(shape),
                          std::string(static_cast<const char *>(data), bytes)};
  }
  template <class T>
  void add(const std::string &name, const std::string &dtype,
           std::vector<uint64_t> shape, const std::vector<T> &v) {
    add(name, dtype, std::move(shape), v.data(), v.size() * sizeof(T));
  }
  void write(const std::filesystem::path &dir, const std::string &params,
             bool header_only = false) const {
    std::filesystem::create_directories(dir);
    std::string header = "{", map;
    uint64_t offset = 0;
    for (auto &[name, e] : entries) {
      if (!map.empty()) {
        header += ",";
        map += ",";
      }
      header += "\"" + name + "\":{\"dtype\":\"" + e.dtype +
                "\",\"shape\":[";
      for (size_t i = 0; i < e.shape.size(); i++)
        header += (i ? "," : "") + std::to_string(e.shape[i]);
      header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                std::to_string(offset + e.data.size()) + "]}";
      map += "\"" + name + "\":\"model-00001-of-00001.safetensors\"";
      offset += e.data.size();
    }
    header += "}";
    std::ofstream out(dir / "model-00001-of-00001.safetensors",
                      std::ios::binary);
    uint64_t n = header.size();
    out.write(reinterpret_cast<const char *>(&n), 8);
    out.write(header.data(), std::streamsize(n));
    if (!header_only)
      for (auto &[name, e] : entries)
        out.write(e.data.data(), std::streamsize(e.data.size()));
    std::ofstream index(dir / "model.safetensors.index.json");
    index << "{\"metadata\":{\"total_size\":" << offset
          << "},\"weight_map\":{" << map << "}}";
    std::ofstream(dir / "params.json") << params;
  }
};
static void exl3_test() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> unit(.5f, 1.5f);
  auto fill = [&](std::vector<_Float16> &v) {
    for (auto &s : v)
      s = _Float16((rng() & 1 ? -1 : 1) * unit(rng));
  };
  auto rand = [&](int n) {
    Vec v(size_t(n), 0.f);
    for (auto &x : v)
      x = normal(rng);
    return v;
  };
  // The trellis ring round-trips every code state, including the ones whose
  // 16-bit window wraps around the start of the tile.
  for (int rate : {6, 7, 8, 12}) {
    auto trellis = pack_states(rng, rate, 64);
    require(trellis.size() * 2 == size_t(64) * exl3_tile_bytes(rate));
    for (int s = 0; s < 65536; s += 97)
      require(std::abs(exl3_code(uint16_t(s))) < 3.5f);
    std::vector<_Float16> suh(128), svh(128);
    fill(suh);
    fill(svh);
    Exl3 w{128, 128, rate, trellis.data(), suh.data(), svh.data()};
    auto x = rand(128);
    // The Hadamard form and the dense dequantization must agree.
    require(close(w.gemv(x), w.gemv_dense(x), 1e-3f));
    std::array<float, exl3_codes> codes{};
    w.codes(0, 0, codes);
    for (int p = 0; p < exl3_codes; p++) {
      int row = exl3_row(p), col = exl3_col(p);
      near(codes[size_t(row) * exl3_tile + col], w.code(0, 0, row, col));
      require(exl3_pos(row, col) == p);
    }
  }
  std::vector<int8_t> q(32 * 128);
  for (auto &v : q)
    v = int8_t(int(rng() % 255) - 127);
  std::vector<_Float16> scales(32 * 4);
  fill(scales);
  Int8W32 i8{32, 128, q.data(), scales.data()};
  auto x = rand(128), y = i8.gemv(x);
  for (int r = 0; r < 32; r++) {
    double acc = 0;
    for (int i = 0; i < 128; i++)
      acc += double(i8.at(r, i)) * x[i];
    require(close(y[r], float(acc), 1e-5f));
    auto row = i8.row(r);
    for (int i = 0; i < 128; i++)
      require(row[size_t(i)] == i8.at(r, i));
  }
  // Routing matches reference.hpp exactly, ties included.
  for (int trial = 0; trial < 4; trial++) {
    Vec logits = trial == 0 ? Vec(E) : rand(E), bias(E);
    for (auto &v : bias)
      v = trial == 0 ? 0.f : normal(rng) * .1f;
    auto a = route(logits, bias);
    auto b = exl3_route(logits, bias, A, 3.16f);
    require(a.size() == b.size());
    for (size_t i = 0; i < a.size(); i++)
      require(a[i].id == b[i].id && close(a[i].weight, b[i].weight, 1e-6f));
  }
  // A mini checkpoint: same layout, small dimensions, every rate in use.
  const int dim = 128, latent = 128, hidden = 128, experts = 8, top = 2;
  const std::string group = "mtp_layers.0.";
  Shard shard;
  auto module = [&](const std::string &prefix, int rows, int cols, int rate) {
    int tiles = (rows / 16) * (cols / 16);
    auto trellis = pack_states(rng, rate, tiles);
    std::vector<_Float16> suh(cols), svh(rows);
    fill(suh);
    fill(svh);
    shard.add(prefix + ".trellis", "I16",
              {uint64_t(cols / 16), uint64_t(rows / 16), uint64_t(rate * 8)},
              trellis);
    shard.add(prefix + ".suh", "F16", {uint64_t(cols)}, suh);
    shard.add(prefix + ".svh", "F16", {uint64_t(rows)}, svh);
    shard.add(prefix + ".mul1", "I32", {}, std::vector<uint32_t>{exl3_mul1});
  };
  auto bf16 = [&](int rows, int cols) {
    std::vector<uint16_t> v(size_t(rows) * cols);
    for (auto &h : v)
      h = bf16_of(normal(rng) * .5f);
    return v;
  };
  for (int e = 0; e < experts; e++) {
    auto prefix = group + "experts." + std::to_string(e) + ".";
    module(prefix + "w1", hidden, latent, 6);
    module(prefix + "w2", latent, hidden, 7);
  }
  module(group + "shared_experts.w1", hidden, dim, 12);
  module(group + "shared_experts.w2", dim, hidden, 12);
  shard.add(group + "gate.weight", "BF16", {uint64_t(experts), uint64_t(dim)},
            bf16(experts, dim));
  shard.add(group + "routed_expert_down_proj.weight", "BF16",
            {uint64_t(latent), uint64_t(dim)}, bf16(latent, dim));
  shard.add(group + "routed_expert_up_proj.weight", "BF16",
            {uint64_t(dim), uint64_t(latent)}, bf16(dim, latent));
  shard.add(group + "routed_expert_norm.weight", "BF16", {uint64_t(latent)},
            bf16(1, latent));
  shard.add(group + "shortcut_moe_pre_norm.weight", "BF16", {uint64_t(dim)},
            bf16(1, dim));
  Vec bias(experts);
  for (auto &v : bias)
    v = normal(rng) * .1f;
  shard.add(group + "router_biases", "F32", {uint64_t(experts)}, bias);
  std::vector<int8_t> emb(32 * dim);
  for (auto &v : emb)
    v = int8_t(int(rng() % 255) - 127);
  std::vector<_Float16> esc(32 * (dim / 32));
  fill(esc);
  shard.add("tok_embeddings.int8_w32", "I8",
            {uint64_t(32), uint64_t(dim)}, emb);
  shard.add("tok_embeddings.int8_w32_scales", "F16",
            {uint64_t(32), uint64_t(dim / 32)}, esc);
  auto dir = std::filesystem::temp_directory_path() / "uka-nano-exl3";
  std::filesystem::remove_all(dir);
  shard.write(dir, config);
  require(detect_format(dir) == Exl3Format::Exl3Int8);
  Exl3Checkpoint ck(dir);
  require(ck.tensors.size() == shard.entries.size());
  auto stats = ck.stats();
  require(stats.groups == 1 && stats.experts == experts &&
          stats.resident() + stats.routed == stats.total &&
          stats.up + stats.down == stats.routed &&
          stats.expert == stats.routed / experts);
  auto table = ck.int8w32("tok_embeddings");
  require(table.rows == 32 && table.cols == dim);
  std::vector<Exl3Module> m1, m2;
  for (int e = 0; e < experts; e++) {
    auto prefix = group + "experts." + std::to_string(e) + ".";
    m1.push_back(ck.module(prefix + "w1"));
    m2.push_back(ck.module(prefix + "w2"));
  }
  std::vector<Exl3> w1, w2;
  for (auto &m : m1)
    w1.push_back(m.view());
  for (auto &m : m2)
    w2.push_back(m.view());
  require(m1[0].rate == 6 && m2[0].rate == 7 && m1[0].rows == hidden &&
          m1[0].cols == latent);
  auto shared1 = ck.module(group + "shared_experts.w1");
  auto shared2 = ck.module(group + "shared_experts.w2");
  auto gate = ck.dense(group + "gate.weight");
  auto up = ck.dense(group + "routed_expert_up_proj.weight");
  auto down = ck.dense(group + "routed_expert_down_proj.weight");
  auto norm = ck.read_as<uint16_t>(group + "routed_expert_norm.weight");
  Exl3Moe moe;
  moe.experts = experts;
  moe.latent = latent;
  moe.hidden = hidden;
  moe.dim = dim;
  moe.top = top;
  moe.w1 = w1.data();
  moe.w2 = w2.data();
  moe.shared1 = shared1.view();
  moe.shared2 = shared2.view();
  moe.up = up.view();
  moe.down = down.view();
  moe.gate = gate.view();
  moe.norm = norm.data();
  require(moe.valid());
  auto shortcut = rand(dim);
  auto out = moe.step(shortcut, bias);
  // Double precision reference through the dense dequantization.
  auto dense64 = [](const Exl3 &w) {
    auto f = w.dequantize();
    return std::vector<double>(f.begin(), f.end());
  };
  auto tensor64 = [](const Dense &m) {
    std::vector<double> v(size_t(m.rows) * m.cols);
    for (int r = 0; r < m.rows; r++)
      for (int c = 0; c < m.cols; c++)
        v[size_t(r) * m.cols + c] = m.at(r, c);
    return v;
  };
  auto mv = [](const std::vector<double> &m, int rows, int cols,
               const Vec &v) {
    Vec o(size_t(rows), 0.f);
    for (int r = 0; r < rows; r++) {
      double acc = 0;
      for (int i = 0; i < cols; i++)
        acc += m[size_t(r) * cols + i] * v[size_t(i)];
      o[size_t(r)] = float(acc);
    }
    return o;
  };
  auto dz = mv(tensor64(up.view()), latent, dim, shortcut);
  Vec ref(latent, 0.f);
  for (auto c : exl3_route(gate.view().gemv(shortcut), bias, top, 3.16f)) {
    auto a = mv(dense64(w1[size_t(c.id)]), hidden, latent, dz);
    for (auto &v : a)
      v = activation(v);
    auto v = mv(dense64(w2[size_t(c.id)]), latent, hidden, a);
    for (int i = 0; i < latent; i++)
      ref[i] += v[i] * c.weight;
  }
  Vec gain(latent);
  for (int i = 0; i < latent; i++)
    gain[i] = exl3_bf16(norm[size_t(i)]);
  rms(ref, gain);
  Vec expect = mv(tensor64(down.view()), dim, latent, ref);
  auto sa = mv(dense64(shared1.view()), hidden, dim, shortcut);
  for (auto &v : sa)
    v = activation(v);
  auto sb = mv(dense64(shared2.view()), dim, hidden, sa);
  for (int i = 0; i < dim; i++)
    expect[i] += sb[i];
  require(close(out, expect, 2e-3f));
  // Headers alone must still describe the same tree.
  auto meta = std::filesystem::temp_directory_path() / "uka-nano-exl3-meta";
  std::filesystem::remove_all(meta);
  shard.write(meta, config, true);
  Exl3Checkpoint light(meta, true);
  require(light.metadata_only && light.tensors.size() == ck.tensors.size());
  auto ls = light.stats();
  require(ls.total == stats.total && ls.expert == stats.expert);
  rejects([&] { light.module(group + "experts.0.w1"); });
  rejects([&] { light.read_as<uint16_t>(group + "experts.0.w1.trellis"); });
  // A foreign codebook is rejected by module().
  auto bad = std::filesystem::temp_directory_path() / "uka-nano-exl3-bad";
  std::filesystem::remove_all(bad);
  auto copy = shard;
  copy.add(group + "experts.0.w1.mul1", "I32", {},
           std::vector<uint32_t>{0x83DCD12Du});
  copy.write(bad, config);
  Exl3Checkpoint foreign(bad);
  rejects([&] { foreign.module(group + "experts.0.w1"); });
  // A truncated payload is rejected on open.
  auto cut = std::filesystem::temp_directory_path() / "uka-nano-exl3-cut";
  std::filesystem::remove_all(cut);
  shard.write(cut, config);
  std::filesystem::resize_file(
      cut / "model-00001-of-00001.safetensors",
      std::filesystem::file_size(cut / "model-00001-of-00001.safetensors") - 1);
  rejects([&] { Exl3Checkpoint truncated(cut); });
  std::filesystem::remove_all(dir);
  std::filesystem::remove_all(meta);
  std::filesystem::remove_all(bad);
  std::filesystem::remove_all(cut);
  // Placement: the R9700 keeps the resident weights and about 70% of the
  // routed experts, the rest goes to the 8060S.
  auto sizes = exl3_sizes(stats);
  require(sizes.groups == 1 && sizes.experts == experts &&
          sizes.expert == stats.expert);
  auto small = plan_exl3(sizes, sizes.resident + sizes.workspace + 3 * sizes.expert);
  require(small.hot_experts() == 3 && small.hot.size() == 1 &&
          small.vram == sizes.resident + sizes.workspace + 3 * sizes.expert &&
          small.uma == 5 * sizes.expert + sizes.workspace);
  rejects([&] { plan_exl3(sizes, sizes.resident); });
  Exl3Sizes full{4580938122ull, 2575368ull, 3 * GiB / 2, 29, 512};
  auto plan = plan_exl3(full);
  require(plan.hot.size() == 29 && plan.vram <= 31 * GiB &&
          plan.uma <= 96 * GiB && plan.hot_experts() > 9000 &&
          plan.hot_fraction() > .65f && plan.hot_fraction() < .75f);
  printf("exl3 plan: hot=%d/%d (%.2f%%) vram=%.3f uma=%.3f GiB\n",
         plan.hot_experts(), 29 * E, 100 * plan.hot_fraction(),
         double(plan.vram) / GiB, double(plan.uma) / GiB);
  std::array<uint64_t, E> hits{};
  hits[7] = 3;
  auto placed = plan.assign(0, hits);
  require(placed[7] && !placed[511] &&
          int(std::count(placed.begin(), placed.end(), true)) == plan.hot[0]);
  auto cold = plan.assign(0);
  require(cold[0] && !cold[511]);
  rejects([&] { plan.assign(29); });
  puts("Nano EXL3-INT8 synthetic reference passed");
}
static void hcp_test();

// uka-hcp: the ring/epoch/credit contract, the router's rank formulation and
// the fail-closed admission are all decided on the host, so they are pinned
// here without a GPU.
static void hcp_test() {
  using namespace nano::hcp;
  {
    bool ok = false;
    require(mode_name(parse_mode("off", ok)) == std::string("off") && ok);
    require(parse_mode("dispatch", ok) == Mode::Dispatch && ok);
    require(parse_mode("auto", ok) == Mode::Auto && ok);
    require(parse_mode("probe", ok) == Mode::Probe && ok);
    require(parse_mode("1", ok) == Mode::Dispatch && ok);
    require(parse_mode("nonsense", ok) == Mode::Off && !ok);
    require(wants_dispatch(Mode::Dispatch) && wants_dispatch(Mode::Auto));
    require(!wants_dispatch(Mode::Off) && !wants_dispatch(Mode::Probe));
    // The generator's default is dispatch, and a rejected probe leaves it off.
    require(nano_default == Mode::Dispatch);
  }
  // Admission is fail-closed on every field.
  {
    Caps c;
    require(!c.admissible());
    c.devices = 2;
    c.r9700 = c.igpu = c.copy_to_igpu = c.copy_to_dgpu = c.dual_moe =
        c.uniform_rate = c.workspace = true;
    require(c.admissible() && c.reason().empty());
    for (int i = 0; i < 7; i++) {
      Caps d = c;
      switch (i) {
      case 0: d.devices = 1; break;
      case 1: d.r9700 = false; break;
      case 2: d.igpu = false; break;
      case 3: d.copy_to_igpu = false; break;
      case 4: d.copy_to_dgpu = false; break;
      case 5: d.dual_moe = false; break;
      default: d.workspace = false; break;
      }
      require(!d.admissible() && !d.reason().empty());
    }
    require(!Caps{}.admissible());
  }
  // Placement mirrors the residency rule: cold always on the 8060S, and an M=4
  // verify block spreads exactly one job in `stride` of the hot set there.
  {
    require(expert_device(0, 0, false, 0, 1, A) == 1);
    require(expert_device(0, 0, true, 0, 1, A) == 0);
    require(expert_device(0, 0, true, 8, 1, A) == 0);
    int moved = 0;
    for (int m = 0; m < 4; m++)
      for (int j = 0; j < A; j++)
        moved += expert_device(m, j, true, 8, 4, A);
    require(moved == 5);
    require(expert_device(3, 9, true, 0, 4, A) == 0);
  }
  // Ring: one producer, strictly increasing epochs, bounded credit.
  {
    CommandRing ring(8);
    // The first epoch is `slots`, so the retired mark starts one below it.
    require(ring.slots() == 8 && ring.next_epoch() == 8 && ring.retired() == 7);
    require(ring.credit() == 8 && ring.slot_of(8) == 0 && ring.slot_of(9) == 1);
    auto record = [](uint32_t epoch, int32_t layer, int32_t rows) {
      Record r{};
      r.epoch = epoch;
      r.tag = tag_magic ^ epoch;
      r.layer = layer;
      r.rows = rows;
      r.published = 1;
      return r;
    };
    require(ring.reserve(3, 1) == 8);
    require(ring.credit() == 7);
    // Nothing retires until the device record for that epoch arrives.
    require(!ring.accept(record(9, 3, 1)));
    require(ring.retired() == 7);
    require(!ring.accept(record(8, 4, 1))); // wrong layer
    require(!ring.accept(record(8, 3, 4))); // wrong rows
    require(ring.retired() == 7);
    require(ring.accept(record(8, 3, 1)) && ring.retired() == 8);
    require(!ring.accept(record(8, 3, 1))); // duplicated
    // A fault bit, a missing publication and a broken tag are all rejected.
    ring = CommandRing(8);
    ring.reserve(3, 1);
    ring.reserve(4, 1);
    Record f = record(8, 3, 1);
    f.fault = fault_non_finite;
    require(!ring.accept(f) && ring.retired() == 7);
    Record u = record(8, 3, 1);
    u.published = 0;
    require(!ring.accept(u) && ring.retired() == 7);
    Record t = record(8, 3, 1);
    t.tag = 0;
    require(!ring.accept(t) && ring.retired() == 7);
    require(ring.accept(record(8, 3, 1)) && ring.retired() == 8);
    require(ring.accept(record(9, 4, 1)) && ring.retired() == 9);
    // Credit runs out instead of blocking, and wraparound reuses slots.
    CommandRing tight(4);
    for (uint32_t i = 0; i < 4; i++)
      require(tight.reserve(1, 1) == 4 + i);
    require(tight.credit() == 0 && tight.reserve(1, 1) == 0);
    for (uint32_t i = 0; i < 4; i++)
      require(tight.accept(record(4 + i, 1, 1)));
    require(tight.credit() == 4);
    for (uint32_t i = 0; i < 12; i++) {
      const uint32_t e = tight.reserve(2, 1);
      require(e == 8 + i && tight.slot_of(e) == e % 4);
      require(tight.accept(record(e, 2, 1)));
    }
    require(tight.retired() == 19 && tight.next_epoch() == 20);
  }
  // The supervisor keeps the host path whenever admission failed and turns
  // dispatch off for the rest of the session after a fault.
  {
    Supervisor off(Mode::Off, Caps{});
    require(!off.active() && off.status() == "off");
    Caps bad;
    bad.devices = 2;
    Supervisor rejected(nano_default, bad);
    require(!rejected.active() && rejected.status().starts_with("dispatch: off"));
    Caps good;
    good.devices = 2;
    good.r9700 = good.igpu = good.copy_to_igpu = good.copy_to_dgpu =
        good.dual_moe = good.uniform_rate = good.workspace = true;
    Supervisor sup(Mode::Auto, good);
    require(sup.active() && sup.status() == "auto");
    sup.note_layer();
    sup.note_layer();
    require(sup.layers() == 2 && sup.faults() == 0);
    sup.fault("ring credit exhausted");
    require(!sup.active() && sup.faults() == 1);
    require(sup.status().starts_with("auto: off"));
    sup.fault("again");
    require(sup.faults() == 1);
  }
  // The rank formulation has to reproduce reference.hpp's bounded insertion
  // exactly: same top-A ids, same order, same weights.
  {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-6.f, 6.f);
    for (int trial = 0; trial < 64; trial++) {
      Vec logits(E), bias(E);
      for (int i = 0; i < E; i++) {
        logits[size_t(i)] = u(rng);
        bias[size_t(i)] = u(rng);
      }
      if (trial % 8 == 1)
        for (int i = 0; i < E; i += 3)
          bias[size_t(i)] = bias[0]; // exercise the tie path
      auto want = route(Input(logits), Input(bias));
      std::array<int, A> ids{};
      std::array<float, A> weight{};
      require(rank_route(logits.data(), bias.data(), E, A, 3.16f, hcp::sigmoid,
                         ids.data(), weight.data()));
      for (int i = 0; i < A; i++) {
        require(ids[size_t(i)] == want[size_t(i)].id);
        require(weight[size_t(i)] == want[size_t(i)].weight);
      }
    }
    // Non-finite input and a non-positive plan are refused, as route() asserts.
    Vec logits(E, 0.f), bias(E, 0.f);
    std::array<int, A> ids{};
    std::array<float, A> weight{};
    require(rank_route(logits.data(), bias.data(), E, A, 3.16f, hcp::sigmoid,
                       ids.data(), weight.data()));
    logits[5] = NAN;
    require(!rank_route(logits.data(), bias.data(), E, A, 3.16f, hcp::sigmoid,
                        ids.data(), weight.data()));
    logits[5] = 0.f;
    bias[7] = INFINITY;
    require(!rank_route(logits.data(), bias.data(), E, A, 3.16f, hcp::sigmoid,
                        ids.data(), weight.data()));
    require(!rank_route(logits.data(), bias.data(), E, 0, 3.16f, hcp::sigmoid,
                        ids.data(), weight.data()));
    require(!rank_route(logits.data(), bias.data(), E, E + 1, 3.16f, hcp::sigmoid,
                        ids.data(), weight.data()));
  }
  // The plan mailbox is the only cross-card control traffic: one record per
  // layer, checked on arrival. A rejected record has to leave the consumer with
  // nothing to run, so every field it would apply is validated first.
  {
    Mailbox m{};
    m.epoch = 8;
    m.tag = tag_magic ^ 8;
    m.layer = 3;
    m.rows = 2;
    m.per_row = max_top;
    m.valid = 1;
    for (int i = 0; i < 2 * max_top; i++) {
      m.ids[i] = i % E;
      m.mask[i] = int8_t(i % 2);
    }
    require(mailbox_ok(m, 8, 3, 2, max_top, E));
    // A stale epoch, a withdrawn plan and an unclosed record are all refused.
    require(!mailbox_ok(m, 9, 3, 2, max_top, E));
    Mailbox a = m;
    a.abort = 1;
    require(!mailbox_ok(a, 8, 3, 2, max_top, E));
    Mailbox v = m;
    v.valid = 0;
    require(!mailbox_ok(v, 8, 3, 2, max_top, E));
    Mailbox t = m;
    t.tag = 0;
    require(!mailbox_ok(t, 8, 3, 2, max_top, E));
    // The layer and the batch width have to be the ones the consumer is about
    // to run: the plan is applied to a launch, not to a request in general.
    require(!mailbox_ok(m, 8, 4, 2, max_top, E));
    require(!mailbox_ok(m, 8, 3, 1, max_top, E));
    require(!mailbox_ok(m, 8, 3, 4, max_top, E));
    // An id outside the table or a mask that is neither card is refused.
    Mailbox id = m;
    id.ids[7] = E;
    require(!mailbox_ok(id, 8, 3, 2, max_top, E));
    Mailbox neg = m;
    neg.ids[0] = -1;
    require(!mailbox_ok(neg, 8, 3, 2, max_top, E));
    Mailbox mk = m;
    mk.mask[3] = 2;
    require(!mailbox_ok(mk, 8, 3, 2, max_top, E));
    // Only the rows the plan covers are read, so a stale tail is harmless.
    Mailbox tail = m;
    tail.ids[2 * max_top] = -12345;
    require(mailbox_ok(tail, 8, 3, 2, max_top, E));
  }
  // The router's weight is the host reference's, bit for bit: a dispatched
  // layer publishes this value into the combine, so a last-bit difference is a
  // different plan whenever two keys tie. The device half of this is checked on
  // the machine (device_test.cpp); here the shared expression is pinned.
  {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> ur(-20.f, 20.f);
    for (int i = 0; i < 200000; i++) {
      const float x = ur(rng);
      require(std::bit_cast<unsigned>(hcp::sigmoid(x)) ==
              std::bit_cast<unsigned>(nano::sigmoid(x)));
    }
    for (float x : {-0.f, 0.f, 1.f, -1.f, 88.f, -88.f, 1e-30f})
      require(std::bit_cast<unsigned>(hcp::sigmoid(x)) ==
              std::bit_cast<unsigned>(nano::sigmoid(x)));
    // The audit's counterexample value, pinned as a bit pattern: -0x1.697532p+1
    // is where the float exponential and the double one rounded apart, and
    // 0x1.cb22b8p-5 is the weight this reference must keep returning there.
    require(std::bit_cast<unsigned>(nano::sigmoid(-0x1.697532p+1)) ==
            std::bit_cast<unsigned>(0x1.cb22b8p-5f));
  }
  // Asymmetric placement admits a Plain row on the cold set alone, and only
  // with both peer directions proven.
  {
    Caps a;
    a.devices = 2;
    a.r9700 = a.igpu = a.copy_to_igpu = a.copy_to_dgpu = a.uniform_rate =
        a.workspace = true;
    a.asym = true;
    require(a.admissible() && a.reason().empty());
    a.copy_to_dgpu = false;
    require(!a.admissible());
    a.copy_to_dgpu = true;
    a.asym = false;
    require(!a.admissible() && a.reason().find("cold") != std::string::npos);
  }
  puts("Nano uka-hcp contract passed");
}

// The MTP commit rule and the reduction split: the two host-side decisions the
// audit traced the extra-token and the Prefill mismatch to. Both are pure, so
// they are pinned here without a GPU.
static void commit_test() {
  // The committed prefix is the target's own tokens: one always, then every
  // draft that matched, and never a token after EOS.
  const int eos = 42;
  int target[4] = {7, 8, 9, 10};
  int drafts[4] = {0, 7, 8, 9}; // drafts[m] predicts target[m]
  require(commit_count(target, drafts, 4, -1, false) == 4);
  require(commit_count(target, drafts, 4, eos, false) == 4);
  drafts[2] = 99;
  require(commit_count(target, drafts, 4, eos, false) == 2);
  drafts[1] = 99;
  require(commit_count(target, drafts, 4, eos, false) == 1);
  require(commit_count(target, drafts, 1, eos, false) == 1);
  // EOS ends the answer. A target row that emits it is committed, and nothing
  // after it is: this is the +18 tokens the audit measured.
  int eos_target[4] = {7, eos, 9, 10};
  int eos_drafts[4] = {0, 7, eos, 9};
  require(commit_count(eos_target, eos_drafts, 4, eos, false) == 2);
  require(commit_count(eos_target, eos_drafts, 4, -1, false) == 4);
  // `repeat` asks for more tokens after EOS, so the chain continues.
  require(commit_count(eos_target, eos_drafts, 4, eos, true) == 4);
  int first_eos[4] = {eos, 8, 9, 10};
  int first_drafts[4] = {0, eos, 8, 9};
  require(commit_count(first_eos, first_drafts, 4, eos, false) == 1);
  require(commit_count(first_eos, first_drafts, 4, eos, true) == 4);
  // A draft that could not be decoded reports -1 and ends the chain.
  int bad[4] = {0, 7, 8, 9};
  bad[2] = -1;
  require(commit_count(target, bad, 4, eos, false) == 2);
  // The reduction split depends on the matrix's rows only, never on the batch
  // width: Plain decode, a Verify block and a Prefill chunk have to reduce in
  // the same order or their tokens stop agreeing.
  require(exl3_splits(F) == 8 && exl3_splits(L) == 42);
  require(exl3_splits(0) == 64 && exl3_splits(1) == 64);
  int last = 65;
  for (int rows : {1, 2, 3, 4, 8, 16, 128, 768, 4096, 12288, 65536}) {
    const int s = exl3_splits(rows);
    require(s >= 1 && s <= 64 && s <= last);
    last = s;
  }
  puts("Nano commit rule and split contract passed");
}

// The plan ABI is only worth having in the real path if its commit rule is the
// decode loop's rule. This compares the two over every trace of a three symbol
// vocabulary: 2187 traces, both EOS settings, and the committed prefix, not
// just its length.
static void plan_commit_test() {
  nano::hcp::ExecutionPlan plan;
  plan.model = nano::hcp::Model::Exl3Int8;
  plan.rows = 4;
  plan.recovery = nano::hcp::Recovery::RestoreHost;
  plan.steps.push_back(
      {nano::hcp::Layer::Dense, nano::hcp::Device::R9700, 0, {}});
  plan.steps.push_back(
      {nano::hcp::Layer::Head, nano::hcp::Device::R9700, 0, {0}});
  require(plan.valid());
  const int eos = 1;
  int target[4], drafts[4];
  int checked = 0;
  for (int code = 0; code < 2187; code++) {
    int rest = code;
    for (int i = 0; i < 4; i++, rest /= 3)
      target[i] = rest % 3;
    drafts[0] = 0; // the fed token; never compared
    for (int i = 1; i < 4; i++, rest /= 3)
      drafts[i] = rest % 3;
    for (bool repeat : {false, true}) {
      for (int e : {eos, -1}) {
        const int n = commit_count(target, drafts, 4, e, repeat);
        const auto plan_rows =
            nano::hcp::plan_commit(plan, target, drafts, e, repeat, 4);
        require(int(plan_rows.size()) == n);
        require(std::equal(plan_rows.begin(), plan_rows.end(), target));
        ++checked;
      }
    }
  }
  // A draft that could not be decoded is -1 and ends the chain.
  int t[4] = {2, 2, 2, 2}, d[4] = {0, 2, -1, 2};
  require(commit_count(t, d, 4, eos, false) == 2);
  require(nano::hcp::plan_commit(plan, t, d, eos, false, 4).size() == 2);
  // A plan that does not validate commits nothing, so a broken description
  // cannot silently pass the guard above.
  nano::hcp::ExecutionPlan bad = plan;
  bad.steps.back().waits = {bad.steps.size()};
  require(!bad.valid());
  require(nano::hcp::plan_commit(bad, t, d, eos, false, 4).empty());
  printf("Nano plan commit rule matches commit_count on %d traces\n", checked);
}

int main() {
  native_test();
  hcp_test();
  commit_test();
  plan_commit_test();
  sparse_test();
  dsa_long_test();
  exl3_test();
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
