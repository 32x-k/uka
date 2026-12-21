#include "dsa.hpp"
#include "exl3_checkpoint.hpp"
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
int main() {
  native_test();
  sparse_test();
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
