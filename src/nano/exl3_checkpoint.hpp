#pragma once
// EXL3-INT8 checkpoint reader for the published
// kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8 revisions.
//
// Only metadata is needed to plan placement and to validate the layout, so
// this header reads the safetensors index and the shard headers (a few KiB per
// shard) and touches tensor bytes only for the modules a caller asks for.
#include "exl3_int8.hpp"
#include "native.hpp"
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

namespace nano {

enum class Exl3Format { Mxfp4, Exl3Int8 };

// Official MXFP4 builds ship a consolidated index; EXL3-INT8 builds ship
// model-*.safetensors shards and move the embeddings to Int8W32.
inline Exl3Format detect_format(const std::filesystem::path &dir) {
  // A co-located original index can supply the EXL3 vision tower.
  // Prefer an explicit Int8W32 language table when both indices exist.
  std::ifstream index(dir / "model.safetensors.index.json");
  // Anything else is left to the MXFP4 reader, which reports its own errors.
  if (!index)
    return Exl3Format::Mxfp4;
  auto j = document(std::string(std::istreambuf_iterator<char>(index), {}));
  for (auto &name : field(j, "weight_map").obj_keys)
    if (name.starts_with("tok_embeddings.int8_w32"))
      return Exl3Format::Exl3Int8;
  if (std::filesystem::exists(dir / "consolidated.safetensors.index.json"))
    return Exl3Format::Mxfp4;
  throw std::runtime_error("unsupported safetensors layout: " + dir.string());
}

inline int exl3_element_size(const std::string &dtype) {
  if (dtype == "I8" || dtype == "U8")
    return 1;
  if (dtype == "I16" || dtype == "F16" || dtype == "BF16")
    return 2;
  if (dtype == "I32" || dtype == "F32")
    return 4;
  throw std::runtime_error("unsupported dtype: " + dtype);
}

struct Exl3Tensor {
  std::string dtype;
  std::vector<uint64_t> shape;
  int shard = 0;
  uint64_t pos = 0, bytes = 0;
  uint64_t elements() const {
    uint64_t n = 1;
    for (auto d : shape)
      n *= d;
    return n;
  }
};

// An EXL3 module: trellis plus the two Hadamard scales, owned.
struct Exl3Module {
  int rows = 0, cols = 0, rate = 0;
  std::vector<uint16_t> trellis;
  std::vector<_Float16> suh, svh;
  Exl3 view() const { return Exl3{rows, cols, rate, trellis.data(),
                                  suh.data(), svh.data()}; }
};

struct Int8Module {
  int rows = 0, cols = 0;
  std::vector<int8_t> q;
  std::vector<_Float16> scales;
  Int8W32 view() const {
    return Int8W32{rows, cols, q.data(), scales.data()};
  }
};

struct DenseTensor {
  int rows = 0, cols = 0;
  bool bf16 = true;
  std::vector<byte> data;
  Dense view() const { return Dense{rows, cols, bf16, data.data()}; }
};

// Byte accounting of one checkpoint, derived from the index alone.
struct Exl3Stats {
  uint64_t total = 0;        // every tensor byte in the index
  uint64_t routed = 0;       // all routed experts
  uint64_t up = 0, down = 0; // w1 (3.0 bpw) and w2 (3.5 bpw) halves
  uint64_t embeddings = 0;   // Int8W32 tok_embeddings and output
  uint64_t dense = 0;        // everything else
  uint64_t expert = 0;       // bytes of one routed expert
  int groups = 0;            // MoE layer groups, trunk plus MTP
  int experts = 0;           // routed experts per group
  uint64_t resident() const { return total - routed; }
};

struct Exl3Checkpoint {
  Native cfg;
  std::vector<std::ifstream> files;
  std::vector<std::string> shard_paths;
  std::map<std::string, Exl3Tensor> tensors;
  // Metadata-only trees carry shard headers without tensor bytes. They can be
  // validated but not loaded, which is how CI covers the published layout
  // without downloading 39.96 GiB of weights.
  bool metadata_only = false;

  explicit Exl3Checkpoint(const std::filesystem::path &dir,
                          bool metadata_only = false)
      : metadata_only(metadata_only) {
    std::ifstream params(dir / "params.json");
    cfg = Native::read(params);
    std::ifstream index(dir / "model.safetensors.index.json");
    require(bool(index));
    auto j = document(std::string(std::istreambuf_iterator<char>(index), {}));
    auto &wm = field(j, "weight_map");
    std::map<std::string, std::string> shard_of;
    for (size_t i = 0; i < wm.obj_keys.size(); i++) {
      auto &v = wm.obj_vals[i];
      require(v.type == Json::String &&
              shard_of.emplace(wm.obj_keys[i], v.sval).second);
    }
    std::set<std::string> names;
    for (auto &[key, shard] : shard_of)
      names.insert(shard);
    std::vector<std::string> shards(names.begin(), names.end());
    std::map<std::string, int> index_of;
    for (size_t i = 0; i < shards.size(); i++)
      index_of.emplace(shards[i], int(i));
    files.resize(shards.size());
    uint64_t total = 0;
    for (size_t s = 0; s < shards.size(); s++) {
      auto path = dir / shards[s];
      shard_paths.push_back(path.string());
      auto &in = files[s];
      in.exceptions(std::ios::failbit | std::ios::badbit);
      in.open(path, std::ios::binary);
      uint64_t n = 0;
      in.read(reinterpret_cast<char *>(&n), 8);
      require(n > 0 && n <= 64 * 1024 * 1024);
      std::string header(n, ' ');
      in.read(header.data(), n);
      auto h = document(header);
      std::map<uint64_t, uint64_t> ranges;
      for (size_t k = 0; k < h.obj_keys.size(); k++) {
        auto &key = h.obj_keys[k];
        if (key == "__metadata__")
          continue;
        auto it = shard_of.find(key);
        require(it != shard_of.end() && it->second == shards[s] &&
                !tensors.contains(key));
        shard_of.erase(it);
        auto &v = h.obj_vals[k];
        auto &off = field(v, "data_offsets", Json::Array).arr;
        require(off.size() == 2);
        auto a = integer(off[0]), b = integer(off[1]);
        require(b >= a && ranges.emplace(a, b).second);
        Exl3Tensor t{str(v, "dtype"), {}, int(s), n + 8 + a, b - a};
        uint64_t expect = uint64_t(exl3_element_size(t.dtype));
        for (auto &dim : field(v, "shape", Json::Array).arr) {
          auto d = integer(dim);
          require(d <= (1ull << 32) / expect);
          expect *= d;
          t.shape.push_back(d);
        }
        require(expect == t.bytes);
        total += t.bytes;
        tensors.emplace(key, std::move(t));
      }
      uint64_t end = 0;
      for (auto [a, b] : ranges) {
        require(a == end);
        end = b;
      }
      // A metadata-only tree keeps just the header bytes, so the payload
      // length it declares cannot be checked against the file size.
      if (!metadata_only)
        require(n + 8 + end == std::filesystem::file_size(path));
    }
    require(shard_of.empty() && !tensors.empty());
    require(total == number(field(j, "metadata"), "total_size"));
  }

  bool has(const std::string &name) const { return tensors.contains(name); }
  const Exl3Tensor &entry(const std::string &name) const {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing tensor: " + name);
    return it->second;
  }
  template <class T> std::vector<T> read_as(const std::string &name) {
    auto &t = entry(name);
    require(!metadata_only);
    require(t.bytes == t.elements() * sizeof(T));
    auto &in = files.at(size_t(t.shard));
    std::vector<T> v(size_t(t.elements()));
    in.seekg(std::streamoff(t.pos));
    in.read(reinterpret_cast<char *>(v.data()), std::streamsize(t.bytes));
    return v;
  }
  std::vector<byte> read(const std::string &name) {
    auto &t = entry(name);
    require(!metadata_only);
    auto &in = files.at(size_t(t.shard));
    std::vector<byte> v(size_t(t.bytes));
    in.seekg(std::streamoff(t.pos));
    in.read(reinterpret_cast<char *>(v.data()), std::streamsize(t.bytes));
    return v;
  }

  // A quantized matrix: <prefix>.trellis/.suh/.svh/.mul1.
  Exl3Module module(const std::string &prefix) {
    auto &t = entry(prefix + ".trellis");
    require(t.dtype == "I16" && t.shape.size() == 3);
    Exl3Module m;
    m.cols = int(t.shape[0]) * exl3_tile;
    m.rows = int(t.shape[1]) * exl3_tile;
    require(t.shape[2] % 8 == 0);
    m.rate = int(t.shape[2]) / 8;
    require(exl3_rate_ok(m.rate) && m.rows % 128 == 0 && m.cols % 128 == 0);
    require(entry(prefix + ".suh").shape ==
            std::vector<uint64_t>{uint64_t(m.cols)});
    require(entry(prefix + ".svh").shape ==
            std::vector<uint64_t>{uint64_t(m.rows)});
    if (!metadata_only) {
      auto mul1 = read_as<uint32_t>(prefix + ".mul1");
      require(mul1.size() == 1 && mul1[0] == exl3_mul1);
    }
    m.trellis = read_as<uint16_t>(prefix + ".trellis");
    m.suh = read_as<_Float16>(prefix + ".suh");
    m.svh = read_as<_Float16>(prefix + ".svh");
    return m;
  }

  Int8Module int8w32(const std::string &prefix) {
    auto &t = entry(prefix + ".int8_w32");
    require(t.dtype == "I8" && t.shape.size() == 2);
    Int8Module m;
    m.rows = int(t.shape[0]);
    m.cols = int(t.shape[1]);
    require(m.cols % 32 == 0);
    require(entry(prefix + ".int8_w32_scales").shape ==
            std::vector<uint64_t>{uint64_t(m.rows), uint64_t(m.cols / 32)});
    m.q = read_as<int8_t>(prefix + ".int8_w32");
    m.scales = read_as<_Float16>(prefix + ".int8_w32_scales");
    return m;
  }

  DenseTensor dense(const std::string &name) {
    auto &t = entry(name);
    require(t.shape.size() == 2);
    DenseTensor d;
    d.rows = int(t.shape[0]);
    d.cols = int(t.shape[1]);
    require(t.dtype == "BF16" || t.dtype == "F32");
    d.bf16 = t.dtype == "BF16";
    d.data = read(name);
    return d;
  }

  // Metadata-only accounting: routed expert bytes, layer groups and the
  // resident (non-routed) footprint.
  Exl3Stats stats() const {
    Exl3Stats s;
    std::set<std::string> groups;
    for (auto &[name, t] : tensors) {
      s.total += t.bytes;
      auto expert = name.find(".experts.");
      if (expert != std::string::npos) {
        s.routed += t.bytes;
        // One group per MoE sublayer, keyed by the layer prefix.
        groups.insert(name.substr(0, expert));
        auto rest = name.substr(expert + 9);
        require(rest.find('.') != std::string::npos);
        if (rest.find(".w1.") != std::string::npos)
          s.up += t.bytes;
        else if (rest.find(".w2.") != std::string::npos)
          s.down += t.bytes;
      } else if (name.starts_with("tok_embeddings.") ||
                 name.starts_with("output.")) {
        s.embeddings += t.bytes;
      } else {
        s.dense += t.bytes;
      }
    }
    require(!groups.empty());
    s.groups = int(groups.size());
    std::set<int> ids;
    for (auto &[name, t] : tensors) {
      auto at = name.find(".experts.");
      if (at == std::string::npos)
        continue;
      auto rest = name.substr(at + 9);
      ids.insert(std::stoi(rest));
    }
    s.experts = int(ids.size());
    require(s.experts > 0 && s.up % uint64_t(s.groups * s.experts) == 0 &&
            s.down % uint64_t(s.groups * s.experts) == 0);
    s.expert = s.routed / uint64_t(s.groups) / uint64_t(s.experts);
    return s;
  }

  // Reject anything the kernels cannot execute: unknown names, wrong dtypes,
  // wrong shapes, wrong trellis rates or a foreign codebook. This is the full
  // published schema, so it applies to complete checkpoints rather than to the
  // small fixtures the loader is tested with.
  void validate() {
    std::set<std::string> used;
    auto dense = [&](const std::string &name, std::vector<uint64_t> shape,
                     const std::string &dtype = "BF16") {
      require(used.insert(name).second);
      auto &t = entry(name);
      require(t.dtype == dtype && t.shape == shape);
    };
    auto vector = [&](const std::string &name, uint64_t n,
                      const std::string &dtype = "BF16") {
      dense(name, {n}, dtype);
    };
    auto exl3 = [&](const std::string &prefix, int rows, int cols, int rate) {
      for (auto suffix : {".trellis", ".suh", ".svh", ".mul1"})
        require(used.insert(prefix + suffix).second);
      auto &t = entry(prefix + ".trellis");
      require(t.dtype == "I16" &&
              t.shape == std::vector<uint64_t>{uint64_t(cols / 16),
                                               uint64_t(rows / 16),
                                               uint64_t(rate * 8)});
      require(entry(prefix + ".suh").dtype == "F16" &&
              entry(prefix + ".suh").shape ==
                  std::vector<uint64_t>{uint64_t(cols)});
      require(entry(prefix + ".svh").dtype == "F16" &&
              entry(prefix + ".svh").shape ==
                  std::vector<uint64_t>{uint64_t(rows)});
      require(entry(prefix + ".mul1").dtype == "I32" &&
              entry(prefix + ".mul1").shape.empty());
      if (!metadata_only) {
        auto mul1 = read_as<uint32_t>(prefix + ".mul1");
        require(mul1.size() == 1 && mul1[0] == exl3_mul1);
      }
    };
    vector("norm.weight", D);
    vector("wide_residual_readout.read_logit", 3);
    dense("tok_embeddings.int8_w32",
          {uint64_t(262144), uint64_t(D)}, "I8");
    dense("tok_embeddings.int8_w32_scales",
          {uint64_t(262144), uint64_t(D / 32)}, "F16");
    dense("output.int8_w32", {uint64_t(262144), uint64_t(D)}, "I8");
    dense("output.int8_w32_scales", {uint64_t(262144), uint64_t(D / 32)},
          "F16");
    exl3("mtp_linear", D, 2 * D, 12);
    for (auto name : {"mtp_norm.weight", "mtp_norm_h.weight", "mtp_norm_e.weight"})
      vector(name, D);
    // The pattern lists sublayers, so a layer number names the attention (or
    // dense FFN) sublayer and the MoE sublayer that follows it shares that
    // number: the MoE at pattern index i lives in layers.<i-1>.
    const int sublayers = int(cfg.pattern.size());
    auto connection = [&](const std::string &prefix, const char *side) {
      for (auto suffix : {".reader.read_logit", ".writer.write_logit",
                          ".writer.discount.retention_logit"})
        vector(prefix + side + "_connection" + suffix, 3);
    };
    for (int i = 0; i < sublayers + 2; i++) {
      bool draft = i >= sublayers;
      char kind = draft ? "*E"[i - sublayers] : cfg.pattern[i];
      char next = i + 1 < sublayers + 2 ? (i + 1 >= sublayers
                                               ? "*E"[i + 1 - sublayers]
                                               : cfg.pattern[i + 1])
                                        : ' ';
      auto base = draft ? "mtp_layers.0."
                        : "layers." + std::to_string(i - (kind == 'E')) + ".";
      bool attention = kind == 'M' || kind == '*';
      // A layer carries the FFN sublayer named by itself ('-') or by the MoE
      // entry that follows it.
      bool ffn = kind == '-' || next == 'E';
      if (attention)
        vector(base + "attention_norm.weight", D);
      if (ffn)
        vector(base + "ffn_norm.weight", D);
      if (!draft && attention)
        connection(base, "attention");
      if (!draft && ffn)
        connection(base, "ffn");
      if (kind == 'M') {
        exl3(base + "attention.wq", D, D, 12);
        exl3(base + "attention.wk", R * D, D, 12);
        exl3(base + "attention.wv", R * H * V, D, 12);
        exl3(base + "attention.wo", D, H * V, 12);
        exl3(base + "attention.wo_gate", H * V, D, 12);
        dense(base + "attention.q_conv1d.weight", {uint64_t(D), 4});
        dense(base + "attention.k_conv1d.weight", {uint64_t(R * D), 4});
        dense(base + "attention.v_conv1d.weight", {uint64_t(R * H * V), 4});
        dense(base + "attention.w_beta.weight", {uint64_t(H * R), uint64_t(D)});
        dense(base + "attention.w_decay.weight", {uint64_t(H), uint64_t(D)});
        vector(base + "attention.decay.A_log", H);
        vector(base + "attention.decay.dt_bias", H);
        vector(base + "attention.o_norm.weight", H * V);
      } else if (kind == '*') {
        exl3(base + "attention.wq", 4096, D, 12);
        exl3(base + "attention.wk", 256, D, 12);
        exl3(base + "attention.wv", 256, D, 12);
        exl3(base + "attention.wo", D, 4096, 12);
        dense(base + "attention.indexer.wq_b.weight",
              {uint64_t(512), uint64_t(D)});
        dense(base + "attention.indexer.wk.weight",
              {uint64_t(128), uint64_t(D)});
        dense(base + "attention.indexer.weights_proj.weight",
              {uint64_t(4), uint64_t(D)});
        for (std::string key : {"weight", "bias"}) {
          vector(base + "attention.indexer.k_norm." + key, 128);
          vector(base + "attention.indexer.q_input_norm." + key, D);
        }
      } else if (kind == '-') {
        exl3(base + "ffn.ffn.w1", 4 * D, D, 12);
        exl3(base + "ffn.ffn.w2", D, 4 * D, 12);
      } else {
        exl3(base + "shared_experts.w1", F, D, 12);
        exl3(base + "shared_experts.w2", D, F, 12);
        dense(base + "gate.weight", {uint64_t(E), uint64_t(D)});
        vector(base + "router_biases", E, "F32");
        dense(base + "routed_expert_down_proj.weight",
              {uint64_t(L), uint64_t(D)});
        dense(base + "routed_expert_up_proj.weight",
              {uint64_t(D), uint64_t(L)});
        vector(base + "routed_expert_norm.weight", L);
        vector(base + "shortcut_moe_pre_norm.weight", D);
        if (!draft)
          vector(base + "shortcut_moe_reader.read_logit", 3);
        for (int id = 0; id < E; id++) {
          auto prefix = base + "experts." + std::to_string(id) + ".";
          exl3(prefix + "w1", F, L, 6);
          exl3(prefix + "w2", L, F, 7);
        }
      }
    }
    require(used.size() == tensors.size());
  }
};

// ---------------------------------------------------------------------------
// Hot/cold placement
// ---------------------------------------------------------------------------
struct Exl3Sizes {
  uint64_t resident = 0;   // non-routed bytes that stay on the GPU
  uint64_t expert = 0;     // bytes per routed expert
  uint64_t workspace = 0;  // activations, KV/index cache, scratch
  int groups = 0;          // MoE layer groups, trunk plus MTP
  int experts = 0;         // routed experts per group
};

struct Exl3Plan {
  uint64_t resident = 0, experts = 0, vram = 0, uma = 0;
  // Hot expert slots per group, in pattern order, followed by MTP.
  std::vector<int> hot;

  int hot_experts() const {
    int n = 0;
    for (auto h : hot)
      n += h;
    return n;
  }
  double hot_fraction() const {
    return hot.empty() ? 0 : double(hot_experts()) / (double(hot.size()) * E);
  }
  // Same ranking rule as native.hpp Placement::assign.
  std::array<bool, E> assign(size_t group,
                             std::span<const uint64_t> hits = {}) const {
    require(group < hot.size() && (hits.empty() || hits.size() == E));
    std::array<int, E> order;
    std::iota(order.begin(), order.end(), 0);
    if (!hits.empty())
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return hits[a] > hits[b]; });
    std::array<bool, E> placement{};
    for (int i = 0; i < hot[group]; i++)
      placement[order[i]] = true;
    return placement;
  }
};

inline Exl3Sizes exl3_sizes(const Exl3Stats &s,
                            uint64_t workspace = 3 * GiB / 2) {
  require(s.groups > 0 && s.experts > 0 && s.expert > 0);
  return Exl3Sizes{s.resident(), s.expert, workspace, s.groups, s.experts};
}

// Fill the 31 GiB R9700 first (non-routed weights, workspace, then as many
// routed experts as fit) and leave the remainder for the 8060S UMA.
inline Exl3Plan plan_exl3(const Exl3Sizes &s, uint64_t gpu = 31 * GiB,
                          uint64_t host = 96 * GiB) {
  require(s.groups > 0 && s.experts > 0 && s.expert > 0);
  uint64_t fixed = s.resident + s.workspace;
  require(fixed <= gpu);
  uint64_t all = uint64_t(s.groups) * uint64_t(s.experts);
  uint64_t slots = std::min(all, (gpu - fixed) / s.expert);
  uint64_t cold = (all - slots) * s.expert + s.workspace;
  require(cold <= host);
  Exl3Plan plan{fixed, slots * s.expert, fixed + slots * s.expert, cold, {}};
  for (int i = 0; i < s.groups; i++)
    plan.hot.push_back(int(slots / uint64_t(s.groups) +
                           (uint64_t(i) < slots % uint64_t(s.groups))));
  return plan;
}

} // namespace nano
