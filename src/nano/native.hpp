#pragma once
#include "reference.hpp"
#include "uka/server_json.hpp"
#include <istream>
#include <map>
#include <string>

namespace nano {
using Json = uka::JsonVal;
inline Json document(const std::string &text) {
  uka::JsonParser p{text.data(), text.data() + text.size()};
  Json j;
  require(p.parse_value(j));
  p.skip_ws();
  require(p.p == p.end && j.type == Json::Object);
  return j;
}
inline const Json &field(const Json &j, const char *key,
                         Json::Type type = Json::Object) {
  auto v = j.get(key);
  require(v && v->type == type &&
          std::count(j.obj_keys.begin(), j.obj_keys.end(), key) == 1);
  return *v;
}
inline uint64_t integer(const Json &j) {
  require(j.type == Json::Number && j.nval >= 0 &&
          j.nval <= 9007199254740991. && std::floor(j.nval) == j.nval);
  return uint64_t(j.nval);
}
inline std::string str(const Json &j, const char *k) {
  return field(j, k, Json::String).sval;
}
inline bool flag(const Json &j, const char *k) {
  return field(j, k, Json::Bool).bval;
}
inline uint64_t number(const Json &j, const char *k) {
  return integer(field(j, k, Json::Number));
}

// Only accept dimensions implemented by the synthetic Nano kernels.
struct Native {
  std::string pattern;
  uint64_t context, depth;
  bool draft_fp8;
  static Native read(std::istream &in) {
    const auto j =
        document(std::string(std::istreambuf_iterator<char>(in), {}));
    auto pattern = str(j, "hybrid_layer_pattern");
    require(number(j, "n_layers") == 72 && pattern.size() == 72 &&
            number(j, "dim") == D && number(j, "hidden_dim") == 4 * D &&
            number(j, "n_heads") == 16 && number(j, "n_kv_heads") == 1 &&
            number(j, "head_dim") == 256);
    for (auto [kind, count] : std::array<std::pair<char, int>, 4>{
             {{'M', 32}, {'*', 8}, {'E', 28}, {'-', 4}}})
      require(std::count(pattern.begin(), pattern.end(), kind) == count);
    auto &g = field(j, "gdp");
    require(number(g, "n_qk_heads") == H && number(g, "n_v_heads") == H &&
            number(g, "qk_head_dim") == K && number(g, "v_head_dim") == V &&
            number(g, "conv_kernel_size") == 4 &&
            number(g, "num_householder") == R);
    auto &m = field(j, "moe");
    require(number(m, "num_experts") == E &&
            number(m, "num_experts_per_tok") == A &&
            number(m, "expert_hidden_dim") == F &&
            number(m, "expert_latent_dim") == L &&
            flag(m, "shortcut_moe_pos1") &&
            str(m, "experts_fake_quant") == "mxfp4" &&
            field(m, "routed_scale", Json::Number).nval == 3.16);
    auto &wide = field(field(j, "residual"), "wide_residual");
    require(
        number(wide, "num_residuals") == 3 && !flag(wide, "wide_embedding") &&
        field(field(wide, "retention"), "max_forget", Json::Number).nval == .1);
    auto &mtp = field(j, "mtp");
    require(number(mtp, "n_layers") == 1 && number(mtp, "depth") == 3 &&
            str(mtp, "target_activation_layers") == "-1" &&
            str(mtp, "norm_strategy") == "megatron" &&
            flag(mtp, "is_moe") && flag(mtp, "shortcut_moe"));
    for (auto obj : {&j, &mtp}) {
      auto &d = field(*obj, "dsa");
      require(number(d, "topk") == 2048 && number(d, "n_heads") == 4 &&
              number(d, "head_dim") == 128 && number(d, "rope_head_dim") == 0 &&
              flag(d, "fp8_indexer"));
    }
    auto &q = field(j, "quantization");
    require(flag(field(j, "dsa"), "fp8_kv_cache") &&
            number(q, "block_size_in") == 32 &&
            number(q, "block_size_out") == 1 &&
            str(q, "qformat_weight") == "fp8_e4m3" &&
            str(q, "qformat_act") == "fp8_e4m3" &&
            flag(q, "use_ue8m0_for_qscales") &&
            flag(field(j, "converted"), "PackMxfp4RoutedExperts"));
    auto limit = number(j, "max_position_embeddings");
    require(limit > 0 && limit <= 1048576);
    return {pattern, limit, number(mtp, "depth"),
            flag(field(mtp, "dsa"), "fp8_kv_cache")};
  }
};
constexpr uint64_t GiB = 1ull << 30;
struct Placement {
  uint64_t cache, vram, uma;
  // Number of hot slots per layer, in pattern order, followed by MTP.
  std::vector<int> hot;
  // With no traffic profile use expert ID order. Otherwise rank by
  // frequency with deterministic tie breaking.
  std::array<bool, E> assign(size_t layer,
                             std::span<const uint64_t> hits = {}) const {
    require(layer < hot.size() && (hits.empty() || hits.size() == E));
    std::array<int, E> order;
    std::iota(order.begin(), order.end(), 0);
    if (!hits.empty())
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return hits[a] > hits[b]; });
    std::array<bool, E> placement{};
    for (int i = 0; i < hot[layer]; i++)
      placement[order[i]] = true;
    return placement;
  }
};
inline Placement plan(const Native &cfg, uint64_t context,
                      uint64_t gpu = 31 * GiB, uint64_t host = 96 * GiB) {
  require(context && context <= cfg.context && cfg.context <= 1048576);
  // P0 text-only non-routed weight estimate rounded up, plus scratch.
  constexpr uint64_t trunk = 965 * GiB / 100, workspace = 3 * GiB / 2;
  constexpr uint64_t expert = uint64_t(F) * L * 34 / 32;
  constexpr uint64_t state =
      H * (K * V + 3 * ((1 + R) * K + R * V)) * sizeof(float);
  // One index key, K and V per position. Allow FP32 scales per 32 codes.
  constexpr uint64_t index = 128 + 16, kv = 512 + 64;
  auto layers = [&](char c) -> uint64_t {
    return std::count(cfg.pattern.begin(), cfg.pattern.end(), c);
  };
  uint64_t cache = context * (layers('*') * (index + kv) + index +
                              (cfg.draft_fp8 ? kv : 1024));
  uint64_t fixed = trunk + workspace + cache + layers('M') * state * 2;
  require(fixed <= gpu);
  auto groups = layers('E') + 1;
  auto slots = std::min(groups * E, (gpu - fixed) / expert);
  uint64_t cold = (groups * E - slots) * expert + workspace;
  require(cold <= host);
  Placement result{cache, fixed + slots * expert, cold, {}};
  uint64_t i = 0;
  for (char c : cfg.pattern + "E")
    result.hot.push_back(c == 'E' ? int(slots / groups + (i++ < slots % groups))
                                  : 0);
  return result;
}

// Small byte-addressed safetensors fixtures. Reject holes, overlaps, trailing
// data and shapes inconsistent with the declared byte intervals.
struct Tensor {
  std::string dtype;
  std::vector<uint64_t> shape;
  std::vector<byte> data;
};
inline std::map<std::string, Tensor> read_tensors(std::istream &in) {
  uint64_t n = 0;
  for (int i = 0; i < 8; i++) {
    int b = in.get();
    require(b >= 0);
    n |= uint64_t(b) << (8 * i);
  }
  require(n && n <= 16 * 1024 * 1024);
  std::string header(n, ' ');
  require(bool(in.read(header.data(), n)));
  auto root = document(header);
  std::map<std::string, Tensor> tensors;
  std::map<uint64_t, Tensor *> order;
  uint64_t total = 0;
  for (auto &name : root.obj_keys) {
    if (name == "__metadata__")
      continue;
    auto &entry = field(root, name.c_str());
    auto &t = tensors[name];
    t.dtype = str(entry, "dtype");
    require(t.dtype == "U8" || t.dtype == "F8_E4M3" || t.dtype == "F8_E8M0" ||
            t.dtype == "BF16");
    uint64_t size = t.dtype == "BF16" ? 2 : 1;
    for (auto &dim : field(entry, "shape", Json::Array).arr) {
      auto d = integer(dim);
      require(d && d <= (64ull << 20) / size);
      size *= d;
      t.shape.push_back(d);
    }
    auto &o = field(entry, "data_offsets", Json::Array).arr;
    require(o.size() == 2 && integer(o[0]) + size == integer(o[1]) &&
            integer(o[1]) <= (64ull << 20));
    require(order.emplace(integer(o[0]), &t).second);
    total += size;
    require(total <= (64ull << 20));
    t.data.resize(size);
  }
  uint64_t pos = 0;
  for (auto [start, t] : order) {
    require(pos == start &&
            in.read(reinterpret_cast<char *>(t->data.data()), t->data.size()));
    pos += t->data.size();
  }
  require(pos && in.peek() == EOF);
  return tensors;
}
} // namespace nano
