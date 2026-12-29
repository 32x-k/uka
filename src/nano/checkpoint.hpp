#pragma once
#include "native.hpp"
#include <filesystem>
#include <fstream>
#include <set>
namespace nano {
struct Weight {
  std::string type;
  std::vector<int> shape;
  int shard;
  uint64_t pos, bytes;
  int expert = -1;
};
struct Checkpoint {
  Native cfg{};
  std::map<std::string, Weight> weights;
  std::array<std::ifstream, 4> files;
  enum class Scope { Language, Vision };
  explicit Checkpoint(const std::filesystem::path &dir, bool mtp = false,
                      Scope scope = Scope::Language) {
    const bool vision = scope == Scope::Vision;
    auto visual = [](const std::string &key) {
      return key.starts_with("vision_") || key.starts_with("patch_merger.") ||
             key.starts_with("pre_mm_projector_norm.");
    };
    if (!vision) {
      std::ifstream params(dir / "params.json");
      cfg = Native::read(params);
    }
    std::ifstream index(dir / "consolidated.safetensors.index.json");
    auto j = document(std::string(std::istreambuf_iterator<char>(index), {}));
    auto &wm = field(j, "weight_map");
    std::map<std::string, std::string> pending;
    for (size_t i = 0; i < wm.obj_keys.size(); i++) {
      auto &v = wm.obj_vals[i];
      if (vision && !visual(wm.obj_keys[i]))
        continue;
      require(v.type == Json::String &&
              pending.emplace(wm.obj_keys[i], v.sval).second);
    }
    uint64_t total = 0;
    for (int i = 0; i < 4; i++) {
      auto name =
          "consolidated-0000" + std::to_string(i + 1) + "-of-00004.safetensors";
      if (vision && std::ranges::none_of(pending, [&](const auto &entry) {
            return entry.second == name;
          }))
        continue;
      auto &in = files[i];
      in.exceptions(std::ios::failbit | std::ios::badbit);
      in.open(dir / name, std::ios::binary);
      uint64_t n;
      in.read(reinterpret_cast<char *>(&n), 8);
      require(n > 0 && n <= 64 * 1024 * 1024);
      std::string h(n, ' ');
      in.read(h.data(), n);
      auto header = document(h);
      std::map<uint64_t, uint64_t> ranges;
      for (size_t k = 0; k < header.obj_keys.size(); k++) {
        auto &key = header.obj_keys[k];
        if (key == "__metadata__")
          continue;
        if (vision && !visual(key))
          continue;
        require(pending.at(key) == name);
        pending.erase(key);
        auto &v = header.obj_vals[k];
        auto &off = field(v, "data_offsets", Json::Array).arr;
        require(off.size() == 2);
        auto a = integer(off[0]), b = integer(off[1]);
        require(b > a && ranges.emplace(a, b).second);
        Weight w{str(v, "dtype"), {}, i, n + 8 + a, b - a};
        uint64_t bytes = w.type == "BF16"  ? 2
                         : w.type == "F32" ? 4
                         : w.type == "U8"  ? 1
                                           : 0;
        require(bytes > 0);
        for (auto &dim : field(v, "shape", Json::Array).arr) {
          auto d = integer(dim);
          require(d > 0 && d <= INT32_MAX && bytes <= w.bytes / d);
          bytes *= d;
          w.shape.push_back(int(d));
        }
        require(bytes == w.bytes);
        if (vision || (mtp && key.starts_with("mtp_")) || key.starts_with("layers.") ||
            key == "tok_embeddings.weight" || key == "output.weight" ||
            key == "norm.weight" || key == "wide_residual_readout.read_logit")
          weights.emplace(key, std::move(w));
        else
          require(key.starts_with("mtp_") || visual(key));
      }
      uint64_t end = 0;
      for (auto [a, b] : ranges) {
        require(vision ? a >= end : a == end);
        end = b;
      }
      auto size = std::filesystem::file_size(dir / name);
      require(vision ? n + 8 + end <= size : n + 8 + end == size);
      total += end;
    }
    if (vision) {
      require(pending.empty() && !weights.empty());
      return;
    }
    require(pending.empty() &&
            total == number(field(j, "metadata"), "total_size"));
    validate(mtp);
  }
  void read(const Weight &w, void *dest) {
    auto &in = files.at(w.shard);
    in.seekg(w.pos);
    in.read(static_cast<char *>(dest), w.bytes);
  }
  void validate(bool mtp = false) {
    std::set<std::string> used;
    std::string base;
    auto check = [&](std::string suffix, std::vector<int> dims,
                     std::string type = "BF16", int expert = -1) {
      auto key = base + suffix;
      auto it = weights.find(key);
      if (it == weights.end() || it->second.type != type ||
          it->second.shape != dims || !used.insert(key).second)
        throw std::runtime_error("unexpected tensor: " + key);
      it->second.expert = expert;
    };
    auto matrix = [&](std::string name, int rows, int cols = D,
                      bool mx = false) {
      check(name + ".weight", {rows, cols});
      if (mx)
        check(name + ".qscale_weight", {rows, cols / 32}, "F32");
    };
    matrix("tok_embeddings", 262144);
    matrix("output", 262144);
    check("norm.weight", {D});
    check("wide_residual_readout.read_logit", {3});
    if (mtp) {
      matrix("mtp_linear", D, 2 * D, true);
      for (auto key :
           {"mtp_norm.weight", "mtp_norm_h.weight", "mtp_norm_e.weight"})
        check(key, {D});
    }
    for (int i = 0; i < (mtp ? 74 : 72); i++) {
      bool draft = i >= 72;
      char kind = draft ? "*E"[i - 72] : cfg.pattern[i];
      if (!draft && kind == 'E')
        require(i > 0 &&
                (cfg.pattern[i - 1] == 'M' || cfg.pattern[i - 1] == '*'));
      base = draft ? "mtp_layers.0."
                   : "layers." + std::to_string(i - (kind == 'E')) + ".";
      std::string part = kind == 'M' || kind == '*' ? "attention" : "ffn";
      check(part + "_norm.weight", {D});
      if (!draft) {
        check(part + "_connection.reader.read_logit", {3});
        check(part + "_connection.writer.write_logit", {3});
        check(part + "_connection.writer.discount.retention_logit", {3});
      }
      if (kind == 'M') {
        for (auto [c, n] : std::array<std::pair<std::string, int>, 3>{
                 {{"q", D}, {"k", R * D}, {"v", R * H * V}}}) {
          matrix("attention.w" + c, n);
          check("attention." + c + "_conv1d.weight", {n, 4});
        }
        matrix("attention.wo", D, H * V);
        matrix("attention.wo_gate", H * V);
        matrix("attention.w_beta", H * R);
        matrix("attention.w_decay", H);
        check("attention.decay.A_log", {H});
        check("attention.decay.dt_bias", {H});
        check("attention.o_norm.weight", {H * V});
      } else if (kind == '*') {
        matrix("attention.wq", 4096, D, true);
        matrix("attention.wk", 256, D, true);
        matrix("attention.wv", 256, D, true);
        matrix("attention.wo", D, 4096, true);
        matrix("attention.indexer.wq_b", 512, D, true);
        matrix("attention.indexer.wk", 128);
        matrix("attention.indexer.weights_proj", 4);
        for (std::string key : {"weight", "bias"}) {
          check("attention.indexer.k_norm." + key, {128});
          check("attention.indexer.q_input_norm." + key, {D});
        }
      } else if (kind == '-') {
        matrix("ffn.ffn.w1", 4 * D, D, true);
        matrix("ffn.ffn.w2", D, 4 * D, true);
      } else {
        matrix("shared_experts.w1", F, D, true);
        matrix("shared_experts.w2", D, F, true);
        matrix("gate", E);
        matrix("routed_expert_down_proj", L);
        matrix("routed_expert_up_proj", D, L);
        check("routed_expert_norm.weight", {L});
        check("router_biases", {E}, "F32");
        check("shortcut_moe_pre_norm.weight", {D});
        if (!draft)
          check("shortcut_moe_reader.read_logit", {3});
        for (int id = 0; id < E; id++) {
          auto prefix = "experts." + std::to_string(id) + ".";
          check(prefix + "w1.weight", {F, L / 2}, "U8", id);
          check(prefix + "w1.weight_scale", {F, L / 32}, "U8", id);
          check(prefix + "w2.weight", {L, F / 2}, "U8", id);
          check(prefix + "w2.weight_scale", {L, F / 32}, "U8", id);
        }
      }
    }
    require(used.size() == weights.size());
  }
};
} // namespace nano
