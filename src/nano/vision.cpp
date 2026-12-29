#include "vision.hpp"
#include "checkpoint.hpp"
#include "uka/image.hpp"
#include "uka/vision_cpu.hpp"

namespace nano::vision {
namespace {
namespace mm = uka::mm;
namespace fs = std::filesystem;

fs::path original(const Config &config) {
  auto has_index = [](const fs::path &path) {
    return fs::is_regular_file(path / "consolidated.safetensors.index.json");
  };
  if (!config.weights.empty()) {
    if (has_index(config.weights))
      return config.weights;
  } else if (!config.model.empty()) {
    auto path = config.model.lexically_normal();
    if (path.filename().empty())
      path = path.parent_path();
    if (has_index(path))
      return path;
    constexpr std::string_view suffix = "-EXL3-INT8";
    auto name = path.filename().string();
    if (name.ends_with(suffix)) {
      auto sibling = path.parent_path() / name.substr(0, name.size() - suffix.size());
      if (has_index(sibling))
        return sibling;
    }
  }
  throw std::invalid_argument(
      "specify the original Nano checkpoint with --vision-model DIR");
}

std::unique_ptr<mm::Tower> load(const Config &config) {
  auto path = original(config);
  std::ifstream params(path / "params.json");
  auto root = document(std::string(std::istreambuf_iterator<char>(params), {}));
  const auto &v = field(root, "vision_encoder");
  constexpr int d = 2048, f = 6144, layers = 30, heads = 16;
  auto a = mm::pixtral();
  if (number(root, "dim") != D || number(v, "hidden_size") != d ||
      number(v, "intermediate_size") != f || number(v, "num_hidden_layers") != layers ||
      number(v, "num_attention_heads") != heads || number(v, "num_channels") != 3 ||
      number(v, "patch_size") != unsigned(a.patch) ||
      number(v, "spatial_merge_size") != unsigned(a.merge) ||
      number(v, "max_image_size") != unsigned(a.max_side) ||
      number(v, "image_token_id") != unsigned(a.image_pad) ||
      number(v, "image_break_token_id") != unsigned(a.separator) ||
      number(v, "image_end_token_id") != unsigned(a.image_end) ||
      str(v, "mm_projector_id") != "patch_merge" || flag(v, "adapter_bias") ||
      !flag(v, "add_pre_mm_projector_layer_norm") ||
      !flag(v, "projector_gelu_tanh_approximate"))
    throw std::invalid_argument("incompatible Nano vision_encoder configuration");

  Checkpoint ck(path, false, Checkpoint::Scope::Vision);
  auto tower = std::make_unique<mm::Tower>();
  tower->model = mm::Model::Pixtral;
  tower->heads = heads;
  tower->theta = field(v, "rope_theta", Json::Number).nval;
  tower->epsilon = field(root, "norm_eps", Json::Number).nval;
  auto read = [&](std::string name, std::vector<int> shape) {
    auto entry = ck.weights.extract(name + ".weight");
    if (!entry || entry.mapped().type != "BF16" || entry.mapped().shape != shape)
      throw std::invalid_argument("unexpected Nano vision tensor: " + name);
    const auto &w = entry.mapped();
    std::vector<uint16_t> raw(w.bytes / 2);
    ck.read(w, raw.data());
    return raw;
  };
  auto scale = [&](const std::string &name) {
    auto raw = read(name, {d});
    Vec result(raw.size());
    std::transform(raw.begin(), raw.end(), result.begin(),
                   [](uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); });
    return result;
  };
  auto matrix = [&](const std::string &name, int out, int in, bool rotary = false) {
    auto raw = read(name, {out, in});
    if (rotary) {
      // Mistral stores adjacent real/imaginary Q,K pairs. CpuEncoder
      // rotates the two halves of each head against each other.
      constexpr int head = d / heads;
      std::vector<uint16_t> split(raw.size());
      for (int row = 0; row < out; ++row) {
        int src = row / head * head + row % (head / 2) * 2 + (row % head) / (head / 2);
        std::copy_n(raw.data() + src * in, in, split.data() + row * in);
      }
      raw.swap(split);
    }
    return mm::Linear{out, {}, {}, std::move(raw)};
  };
  tower->patch = {d, {}, {}, read("vision_encoder.patch_conv", {d, 3, a.patch, a.patch})};
  tower->pre.scale = scale("vision_encoder.ln_pre");
  for (int i = 0; i < layers; ++i) {
    auto &b = tower->layers.emplace_back();
    auto base = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
    b.attention.scale = scale(base + "attention_norm");
    b.q = matrix(base + "attention.wq", d, d, true);
    b.k = matrix(base + "attention.wk", d, d, true);
    b.v = matrix(base + "attention.wv", d, d);
    b.output = matrix(base + "attention.wo", d, d);
    b.ffn.scale = scale(base + "ffn_norm");
    b.gate = matrix(base + "feed_forward.w1", f, d);
    b.down = matrix(base + "feed_forward.w2", d, f);
    b.up = matrix(base + "feed_forward.w3", f, d);
  }
  tower->post.scale = scale("pre_mm_projector_norm");
  tower->merger = matrix("patch_merger.merging_layer", d, d * a.merge * a.merge);
  tower->fc1 = matrix("vision_language_adapter.w_in", D, d);
  tower->fc2 = matrix("vision_language_adapter.w_out", D, D);
  require(ck.weights.empty());
  return tower;
}
} // namespace

Image file(size_t offset, const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::invalid_argument("cannot open image: " + path.string());
  std::vector<uint8_t> data(std::istreambuf_iterator<char>(in), {});
  return {offset, mm::still_image(data)};
}

Image inline_image(size_t offset, const std::string &url) {
  auto pos = mm::inline_image_base64_payload_pos(url);
  if (pos == std::string::npos || pos == url.size())
    throw std::invalid_argument("image_url requires data:image/...;base64,...");
  auto payload = url.substr(pos);
  auto end = payload.find_first_not_of(
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/");
  if ((end != std::string::npos && payload.substr(end) != "=" &&
       payload.substr(end) != "==") ||
      payload.size() % 4 != 0)
    throw std::invalid_argument("invalid base64 image");
  return {offset, mm::still_image(mm::decode_base64(payload))};
}

std::vector<uka::VisionInjection> prepare(const Config &config, std::vector<int> &ids,
                                          std::vector<Image> images, int limit) {
  if (images.empty())
    return {};
  std::vector<mm::Part> parts;
  size_t cursor = 0;
  for (auto &image : images) {
    require(cursor <= image.offset && image.offset <= ids.size());
    parts.emplace_back(mm::Tokens(ids.begin() + cursor, ids.begin() + image.offset));
    parts.emplace_back(std::move(image.media));
    cursor = image.offset;
  }
  parts.emplace_back(mm::Tokens(ids.begin() + cursor, ids.end()));
  mm::CpuEncoder encoder([&] { return load(config); });
  auto prompt = mm::prepare(parts, mm::pixtral(), encoder, D, {.max_tokens = limit});
  ids = std::move(prompt.ids);
  return std::move(prompt.injections);
}
} // namespace nano::vision
