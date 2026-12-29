#include "uka/exl3.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <json-c/json.h>
#include <limits>
#include <map>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace uka {
namespace {
using Json = std::shared_ptr<json_object>;
Json own(json_object *obj) { return Json(obj, json_object_put); }
json_object *field(json_object *obj, const std::string &key) {
  return json_object_object_get(obj, key.c_str());
}
std::string str(json_object *obj) {
  return json_object_is_type(obj, json_type_string)
             ? json_object_get_string(obj)
             : "";
}
bool integer(json_object *arr, size_t i, size_t &value) {
  auto *v = json_object_array_get_idx(arr, i);
  if (!json_object_is_type(v, json_type_int) || json_object_get_int64(v) < 0)
    return false;
  value = json_object_get_uint64(v);
  return true;
}
std::string json_repr(json_object *obj) {
  if (!obj) return "<absent>";
  const char *text = json_object_to_json_string(obj);
  return text ? text : "<invalid>";
}
bool json_number(json_object *obj, double &value) {
  if (!json_object_is_type(obj, json_type_double) &&
      !json_object_is_type(obj, json_type_int))
    return false;
  value = json_object_get_double(obj);
  return true;
}
struct Shard {
  void *data = MAP_FAILED;
  size_t size = 0, start = 0;
  std::string full_path;
  Json header;
  ~Shard() {
    if (data != MAP_FAILED)
      munmap(data, size);
  }
  bool open(const std::filesystem::path &path) {
    full_path = path.string();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
      return false;
    struct stat st{};
    if (!fstat(fd, &st) && st.st_size >= 8) {
      size = st.st_size;
      data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    if (data == MAP_FAILED)
      return false;
    uint64_t len;
    memcpy(&len, data, 8);
    if (!len || len > 100000000 || len > size - 8)
      return false;
    start = 8 + len;
    auto *parser = json_tokener_new();
    json_tokener_set_flags(parser, JSON_TOKENER_STRICT);
    header = own(json_tokener_parse_ex(
        parser, static_cast<const char *>(data) + 8, len));
    json_tokener_free(parser);
    return json_object_is_type(header.get(), json_type_object);
  }
};
struct Tensor {
  std::vector<size_t> shape;
  std::string dtype;
  const void *ptr{};
  size_t bytes{};
};
} // namespace

struct Exl3Checkpoint::Impl {
  std::filesystem::path dir;
  Json index;
  Exl3Codebook cb = Exl3Codebook::ThreeInst;
  double nominal_bpw = 0.0;
  std::string quant_identity;
  std::map<std::string, std::unique_ptr<Shard>, std::less<>> shards;
  // String values point into the immutable index for this checkpoint.
  std::string_view location(const std::string &name) const {
    auto *file = field(field(index.get(), "weight_map"), name);
    return json_object_is_type(file, json_type_string) ? json_object_get_string(file) : "";
  }
  bool tensor(const std::string &name, Tensor &t) {
    const auto file = location(name);
    auto it = shards.find(file);
    if (it == shards.end()) {
      if (file.empty() || std::filesystem::path(file).filename() != file)
        return false;
      auto s = std::make_unique<Shard>();
      if (!s->open(dir / file))
        return false;
      it = shards.emplace(file, std::move(s)).first;
    }
    const auto &shard = it->second;
    auto obj = field(shard->header.get(), name);
    auto shape = field(obj, "shape"), offsets = field(obj, "data_offsets");
    size_t a, b;
    if (!json_object_is_type(shape, json_type_array) ||
        !json_object_is_type(offsets, json_type_array) ||
        json_object_array_length(offsets) != 2 || !integer(offsets, 0, a) ||
        !integer(offsets, 1, b) || b < a || b > shard->size - shard->start)
      return false;
    t.shape.reserve(json_object_array_length(shape));
    for (size_t i = 0; i < json_object_array_length(shape); ++i) {
      size_t dim;
      if (!integer(shape, i, dim))
        return false;
      t.shape.push_back(dim);
    }
    t.dtype = str(field(obj, "dtype"));
    t.ptr = static_cast<const char *>(shard->data) + shard->start + a;
    t.bytes = b - a;
    return true;
  }
  // Maps a tensor pointer back to its backing shard file + byte offset.
  bool locate(const void *ptr, std::string &path, uint64_t &off) const {
    auto p = static_cast<const char *>(ptr);
    for (const auto &[file, shard] : shards) {
      const char *base = static_cast<const char *>(shard->data);
      if (p >= base && p < base + shard->size) {
        path = shard->full_path;
        off = uint64_t(p - base);
        return true;
      }
    }
    return false;
  }
};

// Read only the immutable index, independent of the loader's lazy mappings.
// Shards can include vision or draft tensors that the main model never uses.
// A mixed shard needs its header to bound the language-model range.
std::vector<Exl3Checkpoint::ReadRange> Exl3Checkpoint::language_ranges(
    bool (*include_file)(const std::string &)) const {
  if (!impl) return {};
  auto active = [](std::string_view name) {
    return name.starts_with("model.language_model.") || name.starts_with("lm_head.");
  };
  std::map<std::string_view, unsigned> files;
  json_object_object_foreach(field(impl->index.get(), "weight_map"), name, file) {
    if (json_object_is_type(file, json_type_string))
      files[json_object_get_string(file)] |= active(name) ? 1u : 2u;
  }
  std::vector<ReadRange> ranges;
  for (const auto& [file_name, mask] : files) {
    const std::filesystem::path leaf(file_name);
    if (!(mask & 1) || leaf.filename() != leaf || leaf.extension() != ".safetensors") continue;
    const auto path = impl->dir / leaf;
    if (include_file && !include_file(path.string())) continue;
    std::error_code ec;
    size_t end = std::filesystem::file_size(path, ec);
    if (ec) continue;
    size_t first = 0;
    if (mask & 2) {
      Shard shard;
      if (!shard.open(path)) continue;
      first = shard.size;
      end = 0;
      json_object_object_foreach(shard.header.get(), tensor, meta) {
        if (!active(tensor) || !json_object_is_type(meta, json_type_object)) continue;
        auto offsets = field(meta, "data_offsets");
        size_t a, b;
        if (!json_object_is_type(offsets, json_type_array) ||
            json_object_array_length(offsets) != 2 || !integer(offsets, 0, a) ||
            !integer(offsets, 1, b) || b <= a || b > shard.size - shard.start)
          continue;
        first = std::min(first, shard.start + a);
        end = std::max(end, shard.start + b);
      }
    }
    if (first < end) ranges.push_back({path.string(), first, end});
  }
  return ranges;
}

bool Exl3Checkpoint::open(const std::string &directory, std::string &error) {
  auto next = std::make_shared<Impl>();
  next->dir = directory;
  auto path = next->dir / "quantization_config.json";
  bool embedded = access(path.c_str(), F_OK) != 0;
  auto config = own(json_object_from_file(
      (embedded ? next->dir / "config.json" : path).c_str()));
  auto quant =
      embedded ? field(config.get(), "quantization_config") : config.get();
  auto cb = str(field(quant, "codebook"));
  if (!quant || (!cb.empty() && cb != "mul1" && cb != "mcg" && cb != "3inst")) {
    error = "invalid EXL3 quantization config";
    return false;
  }
  if (cb == "mul1")
    next->cb = Exl3Codebook::MUL1;
  if (cb == "mcg")
    next->cb = Exl3Codebook::MCG;
  double bits = 0.0;
  if (json_number(field(quant, "bits"), bits)) next->nominal_bpw = bits;
  const char *effective_cb = next->cb == Exl3Codebook::MUL1 ? "mul1" :
                             next->cb == Exl3Codebook::MCG ? "mcg" : "3inst";
  next->quant_identity = std::string("codebook=") + effective_cb +
      ";version=" + json_repr(field(quant, "version")) +
      ";bits=" + json_repr(field(quant, "bits")) +
      ";head_bits=" + json_repr(field(quant, "head_bits")) +
      ";out_scales=" + json_repr(field(quant, "out_scales"));
  next->index = own(json_object_from_file(
      (next->dir / "model.safetensors.index.json").c_str()));
  if (!json_object_is_type(field(next->index.get(), "weight_map"),
                           json_type_object)) {
    error = "invalid safetensors index";
    return false;
  }
  impl = std::move(next);
  return true;
}

std::string Exl3Checkpoint::quant_identity() const {
  return impl ? impl->quant_identity : std::string();
}

double Exl3Checkpoint::nominal_bpw() const {
  return impl ? impl->nominal_bpw : 0.0;
}

bool Exl3Checkpoint::dense(const std::string& name, const std::vector<size_t>& shape,
                           const void*& data, bool& bf16, std::string& error) {
  Tensor t;
  size_t bytes = 2;
  for (auto dim : shape) bytes *= dim;
  if (!impl || !impl->tensor(name, t) || t.shape != shape || t.bytes != bytes ||
      (t.dtype != "F16" && t.dtype != "BF16")) {
    error = "Invalid dense EXL3 tensor: " + name;
    return false;
  }
  data = t.ptr;
  bf16 = t.dtype == "BF16";
  return true;
}

bool Exl3Checkpoint::matrix(const std::string &prefix, Exl3Matrix &result,
                            std::string &error) {
  Tensor t, u, v;
  if (!impl || !impl->tensor(prefix + ".trellis", t) ||
      !impl->tensor(prefix + ".suh", u) || !impl->tensor(prefix + ".svh", v)) {
    error = "missing or invalid tensors for " + prefix;
    return false;
  }
  if (u.dtype != "F16" || v.dtype != "F16" ||
      (t.dtype != "I16" && t.dtype != "U16") || u.shape.size() != 1 ||
      v.shape.size() != 1 || t.shape.size() != 3) {
    error = "invalid EXL3 dtype or rank";
    return false;
  }
  size_t k = u.shape[0], n = v.shape[0], words = t.shape[2];
  if (!k || !n || k > INT32_MAX || n > INT32_MAX || k % 128 || n % 128 ||
      words % 8 || words > 128 || !exl3_supported_rate(int(words / 8)) || t.shape[0] != k / 16 ||
      t.shape[1] != n / 16 || u.bytes != k * 2 || v.bytes != n * 2 ||
      t.bytes != (k * n / 256) * words * 2) {
    error = "unsupported EXL3 dimensions or payload size";
    return false;
  }
  auto cb = impl->cb;
  for (auto tag : {"mcg", "mul1"}) {
    if (impl->location(prefix + "." + tag).empty())
      continue;
    Tensor marker;
    if (!impl->tensor(prefix + "." + tag, marker)) {
      error = "invalid codebook marker";
      return false;
    }
    cb =
        std::string_view(tag) == "mcg" ? Exl3Codebook::MCG : Exl3Codebook::MUL1;
  }
  result = {t.ptr,
            u.ptr,
            v.ptr,
            int32_t(n),
            int32_t(k),
            uint8_t(words / 16),
            bool(words % 16),
            cb,
            t.bytes};
  return true;
}

bool Exl3Checkpoint::locate(const void *ptr, std::string &path,
                            uint64_t &off) const {
  return impl && impl->locate(ptr, path, off);
}

static _Float16 codeword(uint32_t x, Exl3Codebook cb) {
  auto half = [](uint16_t bits) { return std::bit_cast<_Float16>(bits); };
  if (cb == Exl3Codebook::MUL1) {
    x *= 0x83dcd12d;
    int sum = 0;
    for (int i = 0; i < 4; ++i, x >>= 8)
      sum += x & 255;
    // The product and sum of these particular dyadic values are exact in
    // double.
    return _Float16(std::fma(double(half(0x6400 + sum)), double(half(0x1eee)),
                             double(half(0xc931))));
  }
  x = cb == Exl3Codebook::MCG ? x * 0xcbac1fed : x * 89226354u + 64248484u;
  x = (x & 0x8fff8fff) ^ 0x3b603b60;
  return float(half(x)) + float(half(x >> 16));
}

static void rotate(float *p, int stride) {
  for (int step = 1; step < 128; step *= 2)
    for (int base = 0; base < 128; base += 2 * step)
      for (int i = 0; i < step; ++i) {
        auto &a = p[size_t(base + i) * stride];
        auto &b = p[size_t(base + i + step) * stride];
        float old = a;
        a += b;
        b = old - b;
      }
}
static bool valid_matrix_shape(const Exl3Matrix &w, int &words) {
  words = 8 * w.bits_x2();
  int k = w.cols, n = w.rows;
  return w.valid() && k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0 &&
         exl3_supported_rate(w.bits_x2()) &&
         w.trellis_bytes == size_t(k) * n / 256 * words * 2;
}

template <class TileIndex>
static std::vector<float> dequantize_impl(const Exl3Matrix &w,
                                          TileIndex tile_index) {
  int words = 0;
  if (!valid_matrix_shape(w, words))
    return {};
  int k = w.cols, n = w.rows;
  std::vector<float> dense(size_t(k) * n);
  for (int kt = 0; kt < k / 16; ++kt)
    for (int nt = 0; nt < n / 16; ++nt) {
      // Checkpoint tensors may start at an odd offset within the shard.
      uint16_t p[128];
      size_t tile = tile_index(kt, nt);
      std::memcpy(p,
                  static_cast<const std::byte *>(w.trellis) +
                      tile * words * sizeof(uint16_t),
                  words * sizeof(uint16_t));
      // Seed the rolling window with the ring's trailing 16 bits.
      uint16_t state = p[words - 2];
      for (int i = 0; i < 256; ++i) {
        int end = (i + 1) * w.bits_x2() / 2;
        for (int pos = i * w.bits_x2() / 2; pos < end; ++pos) {
          state = (state << 1) | ((p[(pos / 16) ^ 1] >> (15 - pos % 16)) & 1);
        }
        int lane = i / 8, j = i % 8;
        int row = kt * 16 + (lane % 4) * 2 + (j & 1) + (j & 2) * 4;
        int col = nt * 16 + lane / 4 + (j & 4) * 2;
        dense[size_t(col) * k + row] = codeword(state, w.cb);
      }
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < k; j += 128)
      rotate(&dense[size_t(i) * k + j], 1);
  for (int i = 0; i < n; i += 128)
    for (int j = 0; j < k; ++j)
      rotate(&dense[size_t(i) * k + j], k);
  std::vector<_Float16> suh(k), svh(n);
  std::memcpy(suh.data(), w.suh, suh.size() * sizeof(_Float16));
  std::memcpy(svh.data(), w.svh, svh.size() * sizeof(_Float16));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < k; ++j)
      dense[size_t(i) * k + j] *= float(suh[j]) * float(svh[i]) / 128;
  return dense;
}

std::vector<float> exl3_dequantize(const Exl3Matrix &w) {
  return dequantize_impl(w, [&](int kt, int nt) {
    return size_t(kt) * (w.rows / 16) + nt;
  });
}

// Maps a logical checkpoint tile to its ordinal in one of the wave32 layouts.
// Dimensions are tile counts (K/16, N/16), both multiples of eight because the
// supported matrices have K/N divisible by 128.
static bool wave32_tile_index(Exl3RepackLayout layout, int kt, int nt,
                              int ktiles, int ntiles, size_t &index) {
  if (kt < 0 || nt < 0 || kt >= ktiles || nt >= ntiles)
    return false;
  if (layout == Exl3RepackLayout::Gfx1201Gemv) {
    constexpr int kg = 4, ng = 8;
    const int ksb = ktiles / kg;
    index = (size_t(nt / ng) * ksb + kt / kg) * (kg * ng) +
            size_t(kt % kg) * ng + (nt % ng);
    return true;
  }
  if (layout == Exl3RepackLayout::Gfx1151Wmma) {
    constexpr int kg = 8;
    const int ksb = ktiles / kg;
    index = (size_t(nt) * ksb + kt / kg) * kg + (kt % kg);
    return true;
  }
  return false;
}

static bool valid_wave32_matrix(const Exl3Matrix &w, int &words,
                               std::string &error) {
  if (!valid_matrix_shape(w, words)) {
    error = "unsupported EXL3 dimensions or payload size";
    return false;
  }
  error.clear();
  return true;
}

bool exl3_wave32_repack(const Exl3Matrix &w, Exl3RepackLayout layout,
                        std::vector<uint16_t> &repacked, std::string &error) {
  int words = 0;
  if (!valid_wave32_matrix(w, words, error))
    return false;
  const int ktiles = w.cols / 16, ntiles = w.rows / 16;
  repacked.assign(size_t(ktiles) * ntiles * words, 0);
  const auto *src = static_cast<const std::byte *>(w.trellis);
  auto *dst = reinterpret_cast<std::byte *>(repacked.data());
  for (int kt = 0; kt < ktiles; ++kt)
    for (int nt = 0; nt < ntiles; ++nt) {
      size_t index;
      if (!wave32_tile_index(layout, kt, nt, ktiles, ntiles, index)) {
        error = "unsupported EXL3 wave32 repack layout";
        repacked.clear();
        return false;
      }
      const size_t native = size_t(kt) * ntiles + nt;
      std::memcpy(dst + index * words * sizeof(uint16_t),
                  src + native * words * sizeof(uint16_t),
                  words * sizeof(uint16_t));
    }
  error.clear();
  return true;
}

bool exl3_wave32_unrepack(const Exl3Matrix &w, Exl3RepackLayout layout,
                          const std::vector<uint16_t> &repacked,
                          std::vector<uint16_t> &native, std::string &error) {
  int words = 0;
  if (!valid_wave32_matrix(w, words, error))
    return false;
  const int ktiles = w.cols / 16, ntiles = w.rows / 16;
  const size_t count = size_t(ktiles) * ntiles * words;
  if (repacked.size() != count) {
    error = "wave32 repacked payload size mismatch";
    return false;
  }
  native.assign(count, 0);
  auto *dst = reinterpret_cast<std::byte *>(native.data());
  const auto *src = reinterpret_cast<const std::byte *>(repacked.data());
  for (int kt = 0; kt < ktiles; ++kt)
    for (int nt = 0; nt < ntiles; ++nt) {
      size_t index;
      if (!wave32_tile_index(layout, kt, nt, ktiles, ntiles, index)) {
        error = "unsupported EXL3 wave32 repack layout";
        native.clear();
        return false;
      }
      const size_t logical = size_t(kt) * ntiles + nt;
      std::memcpy(dst + logical * words * sizeof(uint16_t),
                  src + index * words * sizeof(uint16_t),
                  words * sizeof(uint16_t));
    }
  error.clear();
  return true;
}

std::vector<float> exl3_wave32_dequantize(const Exl3Matrix &w,
                                         Exl3RepackLayout layout) {
  if (layout != Exl3RepackLayout::Gfx1201Gemv &&
      layout != Exl3RepackLayout::Gfx1151Wmma)
    return {};
  return dequantize_impl(w, [&](int kt, int nt) {
    size_t index = 0;
    if (!wave32_tile_index(layout, kt, nt, w.cols / 16, w.rows / 16, index))
      return size_t(-1);
    return index;
  });
}
} // namespace uka
