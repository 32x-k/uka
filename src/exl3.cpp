#include "uka/exl3.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <json-c/json.h>
#include <limits>
#include <map>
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
  std::map<std::string, std::unique_ptr<Shard>> shards;
  std::string location(const std::string &name) const {
    return str(field(field(index.get(), "weight_map"), name));
  }
  bool tensor(const std::string &name, Tensor &t) {
    auto file = location(name);
    if (file.empty() || std::filesystem::path(file).filename() != file)
      return false;
    auto &shard = shards[file];
    if (!shard) {
      auto s = std::make_unique<Shard>();
      if (!s->open(dir / file))
        return false;
      shard = std::move(s);
    }
    auto obj = field(shard->header.get(), name);
    auto shape = field(obj, "shape"), offsets = field(obj, "data_offsets");
    size_t a, b;
    if (!json_object_is_type(shape, json_type_array) ||
        !json_object_is_type(offsets, json_type_array) ||
        json_object_array_length(offsets) != 2 || !integer(offsets, 0, a) ||
        !integer(offsets, 1, b) || b < a || b > shard->size - shard->start)
      return false;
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
      words % 8 || words < 24 || words > 128 || t.shape[0] != k / 16 ||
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
std::vector<float> exl3_dequantize(const Exl3Matrix &w) {
  int k = w.cols, n = w.rows, words = 8 * w.bits_x2();
  if (!w.valid() || k <= 0 || n <= 0 || k % 128 || n % 128 || words < 24 ||
      words > 128 || w.trellis_bytes != size_t(k) * n / 256 * words * 2)
    return {};
  std::vector<float> dense(size_t(k) * n);
  for (int kt = 0; kt < k / 16; ++kt)
    for (int nt = 0; nt < n / 16; ++nt) {
      // Checkpoint tensors may start at an odd offset within the shard.
      uint16_t p[128];
      size_t tile = size_t(kt) * (n / 16) + nt;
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
} // namespace uka
