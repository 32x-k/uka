#pragma once
// Clean-room Conditional Memory (Engram) sidecar for the Nano generator.
//
// This file is an independent implementation written from the published
// architecture description. It contains no source from the external MITNC-1.0
// reference repository and no model weights. Everything below is host code:
// the unit test drives it with small synthetic Q8_0 tables and adapters.
//
// Three pieces live here:
//
//   * EngramHasher - the causal UTF-8 suffix bridge. Only complete UTF-8
//     codepoints at the end of the causal byte tail are consumed. Twenty-four
//     heads each mix a four-byte gram with an XOR / multiply / modulo step and
//     return one table row. An empty, invalid or shorter-than-four-byte tail is
//     rejected (valid = false) so the caller injects nothing.
//
//   * EngramTable - a read-only mmap of an external Q8_0 table. The file
//     offset, row count and row dimension are explicit; every access is bounds
//     checked against the mapped file before it is dereferenced. MADV_WILLNEED
//     is issued only for the rows that are about to be read. SHUFFLED_HASH is a
//     deterministic multiplicative permutation of the physical rows used as a
//     control mode.
//
//   * EngramSidecar - the Layer 1 mHC Stream 2 injection. A donor row is
//     projected into the recipient space by W_grafted, passed through a
//     signed-square-root transform, and gated by a post-sigmoid stream mask
//     {0, 0, 1}. The hard threshold is g_tilde = max(0, g - tau) and the gain
//     is alpha0. alpha0 == 0 injects exactly zero; Stream 0 and Stream 1 are
//     never written, so their delta is exactly 0.0f.
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace nano {

inline constexpr int engram_heads = 24;
inline constexpr int engram_gram = 4;
inline constexpr int engram_block = 32;
inline constexpr size_t engram_block_bytes = 34; // fp16 scale + 32 int8
inline constexpr uint32_t engram_adapter_version = 1;
inline constexpr size_t engram_adapter_header = 32;
inline constexpr size_t engram_suffix_cap = size_t(1) << 20;

// The three mHC streams of Layer 1. Only Stream 2 carries the sidecar.
inline constexpr std::array<float, 3> engram_stream_mask{0.f, 0.f, 1.f};

inline float engram_sigmoid(float x) {
  if (x >= 0.f) {
    float e = std::exp(-x);
    return 1.f / (1.f + e);
  }
  float e = std::exp(x);
  return e / (1.f + e);
}

inline float engram_signed_sqrt(float x) {
  return std::copysign(std::sqrt(std::fabs(x)), x);
}

// IEEE binary16 to binary32 without relying on a compiler extension.
inline float engram_half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -1;
      do {
        ++e;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      mant &= 0x3ffu;
      bits = sign | (uint32_t(127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

// Length of the longest prefix of `s` that ends on a complete, valid UTF-8
// codepoint boundary. A truncated trailing sequence and any invalid byte stop
// the scan, so a caller never hashes half a codepoint.
inline size_t engram_utf8_prefix(std::string_view s) {
  size_t i = 0, last = 0;
  while (i < s.size()) {
    const uint8_t c = uint8_t(s[i]);
    size_t n = 0;
    if (c < 0x80u)
      n = 1;
    else if (c >= 0xc2u && c <= 0xdfu)
      n = 2;
    else if (c >= 0xe0u && c <= 0xefu)
      n = 3;
    else if (c >= 0xf0u && c <= 0xf4u)
      n = 4;
    else
      break;
    if (i + n > s.size())
      break;
    bool ok = true;
    for (size_t k = 1; k < n; ++k)
      if ((uint8_t(s[i + k]) & 0xc0u) != 0x80u)
        ok = false;
    if (ok) {
      uint32_t cp = 0;
      if (n == 2)
        cp = (uint32_t(c & 0x1fu) << 6) | uint32_t(s[i + 1] & 0x3f);
      else if (n == 3)
        cp = (uint32_t(c & 0x0fu) << 12) |
             (uint32_t(s[i + 1] & 0x3f) << 6) | uint32_t(s[i + 2] & 0x3f);
      else if (n == 4)
        cp = (uint32_t(c & 0x07u) << 18) |
             (uint32_t(s[i + 1] & 0x3f) << 12) |
             (uint32_t(s[i + 2] & 0x3f) << 6) | uint32_t(s[i + 3] & 0x3f);
      if ((n == 2 && cp < 0x80u) || (n == 3 && cp < 0x800u) ||
          (n == 4 && cp < 0x10000u) || (cp >= 0xd800u && cp <= 0xdfffu) ||
          cp > 0x10ffffu)
        ok = false;
    }
    if (!ok)
      break;
    i += n;
    last = i;
  }
  return last;
}

inline uint64_t engram_mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return x;
}

struct EngramHash {
  uint64_t hash = 0;
  std::array<uint32_t, engram_heads> rows{};
  bool valid = false;
  size_t bytes = 0;
};

class EngramHasher {
public:
  explicit EngramHasher(uint32_t rows) : rows_(rows) {}

  // `suffix` is the causal UTF-8 byte tail. `shuffled` selects the
  // SHUFFLED_HASH control mode, a deterministic row scramble.
  EngramHash hash(std::string_view suffix, bool shuffled = false) const {
    EngramHash out;
    const size_t n = engram_utf8_prefix(suffix);
    if (rows_ == 0 || n < size_t(engram_gram))
      return out;
    out.valid = true;
    out.bytes = n;
    uint64_t digest = 0x9e3779b97f4a7c15ull ^ (uint64_t(n) << 32);
    for (int h = 0; h < engram_heads; ++h) {
      // Head-specific four-byte gram near the tail. Windows may start in the
      // middle of a codepoint; the end is always a complete boundary.
      const size_t back = size_t(h % 8) + size_t(h / 8) * 2;
      size_t start = n >= size_t(engram_gram) + back
                         ? n - size_t(engram_gram) - back
                         : 0;
      if (start + size_t(engram_gram) > n)
        start = n - size_t(engram_gram);
      uint64_t x = 0xcbf29ce484222325ull ^
                   (uint64_t(h + 1) * 0x9e3779b97f4a7c15ull);
      for (int k = 0; k < engram_gram; ++k) {
        x ^= uint64_t(uint8_t(suffix[start + size_t(k)]));
        x *= 0x100000001b3ull;
      }
      x ^= uint64_t(n) * 0xc2b2ae3d27d4eb4full;
      x = engram_mix64(x);
      uint32_t row = uint32_t(x % uint64_t(rows_));
      if (shuffled)
        row = uint32_t(engram_mix64(uint64_t(row) + 0x51ed270b1f6d8a3bull) %
                       uint64_t(rows_));
      out.rows[size_t(h)] = row;
      digest = engram_mix64(digest ^ x ^ (uint64_t(row) << 17));
    }
    out.hash = digest;
    return out;
  }

private:
  uint32_t rows_;
};

// ---------------------------------------------------------------------------
// Q8_0 table: read-only mmap with explicit offset / rows / dimension.
// ---------------------------------------------------------------------------
struct EngramTableConfig {
  std::string path;
  uint64_t offset = 0;
  uint32_t rows = 0;
  uint32_t dim = 0;
  bool shuffled = false;
};

class EngramTable {
public:
  EngramTable() = default;
  explicit EngramTable(const EngramTableConfig &config) { open(config); }
  ~EngramTable() { close(); }

  EngramTable(EngramTable &&other) noexcept { move_from(other); }
  EngramTable &operator=(EngramTable &&other) noexcept {
    if (this != &other) {
      close();
      move_from(other);
    }
    return *this;
  }
  EngramTable(const EngramTable &) = delete;
  EngramTable &operator=(const EngramTable &) = delete;

  void open(const EngramTableConfig &config) {
    close();
    if (config.path.empty())
      throw std::invalid_argument("engram table path is empty");
    if (config.rows == 0 || config.dim == 0)
      throw std::invalid_argument("engram table rows and dim must be nonzero");
    if (config.dim % uint32_t(engram_block) != 0)
      throw std::invalid_argument("engram table dim must be a multiple of 32");
    const size_t row_bytes =
        size_t(config.dim / uint32_t(engram_block)) * engram_block_bytes;
    if (uint64_t(config.rows) >
        (std::numeric_limits<uint64_t>::max() - config.offset) /
            uint64_t(row_bytes))
      throw std::invalid_argument("engram table range overflows");
    const uint64_t map_end =
        config.offset + uint64_t(config.rows) * uint64_t(row_bytes);

    const int fd = ::open(config.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::runtime_error("cannot open engram table: " + config.path);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
      ::close(fd);
      throw std::runtime_error("cannot stat engram table: " + config.path);
    }
    const uint64_t file_size = uint64_t(st.st_size);
    if (map_end > file_size) {
      ::close(fd);
      throw std::invalid_argument("engram table is shorter than its range");
    }
    if (file_size == 0) {
      ::close(fd);
      throw std::invalid_argument("engram table is empty");
    }
    void *map = ::mmap(nullptr, size_t(file_size), PROT_READ, MAP_PRIVATE, fd,
                       0);
    if (map == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("cannot mmap engram table: " + config.path);
    }
    fd_ = fd;
    map_ = map;
    map_bytes_ = size_t(file_size);
    data_ = static_cast<const uint8_t *>(map) + config.offset;
    rows_ = config.rows;
    dim_ = config.dim;
    row_bytes_ = row_bytes;
    shuffled_ = config.shuffled;
    path_ = config.path;
    configure_permutation();
  }

  bool valid() const { return data_ != nullptr; }
  uint32_t rows() const { return rows_; }
  uint32_t dim() const { return dim_; }
  size_t row_bytes() const { return row_bytes_; }
  bool shuffled() const { return shuffled_; }
  const std::string &path() const { return path_; }

  // Deterministic multiplicative permutation used by SHUFFLED_HASH. It is a
  // bijection on [0, rows) because mult_ is coprime with rows_.
  uint32_t physical(uint32_t row) const {
    if (!valid())
      throw std::logic_error("engram table is not open");
    if (row >= rows_)
      throw std::out_of_range("engram table row out of range");
    if (!shuffled_ || rows_ <= 1)
      return row;
    return uint32_t((uint64_t(row) * uint64_t(mult_) + uint64_t(add_)) %
                    uint64_t(rows_));
  }

  // Dequantize one logical row. Throws on an out-of-range row or a non-finite
  // decoded value, so a corrupt table fails closed instead of injecting NaN.
  void row(uint32_t index, float *out) const {
    if (!valid())
      throw std::logic_error("engram table is not open");
    if (index >= rows_)
      throw std::out_of_range("engram table row out of range");
    if (out == nullptr)
      throw std::invalid_argument("engram table output is null");
    const uint8_t *p = data_ + size_t(physical(index)) * row_bytes_;
    const uint32_t blocks = dim_ / uint32_t(engram_block);
    for (uint32_t b = 0; b < blocks; ++b) {
      uint16_t bits = 0;
      std::memcpy(&bits, p, sizeof(bits));
      const float scale = engram_half_to_float(bits);
      const int8_t *q = reinterpret_cast<const int8_t *>(p + 2);
      for (int k = 0; k < engram_block; ++k) {
        const float v = scale * float(q[k]);
        if (!std::isfinite(v))
          throw std::runtime_error("engram table contains a non-finite value");
        out[size_t(b) * engram_block + size_t(k)] = v;
      }
      p += engram_block_bytes;
    }
  }

  // Batch rows. `out` receives indices.size() * dim floats in input order.
  void rows(std::span<const uint32_t> indices, float *out) const {
    if (out == nullptr && !indices.empty())
      throw std::invalid_argument("engram table output is null");
    for (size_t i = 0; i < indices.size(); ++i)
      row(indices[i], out + i * size_t(dim_));
  }

  // Advisory prefetch of the physical rows that are about to be read.
  void prefetch(std::span<const uint32_t> indices) const {
    if (!valid() || indices.empty())
      return;
    uint32_t lo = rows_, hi = 0;
    for (uint32_t index : indices) {
      if (index >= rows_)
        throw std::out_of_range("engram table row out of range");
      const uint32_t p = physical(index);
      lo = std::min(lo, p);
      hi = std::max(hi, p);
    }
    const uintptr_t begin =
        uintptr_t(data_ + size_t(lo) * row_bytes_);
    const uintptr_t end =
        uintptr_t(data_ + (size_t(hi) + 1) * row_bytes_);
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0)
      return;
    const uintptr_t mask = uintptr_t(page) - 1;
    const uintptr_t aligned_begin = begin & ~mask;
    const uintptr_t aligned_end = (end + mask) & ~mask;
    if (aligned_end <= aligned_begin)
      return;
    // Advisory only: ENOMEM or an unsupported advice must not break inference.
    (void)::madvise(reinterpret_cast<void *>(aligned_begin),
                    aligned_end - aligned_begin, MADV_WILLNEED);
  }

private:
  void configure_permutation() {
    mult_ = 1;
    add_ = 0;
    if (rows_ <= 1)
      return;
    uint64_t mult = 0x9e3779b1ull % uint64_t(rows_);
    if (mult == 0)
      mult = 1;
    while (std::gcd(mult, uint64_t(rows_)) != 1) {
      ++mult;
      if (mult >= uint64_t(rows_))
        mult = 1;
    }
    mult_ = uint32_t(mult);
    add_ = uint32_t(0x85ebca6bull % uint64_t(rows_));
  }

  void move_from(EngramTable &other) {
    fd_ = other.fd_;
    map_ = other.map_;
    map_bytes_ = other.map_bytes_;
    data_ = other.data_;
    rows_ = other.rows_;
    dim_ = other.dim_;
    row_bytes_ = other.row_bytes_;
    shuffled_ = other.shuffled_;
    mult_ = other.mult_;
    add_ = other.add_;
    path_ = std::move(other.path_);
    other.fd_ = -1;
    other.map_ = nullptr;
    other.map_bytes_ = 0;
    other.data_ = nullptr;
    other.rows_ = 0;
    other.dim_ = 0;
    other.row_bytes_ = 0;
  }

  void close() {
    if (map_ != nullptr)
      ::munmap(map_, map_bytes_);
    if (fd_ >= 0)
      ::close(fd_);
    fd_ = -1;
    map_ = nullptr;
    map_bytes_ = 0;
    data_ = nullptr;
    rows_ = 0;
    dim_ = 0;
    row_bytes_ = 0;
    shuffled_ = false;
    mult_ = 1;
    add_ = 0;
    path_.clear();
  }

  int fd_ = -1;
  void *map_ = nullptr;
  size_t map_bytes_ = 0;
  const uint8_t *data_ = nullptr;
  uint32_t rows_ = 0;
  uint32_t dim_ = 0;
  size_t row_bytes_ = 0;
  bool shuffled_ = false;
  uint32_t mult_ = 1;
  uint32_t add_ = 0;
  std::string path_;
};

// ---------------------------------------------------------------------------
// Adapter: W_grafted and the gate scale. A small, explicit little-endian file.
//
//   magic "ENGA", u32 version=1, u32 donor_dim, u32 recipient_dim,
//   u32 heads=24, u32 flags=1 (signed sqrt), f32 gate_scale, u32 reserved=0,
//   then recipient_dim * donor_dim f32 row-major.
// ---------------------------------------------------------------------------
struct EngramAdapter {
  uint32_t donor_dim = 0;
  uint32_t recipient_dim = 0;
  uint32_t heads = 0;
  float gate_scale = 0.f;
  std::vector<float> w;

  static EngramAdapter load(const std::string &path) {
    std::vector<uint8_t> bytes = read_file(path);
    if (bytes.size() < engram_adapter_header)
      throw std::invalid_argument("engram adapter header is truncated");
    if (std::memcmp(bytes.data(), "ENGA", 4) != 0)
      throw std::invalid_argument("engram adapter magic mismatch");
    const uint32_t version = read_u32(bytes.data() + 4);
    const uint32_t donor = read_u32(bytes.data() + 8);
    const uint32_t recipient = read_u32(bytes.data() + 12);
    const uint32_t heads = read_u32(bytes.data() + 16);
    const uint32_t flags = read_u32(bytes.data() + 20);
    const float gate_scale = read_f32(bytes.data() + 24);
    const uint32_t reserved = read_u32(bytes.data() + 28);
    if (version != engram_adapter_version)
      throw std::invalid_argument("engram adapter version mismatch");
    if (donor == 0 || recipient == 0)
      throw std::invalid_argument("engram adapter dimensions must be nonzero");
    if (heads != uint32_t(engram_heads))
      throw std::invalid_argument("engram adapter must have 24 heads");
    if (flags != 1u)
      throw std::invalid_argument("engram adapter flags must be signed-sqrt");
    if (reserved != 0)
      throw std::invalid_argument("engram adapter reserved field is nonzero");
    if (!std::isfinite(gate_scale) || gate_scale <= 0.f)
      throw std::invalid_argument("engram adapter gate scale is invalid");
    if (uint64_t(donor) >
        std::numeric_limits<uint64_t>::max() / uint64_t(recipient))
      throw std::invalid_argument("engram adapter weight count overflows");
    const uint64_t weights = uint64_t(donor) * uint64_t(recipient);
    if (weights > uint64_t(std::numeric_limits<size_t>::max() / sizeof(float)))
      throw std::invalid_argument("engram adapter weight count overflows");
    if (weights > (std::numeric_limits<uint64_t>::max() -
                   uint64_t(engram_adapter_header)) /
                      uint64_t(sizeof(float)))
      throw std::invalid_argument("engram adapter byte count overflows");
    const uint64_t expected = uint64_t(engram_adapter_header) +
                              weights * uint64_t(sizeof(float));
    if (uint64_t(bytes.size()) != expected)
      throw std::invalid_argument("engram adapter size mismatch");

    EngramAdapter adapter;
    adapter.donor_dim = donor;
    adapter.recipient_dim = recipient;
    adapter.heads = heads;
    adapter.gate_scale = gate_scale;
    adapter.w.resize(size_t(weights));
    std::memcpy(adapter.w.data(), bytes.data() + engram_adapter_header,
                size_t(weights) * sizeof(float));
    for (float v : adapter.w)
      if (!std::isfinite(v))
        throw std::invalid_argument("engram adapter contains non-finite data");
    return adapter;
  }

private:
  static std::vector<uint8_t> read_file(const std::string &path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::runtime_error("cannot open engram adapter: " + path);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
      ::close(fd);
      throw std::runtime_error("cannot stat engram adapter: " + path);
    }
    if (uint64_t(st.st_size) >
        uint64_t(std::numeric_limits<size_t>::max())) {
      ::close(fd);
      throw std::invalid_argument("engram adapter is too large");
    }
    std::vector<uint8_t> bytes(size_t(st.st_size));
    size_t done = 0;
    while (done < bytes.size()) {
      const ssize_t n = ::read(fd, bytes.data() + done, bytes.size() - done);
      if (n < 0) {
        if (errno == EINTR)
          continue;
        ::close(fd);
        throw std::runtime_error("cannot read engram adapter: " + path);
      }
      if (n == 0)
        break;
      done += size_t(n);
    }
    ::close(fd);
    if (done != bytes.size())
      throw std::runtime_error("short read from engram adapter: " + path);
    return bytes;
  }
  static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  }
  static float read_f32(const uint8_t *p) {
    float v = 0.f;
    std::memcpy(&v, p, sizeof(v));
    return v;
  }
};

struct EngramOptions {
  float tau = 0.05f;
  float alpha = 0.80f;
  bool shuffled = false;
};

struct EngramDelta {
  EngramHash hash;
  std::array<float, 3> gate{};
  std::vector<float> delta;
  bool fired = false;
};

struct EngramTokens {
  const void *context = nullptr;
  std::string_view (*piece)(const void *, int) = nullptr;
  std::string_view operator()(int id) const {
    return piece != nullptr ? piece(context, id) : std::string_view{};
  }
};

class EngramSidecar {
public:
  EngramSidecar(EngramTable table, EngramAdapter adapter,
                EngramOptions options = {})
      : table_(std::move(table)), adapter_(std::move(adapter)),
        options_(options), hasher_(table_.rows()) {
    if (adapter_.donor_dim != table_.dim())
      throw std::invalid_argument("engram adapter donor dim != table dim");
    if (adapter_.recipient_dim == 0)
      throw std::invalid_argument("engram adapter recipient dim is zero");
    if (!std::isfinite(options_.tau) || options_.tau < 0.f)
      throw std::invalid_argument("engram tau must be finite and nonnegative");
    if (!std::isfinite(options_.alpha) || options_.alpha < 0.f)
      throw std::invalid_argument(
          "engram alpha must be finite and nonnegative");
  }

  const EngramTable &table() const { return table_; }
  const EngramAdapter &adapter() const { return adapter_; }
  EngramOptions options() const { return options_; }
  uint32_t recipient_dim() const { return adapter_.recipient_dim; }

  void reset_suffix() { suffix_.clear(); }
  void append(std::string_view piece) {
    suffix_.append(piece.data(), piece.size());
    if (suffix_.size() > engram_suffix_cap) {
      size_t drop = suffix_.size() - engram_suffix_cap / 2;
      while (drop < suffix_.size() &&
             (uint8_t(suffix_[drop]) & 0xc0u) == 0x80u)
        ++drop;
      suffix_.erase(0, drop);
    }
  }
  std::string_view suffix() const { return suffix_; }

  EngramHash hash_with(std::span<const std::string_view> extra) const {
    if (extra.empty())
      return hasher_.hash(suffix_, options_.shuffled);
    std::string tail = suffix_;
    for (std::string_view piece : extra)
      tail.append(piece.data(), piece.size());
    return hasher_.hash(tail, options_.shuffled);
  }

  // Evaluate the Layer 1 injection against the current Stream 2 values.
  // Stream 0 and Stream 1 only enter the gate with a zero mask, so their
  // contribution is exactly zero. Returns a zero delta for an invalid suffix.
  EngramDelta evaluate_with(std::span<const std::string_view> extra,
                            std::span<const float> stream2) const {
    EngramDelta out;
    out.delta.assign(size_t(adapter_.recipient_dim), 0.f);
    out.hash = hash_with(extra);
    if (!out.hash.valid)
      return out;
    if (!stream2.empty() && stream2.size() != size_t(adapter_.recipient_dim))
      throw std::invalid_argument("engram Stream 2 width mismatch");
    if (options_.alpha == 0.f)
      return out;

    table_.prefetch(out.hash.rows);
    std::vector<float> donor(size_t(adapter_.donor_dim));
    std::vector<float> acc(size_t(adapter_.recipient_dim), 0.f);
    const float inv_heads = 1.f / float(engram_heads);
    for (int h = 0; h < engram_heads; ++h) {
      table_.row(out.hash.rows[size_t(h)], donor.data());
      // The same W_grafted projects every head; the heads only select rows.
      const float *w = adapter_.w.data();
      for (uint32_t j = 0; j < adapter_.recipient_dim; ++j) {
        const float *row = w + size_t(j) * size_t(adapter_.donor_dim);
        float sum = 0.f;
        for (uint32_t k = 0; k < adapter_.donor_dim; ++k)
          sum += row[k] * donor[size_t(k)];
        if (!std::isfinite(sum))
          throw std::runtime_error("engram projection overflowed");
        acc[size_t(j)] += engram_signed_sqrt(sum) * inv_heads;
        if (!std::isfinite(acc[size_t(j)]))
          throw std::runtime_error("engram projection overflowed");
      }
    }

    // Post-sigmoid stream mask {0, 0, 1}. The dot product is normalized so
    // the gate scale is comparable across recipient widths.
    const float inv_dim =
        1.f / std::sqrt(float(adapter_.recipient_dim));
    for (int s = 0; s < 3; ++s) {
      float dot = 0.f;
      if (!stream2.empty())
        for (uint32_t j = 0; j < adapter_.recipient_dim; ++j)
          dot += acc[size_t(j)] * stream2[size_t(j)];
      if (!std::isfinite(dot))
        throw std::runtime_error("engram gate overflowed");
      const float z = engram_signed_sqrt(dot * inv_dim) * adapter_.gate_scale;
      const float g = engram_sigmoid(z) * engram_stream_mask[size_t(s)];
      out.gate[size_t(s)] = std::max(0.f, g - options_.tau);
    }
    // The injection is committed only if every element it would write is a
    // finite value. alpha is a free parameter and gate is a sigmoid, so
    // alpha=FLT_MAX with gate ~1 makes every product infinite; a delta that
    // reaches the stream would then poison the whole layer, and a request that
    // failed half way through a layer cannot be resumed. A non-finite delta
    // therefore reports "did not fire" and writes nothing.
    const float gain = options_.alpha * out.gate[2];
    out.fired = gain > 0.f && std::isfinite(gain);
    if (out.fired) {
      for (uint32_t j = 0; j < adapter_.recipient_dim; ++j) {
        out.delta[size_t(j)] = gain * acc[size_t(j)];
        if (!std::isfinite(out.delta[size_t(j)]))
          out.fired = false;
      }
      if (!out.fired)
        std::fill(out.delta.begin(), out.delta.end(), 0.f);
    }
    return out;
  }

  // Inject into the three Layer 1 streams. Streams 0 and 1 are never written.
  bool inject_with(std::span<const std::string_view> extra,
                   std::array<std::span<float>, 3> streams) const {
    EngramDelta out = evaluate_with(extra, streams[2]);
    if (!out.fired)
      return false;
    if (streams[2].size() != size_t(adapter_.recipient_dim))
      throw std::invalid_argument("engram Stream 2 width mismatch");
    // Every element is validated before any element is written, so a sum that
    // overflows leaves the stream as it was instead of half injected.
    for (uint32_t j = 0; j < adapter_.recipient_dim; ++j)
      if (!std::isfinite(streams[2][size_t(j)] + out.delta[size_t(j)]))
        throw std::runtime_error("engram injection overflowed");
    for (uint32_t j = 0; j < adapter_.recipient_dim; ++j)
      streams[2][size_t(j)] += out.delta[size_t(j)];
    return true;
  }

private:
  EngramTable table_;
  EngramAdapter adapter_;
  EngramOptions options_;
  EngramHasher hasher_;
  std::string suffix_;
};

} // namespace nano
