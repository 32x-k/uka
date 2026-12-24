#pragma once
// Disk cache for the MTP depth a request measured (mtp_depth.hpp).
//
// The depth policy learns from rounds the request itself runs, so every fresh
// launch pays for the probes again. A request whose workload has not changed
// does not need to: the depth it settled on can be kept and handed to the next
// launch, which then starts at that depth instead of calibrating.
//
// A cached depth is only valid for the measurement that produced it, so the key
// folds in everything that can change the answer: the checkpoint (path, params,
// index and shard sizes), the GPU (both device names and architectures), the
// binary (a hash of the running executable), the prompt row count, the token
// budget the probes had to fit in, and the hcp mode. Any difference is a miss,
// and a miss means the request measures again.
//
// The cache is an optimisation and never a dependency: an unreadable, malformed
// or stale file is a miss, and a failed write is ignored.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#include <string_view>
#include <system_error>

namespace nano::mtp_depth {

// FNV-1a, folded over the bytes an identity is made of. The result is only used
// as a key, so a collision costs one skipped probe, not a wrong token.
inline uint64_t hash_bytes(std::string_view bytes,
                           uint64_t h = 1469598103934665603ull) {
  for (unsigned char c : bytes) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

inline std::string hex64(uint64_t v) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string s(16, '0');
  for (int i = 15; i >= 0; --i, v >>= 4)
    s[size_t(i)] = digits[v & 0x0fu];
  return s;
}

// Everything a measured depth depends on. Two requests with the same key may
// reuse a decision; a different key must not.
struct DepthCacheKey {
  uint64_t model = 0;  // checkpoint identity
  uint64_t gpu = 0;    // both devices, by name and architecture
  uint64_t binary = 0; // hash of the running executable
  int rows = 0;        // prompt rows the request prefills
  int count = 0;       // tokens the request may commit (the probe budget)
  int hcp = -1;        // hcp::Mode

  // "model gpu binary rows count hcp", the form a cache line stores.
  std::string encode() const {
    return hex64(model) + ' ' + hex64(gpu) + ' ' + hex64(binary) + ' ' +
           std::to_string(rows) + ' ' + std::to_string(count) + ' ' +
           std::to_string(hcp);
  }
  bool operator==(const DepthCacheKey &) const = default;
};

inline bool parse_hex64(std::string_view s, uint64_t &out) {
  if (s.size() != 16)
    return false;
  uint64_t v = 0;
  for (char c : s) {
    int d;
    if (c >= '0' && c <= '9')
      d = c - '0';
    else if (c >= 'a' && c <= 'f')
      d = c - 'a' + 10;
    else
      return false;
    v = (v << 4) | uint64_t(d);
  }
  out = v;
  return true;
}

inline bool parse_int(std::string_view s, int &out) {
  if (s.empty())
    return false;
  bool neg = s.front() == '-';
  if (neg)
    s.remove_prefix(1);
  if (s.empty() || s.size() > 9)
    return false;
  int v = 0;
  for (char c : s) {
    if (c < '0' || c > '9')
      return false;
    v = v * 10 + (c - '0');
  }
  out = neg ? -v : v;
  return true;
}

inline bool parse_cache_key(std::string_view line, DepthCacheKey &key) {
  std::string_view f[6];
  for (int i = 0; i < 5; ++i) {
    const size_t sp = line.find(' ');
    if (sp == std::string_view::npos)
      return false;
    f[i] = line.substr(0, sp);
    line.remove_prefix(sp + 1);
  }
  if (line.empty() || line.find(' ') != std::string_view::npos)
    return false;
  f[5] = line;
  return parse_hex64(f[0], key.model) && parse_hex64(f[1], key.gpu) &&
         parse_hex64(f[2], key.binary) && parse_int(f[3], key.rows) &&
         parse_int(f[4], key.count) && parse_int(f[5], key.hcp);
}

class DepthCache {
public:
  static constexpr const char *magic = "uka-mtp-depth-cache 1";
  // At most this many lines are kept; a rewrite drops the oldest ones.
  static constexpr size_t max_entries = 256;

  // `path` empty disables the cache.
  explicit DepthCache(std::string path = {}) : path_(std::move(path)) {}

  // UKA_MTP_DEPTH_CACHE=0|off|false|no disables the cache; any other non-empty
  // value is the file to use. Otherwise $XDG_CACHE_HOME/uka/... or
  // $HOME/.cache/uka/...; with neither variable set the cache is off.
  static DepthCache from_env() {
    if (const char *e = std::getenv("UKA_MTP_DEPTH_CACHE")) {
      const std::string v = e;
      if (v == "0" || v == "off" || v == "false" || v == "no")
        return DepthCache{};
      if (!v.empty())
        return DepthCache{v};
    }
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg)
      return DepthCache{std::string(xdg) + "/uka/mtp-depth-v1.txt"};
    if (const char *home = std::getenv("HOME"); home && *home)
      return DepthCache{std::string(home) + "/.cache/uka/mtp-depth-v1.txt"};
    return DepthCache{};
  }

  bool enabled() const { return !path_.empty(); }
  const std::string &path() const { return path_; }

  // The depth recorded for `key`, or -1 on a miss. A missing, unreadable or
  // malformed file is a miss, and a malformed line is dropped with the file it
  // came from: the cache never guesses a depth.
  int lookup(const DepthCacheKey &key) const {
    std::vector<Entry> entries;
    if (!read(entries))
      return -1;
    const std::string want = key.encode();
    for (const auto &[line, depth] : entries)
      if (line == want)
        return depth;
    return -1;
  }

  // Record `depth` for `key`, keeping the other lines. A write failure is
  // ignored: the next launch simply measures again.
  void store(const DepthCacheKey &key, int depth) const {
    if (!enabled() || depth < 0 || depth > 3)
      return;
    std::vector<Entry> entries;
    read(entries); // a corrupt file is replaced, not merged
    const std::string line = key.encode();
    bool replaced = false;
    for (auto &e : entries)
      if (e.first == line) {
        e.second = depth;
        replaced = true;
      }
    if (!replaced)
      entries.emplace_back(line, depth);
    // File order is the eviction order: the oldest lines go first.
    if (entries.size() > max_entries)
      entries.erase(entries.begin(),
                    entries.begin() + std::ptrdiff_t(entries.size() - max_entries));
    std::error_code ec;
    const std::filesystem::path p(path_);
    if (p.has_parent_path())
      std::filesystem::create_directories(p.parent_path(), ec);
    const std::filesystem::path tmp = p.string() + ".tmp";
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out)
        return;
      out << magic << '\n';
      for (const auto &[entry, d] : entries)
        out << entry << ' ' << d << '\n';
      if (!out)
        return;
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec)
      std::filesystem::remove(tmp, ec);
  }

private:
  using Entry = std::pair<std::string, int>;
  // Read every valid line into `entries`, in file order. Returns false when the
  // file is absent, unreadable or not a cache file, which the caller treats as a
  // miss.
  bool read(std::vector<Entry> &entries) const {
    if (!enabled())
      return false;
    std::ifstream in(path_, std::ios::binary);
    if (!in)
      return false;
    std::string line;
    if (!std::getline(in, line) || line != magic)
      return false;
    bool ok = true;
    while (std::getline(in, line)) {
      if (line.empty())
        continue;
      const size_t sp = line.rfind(' ');
      if (sp == std::string::npos) {
        ok = false;
        break;
      }
      DepthCacheKey key;
      int depth = 0;
      if (!parse_cache_key(std::string_view(line).substr(0, sp), key) ||
          !parse_int(std::string_view(line).substr(sp + 1), depth) ||
          depth < 0 || depth > 3) {
        ok = false;
        break;
      }
      entries.emplace_back(key.encode(), depth);
    }
    return ok;
  }

  std::string path_;
};

} // namespace nano::mtp_depth
