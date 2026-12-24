// The depth cache is what lets a second launch skip the probes, so its key and
// its fail-closed behaviour are pinned here without a GPU: a line only matches
// the run that measured it, and anything malformed is a miss.
#include "mtp_depth_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace nano::mtp_depth;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

static std::string temp_path(const char *name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

static DepthCacheKey key(uint64_t model = 0x1111, uint64_t gpu = 0x2222,
                         uint64_t binary = 0x3333, int rows = 1911,
                         int count = 128, int hcp = 2) {
  return DepthCacheKey{model, gpu, binary, rows, count, hcp};
}

// The encoded form is the identity: it round-trips, and every field is in it.
static void encoding() {
  const DepthCacheKey k = key();
  const std::string line = k.encode();
  DepthCacheKey back;
  CHECK(parse_cache_key(line, back));
  CHECK(back == k);
  CHECK(line.find("0000000000001111") != std::string::npos);
  CHECK(line.find("1911") != std::string::npos);
  // Every field separates a key from the same key with one field changed.
  CHECK(key(0x9999).encode() != line);
  CHECK(key(0x1111, 0x9999).encode() != line);
  CHECK(key(0x1111, 0x2222, 0x9999).encode() != line);
  CHECK(key(0x1111, 0x2222, 0x3333, 1912).encode() != line);
  CHECK(key(0x1111, 0x2222, 0x3333, 1911, 129).encode() != line);
  CHECK(key(0x1111, 0x2222, 0x3333, 1911, 128, 3).encode() != line);
  // Negative hcp values (Mode::Off is -1 here) survive the round trip.
  DepthCacheKey off;
  CHECK(parse_cache_key(key(1, 2, 3, 4, 5, -1).encode(), off));
  CHECK(off.hcp == -1);
}

static void round_trip() {
  const std::string path = temp_path("uka-mtp-depth-cache-test.txt");
  std::filesystem::remove(path);
  const DepthCache cache(path);
  CHECK(cache.enabled());
  CHECK(cache.lookup(key()) == -1); // absent file is a miss
  cache.store(key(), 1);
  CHECK(cache.lookup(key()) == 1);
  CHECK(cache.lookup(key(0x9999)) == -1);
  CHECK(cache.lookup(key(0x1111, 0x2222, 0x3333, 1912)) == -1);
  // A second key is added, not replacing the first.
  cache.store(key(0x4444), 0);
  CHECK(cache.lookup(key()) == 1);
  CHECK(cache.lookup(key(0x4444)) == 0);
  // Plain is a legal decision.
  cache.store(key(0x5555), 0);
  CHECK(cache.lookup(key(0x5555)) == 0);
  std::filesystem::remove(path);
}

// A corrupt file is a miss, and the next store replaces it instead of merging
// nonsense. "Corrupt" includes the wrong magic, a truncated line and a depth
// outside the shapes the block kernels run.
static void corruption() {
  const std::string path = temp_path("uka-mtp-depth-cache-corrupt.txt");
  const std::string good = key().encode() + " 1\n";
  for (const std::string &body :
       {std::string("not a cache\n") + good,
        std::string(DepthCache::magic) + "\n" + key().encode() + "\n",
        std::string(DepthCache::magic) + "\n" + key().encode() + " 9\n",
        std::string(DepthCache::magic) + "\n" + key().encode() + " x\n",
        std::string(DepthCache::magic) + "\n" + key().encode() + " 1 extra\n"}) {
    {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      out << body;
    }
    const DepthCache cache(path);
    CHECK(cache.lookup(key()) == -1);
  }
  // A store after corruption writes a clean file.
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "garbage\n";
  }
  const DepthCache cache(path);
  cache.store(key(), 3);
  CHECK(cache.lookup(key()) == 3);
  std::filesystem::remove(path);
}

static void disabled() {
  const DepthCache cache;
  CHECK(!cache.enabled());
  CHECK(cache.lookup(key()) == -1);
  cache.store(key(), 1); // no file, no error
}

// The entry cap keeps the file bounded; the newest keys survive.
static void bounded() {
  const std::string path = temp_path("uka-mtp-depth-cache-cap.txt");
  std::filesystem::remove(path);
  const DepthCache cache(path);
  for (size_t i = 0; i < DepthCache::max_entries + 8; ++i)
    cache.store(key(i), int(i % 4));
  CHECK(cache.lookup(key(DepthCache::max_entries + 7)) >= 0);
  std::ifstream in(path, std::ios::binary);
  size_t lines = 0;
  for (std::string line; std::getline(in, line);)
    ++lines;
  CHECK(lines <= DepthCache::max_entries + 1); // magic + entries
  std::filesystem::remove(path);
}

int main() {
  encoding();
  round_trip();
  corruption();
  disabled();
  bounded();
  std::puts("Nano MTP depth cache passed.");
}
