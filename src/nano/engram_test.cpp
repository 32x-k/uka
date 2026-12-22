// Synthetic CPU tests for the Conditional Memory (Engram) sidecar.
// No model weights, no GPU and no network: every table and adapter is a small
// file generated under TMPDIR by this test.
#include "engram_sidecar.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace nano;

static void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "engram check failed: %s\n", what);
    std::exit(1);
  }
}

template <class F> static void throws(F f, const char *what) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  std::fprintf(stderr, "engram check failed (no throw): %s\n", what);
  std::exit(1);
}

static std::filesystem::path temp_path(const char *name) {
  auto dir = std::filesystem::temp_directory_path();
  return dir / (std::string("uka-engram-") + std::to_string(::getpid()) + "-" +
                name);
}

// 0.5f in IEEE binary16.
static constexpr uint16_t half_half = 0x3800;

static void write_table(const std::filesystem::path &path, uint32_t rows,
                        uint32_t dim, uint32_t pad) {
  const uint32_t blocks = dim / 32;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  check(bool(out), "open synthetic table");
  std::string prefix(pad, '\x7f');
  out.write(prefix.data(), std::streamsize(prefix.size()));
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < blocks; ++b) {
      uint16_t scale = half_half;
      out.write(reinterpret_cast<const char *>(&scale), sizeof(scale));
      for (int k = 0; k < 32; ++k) {
        int8_t q = int8_t(int(r) * 7 + int(b) * 3 + k - 16);
        out.write(reinterpret_cast<const char *>(&q), sizeof(q));
      }
    }
  }
  check(bool(out), "write synthetic table");
}

static void write_adapter(const std::filesystem::path &path, uint32_t donor,
                          uint32_t recipient, bool bad_magic = false,
                          bool truncate = false) {
  std::vector<uint8_t> header(engram_adapter_header, 0);
  std::memcpy(header.data(), bad_magic ? "XXXX" : "ENGA", 4);
  auto put_u32 = [&](size_t at, uint32_t v) {
    std::memcpy(header.data() + at, &v, sizeof(v));
  };
  put_u32(4, engram_adapter_version);
  put_u32(8, donor);
  put_u32(12, recipient);
  put_u32(16, uint32_t(engram_heads));
  put_u32(20, 1);
  float gate_scale = 0.75f;
  std::memcpy(header.data() + 24, &gate_scale, sizeof(gate_scale));
  put_u32(28, 0);
  std::vector<float> w(size_t(donor) * recipient);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = 0.02f * float(int(i % 23) - 11);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  check(bool(out), "open synthetic adapter");
  out.write(reinterpret_cast<const char *>(header.data()),
            std::streamsize(header.size()));
  size_t count = w.size();
  if (truncate)
    count /= 2;
  out.write(reinterpret_cast<const char *>(w.data()),
            std::streamsize(count * sizeof(float)));
  check(bool(out), "write synthetic adapter");
}

static void suffix_test() {
  EngramHasher hasher(64);
  const std::string en = "The quick brown fox jumps over the lazy dog";
  const std::string jp = "日本語のテキストです。境界を確認します。";
  const std::string code = "int main(){return 0;} // 4-gram";
  auto a = hasher.hash(en);
  auto b = hasher.hash(en);
  check(a.valid && b.valid && a.hash == b.hash && a.rows == b.rows,
        "EN determinism");
  auto j = hasher.hash(jp);
  check(j.valid && j.hash != a.hash, "JP differs from EN");
  auto c = hasher.hash(code);
  check(c.valid && c.hash != a.hash && c.hash != j.hash, "CODE differs");
  for (auto *h : {&a, &j, &c})
    for (uint32_t row : h->rows)
      check(row < 64, "row in range");

  // A truncated trailing codepoint and an invalid trailing byte are dropped.
  std::string cut = jp + "\xe3\x81";
  auto cut_hash = hasher.hash(cut);
  check(cut_hash.hash == j.hash && cut_hash.rows == j.rows,
        "truncated UTF-8 tail is dropped");
  std::string bad = jp + "\xff";
  auto bad_hash = hasher.hash(bad);
  check(bad_hash.hash == j.hash && bad_hash.rows == j.rows,
        "invalid UTF-8 tail is dropped");
  check(engram_utf8_prefix(jp) == jp.size(), "complete JP prefix");
  check(engram_utf8_prefix("A\xf0\x9f\x98") == 1, "truncated 4-byte prefix");

  check(!hasher.hash("").valid, "empty suffix rejected");
  check(!hasher.hash("abc").valid, "short suffix rejected");
  check(!hasher.hash("\xff\xfe").valid, "invalid suffix rejected");

  auto shuffled = hasher.hash(jp, true);
  check(shuffled.valid && shuffled.rows != j.rows, "SHUFFLED_HASH changes rows");
  auto shuffled2 = hasher.hash(jp, true);
  check(shuffled.rows == shuffled2.rows, "SHUFFLED_HASH determinism");
}

static void table_test() {
  const auto path = temp_path("table.bin");
  const uint32_t rows = 5, dim = 64, pad = 7;
  write_table(path, rows, dim, pad);
  EngramTableConfig config{path.string(), pad, rows, dim, false};
  EngramTable table(config);
  check(table.rows() == rows && table.dim() == dim, "table shape");
  check(table.row_bytes() == 68, "Q8_0 row bytes");
  std::vector<float> one(dim), batch(2 * dim), physical(dim);
  table.row(0, one.data());
  for (uint32_t b = 0; b < 2; ++b)
    for (int k = 0; k < 32; ++k) {
      const float expected =
          0.5f * float(int8_t(int(b) * 3 + k - 16));
      check(one[size_t(b) * 32 + size_t(k)] == expected,
            "Q8_0 dequant matches");
    }
  const uint32_t idx[2] = {0, 2};
  table.rows(std::span<const uint32_t>(idx, 2), batch.data());
  std::vector<float> two(dim);
  table.row(2, two.data());
  check(std::memcmp(batch.data(), one.data(), dim * sizeof(float)) == 0,
        "batch row 0");
  check(std::memcmp(batch.data() + dim, two.data(), dim * sizeof(float)) == 0,
        "batch row 2");
  table.prefetch(std::span<const uint32_t>(idx, 2));
  throws([&] { table.row(rows, one.data()); }, "row out of range");
  throws([&] { table.prefetch(std::span<const uint32_t>(&rows, 1)); },
         "prefetch out of range");

  EngramTableConfig shuffled_config{path.string(), pad, rows, dim, true};
  EngramTable shuffled(shuffled_config);
  check(shuffled.shuffled() && shuffled.physical(0) != 0,
        "SHUFFLED_HASH physical permutation");
  for (uint32_t r = 0; r < rows; ++r) {
    bool seen = false;
    for (uint32_t s = 0; s < rows; ++s)
      if (shuffled.physical(s) == r)
        seen = true;
    check(seen, "physical permutation is a bijection");
  }
  shuffled.row(0, physical.data());
  table.row(shuffled.physical(0), one.data());
  check(std::memcmp(physical.data(), one.data(), dim * sizeof(float)) == 0,
        "shuffled row maps to its physical row");

  EngramTableConfig short_config{path.string(), pad, rows + 1, dim, false};
  throws([&] { EngramTable t(short_config); }, "table shorter than range");
  EngramTableConfig odd_config{path.string(), pad, rows, 48, false};
  throws([&] { EngramTable t(odd_config); }, "dim not a multiple of 32");
  EngramTableConfig empty_config{path.string(), pad, 0, dim, false};
  throws([&] { EngramTable t(empty_config); }, "zero rows");
  EngramTableConfig missing{temp_path("missing.bin").string(), 0, 1, 32, false};
  throws([&] { EngramTable t(missing); }, "missing table file");
  std::filesystem::remove(path);
}

static EngramTable make_table(const std::filesystem::path &path, uint32_t rows,
                              uint32_t dim, uint32_t pad, bool shuffled) {
  EngramTableConfig config{path.string(), pad, rows, dim, shuffled};
  return EngramTable(config);
}

static void adapter_test(const std::filesystem::path &table_path) {
  const uint32_t rows = 32, dim = 64, pad = 3;
  write_table(table_path, rows, dim, pad);
  const auto adapter_path = temp_path("adapter.bin");
  write_adapter(adapter_path, dim, 8);

  auto table = make_table(table_path, rows, dim, pad, false);
  auto adapter = EngramAdapter::load(adapter_path.string());
  check(adapter.donor_dim == dim && adapter.recipient_dim == 8 &&
            adapter.heads == 24 && adapter.w.size() == 8 * dim,
        "adapter shape");
  EngramOptions options;
  options.tau = 0.f;
  options.alpha = 0.8f;
  EngramSidecar sidecar(std::move(table), std::move(adapter), options);
  sidecar.append("The quick brown fox");

  std::array<std::vector<float>, 3> streams{std::vector<float>(8, 0.3f),
                                            std::vector<float>(8, -0.2f),
                                            std::vector<float>(8, 0.1f)};
  auto before = streams;
  std::array<std::span<float>, 3> spans{streams[0], streams[1], streams[2]};
  check(sidecar.inject_with({}, spans), "Layer 1 injection fires");
  check(streams[0] == before[0], "Stream 0 delta is exactly zero");
  check(streams[1] == before[1], "Stream 1 delta is exactly zero");
  check(streams[2] != before[2], "Stream 2 changes");
  auto delta = sidecar.evaluate_with({}, streams[2]);
  check(delta.gate[0] == 0.f && delta.gate[1] == 0.f,
        "post-sigmoid mask zeroes Streams 0/1");
  check(delta.gate[2] > 0.f && delta.fired, "Stream 2 gate fires");

  // alpha0 = 0 is an exact no-op.
  auto table_zero = make_table(table_path, rows, dim, pad, false);
  auto adapter_zero = EngramAdapter::load(adapter_path.string());
  EngramOptions zero;
  zero.tau = 0.f;
  zero.alpha = 0.f;
  EngramSidecar noop(std::move(table_zero), std::move(adapter_zero), zero);
  noop.append("The quick brown fox");
  auto frozen = streams;
  std::array<std::span<float>, 3> frozen_spans{frozen[0], frozen[1],
                                               frozen[2]};
  check(!noop.inject_with({}, frozen_spans), "alpha=0 does not fire");
  check(frozen == streams, "alpha=0 delta is exactly zero");
  auto zero_delta = noop.evaluate_with({}, frozen[2]);
  for (float v : zero_delta.delta)
    check(v == 0.f, "alpha=0 delta element is exactly zero");

  // An alpha the stream cannot represent reports "did not fire" and writes
  // nothing, and a stream that cannot hold the sum is refused before any write.
  {
    for (float alpha : {1e30f, 1e35f, 1e38f, std::numeric_limits<float>::max()}) {
      auto t = make_table(table_path, rows, dim, pad, false);
      auto a = EngramAdapter::load(adapter_path.string());
      EngramOptions o;
      o.tau = 0.f;
      o.alpha = alpha;
      EngramSidecar side(std::move(t), std::move(a), o);
      side.append("The quick brown fox");
      auto d = side.evaluate_with({}, std::span<const float>(streams[2]));
      for (float v : d.delta)
        check(std::isfinite(v), "a published delta is always finite");
      if (!d.fired)
        for (float v : d.delta)
          check(v == 0.f, "a refused delta is exactly zero");
      auto keep = streams;
      std::array<std::span<float>, 3> keep_spans{keep[0], keep[1], keep[2]};
      const bool fired = side.inject_with({}, keep_spans);
      check(fired == d.fired, "injection agrees with the published gate");
      if (!fired)
        check(keep == streams, "a refused injection leaves the streams alone");
    }
    // A stream element that cannot hold the sum is refused, and the rest of the
    // stream is not written first: the check covers every element.
    auto t = make_table(table_path, rows, dim, pad, false);
    auto a = EngramAdapter::load(adapter_path.string());
    EngramOptions o;
    o.tau = 0.f;
    o.alpha = 0.8f;
    EngramSidecar side(std::move(t), std::move(a), o);
    side.append("The quick brown fox");
    auto hot = streams;
    hot[2][0] = std::numeric_limits<float>::infinity();
    const auto hot_before = hot;
    std::array<std::span<float>, 3> hot_spans{hot[0], hot[1], hot[2]};
    bool threw = false;
    try {
      side.inject_with({}, hot_spans);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    check(threw, "an injection into a non-finite stream is refused");
    check(hot == hot_before, "a refused injection writes nothing");
  }

  // tau is a hard threshold: firing is non-increasing and fully blocked above 1.
  const std::array<std::string, 4> suffixes{"hello world", "日本語の文",
                                            "int x = 1;", "a b c d"};
  int previous = int(suffixes.size()) + 1;
  for (float tau : {0.f, 0.1f, 0.25f, 0.5f, 0.75f, 2.f}) {
    auto t = make_table(table_path, rows, dim, pad, false);
    auto a = EngramAdapter::load(adapter_path.string());
    EngramOptions o;
    o.tau = tau;
    o.alpha = 0.8f;
    EngramSidecar s(std::move(t), std::move(a), o);
    int fired = 0;
    for (const auto &suffix : suffixes) {
      s.reset_suffix();
      s.append(suffix);
      if (s.evaluate_with({}, std::span<const float>(streams[2])).fired)
        ++fired;
    }
    check(fired <= previous, "tau firing rate is non-increasing");
    if (tau > 1.f)
      check(fired == 0, "tau above 1 blocks every suffix");
    previous = fired;
  }

  // SHUFFLED_HASH is a deterministic control mode with a different result.
  auto t_normal = make_table(table_path, rows, dim, pad, false);
  auto a_normal = EngramAdapter::load(adapter_path.string());
  EngramSidecar normal(std::move(t_normal), std::move(a_normal), options);
  normal.append("The quick brown fox");
  auto normal_delta = normal.evaluate_with({}, std::span<const float>(streams[2]));
  auto t_shuf = make_table(table_path, rows, dim, pad, true);
  auto a_shuf = EngramAdapter::load(adapter_path.string());
  EngramOptions shuffled_options = options;
  shuffled_options.shuffled = true;
  EngramSidecar shuffled(std::move(t_shuf), std::move(a_shuf),
                         shuffled_options);
  shuffled.append("The quick brown fox");
  auto shuffled_delta =
      shuffled.evaluate_with({}, std::span<const float>(streams[2]));
  check(normal_delta.hash.rows != shuffled_delta.hash.rows,
        "SHUFFLED_HASH rows differ");
  check(normal_delta.delta != shuffled_delta.delta,
        "SHUFFLED_HASH delta differs");

  // An invalid suffix injects nothing.
  noop.reset_suffix();
  auto invalid = noop.evaluate_with({}, std::span<const float>(streams[2]));
  check(!invalid.hash.valid && !invalid.fired, "invalid suffix fails closed");

  // Adapter validation.
  const auto bad_magic = temp_path("adapter-magic.bin");
  write_adapter(bad_magic, dim, 8, true);
  throws([&] { EngramAdapter::load(bad_magic.string()); },
         "adapter magic mismatch");
  const auto truncated = temp_path("adapter-truncated.bin");
  write_adapter(truncated, dim, 8, false, true);
  throws([&] { EngramAdapter::load(truncated.string()); },
         "adapter size mismatch");
  auto t_mismatch = make_table(table_path, rows, dim, pad, false);
  auto a_mismatch = EngramAdapter::load(adapter_path.string());
  a_mismatch.donor_dim += 1;
  throws([&] { EngramSidecar s(std::move(t_mismatch),
                               std::move(a_mismatch), options); },
         "adapter donor dim mismatch");
  EngramOptions bad_tau;
  bad_tau.tau = -1.f;
  auto t_bad = make_table(table_path, rows, dim, pad, false);
  auto a_bad = EngramAdapter::load(adapter_path.string());
  throws([&] { EngramSidecar s(std::move(t_bad), std::move(a_bad), bad_tau); },
         "negative tau rejected");

  std::filesystem::remove(table_path);
  std::filesystem::remove(adapter_path);
  std::filesystem::remove(bad_magic);
  std::filesystem::remove(truncated);
}

int main() {
  suffix_test();
  table_test();
  adapter_test(temp_path("adapter-table.bin"));
  std::puts("Nano Engram sidecar synthetic reference passed");
  return 0;
}
