#include "uka/exl3.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace uka;

namespace {

int failures = 0;

void expect(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

bool bytes_equal(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() &&
         (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}

struct Fixture {
  std::vector<uint8_t> storage;
  std::vector<_Float16> suh, svh;
  Exl3Matrix matrix{};
  size_t payload_bytes = 0;
};

Fixture make_matrix(int n, int k, int bits_x2, Exl3Codebook cb, uint32_t seed) {
  std::mt19937 rng(seed);
  Fixture f;
  f.payload_bytes = size_t(n) * k / 16 * bits_x2;
  // Keep one leading byte so the trellis view itself is deliberately unaligned,
  // matching the odd shard offsets tolerated by the checkpoint loader.
  f.storage.resize(f.payload_bytes + 1);
  for (size_t i = 0; i < f.payload_bytes; ++i)
    f.storage[1 + i] = uint8_t(rng());
  f.suh.resize(k);
  f.svh.resize(n);
  for (auto &v : f.suh)
    v = _Float16((rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f));
  for (auto &v : f.svh)
    v = _Float16((rng() % 2 ? 1 : -1) * (0.5f + (rng() % 8) / 8.f));
  f.matrix = {f.storage.data() + 1,
              f.suh.data(),
              f.svh.data(),
              n,
              k,
              uint8_t(bits_x2 / 2),
              bool(bits_x2 % 2),
              cb,
              f.payload_bytes};
  return f;
}

const char *layout_name(Exl3RepackLayout layout) {
  return layout == Exl3RepackLayout::Gfx1201Gemv ? "gfx1201-gemv"
                                                 : "gfx1151-wmma";
}

void run_case(int n, int k, int bits_x2, Exl3Codebook cb,
              Exl3RepackLayout layout, uint32_t seed) {
  Fixture f = make_matrix(n, k, bits_x2, cb, seed);
  std::vector<uint16_t> packed, roundtrip;
  std::string error;
  char what[256];

  std::snprintf(what, sizeof(what), "repack n=%d k=%d bits_x2=%d cb=%d %s", n,
                k, bits_x2, int(cb), layout_name(layout));
  expect(exl3_wave32_repack(f.matrix, layout, packed, error), what);
  if (!error.empty())
    expect(false, error.c_str());
  expect(packed.size() * sizeof(uint16_t) == f.payload_bytes,
         "repack preserves exact compressed byte count");
  const bool layout_identity = layout == Exl3RepackLayout::Gfx1201Gemv && n == 128;
  expect((std::memcmp(packed.data(), f.storage.data() + 1, f.payload_bytes) != 0) !=
             layout_identity,
         "wave32 permutation matches the target tile-order contract");

  error.clear();
  expect(exl3_wave32_unrepack(f.matrix, layout, packed, roundtrip, error),
         "unrepack succeeds");
  expect(roundtrip.size() * sizeof(uint16_t) == f.payload_bytes,
         "unrepack preserves exact compressed byte count");
  expect(!std::memcmp(roundtrip.data(), f.storage.data() + 1, f.payload_bytes),
         "unrepack is byte-identical to the checkpoint tensor");

  const std::vector<float> reference = exl3_dequantize(f.matrix);
  Exl3Matrix repacked_matrix = f.matrix;
  repacked_matrix.trellis = packed.data();
  const std::vector<float> decoded =
      exl3_wave32_dequantize(repacked_matrix, layout);
  expect(bytes_equal(reference, decoded),
         "direct wave32 decode is bitwise identical to native decode");
}

uint16_t tile_tag(const std::vector<uint16_t> &packed, size_t tile,
                  int bits_x2) {
  uint16_t v;
  std::memcpy(&v, packed.data() + tile * 8 * bits_x2, sizeof(v));
  return v;
}

void run_mapping_contract() {
  Fixture f = make_matrix(256, 128, 4, Exl3Codebook::MUL1, 77);
  std::memset(f.storage.data() + 1, 0, f.payload_bytes);
  constexpr int ktiles = 8, ntiles = 16;
  for (int kt = 0; kt < ktiles; ++kt)
    for (int nt = 0; nt < ntiles; ++nt) {
      const uint16_t logical = uint16_t(kt * ntiles + nt);
      std::memcpy(f.storage.data() + 1 + size_t(logical) * 64, &logical,
                  sizeof(logical));
    }

  std::vector<uint16_t> packed;
  std::string error;
  expect(exl3_wave32_repack(f.matrix, Exl3RepackLayout::Gfx1201Gemv, packed,
                            error),
         "gfx1201 mapping fixture repacks");
  // gfx1201: 4x8 superblocks. Logical tile 64 (kt=4,nt=0) starts the second
  // K superblock at ordinal 32; (kt=0,nt=8) starts the next 128-output
  // block's first superblock at ordinal 64.
  expect(tile_tag(packed, 32, 4) == 64, "gfx1201 K-superblock ordering");
  expect(tile_tag(packed, 64, 4) == 8, "gfx1201 output-block ordering");

  expect(exl3_wave32_repack(f.matrix, Exl3RepackLayout::Gfx1151Wmma, packed,
                            error),
         "gfx1151 mapping fixture repacks");
  // gfx1151: eight K tiles for one 16-output tile are consecutive.
  // Logical tile 64 (kt=4,nt=0) therefore lands at ordinal 4 and
  // logical tile 1 (kt=0,nt=1) at ordinal 8.
  expect(tile_tag(packed, 4, 4) == 64, "gfx1151 consecutive-K ordering");
  expect(tile_tag(packed, 8, 4) == 1, "gfx1151 output-tile ordering");
}

void run_negative_tests() {
  Fixture f = make_matrix(128, 128, 4, Exl3Codebook::MUL1, 991);
  std::vector<uint16_t> packed, out(1, 0), roundtrip;
  std::string error;
  expect(exl3_wave32_repack(f.matrix, Exl3RepackLayout::Gfx1201Gemv, packed,
                            error),
         "negative-test fixture repacks");
  expect(!exl3_wave32_unrepack(f.matrix, Exl3RepackLayout::Gfx1201Gemv, out,
                              roundtrip, error),
         "short repacked payload is rejected");
  Exl3Matrix bad = f.matrix;
  bad.trellis_bytes -= 2;
  error.clear();
  expect(!exl3_wave32_repack(bad, Exl3RepackLayout::Gfx1201Gemv, packed, error),
         "corrupt native payload size is rejected");
  bad = f.matrix;
  bad.rows = 120;
  error.clear();
  expect(!exl3_wave32_repack(bad, Exl3RepackLayout::Gfx1201Gemv, packed, error),
         "non-128-multiple rows are rejected");
}

} // namespace

int main() {
  const Exl3RepackLayout layouts[] = {Exl3RepackLayout::Gfx1201Gemv,
                                      Exl3RepackLayout::Gfx1151Wmma};
  const int rates[] = {3, 4, 5, 6, 7, 8, 12};
  uint32_t seed = 20261202;
  for (auto layout : layouts)
    for (auto [n, k] : {std::pair{128, 128}, std::pair{384, 256}})
      for (int bits_x2 : rates)
        run_case(n, k, bits_x2, Exl3Codebook::MUL1, layout, seed++);

  for (auto layout : layouts)
    for (auto cb : {Exl3Codebook::MCG, Exl3Codebook::ThreeInst})
      run_case(256, 128, 5, cb, layout, seed++);

  run_mapping_contract();
  run_negative_tests();
  if (failures) {
    std::fprintf(stderr, "exl3-repack-test: %d failure(s)\n", failures);
    return 1;
  }
  std::puts("exl3-repack-test: PASS (32 cases: inverse byte equality + direct decode bitwise equality)");
  return 0;
}
