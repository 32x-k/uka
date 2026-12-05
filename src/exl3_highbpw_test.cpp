#include "uka/exl3.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>

using namespace uka;

namespace {
void check(bool condition, const std::string &message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

uint16_t reference_state(const uint32_t *tile, int pos, int rate) {
  const int length = 128 * rate;
  const int start = (pos + 1) * rate / 2 - 16;
  uint16_t state = 0;
  for (int bit = 0; bit < 16; ++bit) {
    const int i = (start + bit + length) % length;
    state = (state << 1) | ((tile[i / 32] >> (31 - i % 32)) & 1);
  }
  return state;
}

float reference_mul1(uint16_t state) {
  const uint32_t x = uint32_t(state) * 0x83dcd12du;
  const int sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
  const double scale = std::bit_cast<_Float16>(uint16_t(0x1eee));
  const double bias = std::bit_cast<_Float16>(uint16_t(0xc931));
  return _Float16((1024 + sum) * scale + bias);
}

void check_matrix(const Exl3Matrix &w, const std::vector<uint32_t> &words) {
  const int rate = w.bits_x2();
  std::vector<float> raw(128 * 128);
  for (int k = 0; k < 128; ++k) {
    for (int n = 0; n < 128; ++n) {
      const auto *tile = words.data() + (k / 16 * 8 + n / 16) * rate * 4;
      const int r = k % 16, c = n % 16;
      const int pos = ((c % 8) * 4 + (r % 8) / 2) * 8 +
                      (r % 2) + (r / 8) * 2 + (c / 8) * 4;
      const auto win = exl3_state_window(pos, rate);
      const uint64_t pair = uint64_t(tile[win.previous]) << 32 | tile[win.current];
      const uint16_t state = reference_state(tile, pos, rate);
      check(uint16_t(pair >> win.shift) == state, "word window at rate " + std::to_string(rate));
      raw[n * 128 + k] = reference_mul1(state);
    }
  }
  const auto actual = exl3_dequantize(w);
  check(actual.size() == raw.size(), "dequantized matrix size");
  // Direct Walsh-Hadamard sums provide an oracle independent of the loader's
  // rolling-state unpacker and butterfly transform.
  for (int n : {0, 1, 63, 127}) {
    for (int k = 0; k < 128; ++k) {
      double expected = 0;
      for (int j = 0; j < 128; ++j) {
        for (int i = 0; i < 128; ++i) {
          const bool negative = (std::popcount(unsigned(n & j)) +
                                 std::popcount(unsigned(k & i))) % 2;
          expected += negative ? -raw[j * 128 + i] : raw[j * 128 + i];
        }
      }
      const float scaled = expected * (n % 2 ? -0.5 : 0.5) * (k % 2 ? -1.5 : 1.5) / 128;
      check(std::abs(actual[n * 128 + k] - scaled) < 1e-6f, "dequantized weight");
    }
  }
}

void check_checkpoint(const std::filesystem::path &dir) {
  const std::vector<std::pair<std::string, int>> matrices = {
      {"layer.expert.gate_proj", 6}, {"layer.expert.up_proj", 7},
      {"layer.expert.down_proj", 10}, {"layer.dense", 8},
      {"layer.next_dense", 12}, {"layer.attn", 14}, {"lm_head", 16}};
  std::mt19937 rng(405);
  std::vector<std::vector<uint32_t>> words;
  std::vector<uint8_t> payload;
  std::string header = "{", index = "{\"weight_map\":{";
  auto tensor = [&](const std::string &name, const char *dtype,
                    const std::string &shape, const void *data, size_t bytes) {
    if (header.size() > 1) {
      header += ',';
      index += ',';
    }
    index += "\"" + name + "\":\"weights.safetensors\"";
    header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape +
              ",\"data_offsets\":[" + std::to_string(payload.size()) + "," +
              std::to_string(payload.size() + bytes) + "]}";
    const auto *p = static_cast<const uint8_t *>(data);
    payload.insert(payload.end(), p, p + bytes);
  };
  _Float16 suh[128], svh[128];
  for (int i = 0; i < 128; ++i) {
    suh[i] = i % 2 ? -1.5f : 1.5f;
    svh[i] = i % 2 ? -0.5f : 0.5f;
  }
  constexpr uint32_t multiplier = 0x83dcd12du;
  for (const auto &[name, rate] : matrices) {
    auto &tile_words = words.emplace_back(64 * rate * 4);
    for (auto &word : tile_words) word = rng();
    tensor(name + ".trellis", name == "lm_head" ? "U16" : "I16",
           "[8,8," + std::to_string(rate * 8) + "]",
           tile_words.data(), tile_words.size() * sizeof(uint32_t));
    tensor(name + ".suh", "F16", "[128]", suh, sizeof(suh));
    tensor(name + ".svh", "F16", "[128]", svh, sizeof(svh));
    tensor(name + ".mul1", "U32", "[]", &multiplier, sizeof(multiplier));
  }
  header += '}';
  std::ofstream(dir / "quantization_config.json")
      << R"({"version":"1.6.1","codebook":"mul1","bits":4.05,"head_bits":8,"out_scales":"always"})";
  std::ofstream(dir / "model.safetensors.index.json") << index << "}}";
  {
    std::ofstream shard(dir / "weights.safetensors", std::ios::binary);
    const uint64_t length = header.size();
    shard.write(reinterpret_cast<const char *>(&length), sizeof(length));
    shard << header;
    shard.write(reinterpret_cast<const char *>(payload.data()), payload.size());
    check(bool(shard), "write synthetic safetensors");
  }
  Exl3Checkpoint checkpoint;
  std::string error;
  check(checkpoint.open(dir.string(), error), "open synthetic checkpoint");
  for (size_t i = 0; i < matrices.size(); ++i) {
    const auto &[name, rate] = matrices[i];
    Exl3Matrix w;
    check(checkpoint.matrix(name, w, error), name + " loads");
    check(w.rows == 128 && w.cols == 128 && w.bits_x2() == rate &&
          w.cb == Exl3Codebook::MUL1 && exl3_supported_rate(rate), name + " descriptor");
    check(w.packed_bytes() == words[i].size() * sizeof(uint32_t) + 512,
          name + " placement bytes");
    check_matrix(w, words[i]);
  }
}

void check_placement() {
  auto matrix = [](int n, int k, int rate) {
    Exl3Matrix w;
    w.rows = n;
    w.cols = k;
    w.trellis_bytes = size_t(n) * k / 16 * rate;
    return w.packed_bytes();
  };
  check(matrix(248320, 2560, 16) == 636200960, "H8 resident bytes");
  const uint64_t heaviest = 2 * matrix(640, 2560, 7) + matrix(2560, 640, 10);
  check(heaviest == 2476800 && heaviest == 3 * matrix(640, 2560, 8),
        "heaviest routed expert bytes");
  // R9700 audit budget after fixed weights and a 3 GiB runtime reserve.
  constexpr uint64_t hot_budget = 25086638960;
  check(hot_budget / (48 * heaviest) == 211, "211 of 512 slots per layer");
}
} // namespace

int main() {
  char path[] = "exl3-highbpw-fixture-XXXXXX";
  check(mkdtemp(path) != nullptr, "create fixture directory");
  check_checkpoint(path);
  std::filesystem::remove_all(path);
  check_placement();
  std::puts("exl3-highbpw-test: PASS (H8, mixed descriptors, bit windows, dequantization, placement)");
}
