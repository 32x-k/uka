#include "uka/exl3.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <random>
#include <string_view>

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

float reference_codeword(uint16_t state, Exl3Codebook cb) {
  if (cb == Exl3Codebook::MUL1) {
    const uint32_t x = uint32_t(state) * 0x83dcd12du;
    const int sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const double scale = std::bit_cast<_Float16>(uint16_t(0x1eee));
    const double bias = std::bit_cast<_Float16>(uint16_t(0xc931));
    return _Float16((1024 + sum) * scale + bias);
  }
  uint32_t x = cb == Exl3Codebook::MCG ? uint32_t(state) * 0xcbac1fed
                                       : uint32_t(state) * 89226354u + 64248484u;
  x = (x & 0x8fff8fff) ^ 0x3b603b60;
  return _Float16(float(std::bit_cast<_Float16>(uint16_t(x))) +
                  float(std::bit_cast<_Float16>(uint16_t(x >> 16))));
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
      raw[n * 128 + k] = reference_codeword(state, w.cb);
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

void hip_check(hipError_t status) {
  check(status == hipSuccess, hipGetErrorString(status));
}

void check_gpu_projection(Exl3Matrix w, const std::string &name) {
  constexpr int width = 128, rows = 16;
  const auto dense = exl3_dequantize(w);
  std::mt19937 rng(82);
  std::vector<_Float16> inputs(width * rows);
  for (auto &x : inputs) x = (int(rng() % 2049) - 1024) / 8192.f;
  void *trellis;
  _Float16 *suh, *svh, *x, *scratch;
  float *y;
  hip_check(hipMalloc(&trellis, w.trellis_bytes));
  hip_check(hipMalloc(&suh, width * sizeof(*suh)));
  hip_check(hipMalloc(&svh, width * sizeof(*svh)));
  hip_check(hipMalloc(&x, inputs.size() * sizeof(*x)));
  hip_check(hipMalloc(&scratch, inputs.size() * sizeof(*scratch)));
  hip_check(hipMalloc(&y, inputs.size() * sizeof(*y)));
  hip_check(hipMemcpy(trellis, w.trellis, w.trellis_bytes, hipMemcpyHostToDevice));
  hip_check(hipMemcpy(suh, w.suh, width * sizeof(*suh), hipMemcpyHostToDevice));
  hip_check(hipMemcpy(svh, w.svh, width * sizeof(*svh), hipMemcpyHostToDevice));
  hip_check(hipMemcpy(x, inputs.data(), inputs.size() * sizeof(*x), hipMemcpyHostToDevice));
  w.trellis = trellis;
  w.suh = suh;
  w.svh = svh;

  for (int m : {1, 8, rows}) {
    if (m < rows) hip_check(launch_exl3_gemv_f16(w, x, y, scratch, m));
    else hip_check(launch_exl3_gemm_wmma(w, x, y, scratch, m, nullptr, true));
    std::vector<float> actual(m * width);
    hip_check(hipMemcpy(actual.data(), y, actual.size() * sizeof(*y), hipMemcpyDeviceToHost));
    double maximum = 0;
    for (int row = 0; row < m; ++row) {
      for (int n = 0; n < width; ++n) {
        double expected = 0;
        for (int k = 0; k < width; ++k)
          expected += double(dense[n * width + k]) * double(inputs[row * width + k]);
        const double error = std::abs(actual[row * width + n] - expected);
        check(error < 0.001, name + " GPU result against CPU dot product");
        maximum = std::max(maximum, error);
      }
    }
    std::printf("%s bpw=%.1f M=%d %s max_abs=%.9g\n", name.c_str(),
                w.bits_x2() / 2., m, m < rows ? "GEMV" : "FP16 WMMA", maximum);
  }

  for (void *ptr : {trellis, static_cast<void *>(suh), static_cast<void *>(svh),
                    static_cast<void *>(x), static_cast<void *>(scratch), static_cast<void *>(y)})
    hip_check(hipFree(ptr));
}

void check_checkpoint(const std::filesystem::path &dir, bool gpu) {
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
  size_t head_at = 0;
  for (size_t mi = 0; mi < matrices.size(); ++mi) {
    const auto &[name, rate] = matrices[mi];
    if (name == "lm_head") head_at = payload.size();
    auto &tile_words = words.emplace_back(64 * rate * 4);
    for (auto &word : tile_words) word = rng();
    tensor(name + ".trellis", name == "lm_head" ? "U16" : "I16",
           "[8,8," + std::to_string(rate * 8) + "]",
           tile_words.data(), tile_words.size() * sizeof(uint32_t));
    tensor(name + ".suh", "F16", "[128]", suh, sizeof(suh));
    tensor(name + ".svh", "F16", "[128]", svh, sizeof(svh));
    tensor(name + (mi % 3 == 1 ? ".mcg" : ".mul1"), "U32", "[]", &multiplier,
           sizeof(multiplier));
  }
  const size_t head_end = payload.size();
  tensor("vision.extra", "U32", "[]", &multiplier, sizeof(multiplier));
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
  check(checkpoint.language_ranges().empty(), "no readahead before open");
  check(checkpoint.open(dir.string(), error), "open synthetic checkpoint");
  check(checkpoint.language_ranges([](const std::string &) { return false; }).empty(),
        "warm files need no read-ahead");
  const auto ranges = checkpoint.language_ranges();
  check(ranges.size() == 1 && ranges[0].path == (dir / "weights.safetensors").string() &&
        ranges[0].first == 8 + header.size() + head_at &&
        ranges[0].end == 8 + header.size() + head_end,
        "mixed shard readahead covers just the language head");
  check(std::abs(checkpoint.nominal_bpw() - 4.05) < 1e-9,
        "quantization config exposes nominal 4.05 bpw");
  check(!checkpoint.quant_identity().empty() &&
        checkpoint.quant_identity().find("codebook=mul1") != std::string::npos &&
        checkpoint.quant_identity().find("head_bits=8") != std::string::npos,
        "quantization identity records codebook, bitrate, and head bits");
  for (size_t i = 0; i < matrices.size(); ++i) {
    const auto &[name, rate] = matrices[i];
    Exl3Matrix w;
    check(checkpoint.matrix(name, w, error), name + " loads");
    const Exl3Codebook expected_cb =
        i % 3 == 1 ? Exl3Codebook::MCG : Exl3Codebook::MUL1;
    check(w.rows == 128 && w.cols == 128 && w.bits_x2() == rate &&
          w.cb == expected_cb && exl3_supported_rate(rate), name + " descriptor");
    check(w.packed_bytes() == words[i].size() * sizeof(uint32_t) + 512,
          name + " placement bytes");
    check_matrix(w, words[i]);
    if (gpu) check_gpu_projection(w, name);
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

int main(int argc, char **argv) {
  const bool gpu = argc == 2 && std::string_view(argv[1]) == "--gpu";
  check(argc == 1 || gpu, "usage: uka-exl3-highbpw-test [--gpu]");
  if (gpu) {
    hipDeviceProp_t props;
    hip_check(hipGetDeviceProperties(&props, 0));
    std::printf("GPU %s (%s)\n", props.name, props.gcnArchName);
  }
  char path[] = "exl3-highbpw-fixture-XXXXXX";
  check(mkdtemp(path) != nullptr, "create fixture directory");
  check_checkpoint(path, gpu);
  std::filesystem::remove_all(path);
  check_placement();
  std::puts("exl3-highbpw-test: PASS (H8, mixed rate/codebook descriptors, bit windows, dequantization, placement)");
}
