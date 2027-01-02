// Check the four-level requirement of KRT v5 MODE_F_FITQ2 on the dense
// controls of a verified R9700 Z2 pack. Build with a C++20 compiler.
// The .i8 payload is a Shape8 permutation of the signed integer weights.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::array<uint64_t, 256> histogram{};
  uint64_t total = 0, incompatible = 0, tiles = 0, tails = 0;
  for (int i = 0; i < 416; ++i) {
    std::ifstream file(std::string(argv[1]) + "/" + std::to_string(i) + ".i8",
                       std::ios::binary);
    uint32_t h[32];
    if (!file.read(reinterpret_cast<char *>(h), sizeof h) ||
        h[0] != 0x31444d41 || h[1] != 1 || !h[2] || !h[3] || h[2] > 19968 ||
        h[3] > 19968 || h[2] % 128 || h[3] % 128 ||
        (h[4] != 64 && h[4] != 128) || h[2] % (16384 / h[4]) ||
        h[15] != h[2] * h[3] / 4 || !h[21] || (h[4] / 4) % h[21] || !h[22] ||
        (h[4] / 4 / h[21]) % h[22] || h[23] != 1)
      return 3;
    const int n = h[2], k = h[3], b = h[4], t = h[21], v = h[22], m = b / 4 / t;
    const int span = 16384 / b;
    std::vector<signed char> data(n * k);
    file.seekg(uint64_t(h[9]) * 4);
    if (!file.read(reinterpret_cast<char *>(data.data()), data.size()))
      return 4;
    for (int w : data) {
      if (!(w & 1) || std::abs(w) > 31)
        return 5;
      ++histogram[w + 128];
    }
    total += data.size();
    // Undo the scale-block tiling, then address the permuted DWORD.
    auto word = [&](int r, int col) {
      int src = ((r / span * (k / b) + col / b) * span + r % span) * (b / 4) +
                col % b / 4;
      int pos = src / t % m, row = src / (b / 4) * t + src % t;
      return row / 32 * m * 32 + pos / v * 32 * v + row % 32 * v + pos % v;
    };
    for (int r = 0; r < n; r += 128) {
      for (int col = 0; col < k; col += 128) {
        ++tiles;
        uint32_t mask = 0;
        // Five distinct numerators already disprove exact four-code storage.
        for (int j = 0; j < 128 && std::popcount(mask) <= 4; ++j) {
          for (int s = 0; s < 128 && std::popcount(mask) <= 4; s += 4) {
            int index = word(r + j, col + s) * 4;
            for (int x = 0; x < 4; ++x)
              mask |= 1u << ((data[index + x] + 31) / 2);
          }
        }
        incompatible += std::popcount(mask) > 4;
      }
    }
  }
  for (int i = 0; i < 256; ++i) {
    if (!histogram[i])
      continue;
    std::cout << i - 128 << " " << histogram[i] << "\n";
    if (std::abs(i - 128) > 15)
      tails += histogram[i];
  }
  std::cout << "weights " << total << " ZP4 tails " << tails << " tiles "
            << tiles << " with >4 levels " << incompatible << "\n";
  return total != 25163726848ull || tiles != 1535872;
}
