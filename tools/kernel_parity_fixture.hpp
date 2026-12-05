#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace parity {
inline constexpr std::string_view kernel = "parity_vector_add";
inline constexpr unsigned groups = 4, threads = 64;
using Data = std::array<uint32_t, groups * threads>;
struct Inputs {
  Data a{}, b{};
  Inputs() {
    for (uint32_t i = 0; i < a.size(); ++i) {
      a[i] = 0x9e3779b9u * (i + 1);
      b[i] = 0xffffffffu - i * i;
    }
  }
};

inline uint32_t target(std::string_view arch) {
  if (arch == "gfx1151")
    return 110501;
  if (arch == "gfx1201")
    return 120001;
  throw std::invalid_argument("expected gfx1151 or gfx1201");
}

inline std::vector<std::byte> read(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.seekg(0, std::ios::end);
  std::vector<std::byte> bytes(static_cast<size_t>(file.tellg()));
  file.seekg(0);
  file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  return bytes;
}
} // namespace parity
