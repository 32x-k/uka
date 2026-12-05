#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>
namespace uka::amd {
struct KernelImage {
  std::vector<std::byte> image;
  uint64_t descriptor, entry;
};
KernelImage load_hsaco(std::span<const std::byte> file, std::string_view target,
                       std::string_view kernel);
} // namespace uka::amd
