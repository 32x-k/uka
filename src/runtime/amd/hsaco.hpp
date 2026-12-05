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
  uint32_t arch, kernarg_size, kernarg_alignment, max_workgroup, lds_bytes;
  uint32_t rsrc1, rsrc2, rsrc3;
  uint16_t properties;
  bool packed_buffer_args;
};
KernelImage load_hsaco(std::span<const std::byte> file, std::string_view target,
                       std::string_view kernel);
} // namespace uka::amd
