#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace uka::amd {
struct ImageRelocation {
  uint64_t offset, target;
  bool operator==(const ImageRelocation &) const = default;
};
struct KernelArgument {
  uint32_t offset = 0, size = 0;
  std::string kind;
  bool hidden = false;
  std::string access;
};
// Kernel descriptors from one module share the same immutable load image.
// A kernel or queue can outlive the parser that produced it.
using LoadImage = std::shared_ptr<const std::vector<std::byte>>;
struct KernelImage {
  LoadImage image;
  uint64_t descriptor, entry;
  uint32_t arch, kernarg_size, kernarg_alignment, max_workgroup, lds_bytes;
  uint32_t rsrc1, rsrc2, rsrc3;
  uint16_t properties;
  bool packed_buffer_args;
  std::vector<ImageRelocation> relocations;
  std::vector<KernelArgument> arguments;
  uint32_t explicit_argument_count = 0;
  uint64_t image_hash = 0;
  std::string name;
};
std::vector<ImageRelocation>
validate_hsaco_relocations(std::span<const std::byte> file);
// One immutable code object can contain many independently validated kernels.
// The caller keeps the backing bytes alive and unchanged for this object's lifetime.
class HsacoModule {
  struct Impl;
  std::unique_ptr<Impl> impl;
public:
  HsacoModule(std::span<const std::byte> file, std::string_view target);
  ~HsacoModule();
  KernelImage load(std::string_view kernel) const;
};
KernelImage load_hsaco(std::span<const std::byte> file, std::string_view target,
                       std::string_view kernel);
} // namespace uka::amd
