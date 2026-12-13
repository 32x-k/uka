#include "hsaco.hpp"
#include "hsaco_audit.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct State {
  unsigned failures = 0;
  void require(bool condition, const std::string &message) {
    if (!condition) {
      std::cerr << "FAIL: " << message << '\n';
      ++failures;
    }
  }
};

std::vector<std::byte> read_binary(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path);
  std::vector<char> bytes(std::istreambuf_iterator<char>(input), {});
  std::vector<std::byte> out(bytes.size());
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

template <class T> T read_at(std::span<const std::byte> bytes, size_t offset) {
  if (offset > bytes.size() || sizeof(T) > bytes.size() - offset)
    throw std::runtime_error("truncated test ELF");
  T value{};
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return value;
}

template <class T> void write_at(std::vector<std::byte> &bytes, size_t offset,
                                 const T &value) {
  if (offset > bytes.size() || sizeof(T) > bytes.size() - offset)
    throw std::runtime_error("test patch is out of bounds");
  std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

struct RelocLayout {
  size_t section_file_offset = 0;
  size_t section_address = 0;
  size_t dynsym_file_offset = 0;
  uint64_t symbol_index = 0;
  uint64_t info = 0;
};

RelocLayout relocation_layout(std::span<const std::byte> bytes) {
  const auto header = read_at<Elf64_Ehdr>(bytes, 0);
  for (size_t index = 0; index < header.e_shnum; ++index) {
    const size_t section_offset = header.e_shoff + index * sizeof(Elf64_Shdr);
    const auto section = read_at<Elf64_Shdr>(bytes, section_offset);
    if (section.sh_type != SHT_RELA || !section.sh_size)
      continue;
    const auto relocation = read_at<Elf64_Rela>(bytes, section.sh_offset);
    const auto symbols_offset =
        header.e_shoff + section.sh_link * sizeof(Elf64_Shdr);
    const auto symbols = read_at<Elf64_Shdr>(bytes, symbols_offset);
    return {section.sh_offset, static_cast<size_t>(section.sh_addr),
            static_cast<size_t>(symbols.sh_offset),
            ELF64_R_SYM(relocation.r_info), relocation.r_info};
  }
  throw std::runtime_error("test HSACO has no relocation section");
}

void patch_type(std::vector<std::byte> &bytes, const RelocLayout &layout,
                uint32_t type) {
  const uint64_t info = (layout.info & 0xffffffff00000000ull) | type;
  write_at(bytes, layout.section_file_offset + offsetof(Elf64_Rela, r_info),
           info);
}

void patch_symbol(std::vector<std::byte> &bytes, const RelocLayout &layout,
                  uint64_t symbol) {
  const uint64_t info = (symbol << 32) | (layout.info & 0xffffffffull);
  write_at(bytes, layout.section_file_offset + offsetof(Elf64_Rela, r_info),
           info);
}

void patch_offset(std::vector<std::byte> &bytes, const RelocLayout &layout,
                  uint64_t offset) {
  write_at(bytes, layout.section_file_offset + offsetof(Elf64_Rela, r_offset),
           offset);
}

void patch_addend(std::vector<std::byte> &bytes, const RelocLayout &layout,
                  int64_t addend) {
  write_at(bytes, layout.section_file_offset + offsetof(Elf64_Rela, r_addend),
           addend);
}

void patch_symbol_type(std::vector<std::byte> &bytes,
                       const RelocLayout &layout) {
  const size_t offset = layout.dynsym_file_offset +
                        layout.symbol_index * sizeof(Elf64_Sym) +
                        offsetof(Elf64_Sym, st_info);
  const auto info = read_at<uint8_t>(bytes, offset);
  write_at(bytes, offset,
           static_cast<uint8_t>((info & 0xf0u) | uint8_t(STT_FUNC)));
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: uka-native-hsaco-relocation-test MANIFEST\n";
    return 2;
  }
  State state;
  std::ifstream manifest(argv[1]);
  if (!manifest) {
    std::cerr << "cannot open manifest " << argv[1] << '\n';
    return 2;
  }
  std::string path, line;
  while (std::getline(manifest, line)) {
    const auto first = line.find('\t');
    const auto second = first == std::string::npos ? std::string::npos
                                                   : line.find('\t', first + 1);
    if (first == std::string::npos || second == std::string::npos)
      continue;
    if (line.substr(0, first) == "gfx1201" &&
        line.substr(first + 1, second - first - 1) == "src/kernels/exl3_ops.hip")
      path = line.substr(second + 1);
  }
  if (path.empty()) {
    std::cerr << "manifest lacks exl3_ops.gfx1201\n";
    return 2;
  }

  const auto bytes = read_binary(path);
  const std::span<const std::byte> span(bytes.data(), bytes.size());
  const auto relocations = uka::amd::validate_hsaco_relocations(span);
  state.require(relocations.size() == 1,
                "exl3 gfx1201 should contain exactly one supported relocation");
  if (relocations.size() == 1) {
    state.require(relocations[0].offset % 8 == 0,
                  "relocation write offset is not aligned");
    state.require(relocations[0].target != 0,
                  "relocation target is the null image address");
    state.require(relocations[0].target < relocations[0].offset,
                  "test invariant changed: LUT is no longer below the GOT");
  }

  auto audit = uka::amd::audit_hsaco(span, "gfx1201", true);
  state.require(audit.relocation_count == 1 &&
                    audit.unsupported_relocation_count == 0,
                "audit does not classify the internal ABS64 relocation as supported");
  std::string kernel_name;
  for (const auto &kernel : audit.kernels)
    if (kernel.loader_accepted &&
        kernel.demangled_name.find("fused_part_rows") != std::string::npos) {
      kernel_name = kernel.name;
      break;
    }
  state.require(!kernel_name.empty(), "no ready EXL3 fused kernel found");
  if (kernel_name.empty())
    return 1;

  const auto image = uka::amd::load_hsaco(span, "gfx1201", kernel_name);
  state.require(image.relocations == relocations,
                "loader does not expose validated relocation metadata");

  // Reusing the parsed module must not reuse another kernel's descriptor,
  // nor should a failed lookup poison a later load.
  uka::amd::HsacoModule module(span, "gfx1201");
  bool missing_rejected = false;
  try {
    (void)module.load("missing_exl3_kernel");
  } catch (const std::invalid_argument &) {
    missing_rejected = true;
  }
  state.require(missing_rejected, "missing kernel accepted by cached module");
  const auto first = module.load(kernel_name);
  bool second_loaded = false;
  for (const auto &kernel : audit.kernels) {
    if (!kernel.loader_accepted || kernel.name == kernel_name) continue;
    const auto other = module.load(kernel.name);
    state.require(other.descriptor == kernel.descriptor_symbol_value &&
                      image.image && other.image && other.image == first.image &&
                      *other.image == *image.image && other.image_hash == image.image_hash &&
                      other.relocations == relocations,
                  "cached module returned inconsistent kernel data");
    second_loaded = true;
    break;
  }
  state.require(second_loaded, "missing second valid kernel");
  const auto replay = module.load(kernel_name);
  state.require(replay.entry == image.entry && replay.descriptor == image.descriptor &&
                    replay.kernarg_size == image.kernarg_size,
                "cached module changed entry or arguments");

  const auto layout = relocation_layout(span);
  auto expect_reject = [&](const std::string &label, auto mutate) {
    auto mutated = bytes;
    mutate(mutated);
    bool validator_rejected = false, loader_rejected = false;
    try {
      (void)uka::amd::validate_hsaco_relocations(
          std::span<const std::byte>(mutated.data(), mutated.size()));
    } catch (const std::invalid_argument &) {
      validator_rejected = true;
    }
    try {
      (void)uka::amd::load_hsaco(
          std::span<const std::byte>(mutated.data(), mutated.size()), "gfx1201",
          kernel_name);
    } catch (const std::invalid_argument &) {
      loader_rejected = true;
    }
    state.require(validator_rejected, label + ": validator accepted mutation");
    state.require(loader_rejected, label + ": loader accepted mutation");
  };

  expect_reject("unsupported relocation type", [&](auto &copy) {
    patch_type(copy, layout, 4); // R_AMDGPU_REL32
  });
  expect_reject("read-only relocation write", [&](auto &copy) {
    patch_offset(copy, layout, 0x1000);
  });
  expect_reject("unaligned relocation write", [&](auto &copy) {
    patch_offset(copy, layout, 0x2cba04);
  });
  expect_reject("out-of-image relocation write", [&](auto &copy) {
    patch_offset(copy, layout, 1ull << 25);
  });
  expect_reject("undefined relocation symbol", [&](auto &copy) {
    patch_symbol(copy, layout, 0);
  });
  expect_reject("negative relocation addend", [&](auto &copy) {
    patch_addend(copy, layout, -8);
  });
  expect_reject("out-of-object relocation addend", [&](auto &copy) {
    patch_addend(copy, layout, int64_t(1) << 32);
  });
  expect_reject("non-object relocation symbol", [&](auto &copy) {
    patch_symbol_type(copy, layout);
  });

  if (state.failures)
    std::cerr << state.failures << " relocation test failures\n";
  else
    std::cout << "internal ABS64 relocation validation tests passed\n";
  return state.failures ? 1 : 0;
}
