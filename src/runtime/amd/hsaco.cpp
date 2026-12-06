#include "hsaco.hpp"
#include "abi/hsaco_allowlist.hpp"
#include <cstring>
#include <elf.h>
#include <llvm/BinaryFormat/MsgPackDocument.h>
#include <llvm/Support/AMDHSAKernelDescriptor.h>
#include <map>
#include <optional>
#include <stdexcept>
namespace uka::amd {
namespace {
void require(bool condition) {
  if (!condition)
    throw std::invalid_argument("unsupported or malformed HSACO");
}
using Bytes = std::span<const std::byte>;
Bytes slice(Bytes bytes, uint64_t offset, uint64_t size) {
  require(offset <= bytes.size() && size <= bytes.size() - offset);
  return bytes.subspan(offset, size);
}
template <class T> T read(Bytes bytes, uint64_t offset) {
  T value;
  auto src = slice(bytes, offset, sizeof(T));
  std::memcpy(&value, src.data(), sizeof(T));
  return value;
}
using namespace llvm::msgpack;
DocNode field(DocNode n, llvm::StringRef name) {
  require(n.getKind() == Type::Map);
  auto &map = n.getMap();
  auto it = map.find(name);
  require(it != map.end());
  return it->second;
}
uint32_t number(DocNode n) {
  require(n.getKind() == Type::UInt && n.getUInt() <= UINT32_MAX);
  return n.getUInt();
}
std::string_view string(DocNode n) {
  require(n.getKind() == Type::String);
  return n.getString();
}
ArrayDocNode array(DocNode n) {
  require(n.getKind() == Type::Array);
  return n.getArray();
}
} // namespace

namespace {
bool range_inside(uint64_t address, uint64_t size, uint64_t base,
                  uint64_t end) {
  return address >= base && address <= end && size <= end - address;
}
} // namespace

std::vector<ImageRelocation> validate_hsaco_relocations(Bytes file) {
  require(file.size() >= sizeof(Elf64_Ehdr));
  auto h = read<Elf64_Ehdr>(file, 0);
  require(std::memcmp(h.e_ident, "\177ELF\002\001\001\100\003", 9) == 0 &&
          h.e_machine == EM_AMDGPU && h.e_type == ET_DYN &&
          h.e_version == EV_CURRENT);
  require(h.e_phentsize == sizeof(Elf64_Phdr) &&
          h.e_shentsize == sizeof(Elf64_Shdr));
  auto ph = slice(file, h.e_phoff, h.e_phnum * sizeof(Elf64_Phdr));
  auto sh = slice(file, h.e_shoff, h.e_shnum * sizeof(Elf64_Shdr));
  auto section = [&](size_t i) {
    require(i < h.e_shnum);
    return read<Elf64_Shdr>(sh, i * sizeof(Elf64_Shdr));
  };
  constexpr uint64_t image_limit = 1ull << 26;
  std::vector<Elf64_Phdr> segments;
  uint64_t extent = 0;
  for (size_t i = 0; i < h.e_phnum; ++i) {
    auto p = read<Elf64_Phdr>(ph, i * sizeof(Elf64_Phdr));
    slice(file, p.p_offset, p.p_filesz);
    require(p.p_type != PT_INTERP && p.p_type != PT_TLS);
    if (p.p_type != PT_LOAD)
      continue;
    require(p.p_filesz <= p.p_memsz && p.p_vaddr >= extent &&
            p.p_vaddr <= image_limit && p.p_memsz <= image_limit - p.p_vaddr);
    extent = p.p_vaddr + p.p_memsz;
    segments.push_back(p);
  }
  require(!segments.empty());

  std::optional<uint64_t> dt_rela, dt_relasz, dt_relaent;
  size_t dynamic_sections = 0;
  for (size_t i = 0; i < h.e_shnum; ++i) {
    auto s = section(i);
    if (s.sh_type != SHT_DYNAMIC)
      continue;
    ++dynamic_sections;
    require(s.sh_entsize == sizeof(Elf64_Dyn) &&
            s.sh_size % sizeof(Elf64_Dyn) == 0);
    auto data = slice(file, s.sh_offset, s.sh_size);
    for (size_t off = 0; off < data.size(); off += sizeof(Elf64_Dyn)) {
      auto dyn = read<Elf64_Dyn>(data, off);
      std::optional<uint64_t> *slot = nullptr;
      if (dyn.d_tag == DT_RELA)
        slot = &dt_rela;
      else if (dyn.d_tag == DT_RELASZ)
        slot = &dt_relasz;
      else if (dyn.d_tag == DT_RELAENT)
        slot = &dt_relaent;
      if (slot) {
        require(!slot->has_value());
        *slot = dyn.d_un.d_val;
      }
    }
  }
  require(dynamic_sections == 1);

  std::vector<ImageRelocation> result;
  std::map<uint64_t, int> relocation_offsets;
  size_t relocation_sections = 0;
  uint64_t relocation_section_address = 0, relocation_section_size = 0;
  for (size_t i = 0; i < h.e_shnum; ++i) {
    auto s = section(i);
    require(s.sh_type != SHT_REL && s.sh_type != SHT_RELR);
    if (s.sh_type != SHT_RELA)
      continue;
    ++relocation_sections;
    require(relocation_sections == 1 && s.sh_size &&
            s.sh_entsize == sizeof(Elf64_Rela) &&
            s.sh_size % sizeof(Elf64_Rela) == 0);
    relocation_section_address = s.sh_addr;
    relocation_section_size = s.sh_size;
    require(s.sh_link < h.e_shnum);
    auto symbols_section = section(s.sh_link);
    require(symbols_section.sh_type == SHT_DYNSYM &&
            symbols_section.sh_entsize == sizeof(Elf64_Sym) &&
            symbols_section.sh_size % sizeof(Elf64_Sym) == 0);
    auto relocations = slice(file, s.sh_offset, s.sh_size);
    auto symbols = slice(file, symbols_section.sh_offset, symbols_section.sh_size);
    for (size_t off = 0; off < relocations.size(); off += sizeof(Elf64_Rela)) {
      auto relocation = read<Elf64_Rela>(relocations, off);
      require(ELF64_R_TYPE(relocation.r_info) == 3); // R_AMDGPU_ABS64
      require(ELF64_R_SYM(relocation.r_info) <
              symbols.size() / sizeof(Elf64_Sym));
      auto symbol = read<Elf64_Sym>(
          symbols, ELF64_R_SYM(relocation.r_info) * sizeof(Elf64_Sym));
      require(symbol.st_shndx != SHN_UNDEF && symbol.st_shndx < h.e_shnum &&
              symbol.st_size != 0 &&
              ELF64_ST_TYPE(symbol.st_info) == STT_OBJECT);
      const auto binding = ELF64_ST_BIND(symbol.st_info);
      require(binding == STB_LOCAL || binding == STB_GLOBAL);
      auto target_section = section(symbol.st_shndx);
      require((target_section.sh_flags & SHF_ALLOC) &&
              !(target_section.sh_flags & SHF_EXECINSTR) &&
              (target_section.sh_type == SHT_PROGBITS ||
               target_section.sh_type == SHT_NOBITS));
      require(target_section.sh_addr <= extent &&
              target_section.sh_size <= extent - target_section.sh_addr);
      require(symbol.st_value >= target_section.sh_addr &&
              symbol.st_value - target_section.sh_addr <=
                  target_section.sh_size &&
              symbol.st_size <= target_section.sh_size -
                                    (symbol.st_value - target_section.sh_addr));

      bool object_loaded = false;
      for (auto p : segments) {
        const uint64_t memory_end = p.p_vaddr + p.p_memsz;
        const uint64_t file_end = p.p_vaddr + p.p_filesz;
        const uint64_t limit = target_section.sh_type == SHT_PROGBITS
                                   ? file_end
                                   : memory_end;
        object_loaded |= range_inside(symbol.st_value, symbol.st_size,
                                      p.p_vaddr, limit);
      }
      require(object_loaded);

      require(relocation.r_offset % 8 == 0 &&
              relocation_offsets.emplace(relocation.r_offset, 0).second);
      bool write_section = false;
      for (size_t j = 0; j < h.e_shnum; ++j) {
        auto target = section(j);
        if ((target.sh_flags & SHF_ALLOC) &&
            (target.sh_flags & SHF_WRITE) &&
            !(target.sh_flags & SHF_EXECINSTR) &&
            target.sh_type == SHT_PROGBITS && target.sh_addr <= extent &&
            target.sh_size <= extent - target.sh_addr)
          write_section |= range_inside(relocation.r_offset, 8, target.sh_addr,
                                        target.sh_addr + target.sh_size);
      }
      require(write_section);
      bool write_loaded = false;
      for (auto p : segments)
        if ((p.p_flags & PF_W) && !(p.p_flags & PF_X))
          write_loaded |= range_inside(relocation.r_offset, 8, p.p_vaddr,
                                       p.p_vaddr + p.p_filesz);
      require(write_loaded);

      require(relocation.r_addend >= 0 &&
              symbol.st_value <= UINT64_MAX - uint64_t(relocation.r_addend));
      const uint64_t target = symbol.st_value + uint64_t(relocation.r_addend);
      require(target >= symbol.st_value &&
              target - symbol.st_value < symbol.st_size);
      result.push_back({relocation.r_offset, target});
    }
  }
  if (result.empty()) {
    require(!dt_rela && !dt_relasz && !dt_relaent);
    return result;
  }
  require(relocation_sections == 1 && dt_rela && dt_relasz && dt_relaent &&
          *dt_rela == relocation_section_address &&
          *dt_relasz == relocation_section_size &&
          *dt_relaent == sizeof(Elf64_Rela));
  return result;
}

KernelImage load_hsaco(Bytes file, std::string_view target,
                       std::string_view kernel) {
  auto arch = abi::arch_traits(target);
  require(arch.has_value());
  auto h = read<Elf64_Ehdr>(file, 0);
  require(std::memcmp(h.e_ident, "\177ELF\002\001\001\100\003", 9) == 0 &&
          h.e_machine == EM_AMDGPU && h.e_type == ET_DYN &&
          h.e_version == EV_CURRENT &&
          h.e_flags == (target == "gfx1151" ? 0x4au : 0x4eu));
  require(h.e_phentsize == sizeof(Elf64_Phdr) &&
          h.e_shentsize == sizeof(Elf64_Shdr));
  auto image_relocations = validate_hsaco_relocations(file);
  auto ph = slice(file, h.e_phoff, h.e_phnum * sizeof(Elf64_Phdr));
  auto sh = slice(file, h.e_shoff, h.e_shnum * sizeof(Elf64_Shdr));
  auto section = [&](size_t i) {
    return read<Elf64_Shdr>(sh, i * sizeof(Elf64_Shdr));
  };
  std::vector<Elf64_Phdr> segments;
  uint64_t extent = 0;
  std::optional<Elf64_Phdr> dynamic_segment, note_segment;
  for (size_t i = 0; i < h.e_phnum; ++i) {
    auto p = read<Elf64_Phdr>(ph, i * sizeof(Elf64_Phdr));
    slice(file, p.p_offset, p.p_filesz);
    require(p.p_type != PT_INTERP && p.p_type != PT_TLS);
    if (p.p_type == PT_DYNAMIC) {
      require(!dynamic_segment);
      dynamic_segment = p;
    }
    if (p.p_type == PT_NOTE) {
      require(!note_segment);
      note_segment = p;
    }
    if (p.p_type == PT_LOAD) {
      require(p.p_filesz <= p.p_memsz && p.p_vaddr >= extent &&
              p.p_vaddr <= 1u << 26 && p.p_memsz <= (1u << 26) - p.p_vaddr);
      extent = p.p_vaddr + p.p_memsz;
      segments.push_back(p);
    }
  }
  llvm::msgpack::Document metadata;
  bool found = false, checked_dynamic = false;
  std::map<std::string_view, Elf64_Sym> descriptors;
  for (unsigned i = 0; i < h.e_shnum; ++i) {
    auto s = section(i);
    if (s.sh_type == SHT_NOBITS)
      continue;
    auto data = slice(file, s.sh_offset, s.sh_size);
    if (s.sh_type == SHT_DYNAMIC) {
      require(dynamic_segment && !checked_dynamic &&
              s.sh_offset == dynamic_segment->p_offset &&
              s.sh_size == dynamic_segment->p_filesz);
      checked_dynamic = true;
      require(s.sh_entsize == sizeof(Elf64_Dyn) &&
              data.size() % sizeof(Elf64_Dyn) == 0);
      for (size_t off = 0; off < data.size(); off += sizeof(Elf64_Dyn)) {
        auto tag = read<Elf64_Dyn>(data, off).d_tag;
        require(tag == DT_NULL || tag == DT_SYMTAB || tag == DT_SYMENT ||
                tag == DT_STRTAB || tag == DT_STRSZ || tag == DT_HASH ||
                tag == DT_GNU_HASH || tag == DT_RELA || tag == DT_RELASZ ||
                tag == DT_RELAENT);
      }
    }
    if (s.sh_type == SHT_NOTE) {
      require(note_segment && s.sh_offset == note_segment->p_offset &&
              s.sh_size == note_segment->p_filesz);
      for (size_t off = 0; off < data.size();) {
        auto n = read<Elf64_Nhdr>(data, off);
        off += sizeof n;
        auto name = slice(data, off, n.n_namesz);
        off += (uint64_t(n.n_namesz) + 3) & ~uint64_t(3);
        auto desc = slice(data, off, n.n_descsz);
        off += (uint64_t(n.n_descsz) + 3) & ~uint64_t(3);
        require(off <= data.size());
        if (n.n_type == 32 && name.size() == 7 &&
            std::memcmp(name.data(), "AMDGPU", 7) == 0) {
          require(!found && metadata.readFromBlob(
                                {reinterpret_cast<const char *>(desc.data()),
                                 desc.size()},
                                false));
          found = true;
        }
      }
    }
    if (s.sh_type == SHT_DYNSYM || s.sh_type == SHT_SYMTAB) {
      require(s.sh_entsize == sizeof(Elf64_Sym) &&
              data.size() % sizeof(Elf64_Sym) == 0);
      auto str = section(s.sh_link);
      require(str.sh_type == SHT_STRTAB);
      auto strings = slice(file, str.sh_offset, str.sh_size);
      for (size_t off = 0; off < data.size(); off += sizeof(Elf64_Sym)) {
        auto sym = read<Elf64_Sym>(data, off);
        if (!sym.st_name)
          continue;
        require(sym.st_shndx != SHN_UNDEF && sym.st_name < strings.size());
        const char *start =
            reinterpret_cast<const char *>(strings.data() + sym.st_name);
        auto end = static_cast<const char *>(
            std::memchr(start, 0, strings.size() - sym.st_name));
        require(end != nullptr);
        if (s.sh_type == SHT_DYNSYM && ELF64_ST_TYPE(sym.st_info) == STT_OBJECT)
          require(
              descriptors.emplace(std::string_view(start, end), sym).second);
      }
    }
  }
  require(found && checked_dynamic);
  auto root = metadata.getRoot();
  auto version = array(field(root, "amdhsa.version"));
  require(version.size() == 2 && number(version[0]) == 1 &&
          number(version[1]) == 2 &&
          abi::allowed_metadata_target(target,
                                       string(field(root, "amdhsa.target"))));
  std::optional<llvm::msgpack::DocNode> selected;
  for (auto k : array(field(root, "amdhsa.kernels")))
    if (string(field(k, ".name")) == kernel) {
      require(!selected);
      selected = k;
    }
  require(selected.has_value());
  auto k = *selected;
  auto num = [&](const char *key) { return number(field(k, key)); };
  uint32_t block = num(".kernarg_segment_size"),
           align = num(".kernarg_segment_align"),
           lds = num(".group_segment_fixed_size");
  bool dynamic = false;
  if (auto it = k.getMap().find(".uses_dynamic_stack");
      it != k.getMap().end()) {
    require(it->second.getKind() == Type::Boolean);
    dynamic = it->second.getBool();
  }
  uint32_t last = 0;
  bool packed_buffer_args = true;
  if (auto it = k.getMap().find(".args"); it != k.getMap().end())
    for (auto a : array(it->second)) {
      auto offset = number(field(a, ".offset")),
           size = number(field(a, ".size"));
      auto kind = string(field(a, ".value_kind"));
      require(abi::allowed_kernarg_kind(kind) && offset >= last && size > 0 &&
              offset <= block && size <= block - offset);
      if (kind == "global_buffer")
        require(offset % 8 == 0 && size == 8 && align >= 8 &&
                string(field(a, ".address_space")) == "global");
      packed_buffer_args &= kind == "global_buffer" && offset == last;
      last = offset + size;
    }
  require(abi::allowed(
      *arch,
      {num(".wavefront_size"), align, lds, num(".private_segment_fixed_size"),
       dynamic, bool(num(".vgpr_spill_count") || num(".sgpr_spill_count")),
       true, last != 0 || block == 0}));
  auto sym = descriptors.at(string(field(k, ".symbol")));
  require(sym.st_size == 64 && sym.st_value % 64 == 0 &&
          sym.st_shndx < h.e_shnum);
  auto ro = section(sym.st_shndx);
  require(ro.sh_type == SHT_PROGBITS && sym.st_value >= ro.sh_addr);
  auto kd = read<llvm::amdhsa::kernel_descriptor_t>(
      slice(file, ro.sh_offset, ro.sh_size), sym.st_value - ro.sh_addr);
  require(kd.group_segment_fixed_size == lds &&
          !kd.private_segment_fixed_size && kd.kernarg_size == block &&
          (kd.kernel_code_properties & (1u << 10)) &&
          !(kd.compute_pgm_rsrc2 & 1));
  uint64_t entry = sym.st_value + kd.kernel_code_entry_byte_offset;
  bool descriptor_loaded = false, executable = false;
  KernelImage result{{},
                     sym.st_value,
                     entry,
                     target == "gfx1151" ? 110501u : 120001u,
                     kd.kernarg_size,
                     align,
                     num(".max_flat_workgroup_size"),
                     kd.group_segment_fixed_size,
                     kd.compute_pgm_rsrc1,
                     kd.compute_pgm_rsrc2,
                     kd.compute_pgm_rsrc3,
                     kd.kernel_code_properties,
                     packed_buffer_args && last == block,
                     std::move(image_relocations)};
  result.image.resize(extent);
  for (auto p : segments) {
    std::memcpy(result.image.data() + p.p_vaddr, file.data() + p.p_offset,
                p.p_filesz);
    if (sym.st_value >= p.p_vaddr && sym.st_value - p.p_vaddr <= p.p_filesz &&
        64 <= p.p_filesz - (sym.st_value - p.p_vaddr))
      descriptor_loaded = p.p_offset + sym.st_value - p.p_vaddr ==
                          ro.sh_offset + sym.st_value - ro.sh_addr;
    if (entry % 256 == 0 && entry >= p.p_vaddr &&
        entry - p.p_vaddr < p.p_filesz && (p.p_flags & PF_X))
      executable = true;
  }
  require(descriptor_loaded && executable);
  return result;
}
} // namespace uka::amd
