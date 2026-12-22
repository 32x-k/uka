#include "hsaco_audit.hpp"

#include "abi/hsaco_allowlist.hpp"
#include "hsaco.hpp"

#include <algorithm>
#include <cstring>
#include <elf.h>
#include <llvm/BinaryFormat/MsgPackDocument.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/Support/AMDHSAKernelDescriptor.h>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

namespace uka::amd {
namespace {

using Bytes = std::span<const std::byte>;

void require(bool condition, const char *message = "malformed HSACO") {
  if (!condition)
    throw std::invalid_argument(message);
}

Bytes slice(Bytes bytes, uint64_t offset, uint64_t size) {
  require(offset <= bytes.size() && size <= bytes.size() - offset);
  return bytes.subspan(offset, size);
}

template <class T> T read(Bytes bytes, uint64_t offset) {
  T value{};
  auto src = slice(bytes, offset, sizeof(T));
  std::memcpy(&value, src.data(), sizeof(T));
  return value;
}

using namespace llvm::msgpack;

const DocNode *field(DocNode node, llvm::StringRef name) {
  if (node.getKind() != Type::Map)
    return nullptr;
  auto &map = node.getMap();
  auto it = map.find(name);
  return it == map.end() ? nullptr : &it->second;
}

uint32_t number(DocNode node, uint32_t fallback = 0) {
  if (node.getKind() != Type::UInt || node.getUInt() > UINT32_MAX)
    return fallback;
  return static_cast<uint32_t>(node.getUInt());
}

uint32_t number_field(DocNode node, llvm::StringRef name,
                      uint32_t fallback = 0) {
  const auto *child = field(node, name);
  return child ? number(*child, fallback) : fallback;
}

std::string string(DocNode node) {
  if (node.getKind() != Type::String)
    return {};
  return std::string(node.getString());
}

std::string string_field(DocNode node, llvm::StringRef name) {
  const auto *child = field(node, name);
  return child ? string(*child) : std::string{};
}

bool boolean_field(DocNode node, llvm::StringRef name, bool fallback = false) {
  const auto *child = field(node, name);
  if (!child || child->getKind() != Type::Boolean)
    return fallback;
  return child->getBool();
}

struct Symbol {
  std::string name;
  uint64_t value = 0;
  uint64_t size = 0;
  uint32_t section = 0;
  uint8_t type = 0;
  uint8_t binding = 0;
  bool dynamic_table = false;
};

struct Section {
  Elf64_Shdr header{};
  std::string name;
};

std::string c_string(Bytes bytes, uint64_t offset) {
  require(offset < bytes.size());
  const char *start = reinterpret_cast<const char *>(bytes.data() + offset);
  const auto *end = static_cast<const char *>(
      std::memchr(start, 0, bytes.size() - offset));
  require(end != nullptr);
  return std::string(start, end);
}

std::string json_escape(std::string_view value) {
  std::string out;
  out.reserve(value.size() + 8);
  for (char c : value) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\b': out += "\\b"; break;
    case '\f': out += "\\f"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        constexpr char hex[] = "0123456789abcdef";
        out += "\\u00";
        out += hex[(c >> 4) & 0xf];
        out += hex[c & 0xf];
      } else {
        out += c;
      }
    }
  }
  return out;
}

void json_string(std::ostringstream &out, std::string_view value) {
  out << '"' << json_escape(value) << '"';
}

template <class T>
void json_array(std::ostringstream &out, const std::vector<T> &values,
                void (*write)(std::ostringstream &, const T &)) {
  out << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i)
      out << ',';
    write(out, values[i]);
  }
  out << ']';
}

void write_string(std::ostringstream &out, const std::string &value) {
  json_string(out, value);
}

void write_argument(std::ostringstream &out, const KernelArgumentAudit &arg) {
  out << "{\"offset\":" << arg.offset << ",\"size\":" << arg.size
      << ",\"kind\":";
  json_string(out, arg.kind);
  if (!arg.address_space.empty()) {
    out << ",\"address_space\":";
    json_string(out, arg.address_space);
  }
  if (!arg.access.empty()) {
    out << ",\"access\":";
    json_string(out, arg.access);
  }
  out << ",\"hidden\":" << (arg.hidden ? "true" : "false")
      << ",\"supported_kind\":" << (arg.supported_kind ? "true" : "false")
      << '}';
}

std::string relocation_type_name(uint32_t type) {
  switch (type) {
  case 0: return "R_AMDGPU_NONE";
  case 1: return "R_AMDGPU_ABS32_LO";
  case 2: return "R_AMDGPU_ABS32_HI";
  case 3: return "R_AMDGPU_ABS64";
  case 4: return "R_AMDGPU_REL32";
  case 5: return "R_AMDGPU_REL64";
  case 6: return "R_AMDGPU_ABS32";
  case 7: return "R_AMDGPU_GOTPCREL";
  case 8: return "R_AMDGPU_GOTPCREL32_LO";
  case 9: return "R_AMDGPU_GOTPCREL32_HI";
  case 10: return "R_AMDGPU_REL32_LO";
  case 11: return "R_AMDGPU_REL32_HI";
  case 13: return "R_AMDGPU_RELATIVE64";
  case 14: return "R_AMDGPU_REL16";
  default: return "R_AMDGPU_" + std::to_string(type);
  }
}

std::string dynamic_tag_name(int64_t tag) {
  switch (tag) {
  case DT_NEEDED: return "DT_NEEDED";
  case DT_SYMTAB: return "DT_SYMTAB";
  case DT_SYMENT: return "DT_SYMENT";
  case DT_STRTAB: return "DT_STRTAB";
  case DT_STRSZ: return "DT_STRSZ";
  case DT_HASH: return "DT_HASH";
  case DT_GNU_HASH: return "DT_GNU_HASH";
  case DT_RELA: return "DT_RELA";
  case DT_RELASZ: return "DT_RELASZ";
  case DT_RELAENT: return "DT_RELAENT";
  case DT_REL: return "DT_REL";
  case DT_RELSZ: return "DT_RELSZ";
  case DT_RELENT: return "DT_RELENT";
  case DT_RELR: return "DT_RELR";
  case DT_RELRSZ: return "DT_RELRSZ";
  case DT_RELRENT: return "DT_RELRENT";
  default: return "DT_" + std::to_string(tag);
  }
}

void write_relocation(std::ostringstream &out, const RelocationAudit &relocation) {
  out << "{\"section\":";
  json_string(out, relocation.section);
  out << ",\"target_section\":";
  json_string(out, relocation.target_section);
  out << ",\"type\":" << relocation.type << ",\"type_name\":";
  json_string(out, relocation.type_name);
  out << ",\"count\":" << relocation.count
      << ",\"supported\":" << (relocation.supported ? "true" : "false") << '}';
}

void write_kernel(std::ostringstream &out, const KernelAudit &kernel) {
  out << "{\"name\":";
  json_string(out, kernel.name);
  out << ",\"demangled_name\":";
  json_string(out, kernel.demangled_name);
  out << ",\"symbol\":";
  json_string(out, kernel.symbol);
  out << ",\"symbol_lookup\":{\"function_found\":"
      << (kernel.function_symbol_found ? "true" : "false")
      << ",\"descriptor_found\":"
      << (kernel.descriptor_symbol_found ? "true" : "false")
      << ",\"function_value\":" << kernel.function_symbol_value
      << ",\"descriptor_value\":" << kernel.descriptor_symbol_value
      << ",\"descriptor_size\":" << kernel.descriptor_symbol_size << '}';
  out << ",\"kernarg\":{\"size\":" << kernel.kernarg_size
      << ",\"alignment\":" << kernel.kernarg_alignment
      << ",\"explicit_end\":" << kernel.kernarg_explicit_end
      << ",\"hidden_end\":" << kernel.kernarg_hidden_end
      << ",\"metadata_end\":" << kernel.kernarg_metadata_end
      << ",\"trailing_bytes\":" << kernel.kernarg_trailing_bytes
      << ",\"explicit_argument_count\":" << kernel.explicit_argument_count
      << ",\"hidden_argument_count\":" << kernel.hidden_argument_count
      << ",\"unsupported_argument_count\":" << kernel.unsupported_argument_count
      << '}';
  out << ",\"resources\":{\"lds_bytes\":" << kernel.group_segment_fixed_size
      << ",\"scratch_bytes\":" << kernel.private_segment_fixed_size
      << ",\"uses_dynamic_stack\":"
      << (kernel.uses_dynamic_stack ? "true" : "false")
      << ",\"max_flat_workgroup_size\":" << kernel.max_flat_workgroup_size
      << ",\"wavefront_size\":" << kernel.wavefront_size
      << ",\"sgpr_count\":" << kernel.sgpr_count
      << ",\"sgpr_spill_count\":" << kernel.sgpr_spill_count
      << ",\"vgpr_count\":" << kernel.vgpr_count
      << ",\"vgpr_spill_count\":" << kernel.vgpr_spill_count << '}';
  out << ",\"loader_accepted\":" << (kernel.loader_accepted ? "true" : "false")
      << ",\"loader_error\":";
  json_string(out, kernel.loader_error);
  out << ",\"readiness\":";
  json_string(out, kernel.readiness);
  out << ",\"arguments\":";
  json_array(out, kernel.arguments, write_argument);
  out << ",\"hidden_argument_kinds\":";
  json_array(out, kernel.hidden_argument_kinds, write_string);
  out << ",\"unsupported_argument_kinds\":";
  json_array(out, kernel.unsupported_argument_kinds, write_string);
  out << ",\"issues\":";
  json_array(out, kernel.issues, write_string);
  out << '}';
}

void write_hsaco(std::ostringstream &out, const HsacoAudit &audit) {
  out << "{\"path\":";
  json_string(out, audit.path);
  out << ",\"source\":";
  json_string(out, audit.source);
  out << ",\"target\":";
  json_string(out, audit.target);
  out << ",\"metadata_target\":";
  json_string(out, audit.metadata_target);
  out << ",\"valid_elf\":" << (audit.valid_elf ? "true" : "false")
      << ",\"valid_metadata\":" << (audit.valid_metadata ? "true" : "false")
      << ",\"exact_target\":" << (audit.exact_target ? "true" : "false")
      << ",\"elf_flags\":" << audit.elf_flags
      << ",\"relocation_count\":" << audit.relocation_count
      << ",\"unsupported_relocation_count\":"
      << audit.unsupported_relocation_count
      << ",\"external_dependency_count\":" << audit.external_dependency_count
      << ",\"unsupported_dynamic_tags\":";
  json_array(out, audit.unsupported_dynamic_tags, write_string);
  out << ",\"relocations\":";
  json_array(out, audit.relocations, write_relocation);
  out << ",\"issues\":";
  json_array(out, audit.issues, write_string);
  out << ",\"kernels\":";
  json_array(out, audit.kernels, write_kernel);
  out << '}';
}

void classify_kernel(KernelAudit &kernel, const HsacoAudit &audit) {
  if (kernel.hidden_argument_count)
    kernel.issues.push_back("hidden ABI arguments are not implemented by the native runtime");
  if (kernel.private_segment_fixed_size)
    kernel.issues.push_back("fixed scratch/private segment is nonzero");
  if (kernel.uses_dynamic_stack)
    kernel.issues.push_back("dynamic private stack is unsupported");
  // SGPR spills are satisfied from VGPR space and need no scratch, so only a
  // VGPR spill count can disagree with a zero private segment.
  if (kernel.vgpr_spill_count)
    kernel.issues.push_back("VGPR register spills are outside the native allowlist");
  if (kernel.unsupported_argument_count)
    kernel.issues.push_back("unsupported kernarg value kind");
  if (kernel.group_segment_fixed_size > 65536)
    kernel.issues.push_back("fixed LDS exceeds the architecture allowance");
  if (!kernel.function_symbol_found)
    kernel.issues.push_back("kernel function symbol is missing");
  if (!kernel.descriptor_symbol_found)
    kernel.issues.push_back("kernel descriptor symbol is missing");
  if (audit.unsupported_relocation_count)
    kernel.issues.push_back("HSACO contains unsupported relocation sections");
  if (audit.external_dependency_count)
    kernel.issues.push_back("HSACO has external dynamic dependencies");
  if (!audit.unsupported_dynamic_tags.empty())
    kernel.issues.push_back("HSACO has unsupported dynamic tags");

  if (kernel.loader_accepted) {
    kernel.readiness = "ready";
    return;
  }
  const bool abi_blocker = kernel.hidden_argument_count ||
                           kernel.private_segment_fixed_size ||
                           kernel.uses_dynamic_stack ||
                           kernel.unsupported_argument_count ||
                           audit.unsupported_relocation_count ||
                           audit.external_dependency_count ||
                           !audit.unsupported_dynamic_tags.empty();
  kernel.readiness = abi_blocker ? "blocked-abi" : "blocked-loader-policy";
}

} // namespace

HsacoAudit audit_hsaco(Bytes file, std::string_view target, bool test_loader) {
  HsacoAudit audit;
  audit.target = target;
  try {
    auto arch = abi::arch_traits(target);
    require(arch.has_value(), "unsupported target");
    require(file.size() >= sizeof(Elf64_Ehdr), "truncated ELF header");
    auto h = read<Elf64_Ehdr>(file, 0);
    require(std::memcmp(h.e_ident, "\177ELF\002\001\001\100", 8) == 0 &&
                (h.e_ident[EI_ABIVERSION] == 3 || h.e_ident[EI_ABIVERSION] == 4),
            "not a little-endian ELF64 object using the AMDGPU HSA ABI");
    require(h.e_machine == EM_AMDGPU && h.e_type == ET_DYN &&
                h.e_version == EV_CURRENT,
            "not an AMDGPU ET_DYN code object");
    audit.valid_elf = true;
    audit.elf_flags = h.e_flags;
    audit.exact_target = h.e_flags == (target == "gfx1151" ? 0x4au : 0x4eu);
    if (!audit.exact_target)
      audit.issues.push_back("ELF machine flags do not match the requested target");
    require(h.e_phentsize == sizeof(Elf64_Phdr) &&
                h.e_shentsize == sizeof(Elf64_Shdr),
            "unexpected ELF program/section header sizes");

    const auto program_headers = slice(file, h.e_phoff, h.e_phnum * sizeof(Elf64_Phdr));
    std::vector<Elf64_Phdr> segments;
    std::optional<Elf64_Phdr> dynamic_segment, note_segment;
    for (size_t i = 0; i < h.e_phnum; ++i) {
      auto p = read<Elf64_Phdr>(program_headers, i * sizeof(Elf64_Phdr));
      slice(file, p.p_offset, p.p_filesz);
      if (p.p_type == PT_DYNAMIC)
        dynamic_segment = p;
      if (p.p_type == PT_NOTE)
        note_segment = p;
      if (p.p_type == PT_LOAD)
        segments.push_back(p);
    }
    if (segments.empty())
      audit.issues.push_back("no PT_LOAD segments");

    const auto section_headers = slice(file, h.e_shoff, h.e_shnum * sizeof(Elf64_Shdr));
    std::vector<Section> sections(h.e_shnum);
    for (size_t i = 0; i < h.e_shnum; ++i)
      sections[i].header = read<Elf64_Shdr>(section_headers, i * sizeof(Elf64_Shdr));
    if (h.e_shstrndx < sections.size() &&
        sections[h.e_shstrndx].header.sh_type == SHT_STRTAB) {
      const auto strings = slice(file, sections[h.e_shstrndx].header.sh_offset,
                                 sections[h.e_shstrndx].header.sh_size);
      for (auto &section : sections) {
        if (section.header.sh_name < strings.size())
          section.name = c_string(strings, section.header.sh_name);
      }
    }

    std::map<uint32_t, uint64_t> dynamic_tags;
    for (const auto &section : sections) {
      const auto &s = section.header;
      if ((s.sh_type == SHT_RELA || s.sh_type == SHT_REL) && s.sh_size) {
        const bool rela = s.sh_type == SHT_RELA;
        const size_t entry_size = rela ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel);
        require(s.sh_entsize == entry_size && s.sh_size % entry_size == 0,
                "malformed relocation section");
        const auto data = slice(file, s.sh_offset, s.sh_size);
        std::map<uint32_t, uint64_t> by_type;
        for (size_t off = 0; off < data.size(); off += entry_size) {
          uint64_t info = 0;
          if (rela)
            info = read<Elf64_Rela>(data, off).r_info;
          else
            info = read<Elf64_Rel>(data, off).r_info;
          ++by_type[ELF64_R_TYPE(info)];
        }
        for (auto [type, count] : by_type) {
          RelocationAudit relocation;
          relocation.section = section.name;
          if (s.sh_info < sections.size())
            relocation.target_section = sections[s.sh_info].name;
          relocation.type = type;
          relocation.type_name = relocation_type_name(type);
          relocation.count = count;
          relocation.supported = false;
          audit.relocations.push_back(std::move(relocation));
          audit.relocation_count += static_cast<uint32_t>(count);
          audit.unsupported_relocation_count += static_cast<uint32_t>(count);
        }
      }
      if (s.sh_type != SHT_DYNAMIC)
        continue;
      require(s.sh_entsize == sizeof(Elf64_Dyn) &&
                  s.sh_size % sizeof(Elf64_Dyn) == 0,
              "malformed dynamic section");
      const auto data = slice(file, s.sh_offset, s.sh_size);
      for (size_t off = 0; off < data.size(); off += sizeof(Elf64_Dyn)) {
        const auto dyn = read<Elf64_Dyn>(data, off);
        if (dyn.d_tag == DT_NULL)
          continue;
        ++dynamic_tags[static_cast<uint32_t>(dyn.d_tag)];
        if (dyn.d_tag == DT_NEEDED)
          ++audit.external_dependency_count;
        if (dyn.d_tag != DT_SYMTAB && dyn.d_tag != DT_SYMENT &&
            dyn.d_tag != DT_STRTAB && dyn.d_tag != DT_STRSZ &&
            dyn.d_tag != DT_HASH && dyn.d_tag != DT_GNU_HASH) {
          audit.unsupported_dynamic_tags.push_back(dynamic_tag_name(dyn.d_tag));
        }
      }
    }

    bool relocations_supported = false;
    try {
      validate_hsaco_relocations(file);
      relocations_supported = true;
    } catch (const std::exception &) {
    }
    if (relocations_supported) {
      audit.unsupported_relocation_count = 0;
      for (auto &relocation : audit.relocations)
        relocation.supported = true;
      const auto relocation_tag = [](const std::string &tag) {
        return tag == "DT_RELA" || tag == "DT_RELASZ" || tag == "DT_RELAENT";
      };
      audit.unsupported_dynamic_tags.erase(
          std::remove_if(audit.unsupported_dynamic_tags.begin(),
                         audit.unsupported_dynamic_tags.end(), relocation_tag),
          audit.unsupported_dynamic_tags.end());
    }

    std::vector<Symbol> symbols;
    for (const auto &section : sections) {
      const auto &s = section.header;
      if (s.sh_type != SHT_DYNSYM && s.sh_type != SHT_SYMTAB)
        continue;
      require(s.sh_entsize == sizeof(Elf64_Sym) &&
                  s.sh_size % sizeof(Elf64_Sym) == 0,
              "malformed symbol table");
      require(s.sh_link < sections.size() &&
                  sections[s.sh_link].header.sh_type == SHT_STRTAB,
              "symbol table has no string table");
      const auto data = slice(file, s.sh_offset, s.sh_size);
      const auto strings = slice(file, sections[s.sh_link].header.sh_offset,
                                 sections[s.sh_link].header.sh_size);
      for (size_t off = 0; off < data.size(); off += sizeof(Elf64_Sym)) {
        const auto raw = read<Elf64_Sym>(data, off);
        if (!raw.st_name || raw.st_name >= strings.size())
          continue;
        Symbol symbol;
        symbol.name = c_string(strings, raw.st_name);
        symbol.value = raw.st_value;
        symbol.size = raw.st_size;
        symbol.section = raw.st_shndx;
        symbol.type = ELF64_ST_TYPE(raw.st_info);
        symbol.binding = ELF64_ST_BIND(raw.st_info);
        symbol.dynamic_table = s.sh_type == SHT_DYNSYM;
        symbols.push_back(std::move(symbol));
      }
    }

    llvm::msgpack::Document metadata;
    bool metadata_found = false;
    for (const auto &section : sections) {
      const auto &s = section.header;
      if (s.sh_type != SHT_NOTE)
        continue;
      if (note_segment && (s.sh_offset != note_segment->p_offset ||
                           s.sh_size != note_segment->p_filesz))
        audit.issues.push_back("note section does not match the note segment");
      const auto data = slice(file, s.sh_offset, s.sh_size);
      for (size_t off = 0; off < data.size();) {
        auto n = read<Elf64_Nhdr>(data, off);
        off += sizeof n;
        auto name_bytes = slice(data, off, n.n_namesz);
        off += (uint64_t(n.n_namesz) + 3) & ~uint64_t(3);
        auto desc = slice(data, off, n.n_descsz);
        off += (uint64_t(n.n_descsz) + 3) & ~uint64_t(3);
        if (n.n_type != 32 || n.n_namesz != 7 ||
            std::memcmp(name_bytes.data(), "AMDGPU", 7) != 0)
          continue;
        require(!metadata_found, "duplicate AMDGPU metadata notes");
        require(metadata.readFromBlob(
                    {reinterpret_cast<const char *>(desc.data()), desc.size()},
                    false),
                "failed to parse AMDGPU msgpack metadata");
        metadata_found = true;
      }
    }
    require(metadata_found, "missing AMDGPU metadata note");
    audit.valid_metadata = true;

    auto root = metadata.getRoot();
    audit.metadata_target = string_field(root, "amdhsa.target");
    if (!abi::allowed_metadata_target(target, audit.metadata_target)) {
      audit.issues.push_back("metadata target does not match the requested target");
      audit.exact_target = false;
    }
    if (const auto *version_node = field(root, "amdhsa.version")) {
      auto version = *version_node;
      if (version.getKind() != Type::Array || version.getArray().size() != 2 ||
          number(version.getArray()[0]) != 1 ||
          number(version.getArray()[1]) != 2)
        audit.issues.push_back("unsupported amdhsa metadata version");
    } else {
      audit.issues.push_back("missing amdhsa metadata version");
    }

    const auto *kernels_ptr = field(root, "amdhsa.kernels");
    require(kernels_ptr && kernels_ptr->getKind() == Type::Array,
            "missing amdhsa.kernels array");
    auto kernels_node = *kernels_ptr;
    for (auto node : kernels_node.getArray()) {
      KernelAudit kernel;
      kernel.name = string_field(node, ".name");
      kernel.demangled_name = llvm::demangle(kernel.name);
      kernel.symbol = string_field(node, ".symbol");
      kernel.kernarg_size = number_field(node, ".kernarg_segment_size");
      kernel.kernarg_alignment = number_field(node, ".kernarg_segment_align");
      kernel.max_flat_workgroup_size = number_field(node, ".max_flat_workgroup_size");
      kernel.group_segment_fixed_size = number_field(node, ".group_segment_fixed_size");
      kernel.private_segment_fixed_size = number_field(node, ".private_segment_fixed_size");
      kernel.uses_dynamic_stack = boolean_field(node, ".uses_dynamic_stack");
      kernel.wavefront_size = number_field(node, ".wavefront_size");
      kernel.sgpr_count = number_field(node, ".sgpr_count");
      kernel.sgpr_spill_count = number_field(node, ".sgpr_spill_count");
      kernel.vgpr_count = number_field(node, ".vgpr_count");
      kernel.vgpr_spill_count = number_field(node, ".vgpr_spill_count");

      if (const auto *args_ptr = field(node, ".args")) {
        auto args_node = *args_ptr;
        if (args_node.getKind() == Type::Array) {
          uint32_t previous_end = 0;
          bool ordered = true;
          for (auto arg_node : args_node.getArray()) {
            KernelArgumentAudit arg;
            arg.offset = number_field(arg_node, ".offset");
            arg.size = number_field(arg_node, ".size");
            arg.kind = string_field(arg_node, ".value_kind");
            arg.address_space = string_field(arg_node, ".address_space");
            arg.access = string_field(arg_node, ".actual_access");
            arg.hidden = arg.kind.starts_with("hidden");
            arg.supported_kind = abi::allowed_kernarg_kind(arg.kind);
            if (arg.hidden) {
              ++kernel.hidden_argument_count;
              kernel.hidden_argument_kinds.push_back(arg.kind);
            } else {
              ++kernel.explicit_argument_count;
            }
            if (!arg.supported_kind) {
              ++kernel.unsupported_argument_count;
              kernel.unsupported_argument_kinds.push_back(arg.kind);
            }
            if (!arg.size || arg.offset > kernel.kernarg_size ||
                arg.size > kernel.kernarg_size - arg.offset) {
              kernel.issues.push_back("kernarg entry escapes the kernarg segment");
            }
            if (arg.offset < previous_end)
              ordered = false;
            previous_end = std::max(previous_end, arg.offset + arg.size);
            if (arg.hidden)
              kernel.kernarg_hidden_end =
                  std::max(kernel.kernarg_hidden_end, arg.offset + arg.size);
            else
              kernel.kernarg_explicit_end = std::max(
                  kernel.kernarg_explicit_end, arg.offset + arg.size);
            kernel.kernarg_metadata_end = std::max(
                kernel.kernarg_metadata_end, arg.offset + arg.size);
            kernel.arguments.push_back(std::move(arg));
          }
          if (!ordered)
            kernel.issues.push_back("kernarg entries overlap or are not ordered by offset");
        } else {
          kernel.issues.push_back("amdhsa kernel .args is not an array");
        }
      }
      kernel.kernarg_trailing_bytes =
          kernel.kernarg_size >= kernel.kernarg_metadata_end
              ? kernel.kernarg_size - kernel.kernarg_metadata_end
              : 0;

      for (const auto &symbol : symbols) {
        if (symbol.name == kernel.name && symbol.type == STT_FUNC) {
          kernel.function_symbol_found = true;
          kernel.function_symbol_value = symbol.value;
        }
        if (symbol.name == kernel.symbol && symbol.type == STT_OBJECT) {
          kernel.descriptor_symbol_found = true;
          kernel.descriptor_symbol_value = symbol.value;
          kernel.descriptor_symbol_size = static_cast<uint32_t>(symbol.size);
        }
      }
      if (kernel.descriptor_symbol_found && kernel.descriptor_symbol_size != 64)
        kernel.issues.push_back("kernel descriptor symbol size is not 64 bytes");

      if (test_loader) {
        try {
          auto image = load_hsaco(file, target, kernel.name);
          kernel.loader_accepted = true;
          if (image.kernarg_size != kernel.kernarg_size ||
              image.kernarg_alignment != kernel.kernarg_alignment ||
              image.lds_bytes != kernel.group_segment_fixed_size)
            kernel.issues.push_back("loader metadata projection differs from note metadata");
        } catch (const std::exception &error) {
          kernel.loader_error = error.what();
        }
      }
      classify_kernel(kernel, audit);
      audit.kernels.push_back(std::move(kernel));
    }
  } catch (const std::exception &error) {
    audit.issues.push_back(error.what());
  }
  return audit;
}

std::string hsaco_audit_json(std::span<const HsacoAudit> audits) {
  size_t kernels = 0, ready = 0, blocked_abi = 0, blocked_policy = 0,
         rejected = 0, hidden = 0, scratch = 0, spills = 0,
         artifacts_with_relocations = 0, artifacts_with_dependencies = 0;
  for (const auto &audit : audits) {
    artifacts_with_relocations += audit.relocation_count != 0;
    artifacts_with_dependencies += audit.external_dependency_count != 0;
    for (const auto &kernel : audit.kernels) {
      ++kernels;
      ready += kernel.loader_accepted;
      blocked_abi += kernel.readiness == "blocked-abi";
      blocked_policy += kernel.readiness == "blocked-loader-policy";
      rejected += kernel.readiness == "rejected";
      hidden += kernel.hidden_argument_count != 0;
      scratch += kernel.private_segment_fixed_size != 0;
      spills += kernel.sgpr_spill_count != 0 || kernel.vgpr_spill_count != 0;
    }
  }

  std::ostringstream out;
  out << "{\"schema\":\"uka.native.hsaco-audit.v1\",\"summary\":{"
      << "\"artifact_count\":" << audits.size()
      << ",\"kernel_count\":" << kernels
      << ",\"loader_ready_kernel_count\":" << ready
      << ",\"blocked_abi_kernel_count\":" << blocked_abi
      << ",\"blocked_loader_policy_kernel_count\":" << blocked_policy
      << ",\"rejected_kernel_count\":" << rejected
      << ",\"kernels_with_hidden_args\":" << hidden
      << ",\"kernels_with_scratch\":" << scratch
      << ",\"kernels_with_register_spills\":" << spills
      << ",\"artifacts_with_relocations\":" << artifacts_with_relocations
      << ",\"artifacts_with_external_dependencies\":"
      << artifacts_with_dependencies << "},\"artifacts\":[";
  for (size_t i = 0; i < audits.size(); ++i) {
    if (i)
      out << ',';
    write_hsaco(out, audits[i]);
  }
  out << "]}\n";
  return out.str();
}

} // namespace uka::amd
