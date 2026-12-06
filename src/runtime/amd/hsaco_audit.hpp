#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace uka::amd {

struct KernelArgumentAudit {
  uint32_t offset = 0;
  uint32_t size = 0;
  std::string kind;
  std::string address_space;
  std::string access;
  bool hidden = false;
  bool supported_kind = false;
};

struct KernelAudit {
  std::string name;
  std::string demangled_name;
  std::string symbol;
  bool function_symbol_found = false;
  bool descriptor_symbol_found = false;
  uint64_t function_symbol_value = 0;
  uint64_t descriptor_symbol_value = 0;
  uint32_t descriptor_symbol_size = 0;
  uint32_t kernarg_size = 0;
  uint32_t kernarg_alignment = 0;
  uint32_t kernarg_explicit_end = 0;
  uint32_t kernarg_hidden_end = 0;
  uint32_t kernarg_metadata_end = 0;
  uint32_t kernarg_trailing_bytes = 0;
  uint32_t max_flat_workgroup_size = 0;
  uint32_t group_segment_fixed_size = 0;
  uint32_t private_segment_fixed_size = 0;
  bool uses_dynamic_stack = false;
  uint32_t wavefront_size = 0;
  uint32_t sgpr_count = 0;
  uint32_t sgpr_spill_count = 0;
  uint32_t vgpr_count = 0;
  uint32_t vgpr_spill_count = 0;
  uint32_t explicit_argument_count = 0;
  uint32_t hidden_argument_count = 0;
  uint32_t unsupported_argument_count = 0;
  bool loader_accepted = false;
  std::string loader_error;
  std::string readiness = "rejected";
  std::vector<KernelArgumentAudit> arguments;
  std::vector<std::string> hidden_argument_kinds;
  std::vector<std::string> unsupported_argument_kinds;
  std::vector<std::string> issues;
};

struct RelocationAudit {
  std::string section;
  std::string target_section;
  uint32_t type = 0;
  std::string type_name;
  uint64_t count = 0;
  bool supported = false;
};

struct HsacoAudit {
  std::string path;
  std::string source;
  std::string target;
  std::string metadata_target;
  bool valid_elf = false;
  bool valid_metadata = false;
  bool exact_target = false;
  uint32_t elf_flags = 0;
  uint32_t relocation_count = 0;
  uint32_t unsupported_relocation_count = 0;
  uint32_t external_dependency_count = 0;
  std::vector<std::string> unsupported_dynamic_tags;
  std::vector<RelocationAudit> relocations;
  std::vector<KernelAudit> kernels;
  std::vector<std::string> issues;
};

HsacoAudit audit_hsaco(std::span<const std::byte> file, std::string_view target,
                       bool test_loader = true);
std::string hsaco_audit_json(std::span<const HsacoAudit> audits);

} // namespace uka::amd
