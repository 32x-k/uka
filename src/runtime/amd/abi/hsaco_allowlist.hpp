#pragma once

#include "arch_traits.hpp"

#include <bit>

namespace uka::amd::abi {

inline constexpr unsigned cov5_elf_abi_version = 3;

// Newer LLVM spells the metadata triple with the exact AMDGPU subarch.
constexpr bool allowed_metadata_target(std::string_view gfx, std::string_view target) {
    if (gfx == "gfx1151")
        return target == "amdgcn-amd-amdhsa-unknown-gfx1151" ||
               target == "amdgpu11.51-amd-amdhsa-unknown-gfx1151";
    if (gfx == "gfx1201")
        return target == "amdgcn-amd-amdhsa-unknown-gfx1201" ||
               target == "amdgpu12.01-amd-amdhsa-unknown-gfx1201";
    return false;
}

constexpr bool supported_hidden_kernarg_kind(std::string_view kind) {
    return kind == "hidden_block_count_x" || kind == "hidden_block_count_y" ||
           kind == "hidden_block_count_z" || kind == "hidden_group_size_x" ||
           kind == "hidden_group_size_y" || kind == "hidden_group_size_z" ||
           kind == "hidden_remainder_x" || kind == "hidden_remainder_y" ||
           kind == "hidden_remainder_z" || kind == "hidden_global_offset_x" ||
           kind == "hidden_global_offset_y" || kind == "hidden_global_offset_z" ||
           kind == "hidden_grid_dims" || kind == "hidden_dynamic_lds_size";
}

constexpr bool allowed_kernarg_kind(std::string_view kind) {
    return kind == "by_value" || kind == "global_buffer" ||
           supported_hidden_kernarg_kind(kind);
}

// The loader must prove these predicates from validated ELF and metadata.
struct HsacoObjectFeatures {
    unsigned elf_abi_version;
    bool amdgpu_hsa_elf64_le_dyn;
    bool exact_target;
    bool metadata_v1_2;
    bool has_relocations;
    bool has_external_dependencies;
    bool has_unsupported_dynamic_tags;
};

constexpr bool allowed(HsacoObjectFeatures object) {
    return object.elf_abi_version == cov5_elf_abi_version &&
           object.amdgpu_hsa_elf64_le_dyn && object.exact_target &&
           object.metadata_v1_2 && !object.has_relocations &&
           !object.has_external_dependencies && !object.has_unsupported_dynamic_tags;
}

struct HsacoKernelFeatures {
    unsigned wavefront_size;
    unsigned kernarg_alignment;
    unsigned fixed_lds_bytes;
    unsigned fixed_private_bytes;
    bool has_dynamic_stack;
    bool has_vgpr_spills;
    bool valid_descriptor;
    bool supported_kernargs;
};

// Scratch memory is the disqualifier, not the spill counters. The runtime does
// not allocate a private segment or a dynamic stack, so a kernel that needs
// either cannot run; those two predicates already reject it. SGPR spills land
// in VGPR space and need no scratch, so a nonzero .sgpr_spill_count on its own
// (with zero private segment, as measured on the EXL3 matvec family) is
// harmless. VGPR spills are still rejected: they do need scratch, so a nonzero
// count with zero private segment would mean the metadata and the code
// disagree, which is not a state to dispatch from.
constexpr bool allowed(ArchTraits arch, HsacoKernelFeatures kernel) {
    return kernel.wavefront_size == arch.wavefront_size &&
           std::has_single_bit(kernel.kernarg_alignment) &&
           kernel.fixed_lds_bytes <= arch.max_fixed_lds_bytes &&
           kernel.fixed_private_bytes == 0 && !kernel.has_dynamic_stack &&
           !kernel.has_vgpr_spills && kernel.valid_descriptor &&
           kernel.supported_kernargs;
}

} // namespace uka::amd::abi
