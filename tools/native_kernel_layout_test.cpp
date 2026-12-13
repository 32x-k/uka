#include "hsaco_audit.hpp"
#include "native_backend.hpp"

#include "uka/backend_boundary.hpp"
#include "uka/exl3_matrix.hpp"
#include "uka/mix_wave32.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

using uka::amd::HsacoAudit;
using uka::amd::KernelAudit;
using namespace uka::backend;

struct AlignmentProbe {
    uint64_t first;
    uint8_t small;
    uint32_t last;
};
static_assert(sizeof(AlignmentProbe) == 16 && alignof(AlignmentProbe) == 8);
static_assert(HsaArgumentLayout<uint8_t, uint64_t, uint16_t>::offsets[0] == 0);
static_assert(HsaArgumentLayout<uint8_t, uint64_t, uint16_t>::offsets[1] == 8);
static_assert(HsaArgumentLayout<uint8_t, uint64_t, uint16_t>::offsets[2] == 16);
static_assert(HsaArgumentLayout<uint8_t, uint64_t, uint16_t>::size == 20);
static_assert(HsaArgumentLayout<AlignmentProbe, const void*, int32_t>::offsets[0] == 0);
static_assert(HsaArgumentLayout<AlignmentProbe, const void*, int32_t>::offsets[1] == 16);
static_assert(HsaArgumentLayout<AlignmentProbe, const void*, int32_t>::offsets[2] == 24);
static_assert(HsaArgumentLayout<AlignmentProbe, const void*, int32_t>::size == 28);
static_assert(!std::is_polymorphic_v<
              uka::amd::NativeKernelLauncher<StaticKernelSpec<int32_t>>>);

std::vector<std::byte> read_binary(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot open " + path);
    std::vector<char> bytes(std::istreambuf_iterator<char>(input), {});
    std::vector<std::byte> out(bytes.size());
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

uint32_t read32(const std::byte* ptr) {
    return uint32_t(ptr[0]) | uint32_t(ptr[1]) << 8 | uint32_t(ptr[2]) << 16 |
           uint32_t(ptr[3]) << 24;
}

uint16_t read16(const std::byte* ptr) {
    return uint16_t(uint16_t(ptr[0]) | uint16_t(ptr[1]) << 8);
}

struct HiddenField {
    std::string_view kind;
    uint32_t offset;
    uint32_t size;
};

constexpr std::array hidden_fields{
    HiddenField{"hidden_block_count_x", 0, 4},
    HiddenField{"hidden_block_count_y", 4, 4},
    HiddenField{"hidden_block_count_z", 8, 4},
    HiddenField{"hidden_group_size_x", 12, 2},
    HiddenField{"hidden_group_size_y", 14, 2},
    HiddenField{"hidden_group_size_z", 16, 2},
    HiddenField{"hidden_remainder_x", 18, 2},
    HiddenField{"hidden_remainder_y", 20, 2},
    HiddenField{"hidden_remainder_z", 22, 2},
    HiddenField{"hidden_global_offset_x", 40, 8},
    HiddenField{"hidden_global_offset_y", 48, 8},
    HiddenField{"hidden_global_offset_z", 56, 8},
    HiddenField{"hidden_grid_dims", 64, 2},
    HiddenField{"hidden_printf_buffer", 72, 8},
    HiddenField{"hidden_hostcall_buffer", 80, 8},
    HiddenField{"hidden_multigrid_sync_arg", 88, 8},
    HiddenField{"hidden_heap_v1", 96, 8},
    HiddenField{"hidden_default_queue", 104, 8},
    HiddenField{"hidden_completion_action", 112, 8},
    HiddenField{"hidden_dynamic_lds_size", 120, 4},
    HiddenField{"hidden_private_base", 192, 4},
    HiddenField{"hidden_shared_base", 196, 4},
    HiddenField{"hidden_queue_ptr", 200, 8},
};

const HiddenField* hidden_field(std::string_view kind) {
    for (const auto& field : hidden_fields)
        if (field.kind == kind)
            return &field;
    return nullptr;
}

struct TestState {
    unsigned checks = 0;
    unsigned failures = 0;

    void require(bool condition, std::string_view message) {
        ++checks;
        if (!condition) {
            ++failures;
            std::cerr << "FAIL: " << message << '\n';
        }
    }
};

std::vector<const uka::amd::KernelArgumentAudit*> explicit_arguments(const KernelAudit& kernel) {
    std::vector<const uka::amd::KernelArgumentAudit*> result;
    for (const auto& argument : kernel.arguments)
        if (!argument.hidden)
            result.push_back(&argument);
    return result;
}

void check_generic_kernel(TestState& state, const HsacoAudit& artifact,
                          const KernelAudit& kernel) {
    const std::string label = artifact.target + " " + artifact.source + " " + kernel.name;
    state.require(artifact.valid_elf, label + ": invalid ELF container");
    state.require(artifact.valid_metadata, label + ": invalid metadata");
    state.require(artifact.exact_target, label + ": target mismatch");
    state.require(kernel.kernarg_alignment == 8, label + ": unexpected kernarg alignment");
    state.require(kernel.kernarg_size <= 4096, label + ": kernarg segment exceeds native page storage");
    uint32_t end = 0;
    for (const auto& argument : kernel.arguments) {
        state.require(argument.offset >= end, label + ": overlapping or unordered kernarg entries");
        state.require(argument.size != 0, label + ": zero-sized kernarg entry");
        state.require(argument.offset <= kernel.kernarg_size &&
                          argument.size <= kernel.kernarg_size - argument.offset,
                      label + ": kernarg entry escapes segment");
        if (argument.kind == "global_buffer") {
            state.require(argument.offset % 8 == 0 && argument.size == 8,
                          label + ": malformed global_buffer argument");
        }
        if (argument.hidden) {
            const auto* field = hidden_field(argument.kind);
            state.require(field != nullptr, label + ": unknown hidden argument " + argument.kind);
            if (field) {
                const uint32_t base = (kernel.kernarg_explicit_end + 7u) & ~7u;
                state.require(argument.offset == base + field->offset,
                              label + ": hidden argument offset mismatch for " + argument.kind);
                state.require(argument.size == field->size,
                              label + ": hidden argument size mismatch for " + argument.kind);
            }
        }
        end = argument.offset + argument.size;
    }
    if (kernel.hidden_argument_count) {
        const uint32_t base = (kernel.kernarg_explicit_end + 7u) & ~7u;
        state.require(kernel.kernarg_size == base + hip_implicit_kernarg_v5_bytes,
                      label + ": hidden kernarg block is not the COV5 256-byte block");
    } else {
        state.require(kernel.kernarg_size == ((kernel.kernarg_explicit_end + 3u) & ~3u),
                      label + ": explicit kernarg segment is not padded to dword granularity");
    }
}

template <typename Spec>
void check_kernel_layout(TestState& state, const HsacoAudit& artifact,
                         std::string_view fragment, std::string_view label) {
    unsigned matches = 0;
    for (const auto& kernel : artifact.kernels) {
        if (kernel.demangled_name.find(fragment) == std::string::npos)
            continue;
        ++matches;
        const auto args = explicit_arguments(kernel);
        const std::string where = artifact.target + " " + std::string(label);
        state.require(args.size() == Spec::argument_count,
                      where + ": explicit argument count mismatch in " + kernel.demangled_name);
        if (args.size() != Spec::argument_count)
            continue;
        for (size_t i = 0; i < args.size(); ++i) {
            state.require(args[i]->offset == Spec::argument_layout::offsets[i],
                          where + ": offset mismatch at argument " + std::to_string(i));
            state.require(args[i]->size == Spec::argument_layout::sizes[i],
                          where + ": size mismatch at argument " + std::to_string(i));
            const std::string expected_kind =
                Spec::argument_layout::pointers[i] ? "global_buffer" : "by_value";
            state.require(args[i]->kind == expected_kind,
                          where + ": value kind mismatch at argument " + std::to_string(i));
        }
        state.require(kernel.kernarg_explicit_end == Spec::argument_layout::size,
                      where + ": explicit kernarg size mismatch");
        if (!kernel.hidden_argument_count)
            state.require(kernel.kernarg_size == Spec::argument_layout::size,
                          where + ": kernarg segment size mismatch");
    }
    state.require(matches != 0,
                  artifact.target + " " + artifact.source + ": missing kernel " +
                      std::string(fragment));
}

template <size_t I, typename Tuple>
void set_tuple(Tuple& tuple, const void* value) {
    if constexpr (std::is_pointer_v<std::tuple_element_t<I, Tuple>>)
        std::get<I>(tuple) = static_cast<std::tuple_element_t<I, Tuple>>(value);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " MANIFEST\n";
        return 2;
    }

    TestState state;
    {
        using Layout = HsaArgumentLayout<uint8_t, uint64_t, uint16_t>;
        HsaArgumentPacket<uint8_t, uint64_t, uint16_t> packet(0x12, 0x1122334455667788, 0x3344);
        state.require(packet.size() == 20, "packet size mismatch");
        state.require(packet.template get<0>() == 0x12, "packet uint8 round-trip mismatch");
        state.require(packet.template get<1>() == 0x1122334455667788,
                      "packet uint64 round-trip mismatch");
        state.require(packet.template get<2>() == 0x3344, "packet uint16 round-trip mismatch");
        state.require(packet.bytes()[Layout::offsets[1]] == std::byte(0x88),
                      "packet uint64 little-endian byte mismatch");
    }
    {
        constexpr size_t explicit_bytes = 53;
        constexpr size_t base = hip_implicit_kernarg_base(explicit_bytes);
        constexpr size_t total = kernarg_size_with_hip_implicit(explicit_bytes);
        static_assert(base == 56 && total == 312);
        std::array<std::byte, total> storage{};
        LaunchGeometry geometry{{4, 2, 1}, {128, 1, 1}, 48};
        write_hip_implicit_kernarg_v5(storage, explicit_bytes, geometry);
        state.require(read32(storage.data() + base) == 4, "implicit block_count_x mismatch");
        state.require(read32(storage.data() + base + 4) == 2, "implicit block_count_y mismatch");
        state.require(read16(storage.data() + base + 12) == 128,
                      "implicit group_size_x mismatch");
        state.require(read16(storage.data() + base + 64) == 3, "implicit grid_dims mismatch");
        state.require(read32(storage.data() + base + 120) == 48,
                      "implicit dynamic LDS size mismatch");
    }

    std::ifstream manifest(argv[1]);
    if (!manifest) {
        std::cerr << "cannot open manifest " << argv[1] << '\n';
        return 2;
    }
    std::vector<HsacoAudit> audits;
    std::vector<std::vector<std::byte>> storage;
    std::string line;
    while (std::getline(manifest, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? std::string::npos
                                                       : line.find('\t', first + 1);
        if (first == std::string::npos || second == std::string::npos) {
            std::cerr << "malformed manifest row\n";
            return 2;
        }
        const std::string target = line.substr(0, first);
        const std::string source = line.substr(first + 1, second - first - 1);
        const std::string path = line.substr(second + 1);
        storage.push_back(read_binary(path));
        auto audit = uka::amd::audit_hsaco(storage.back(), target, true);
        audit.path = path;
        audit.source = source;
        audits.push_back(std::move(audit));
    }
    state.require(audits.size() == 29, "expected 29 production HSACO artifacts");
    unsigned mix_artifacts = 0;

    for (const auto& artifact : audits) {
        state.require(artifact.external_dependency_count == 0,
                      artifact.path + ": external dynamic dependency");
        for (const auto& kernel : artifact.kernels)
            check_generic_kernel(state, artifact, kernel);

        if (artifact.source == "src/kernels/mix_wave32.hip") {
            using namespace uka::mix;
            ++mix_artifacts;
            state.require(artifact.target == "gfx1201", "MIX1 target must be gfx1201");
            check_kernel_layout<Fwht128Wave32>(state, artifact, "fwht128_wave32", "MIX1 FWHT");
            check_kernel_layout<MixI8Wave32>(state, artifact, "mix_i8_g128_gemv_wave32", "MIX1 i8");
            for (unsigned bits = 2; bits <= 6; ++bits) {
                check_kernel_layout<MixMad1Wave32>(state, artifact,
                    "mix_mad1_iqr_gemv_wave32_u" + std::to_string(bits), "MIX1 MAD1");
                check_kernel_layout<MixMad1BatchWave32>(state, artifact,
                    "mix_mad1_iqr_gemv_wave32_batch_u" + std::to_string(bits), "MIX1 MAD1 batch");
            }
            for (const auto& kernel : artifact.kernels) {
                const auto batch_prefix = std::string_view("mix_mad1_iqr_gemv_wave32_batch_u");
                const std::string_view name = kernel.name;
                const unsigned lds = name.starts_with(batch_prefix) ? 256 * unsigned(name.back() - '0') : 0;
                state.require(kernel.wavefront_size == 32 &&
                                  kernel.group_segment_fixed_size == lds &&
                                  kernel.private_segment_fixed_size == 0 &&
                                  kernel.vgpr_spill_count == 0 && kernel.sgpr_spill_count == 0,
                              kernel.name + ": MIX1 requires Wave32, the expected LDS, and no scratch");
            }
        }
        if (artifact.source == "src/kernels/gemv_q.hip") {
            using Spec = StaticKernelSpec<const void*, const float*, float*, int32_t, int32_t>;
            check_kernel_layout<Spec>(state, artifact, "gemv_q6_k_kernel", "GGUF q6_k GEMV");
        }
        if (artifact.source == "src/kernels/exl3_ops.hip") {
            using Spec = StaticKernelSpec<uka::Exl3Matrix, const uint16_t*, float*, int32_t>;
            check_kernel_layout<Spec>(state, artifact, "::fused<", "EXL3 fused projection");
        }
        if (artifact.source == "src/kernels/qwen4_ops.hip") {
            using Triple = StaticKernelSpec<
                const int8_t*, const uint16_t*, float*, int32_t,
                const int8_t*, const uint16_t*, float*, int32_t,
                const int8_t*, const uint16_t*, float*, int32_t,
                const float*, int32_t>;
            check_kernel_layout<Triple>(state, artifact, "gemv_uka_q8_triple_kernel",
                                        "decode triple UKA_Q8 GEMV");
            using Qsa = HipImplicitKernelSpec<
                const void*, const void*, const void*, float*, float*, float*,
                int32_t, int32_t, int32_t, const int32_t*, int32_t, float>;
            check_kernel_layout<Qsa>(state, artifact, "qsa_decode_splitk_kernel",
                                     "QSA decode split-K");
            using Gdn = StaticKernelSpec<
                const float*, float*, const float*, const float*, const float*,
                const float*, const float*, float*, int32_t, int32_t>;
            check_kernel_layout<Gdn>(state, artifact, "gdn_step_kernel", "GDN step");
        }
        if (artifact.source == "src/kernels/tree_qsa_ple_ops.hip") {
            using Ple = StaticKernelSpec<
                const float*, const float*, const float*, const float*, const float*,
                const float*, float*, float*, int32_t, int32_t, float, float>;
            check_kernel_layout<Ple>(state, artifact, "tree_ple_front_kernel", "tree PLE front");
        }
        if (artifact.source == "src/kernels/prefill_ops.hip") {
            using Moe = StaticKernelSpec<
                const void*, const void*, const void*, const void*, const void*, float*,
                int32_t, int32_t, int32_t, int32_t>;
            check_kernel_layout<Moe>(state, artifact, "grouped_moe_stage1_kernel<",
                                     "grouped MoE stage1");
        }
        if (artifact.source == "src/kernels/dflash2_ops.hip") {
            using Attn = StaticKernelSpec<
                const void*, const void*, const void*, const void*, const void*, float*,
                int32_t, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t,
                float*, int32_t>;
            check_kernel_layout<Attn>(state, artifact, "dflash2_attn_kernel<",
                                      "DFlash2 attention");
        }
        if (artifact.source == "src/kernels/lmhead_fused.hip") {
            using Lmh = StaticKernelSpec<
                const int8_t*, const uint16_t*, const float*, const uint8_t*, float,
                const uint32_t*, float, void*, int32_t, int32_t>;
            check_kernel_layout<Lmh>(state, artifact, "lmh_gemv_uka_q8_argmax_kernel",
                                     "fused LM head GEMV");
        }
    }

    state.require(mix_artifacts == 1, "expected one gfx1201 MIX1 HSACO");
    std::cout << state.checks << " checks, " << state.failures << " failures\n";
    return state.failures ? 1 : 0;
}
