#pragma once

// Common Clang/HIP offload bundle and HSACO argument ABI for the KFD and
// ROCr runners. No runtime discovery or queue ownership in this header.
#include "hsaco.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace uka::amd::detail {

inline uint16_t as_u16(uint32_t v) { return static_cast<uint16_t>(v); }

inline void write_scalar(std::byte* dst, uint32_t value) {
    std::memcpy(dst, &value, sizeof(value));
}
inline void write_scalar16(std::byte* dst, uint16_t value) {
    std::memcpy(dst, &value, sizeof(value));
}

inline std::vector<std::byte> pack_kernel_arguments(
    const KernelImage& image, void* const* params, std::array<uint32_t, 3> groups,
    std::array<uint32_t, 3> threads, uint32_t dynamic_lds) {
    std::vector<std::byte> packed(image.kernarg_size);
    size_t explicit_index = 0;
    for (const auto& arg : image.arguments) {
        if (arg.offset >= packed.size() || arg.size > packed.size() - arg.offset)
            throw std::runtime_error("kernel argument escapes HSACO kernarg segment");
        std::byte* dst = packed.data() + arg.offset;
        if (!arg.hidden) {
            if (!params || !params[explicit_index])
                throw std::runtime_error("missing explicit HIP kernel argument");
            std::memcpy(dst, params[explicit_index], arg.size);
            ++explicit_index;
            continue;
        }
        if (arg.kind == "hidden_block_count_x") write_scalar(dst, groups[0]);
        else if (arg.kind == "hidden_block_count_y") write_scalar(dst, groups[1]);
        else if (arg.kind == "hidden_block_count_z") write_scalar(dst, groups[2]);
        else if (arg.kind == "hidden_group_size_x") write_scalar16(dst, as_u16(threads[0]));
        else if (arg.kind == "hidden_group_size_y") write_scalar16(dst, as_u16(threads[1]));
        else if (arg.kind == "hidden_group_size_z") write_scalar16(dst, as_u16(threads[2]));
        else if (arg.kind == "hidden_grid_dims") {
            const uint16_t dims = 1 + uint16_t(groups[1] * threads[1] != 1) +
                                  uint16_t(groups[2] * threads[2] != 1);
            write_scalar16(dst, dims);
        }
        else if (arg.kind == "hidden_dynamic_lds_size") write_scalar(dst, dynamic_lds);
        // Remainder/global-offset/printf-like fields intentionally stay zero.
    }
    if (explicit_index != image.explicit_argument_count)
        throw std::runtime_error("HIP kernel explicit argument count mismatch");
    return packed;
}

inline uint64_t rd64le(const unsigned char* p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

inline std::vector<std::byte> extract_hsaco(const void* bundle, const char* arch) {
    static constexpr unsigned char magic[] = "__CLANG_OFFLOAD_BUNDLE__";
    const auto* bytes = static_cast<const unsigned char*>(bundle);
    if (!bytes || std::memcmp(bytes, magic, 24) != 0)
        throw std::runtime_error("invalid clang offload bundle magic");
    const uint64_t count = rd64le(bytes + 24);
    size_t pos = 32;
    const std::string wanted1 = std::string("hip-amdgcn-amd-amdhsa--") + arch;
    const std::string wanted2 = std::string("hipv4-amdgcn-amd-amdhsa--") + arch;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t offset = rd64le(bytes + pos);
        const uint64_t size = rd64le(bytes + pos + 8);
        const uint64_t id_size = rd64le(bytes + pos + 16);
        pos += 24;
        const std::string id(reinterpret_cast<const char*>(bytes + pos), id_size);
        pos += id_size;
        if ((id == wanted1 || id == wanted2) && size) {
            std::vector<std::byte> out(size);
            std::memcpy(out.data(), bytes + offset, size);
            if (size >= 52 && std::getenv("UKA_NATIVE_DEBUG")) {
                const auto* eh = reinterpret_cast<const unsigned char*>(out.data());
                std::fprintf(stderr,
                    "[native-shim] hsaco id=%s offset=%llu size=%llu ident=%02x%02x%02x%02x%02x%02x%02x%02x%02x flags=%02x%02x%02x%02x\n",
                    id.c_str(), (unsigned long long)offset, (unsigned long long)size,
                    eh[0],eh[1],eh[2],eh[3],eh[4],eh[5],eh[6],eh[7],eh[8],
                    eh[48],eh[49],eh[50],eh[51]);
            }
            return out;
        }
    }
    throw std::runtime_error(std::string("embedded HSACO for ") + arch + " not found");
}

} // namespace uka::amd::detail
