#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace uka::amd::abi {

struct ArchTraits {
    std::string_view target;
    std::uint32_t gfx_target_version;
    std::uint32_t wavefront_size;
    std::uint32_t max_fixed_lds_bytes;
};

inline constexpr ArchTraits gfx1151{"gfx1151", 110501, 32, 65536};
inline constexpr ArchTraits gfx1201{"gfx1201", 120001, 32, 65536};

constexpr std::optional<ArchTraits> arch_traits(std::string_view target) {
    if (target == gfx1151.target) return gfx1151;
    if (target == gfx1201.target) return gfx1201;
    return std::nullopt;
}

} // namespace uka::amd::abi
