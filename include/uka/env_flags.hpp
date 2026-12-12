#pragma once

#include <string_view>

namespace uka {

inline constexpr bool env_flag_default_on(const char* value) {
    if (value == nullptr) return true;
    const std::string_view v(value);
    return v != "0" && v != "off" && v != "false";
}

inline constexpr bool env_flag_default_off(const char* value) {
    if (value == nullptr) return false;
    const std::string_view v(value);
    return v != "0" && v != "off" && v != "false";
}

} // namespace uka
