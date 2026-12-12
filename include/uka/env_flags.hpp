#pragma once

#include <cstdlib>
#include <string>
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

// Snapshot at model load so dispatch and disk checkpoints use the same modes.
struct PrefillWmma {
    bool mix, int8, gguf_stage2;

    static constexpr const char* mix_key = "UKA_MIX_PF_WMMA";
    static constexpr const char* int8_key = "UKA_INT8_WMMA_PREFILL";
    static constexpr const char* gguf_key = "UKA_GGUF_PF_STAGE2_WMMA";

    static PrefillWmma from_env(bool is_mix, bool is_35b_gguf) {
        auto enabled = [](const char* key, bool default_on) {
            const char* value = std::getenv(key);
            return default_on ? (!value || std::string_view(value) != "0")
                              : (value && std::string_view(value) == "1");
        };
        return {is_mix && enabled(mix_key, true), is_mix && enabled(int8_key, true),
                !is_mix && enabled(gguf_key, is_35b_gguf)};
    }

    std::string checkpoint_tag() const {
        return std::string("/prefill-wmma:") + (mix ? '1' : '0') +
               (int8 ? '1' : '0') + (gguf_stage2 ? '1' : '0');
    }

    static bool is_setting(std::string_view setting) {
        const auto key = setting.substr(0, setting.find('='));
        return key == mix_key || key == int8_key || key == gguf_key;
    }
};

} // namespace uka
