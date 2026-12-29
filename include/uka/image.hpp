#pragma once
#include "uka/multimodal.hpp"
#include <string>

namespace uka::mm {
std::vector<uint8_t> decode_base64(const std::string &in);
size_t inline_image_base64_payload_pos(const std::string &url);
bool parse_ppm_p6(const uint8_t *data, size_t len, std::vector<uint8_t> &rgb, int &w, int &h);
bool decode_image_via_ffmpeg(const std::string &path, std::vector<uint8_t> &rgb, int &w, int &h,
                             std::string &err);
Media still_image(std::span<const uint8_t> data);
} // namespace uka::mm
