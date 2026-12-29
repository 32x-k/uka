#pragma once
#include "uka/multimodal.hpp"
#include <filesystem>

namespace nano::vision {
struct Config {
  std::filesystem::path model, weights;
};
struct Image {
  size_t offset;
  uka::mm::Media media;
};
Image file(size_t offset, const std::filesystem::path &path);
Image inline_image(size_t offset, const std::string &url);
std::vector<uka::VisionInjection> prepare(const Config &config, std::vector<int> &ids,
                                          std::vector<Image> images, int limit);
} // namespace nano::vision
