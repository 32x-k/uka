#pragma once
#include "diagnostics.hpp"
#include <filesystem>
namespace uka::amd {
// A single process owns one VM and one compute queue for the smoke transaction.
void smoke(const std::filesystem::path &node, Recorder &history);
} // namespace uka::amd
