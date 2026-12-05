#pragma once
#include "diagnostics.hpp"
#include "hsaco.hpp"
#include <filesystem>
namespace uka::amd {
// A single process owns one VM and one compute queue for the smoke transaction.
void smoke(const std::filesystem::path &node, Recorder &history);
// P1b supports kernels whose entire explicit argument list is buffer pointers.
// Input data is copied in before publication; output is copied out after EOP.
struct DispatchBuffer {
  std::span<const std::byte> input;
  std::span<std::byte> output;
  bool vram;
};
void validate_dispatch(const KernelImage &kernel, size_t buffers,
                       std::array<uint32_t, 3> groups,
                       std::array<uint32_t, 3> threads);
void dispatch(const std::filesystem::path &node, Recorder &history,
              const KernelImage &kernel,
              std::span<const DispatchBuffer> buffers,
              std::array<uint32_t, 3> groups, std::array<uint32_t, 3> threads);
} // namespace uka::amd
