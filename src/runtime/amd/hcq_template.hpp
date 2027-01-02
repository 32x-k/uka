#pragma once

#include "abi/pm4.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace uka::amd::hcq {

inline constexpr size_t dispatch_dwords = 46;
inline constexpr size_t barrier_dwords = 2;
inline constexpr size_t signal_dwords = 10;
inline constexpr size_t entry_lo_dword = 10;
inline constexpr size_t entry_hi_dword = 11;
inline constexpr size_t kernarg_lo_dword = 37;
inline constexpr size_t kernarg_hi_dword = 38;
inline constexpr size_t grid_x_dword = 42;
inline constexpr size_t grid_y_dword = 43;
inline constexpr size_t grid_z_dword = 44;
inline constexpr size_t signal_address_lo_dword = 53;
inline constexpr size_t signal_address_hi_dword = 54;
inline constexpr size_t signal_value_dword = 55;
inline constexpr size_t kernarg_page_bytes = 4096;

// A combined draft/verify/commit graph can exceed 1,365 dispatches.
// Storage is allocated to the actual image size for each generation.
inline constexpr size_t max_steps = 2048;
inline constexpr size_t max_ib_dwords =
    max_steps * (dispatch_dwords + barrier_dwords) + signal_dwords;
static_assert(max_ib_dwords < (1u << 20));  // MEC INDIRECT_BUFFER.ib_size
inline constexpr size_t max_kernarg_bytes = 1 << 20;

struct TemplateStep {
  uint64_t entry;
  uint32_t rsrc1, rsrc2, rsrc3, lds_bytes;
  uint32_t kernarg_bytes, kernarg_alignment, max_workgroup;
  abi::Dimensions groups, threads;
};

inline constexpr uint64_t fnv1a64(std::span<const uint32_t> words) {
  uint64_t hash = 14695981039346656037ull;
  for (const uint32_t word : words) {
    hash ^= word;
    hash *= 1099511628211ull;
  }
  return hash;
}

// HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT imposes
// a 16-byte floor even when the HSACO only declares 8-byte arguments.
// LLVM can fold kernarg + 8 into kernarg | 8 (MIX1 multi-projection).
constexpr size_t align_kernarg(size_t value, size_t declared_alignment) {
  const size_t alignment = std::max<size_t>(16, declared_alignment);
  return (value + alignment - 1) & ~(alignment - 1);
}

class TemplateImage {
  std::vector<uint32_t> words_;
  std::vector<size_t> packet_offsets_;
  std::vector<size_t> kernarg_offsets_;
  std::vector<TemplateStep> steps_;
  size_t kernarg_bytes_ = 0;

public:
  TemplateImage(uint32_t arch, std::span<const TemplateStep> steps) {
    if (steps.empty() || steps.size() > max_steps)
      throw std::invalid_argument("invalid HCQ IB length");
    size_t kernarg_cursor = 0;
    for (const auto &step : steps) {
      if (!step.kernarg_bytes ||
          !std::has_single_bit(step.kernarg_alignment) ||
          step.kernarg_alignment > kernarg_page_bytes)
        throw std::invalid_argument("invalid HCQ kernarg layout");
      kernarg_cursor = align_kernarg(kernarg_cursor, step.kernarg_alignment);
      if (kernarg_cursor > max_kernarg_bytes ||
          step.kernarg_bytes > max_kernarg_bytes - kernarg_cursor)
        throw std::invalid_argument("HCQ kernarg capacity exceeded");
      kernarg_offsets_.push_back(kernarg_cursor);
      kernarg_cursor += step.kernarg_bytes;
      for (size_t i = 0; i < step.groups.size(); ++i)
        if (!step.groups[i] || !step.threads[i])
          throw std::invalid_argument("invalid HCQ template dimensions");
      steps_.push_back(step);
    }
    kernarg_bytes_ = kernarg_cursor;

    const auto traits = abi::pm4(arch);
    for (size_t index = 0; index < steps_.size(); ++index) {
      const auto &step = steps_[index];
      const auto dispatch = abi::dispatch_program_packet(
          traits,
          {step.entry, 0, 0, step.rsrc1, step.rsrc2, step.rsrc3,
           step.lds_bytes, step.groups, step.threads});
      static_assert(std::tuple_size_v<decltype(dispatch)> == dispatch_dwords);
      packet_offsets_.push_back(words_.size());
      words_.insert(words_.end(), dispatch.begin(), dispatch.end());
      const auto barrier = abi::execution_barrier_packet();
      static_assert(std::tuple_size_v<decltype(barrier)> == barrier_dwords);
      words_.insert(words_.end(), barrier.begin(), barrier.end());
      if (index + 1 == steps_.size()) {
        const auto signal = abi::signal_packet(traits, 0, 0);
        static_assert(std::tuple_size_v<decltype(signal)> == signal_dwords);
        words_.insert(words_.end(), signal.begin(), signal.end());
      }
    }
  }

  const std::vector<uint32_t> &words() const { return words_; }
  uint64_t hash() const { return fnv1a64(words_); }
  size_t step_count() const { return steps_.size(); }
  size_t dword_count() const { return words_.size(); }
  size_t kernarg_bytes() const { return kernarg_bytes_; }
  const TemplateStep &step(size_t index) const { return steps_.at(index); }
  size_t kernarg_offset(size_t index) const {
    return kernarg_offsets_.at(index);
  }
  size_t packet_offset(size_t index) const { return packet_offsets_.at(index); }
  size_t packet_dwords(size_t index) const {
    if (index >= packet_offsets_.size())
      throw std::out_of_range("invalid HCQ PM4 packet index");
    const size_t end = index + 1 < packet_offsets_.size()
                           ? packet_offsets_[index + 1]
                           : words_.size();
    return end - packet_offsets_[index];
  }

  void put32(std::span<uint32_t> image, size_t packet, size_t offset,
             uint32_t value) const {
    if (packet >= packet_offsets_.size() || offset >= packet_dwords(packet) ||
        packet_offsets_[packet] + offset >= image.size())
      throw std::out_of_range("invalid HCQ PM4 patch position");
    image[packet_offsets_[packet] + offset] = value;
  }
  void put64(std::span<uint32_t> image, size_t packet, size_t low_offset,
             uint64_t value) const {
    put32(image, packet, low_offset, uint32_t(value));
    put32(image, packet, low_offset + 1, uint32_t(value >> 32));
  }

  void materialize(std::span<uint32_t> image,
                   std::span<const uint64_t> entry_points, uint64_t kernarg_base,
                   uint64_t completion_fence) const {
    if (image.size() < words_.size() || entry_points.size() != steps_.size())
      throw std::invalid_argument("invalid HCQ materialization target");
    std::copy(words_.begin(), words_.end(), image.begin());
    for (size_t index = 0; index < steps_.size(); ++index) {
      const uint64_t entry = entry_points[index];
      if ((entry >> 48) || entry % 256)
        throw std::invalid_argument("invalid HCQ shader entry relocation");
      const uint64_t kernarg = kernarg_base + kernarg_offsets_[index];
      put64(image, index, entry_lo_dword, entry >> 8);
      put64(image, index, kernarg_lo_dword, kernarg);
      if (index + 1 == steps_.size()) {
        put64(image, index, signal_address_lo_dword, completion_fence);
        put32(image, index, signal_value_dword, 0);
      }
    }
  }

  void patch_grid(std::span<uint32_t> image, size_t step,
                  abi::Dimensions groups) const {
    if (step >= steps_.size())
      throw std::out_of_range("invalid HCQ grid patch step");
    for (size_t i = 0; i < groups.size(); ++i) {
      if (!groups[i])
        throw std::invalid_argument("invalid HCQ patched grid dimension");
      put32(image, step, grid_x_dword + i, groups[i]);
    }
  }

  void patch_completion(std::span<uint32_t> image, uint32_t fence) const {
    if (steps_.empty())
      throw std::logic_error("empty HCQ template");
    put32(image, steps_.size() - 1, signal_value_dword, fence);
  }

  void patch_arguments(std::span<std::byte> memory, size_t step,
                       std::span<const uint64_t> arguments) const {
    if (step >= steps_.size())
      throw std::out_of_range("invalid HCQ kernarg patch step");
    const auto &spec = steps_[step];
    if (arguments.size() * sizeof(uint64_t) < spec.kernarg_bytes ||
        memory.size() < kernarg_offsets_[step] + spec.kernarg_bytes)
      throw std::invalid_argument("invalid HCQ kernarg patch payload");
    std::memcpy(memory.data() + kernarg_offsets_[step], arguments.data(),
                spec.kernarg_bytes);
  }
};

} // namespace uka::amd::hcq
