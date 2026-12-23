// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp_specialize.hpp"
#include <bit>

namespace nano::hcp::foundation {

using specialize::QuantFormat;
enum class Layout { RowMajor, Striped, BlockedMX, Exl3Trellis, PackedQ4 };

// One physical row of blocks. Encoding identifies the complete packing,
// rotation and scale/zero-point convention, including side metadata.
// Block dimensions come from the format adapter, never nominal bpw.
struct Encoding {
  QuantFormat quant;
  uint64_t metadata;
  uint32_t block_elements, block_bytes;
  bool operator==(const Encoding &) const = default;

  bool supports(Layout layout) const {
    if (!metadata || !block_elements || !block_bytes ||
        quant > QuantFormat::GlimmerInt4)
      return false;
    return layout == Layout::RowMajor || layout == Layout::Striped ||
           (layout == Layout::BlockedMX && quant == QuantFormat::Mxfp4) ||
           (layout == Layout::Exl3Trellis && quant == QuantFormat::Exl3Int8) ||
           (layout == Layout::PackedQ4 && quant == QuantFormat::GlimmerInt4);
  }
};

struct Allocation {
  uint64_t id, epoch, bytes, alignment;
  Device device;
  bool operator==(const Allocation &) const = default;
  bool valid() const {
    return id && epoch && bytes && std::has_single_bit(alignment) &&
           device >= Device::R9700 && device <= Device::Host;
  }
};

struct View {
  Allocation allocation;
  Encoding encoding;
  Layout layout;
  uint32_t rows, cols;
  uint64_t offset, stride;
  bool operator==(const View &) const = default;

  // Return payload bytes excluding inter-row padding. Prove the last
  // byte is in range before multiplying by rows.
  std::optional<uint64_t> payload(uint64_t alignment = 1) const {
    if (!allocation.valid() || !encoding.supports(layout) || !rows || !cols ||
        cols % encoding.block_elements || !std::has_single_bit(alignment) ||
        allocation.alignment < alignment || offset % alignment ||
        stride % alignment || offset > allocation.bytes)
      return {};
    const uint64_t width =
        uint64_t(cols / encoding.block_elements) * encoding.block_bytes;
    const auto available = allocation.bytes - offset;
    if (stride < width || available < width ||
        rows - 1 > (available - width) / stride)
      return {};
    return width * rows;
  }
};

enum class Conversion { None, Copy, Repack };
struct Cost {
  Conversion kind;
  uint64_t read_bytes, write_bytes, transfer_bytes;
};

// Conservative: only an identical binding is free. A repack requires
// adapter proof for this exact pair. No implicit requantization.
inline std::optional<Cost> conversion(const View &src, const View &dst,
                                      bool verified_repack = false) {
  auto bytes = src.payload();
  if (!bytes || !dst.payload() || src.rows != dst.rows ||
      src.cols != dst.cols || src.encoding != dst.encoding)
    return {};
  if (src == dst)
    return Cost{Conversion::None, 0, 0, 0};
  if (src.allocation.id == dst.allocation.id)
    return {}; // stale, overlapping or unproven in-place operation
  const bool repack = src.layout != dst.layout;
  if (repack && !verified_repack)
    return {};
  return Cost{repack ? Conversion::Repack : Conversion::Copy, *bytes, *bytes,
              src.allocation.device == dst.allocation.device ? 0 : *bytes};
}

} // namespace nano::hcp::foundation
