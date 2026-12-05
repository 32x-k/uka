#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
namespace uka::amd::abi {
// Linux gfx_v11_0_ring_emit_fence and gfx_v12_0_ring_emit_fence.
constexpr uint32_t end_of_pipe =
    (3u << 25) | (1u << 22) | (1u << 21) | (5u << 8) | 20u;
constexpr uint32_t glm_writeback_invalidate = (1u << 12) | (1u << 13);
struct Pm4 {
  uint32_t gfx, release_event;
};
constexpr Pm4 pm4(uint32_t gfx) {
  switch (gfx) {
  case 110501:
    return {110501, end_of_pipe | glm_writeback_invalidate};
  case 120001:
    return {120001, end_of_pipe};
  default:
    throw std::invalid_argument("unsupported compute architecture");
  }
}
constexpr std::array<uint32_t, 10> signal_packet(Pm4 arch, uint64_t va,
                                                 uint32_t value) {
  return {0xc0001000,
          0,
          0xc0064900,
          arch.release_event,
          1u << 29,
          uint32_t(va),
          uint32_t(va >> 32),
          value,
          0,
          0};
}
} // namespace uka::amd::abi
