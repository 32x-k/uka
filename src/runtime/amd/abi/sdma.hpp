#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>

namespace uka::amd::abi::sdma {
// Linux v6.17 sdma_v6_0_0_pkt_open.h, sdma_v6_0.c and sdma_v7_0.c.
// Legacy COPY_LINEAR (CPV clear) is seven dwords on both targets, as used
// by ROCr BlitSdma and the pinned tinygrad KFD implementation.
inline constexpr uint32_t max_copy_bytes = 1u << 30;

constexpr auto linear_copy(uint64_t source, uint64_t destination,
                           uint32_t bytes) {
  if (!bytes || bytes > max_copy_bytes)
    throw std::invalid_argument("invalid SDMA linear copy size");
  // SDMA v7 (gfx12/RDNA4) requires COPY_PACKET_VERSION=1. SDMA v6
  // (gfx11/RDNA3.5) uses the legacy clear form; the bit is not portable.
  return std::array{1u, bytes - 1, 0u, uint32_t(source), uint32_t(source >> 32),
                    uint32_t(destination), uint32_t(destination >> 32)};
}

constexpr void aligned(uint64_t address, uint32_t alignment) {
  if (address % alignment)
    throw std::invalid_argument("unaligned SDMA address");
}

constexpr auto fence(uint64_t address, uint32_t value) {
  aligned(address, 4);
  return std::array{5u | (3u << 16), uint32_t(address), uint32_t(address >> 32),
                    value};
}

constexpr auto atomic_add64(uint64_t address, uint64_t value) {
  aligned(address, 8);
  // ROCr SDMA_ATOMIC_ADD64 is TC_OP_ATOMIC_ADD_RTN_64 (47).
  return std::array{10u | (47u << 25),
                    uint32_t(address),
                    uint32_t(address >> 32),
                    uint32_t(value),
                    uint32_t(value >> 32),
                    0u,
                    0u,
                    0u};
}

constexpr auto timestamp(uint64_t address) {
  aligned(address, 8);
  return std::array{13u | (2u << 8), uint32_t(address),
                    uint32_t(address >> 32)};
}

constexpr auto poll_memory(uint64_t address, uint32_t value) {
  aligned(address, 4);
  return std::array{8u | (5u << 28) | (1u << 31),
                    uint32_t(address),
                    uint32_t(address >> 32),
                    value,
                    UINT32_MAX,
                    (0xfffu << 16) | 4u};
}

constexpr auto poll_register(uint32_t register_dword, uint32_t value,
                             uint32_t mask) {
  if (register_dword > UINT32_MAX / 4)
    throw std::invalid_argument("SDMA register offset overflows");
  return std::array{8u | (3u << 28),     register_dword * 4, 0u, value, mask,
                    (0xfffu << 16) | 10u};
}

constexpr auto hdp_flush() {
  // ROCr's default user-queue HDP flush packet.
  return std::array{8u, 0u, 0x80000000u, 0u, 0u, 0u};
}

// USER_GCR for KFD user SDMA queues. Linux's GCR_REQ suboperation is for
// kernel-scheduled rings and is not the user-queue contract. ROCr emits an
// invalidate+acquire before copy payload consumption and a writeback-only
// release before completion publication.
constexpr auto user_gcr(bool invalidate) {
  const uint32_t release = (1u << 31) | (1u << 22); // GL2_WB | GLK_WB
  const uint32_t invalidate_bits =
      (1u << 30) | (1u << 25) | (1u << 24) | (1u << 23);
  return std::array{17u | (1u << 8), 0u,
                    release | (invalidate ? invalidate_bits : 0u), 0u, 0u};
}

constexpr uint32_t nop(uint32_t dwords = 1) {
  if (!dwords || dwords > (1u << 14))
    throw std::invalid_argument("invalid SDMA NOP length");
  return (dwords - 1) << 16;
}
} // namespace uka::amd::abi::sdma
