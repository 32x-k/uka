#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>
namespace uka::amd::abi {
// Linux gfx_v11_0_ring_emit_fence and gfx_v12_0_ring_emit_fence.
constexpr uint32_t end_of_pipe =
    (3u << 25) | (1u << 22) | (1u << 21) | (5u << 8) | 20u;
constexpr uint32_t glm_writeback_invalidate = (1u << 12) | (1u << 13);
struct Pm4 {
  uint32_t gfx, release_event, acquire_gcr, rsrc1_flags, release_cache;
};
// Whole-cache acquire for a freshly uploaded code image and CPU-written data.
constexpr uint32_t acquire_gcr =
    (1u << 0) | (3u << 6) | (1u << 8) | (1u << 9) | (3u << 14);
constexpr Pm4 pm4(uint32_t gfx) {
  switch (gfx) {
  case 110501:
    return {110501, end_of_pipe | glm_writeback_invalidate,
            acquire_gcr | (3u << 4), 1u << 20, (1u << 14) | (1u << 15)};
  case 120001:
    return {120001, end_of_pipe, acquire_gcr, 0, (1u << 14) | (1u << 15)};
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
// RELEASE_MEM with DATA_SEL(3): instead of the two host data dwords the packet
// writes the 64-bit GPU clock counter to `va`. The shape and the address
// fields are the completion-fence ones, so the only difference from
// signal_packet() is the payload selector; a wrong selector can therefore
// only change the value that lands in the caller's own buffer.
constexpr std::array<uint32_t, 10> clock_release_packet(Pm4 arch, uint64_t va) {
  auto packet = signal_packet(arch, va, 0);
  packet[4] = 3u << 29;
  return packet;
}
using Dimensions = std::array<uint32_t, 3>;

struct ComputeDispatch {
  uint64_t entry, kernarg, dispatch;
  uint32_t rsrc1, rsrc2, rsrc3, lds_bytes;
  Dimensions groups, threads;
};

// SH register offsets shared by GC 11.5 and GC 12.0, relative to 0x2c00.
// Cross-checked against the pinned tinygrad GC tables and ops_amd.py.
constexpr uint32_t compute_start_x = 0x204;
constexpr uint32_t compute_pgm_lo = 0x20c;
constexpr uint32_t compute_pgm_rsrc1 = 0x212;
constexpr uint32_t compute_resource_limits = 0x215;
constexpr uint32_t compute_restart_x = 0x21b;
constexpr uint32_t compute_pgm_rsrc3 = 0x228;
constexpr uint32_t compute_user_data_0 = 0x240;

constexpr uint32_t packet3(uint32_t opcode, uint32_t payload) {
  return 0xc0000000 | ((payload - 1) << 16) | (opcode << 8);
}
constexpr auto wait_memory_packet(uint64_t address, uint32_t value,
                                  uint32_t function = 5u,
                                  uint32_t mask = UINT32_MAX) {
  // WAIT_REG_MEM, memory space, configurable unsigned comparison.
  return std::array{packet3(0x3c, 6), (1u << 4) | function, uint32_t(address),
                    uint32_t(address >> 32), value, mask, 4u};
}

// WRITE_DATA, asynchronous memory destination, one 32-bit payload, with write
// confirmation. This is the user-mode syncvar write form described by hsakmt.
constexpr auto write_memory_packet(uint64_t address, uint32_t value) {
  return std::array{packet3(0x37, 4), (5u << 8) | (1u << 20),
                    uint32_t(address), uint32_t(address >> 32), value};
}
// Same destination selector with a dword count, for host data that has to land
// at an address the host cannot write directly (a module's device globals).
inline std::vector<uint32_t> write_memory_block_packet(
    uint64_t address, std::span<const uint32_t> values) {
  if (values.empty() || values.size() > 0x3ffu)
    throw std::invalid_argument("bad write block length");
  std::vector<uint32_t> out;
  out.reserve(values.size() + 4);
  out.push_back(packet3(0x37, uint32_t(values.size() + 3)));
  out.push_back((5u << 8) | (uint32_t(values.size()) << 20));
  out.push_back(uint32_t(address));
  out.push_back(uint32_t(address >> 32));
  out.insert(out.end(), values.begin(), values.end());
  return out;
}
constexpr uint32_t set_sh_reg(uint32_t registers) {
  return packet3(0x76, registers + 1);
}

constexpr std::array<uint32_t, 2> execution_barrier_packet() {
  return {packet3(0x46, 1), 7u | (4u << 8)};
}
constexpr auto dispatch_program_packet(Pm4 arch, const ComputeDispatch &d) {
  const auto &g = d.groups;
  const auto &t = d.threads;
  const uint32_t lds = (d.lds_bytes + 511) / 512;
  constexpr uint32_t wave32_force_start_compute = (1u << 15) | (1u << 2) | 1u;
  const std::array dispatch{packet3(0x58, 7),
                            0u,
                            UINT32_MAX,
                            UINT32_MAX,
                            0u,
                            0u,
                            0u,
                            arch.acquire_gcr,
                            set_sh_reg(2),
                            compute_pgm_lo,
                            uint32_t(d.entry >> 8),
                            uint32_t(d.entry >> 40),
                            set_sh_reg(2),
                            compute_pgm_rsrc1,
                            d.rsrc1 | arch.rsrc1_flags,
                            (d.rsrc2 & ~(0x1ffu << 15)) | (lds << 15),
                            set_sh_reg(1),
                            compute_pgm_rsrc3,
                            d.rsrc3,
                            set_sh_reg(1),
                            compute_resource_limits,
                            0u,
                            set_sh_reg(3),
                            compute_restart_x,
                            0u,
                            0u,
                            0u,
                            set_sh_reg(6),
                            compute_start_x,
                            0u,
                            0u,
                            0u,
                            t[0],
                            t[1],
                            t[2],
                            set_sh_reg(4),
                            compute_user_data_0,
                            uint32_t(d.dispatch ? d.dispatch : d.kernarg),
                            uint32_t((d.dispatch ? d.dispatch : d.kernarg) >> 32),
                            uint32_t(d.dispatch ? d.kernarg : 0),
                            uint32_t(d.dispatch ? (d.kernarg >> 32) : 0),
                            packet3(0x15, 4),
                            g[0],
                            g[1],
                            g[2],
                            wave32_force_start_compute};
  return dispatch;
}
constexpr auto dispatch_execution_packet(Pm4 arch, const ComputeDispatch &d) {
  const auto dispatch = dispatch_program_packet(arch, d);
  const auto barrier = execution_barrier_packet();
  std::array<uint32_t, dispatch.size() + barrier.size()> result{};
  auto end = std::copy(dispatch.begin(), dispatch.end(), result.begin());
  std::copy(barrier.begin(), barrier.end(), end);
  return result;
}
// Only called inside an unpublished, unstamped batch. The preceding
// execution packet always ends in a partial flush. Keep a new trailing
// flush until the following boundary is proved independent.
inline uint32_t *append_dispatch(uint32_t *end, Pm4 arch,
                                 const ComputeDispatch &d, bool acquire,
                                 bool flush_previous) {
  const auto execution = dispatch_execution_packet(arch, d);
  constexpr size_t acquire_words = 8;
  static_assert(dispatch_program_packet(pm4(120001), {})[acquire_words] ==
                set_sh_reg(2));
  if (!flush_previous && !acquire)
    end -= execution_barrier_packet().size();
  return std::copy(execution.begin() + (acquire ? 0 : acquire_words),
                   execution.end(), end);
}
constexpr auto completion_signal_packet(Pm4 arch, uint64_t fence,
                                        uint32_t value) {
  auto signal = signal_packet(arch, fence, value);
  signal[3] |= arch.release_cache;
  return signal;
}
constexpr auto dispatch_packet(Pm4 arch, const ComputeDispatch &d,
                               uint64_t fence, uint32_t value) {
  const auto execution = dispatch_execution_packet(arch, d);
  const auto signal = completion_signal_packet(arch, fence, value);
  std::array<uint32_t, execution.size() + signal.size()> result{};
  auto end = std::copy(execution.begin(), execution.end(), result.begin());
  std::copy(signal.begin(), signal.end(), end);
  return result;
}
} // namespace uka::amd::abi
