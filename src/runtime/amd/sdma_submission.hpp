#pragma once
#include "abi/sdma.hpp"
#include "submission.hpp"
#include <span>

namespace uka::amd {
struct SdmaPublication {
  uint32_t start, padding;
  uint64_t next_bytes;
};

constexpr std::optional<SdmaPublication>
plan_sdma_publication(uint64_t write_bytes, uint64_t read_bytes,
                      uint32_t dwords, uint32_t capacity) {
  if (write_bytes % 4 || read_bytes % 4 || dwords > capacity / 2)
    return {};
  const uint64_t write = write_bytes / 4, read = read_bytes / 4;
  if (!has_ring_space(write, read, dwords, capacity))
    return {};
  const auto padding = ring_tail_padding(write, dwords, capacity);
  const uint64_t advance = (uint64_t(padding) + dwords) * 4;
  if (write_bytes > UINT64_MAX - advance)
    throw std::overflow_error("SDMA write pointer exhausted");
  return SdmaPublication{uint32_t(write % capacity), padding,
                         write_bytes + advance};
}

inline void write_sdma_ring(std::span<uint32_t> ring,
                            std::span<const uint32_t> packets,
                            const SdmaPublication &plan) {
  std::fill_n(ring.begin() + plan.start, plan.padding, abi::sdma::nop());
  std::ranges::copy(packets, ring.begin() + (plan.padding ? 0 : plan.start));
}

constexpr size_t sdma_copy_dwords(size_t bytes, bool wait, bool stamped = false) {
  if (!bytes)
    throw std::invalid_argument("empty SDMA copy");
  const auto copies = 1 + (bytes - 1) / abi::sdma::max_copy_bytes;
  return abi::sdma::hdp_flush().size() + 2 * abi::sdma::user_gcr(false).size() + abi::sdma::fence(0, 0).size() +
         copies * abi::sdma::linear_copy(0, 0, 1).size() +
         (wait ? abi::sdma::poll_memory(0, 0).size() : 0) +
         (stamped ? 3 * abi::sdma::timestamp(0).size() : 0);
}

// GPU-clock stamps around one SDMA publication, in the same three-number shape
// a compute publication uses: the clock at the head, the clock just after the
// WAIT_REGMEM poll, and the clock before the completion fence. All three are
// written by this queue's own packets, so the interval they bound is what the
// copy engine executed, not what the host observed.
struct SdmaStampPlan {
  uint64_t start = 0, wait_end = 0, end = 0;
};

inline std::vector<uint32_t>
sdma_copy_commands(uint64_t source, uint64_t destination, size_t bytes,
                   uint64_t signal, uint32_t generation,
                   uint64_t wait_address = 0, uint32_t wait_value = 0,
                   bool copy_packet_version = false,
                   const SdmaStampPlan &stamps = {}) {
  if (!bytes || bytes - 1 > UINT64_MAX - std::max(source, destination) ||
      !generation || bool(wait_address) != bool(wait_value))
    throw std::invalid_argument("invalid SDMA copy timeline");
  std::vector<uint32_t> result;
  result.reserve(sdma_copy_dwords(bytes, wait_address != 0,
                                  stamps.start != 0));
  const auto append = [&](const auto &packet) {
    result.insert(result.end(), packet.begin(), packet.end());
  };
  if (stamps.start)
    append(abi::sdma::timestamp(stamps.start));
  if (wait_address)
    append(abi::sdma::poll_memory(wait_address, wait_value));
  if (stamps.wait_end)
    append(abi::sdma::timestamp(stamps.wait_end));
  append(abi::sdma::hdp_flush());
  append(abi::sdma::user_gcr(true));
  for (size_t offset = 0; offset < bytes;) {
    const auto count =
        std::min<size_t>(bytes - offset, abi::sdma::max_copy_bytes);
    (void)copy_packet_version; // User SDMA queues use ROCr's legacy linear form.
    append(abi::sdma::linear_copy(source + offset, destination + offset,
                                  uint32_t(count)));
    offset += count;
  }
  append(abi::sdma::user_gcr(false));
  if (stamps.end)
    append(abi::sdma::timestamp(stamps.end));
  auto completion = abi::sdma::fence(signal, generation);
  if (copy_packet_version) completion[0] |= 1u << 20; // GFX12 system-memory fence
  append(completion);
  return result;
}
} // namespace uka::amd
