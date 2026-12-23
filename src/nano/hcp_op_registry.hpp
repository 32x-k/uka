// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp_layout.hpp"
#include "hcp_selective_gpu.hpp"

namespace nano::hcp::foundation {

using specialize::PlanPhase;
enum class Op { MatVec, Dense, Moe };
enum class Arch { gfx1201, gfx1151 };
enum class Precision { StrictLossless, ApproxPrefill };

struct Contract {
  Op op;
  Arch arch;
  PlanPhase phase;
  Precision precision;
  ExecutionMode mode;
  Encoding encoding;
  Layout layout;
  // Reference identity includes dtype and reduction order.
  uint64_t abi, build, reference;
  bool operator==(const Contract &) const = default;

  bool valid() const {
    return op >= Op::MatVec && op <= Op::Moe &&
           (arch == Arch::gfx1201 || arch == Arch::gfx1151) &&
           phase <= PlanPhase::Prefill && mode <= ExecutionMode::GpuDriven &&
           (precision == Precision::StrictLossless ||
            (precision == Precision::ApproxPrefill &&
             phase == PlanPhase::Prefill)) &&
           encoding.supports(layout) && abi && build && reference;
  }
};

struct Resources {
  uint32_t spills, scratch_bytes;
};

struct Kernel {
  uint64_t id;
  Contract contract;
  uint32_t min_rows, max_rows, col_multiple;
  uint64_t alignment;
  bool allows_alias;
  std::optional<Resources> measured;
};

// Plan-time only. IDs are stable across vector growth. The caller owns
// the verified catalog and resolves an ID to its existing launch binding.
class Registry {
  std::vector<Kernel> kernels_;

public:
  bool add(const Kernel &k) {
    if (!k.id || !k.contract.valid() || !k.min_rows ||
        k.min_rows > k.max_rows || !k.col_multiple ||
        !std::has_single_bit(k.alignment) || !k.measured)
      return false;
    for (const auto &entry : kernels_)
      if (entry.id == k.id)
        return false;
    kernels_.push_back(k);
    return true;
  }

  std::vector<uint64_t> candidates(const Contract &required,
                                   const View &weights, bool io_alias,
                                   Resources limit = {}) const {
    std::vector<uint64_t> ids;
    if (weights.encoding != required.encoding ||
        weights.layout != required.layout ||
        weights.allocation.device !=
            (required.arch == Arch::gfx1201 ? Device::R9700 : Device::Igpu))
      return ids;
    for (const auto &k : kernels_)
      if (k.contract == required && weights.rows >= k.min_rows &&
          weights.rows <= k.max_rows && weights.cols % k.col_multiple == 0 &&
          weights.payload(k.alignment) && (!io_alias || k.allows_alias) &&
          k.measured->spills <= limit.spills &&
          k.measured->scratch_bytes <= limit.scratch_bytes)
        ids.push_back(k.id);
    return ids;
  }
};

} // namespace nano::hcp::foundation
