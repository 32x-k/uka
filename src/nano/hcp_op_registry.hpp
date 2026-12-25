// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp_layout.hpp"
#include "hcp_selective_gpu.hpp"
#include "uka/kernel_contract.hpp"

namespace nano::hcp::foundation {

using specialize::PlanPhase;
enum class Op { MatVec, Dense, Moe, DsaScore, GdnStep };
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
  std::optional<uka::kernel::Arithmetic> arithmetic{};
  bool operator==(const Contract &) const = default;

  bool valid() const {
    using uka::kernel::Profile;
    // Fixed launch bindings can predate arithmetic profiles. A tagged
    // binding always requires a recognized profile and hardware parity.
    const bool projection = (op == Op::MatVec || op == Op::Dense) &&
                            encoding.quant == QuantFormat::Exl3Int8;
    const bool covered =
        precision == Precision::StrictLossless &&
        (projection || op == Op::DsaScore || op == Op::GdnStep);
    if (arithmetic) {
      if (!covered)
        return false;
      const auto expected = op == Op::DsaScore  ? Profile::DsaScore
                            : op == Op::GdnStep ? Profile::GdnStep
                            : op == Op::MatVec  ? Profile::Exl3Gemv
                                                : Profile::Exl3Prefill;
      if (arithmetic->profile != expected ||
          !uka::kernel::registered(*arithmetic) ||
          (projection && (layout != Layout::Exl3Trellis ||
                          (op == Op::Dense) != (phase == PlanPhase::Prefill))))
        return false;
    } else if (op == Op::DsaScore || op == Op::GdnStep) {
      return false;
    }
    return op >= Op::MatVec && op <= Op::GdnStep &&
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
  std::optional<uka::kernel::Parity> parity{};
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
    if (k.contract.arithmetic &&
        (!k.parity ||
         !k.parity->verified(k.id, k.contract.build, k.contract.reference)))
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

// Strict autotuning is a separate catalog. Never infer a profile from a
// legacy launch binding or fall back to a different arithmetic contract.
// Empty results leave the existing reference dispatch in place.
class StrictTuningRegistry {
  Registry verified_;

public:
  bool add(const Kernel &k) {
    return k.contract.arithmetic && verified_.add(k);
  }

  std::vector<uint64_t> candidates(const Contract &required,
                                   const View &weights, bool io_alias) const {
    if (!required.arithmetic || !required.valid())
      return {};
    return verified_.candidates(required, weights, io_alias);
  }
};

} // namespace nano::hcp::foundation
