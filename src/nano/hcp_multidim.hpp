// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp_specialize.hpp"
#include <span>

namespace nano::hcp::multidim {

using specialize::PlanPhase;
using specialize::QuantFormat;

// The validated mailbox is the only path where both cards consume a
// single dynamic placement. Other shapes keep the established schedule.
constexpr bool can_balance(int rows, bool dual, bool mailbox, bool checked) {
  return rows == max_rows && dual && mailbox && checked;
}

// Inclusive upper bounds. Short covers positive contexts through 1K.
enum class Bucket : uint32_t {
  Short = 1024,
  K2 = 2048,
  K32 = 32768,
  K128 = 131072,
  K262 = 262144,
  M1 = 1048576
};

constexpr std::optional<Bucket> bucket(uint32_t ctx) {
  if (ctx)
    for (auto b : {Bucket::Short, Bucket::K2, Bucket::K32, Bucket::K128,
                   Bucket::K262, Bucket::M1})
      if (ctx <= uint32_t(b))
        return b;
  return std::nullopt;
}

// One homogeneous subplan. The adapter changes topology for any shape,
// layout or graph change, residency for allocation changes, and generation
// for changes to the immutable candidate catalog or verified capabilities.
struct Signature {
  specialize::Signature base{};
  uint64_t topology = 0;
  uint64_t generation = 0;
  uint32_t context_limit = 0;
  Device weights = Device::Host;
  Device kv = Device::Host;
  bool operator==(const Signature &) const = default;
};

// Total exposed ns for the subplan's weight read, KV read and KV write.
// Absent direction means no legal route. Zero is valid for hidden transfers.
struct Traffic {
  std::optional<double> weights, read, write;
  bool operator==(const Traffic &) const = default;
};
using Fabric = std::array<std::array<Traffic, 3>, 3>;

struct PerfKey {
  Signature validity{};
  Fabric links{}; // [source][destination]
  uint32_t load_class = 0;
  bool operator==(const PerfKey &) const = default;
};

struct Input {
  Signature signature{};
  uint32_t ctx = 0;
  Fabric links{};
  uint32_t load_class = 0;
};

inline std::optional<PerfKey> key(const Input &in) {
  auto s = in.signature;
  auto &b = s.base;
  const auto cls = bucket(in.ctx);
  auto device = [](Device d) {
    return d >= Device::R9700 && d <= Device::Host;
  };
  // The architecture tuple is ordered, so "some architecture is known" is the
  // disjunction of its slots rather than a bitmask. The plan ABI is part of the
  // key because a subplan bound under one ABI cannot be replayed under another.
  const bool known_arch = b.arch[0] || b.arch[1] || b.arch[2];
  if (!cls || in.ctx > s.context_limit || !s.topology || !s.generation ||
      !device(s.weights) || !device(s.kv) || !b.residency || !known_arch ||
      !b.plan_abi || !b.layers || b.layers > specialize::max_layers ||
      b.model < Model::MXFP4 || b.model > Model::Glimmer ||
      b.quant != specialize::quant_of(b.model))
    return std::nullopt;
  // DFlash-2 draft widths 1/3/7/15 verify as 2/4/8/16 rows; the wider two
  // are Glimmer's, not the four-row mailbox the older contract described.
  if (!((b.phase == PlanPhase::Decode && b.rows == 1) ||
        (b.phase == PlanPhase::Verify &&
         (b.rows == 2 || b.rows == 4 || b.rows == 8 || b.rows == 16)) ||
        (b.phase == PlanPhase::Prefill && b.rows > 0)))
    return std::nullopt;
  for (const auto &row : in.links)
    for (const auto &t : row)
      for (auto ns : {t.weights, t.read, t.write})
        if (ns && (!std::isfinite(*ns) || *ns < 0))
          return std::nullopt;
  b.ctx_class = uint32_t(*cls);
  return PerfKey{s, in.links, in.load_class};
}

// Host-submitted single-device variants only. Verification covers the
// entire bucket up to context_limit, including capacity and kernel ABI.
struct Subplan {
  uint64_t id = 0;
  Signature bound{};
  ExecutionPlan plan{};
  bool verified = false;
  double compute_ns = 0;
};

enum class Change { Rebuild, Rerank, Reuse };
struct Choice {
  uint64_t id; // zero: keep the caller's baseline
  double ns;
};

// The three-way decision between two keys, so an adapter that caches its own
// binding reaches the same answer the cache would. Validity decides
// admissibility; the perf key only re-ranks, so a measurement never invalidates
// a plan.
inline Change change(const PerfKey &now, const PerfKey &before) {
  if (now.validity != before.validity)
    return Change::Rebuild;
  return now == before ? Change::Reuse : Change::Rerank;
}

// One entry per adapter. No pointers into the plan catalog survive a bind.
class Cache {
public:
  Change change(const Input &in) const {
    auto k = key(in);
    if (!k || !last_)
      return Change::Rebuild;
    return multidim::change(*k, *last_);
  }

  void invalidate() { last_.reset(); }

  std::optional<Choice> lookup(const Input &in) const {
    if (change(in) != Change::Reuse)
      return std::nullopt;
    return best_;
  }

  Choice bind(const Input &in, std::span<const Subplan> variants) {
    invalidate();
    auto k = key(in);
    if (!k)
      return {};
    Choice winner{};
    for (const auto &c : variants) {
      auto ns = estimate(*k, c);
      if (ns && (!winner.id || *ns < winner.ns ||
                 (*ns == winner.ns && c.id < winner.id)))
        winner = {c.id, *ns};
    }
    if (winner.id) {
      // The adapter must be able to resolve the winner unambiguously.
      if (std::count_if(variants.begin(), variants.end(),
                        [&](const Subplan &c) { return c.id == winner.id; }) !=
          1)
        return {};
      last_ = *k;
      best_ = winner;
    }
    return winner;
  }

private:
  static std::optional<double> estimate(const PerfKey &k, const Subplan &c) {
    const auto &s = k.validity;
    if (!c.id || !c.verified || c.bound != s || !c.plan.valid() ||
        c.plan.model != s.base.model || uint32_t(c.plan.rows) != s.base.rows ||
        !(c.compute_ns > 0) || !std::isfinite(c.compute_ns))
      return std::nullopt;
    const auto run = c.plan.steps.front().device;
    if (run == Device::Host)
      return std::nullopt;
    for (const auto &step : c.plan.steps)
      if (step.device != run)
        return std::nullopt;
    double ns = c.compute_ns;
    if (s.weights != run) {
      auto cost = k.links[size_t(s.weights)][size_t(run)].weights;
      if (!cost)
        return std::nullopt;
      ns += *cost;
    }
    if (s.kv != run) {
      auto read = k.links[size_t(s.kv)][size_t(run)].read;
      auto write = k.links[size_t(run)][size_t(s.kv)].write;
      if (!read || !write)
        return std::nullopt;
      ns += *read + *write;
    }
    if (!std::isfinite(ns))
      return std::nullopt;
    return ns;
  }

  std::optional<PerfKey> last_;
  Choice best_{};
};

} // namespace nano::hcp::multidim
