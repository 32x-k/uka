// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

// U1/S2: typed, verifiable executable subplans.
//
// hcp_specialize.hpp answers "which placement would the cost model build?".
// This header turns the answer into something the runtime can *execute*: a
// subplan carries the plan ABI it was built for, the validity signature it was
// derived from, the placement it assumes, and the execution policy (descriptor
// residency, folded matvec, and which card runs the routed experts). Selecting
// a subplan is therefore a decision the model can be held to, not a log line:
//
//   * `select()` builds every legal variant for the live shape, rejects the
//     ones the facts do not support with a reason, and picks the cheapest
//     survivor per plane. It never invents a variant the runtime cannot run.
//   * `validate()` is the fail-closed gate the execution path calls before it
//     uses a subplan. A stale allocation epoch, a reordered device pair, a
//     shrunken descriptor pool or a placement that moved all reject the plan,
//     and the caller falls back to the existing safe path, which is lossless by
//     construction (it is the same launches the runtime ran before U1 existed).
//   * `Trace` counts what actually happened (executions, fallbacks, variant
//     switches, descriptor uploads/reuses/scratch) so a run reports the path it
//     took instead of the path the planner intended.
//
// The distinction between validity and cost is deliberate: the validity
// signature decides admissibility, while the performance key (link class,
// active context class) only re-ranks variants that stay valid. Re-keying on a
// measurement never invalidates a plan, and a plan is never regenerated per
// token: a shape is specialised once, and an epoch boundary only re-validates
// the variants that already exist.
#include "hcp_specialize.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace nano::hcp::exec {

inline constexpr size_t npos = specialize::npos;

// Where the job descriptors live for a pass.
enum class DescriptorPolicy : uint8_t { SharedScratch, Resident };
// Which decode spelling the kernels run: three launches, or the output
// Hadamard folded into the matvec (R3).
enum class KernelVariant : uint8_t { Unfused, FoldOutput };
// Who decides the routed experts: the host (the existing path) or the device
// router (the uka-hcp plane).
enum class Plane : uint8_t { Host, DeviceRoute };

constexpr std::string_view descriptor_name(DescriptorPolicy policy) {
  return policy == DescriptorPolicy::Resident ? "resident" : "scratch";
}
constexpr std::string_view kernel_name(KernelVariant kernel) {
  return kernel == KernelVariant::FoldOutput ? "fold" : "unfused";
}
constexpr std::string_view plane_name(Plane plane) {
  return plane == Plane::DeviceRoute ? "route" : "host";
}

// Why a subplan was not admissible. These are runtime facts, not cost opinions:
// every one of them means the plan cannot be executed as written.
enum class Reject : uint8_t {
  None,
  Shape,      // rows/phase/plan shape disagree with the live pass
  Abi,        // the plan ABI or the model/quantization changed
  Runtime,    // device order, context capacity or layer graph changed
  Placement,  // the weights moved; the plan describes a layout that is gone
  Descriptors, // the descriptor pool no longer holds the slot range
  Vram,       // the plan does not fit the live budget
  PlaneUnavailable, // the device router is not admitted for this shape
  Kernel,     // no verified implementation of the spelling this shape needs
  Layout,     // the payload the pass has to hand over is not a legal binding
  Unsupported, // the cost model has no admissible variant for this shape
};

constexpr std::string_view reject_name(Reject reason) {
  switch (reason) {
  case Reject::None: return "none";
  case Reject::Shape: return "shape";
  case Reject::Abi: return "abi";
  case Reject::Runtime: return "runtime";
  case Reject::Placement: return "placement";
  case Reject::Descriptors: return "descriptors";
  case Reject::Vram: return "vram";
  case Reject::PlaneUnavailable: return "plane-unavailable";
  case Reject::Kernel: return "kernel";
  case Reject::Layout: return "layout";
  case Reject::Unsupported: return "unsupported";
  }
  return "unknown";
}

// What the runtime looks like right now. Every field is measured or known from
// an allocation, never assumed: the subplan is checked against this, and the
// signature is recomputed from it rather than trusted from the planner.
struct RuntimeFacts {
  Model model = Model::Exl3Int8;
  specialize::QuantFormat quant = specialize::QuantFormat::Exl3Int8;
  uint32_t plan_abi = 1;
  Workload workload = Workload::Plain;
  uint32_t rows = 1;
  std::array<uint32_t, 3> arch{};   // ordered: R9700, 8060S, host
  std::array<uint32_t, 3> queues{};
  std::array<uint64_t, 3> usable_bytes{};
  std::array<uint64_t, 3> reserved_bytes{}; // live outside the plan
  uint32_t ctx = 0;           // sequence length the pass will read
  uint32_t ctx_capacity = 0;  // KV capacity that was allocated
  uint32_t layers = 0;
  uint64_t residency = 0;     // hash of the placement that was actually built
  uint64_t allocation_epoch = 1; // bumped whenever device pointers move
  bool descriptor_fits = false;
  size_t descriptor_slots = 0;
  size_t descriptor_stride = 0;
  bool route_admissible = false; // the control plane admitted this shape
  bool descriptor_resident = true; // the runtime's measured default
  bool kernel_fold = false;        // the runtime's measured default
  // S7: the catalog entry each kernel spelling resolves to for this shape, or
  // zero when the verified catalog holds none. This header does not know what a
  // kernel is; it only refuses to execute a spelling that has no verified
  // implementation behind it, which is what makes the catalog a gate instead of
  // a log line.
  uint64_t kernel_unfused_id = 0;
  uint64_t kernel_fold_id = 0;
  // S8: whether the payload this pass hands to the peer is a legal binding of
  // the views the runtime actually holds, and how many bytes the plan needs to
  // move for it. A pass that crosses no device leaves both at their defaults.
  bool layout_ok = true;
  uint64_t layout_bytes = 0;
};

struct Subplan {
  uint64_t id = 0;
  std::string_view name;
  specialize::Signature validity{};
  specialize::PerfKey key{};
  specialize::PlanPhase phase = specialize::PlanPhase::Decode;
  uint32_t rows = 1;
  uint64_t residency = 0;
  ExecutionPlan plan{};
  DescriptorPolicy descriptor = DescriptorPolicy::Resident;
  KernelVariant kernel = KernelVariant::Unfused;
  Plane plane = Plane::Host;
  uint32_t features = specialize::NoFeature;
  // S7: the verified implementation this subplan launches.
  uint64_t kernel_id = 0;
  specialize::Estimate est{};
  std::optional<Reject> rejection;

  bool valid() const {
    return !rejection && plan.valid() && kernel_id != 0;
  }
};

// The counters a run reports. `executed` counts passes that used a bound
// subplan; `fallbacks` counts passes that had to keep the safe path because the
// bound subplan did not validate (or none existed).
struct Trace {
  uint32_t selected = 0;
  uint32_t executed = 0;
  uint32_t fallbacks = 0;
  uint32_t switches = 0;
  uint32_t passes = 0;
  uint64_t descriptor_uploads = 0;
  uint64_t descriptor_reuses = 0;
  uint64_t descriptor_scratch = 0;

  void note_executed() { ++executed; }
  void note_fallback() { ++fallbacks; }
  std::string summary() const;
};

inline std::string Trace::summary() const {
  std::string s = "exec sel=" + std::to_string(selected) +
                  " run=" + std::to_string(executed) +
                  " fb=" + std::to_string(fallbacks) +
                  " sw=" + std::to_string(switches) +
                  " desc=" + std::to_string(descriptor_uploads) + "/" +
                  std::to_string(descriptor_reuses) + "/" +
                  std::to_string(descriptor_scratch);
  return s;
}

struct Selection {
  std::vector<Subplan> candidates;
  size_t host = npos;
  size_t route = npos;
  // S7/S8: the implementation the last bind resolved and the payload it
  // validated. A refusal is counted where it happened, so the run can say the
  // catalog or the layout was the reason the dispatched plane was not taken.
  uint64_t kernel_bound = 0;
  uint32_t kernel_rejects = 0;
  uint32_t layout_rejects = 0;
  uint64_t layout_bytes = 0;
  size_t selected = npos; // the default plane's winner
  Reject failure = Reject::None;

  const Subplan *bound(Plane plane) const {
    const size_t index = plane == Plane::DeviceRoute ? route : host;
    return index == npos ? nullptr : &candidates[index];
  }
  bool ok(Plane plane) const {
    const Subplan *plan = bound(plane);
    return plan != nullptr && plan->valid();
  }
  std::string describe() const {
    std::string s = "cand=" + std::to_string(candidates.size());
    const Subplan *h = bound(Plane::Host);
    const Subplan *r = bound(Plane::DeviceRoute);
    s += " host=";
    s += h ? std::string(h->name) + "/" + std::string(descriptor_name(h->descriptor)) +
                 "/" + std::string(kernel_name(h->kernel))
           : std::string("none");
    s += " route=";
    s += r ? std::string(r->name) + "/" + std::string(descriptor_name(r->descriptor)) +
                 "/" + std::string(kernel_name(r->kernel))
           : std::string("none");
    if (failure != Reject::None)
      s += std::string(" fail=") + std::string(reject_name(failure));
    return s;
  }
};

namespace impl {

inline specialize::Signature live_signature(const RuntimeFacts &facts) {
  specialize::Signature sig;
  sig.model = facts.model;
  sig.quant = facts.quant;
  sig.arch = facts.arch;
  sig.plan_abi = facts.plan_abi;
  sig.phase = specialize::plan_phase(facts.workload);
  sig.rows = facts.rows;
  sig.ctx_class = specialize::impl::ctx_class(facts.ctx_capacity
                                                  ? facts.ctx_capacity
                                                  : facts.ctx);
  sig.layers = facts.layers;
  sig.residency = facts.residency;
  return sig;
}

inline bool fits_vram(const specialize::Estimate &est,
                      const RuntimeFacts &facts) {
  for (size_t d = 0; d < 3; ++d)
    if (est.vram[d] && est.vram[d] + facts.reserved_bytes[d] >
                           facts.usable_bytes[d])
      return false;
  return true;
}

inline uint64_t subplan_id(std::string_view name, Plane plane,
                           DescriptorPolicy descriptor, KernelVariant kernel) {
  uint64_t hash = 0xcbf29ce484222325ull;
  for (char c : name)
    hash = specialize::impl::fnv1a(hash, uint8_t(c));
  hash = specialize::impl::fnv1a(hash, uint64_t(plane));
  hash = specialize::impl::fnv1a(hash, uint64_t(descriptor));
  hash = specialize::impl::fnv1a(hash, uint64_t(kernel));
  return hash;
}

} // namespace impl

// The fail-closed gate. Every check is a fact the runtime can observe; a
// subplan that fails any of them is not executed, and the caller keeps the
// existing safe path instead of running a plan that describes a different
// machine.
inline std::optional<Reject> validate(const Subplan &plan,
                                      const RuntimeFacts &facts) {
  if (plan.rows != facts.rows ||
      plan.phase != specialize::plan_phase(facts.workload))
    return Reject::Shape;
  if (!plan.plan.valid())
    return Reject::Shape;
  if (plan.validity.model != facts.model ||
      plan.validity.quant != facts.quant ||
      plan.validity.plan_abi != facts.plan_abi)
    return Reject::Abi;
  // Placement first: a moved layout is the most common reason a cached plan is
  // stale, and naming it is more useful than the generic signature mismatch it
  // would otherwise show up as.
  if (plan.residency != facts.residency)
    return Reject::Placement;
  if (plan.validity != impl::live_signature(facts))
    return Reject::Runtime;
  if (plan.plane == Plane::DeviceRoute) {
    if (!facts.route_admissible)
      return Reject::PlaneUnavailable;
    // A dispatched layer is a Plain row or a Verify block; a prefill batch has
    // no plan on the device router.
    if (facts.rows != 1 && facts.rows != 2 && facts.rows != 4)
      return Reject::PlaneUnavailable;
  }
  if (plan.descriptor == DescriptorPolicy::Resident &&
      !facts.descriptor_fits)
    return Reject::Descriptors;
  // S7/S8: the spelling has to have a verified implementation, and a pass that
  // crosses to the peer has to have a legal binding for the payload. Both are
  // re-checked here because a catalog or a view can change under a cached plan.
  if (!plan.kernel_id)
    return Reject::Kernel;
  if (plan.plane == Plane::DeviceRoute && !facts.layout_ok)
    return Reject::Layout;
  if (!impl::fits_vram(plan.est, facts))
    return Reject::Vram;
  return std::nullopt;
}

// Build every legal executable variant for the live shape and pick the cheapest
// survivor for each plane. The request must describe the same runtime as
// `facts`; when it does not, no variant is offered and the caller stays on the
// safe path.
inline Selection select(const specialize::Request &request,
                        const RuntimeFacts &facts) {
  Selection out;
  const auto specialized = specialize_plan(request);
  if (!specialized.ok) {
    out.failure = Reject::Unsupported;
    return out;
  }
  // The planner's signature carries the residency of the layout *it* would
  // build; the subplan has to carry the residency of the layout that exists.
  // Everything else about the machine has to match exactly.
  auto live = impl::live_signature(facts);
  auto described = specialized.signature;
  described.residency = facts.residency;
  if (!(live == described)) {
    out.failure = Reject::Runtime;
    return out;
  }
  // The subplan has to describe the placement the runtime actually built. The
  // cost model evaluates several; the one whose residency hash matches is the
  // only one that may be executed.
  size_t match = npos;
  for (size_t i = 0; i < specialized.candidates.size(); ++i) {
    const auto &candidate = specialized.candidates[i];
    if (candidate.features != specialize::NoFeature)
      continue;
    if (specialize::impl::residency_hash(candidate.layer_device,
                                         candidate.cold_device) ==
        facts.residency) {
      match = i;
      break;
    }
  }
  if (match == npos) {
    out.failure = Reject::Placement;
    return out;
  }
  const auto &layout = specialized.candidates[match];

  // The two defaults the runtime was measured at, and the alternative for each.
  // A variant is offered even when it loses, so the trace can say it was
  // considered and why it was not taken.
  static constexpr std::array<DescriptorPolicy, 2> descriptors{
      DescriptorPolicy::Resident, DescriptorPolicy::SharedScratch};
  static constexpr std::array<KernelVariant, 2> kernels{
      KernelVariant::Unfused, KernelVariant::FoldOutput};
  static constexpr std::array<Plane, 2> planes{Plane::Host, Plane::DeviceRoute};

  for (Plane plane : planes) {
    for (DescriptorPolicy descriptor : descriptors) {
      for (KernelVariant kernel : kernels) {
        uint32_t features = specialize::NoFeature;
        if (descriptor == DescriptorPolicy::Resident)
          features |= specialize::ResidentDescriptors;
        if (kernel == KernelVariant::FoldOutput)
          features |= specialize::KernelFusion;
        Subplan plan;
        plan.name = layout.name;
        plan.validity = live;
        // The performance key reuses the planner's link/load classes and adds
        // the active context: it ranks variants but never admits one.
        plan.key = specialized.key;
        plan.key.validity = live;
        plan.key.ctx_active_class =
            specialize::impl::ctx_class(facts.ctx ? facts.ctx : facts.ctx_capacity);
        plan.phase = specialized.signature.phase;
        plan.rows = facts.rows;
        plan.residency = facts.residency;
        plan.plan = layout.plan;
        plan.descriptor = descriptor;
        plan.kernel = kernel;
        plan.plane = plane;
        plan.features = features;
        plan.est =
            specialize::impl::estimate(request, layout.layer_device,
                                       layout.cold_device, features);
        plan.id = impl::subplan_id(plan.name, plane, descriptor, kernel);
        // The spelling this variant launches, resolved by the caller from the
        // verified catalog. Zero means the build has no implementation of it
        // for this shape, so the variant is not executable at all.
        plan.kernel_id = kernel == KernelVariant::FoldOutput
                             ? facts.kernel_fold_id
                             : facts.kernel_unfused_id;
        if (!specialize::impl::feature_supported(features, request,
                                                 layout.layer_device)) {
          plan.rejection = Reject::Shape;
        } else if (!plan.kernel_id) {
          plan.rejection = Reject::Kernel;
        } else if (plane == Plane::DeviceRoute && !facts.layout_ok) {
          plan.rejection = Reject::Layout;
        } else if (auto reason = validate(plan, facts)) {
          plan.rejection = reason;
        }
        out.candidates.push_back(std::move(plan));
      }
    }
  }

  // One winner per plane: the lowest exposed critical path, then the resident
  // spelling, then the unfolded one, then the name. The order is total, so two
  // runs of the same facts select the same subplan.
  auto choose = [&](Plane plane) {
    size_t best = npos;
    double best_ns = 0;
    for (size_t i = 0; i < out.candidates.size(); ++i) {
      const auto &candidate = out.candidates[i];
      if (candidate.plane != plane || candidate.rejection)
        continue;
      const bool better =
          best == npos || candidate.est.critical_ns < best_ns ||
          (candidate.est.critical_ns == best_ns &&
           (candidate.descriptor == DescriptorPolicy::Resident) >
               (out.candidates[best].descriptor ==
                DescriptorPolicy::Resident)) ||
          (candidate.est.critical_ns == best_ns &&
           candidate.descriptor == out.candidates[best].descriptor &&
           (candidate.kernel == KernelVariant::Unfused) >
               (out.candidates[best].kernel == KernelVariant::Unfused));
      if (better) {
        best = i;
        best_ns = candidate.est.critical_ns;
      }
    }
    return best;
  };
  out.host = choose(Plane::Host);
  out.route = choose(Plane::DeviceRoute);
  if (out.route == npos) {
    // The device router is the plane U1 exists for. When it has no survivor,
    // name the reason it was refused, so the run says why the dispatched path
    // is unavailable instead of only that it fell back.
    out.failure = Reject::Unsupported;
    for (const auto &candidate : out.candidates)
      if (candidate.plane == Plane::DeviceRoute && candidate.rejection) {
        out.failure = *candidate.rejection;
        break;
      }
  }
  out.selected = out.host != npos ? out.host : out.route;
  return out;
}

} // namespace nano::hcp::exec
