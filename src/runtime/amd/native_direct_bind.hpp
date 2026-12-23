#pragma once

#include "../../nano/hcp_exec.hpp"
#include "../../nano/hcp_op_registry.hpp"
#include "../../nano/hcp_state_tx.hpp"
#include "native.hpp"
#include <algorithm>
#include <variant>

namespace uka::amd::direct {
namespace u1 = nano::hcp::exec;
namespace s = nano::hcp::foundation;
using nano::hcp::Device;

// Non-owning keys into the existing context. IDs are unique per resource type
// across devices. Replacing a VM or reusing a slot changes its generation.
struct Owner {
  Device device;
  uint64_t context, epoch;
  bool operator==(const Owner &) const = default;
};
template <class T> struct Handle {
  Owner owner;
  uint64_t id, epoch;
  bool operator==(const Handle &) const = default;
};
using Compute = Handle<NativeQueue>;
using Sdma = Handle<NativeSdmaQueue>;
using Fence = Handle<NativeFence>;
using Queue = std::variant<Compute, Sdma>;

struct Buffer {
  Owner owner;
  s::View view;
  MemoryDomain domain;
  bool operator==(const Buffer &) const = default;
};

// Live facts from the allocator, including the devices whose VMs map the
// entire allocation. A VA alone never identifies an allocation.
struct Memory {
  Owner owner;
  s::Allocation allocation;
  MemoryDomain domain;
  uint64_t va;
  std::array<bool, 2> mapped;
  bool retired;
};

struct Dispatch {
  Compute queue;
  size_t step;
  uint64_t kernel;
  s::Contract contract;
  Buffer weights, input, output;
};
struct Copy {
  Sdma queue;
  Buffer source, destination;
  uint64_t bytes;
};
using Operation = std::variant<Dispatch, Copy>;

// A fresh output slot for published_fence()/copy(), consumed via
// submit_after_bytes()/copy(). No pre-existing completion is imported.
struct FenceDep {
  size_t signal, wait;
  Fence slot;
};

struct Binding {
  uint64_t plan_id, allocation_epoch;
  s::Ticket ticket;
  std::span<const Operation> operations;
  std::span<const FenceDep> dependencies;
};

inline bool gpu(Device d) { return d == Device::R9700 || d == Device::Igpu; }

// Context is the serialized shim/native owner, not a second registry.
// current() checks a non-aborted StateTx ticket. acquire is external: hold
// exclusive producer rights from lookup through issuance, pin all referenced
// resources until consumer retirement, and rebind on any generation change.
// ready(handle) checks exact identity/generation and drained publication,
// dependencies and references. launch() verifies the existing per-step image,
// geometry, arguments and views (the peer has its own registry ID). transfer()
// and visible() attest the exact path and producer -> consumer visibility.
// All lookups are read-only. No partial submission or state changes on failure.
template <class Context>
[[nodiscard]] bool
bind_direct(const u1::Subplan &plan, const u1::RuntimeFacts &facts,
            const s::Registry &registry, const Binding &b, const Context &ctx,
            const char **why = nullptr) {
  // `why` names the fact that refused the binding. It is a diagnostic only: a
  // caller that passes nothing gets the same boolean answer.
  const auto bad = [why](const char *w) {
    if (why) *why = w;
    return false;
  };
  const auto ops = b.operations;
  const auto &steps = plan.plan.steps;
  const bool fold = plan.kernel == u1::KernelVariant::FoldOutput;
  if (!b.plan_id || b.plan_id != plan.id || !plan.valid() ||
      u1::validate(plan, facts) || !facts.layout_ok ||
      (plan.plane != u1::Plane::Host && plan.plane != u1::Plane::DeviceRoute) ||
      (plan.descriptor != u1::DescriptorPolicy::Resident &&
       plan.descriptor != u1::DescriptorPolicy::SharedScratch) ||
      plan.plan.model != facts.model ||
      uint32_t(plan.plan.rows) != facts.rows ||
      (!fold && plan.kernel != u1::KernelVariant::Unfused) ||
      plan.kernel_id !=
          (fold ? facts.kernel_fold_id : facts.kernel_unfused_id) ||
      !b.allocation_epoch || b.allocation_epoch != facts.allocation_epoch ||
      !b.ticket.session || !b.ticket.epoch || !ctx.current(b.ticket) ||
      ops.empty())
    return bad("plan id, validity or epoch");
  for (size_t i = 0; i < facts.usable_bytes.size(); ++i)
    if (facts.reserved_bytes[i] > facts.usable_bytes[i] ||
        plan.est.vram[i] > facts.usable_bytes[i] - facts.reserved_bytes[i])
      return bad("vram budget");

  auto owned = [&](Owner o) {
    return gpu(o.device) && o.context && o.epoch &&
           facts.arch[size_t(o.device)] ==
               (o.device == Device::R9700 ? 0x1201u : 0x1151u) &&
           ctx.device(o.device) == o;
  };
  auto ready = [&](auto h) {
    return owned(h.owner) && facts.queues[size_t(h.owner.device)] && h.id &&
           h.epoch && ctx.ready(h);
  };
  auto accessible = [&](const Buffer &buf, Device d) {
    const auto &a = buf.view.allocation;
    if (!owned(buf.owner) || a.device != buf.owner.device ||
        !buf.view.payload() || buf.domain < MemoryDomain::vram ||
        buf.domain > MemoryDomain::gtt)
      return bad("owner or memory fact");
    const Memory *m = ctx.memory(a.id);
    return m && m->retired && m->owner == buf.owner && m->allocation == a &&
           m->domain == buf.domain && m->mapped[size_t(a.device)] &&
           m->mapped[size_t(d)] && m->va && m->va % a.alignment == 0 &&
           a.bytes <= UINT64_MAX - m->va;
  };

  // Operation order is submission order. FIFO edges and every explicit
  // signal must point forward, so even a cycle through FIFO is impossible.
  std::vector<Queue> queues;
  std::vector<size_t> dispatches;
  uint64_t transferred = 0;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (auto *op = std::get_if<Dispatch>(&ops[i])) {
      const Device d = op->queue.owner.device;
      const auto &c = op->contract;
      if (!ready(op->queue) || op->step != dispatches.size() ||
          op->step >= steps.size() || steps[op->step].device != d ||
          !accessible(op->weights, d) || !accessible(op->input, d) ||
          !accessible(op->output, d) || c.phase != plan.phase ||
          c.mode != nano::hcp::ExecutionMode::HostDriven ||
          c.precision != s::Precision::StrictLossless ||
          c.encoding.quant != facts.quant || c.abi != facts.plan_abi ||
          c.arch !=
              (d == Device::R9700 ? s::Arch::gfx1201 : s::Arch::gfx1151) ||
          (d == Device::R9700 && op->kernel != plan.kernel_id))
        return bad("dispatch shape or access");
      const auto dst = op->output.view.allocation.id;
      if (dst == op->weights.view.allocation.id)
        return bad("dispatch output aliases weights");
      auto ids = registry.candidates(
          c, op->weights.view, fold || dst == op->input.view.allocation.id);
      if (std::find(ids.begin(), ids.end(), op->kernel) == ids.end() ||
          !ctx.launch(plan, *op))
        return bad("dispatch registry or launch");
      dispatches.push_back(i);
      queues.emplace_back(op->queue);
    } else {
      auto *copy = std::get_if<Copy>(&ops[i]);
      if (!copy || !ready(copy->queue))
        return bad("copy queue");
      auto d = copy->queue.owner.device;
      const auto &src = copy->source.view, &dst = copy->destination.view;
      auto cost = s::conversion(src, dst);
      // Native SDMA copy is contiguous, never copy inter-row padding.
      if (!accessible(copy->source, d) || !accessible(copy->destination, d) ||
          !cost || cost->kind != s::Conversion::Copy ||
          copy->bytes != cost->read_bytes ||
          (src.rows > 1 && (src.stride != copy->bytes / src.rows ||
                            dst.stride != copy->bytes / dst.rows)) ||
          cost->transfer_bytes > UINT64_MAX - transferred ||
          !ctx.transfer(*copy))
        return bad("copy shape or access");
      transferred += cost->transfer_bytes;
      queues.emplace_back(copy->queue);
    }
  }
  if (dispatches.size() != steps.size() || transferred != facts.layout_bytes)
    return bad("plan step count or layout bytes");

  // Small fixed subgraphs only. Propagate reachability through queue order
  // and the single dependency supported by each Native submit.
  const size_t none = ops.size();
  std::vector<size_t> fifo(ops.size(), none), waits(ops.size(), none);
  std::vector<uint64_t> signals(ops.size());
  for (size_t i = 0; i < ops.size(); ++i)
    for (size_t j = i; j-- > 0;)
      if (queues[i] == queues[j]) {
        fifo[i] = j;
        break;
      }
  for (const auto &[from, to, slot] : b.dependencies) {
    if (from >= to || to >= ops.size() || waits[to] != none || !ready(slot) ||
        queues[from] == queues[to] ||
        slot.owner !=
            std::visit([](auto q) { return q.owner; }, queues[from]) ||
        !ctx.visible(slot, queues[from], queues[to]))
      return bad("dependency");
    // A single published completion can fan out, but never re-signal.
    if (signals[from] != slot.id &&
        (signals[from] || std::ranges::find(signals, slot.id) != signals.end()))
      return bad("dependency re-signals a slot");
    signals[from] = slot.id;
    waits[to] = from;
  }
  auto access = [](const Operation &op) -> std::array<uint64_t, 3> {
    if (auto *p = std::get_if<Dispatch>(&op))
      return {p->weights.view.allocation.id, p->input.view.allocation.id,
              p->output.view.allocation.id};
    const auto &c = std::get<Copy>(op);
    return {0, c.source.view.allocation.id, c.destination.view.allocation.id};
  };
  // Walk backwards from each consumer. Both predecessors have smaller
  // indices, so a single pass suffices and scratch space is linear.
  std::vector<bool> ordered(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    std::fill(ordered.begin(), ordered.end(), false);
    ordered[i] = true;
    const auto current = access(ops[i]);
    for (size_t j = i + 1; j-- > 0;) {
      if (ordered[j]) {
        if (fifo[j] != none)
          ordered[fifo[j]] = true;
        if (waits[j] != none)
          ordered[waits[j]] = true;
      } else {
        // Conservatively serialize RAW, WAR and WAW even for subviews.
        const auto previous = access(ops[j]);
        if (std::ranges::find(current, previous[2]) != current.end() ||
            std::ranges::find(previous, current[2]) != previous.end())
          return bad("unordered write");
      }
    }
    if (auto *op = std::get_if<Dispatch>(&ops[i]))
      for (auto dep : steps[op->step].waits)
        if (!ordered[dispatches[dep]])
          return bad("unordered step wait");
  }
  return true;
}
} // namespace uka::amd::direct
