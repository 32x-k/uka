#pragma once

#include "native_direct_bind.hpp"

namespace uka::amd::direct {

// Queue commands only. A wait imports a dependency into the next operation
// on that queue; it must never block the host. Signal publishes the preceding
// operation's completion. Sinks must consume arguments synchronously and
// keep the underlying resources pinned per the N1 ownership contract.
struct DirectSink {
  virtual ~DirectSink() = default;
  virtual bool dispatch(const Dispatch &) = 0;
  virtual bool copy(const Copy &) = 0;
  virtual bool signal(const Queue &, Fence) = 0;
  virtual bool wait(const Queue &, Fence) = 0;
};

// Only Rejected permits immediate fallback. On SinkFailure even the failing
// command may have been issued: stop, quarantine and retire before recovery.
enum class Issue { Rejected, SinkFailure, Submitted };

// N1 returns a bool, not a durable capability. Revalidate the entire binding
// under the caller's producer lock immediately before the first sink call.
// Plan, spans and live facts must remain immutable through submission.
template <class Context>
[[nodiscard]] Issue
execute_direct(const u1::Subplan &plan, const u1::RuntimeFacts &facts,
               const s::Registry &registry, const Binding &binding,
               const Context &ctx, DirectSink &sink) {
  if (!bind_direct(plan, facts, registry, binding, ctx))
    return Issue::Rejected;

  // N1 proves submission order is topological. Scan the small fixed edge
  // list without allocating a second graph. One signal can serve many waits.
  for (size_t i = 0; i < binding.operations.size(); ++i) {
    const auto &op = binding.operations[i];
    const Queue queue =
        std::visit([](const auto &v) -> Queue { return v.queue; }, op);
    for (const auto &dep : binding.dependencies)
      if (dep.wait == i && !sink.wait(queue, dep.slot))
        return Issue::SinkFailure;
    const auto *dispatch = std::get_if<Dispatch>(&op);
    if (!(dispatch ? sink.dispatch(*dispatch) : sink.copy(std::get<Copy>(op))))
      return Issue::SinkFailure;
    for (const auto &dep : binding.dependencies)
      if (dep.signal == i) {
        if (!sink.signal(queue, dep.slot))
          return Issue::SinkFailure;
        break;
      }
  }
  return Issue::Submitted;
}

// Own the arrays, never a self-referential span. Preserve the original
// selection identity even when live facts change between build and issue.
template <size_t Ops, size_t Edges> struct DirectProgram {
  uint64_t plan_id, allocation_epoch;
  s::Ticket ticket;
  std::array<Operation, Ops> operations;
  std::array<FenceDep, Edges> dependencies;

  Binding binding() const & {
    return {plan_id, allocation_epoch, ticket, operations, dependencies};
  }
  Binding binding() const && = delete;
};

// N2: a single physical compute FIFO supplies all ordering.
template <size_t N>
[[nodiscard]] std::optional<DirectProgram<N, 0>>
build_chain(uint64_t plan_id, uint64_t epoch, s::Ticket ticket,
            const std::array<Dispatch, N> &chain) {
  static_assert(N > 0);
  DirectProgram<N, 0> program{plan_id, epoch, ticket, {}, {}};
  for (size_t i = 0; i < N; ++i) {
    if (chain[i].queue != chain.front().queue)
      return {};
    program.operations[i] = chain[i];
  }
  return program;
}

// N4: routing is complete and input is ready at entry. Combine accumulates
// the returned cold contribution into hot.output. As for every dispatch,
// ctx.launch must attest the exact step-specific ABI and argument bindings.
struct MoeSection {
  Dispatch hot, cold, combine;
  Sdma distribute, collect;
  Fence input_ready, cold_done, result_ready;
};

[[nodiscard]] inline std::optional<DirectProgram<5, 3>>
build_moe(uint64_t plan_id, uint64_t epoch, s::Ticket ticket,
          const MoeSection &m) {
  const auto &h = m.hot;
  const auto &c = m.cold;
  const auto &join = m.combine;
  const auto primary = h.queue.owner, peer = c.queue.owner;
  if (primary.device != Device::R9700 || peer.device != Device::Igpu ||
      join.queue != h.queue || h.input.owner != primary ||
      h.output.owner != primary || c.input.owner != peer ||
      c.output.owner != peer || join.input.owner != primary ||
      join.output != h.output || h.contract.op != s::Op::Moe ||
      c.contract.op != s::Op::Moe || join.contract.op != s::Op::Moe)
    return {};

  // Submit distribution first. Hot and cold have no edge between them.
  // The hot -> combine edge is FIFO; only the cold path needs fences.
  const Copy send{m.distribute, h.input, c.input,
                  h.input.view.payload().value_or(0)};
  const Copy receive{m.collect, c.output, join.input,
                     c.output.view.payload().value_or(0)};
  return DirectProgram<5, 3>{
      plan_id,
      epoch,
      ticket,
      {send, h, c, receive, join},
      {{{0, 2, m.input_ready}, {2, 3, m.cold_done}, {3, 4, m.result_ready}}}};
}
} // namespace uka::amd::direct
