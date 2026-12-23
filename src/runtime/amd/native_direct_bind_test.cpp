#include "native_direct_bind.hpp"
#include <cstdio>
#include <cstdlib>

namespace {
using namespace uka::amd;
using namespace uka::amd::direct;
using nano::hcp::Layer;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

constexpr Owner hot{Device::R9700, 11, 2}, cold{Device::Igpu, 12, 3};
constexpr Compute primary{hot, 1, 4}, peer{cold, 2, 4};
constexpr Sdma outbound{hot, 3, 4}, inbound{cold, 4, 4};
constexpr s::Encoding encoding{s::QuantFormat::Exl3Int8, 1, 1, 1};
constexpr s::Contract contract(Owner o) {
  return {s::Op::Moe,
          o == hot ? s::Arch::gfx1201 : s::Arch::gfx1151,
          s::PlanPhase::Decode,
          s::Precision::StrictLossless,
          nano::hcp::ExecutionMode::HostDriven,
          encoding,
          s::Layout::Exl3Trellis,
          1,
          42,
          o == hot ? 100u : 101u};
}

struct Mock {
  std::array<Memory, 8> allocations{};
  s::Ticket active{1, 2};
  bool exclusive = true, published = true, visible_path = true,
       legal_copy = true;
  bool current(s::Ticket t) const { return t == active; }
  Owner device(Device d) const { return d == hot.device ? hot : cold; }
  bool ready(Compute q) const {
    return exclusive && published && (q == primary || q == peer);
  }
  bool ready(Sdma q) const {
    return exclusive && published && (q == outbound || q == inbound);
  }
  bool ready(Fence f) const {
    return f.id >= 1 && f.id <= 4 && f.epoch == 5 &&
           f.owner == (f.id <= 2 ? hot : cold);
  }
  const Memory *memory(uint64_t id) const {
    return id && id <= allocations.size() ? &allocations[id - 1] : nullptr;
  }
  bool launch(const u1::Subplan &, const Dispatch &op) const {
    return op.contract == contract(op.queue.owner) &&
           op.kernel == op.contract.reference &&
           op.input.view.layout == s::Layout::RowMajor &&
           op.output.view.layout == s::Layout::RowMajor;
  }
  bool transfer(const Copy &c) const {
    return legal_copy && c.queue.owner == c.source.owner;
  }
  bool visible(Fence, const Queue &, const Queue &) const {
    return visible_path;
  }
};

struct Fixture {
  Mock ctx;
  u1::RuntimeFacts facts;
  u1::Subplan plan;
  s::Registry registry;
  std::vector<Operation> ops;
  std::vector<FenceDep> deps;
  s::Ticket ticket = ctx.active;
  uint64_t epoch = 7;

  Buffer buffer(uint64_t id, Owner o, bool weights = false) {
    s::Allocation a{id, 8, 256, 64, o.device};
    ctx.allocations[id - 1] = {
        o, a, MemoryDomain::vram, id * 4096, {true, true}, true};
    return {o,
            {a, encoding,
             weights ? s::Layout::Exl3Trellis : s::Layout::RowMajor, 2, 64, 0,
             64},
            MemoryDomain::vram};
  }
  Fixture() {
    facts.arch = {0x1201, 0x1151, 0};
    facts.queues = {2, 2, 0};
    facts.residency = 8;
    facts.layers = 1;
    facts.descriptor_fits = true;
    facts.allocation_epoch = epoch;
    facts.kernel_unfused_id = 100;
    plan.id = 20;
    plan.residency = facts.residency;
    plan.validity = u1::impl::live_signature(facts);
    plan.kernel_id = facts.kernel_unfused_id;
    plan.plan = {facts.model, 1, {{Layer::Moe, hot.device, 0, {}}}};
    for (auto o : {hot, cold}) {
      auto c = contract(o);
      CHECK(
          registry.add({c.reference, c, 1, 4, 64, 64, false, s::Resources{}}));
    }
    ops.emplace_back(Dispatch{primary, 0, 100, contract(hot),
                              buffer(1, hot, true), buffer(2, hot),
                              buffer(3, hot)});
  }
  void send() {
    auto received = buffer(4, cold);
    ops.emplace_back(Copy{outbound, dispatch(0).output, received, 128});
    ops.emplace_back(Dispatch{peer, 1, 101, contract(cold),
                              buffer(5, cold, true), received,
                              buffer(6, cold)});
    deps = {{0, 1, {hot, 1, 5}}, {1, 2, {hot, 2, 5}}};
    plan.plan.steps.push_back({Layer::Moe, cold.device, 1, {0}});
    facts.layout_bytes = 128;
  }
  void join() {
    auto received = buffer(7, hot);
    ops.emplace_back(Copy{inbound, dispatch(2).output, received, 128});
    ops.emplace_back(Dispatch{primary, 2, 100, contract(hot),
                              dispatch(0).weights, received, buffer(8, hot)});
    deps.push_back({2, 3, {cold, 3, 5}});
    deps.push_back({3, 4, {cold, 4, 5}});
    plan.plan.steps.push_back({Layer::Moe, hot.device, 0, {0, 1}});
    facts.layout_bytes += 128;
  }
  Dispatch &dispatch(size_t i) { return std::get<Dispatch>(ops[i]); }
  Copy &copy() { return std::get<Copy>(ops[1]); }
  bool bind() const {
    return bind_direct(plan, facts, registry, {20, epoch, ticket, ops, deps},
                       ctx);
  }
};
} // namespace

int main() {
  Fixture f;
  CHECK(f.bind()); // N2
#define REJECT(change)                                                         \
  do {                                                                         \
    auto bad = f;                                                              \
    change;                                                                    \
    CHECK(!bad.bind());                                                        \
  } while (false)
  REJECT(++bad.plan.id);
  REJECT(++bad.epoch);
  REJECT(++bad.ticket.epoch);
  REJECT(++bad.dispatch(0).queue.owner.context);
  REJECT(++bad.dispatch(0).queue.owner.epoch);
  REJECT(++bad.dispatch(0).queue.epoch);
  REJECT(bad.ctx.exclusive = false);
  REJECT(bad.ctx.published = false);
  REJECT(bad.ctx.allocations[0].retired = false);
  REJECT(bad.ctx.allocations[0].owner = cold);
  REJECT(++bad.ctx.allocations[0].allocation.epoch);
  REJECT(bad.ctx.allocations[0].domain = MemoryDomain::gtt);
  REJECT(++bad.ctx.allocations[0].va);
  REJECT(bad.ctx.allocations[0].va = UINT64_MAX - 63);
  REJECT(bad.dispatch(0).weights.view.offset = 192);
  REJECT(bad.dispatch(0).weights.view.stride = UINT64_MAX);
  REJECT(bad.dispatch(0).weights.view.layout = s::Layout::RowMajor);
  REJECT(bad.dispatch(0).input.view.layout = s::Layout::Striped);
  REJECT(bad.dispatch(0).output = bad.dispatch(0).input);
  REJECT(bad.registry = {});
  REJECT(++bad.dispatch(0).kernel);
  REJECT(++bad.facts.kernel_unfused_id);
  REJECT(++bad.dispatch(0).contract.build);
  REJECT(bad.plan.plan.steps[0].device = cold.device);

  // Same-queue U1 waits need no imported fence.
  auto fifo = f;
  auto next = fifo.dispatch(0);
  next.step = 1;
  next.input = next.output;
  next.output = fifo.buffer(4, hot);
  fifo.ops.emplace_back(next);
  fifo.plan.plan.steps.push_back({Layer::Moe, hot.device, 0, {0}});
  CHECK(fifo.bind());

  f.send();
  CHECK(f.bind()); // N3
  REJECT(bad.deps.clear());
  REJECT(bad.deps.pop_back());
  REJECT(++bad.deps[0].slot.epoch);
  REJECT(bad.deps[0].slot.owner = cold);
  REJECT(bad.deps[1].slot = bad.deps[0].slot);
  REJECT(bad.deps[1].wait = 0);
  REJECT(bad.deps[1].wait = 99);
  REJECT(bad.deps.push_back(bad.deps[0]));
  REJECT(bad.ctx.visible_path = false);
  REJECT(bad.ctx.legal_copy = false);
  REJECT(bad.ctx.allocations[3].mapped[0] = false);
  REJECT(bad.copy().queue = inbound);
  REJECT(++bad.copy().queue.epoch);
  REJECT(bad.facts.queues[1] = 0);
  REJECT(bad.facts.layout_ok = false);
  REJECT(++bad.copy().bytes);
  REJECT(++bad.facts.layout_bytes);
  REJECT(bad.copy().source.view.stride = 128);
  REJECT(bad.copy().destination.view.layout = s::Layout::Striped);
  REJECT(bad.dispatch(2).queue = primary);
  REJECT(bad.dispatch(2).contract.arch = s::Arch::gfx1201);

  f.join();
  CHECK(f.bind()); // N4
  REJECT(bad.deps[3].wait = 0);
  REJECT(bad.deps.push_back({4, 0, {hot, 1, 5}}));
  REJECT(bad.plan.plan.steps[0].waits.push_back(2));
  REJECT(bad.ops.pop_back());
  REJECT(bad.deps.pop_back(); bad.dispatch(4).input = bad.dispatch(0).input);
  REJECT(bad.plan.plan.steps[2].waits.clear(); bad.deps.pop_back());
  return 0;
}
