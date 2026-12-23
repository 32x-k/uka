#include "native_direct_exec.hpp"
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
  bool visible_path = true;
  bool current(s::Ticket t) const { return t == active; }
  Owner device(Device d) const { return d == hot.device ? hot : cold; }
  bool ready(Compute q) const { return q == primary || q == peer; }
  bool ready(Sdma q) const { return q == outbound || q == inbound; }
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
  bool transfer(const Copy &c) const { return c.queue.owner == c.source.owner; }
  bool visible(Fence, const Queue &, const Queue &) const {
    return visible_path;
  }
};

struct Fixture {
  Mock ctx;
  u1::RuntimeFacts facts;
  u1::Subplan plan;
  s::Registry registry;
  s::Ticket ticket = ctx.active;
  uint64_t epoch = 7;

  Buffer buffer(uint64_t id, Owner o, bool weights = false) {
    s::Allocation a{id, 8, 256, 64, o.device};
    ctx.allocations[id - 1] = {
        o, a, MemoryDomain::vram, id * 4096, {true, true}, true};
    return {o,
            {a, encoding,
             weights ? s::Layout::Exl3Trellis : s::Layout::RowMajor, 1, 64, 0,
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
  }

  Dispatch expert(Compute q, size_t step, uint64_t base) {
    const auto o = q.owner;
    return {q,
            step,
            contract(o).reference,
            contract(o),
            buffer(base, o, true),
            buffer(base + 1, o),
            buffer(base + 2, o)};
  }

  Issue run(const Binding &b, DirectSink &sink) const {
    return execute_direct(plan, facts, registry, b, ctx, sink);
  }
  void reject(const Binding &b) const;
};

// Simulate queue-local time, not wall time. Each dispatch occupies four
// ticks, each copy one. Only queue waits may advance a consumer to a
// producer's completion. A host drain is deliberately absent from DirectSink.
struct MockDirectSink final : DirectSink {
  struct Event {
    char kind;
    Queue queue;
    uint64_t id;
    bool operator==(const Event &) const = default;
  };
  std::vector<Event> events;
  std::vector<Copy> copies;
  std::array<int, 5> clocks{}, published{};
  std::array<int, 3> start{}, end{};
  size_t fail_at = 0;
  int drains = 0;

  // Only the test harness can retire all queues after inspecting submission.
  void drain() {
    ++drains;
    clocks.fill(std::ranges::max(clocks));
  }

  int &clock(const Queue &q) {
    return clocks.at(std::visit([](auto h) { return h.id; }, q));
  }
  bool record(Event event) {
    events.push_back(event);
    return events.size() != fail_at;
  }
  bool dispatch(const Dispatch &op) override {
    auto &t = clock(op.queue);
    start.at(op.step) = t;
    end.at(op.step) = t += 4;
    return record({'D', op.queue, op.step});
  }
  bool copy(const Copy &op) override {
    ++clock(op.queue);
    copies.push_back(op);
    return record({'C', op.queue, op.bytes});
  }
  bool signal(const Queue &q, Fence f) override {
    CHECK(!published.at(f.id));
    published.at(f.id) = clock(q);
    return record({'S', q, f.id});
  }
  bool wait(const Queue &q, Fence f) override {
    CHECK(published.at(f.id) > 0);
    clock(q) = std::max(clock(q), published.at(f.id));
    return record({'W', q, f.id});
  }
};

void Fixture::reject(const Binding &b) const {
  MockDirectSink sink;
  CHECK(run(b, sink) == Issue::Rejected);
  CHECK(sink.events.empty());
}

using Trace = std::vector<MockDirectSink::Event>;
constexpr Fence produced{hot, 1, 5}, delivered{hot, 2, 5}, done{cold, 3, 5},
    returned{cold, 4, 5};

void chain_test() {
  for (auto q : {primary, peer}) {
    Fixture f;
    auto first = f.expert(q, 0, 1);
    auto second = first;
    second.step = 1;
    second.input = first.output;
    second.output = f.buffer(4, q.owner);
    f.plan.plan.steps = {{Layer::Moe, q.owner.device, 0, {}},
                         {Layer::Moe, q.owner.device, 0, {0}}};
    auto chain =
        build_chain(f.plan.id, f.epoch, f.ticket, std::array{first, second});
    CHECK(chain);
    MockDirectSink sink;
    CHECK(f.run(chain->binding(), sink) == Issue::Submitted);
    CHECK((sink.events == Trace{{'D', q, 0}, {'D', q, 1}}));
    CHECK(sink.start[1] == sink.end[0] && !sink.drains);
    second.queue = q == primary ? peer : primary;
    CHECK(
        !build_chain(f.plan.id, f.epoch, f.ticket, std::array{first, second}));
    auto bad = f;
    bad.plan.rejection = u1::Reject::Runtime;
    bad.reject(chain->binding());
    bad = f;
    bad.registry = {};
    bad.reject(chain->binding());
    bad = f;
    ++bad.ctx.active.epoch;
    bad.reject(chain->binding());
    ++f.facts.allocation_epoch;
    f.reject(chain->binding());
  }
}

void copy_test() {
  Fixture f;
  auto h = f.expert(primary, 0, 1), c = f.expert(peer, 1, 4);
  f.plan.plan.steps.push_back({Layer::Moe, cold.device, 0, {0}});
  f.facts.layout_bytes = 64;
  DirectProgram<3, 2> p{f.plan.id,
                        f.epoch,
                        f.ticket,
                        {h, Copy{outbound, h.output, c.input, 64}, c},
                        {{{1, 2, delivered}, {0, 1, produced}}}};
  MockDirectSink sink;
  CHECK(f.run(p.binding(), sink) == Issue::Submitted);
  CHECK((sink.events == Trace{{'D', primary, 0},
                              {'S', primary, 1},
                              {'W', outbound, 1},
                              {'C', outbound, 64},
                              {'S', outbound, 2},
                              {'W', peer, 2},
                              {'D', peer, 1}}));
  CHECK(sink.start[1] == sink.end[0] + 1 && !sink.drains);
  auto b = p.binding();
  b.dependencies = b.dependencies.first(1);
  f.reject(b);
  b.dependencies = p.binding().dependencies.last(1);
  f.reject(b);
  std::array<FenceDep, 3> cycle{p.dependencies[0], p.dependencies[1],
                                FenceDep{2, 0, done}};
  b.dependencies = cycle;
  f.reject(b);
  auto stale = p;
  ++stale.dependencies[0].slot.epoch;
  f.reject(stale.binding());
  f.ctx.visible_path = false;
  f.reject(p.binding());
}

void moe_test() {
  Fixture f;
  f.plan.plan.steps.push_back({Layer::Moe, cold.device, 0, {}});
  f.plan.plan.steps.push_back({Layer::Moe, hot.device, 0, {0, 1}});
  f.facts.layout_bytes = 128;
  auto h = f.expert(primary, 0, 1), c = f.expert(peer, 1, 4);
  auto join = h;
  join.step = 2;
  join.input = f.buffer(7, hot);
  MoeSection section{h, c, join, outbound, inbound, delivered, done, returned};
  auto p = build_moe(f.plan.id, f.epoch, f.ticket, section);
  CHECK(p);
  MockDirectSink sink;
  CHECK(f.run(p->binding(), sink) == Issue::Submitted);
  CHECK((sink.events == Trace{{'C', outbound, 64},
                              {'S', outbound, 2},
                              {'D', primary, 0},
                              {'W', peer, 2},
                              {'D', peer, 1},
                              {'S', peer, 3},
                              {'W', inbound, 3},
                              {'C', inbound, 64},
                              {'S', inbound, 4},
                              {'W', primary, 4},
                              {'D', primary, 2}}));
  CHECK(sink.copies.size() == 2);
  CHECK(sink.copies[0].source == h.input &&
        sink.copies[0].destination == c.input);
  CHECK(sink.copies[1].source == c.output &&
        sink.copies[1].destination == join.input);
  CHECK(sink.start[0] < sink.end[1] && sink.start[1] < sink.end[0]);
  CHECK(sink.start[2] == std::max(sink.end[0], sink.end[1] + 1) &&
        !sink.drains);

  CHECK(sink.clocks[peer.id] < sink.clocks[primary.id]);
  sink.drain();
  CHECK(sink.drains == 1 && sink.clocks[peer.id] == sink.clocks[primary.id]);

  for (size_t i = 1; i <= sink.events.size(); ++i) {
    MockDirectSink failed;
    failed.fail_at = i;
    CHECK(f.run(p->binding(), failed) == Issue::SinkFailure);
    CHECK(failed.events.size() == i &&
          std::ranges::equal(failed.events, std::span(sink.events).first(i)));
  }
  auto b = p->binding();
  auto edges = p->dependencies;
  std::array<FenceDep, 4> extra{edges[0], edges[1], edges[2],
                                FenceDep{4, 0, produced}};
  b.dependencies = extra;
  f.reject(b); // cycle through FIFO
  extra[3] = {0, 1, delivered};
  MockDirectSink fan;
  CHECK(f.run(b, fan) == Issue::Submitted);
  CHECK(std::ranges::count(fan.events,
                           MockDirectSink::Event{'S', outbound, 2}) == 1);
  CHECK(fan.start[0] == 1 && fan.start[1] == 1);
  b.dependencies = p->binding().dependencies.first(2);
  f.reject(b);
  section.combine.output = f.buffer(8, hot);
  CHECK(!build_moe(f.plan.id, f.epoch, f.ticket, section));
  f.plan.plan.steps[1].waits = {0};
  f.reject(p->binding());
}
} // namespace

int main() {
  chain_test();
  copy_test();
  moe_test();
}
