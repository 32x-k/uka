#include "hcp_multidim.hpp"
#include "hcp_selective_gpu.hpp"

#include <cstdio>
#include <cstdlib>

using namespace nano::hcp;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

namespace {
using namespace selective;
using enum ExecutionMode;

constexpr Policy gpu{GpuDriven, true, true, 8, 10, 5, 4};
constexpr int ids[] = {1, 2, 3, 4};
constexpr Commit full{ids, 3, 3};
constexpr Commit single{std::span(ids, 1), 0, 1};

void admission() {
  CHECK(choose({}) == HostDriven);
  CHECK(choose(gpu) == GpuDriven);
  CHECK(choose({Hybrid, true, false, 1, 10}) == HostDriven);
  auto p = gpu;
  p.exposed_saving_ns = 9;
  CHECK(choose(p) == HostDriven);
  p.exposed_saving_ns = 8;
  CHECK(choose(p) == HostDriven);
  p = gpu;
  p.dispatch_ns = -1;
  CHECK(choose(p) == HostDriven);
  p = gpu;
  p.release_ns = NAN;
  CHECK(choose(p) == HostDriven);
  p = gpu;
  p.exposed_saving_ns = INFINITY;
  CHECK(choose(p) == HostDriven);
  p = gpu;
  p.next_round_verified = false;
  CHECK(choose(p) == HostDriven);
  p.requested = Hybrid;
  CHECK(choose(p) == Hybrid);
  p.publish_verified = false;
  CHECK(choose(p) == HostDriven);
  p = gpu;
  p.requested = ExecutionMode(99);
  CHECK(choose(p) == HostDriven);
  p = gpu;
  p.max_chain_steps = 0;
  Chain off(p, 8, no_eos, 10);
  CHECK(off.commit(full) == Action::Host && off.steps() == 0);
}

void prefixes() {
  ExecutionPlan plan{Model::Exl3Int8, 4, {{Layer::Head, Device::R9700, 0, {}}}};
  for (auto mode : {Hybrid, GpuDriven})
    for (int depth : {1, 3})
      for (int accepted = 0; accepted <= depth; ++accepted)
        for (int eos : {1, 2, 3, 4, no_eos})
          for (size_t budget = 0; budget <= 5; ++budget) {
            int drafts[] = {0, no_match, no_match, no_match};
            for (int i = 0; i < accepted; ++i)
              drafts[i + 1] = ids[i];
            auto tokens = plan_commit(plan, ids, drafts, eos, false, budget);
            auto p = gpu;
            p.requested = mode;
            Chain chain(p, budget, eos, 10);
            if (!budget) {
              CHECK(chain.action() == Action::Budget && chain.steps() == 0);
              continue;
            }
            CHECK(chain.action() == Action::AwaitCommit);
            CHECK(!tokens.empty());
            auto a = chain.commit({tokens, int(tokens.size()) - 1, depth});
            CHECK(chain.remaining() == budget - tokens.size());
            if (tokens.back() == eos || !chain.remaining()) {
              CHECK(a == (tokens.back() == eos ? Action::Eos : Action::Budget));
              CHECK(chain.commit(single) == a && chain.steps() == 0);
              CHECK(chain.mode() == HostDriven);
              continue;
            }
            CHECK(chain.carry_row() == accepted);
            for (int row = 1; row <= accepted; ++row) {
              CHECK(a == Action::Replay && chain.replayed() + 1 == row);
              a = chain.retired(true);
            }
            CHECK(a == Action::Finalize && chain.steps() == size_t(accepted));
            CHECK(chain.mode() == mode);
            CHECK(chain.finalized(true, true) ==
                  (mode == Hybrid ? Action::Host : Action::NextRound));
            CHECK(chain.mode() == (mode == Hybrid ? HostDriven : GpuDriven));
          }
}

void boundaries() {
  for (size_t limit = 1; limit <= 4; ++limit) {
    auto p = gpu;
    p.max_chain_steps = limit;
    Chain c(p, 20, no_eos, 10);
    c.commit(full);
    while (c.action() == Action::Replay && c.replayed() < 3)
      c.retired(true);
    CHECK(c.replayed() == int(std::min(limit, size_t(3))));
    if (limit >= 3)
      c.finalized(true, true);
    if (limit == 4) {
      CHECK(c.action() == Action::NextRound);
      CHECK(c.commit(full) == Action::Host && c.replayed() == 0);
    }
    CHECK(c.steps() == limit && c.mode() == HostDriven);
    CHECK(c.action() == Action::Host && c.interrupt(true) == Action::Host);
  }
  for (bool fault : {false, true})
    for (Action stage : {Action::AwaitCommit, Action::Replay, Action::Finalize,
                         Action::NextRound}) {
      Chain c(gpu, 10, no_eos, 10);
      if (stage == Action::Replay)
        c.commit(full);
      if (stage == Action::Finalize || stage == Action::NextRound)
        c.commit(single);
      if (stage == Action::NextRound)
        c.finalized(true, true);
      CHECK(c.action() == stage);
      auto steps = c.steps();
      auto end = fault ? Action::Fault : Action::Stopped;
      CHECK(c.interrupt(fault) == end && c.mode() == HostDriven);
      CHECK(c.retired(true) == end && c.finalized(true, true) == end);
      CHECK(c.commit(full) == end && c.steps() == steps);
    }
  const int bad[] = {1, no_match};
  for (Commit invalid :
       {Commit{bad, 1, 1}, Commit{ids, 2, 3}, Commit{ids, 3, 1},
        Commit{ids, 3, 2}, Commit{{}, -1, 1}}) {
    Chain c(gpu, 8, no_eos, 10);
    CHECK(c.commit(invalid) == Action::Fault && c.mode() == HostDriven);
    CHECK(!c.steps() && c.remaining() == 8);
  }
  CHECK(!valid(full, 4, 2, 10));
  CHECK(!valid(full, 3, no_eos, 10));
  CHECK(!valid(full, 4, no_eos, 4));
  Chain c(gpu, 8, no_eos, 10);
  CHECK(c.commit(full) == Action::Replay);
  CHECK(c.retired(false) == Action::Fault && !c.replayed());
  Chain d(gpu, 8, no_eos, 10);
  CHECK(d.commit(single) == Action::Finalize);
  CHECK(d.finalized(false, true) == Action::Fault);
  Chain e(gpu, 8, no_eos, 10);
  CHECK(e.commit(single) == Action::Finalize);
  CHECK(e.finalized(true, false) == Action::Host);
  Chain f(gpu, 8, no_eos, 10);
  CHECK(f.retired(true) == Action::Fault);
  Chain g(gpu, 8, no_eos, 10);
  CHECK(g.commit(full) == Action::Replay && g.commit(full) == Action::Fault);
}

using namespace multidim;

Input request() {
  Input in{};
  // Ordered architecture tuple {R9700, 8060S, spare} plus the plan ABI; the
  // base signature is no longer an ORed bitmask, so both are spelled out.
  in.signature = {{Model::Exl3Int8, QuantFormat::Exl3Int8, {3, 3, 0}, 1,
                   PlanPhase::Decode, 1, 0, 72, 1},
                  23,
                  1,
                  1048576,
                  Device::R9700,
                  Device::Igpu};
  in.ctx = 256;
  in.links[0][1] = {10, 2, 3};
  in.links[1][0] = {7, 4, 5};
  return in;
}

Subplan variant(const Input &in, Device d, uint64_t id) {
  auto k = key(in);
  CHECK(k);
  auto b = k->validity.base;
  return {id,
          k->validity,
          {b.model, int(b.rows), {{Layer::Dense, d, 0, {}}}},
          true,
          20};
}

void matrix() {
  CHECK(!bucket(0) && !bucket(1048577));
  for (auto model : {Model::Exl3Int8, Model::MXFP4, Model::Glimmer}) {
    auto in = request();
    in.signature.base.model = model;
    in.signature.base.quant = specialize::quant_of(model);
    Cache cache;
    uint32_t low = 1;
    for (auto b : {Bucket::Short, Bucket::K2, Bucket::K32, Bucket::K128,
                   Bucket::K262, Bucket::M1}) {
      in.ctx = low;
      CHECK(bucket(low) == b && bucket(uint32_t(b)) == b);
      CHECK(cache.change(in) == Change::Rebuild);
      std::array plans{variant(in, Device::R9700, 1),
                       variant(in, Device::Igpu, 2)};
      auto win = cache.bind(in, plans);
      CHECK(win.id == 1 && win.ns == 27);
      in.ctx = uint32_t(b);
      CHECK(cache.lookup(in) && cache.lookup(in)->id == 1);
      ++in.links[1][0].read.value();
      in.links[0][1].weights = 1;
      CHECK(cache.change(in) == Change::Rerank && !cache.lookup(in));
      win = cache.bind(in, plans);
      CHECK(win.id == 2 && win.ns == 21);
      in.links = request().links;
      low = in.ctx + 1;
    }
  }
}

void placement() {
  auto in = request();
  Cache cache;
  in.links = {};
  for (auto device : {Device::R9700, Device::Igpu}) {
    in.signature.weights = in.signature.kv = device;
    for (auto rows : {2u, 4u}) {
      in.signature.base.phase = PlanPhase::Verify;
      in.signature.base.rows = rows;
      CHECK(cache.change(in) == Change::Rebuild);
      std::array plans{variant(in, Device::R9700, 1),
                       variant(in, Device::Igpu, 2)};
      auto winner = cache.bind(in, plans);
      CHECK(winner.id == (device == Device::R9700 ? 1u : 2u));
      CHECK(winner.ns == 20);
    }
  }
  in.signature.base.phase = PlanPhase::Prefill;
  in.signature.base.rows = 256;
  std::array plans{variant(in, Device::Igpu, 2), variant(in, Device::Igpu, 1)};
  CHECK(cache.bind(in, plans).id == 1);
  plans[1].plan.rows = 1;
  CHECK(cache.bind(in, plans).id == 2);
  plans[0].plan.model = Model::Glimmer;
  CHECK(!cache.bind(in, plans).id);
}

void invalidation() {
  auto in = request();
  Cache cache;
  std::array plans{variant(in, Device::R9700, 1), variant(in, Device::Igpu, 2)};
  CHECK(cache.bind(in, plans).id == 1);
  auto stale = [&](auto mutate) {
    auto changed = in;
    mutate(changed.signature);
    CHECK(cache.change(changed) == Change::Rebuild && !cache.lookup(changed));
    Cache other;
    CHECK(!other.bind(changed, plans).id);
  };
  stale([](Signature &s) { ++s.topology; });
  stale([](Signature &s) { ++s.generation; });
  stale([](Signature &s) { ++s.base.residency; });
  stale([](Signature &s) { ++s.base.arch[0]; });
  stale([](Signature &s) { ++s.base.plan_abi; });
  stale([](Signature &s) { s.weights = Device::Igpu; });
  stale([](Signature &s) { s.kv = Device::Host; });
  stale([](Signature &s) {
    s.base.phase = PlanPhase::Verify;
    s.base.rows = 2;
  });
  stale([](Signature &s) { s.context_limit = 128; });
  stale([](Signature &s) { s.base.quant = QuantFormat::GlimmerInt4; });
  stale([](Signature &s) { s.weights = Device(42); });
  stale([](Signature &s) { s.base.rows = 3; });
  in.load_class++;
  CHECK(cache.change(in) == Change::Rerank);
  in.links[0][1].write.reset();
  CHECK(cache.bind(in, plans).id == 2);
  in.links[0][1].weights.reset();
  CHECK(!cache.bind(in, plans).id && !cache.lookup(in));
  in = request();
  in.links[1][0].read = NAN;
  CHECK(!key(in));
  in.links[1][0].read = -1;
  CHECK(!key(in));
  in = request();
  plans[0].verified = false;
  plans[1].plan.steps[0].waits = {0};
  CHECK(!cache.bind(in, plans).id);
  plans[0].verified = true;
  plans[1] = plans[0];
  CHECK(!cache.bind(in, plans).id);
  plans[1].id = 2;
  plans[0].compute_ns = INFINITY;
  CHECK(cache.bind(in, plans).id == 2);
  cache.invalidate();
  CHECK(!cache.lookup(in));
  CHECK(!cache.bind(in, {}).id);
}
} // namespace

int main() {
  admission();
  prefixes();
  boundaries();
  matrix();
  placement();
  invalidation();
}
