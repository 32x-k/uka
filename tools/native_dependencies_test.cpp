#include "abi/pm4.hpp"
#include "native_dependencies.hpp"
#include "native_experiments.hpp"

using namespace uka::amd;
using namespace uka::amd::detail;

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

int main() {
  unsetenv("UKA_NATIVE_DEPENDENCIES");
  unsetenv("UKA_NATIVE_LAUNCH_SAFE");
  CHECK(!NativeExperiments::from_environment().dependencies);
  setenv("UKA_NATIVE_DEPENDENCIES", "1", 1);
  setenv("UKA_NATIVE_CACHE_MODE", "minimal", 1);
  setenv("UKA_NATIVE_IB_REPLAY", "1", 1);
  auto opts = NativeExperiments::from_environment();
  CHECK(opts.dependencies && !opts.cache_mode && !opts.ib_replay);
  setenv("UKA_NATIVE_LAUNCH_SAFE", "1", 1);
  opts = NativeExperiments::from_environment();
  CHECK(!opts.dependencies && !opts.cache_mode);

  Dependencies deps;
  DependencyStats stats;
  const Region write{64, 64, Access::write, Placement::local_vram, Producer::acquired};
  auto read = write;
  read.access = Access::read;
  auto step = [&](Region r) {
    const auto b = deps.next(1, 2, {&r, 1});
    stats.record(b);
    return b;
  };
  auto full = [](Boundary b) { return b.acquire && b.flush; };
  CHECK(full(step(write)));
  auto adjacent = read;
  adjacent.base = 128;
  auto b = step(adjacent);
  CHECK(!b.acquire && !b.flush);
  auto alias = read;
  alias.base = 127;
  b = step(alias);
  CHECK(full(b) && b.raw && b.writer == Producer::compute);
  b = step(write);
  CHECK(b.war && b.flush && !b.acquire);
  b = step(write);
  CHECK(full(b) && b.waw);
  CHECK(stats.optimized == 2 && stats.fallback == 3 &&
        stats.skipped_acquires == 2 && stats.skipped_flushes == 1);

  const auto dma = fence_boundary(1, 1, Producer::sdma);
  const auto peer = fence_boundary(1, 2, Producer::sdma);
  CHECK(full(dma) && dma.writer == Producer::sdma);
  CHECK(full(peer) && peer.writer == Producer::peer);
  stats.record(dma);
  stats.record(peer);
  CHECK(stats.sdma == 1 && stats.peer == 1 && stats.fallback == 5);
  for (auto producer : {Producer::cpu, Producer::sdma, Producer::peer,
                        Producer::unknown}) {
    step(read);
    auto external = adjacent;
    external.source = producer;
    b = step(external);
    CHECK(full(b) && b.writer == producer);
    CHECK(full(step(read)));
  }
  for (auto place : {Placement::host, Placement::shared, Placement::unknown}) {
    auto opaque = adjacent;
    opaque.placement = place;
    CHECK(full(step(opaque)));
    CHECK(full(step(read)));
  }
  CHECK(full(deps.next(1, 3, {&adjacent, 1})));
  CHECK(full(deps.next(2, 3, {&adjacent, 1})));
  CHECK(full(deps.next(2, 3, {})));
  CHECK(full(step(read)));
  auto bad = adjacent;
  bad.bytes = UINT64_MAX;
  CHECK(full(step(bad)));
  bad.bytes = 0;
  CHECK(full(step(bad)));
  const std::array both{write, adjacent};
  CHECK(full(deps.next(1, 2, both)));
  CHECK(step(read).raw);
  deps.reset();
  CHECK(full(step(adjacent)));

  for (uint32_t arch : {110501, 120001}) {
    const auto pm4 = abi::pm4(arch);
    const abi::ComputeDispatch d{256, 512, 0, 0, 0, 0, 0, {1,1,1}, {64,1,1}};
    const auto original = abi::dispatch_execution_packet(pm4, d);
    std::array<uint32_t, 144> ib{};
    auto* end = abi::append_dispatch(ib.data(), pm4, d, true, true);
    CHECK(end == ib.data() + 48 && std::equal(original.begin(), original.end(), ib.begin()));
    CHECK(ib[7] == pm4.acquire_gcr);
    end = abi::append_dispatch(end, pm4, d, false, false);
    CHECK(end == ib.data() + 86 && std::equal(original.begin()+8, original.end(), ib.begin()+46));
    end = abi::append_dispatch(end, pm4, d, false, true);
    CHECK(end == ib.data() + 126 && std::equal(original.begin()+8, original.end(), ib.begin()+86));
    CHECK(ib[84] == abi::execution_barrier_packet()[0]);
    CHECK(ib[124] == abi::execution_barrier_packet()[0]);
  }
}
