// U1/S2: the executable-subplan contract. The point of these checks is that a
// subplan is selected from facts the runtime can observe, that every mismatch
// rejects it instead of running it, and that the selection is deterministic.
#include "hcp_exec.hpp"

#include <cstdio>
#include <cstdlib>

using namespace nano::hcp;
using namespace nano::hcp::specialize;
using namespace nano::hcp::exec;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

namespace {

constexpr uint64_t mib = 1024ull * 1024ull;
constexpr uint64_t gib = 1024ull * mib;
constexpr size_t layer_count = 72;
constexpr size_t routed_layers = 60;

// The measured shape: a 72-layer A7B-class trunk whose routed layers keep a hot
// expert set on the R9700 and the cold set on the 8060S. `split` is the
// four-row block, which mirrors every routed expert on the second card.
Request request(int rows, bool split) {
  Request r;
  r.model = Model::Exl3Int8;
  r.workload = rows == 1 ? Workload::Plain : Workload::Mtp;
  r.rows = rows;
  r.ctx = 2048;
  r.ctx_capacity = 65536; // the KV reservation the plan is valid for
  r.output = 256;
  r.mtp_depth = rows - 1;
  r.acceptance = 0.66;
  r.baseline = ExecutionPlan{};
  for (size_t i = 0; i < layer_count; ++i) {
    LayerDemand demand;
    const bool routed = i % 6 != 0;
    demand.layer = routed ? Layer::Moe : Layer::Dense;
    demand.weight_bytes = routed ? 640 * mib : 32 * mib;
    demand.hot_bytes = routed ? 500 * mib : 32 * mib;
    demand.kv_bytes_per_token = routed ? 0 : 4 * 1024;
    demand.experts = routed ? 128 : 0;
    demand.active_experts = routed ? 10 : 0;
    demand.activation_bytes = routed ? 256 * 1024 : 96 * 1024;
    demand.split = split && routed;
    demand.replica_bytes = demand.split ? demand.weight_bytes : 0;
    r.layers.push_back(demand);
  }
  r.devices[0] = {0x1201, 640.0, 30ull * gib + 512 * mib, false, true, 2};
  r.devices[1] = {0x1151, 256.0, 90 * gib, false, true, 2};
  r.devices[2] = {0, 40.0, 64 * gib, false, false, 0};
  r.links[0][1] = {LinkKind::Pcie, 1200, 7.5};
  r.links[1][0] = {LinkKind::Pcie, 1200, 7.5};
  r.links[0][2] = {LinkKind::Host, 4000, 40.0};
  r.links[1][2] = {LinkKind::Host, 4000, 40.0};
  r.links[2][0] = {LinkKind::Host, 4000, 40.0};
  r.links[2][1] = {LinkKind::Host, 4000, 40.0};
  return r;
}

// The placement the runtime built for that request: every layer on the R9700
// and the routed cold set on the 8060S.
void placement(const Request &r, std::vector<Device> &layers,
               std::vector<Device> &cold) {
  layers.assign(r.layers.size(), Device::R9700);
  cold = layers;
  for (size_t i = 0; i < r.layers.size(); ++i)
    if (r.layers[i].experts && r.layers[i].hot_bytes < r.layers[i].weight_bytes)
      cold[i] = Device::Igpu;
}

RuntimeFacts facts(const Request &r) {
  RuntimeFacts f;
  std::vector<Device> layers, cold;
  placement(r, layers, cold);
  f.model = r.model;
  f.quant = quant_of(r.model);
  f.workload = r.workload;
  f.rows = uint32_t(r.rows);
  f.arch = {r.devices[0].arch, r.devices[1].arch, r.devices[2].arch};
  f.queues = {r.devices[0].queues, r.devices[1].queues, r.devices[2].queues};
  for (size_t d = 0; d < 3; ++d)
    f.usable_bytes[d] = r.devices[d].usable_bytes;
  f.ctx = r.ctx;
  f.ctx_capacity = r.ctx_capacity;
  f.layers = uint32_t(r.layers.size());
  f.residency = specialize::impl::residency_hash(layers, cold);
  f.descriptor_fits = true;
  f.descriptor_slots = 512;
  f.descriptor_stride = 1024;
  f.route_admissible = true;
  // S7/S8: the ids the verified catalog resolves each spelling to, and whether
  // the peer payload binds. This header never derives them; it refuses to run a
  // spelling that has no entry behind it and a crossing whose payload is not a
  // legal binding of the views the runtime holds.
  f.kernel_unfused_id = 1;
  f.kernel_fold_id = 2;
  f.layout_ok = true;
  f.layout_bytes = 35ull * 1024ull;
  return f;
}

void selects_one_executable_plan_per_plane() {
  for (int rows : {1, 2, 4}) {
    const bool split = rows == 4;
    auto r = request(rows, split);
    const auto f = facts(r);
    const auto selection = select(r, f);
    CHECK(selection.failure == Reject::None);
    // Two planes, two descriptor policies, two kernel spellings.
    CHECK(selection.candidates.size() == 8);
    for (Plane plane : {Plane::Host, Plane::DeviceRoute}) {
      const Subplan *plan = selection.bound(plane);
      CHECK(plan != nullptr);
      CHECK(plan->valid());
      CHECK(plan->rows == uint32_t(rows));
      CHECK(plan->residency == f.residency);
      CHECK(plan->validity == exec::impl::live_signature(f));
      CHECK(plan->plane == plane);
      // The measured default wins on this path: resident descriptors, and the
      // folded matvec only where it was measured ahead (one Plain row).
      CHECK(plan->descriptor == DescriptorPolicy::Resident);
      CHECK(plan->kernel == (rows == 1 ? KernelVariant::FoldOutput
                                       : KernelVariant::Unfused));
    }
    // Every routed layer has a second half on the 8060S - the cold set the
    // placement put there, or the mirrored copy when the block splits - so the
    // plan states the real dependency: one step per layer plus one per routed
    // layer. `split` changes the cost of that half, not its existence.
    const auto *route = selection.bound(Plane::DeviceRoute);
    CHECK(route->plan.steps.size() == layer_count + routed_layers);
    CHECK(route->plan.rows == rows);
  }
}

void rejects_every_mismatch() {
  auto r = request(1, false);
  const auto f = facts(r);
  const auto selection = select(r, f);
  CHECK(selection.ok(Plane::Host));
  const Subplan plan = *selection.bound(Plane::Host);

  auto expect = [&](const RuntimeFacts &changed, Reject reason) {
    const auto got = validate(plan, changed);
    if (got != reason) {
      std::fprintf(stderr, "expected %s got %s\n",
                   std::string(reject_name(reason)).c_str(),
                   std::string(reject_name(got.value_or(Reject::None))).c_str());
    }
    CHECK(got == reason);
  };
  auto shape = f;
  shape.rows = 2;
  expect(shape, Reject::Shape);
  auto abi = f;
  abi.plan_abi = 2;
  expect(abi, Reject::Abi);
  auto quant = f;
  quant.quant = QuantFormat::Mxfp4;
  expect(quant, Reject::Abi);
  auto arch = f;
  std::swap(arch.arch[0], arch.arch[1]); // the same two cards, other primary
  expect(arch, Reject::Runtime);
  auto capacity = f;
  capacity.ctx_capacity = 16384; // the 2k class does not cover it
  expect(capacity, Reject::Runtime);
  auto moved = f;
  moved.residency ^= 1;
  expect(moved, Reject::Placement);
  auto no_pool = f;
  no_pool.descriptor_fits = false;
  expect(no_pool, Reject::Descriptors);
  auto tight = f;
  tight.usable_bytes[0] = 8 * gib;
  expect(tight, Reject::Vram);

  // A route subplan is not executable when the plane is not admitted.
  const Subplan route = *selection.bound(Plane::DeviceRoute);
  auto no_route = f;
  no_route.route_admissible = false;
  CHECK(validate(route, no_route) == Reject::PlaneUnavailable);
}

void a_shrinking_pool_switches_variant_not_the_plan() {
  auto r = request(2, false);
  const auto f = facts(r);
  const auto selection = select(r, f);
  CHECK(selection.bound(Plane::Host)->descriptor ==
        DescriptorPolicy::Resident);
  // The pool no longer holds the slot range: the resident spelling is rejected
  // and the same selection offers the shared-scratch one. Nothing is rebuilt
  // and the plan is still the plan.
  auto small = f;
  small.descriptor_fits = false;
  const auto scratch = select(r, small);
  CHECK(scratch.failure == Reject::None);
  CHECK(scratch.bound(Plane::Host)->descriptor ==
        DescriptorPolicy::SharedScratch);
  CHECK(scratch.bound(Plane::Host)->plan.steps.size() ==
        selection.bound(Plane::Host)->plan.steps.size());
  CHECK(scratch.bound(Plane::Host)->validity ==
        selection.bound(Plane::Host)->validity);
  for (const auto &candidate : selection.candidates)
    if (candidate.descriptor == DescriptorPolicy::Resident)
      CHECK(validate(candidate, small) == Reject::Descriptors);

  // A new allocation epoch is not itself a rejection: the plan stores device
  // ids and wait edges, not pointers. It re-validates clean.
  auto reallocated = f;
  reallocated.allocation_epoch = 7;
  CHECK(validate(*selection.bound(Plane::Host), reallocated) == std::nullopt);
}

void a_spelling_without_a_catalog_entry_is_refused() {
  // One Plain row prefers the folded matvec. When the catalog has no entry for
  // that spelling the variant is not executable, and the same selection keeps
  // the plane alive on the unfolded one instead of running a spelling the build
  // never verified.
  auto r = request(1, false);
  const auto f = facts(r);
  auto no_fold = f;
  no_fold.kernel_fold_id = 0;
  const auto unfolded = select(r, no_fold);
  CHECK(unfolded.failure == Reject::None);
  CHECK(unfolded.bound(Plane::Host)->kernel == KernelVariant::Unfused);
  CHECK(unfolded.bound(Plane::DeviceRoute)->kernel == KernelVariant::Unfused);
  for (const auto &candidate : unfolded.candidates)
    if (candidate.kernel == KernelVariant::FoldOutput)
      CHECK(candidate.rejection == Reject::Kernel);

  // With no entry for either spelling there is nothing to launch, and the
  // router names the catalog as the reason the dispatched path is unavailable.
  auto no_catalog = f;
  no_catalog.kernel_unfused_id = 0;
  no_catalog.kernel_fold_id = 0;
  const auto empty = select(r, no_catalog);
  CHECK(empty.failure == Reject::Kernel);
  CHECK(empty.bound(Plane::DeviceRoute) == nullptr);
  CHECK(empty.bound(Plane::Host) == nullptr);

  // A pass that crosses to the peer needs a legal binding for the payload it
  // hands over. The host plane crosses nothing, so only the router stops.
  auto illegal = f;
  illegal.layout_ok = false;
  const auto crossed = select(r, illegal);
  CHECK(crossed.failure == Reject::Layout);
  CHECK(crossed.bound(Plane::DeviceRoute) == nullptr);
  CHECK(crossed.ok(Plane::Host));
  CHECK(validate(*crossed.bound(Plane::Host), illegal) == std::nullopt);
}

void a_placement_the_planner_never_saw_is_refused() {
  auto r = request(1, false);
  auto f = facts(r);
  f.residency ^= 0x40;
  const auto selection = select(r, f);
  CHECK(selection.failure == Reject::Placement);
  CHECK(selection.bound(Plane::Host) == nullptr);
  CHECK(selection.bound(Plane::DeviceRoute) == nullptr);
}

void deterministic() {
  auto r = request(4, true);
  const auto f = facts(r);
  const auto a = select(r, f);
  const auto b = select(r, f);
  CHECK(a.candidates.size() == b.candidates.size());
  CHECK(a.host == b.host && a.route == b.route);
  for (size_t i = 0; i < a.candidates.size(); ++i) {
    CHECK(a.candidates[i].id == b.candidates[i].id);
    CHECK(a.candidates[i].est.critical_ns == b.candidates[i].est.critical_ns);
    CHECK(a.candidates[i].rejection == b.candidates[i].rejection);
  }
  // The perf key is not the validity signature: a longer sequence re-ranks
  // variants without invalidating any of them, because the plan is valid for
  // the reserved capacity and the active context is only a cost input.
  auto other = r;
  other.ctx = 16384;
  auto grown = f;
  grown.ctx = 16384;
  const auto c = select(other, grown);
  CHECK(c.bound(Plane::Host)->validity == a.bound(Plane::Host)->validity);
  CHECK(c.bound(Plane::Host)->key.ctx_active_class !=
        a.bound(Plane::Host)->key.ctx_active_class);
}

void trace_counts_what_happened() {
  Trace trace;
  trace.note_executed();
  trace.note_executed();
  trace.note_fallback();
  trace.descriptor_uploads = 3;
  trace.descriptor_reuses = 40;
  trace.descriptor_scratch = 1;
  const std::string s = trace.summary();
  CHECK(s.find("run=2") != std::string::npos);
  CHECK(s.find("fb=1") != std::string::npos);
  CHECK(s.find("desc=3/40/1") != std::string::npos);
}

} // namespace

int main() {
  selects_one_executable_plan_per_plane();
  rejects_every_mismatch();
  a_shrinking_pool_switches_variant_not_the_plan();
  a_spelling_without_a_catalog_entry_is_refused();
  a_placement_the_planner_never_saw_is_refused();
  deterministic();
  trace_counts_what_happened();
  std::puts("hcp_exec_test: ok");
}
