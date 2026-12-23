// N2-N4 real-hardware checks for the native direct path.
//
// N2: one compute queue, two dependent kernels, exact uint32 result.
// N3: an SDMA copy signals a fence; a compute step waits on it. N3a stays on
//     R9700, N3b crosses to the 8060S so the cross-VM fence is exercised.
// N4: a routed MoE section: distribute -> hot/cold experts -> collect ->
//     combine, with two peer SDMA copies and three fences.
//
// The tool links the native KFD runtime only. It never calls HIP, so a pass
// means the commands really went through NativeQueue/NativeSdmaQueue rather
// than through the shim.

#include "hsaco.hpp"
#include "native.hpp"
#include "native_direct_native.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace uka::amd;
using namespace uka::amd::direct;
namespace s = nano::hcp::foundation;
namespace u1 = nano::hcp::exec;
using nano::hcp::Device;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::byte>;

constexpr uint64_t kEpoch = 7;
constexpr uint64_t kHotContext = 0x1111;
constexpr uint64_t kColdContext = 0x2222;
constexpr uint64_t kPlanId = 0x4e4431;
constexpr uint64_t kBytes = 1024;
constexpr uint32_t kCount = kBytes / 4;
constexpr uint32_t kThreads = 256;
constexpr uint64_t kHotKernel = 100;
constexpr uint64_t kColdKernel = 101;

constexpr s::Encoding kEncoding{s::QuantFormat::Exl3Int8, 0xabc, 1, 1};

struct Failure final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw Failure(message);
}

std::uint32_t arch_value(std::string_view name) {
  if (name == "gfx1201")
    return 120001;
  if (name == "gfx1151")
    return 110501;
  throw Failure("unsupported arch name");
}

struct Target {
  std::string arch;
  std::filesystem::path node;
};

std::optional<Target> find_target(std::string_view requested) {
  for (const std::string arch : {"gfx1201", "gfx1151"}) {
    if (requested != "auto" && requested != arch)
      continue;
    try {
      return Target{arch, find_native_node(arch_value(arch))};
    } catch (const std::exception &) {
      if (requested != "auto")
        throw;
    }
  }
  return std::nullopt;
}

Bytes read_file(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw Failure("cannot open HSACO: " + path.string());
  const std::string data{std::istreambuf_iterator<char>(file),
                         std::istreambuf_iterator<char>()};
  const auto *first = reinterpret_cast<const std::byte *>(data.data());
  return {first, first + data.size()};
}

template <class T> Bytes pod_bytes(const T &value) {
  Bytes out(sizeof(T));
  std::memcpy(out.data(), &value, sizeof(value));
  return out;
}

Bytes u64_bytes(uint64_t value) { return pod_bytes(value); }
Bytes u32_bytes(uint32_t value) { return pod_bytes(value); }

Owner hot_owner() { return {Device::R9700, kHotContext, kEpoch}; }
Owner cold_owner() { return {Device::Igpu, kColdContext, kEpoch}; }

s::Contract contract(Device device) {
  return {s::Op::Moe,
          device == Device::R9700 ? s::Arch::gfx1201 : s::Arch::gfx1151,
          nano::hcp::specialize::PlanPhase::Decode,
          s::Precision::StrictLossless, nano::hcp::ExecutionMode::HostDriven,
          kEncoding, s::Layout::RowMajor, 1, 42,
          device == Device::R9700 ? kHotKernel : kColdKernel};
}

struct Rig {
  Recorder history;
  std::unique_ptr<NativeDevice> hot;
  std::unique_ptr<NativeDevice> cold;
  std::deque<NativeAllocation> allocations;
  std::vector<NativeAllocationRef> refs;
  uint64_t next_id = 1;

  Rig(const Target &hot_target, const Target *cold_target) {
    hot = std::make_unique<NativeDevice>(hot_target.node, history);
    if (cold_target)
      // Share the KFD process with the R9700 VM: shared GTT and cross-VM
      // fences require both GPUs in one KFD context.
      cold = std::make_unique<NativeDevice>(cold_target->node, history, *hot);
  }

  uint64_t add(NativeDevice &device, NativeDevice *peer, size_t bytes,
               MemoryDomain domain, Device allocation_device, Owner owner) {
    NativeAllocation allocation =
        peer ? device.allocate_shared_gtt(bytes, *peer)
             : device.allocate(bytes, domain);
    const uint64_t id = next_id++;
    allocations.push_back(std::move(allocation));
    auto &a = allocations.back();
    std::array<bool, 2> mapped{false, false};
    mapped[size_t(allocation_device)] = true;
    if (peer)
      mapped[size_t(allocation_device == Device::R9700 ? Device::Igpu
                                                       : Device::R9700)] = true;
    const Memory memory{owner,
                        s::Allocation{id, kEpoch, a.size(), 4096,
                                      allocation_device},
                        domain, a.va(), mapped, true};
    refs.push_back({memory, &a});
    return id;
  }

  uint64_t hot_visible(size_t bytes) {
    return add(*hot, nullptr, bytes, MemoryDomain::visible_vram, Device::R9700,
               hot_owner());
  }
  uint64_t cold_visible(size_t bytes) {
    return add(*cold, nullptr, bytes, MemoryDomain::visible_vram, Device::Igpu,
               cold_owner());
  }
  uint64_t hot_shared(size_t bytes) {
    return add(*hot, cold.get(), bytes, MemoryDomain::gtt, Device::R9700,
               hot_owner());
  }
  uint64_t cold_shared(size_t bytes) {
    return add(*cold, hot.get(), bytes, MemoryDomain::gtt, Device::Igpu,
               cold_owner());
  }

  const Memory &memory(uint64_t id) const {
    for (const auto &ref : refs)
      if (ref.facts.allocation.id == id)
        return ref.facts;
    throw Failure("unknown allocation id " + std::to_string(id));
  }

  NativeAllocation &allocation(uint64_t id) {
    for (const auto &ref : refs)
      if (ref.facts.allocation.id == id)
        return *ref.allocation;
    throw Failure("unknown allocation id " + std::to_string(id));
  }

  void fill(uint64_t id, uint32_t seed) {
    auto &a = allocation(id);
    auto bytes = a.cpu();
    require(bytes.size() >= kBytes, "allocation has no CPU mapping");
    for (uint32_t i = 0; i < kCount; ++i) {
      const uint32_t value = seed + i * 2654435761u;
      std::memcpy(bytes.data() + i * 4, &value, 4);
    }
  }

  std::vector<uint32_t> read(uint64_t id) {
    auto &a = allocation(id);
    auto bytes = a.cpu();
    require(bytes.size() >= kBytes, "allocation has no CPU mapping");
    std::vector<uint32_t> out(kCount);
    std::memcpy(out.data(), bytes.data(), kBytes);
    return out;
  }
};

s::View view(const Memory &memory, uint64_t offset, uint64_t bytes) {
  return {memory.allocation, kEncoding, s::Layout::RowMajor, 1,
          uint32_t(bytes), offset, bytes};
}

Buffer buffer(Owner owner, const Memory &memory, MemoryDomain domain,
              uint64_t offset, uint64_t bytes) {
  return {owner, view(memory, offset, bytes), domain};
}

u1::RuntimeFacts base_facts(uint64_t layout_bytes) {
  u1::RuntimeFacts facts;
  facts.model = nano::hcp::Model::Exl3Int8;
  facts.quant = s::QuantFormat::Exl3Int8;
  facts.plan_abi = 1;
  facts.workload = nano::hcp::Workload::Plain;
  facts.rows = 1;
  facts.arch = {0x1201, 0x1151, 0};
  facts.queues = {1, 1, 0};
  facts.usable_bytes = {1ull << 30, 1ull << 30, 0};
  facts.reserved_bytes = {0, 0, 0};
  facts.ctx = 128;
  facts.ctx_capacity = 128;
  facts.layers = 1;
  facts.residency = 0x5a5a;
  facts.allocation_epoch = kEpoch;
  facts.descriptor_fits = true;
  facts.descriptor_slots = 1;
  facts.descriptor_stride = 64;
  facts.route_admissible = true;
  facts.kernel_unfused_id = kHotKernel;
  facts.kernel_fold_id = 0;
  facts.layout_ok = true;
  facts.layout_bytes = layout_bytes;
  return facts;
}

u1::Subplan make_plan(const u1::RuntimeFacts &facts,
                      std::vector<nano::hcp::Step> steps, uint64_t kernel_id) {
  u1::Subplan plan;
  plan.id = kPlanId;
  plan.name = "native-direct";
  plan.phase = nano::hcp::specialize::PlanPhase::Decode;
  plan.rows = 1;
  plan.residency = facts.residency;
  plan.plan = {facts.model, 1, std::move(steps)};
  plan.validity = u1::impl::live_signature(facts);
  plan.kernel_id = kernel_id;
  return plan;
}

s::Registry make_registry() {
  s::Registry registry;
  require(registry.add({kHotKernel, contract(Device::R9700), 1, 1, 1, 64,
                        false, s::Resources{0, 0}}),
          "cannot register the R9700 kernel");
  require(registry.add({kColdKernel, contract(Device::Igpu), 1, 1, 1, 64,
                        false, s::Resources{0, 0}}),
          "cannot register the 8060S kernel");
  return registry;
}

struct Cases {
  bool n2 = false;
  bool n3a = false;
  bool n3b = false;
  bool n4 = false;
};

void report_case(const char *name, bool ok, const std::string &detail) {
  std::printf("ND_CASE name=%s ok=%d %s\n", name, ok ? 1 : 0, detail.c_str());
}

std::string stats_text(const NativeDirectBackend::Stats &stats) {
  return "dispatches=" + std::to_string(stats.dispatches) +
         " copies=" + std::to_string(stats.copies) +
         " signals=" + std::to_string(stats.signals) +
         " waits=" + std::to_string(stats.waits) +
         " retire_waits=" + std::to_string(stats.retire_waits) +
         " drains=" + std::to_string(stats.global_drains);
}

void check_drained(NativeQueue &queue, const char *name) {
  const auto stats = queue.stats();
  // `completed` is a fence generation and `submitted` a publication count, so
  // the drain test is against the last published generation.
  require(queue_drained(stats),
          std::string(name) + ": queue did not retire (completed=" +
              std::to_string(stats.completed) + " last=" +
              std::to_string(stats.last_published) + " slots=" +
              std::to_string(stats.slots_in_use) + ")");
}

// N2: two dependent dispatches on one physical compute FIFO.
void run_n2(Rig &rig, const KernelImage &step, const s::Registry &registry) {
  const auto input = rig.hot_visible(kBytes);
  const auto mid = rig.hot_visible(kBytes);
  const auto output = rig.hot_visible(kBytes);
  const auto weights = rig.hot_visible(64);
  rig.fill(input, 0x1234);

  NativeQueue queue(*rig.hot, 4);
  const Compute compute{hot_owner(), 1, kEpoch};
  const std::vector<NativeQueueRef> queues{{compute, &queue, {}}};

  const auto weights_buffer =
      buffer(hot_owner(), rig.memory(weights), MemoryDomain::visible_vram, 0, 64);
  const auto input_buffer = buffer(hot_owner(), rig.memory(input),
                                   MemoryDomain::visible_vram, 0, kBytes);
  const auto mid_buffer = buffer(hot_owner(), rig.memory(mid),
                                 MemoryDomain::visible_vram, 0, kBytes);
  const auto output_buffer = buffer(hot_owner(), rig.memory(output),
                                    MemoryDomain::visible_vram, 0, kBytes);

  const auto pack = [&](const Dispatch &op) {
    const auto &in = rig.memory(op.input.view.allocation.id);
    const auto &out = rig.memory(op.output.view.allocation.id);
    std::array<Bytes, 5> args{u64_bytes(in.va + op.input.view.offset),
                              u64_bytes(out.va + op.output.view.offset),
                              u32_bytes(kCount), u32_bytes(3), u32_bytes(1)};
    return pack_arguments(step, args, {1, 1, 1}, {kThreads, 1, 1});
  };
  const std::vector<DirectLaunch> launches{
      {kHotKernel, &step, {1, 1, 1}, {kThreads, 1, 1}, pack},
      {kHotKernel, &step, {1, 1, 1}, {kThreads, 1, 1}, pack}};

  const s::Ticket ticket{0x51, kEpoch};
  NativeDirectBackend backend(hot_owner(), cold_owner(), ticket, kEpoch, queues,
                              {}, rig.refs, {}, launches);

  const std::array<Dispatch, 2> chain{
      Dispatch{compute, 0, kHotKernel, contract(Device::R9700), weights_buffer,
               input_buffer, mid_buffer},
      Dispatch{compute, 1, kHotKernel, contract(Device::R9700), weights_buffer,
               mid_buffer, output_buffer}};
  auto program = build_chain(kPlanId, kEpoch, ticket, chain);
  require(program.has_value(), "cannot build the N2 chain");

  auto facts = base_facts(0);
  const auto plan = make_plan(facts, {{nano::hcp::Layer::Moe, Device::R9700, 0, {}},
                                      {nano::hcp::Layer::Moe, Device::R9700, 0, {0}}},
                              kHotKernel);
  const auto issue =
      execute_direct(plan, facts, registry, program->binding(), backend, backend);
  require(issue == Issue::Submitted,
          "N2 was rejected before submission: " + backend.last_error());
  require(backend.retire(), "N2 retire failed: " + backend.last_error());

  std::vector<uint32_t> expected(kCount);
  const auto source = rig.read(input);
  for (uint32_t i = 0; i < kCount; ++i)
    expected[i] = source[i] * 3u + 1u;
  for (uint32_t i = 0; i < kCount; ++i)
    expected[i] = expected[i] * 3u + 1u;
  require(rig.read(mid) == [&] {
    std::vector<uint32_t> mid_expected(kCount);
    for (uint32_t i = 0; i < kCount; ++i)
      mid_expected[i] = source[i] * 3u + 1u;
    return mid_expected;
  }(), "N2 intermediate result differs from the CPU reference");
  require(rig.read(output) == expected,
          "N2 result differs from the CPU reference");

  const auto stats = backend.stats();
  require(stats.dispatches == 2 && stats.copies == 0 && stats.signals == 0 &&
              stats.waits == 0 && stats.global_drains == 0,
          "N2 stats are not the expected direct shape");
  check_drained(queue, "N2");
  report_case("n2", true, stats_text(stats));
}

// N3: one SDMA copy, one fence, one dependent compute step.
void run_n3(Rig &rig, const KernelImage &step_hot,
            const KernelImage &step_cold, const s::Registry &registry,
            bool cross_device) {
  const auto source_id = rig.hot_visible(kBytes);
  const auto weights_hot = rig.hot_visible(64);
  const auto weights_cold = rig.cold_visible(64);
  const auto output_id = cross_device ? rig.cold_visible(kBytes)
                                      : rig.hot_visible(kBytes);
  const auto destination_id =
      cross_device ? rig.cold_shared(kBytes) : rig.hot_visible(kBytes);
  rig.fill(source_id, cross_device ? 0x3333 : 0x2222);
  rig.fill(destination_id, 0);

  NativeQueue hot_queue(*rig.hot, 4);
  std::unique_ptr<NativeQueue> cold_queue;
  NativeSdmaQueue outbound(*rig.hot, cross_device ? rig.cold.get() : nullptr);
  if (cross_device)
    cold_queue = std::make_unique<NativeQueue>(*rig.cold, 4, NativeQueue::default_ring_dwords, 4,
                                               rig.hot.get());

  const Compute hot_compute{hot_owner(), 1, kEpoch};
  const Compute cold_compute{cold_owner(), 2, kEpoch};
  const Sdma send{hot_owner(), 3, kEpoch};
  std::vector<NativeQueueRef> compute_queues{
      {hot_compute, &hot_queue, cross_device ? std::optional<Device>(Device::Igpu)
                                             : std::nullopt}};
  if (cold_queue)
    compute_queues.push_back(
        {cold_compute, cold_queue.get(),
         cross_device ? std::optional<Device>(Device::R9700) : std::nullopt});
  const std::vector<NativeSdmaRef> sdma_queues{
      {send, &outbound, cross_device ? std::optional<Device>(Device::Igpu)
                                     : std::nullopt}};
  const auto &compute = cross_device ? cold_compute : hot_compute;
  const auto &weights_id = cross_device ? weights_cold : weights_hot;
  const auto &weights_buffer =
      buffer(cross_device ? cold_owner() : hot_owner(), rig.memory(weights_id),
             MemoryDomain::visible_vram, 0, 64);
  const auto destination_domain =
      cross_device ? MemoryDomain::gtt : MemoryDomain::visible_vram;
  const auto source_buffer = buffer(hot_owner(), rig.memory(source_id),
                                    MemoryDomain::visible_vram, 0, kBytes);
  const auto destination_buffer =
      buffer(cross_device ? cold_owner() : hot_owner(),
             rig.memory(destination_id), destination_domain, 0, kBytes);
  const auto output_buffer =
      buffer(cross_device ? cold_owner() : hot_owner(), rig.memory(output_id),
             MemoryDomain::visible_vram, 0, kBytes);

  const auto &image = cross_device ? step_cold : step_hot;
  const auto pack = [&](const Dispatch &op) {
    const auto &in = rig.memory(op.input.view.allocation.id);
    const auto &out = rig.memory(op.output.view.allocation.id);
    std::array<Bytes, 5> args{u64_bytes(in.va + op.input.view.offset),
                              u64_bytes(out.va + op.output.view.offset),
                              u32_bytes(kCount), u32_bytes(5), u32_bytes(2)};
    return pack_arguments(image, args, {1, 1, 1}, {kThreads, 1, 1});
  };
  const auto kernel_id = cross_device ? kColdKernel : kHotKernel;
  const std::vector<DirectLaunch> launches{
      {kernel_id, &image, {1, 1, 1}, {kThreads, 1, 1}, pack}};

  // The fence slot belongs to the queue that signals it, not to the waiter.
  const Fence fence{hot_owner(), 1, kEpoch};
  const std::vector<NativeFenceRef> fences{{fence}};
  const s::Ticket ticket{0x52, kEpoch};
  NativeDirectBackend backend(hot_owner(), cold_owner(), ticket, kEpoch,
                              compute_queues, sdma_queues, rig.refs, fences,
                              launches);

  const Copy copy{send, source_buffer, destination_buffer, kBytes};
  const Dispatch dispatch{compute, 0, kernel_id, contract(cross_device ? Device::Igpu : Device::R9700),
                          weights_buffer, destination_buffer, output_buffer};
  DirectProgram<2, 1> program{kPlanId, kEpoch, ticket, {copy, dispatch},
                              {{{0, 1, fence}}}};

  auto facts = base_facts(cross_device ? kBytes : 0);
  const auto plan = make_plan(
      facts,
      {{nano::hcp::Layer::Moe,
        cross_device ? Device::Igpu : Device::R9700, 0, {}}},
      kHotKernel);
  const auto issue =
      execute_direct(plan, facts, registry, program.binding(), backend, backend);
  require(issue == Issue::Submitted,
          std::string("N3") + (cross_device ? "b" : "a") +
              " was rejected before submission: " + backend.last_error());
  require(backend.retire(),
          std::string("N3") + (cross_device ? "b" : "a") +
              " retire failed: " + backend.last_error());

  require(rig.read(destination_id) == rig.read(source_id),
          "N3 copy is not byte-exact");
  std::vector<uint32_t> expected(kCount);
  const auto copied = rig.read(destination_id);
  for (uint32_t i = 0; i < kCount; ++i)
    expected[i] = copied[i] * 5u + 2u;
  require(rig.read(output_id) == expected,
          "N3 compute result differs from the CPU reference");

  const auto stats = backend.stats();
  require(stats.dispatches == 1 && stats.copies == 1 && stats.signals == 1 &&
              stats.waits == 1 && stats.global_drains == 0,
          "N3 stats are not the expected direct shape");
  check_drained(hot_queue, "N3 hot");
  if (cold_queue)
    check_drained(*cold_queue, "N3 cold");
  report_case(cross_device ? "n3b" : "n3a", true, stats_text(stats));
}

// N4: the routed MoE shape. The combine writes a distinct final buffer rather
// than hot.output because bind_direct rejects an output that aliases weights,
// and the two-input combine needs hot.output as an input.
struct MoeBuffers {
  uint64_t hot_weights, cold_weights, hot_input, cold_input, hot_output,
      cold_output, join_input, final;
};

void fill_moe(Rig &rig, const MoeBuffers &b, uint32_t seed) {
  rig.fill(b.hot_weights, 0x9001);
  rig.fill(b.cold_weights, 0x9002);
  rig.fill(b.hot_input, seed);
  rig.fill(b.cold_input, 0xdead);
  rig.fill(b.hot_output, 0);
  rig.fill(b.cold_output, 0);
  rig.fill(b.join_input, 0);
  rig.fill(b.final, 0);
}

void check_moe(Rig &rig, const MoeBuffers &b) {
  const auto hot_in = rig.read(b.hot_input);
  const auto hot_out = rig.read(b.hot_output);
  const auto cold_out = rig.read(b.cold_output);
  const auto final = rig.read(b.final);
  require(rig.read(b.cold_input) == hot_in,
          "N4 distribute copy is not byte-exact");
  require(rig.read(b.join_input) == cold_out,
          "N4 collect copy is not byte-exact");
  for (uint32_t i = 0; i < kCount; ++i) {
    const uint32_t expect_hot = hot_in[i] * 3u + 1u;
    const uint32_t expect_cold = hot_in[i] * 7u + 5u;
    require(hot_out[i] == expect_hot,
            "N4 hot expert differs at " + std::to_string(i));
    require(cold_out[i] == expect_cold,
            "N4 cold expert differs at " + std::to_string(i));
    require(final[i] == expect_hot + expect_cold,
            "N4 combine differs at " + std::to_string(i));
  }
}

MoeBuffers make_moe_buffers(Rig &rig) {
  return {rig.hot_visible(64), rig.cold_visible(64), rig.hot_visible(kBytes),
          rig.cold_shared(kBytes), rig.hot_visible(kBytes),
          rig.cold_visible(kBytes), rig.hot_shared(kBytes),
          rig.hot_visible(kBytes)};
}

void run_n4(Rig &rig, const KernelImage &moe_hot, const KernelImage &moe_cold,
            const s::Registry &registry, bool ab, uint64_t iterations) {
  const auto b = make_moe_buffers(rig);

  NativeQueue primary(*rig.hot, 4);
  NativeQueue peer(*rig.cold, 4, NativeQueue::default_ring_dwords, 4, rig.hot.get());
  NativeSdmaQueue outbound(*rig.hot, rig.cold.get());
  NativeSdmaQueue inbound(*rig.cold, rig.hot.get());

  const Compute hot_compute{hot_owner(), 1, kEpoch};
  const Compute cold_compute{cold_owner(), 2, kEpoch};
  const Sdma send{hot_owner(), 3, kEpoch};
  const Sdma collect{cold_owner(), 4, kEpoch};
  const std::vector<NativeQueueRef> compute_queues{
      {hot_compute, &primary, Device::Igpu},
      {cold_compute, &peer, Device::R9700}};
  const std::vector<NativeSdmaRef> sdma_queues{
      {send, &outbound, Device::Igpu}, {collect, &inbound, Device::R9700}};
  const std::vector<NativeFenceRef> fences{
      {{hot_owner(), 1, kEpoch}}, {{cold_owner(), 2, kEpoch}},
      {{cold_owner(), 3, kEpoch}}};
  const Fence send_fence{hot_owner(), 1, kEpoch};
  const Fence cold_fence{cold_owner(), 2, kEpoch};
  const Fence collect_fence{cold_owner(), 3, kEpoch};

  const auto hot_weights =
      buffer(hot_owner(), rig.memory(b.hot_weights), MemoryDomain::visible_vram,
             0, 64);
  const auto cold_weights =
      buffer(cold_owner(), rig.memory(b.cold_weights),
             MemoryDomain::visible_vram, 0, 64);
  const auto hot_input =
      buffer(hot_owner(), rig.memory(b.hot_input), MemoryDomain::visible_vram,
             0, kBytes);
  const auto cold_input =
      buffer(cold_owner(), rig.memory(b.cold_input), MemoryDomain::gtt, 0,
             kBytes);
  const auto hot_output =
      buffer(hot_owner(), rig.memory(b.hot_output), MemoryDomain::visible_vram,
             0, kBytes);
  const auto cold_output =
      buffer(cold_owner(), rig.memory(b.cold_output),
             MemoryDomain::visible_vram, 0, kBytes);
  const auto join_input =
      buffer(hot_owner(), rig.memory(b.join_input), MemoryDomain::gtt, 0,
             kBytes);
  const auto final_output =
      buffer(hot_owner(), rig.memory(b.final), MemoryDomain::visible_vram, 0,
             kBytes);

  const auto pack_expert = [&](const Dispatch &op, uint32_t mul, uint32_t add,
                               const KernelImage &image, uint32_t mode) {
    const auto &a = mode ? rig.memory(op.weights.view.allocation.id)
                         : rig.memory(op.input.view.allocation.id);
    const auto &bptr = mode ? rig.memory(op.input.view.allocation.id)
                            : rig.memory(op.weights.view.allocation.id);
    const auto &out = rig.memory(op.output.view.allocation.id);
    std::array<Bytes, 7> args{
        u64_bytes(a.va + (mode ? op.weights.view.offset : op.input.view.offset)),
        u64_bytes(bptr.va + (mode ? op.input.view.offset : op.weights.view.offset)),
        u64_bytes(out.va + op.output.view.offset), u32_bytes(kCount),
        u32_bytes(mode), u32_bytes(mul), u32_bytes(add)};
    return pack_arguments(image, args, {1, 1, 1}, {kThreads, 1, 1});
  };
  const auto pack_hot = [&](const Dispatch &op) {
    return pack_expert(op, 3, 1, moe_hot, 0);
  };
  const auto pack_cold = [&](const Dispatch &op) {
    return pack_expert(op, 7, 5, moe_cold, 0);
  };
  const auto pack_join = [&](const Dispatch &op) {
    return pack_expert(op, 0, 0, moe_hot, 1);
  };
  const std::vector<DirectLaunch> launches{
      {kHotKernel, &moe_hot, {1, 1, 1}, {kThreads, 1, 1}, pack_hot},
      {kColdKernel, &moe_cold, {1, 1, 1}, {kThreads, 1, 1}, pack_cold},
      {kHotKernel, &moe_hot, {1, 1, 1}, {kThreads, 1, 1}, pack_join}};

  const s::Ticket ticket{0x54, kEpoch};
  const auto facts = base_facts(2 * kBytes);
  const auto plan = make_plan(
      facts,
      {{nano::hcp::Layer::Moe, Device::R9700, 0, {}},
       {nano::hcp::Layer::Moe, Device::Igpu, 1, {}},
       {nano::hcp::Layer::Moe, Device::R9700, 0, {0, 1}}},
      kHotKernel);

  const Copy distribute{send, hot_input, cold_input, kBytes};
  const Dispatch hot{hot_compute, 0, kHotKernel, contract(Device::R9700),
                     hot_weights, hot_input, hot_output};
  const Dispatch cold{cold_compute, 1, kColdKernel, contract(Device::Igpu),
                      cold_weights, cold_input, cold_output};
  const Copy collect_copy{collect, cold_output, join_input, kBytes};
  const Dispatch join{hot_compute, 2, kHotKernel, contract(Device::R9700),
                      hot_output, join_input, final_output};
  DirectProgram<5, 3> program{
      kPlanId, kEpoch, ticket, {distribute, hot, cold, collect_copy, join},
      {{{0, 2, send_fence}, {2, 3, cold_fence}, {3, 4, collect_fence}}}};

  fill_moe(rig, b, 0x4444);
  NativeDirectBackend backend(hot_owner(), cold_owner(), ticket, kEpoch,
                              compute_queues, sdma_queues, rig.refs, fences,
                              launches);
  const auto issue =
      execute_direct(plan, facts, registry, program.binding(), backend, backend);
  require(issue == Issue::Submitted,
          "N4 was rejected before submission: " + backend.last_error());
  require(backend.retire(), "N4 retire failed: " + backend.last_error());
  check_moe(rig, b);
  const auto stats = backend.stats();
  require(stats.dispatches == 3 && stats.copies == 2 && stats.signals == 3 &&
              stats.waits == 3 && stats.global_drains == 0,
          "N4 stats are not the expected direct shape");
  check_drained(primary, "N4 primary");
  check_drained(peer, "N4 peer");
  report_case("n4", true, stats_text(stats));

  if (!ab)
    return;

  // A submission-shape microbenchmark, not a model A/B. The baseline keeps the
  // same native queues but synchronizes each stage from the host, which is the
  // shape the direct path replaces.
  const auto hot_args = [&](const Memory &in, const Memory &out, uint32_t mul,
                            uint32_t add, uint32_t mode) -> Bytes {
    std::array<Bytes, 7> args{
        u64_bytes(in.va), u64_bytes(in.va), u64_bytes(out.va),
        u32_bytes(kCount), u32_bytes(mode), u32_bytes(mul), u32_bytes(add)};
    auto packed = pack_arguments(moe_hot, args, {1, 1, 1}, {kThreads, 1, 1});
    require(packed.has_value(), "baseline hot kernarg pack failed");
    return *packed;
  };
  const auto cold_args = [&](const Memory &in, const Memory &out) -> Bytes {
    std::array<Bytes, 7> args{
        u64_bytes(in.va), u64_bytes(in.va), u64_bytes(out.va),
        u32_bytes(kCount), u32_bytes(0), u32_bytes(7), u32_bytes(5)};
    auto packed = pack_arguments(moe_cold, args, {1, 1, 1}, {kThreads, 1, 1});
    require(packed.has_value(), "baseline cold kernarg pack failed");
    return *packed;
  };
  const auto join_args = [&](const Memory &a, const Memory &b_mem,
                             const Memory &out) -> Bytes {
    std::array<Bytes, 7> args{u64_bytes(a.va), u64_bytes(b_mem.va),
                              u64_bytes(out.va), u32_bytes(kCount),
                              u32_bytes(1), u32_bytes(0), u32_bytes(0)};
    auto packed = pack_arguments(moe_hot, args, {1, 1, 1}, {kThreads, 1, 1});
    require(packed.has_value(), "baseline join kernarg pack failed");
    return *packed;
  };

  uint64_t direct_ns = 0, baseline_ns = 0;
  for (uint64_t i = 0; i < iterations; ++i) {
    fill_moe(rig, b, 0x5000 + uint32_t(i));
    const auto start = Clock::now();
    NativeDirectBackend timed(hot_owner(), cold_owner(), ticket, kEpoch,
                              compute_queues, sdma_queues, rig.refs, fences,
                              launches);
    const auto timed_issue = execute_direct(plan, facts, registry,
                                            program.binding(), timed, timed);
    require(timed_issue == Issue::Submitted, "N4 A/B direct was rejected");
    require(timed.retire(), "N4 A/B direct retire failed");
    const auto direct_end = Clock::now();
    check_moe(rig, b);
    direct_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(direct_end - start)
            .count());

    fill_moe(rig, b, 0x5000 + uint32_t(i));
    const auto base_start = Clock::now();
    const auto copy_fence =
        outbound.copy(rig.allocation(b.hot_input), rig.allocation(b.cold_input),
                      kBytes);
    outbound.wait(copy_fence);
    const auto hot_fence =
        primary.submit_bytes(moe_hot,
                             hot_args(rig.memory(b.hot_input),
                                      rig.memory(b.hot_output), 3, 1, 0),
                             {1, 1, 1}, {kThreads, 1, 1});
    const auto cold_fence_native =
        peer.submit_bytes(moe_cold,
                          cold_args(rig.memory(b.cold_input),
                                    rig.memory(b.cold_output)),
                          {1, 1, 1}, {kThreads, 1, 1});
    primary.wait(hot_fence);
    peer.wait(cold_fence_native);
    const auto collect_fence_native =
        inbound.copy(rig.allocation(b.cold_output), rig.allocation(b.join_input),
                     kBytes);
    inbound.wait(collect_fence_native);
    const auto join_fence =
        primary.submit_bytes(moe_hot,
                             join_args(rig.memory(b.hot_output),
                                       rig.memory(b.join_input),
                                       rig.memory(b.final)),
                             {1, 1, 1}, {kThreads, 1, 1});
    primary.wait(join_fence);
    const auto base_end = Clock::now();
    check_moe(rig, b);
    baseline_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(base_end - base_start)
            .count());
  }
  const double direct_us = double(direct_ns) / 1000.0 / double(iterations);
  const double baseline_us = double(baseline_ns) / 1000.0 / double(iterations);
  std::printf("ND_AB name=n4 iterations=%" PRIu64 " direct_us=%.3f "
              "baseline_us=%.3f ratio=%.3f note=submission-shape-microbench\n",
              iterations, direct_us, baseline_us,
              baseline_us > 0 ? direct_us / baseline_us : 0.0);
}

int self_test() {
  // The CPU test must not inherit an opt-in from the developer's shell.
  unsetenv("UKA_NATIVE_DIRECT");
  const bool default_gate = native_direct_enabled();
  setenv("UKA_NATIVE_DIRECT", "1", 1);
  const bool enabled_gate = native_direct_enabled();
  unsetenv("UKA_NATIVE_DIRECT");
  require(!default_gate, "UKA_NATIVE_DIRECT must default to off");
  require(enabled_gate, "UKA_NATIVE_DIRECT=1 must enable the gate");

  KernelImage image{};
  image.kernarg_size = 64;
  image.arguments = {
      {0, 8, "global_buffer", false, "read"},   {8, 8, "global_buffer", false, "write"},
      {16, 4, "by_value", false, ""},       {20, 4, "by_value", false, ""},
      {24, 4, "by_value", false, ""},       {32, 4, "hidden_block_count_x", true, ""},
      {36, 4, "hidden_block_count_y", true, ""},
      {40, 4, "hidden_block_count_z", true, ""},
      {44, 2, "hidden_group_size_x", true, ""},
      {46, 2, "hidden_group_size_y", true, ""},
      {48, 2, "hidden_group_size_z", true, ""},
      {50, 2, "hidden_grid_dims", true, ""},
      {52, 4, "hidden_dynamic_lds_size", true, ""},
      {56, 8, "hidden_global_offset_x", true, ""}};
  image.explicit_argument_count = 5;
  const std::array<Bytes, 5> args{
      u64_bytes(0x1122334455667788ull), u64_bytes(0x99aabbccddeeff00ull),
      u32_bytes(7), u32_bytes(9), u32_bytes(11)};
  const auto packed = pack_arguments(image, args, {2, 3, 4}, {32, 8, 2}, 96);
  require(packed.has_value(), "pack_arguments rejected a valid segment");
  require(packed->size() == 64, "pack_arguments returned the wrong size");
  uint64_t first = 0;
  std::memcpy(&first, packed->data(), 8);
  require(first == 0x1122334455667788ull, "first explicit pointer moved");
  uint32_t block_x = 0;
  std::memcpy(&block_x, packed->data() + 32, 4);
  require(block_x == 2, "hidden block count x is wrong");
  uint16_t group_x = 0;
  std::memcpy(&group_x, packed->data() + 44, 2);
  require(group_x == 32, "hidden group size x is wrong");
  uint16_t dims = 0;
  std::memcpy(&dims, packed->data() + 50, 2);
  require(dims == 3, "hidden grid dims is wrong");
  uint32_t lds = 0;
  std::memcpy(&lds, packed->data() + 52, 4);
  require(lds == 96, "hidden dynamic LDS is wrong");
  const std::array<Bytes, 4> short_args{};
  require(!pack_arguments(image, short_args, {1, 1, 1}, {1, 1, 1}).has_value(),
          "pack_arguments accepted a short argument list");

  // Fence units. `completed` is a generation, `submitted` a publication count;
  // a drain test that compares them is wrong in both directions. A queue that
  // published two generations in one publication reports submitted=1,
  // completed=2, and an idle queue that published nothing reports 0 and 0.
  QueueStats idle{};
  require(queue_drained(idle), "an untouched queue is not drained");
  QueueStats one_publication_two_fences{};
  one_publication_two_fences.submitted = 1;
  one_publication_two_fences.completed = 2;
  one_publication_two_fences.last_published = 2;
  require(queue_drained(one_publication_two_fences),
          "a retired publication was called outstanding");
  QueueStats skipped{};
  skipped.submitted = 3;
  skipped.completed = 5;
  skipped.last_published = 5;
  require(queue_drained(skipped), "a skipped generation was called outstanding");
  QueueStats pending{};
  pending.submitted = 4;
  pending.completed = 3;
  pending.last_published = 4;
  require(!queue_drained(pending), "an unretired generation was called drained");
  QueueStats in_flight{};
  in_flight.submitted = 4;
  in_flight.completed = 4;
  in_flight.last_published = 4;
  in_flight.slots_in_use = 1;
  require(!queue_drained(in_flight),
          "a queue with a slot in flight was called drained");
  std::printf("ND_SELFTEST gate_default=%d gate_enabled=%d pack=1 drain=1\n",
              default_gate ? 1 : 0, enabled_gate ? 1 : 0);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string arch = "auto";
  std::string hsaco_dir = ".";
  bool ab = true;
  uint64_t iterations = 6;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--self-test") {
      try {
        return self_test();
      } catch (const std::exception &error) {
        std::printf("ND_SELFTEST ok=0 reason=%s\n", error.what());
        return 1;
      }
    }
    if (arg == "--arch" && i + 1 < argc) {
      arch = argv[++i];
      continue;
    }
    if (arg == "--hsaco-dir" && i + 1 < argc) {
      hsaco_dir = argv[++i];
      continue;
    }
    if (arg == "--iterations" && i + 1 < argc) {
      iterations = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    if (arg == "--skip-ab") {
      ab = false;
      continue;
    }
    std::fprintf(stderr,
                 "usage: %s [--self-test] [--arch auto|gfx1201|gfx1151] "
                 "--hsaco-dir DIR [--iterations N] [--skip-ab]\n",
                 argv[0]);
    return 2;
  }
  if (!iterations) {
    std::fprintf(stderr, "--iterations must be positive\n");
    return 2;
  }
  try {
    const auto hot_target = find_target(arch);
    if (!hot_target || hot_target->arch != "gfx1201") {
      std::fprintf(stderr, "no supported R9700 on this machine\n");
      return 77;
    }
    std::optional<Target> cold_target;
    try {
      cold_target = Target{"gfx1151", find_native_node(110501)};
    } catch (const std::exception &) {
      cold_target.reset();
    }
    const auto hot_path = std::filesystem::path(hsaco_dir) /
                          ("native_direct_probe." + hot_target->arch + ".hsaco");
    const auto hot_bytes = read_file(hot_path);
    std::printf("ND_TARGET hot=%s node=%s cold=%s hsaco=%s\n",
                hot_target->arch.c_str(), hot_target->node.c_str(),
                cold_target ? cold_target->arch.c_str() : "absent",
                hot_path.c_str());
    const auto step_hot = load_hsaco(hot_bytes, hot_target->arch, "uka_nd_step");
    const auto moe_hot = load_hsaco(hot_bytes, hot_target->arch, "uka_nd_moe");
    KernelImage step_cold{}, moe_cold{};
    if (cold_target) {
      const auto cold_path =
          std::filesystem::path(hsaco_dir) /
          ("native_direct_probe." + cold_target->arch + ".hsaco");
      const auto cold_bytes = read_file(cold_path);
      step_cold = load_hsaco(cold_bytes, cold_target->arch, "uka_nd_step");
      moe_cold = load_hsaco(cold_bytes, cold_target->arch, "uka_nd_moe");
    }

    Rig rig(*hot_target, cold_target ? &*cold_target : nullptr);
    const auto registry = make_registry();
    Cases cases;
    try {
      run_n2(rig, step_hot, registry);
      cases.n2 = true;
    } catch (const std::exception &error) {
      report_case("n2", false, std::string("reason=") + error.what());
    }
    try {
      run_n3(rig, step_hot, step_cold, registry, false);
      cases.n3a = true;
    } catch (const std::exception &error) {
      report_case("n3a", false, std::string("reason=") + error.what());
    }
    if (cold_target) {
      try {
        run_n3(rig, step_hot, step_cold, registry, true);
        cases.n3b = true;
      } catch (const std::exception &error) {
        report_case("n3b", false, std::string("reason=") + error.what());
      }
      try {
        run_n4(rig, moe_hot, moe_cold, registry, ab, iterations);
        cases.n4 = true;
      } catch (const std::exception &error) {
        report_case("n4", false, std::string("reason=") + error.what());
      }
    } else {
      std::printf("ND_SKIP name=n3b reason=no-8060s\n");
      std::printf("ND_SKIP name=n4 reason=no-8060s\n");
    }
    const bool two_gpu = cases.n2 && cases.n3a && cases.n3b && cases.n4;
    const bool single_gpu = cases.n2 && cases.n3a;
    std::printf("ND_RESULT ok=%d n2=%d n3a=%d n3b=%d n4=%d\n", two_gpu ? 1 : 0,
                cases.n2 ? 1 : 0, cases.n3a ? 1 : 0, cases.n3b ? 1 : 0,
                cases.n4 ? 1 : 0);
    if (two_gpu)
      return 0;
    // A single-GPU machine can still prove N2/N3a; CTest treats 77 as a skip
    // for the two-GPU cases it cannot run.
    return cold_target ? 1 : (single_gpu ? 77 : 1);
  } catch (const std::exception &error) {
    std::printf("ND_FAIL reason=%s\n", error.what());
    return 1;
  }
}
