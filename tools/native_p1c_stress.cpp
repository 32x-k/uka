#include "abi/pm4.hpp"
#include "kernel_parity_fixture.hpp"
#include "native.hpp"
#include "ref/ring.hpp"
#include "submission.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string_view>
#include <vector>

namespace {
using namespace uka::amd;
using Clock = std::chrono::steady_clock;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}
uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
uint32_t pattern_a(uint32_t generation, uint32_t lane, uint32_t index) {
  return mix32(0x120101c0u ^ generation * 0x9e3779b9u ^ lane * 0x85ebca6bu ^
               index * 0x27d4eb2du);
}
uint32_t pattern_b(uint32_t generation, uint32_t lane, uint32_t index) {
  return mix32(0x65115001u ^ generation * 0xc2b2ae35u ^ lane * 0x165667b1u ^
               index * 0x27d4eb2fu);
}
constexpr size_t element_count = parity::groups * parity::threads;
constexpr std::array<uint32_t, 3> groups{parity::groups, 1, 1};
constexpr std::array<uint32_t, 3> threads{parity::threads, 1, 1};

void write_report(const std::filesystem::path &path, const std::string &text) {
  if (path.empty())
    return;
  std::ofstream file(path);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file << text;
}

void ring_model_test(std::ostringstream &report) {
  constexpr uint32_t capacity = 1024, stride = 60;
  std::vector<uint32_t> ring(capacity);
  uint64_t write = 0, read_absolute = 0;
  uint32_t read = 0;
  bool used_tail_padding = false;
  while (write < capacity * 5) {
    while (!has_ring_space(write, read, stride, capacity)) {
      require(ring[read] == uint32_t(read_absolute),
              "ring model overwritten an unconsumed dword");
      read = tinygrad_ref::ring_index(read + 1, capacity);
      ++read_absolute;
    }
    const auto tail = ring_tail_padding(write, stride, capacity);
    require(tail != UINT32_MAX, "ring model rejected a valid stride");
    used_tail_padding |= tail != 0;
    for (uint32_t i = 0; i < tail + stride; ++i)
      ring[tinygrad_ref::ring_index(write + i, capacity)] =
          uint32_t(write + i);
    write += tail + stride;
  }
  while (read_absolute != write) {
    require(ring[read] == uint32_t(read_absolute),
            "ring model token mismatch after wraparound");
    read = tinygrad_ref::ring_index(read + 1, capacity);
    ++read_absolute;
  }
  require(write > capacity * 4, "ring model did not exceed four wraparounds");
  require(used_tail_padding, "ring model did not exercise tail padding");
  report << "ring_model_capacity_dwords=" << capacity << "\n"
         << "ring_model_written_dwords=" << write << "\n"
         << "ring_model_wraparound=pass\n";
}

void fence_slot_model_test(std::ostringstream &report) {
  FenceSlots<4> slots;
  std::array<uint64_t, 4> retirement{};
  std::array<unsigned, 4> uses{};
  uint64_t next = 1, completed = 0;
  auto submit_one = [&] {
    auto slot = slots.reserve(next, completed);
    require(slot.has_value(), "fence slot reservation failed despite retirement");
    require(retirement[*slot] <= completed,
            "fence slot reused before its retirement fence");
    retirement[*slot] = next;
    ++uses[*slot];
    ++next;
  };
  for (unsigned i = 0; i < 4; ++i)
    submit_one();
  for (unsigned wave = 0; wave < 128; ++wave) {
    require(!slots.reserve(next, completed).has_value(),
            "fence slot allocator permitted an in-flight slot overwrite");
    completed += 2;
    submit_one();
    submit_one();
  }
  require(std::all_of(uses.begin(), uses.end(), [](unsigned n) { return n; }),
          "fence slot stress did not reuse every slot");
  report << "fence_slots=4\n"
         << "fence_slot_generations=" << next - 1 << "\n"
         << "fence_slot_reuse_model=pass\n";
}

void diagnostics_model_test(std::ostringstream &report) {
  Recorder recorder;
  for (unsigned i = 0; i < 300; ++i)
    recorder.add(123, 120001, 7, i % 2 ? Action::submit : Action::complete,
                 0x1000 + i, i, i / 2);
  auto records = recorder.snapshot();
  require(records.size() == 256 && records.front().sequence == 45 &&
              records.back().sequence == 300,
          "flight recorder is not bounded to the newest 256 events");
  require(std::is_sorted(records.begin(), records.end(),
                         [](const Record &a, const Record &b) {
                           return a.sequence < b.sequence;
                         }),
          "flight recorder sequence is not monotonic");
  CrashContext ctx;
  ctx.build = "cpu-self-test";
  ctx.kfd = "model";
  ctx.gpu = 123;
  ctx.arch = 120001;
  ctx.queue = 7;
  ctx.read_pointer = 17;
  ctx.write_pointer = 71;
  ctx.completed = 17;
  ctx.pending_fence = 18;
  ctx.pending_pm4 = "1 indirect dispatch";
  ctx.signals = "fence 18 pending";
  ctx.va_fault = "none";
  const auto bundle = crash_bundle(recorder, ctx);
  const std::array<std::string_view, 13> required{
      "UKA_NATIVE_CRASH_BUNDLE_V1\n", "build=cpu-self-test\n",
      "kfd=model\n", "queue gpu=123 arch=120001 id=7 rptr=17 wptr=71",
      "pending_pm4=1 indirect dispatch\n", "pending_sdma=none\n",
      "signals=fence 18 pending\n", "va_fault=none\n",
      "recorder_events=256", "recorder_begin\n", " action=submit ",
      " action=complete ", "recorder_end\n"};
  for (auto needle : required)
    require(bundle.find(needle) != std::string::npos,
            "crash bundle is missing required field: " + std::string(needle));
  QueueTimeout timeout(18, 17, 71, 17);
  require(timeout.fence == 18 && timeout.completed == 17 &&
              timeout.write_pointer == 71 && timeout.read_pointer == 17 &&
              std::string_view(timeout.what()).find("completion fence timeout") !=
                  std::string_view::npos,
          "timeout diagnostic does not preserve queue state");
  report << "flight_recorder_bound=256\n"
         << "flight_recorder_snapshot=pass\n"
         << "crash_bundle_format=pass\n"
         << "timeout_diagnostic_format=pass\n";
}

void architecture_model_test(std::ostringstream &report) {
  constexpr auto gfx1151 = abi::pm4(110501), gfx1201 = abi::pm4(120001);
  require(gfx1151.release_event != gfx1201.release_event,
          "architecture-specific release events are not distinct");
  constexpr abi::ComputeDispatch dispatch{
      0x123456789a00, 0xabcd12345678, 0, 1, 4, 0x40, 513, {4, 1, 1}, {64, 1, 1}};
  static_assert(abi::packet3(0x10, 59) == 0xc03a1000);
  static_assert(abi::signal_packet(gfx1151, 0x1000, 1).size() == 10);
  static_assert(abi::dispatch_packet(gfx1201, dispatch, 0x1000, 1).size() ==
                58);
  require(parity::target("gfx1151") == 110501 &&
              parity::target("gfx1201") == 120001,
          "stress target mapping does not cover both architectures");
  require(pattern_a(0, 0, 0) != pattern_a(1, 0, 0) &&
              pattern_b(0, 0, 0) != pattern_b(0, 1, 0),
          "memory visibility patterns are not generation or lane distinct");
  report << "architectures=gfx1201,gfx1151\n"
         << "pm4_architecture_model=pass\n"
         << "memory_visibility_pattern_model=pass\n";
}

int cpu_self_test(const std::filesystem::path &report_path) {
  std::ostringstream report;
  report << "UKA_NATIVE_P1C_CPU_SELFTEST_V1\n"
         << "mode=cpu-self-test\n"
         << "gpu_execution=not_attempted\n";
  ring_model_test(report);
  fence_slot_model_test(report);
  diagnostics_model_test(report);
  architecture_model_test(report);
  report << "result=pass\n";
  write_report(report_path, report.str());
  std::cout << "P1c CPU self-test passed\n";
  return 0;
}

std::filesystem::path find_node(uint32_t target) {
  std::filesystem::path found;
  for (const auto &node : std::filesystem::directory_iterator(
           "/sys/class/kfd/kfd/topology/nodes")) {
    std::ifstream props(node.path() / "properties");
    std::string key;
    uint64_t value;
    while (props >> key >> value)
      if (key == "gfx_target_version" && value == target) {
        if (!found.empty())
          throw std::runtime_error("multiple KFD nodes for architecture");
        found = node.path();
      }
  }
  if (found.empty())
    throw std::runtime_error("requested KFD architecture unavailable");
  return found;
}

struct Lane {
  NativeAllocation a, b, out;
  uint64_t fence = 0;
  uint32_t generation = 0;
  bool active = false;
  Lane(NativeDevice &device, uint32_t index)
      : a(device.allocate(sizeof(parity::Data), MemoryDomain::visible_vram)),
        b(device.allocate(sizeof(parity::Data), MemoryDomain::gtt)),
        out(device.allocate(sizeof(parity::Data),
                            index % 2 ? MemoryDomain::gtt
                                      : MemoryDomain::visible_vram)) {
    require(a.cpu().size() >= sizeof(parity::Data) &&
                b.cpu().size() >= sizeof(parity::Data) &&
                out.cpu().size() >= sizeof(parity::Data),
            "CPU-visible allocation is not mapped");
  }
  std::array<uint64_t, 3> arguments() const {
    return {a.va(), b.va(), out.va()};
  }
};
std::span<uint32_t> words(NativeAllocation &memory) {
  return {reinterpret_cast<uint32_t *>(memory.cpu().data()), element_count};
}
void fill_lane(Lane &lane, uint32_t generation, uint32_t lane_index) {
  auto av = words(lane.a), bv = words(lane.b), ov = words(lane.out);
  for (uint32_t i = 0; i < element_count; ++i) {
    av[i] = pattern_a(generation, lane_index, i);
    bv[i] = pattern_b(generation, lane_index, i);
    ov[i] = ~(av[i] + bv[i]);
  }
}
std::span<const uint32_t> const_words(const NativeAllocation &memory) {
  return {reinterpret_cast<const uint32_t *>(memory.cpu().data()), element_count};
}
void verify_lane(const Lane &lane, uint32_t generation,
                 uint32_t lane_index) {
  const auto av = const_words(lane.a), bv = const_words(lane.b),
             ov = const_words(lane.out);
  for (uint32_t i = 0; i < element_count; ++i) {
    const uint32_t expected = av[i] + bv[i];
    if (ov[i] != expected) {
      std::ostringstream error;
      error << "memory visibility mismatch lane=" << lane_index
            << " generation=" << generation << " index=" << i << " expected=0x"
            << std::hex << expected << " actual=0x" << ov[i];
      throw std::runtime_error(error.str());
    }
  }
}
void drain_lane(NativeQueue &queue, Lane &lane, uint32_t lane_index,
                uint64_t &verified) {
  if (!lane.active)
    return;
  queue.wait(lane.fence);
  verify_lane(lane, lane.generation, lane_index);
  ++verified;
  lane.active = false;
}
uint64_t parse_unsigned(const char *text, const char *name) {
  size_t end = 0;
  const auto value = std::stoull(text, &end);
  if (!end || text[end] || value > UINT32_MAX)
    throw std::invalid_argument(std::string("invalid ") + name);
  return value;
}
struct GpuOptions {
  uint32_t cycles = 24, ring_dwords = 1024, lanes = 32;
  std::string build = "unknown";
};
GpuOptions parse_options(int argc, char **argv, int first) {
  GpuOptions result;
  for (int i = first; i < argc; ++i) {
    const std::string_view option(argv[i]);
    auto value = [&](const char *name) {
      if (++i == argc)
        throw std::invalid_argument(std::string("missing ") + name + " value");
      return argv[i];
    };
    if (option == "--cycles")
      result.cycles = parse_unsigned(value("cycles"), "cycles");
    else if (option == "--ring-dwords")
      result.ring_dwords = parse_unsigned(value("ring-dwords"), "ring-dwords");
    else if (option == "--lanes")
      result.lanes = parse_unsigned(value("lanes"), "lanes");
    else if (option == "--build")
      result.build = value("build");
    else
      throw std::invalid_argument("unknown option " + std::string(option));
  }
  if (!result.cycles || !result.lanes || result.lanes > 64)
    throw std::invalid_argument("cycles and lanes must be positive, lanes <= 64");
  return result;
}

int gpu_stress(std::string_view arch_name, const std::filesystem::path &hsaco,
               const std::filesystem::path &report_path, GpuOptions options) {
  const auto target = parity::target(arch_name);
  auto image = load_hsaco(parity::read(hsaco), arch_name, parity::kernel);
  validate_dispatch(image, 3, groups, threads);
  Recorder recorder;
  NativeDevice device(find_node(target), recorder);
  require(device.stats().live_allocations == 0,
          "native device begins with a nonzero allocation count");
  std::vector<Lane> lanes;
  lanes.reserve(options.lanes);
  for (uint32_t i = 0; i < options.lanes; ++i)
    lanes.emplace_back(device, i);
  const auto persistent_allocations = device.stats().live_allocations;
  require(persistent_allocations == uint64_t(options.lanes) * 3,
          "persistent buffer allocation count is incorrect");
  uint64_t lifecycle_verified = 0;
  for (uint32_t cycle = 0; cycle < options.cycles; ++cycle) {
    {
      NativeQueue queue(device, 2, options.ring_dwords, 64);
      auto &lane = lanes.front();
      const uint32_t generation = 0x10000000u + cycle;
      fill_lane(lane, generation, 0);
      const auto args = lane.arguments();
      const auto fence = queue.submit(image, args, groups, threads);
      queue.wait(fence);
      verify_lane(lane, generation, 0);
      queue.wait_idle();
    }
    ++lifecycle_verified;
    const auto stats = device.stats();
    require(stats.live_allocations == persistent_allocations,
            "queue lifecycle leaked or overfreed allocations at cycle " +
                std::to_string(cycle));
  }

  uint64_t wrap_verified = 0, wrap_written = 0, wrap_dispatches = 0;
  QueueStats wrap_stats{}, final_stats{};
  std::string bundle;
  {
    NativeQueue queue(device, options.lanes, options.ring_dwords, 512);
    const auto start_write = queue.stats().write_pointer;
    wrap_dispatches = std::max(uint64_t(options.ring_dwords) / 16 + 1,
                                  uint64_t(options.lanes) * 2);
    for (uint32_t generation = 0; generation < wrap_dispatches; ++generation) {
      const uint32_t lane_index = (generation * 7 + 3) % options.lanes;
      auto &lane = lanes[lane_index];
      drain_lane(queue, lane, lane_index, wrap_verified);
      fill_lane(lane, generation, lane_index);
      const auto args = lane.arguments();
      lane.fence = queue.submit(image, args, groups, threads);
      lane.generation = generation;
      lane.active = true;
    }
    for (uint32_t lane_index = 0; lane_index < options.lanes; ++lane_index)
      drain_lane(queue, lanes[lane_index], lane_index, wrap_verified);
    queue.wait_idle();
    wrap_stats = queue.stats();
    wrap_written = wrap_stats.write_pointer - start_write;
    require(wrap_written > uint64_t(options.ring_dwords) * 4,
            "persistent queue writes did not exceed four ring capacities");
    require(wrap_verified == wrap_dispatches,
            "not every wraparound dispatch output was verified exactly");
    require(wrap_stats.submitted == wrap_dispatches,
            "persistent queue publication count mismatch");
    require(queue_drained(wrap_stats),
            "persistent queue did not retire every published fence");

    const auto missing = queue.last_submitted() + 1;
    const auto before = Clock::now();
    bool caught = false;
    try {
      queue.wait(missing, std::chrono::milliseconds(25));
    } catch (const QueueTimeout &timeout) {
      caught = timeout.fence == missing && timeout.completed == wrap_stats.completed;
    }
    const auto elapsed = Clock::now() - before;
    require(caught, "unsubmitted fence did not produce a bounded QueueTimeout");
    require(elapsed < std::chrono::seconds(2),
            "timeout diagnostic did not return promptly");
    fill_lane(lanes.front(), 0x20000000u, 0);
    const auto args = lanes.front().arguments();
    const auto recovery = queue.submit(image, args, groups, threads);
    queue.wait(recovery);
    verify_lane(lanes.front(), 0x20000000u, 0);
    ++wrap_verified;
    final_stats = queue.stats();
    require(final_stats.submitted == wrap_dispatches + 1,
            "post-timeout recovery publication count mismatch");
    require(queue_drained(final_stats),
            "post-timeout recovery did not retire every published fence");

    const auto snapshot = recorder.snapshot();
    require(snapshot.size() <= 256 && !snapshot.empty(),
            "flight recorder snapshot is empty or unbounded");
    require(std::is_sorted(snapshot.begin(), snapshot.end(),
                           [](const Record &a, const Record &b) {
                             return a.sequence < b.sequence;
                           }),
            "flight recorder snapshot sequence is not monotonic");
    require(std::any_of(snapshot.begin(), snapshot.end(),
                        [](const Record &r) { return r.action == Action::dispatch; }) &&
                std::any_of(snapshot.begin(), snapshot.end(),
                            [](const Record &r) { return r.action == Action::complete; }),
            "flight recorder lacks dispatch or completion events");
    CrashContext crash;
    crash.build = options.build;
    crash.kfd = device.kfd_version();
    crash.gpu = final_stats.gpu;
    crash.arch = final_stats.arch;
    crash.queue = final_stats.queue;
    crash.read_pointer = queue.stats().read_pointer;
    crash.write_pointer = queue.stats().write_pointer;
    crash.completed = queue.stats().completed;
    crash.pending_fence = queue.last_submitted() + 1;
    crash.pending_pm4 = "unsubmitted diagnostic fence";
    crash.signals = "last submitted fence complete";
    bundle = crash_bundle(recorder, crash);
    require(bundle.find("UKA_NATIVE_CRASH_BUNDLE_V1\n") == 0 &&
                bundle.find("recorder_begin\n") != std::string::npos &&
                bundle.find("recorder_end\n") != std::string::npos,
            "GPU crash bundle format is invalid");
  }
  require(device.stats().live_allocations == persistent_allocations,
          "persistent queue destruction leaked allocations");
  lanes.clear();
  const auto final_device = device.stats();
  require(final_device.live_allocations == 0 && final_device.live_bytes == 0,
          "native device has live allocations after all RAII cleanup");

  std::ostringstream report;
  report << "UKA_NATIVE_P1C_GPU_STRESS_V1\n"
         << "mode=gpu-stress\n"
         << "arch=" << arch_name << "\n"
         << "kfd=" << device.kfd_version() << "\n"
         << "queue_lifecycle_cycles=" << lifecycle_verified << "\n"
         << "queue_lifecycle=pass\n"
         << "ring_dwords=" << options.ring_dwords << "\n"
         << "publication_stride_dwords=" << final_stats.publication_dwords << "\n"
         << "wrap_dispatches=" << wrap_dispatches << "\n"
         << "wrap_written_dwords=" << wrap_written << "\n"
         << "ring_backpressure_waits=" << final_stats.ring_waits << "\n"
         << "slot_backpressure_waits=" << final_stats.slot_waits << "\n"
         << "ring_capacity_multiple_times=pass\n"
         << "fence_retired_slot_reuse=pass\n"
         << "memory_visibility_dispatches=" << wrap_verified << "\n"
         << "memory_visibility_bytes="
         << wrap_verified * uint64_t(sizeof(parity::Data)) << "\n"
         << "memory_visibility_domains=visible_vram_input,gtt_input,alternating_vram_gtt_output\n"
         << "memory_visibility=pass\n"
         << "timeout_fence=" << wrap_dispatches + 1 << "\n"
         << "timeout_diagnostic=pass\n"
         << "post_timeout_recovery=pass\n"
         << "flight_recorder=pass\n"
         << "allocation_leaks=0\n"
         << "final_write_pointer=" << final_stats.write_pointer << "\n"
         << "final_read_pointer=" << final_stats.read_pointer << "\n"
         << "result=pass\n"
         << "crash_bundle_begin\n"
         << bundle << "crash_bundle_end\n";
  write_report(report_path, report.str());
  std::cout << arch_name << " P1c GPU stress passed: " << wrap_verified
            << " exact dispatches, " << lifecycle_verified
            << " lifecycle cycles\n";
  return 0;
}
void usage() {
  std::cerr << "Usage: uka-native-p1c-stress [--self-test [REPORT]]\n"
               "       uka-native-p1c-stress ARCH HSACO REPORT [--cycles N] "
               "[--ring-dwords N] [--lanes N] [--build TEXT]\n";
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 1)
    return cpu_self_test({});
  if (std::string_view(argv[1]) == "--self-test") {
    if (argc > 3) {
      usage();
      return 2;
    }
    return cpu_self_test(argc == 3 ? argv[2] : "");
  }
  if (argc < 4) {
    usage();
    return 2;
  }
  return gpu_stress(argv[1], argv[2], argv[3], parse_options(argc, argv, 4));
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
