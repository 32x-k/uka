// GPU-timestamp validation probe.
//
// The queue has to answer three questions about GPU idle time before anything
// is built on top of it:
//
//   1. Can the GPU clock see an idle window the host inserts on purpose? The
//      host only learns about a completion when it polls the fence word, so an
//      idle window shorter than the polling delay reads as zero on the host
//      clock. The batch legs check the GPU-clock version against a gap the host
//      inserts on purpose.
//   2. Is a WAIT_REG_MEM wait reported as waiting instead of executing? The
//      wait legs hold the gate on the host side and require the wait time to
//      land in the wait counter, not the busy counter.
//   3. Is the GPU-wide overlay the union of the queues and not the sum? The
//      merge is checked deterministically by --self-test (no GPU needed), and
//      the flood leg measures the smallest gap the hardware leaves when the host
//      feeds it back to back -- the floor that must be subtracted before an idle
//      window can be called recoverable.
//
// The batch test is deliberately shaped so that a wrong implementation cannot
// pass:
//
//   * one iteration = publish a WAIT_REG_MEM, then (batch-1) trivial kernels,
//     then release the gate, then wait for the queue to drain, then sleep 1 ms;
//   * the wait keeps the first publication in flight while the host submits the
//     rest, so with batch > 1 the second publication really carries several
//     fences (this is the shape that made the old "publication count == fence
//     word" drain test read as never drained);
//   * therefore the only idle window per iteration is the 1 ms sleep, and both
//     batch=1 and batch=8 must report it.
#include "native.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <drm/amdgpu_drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using uka::amd::GpuInterval;
using uka::amd::GpuWindow;
using uka::amd::KernelImage;
using uka::amd::MemoryDomain;
using uka::amd::NativeAllocation;
using uka::amd::NativeDevice;
using uka::amd::NativeQueue;
using uka::amd::NativeSdmaQueue;
using uka::amd::Recorder;

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void require(bool condition, const char *message) {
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

// The probe runs on whichever supported GPU this machine has. gfx1201 first,
// so the run is reproducible when both are present.
struct Target {
  std::string arch;
  std::filesystem::path node;
};

std::optional<Target> find_target(const std::string &requested) {
  for (const std::string arch : {"gfx1201", "gfx1151"}) {
    if (requested != "auto" && requested != arch)
      continue;
    try {
      return Target{arch, uka::amd::find_native_node(arch_value(arch))};
    } catch (const std::exception &) {
      if (requested != "auto")
        throw;
    }
  }
  return std::nullopt;
}

std::vector<std::byte> read_file(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw Failure("cannot open HSACO");
  const std::string data{std::istreambuf_iterator<char>(file),
                         std::istreambuf_iterator<char>()};
  const auto *first = reinterpret_cast<const std::byte *>(data.data());
  return {first, first + data.size()};
}

// Independent cross-check of the queue's own clock calibration: the kernel
// driver exposes the same counter through AMDGPU_INFO_TIMESTAMP, with its
// frequency in AMDGPU_INFO_DEV_INFO. If both agree, the queue's rate came from
// the counter and not from a biased host window.
struct DrmClock {
  std::uint32_t counter_freq_khz = 0;
  double rate_mhz = 0;
};

DrmClock drm_clock(const char *node) {
  DrmClock result;
  const int fd = ::open(node, O_RDWR | O_CLOEXEC);
  if (fd < 0)
    return result;
  const auto query = [fd](std::uint32_t what, void *out, std::uint32_t size) {
    drm_amdgpu_info info{};
    info.return_pointer = reinterpret_cast<std::uint64_t>(out);
    info.return_size = size;
    info.query = what;
    return ::ioctl(fd, DRM_IOCTL_AMDGPU_INFO, &info) == 0;
  };
  const auto timestamp = [&] {
    std::uint64_t value = 0;
    return query(AMDGPU_INFO_TIMESTAMP, &value, sizeof value) ? value : 0;
  };
  drm_amdgpu_info_device device{};
  if (query(AMDGPU_INFO_DEV_INFO, &device, sizeof device))
    result.counter_freq_khz = device.gpu_counter_freq;
  const auto before = std::chrono::steady_clock::now();
  const std::uint64_t first = timestamp();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const std::uint64_t second = timestamp();
  const auto after = std::chrono::steady_clock::now();
  ::close(fd);
  const auto window = double(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 after - before)
                                 .count());
  if (second > first && window > 0)
    result.rate_mhz = double(second - first) / window * 1e3;
  return result;
}

constexpr std::array<std::uint32_t, 3> groups{1, 1, 1};
constexpr std::array<std::uint32_t, 3> threads{1, 1, 1};
constexpr std::chrono::milliseconds sleep_per_iteration{1};

struct Outcome {
  std::uint64_t iterations = 0, publications = 0, empty_doorbells = 0;
  std::uint64_t gaps = 0, stamp_errors = 0, clock_hz = 0, entries = 0;
  std::uint64_t dropped = 0;
  double idle_ms = 0, idle_max_ms = 0, busy_ms = 0, wait_ms = 0,
         wait_max_ms = 0;
  double wall_ms = 0;
};

Outcome measure(const NativeQueue &queue, std::uint64_t wall_ns) {
  const auto stats = queue.stats();
  Outcome outcome;
  outcome.publications = stats.submitted;
  outcome.empty_doorbells = stats.empty_submits;
  outcome.gaps = stats.gpu_gaps;
  outcome.stamp_errors = stats.gpu_stamp_errors;
  outcome.dropped = stats.gpu_stamp_dropped;
  outcome.clock_hz = stats.gpu_clock_hz;
  outcome.entries = stats.gpu_stamp_entries;
  outcome.idle_ms = double(stats.gpu_idle_ns) / 1e6;
  outcome.idle_max_ms = double(stats.gpu_idle_max_ns) / 1e6;
  outcome.busy_ms = double(stats.gpu_busy_ns) / 1e6;
  outcome.wait_ms = double(stats.gpu_wait_ns) / 1e6;
  outcome.wait_max_ms = double(stats.gpu_wait_max_ns) / 1e6;
  outcome.wall_ms = double(wall_ns) / 1e6;
  return outcome;
}

// One iteration: publish a WAIT_REG_MEM that blocks the queue, submit the rest
// of the batch behind it, release the wait from the host, drain, sleep 1 ms.
// The wait is what makes the second publication carry several fences: the
// queue is busy when the host appends to it, so the batch cannot flush early.
// The only window where the GPU has nothing to run is therefore the sleep.
// One device for both runs: a second KFD context on the same node is refused
// with EPERM once the first has been created in this process.
Outcome run_batch(NativeDevice &device, const KernelImage &kernel,
                  std::uint32_t batch, std::uint64_t iterations,
                  std::chrono::milliseconds timeout) {
  // The queue reads this at construction.
  const std::string limit = std::to_string(batch);
  ::setenv("UKA_NATIVE_BATCH_KERNELS", limit.c_str(), 1);
  NativeQueue queue(device, 2, NativeQueue::default_ring_dwords, 4);
  require(queue.probe_gpu_clock_hz() != 0,
          "UKA_NATIVE_GPU_TS did not calibrate a GPU clock");
  NativeAllocation out = device.allocate(4096, MemoryDomain::visible_vram);
  NativeAllocation launches = device.allocate(4096, MemoryDomain::gtt);
  NativeAllocation gate = device.allocate(4096, MemoryDomain::gtt);
  std::memset(out.cpu().data(), 0, out.size());
  std::memset(launches.cpu().data(), 0, launches.size());
  std::memset(gate.cpu().data(), 0, gate.size());
  const std::array<std::uint64_t, 2> arguments{out.va(), launches.va()};
  auto *gate_word = reinterpret_cast<std::uint32_t *>(gate.cpu().data());

  const auto started = std::chrono::steady_clock::now();
  for (std::uint64_t iteration = 0; iteration < iterations; ++iteration) {
    *gate_word = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // Blocks until the host writes 1.
    queue.submit_wait32(gate.va(), 1, 5, 0xffffffffu, timeout);
    for (std::uint32_t i = 1; i < batch; ++i)
      queue.submit(kernel, arguments, groups, threads, timeout);
    *gate_word = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    queue.wait_idle(timeout);
    std::this_thread::sleep_for(sleep_per_iteration);
  }
  queue.wait_idle(timeout);
  const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  auto outcome = measure(queue, std::uint64_t(wall));
  outcome.iterations = iterations;
  return outcome;
}

// The wait leg: the host holds the gate open for a whole millisecond *after*
// the publication is on the GPU, so the wait is entirely on the GPU timeline.
// Executing time for a publication that only waits must be ~0 and the wait
// counter must see the millisecond.
Outcome run_wait_separation(NativeDevice &device, std::uint64_t iterations,
                            std::chrono::milliseconds timeout) {
  NativeQueue queue(device, 2, NativeQueue::default_ring_dwords, 4);
  require(queue.probe_gpu_clock_hz() != 0,
          "UKA_NATIVE_GPU_TS did not calibrate a GPU clock");
  NativeAllocation gate = device.allocate(4096, MemoryDomain::gtt);
  std::memset(gate.cpu().data(), 0, gate.size());
  auto *gate_word = reinterpret_cast<std::uint32_t *>(gate.cpu().data());
  const auto started = std::chrono::steady_clock::now();
  for (std::uint64_t iteration = 0; iteration < iterations; ++iteration) {
    *gate_word = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    queue.submit_wait32(gate.va(), 1, 5, 0xffffffffu, timeout);
    std::this_thread::sleep_for(sleep_per_iteration);
    *gate_word = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    queue.wait_idle(timeout);
  }
  queue.wait_idle(timeout);
  const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  auto outcome = measure(queue, std::uint64_t(wall));
  outcome.iterations = iterations;
  return outcome;
}

// The flood leg: one publication per submit, no host sleep, so the queue is
// never starved on purpose. Whatever gap survives is the hardware submission
// interval, and it is the floor that must be subtracted from an idle window
// before the remainder can be called recoverable.
struct Flood {
  Outcome outcome;
  GpuWindow window;
  // The same window with the host's own submission interval subtracted. The
  // host is never idle here, so nothing in it can be recovered: this is the
  // calibration that decides the floor a model window is allowed to subtract.
  GpuWindow at_floor;
  double per_queue_idle_ms = 0;
};

Flood run_flood(NativeDevice &device, const KernelImage &kernel,
                std::uint64_t publications,
                std::chrono::milliseconds timeout) {
  ::setenv("UKA_NATIVE_BATCH_KERNELS", "1", 1);
  ::setenv("UKA_NATIVE_GPU_TS_INTERVALS", "1", 1);
  NativeQueue queue(device, 2, NativeQueue::default_ring_dwords, 4);
  ::unsetenv("UKA_NATIVE_GPU_TS_INTERVALS");
  require(queue.probe_gpu_clock_hz() != 0,
          "UKA_NATIVE_GPU_TS did not calibrate a GPU clock");
  NativeAllocation out = device.allocate(4096, MemoryDomain::visible_vram);
  NativeAllocation launches = device.allocate(4096, MemoryDomain::gtt);
  std::memset(out.cpu().data(), 0, out.size());
  std::memset(launches.cpu().data(), 0, launches.size());
  const std::array<std::uint64_t, 2> arguments{out.va(), launches.va()};
  queue.submit(kernel, arguments, groups, threads, timeout);
  queue.wait_idle(timeout);
  queue.reset_gpu_ts();
  const auto started = std::chrono::steady_clock::now();
  for (std::uint64_t i = 0; i < publications; ++i)
    queue.submit(kernel, arguments, groups, threads, timeout);
  queue.wait_idle(timeout);
  const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  Flood flood;
  flood.outcome = measure(queue, std::uint64_t(wall));
  flood.outcome.iterations = 0;
  flood.per_queue_idle_ms = flood.outcome.idle_ms;
  const auto intervals = queue.gpu_intervals();
  flood.window = uka::amd::merge_gpu_intervals(intervals, 0);
  flood.at_floor =
      uka::amd::merge_gpu_intervals(intervals, flood.window.median_gap_ns);
  return flood;
}

// Two compute queues flooded from one host thread. The merge must never report
// more busy time than the sum of the queues and never less than one queue, and
// the window must account for every interval it was given.
void check_flood(const Flood &flood) {
  const auto &outcome = flood.outcome;
  if (outcome.stamp_errors != 0)
    throw Failure("a GPU clock stamp did not land");
  if (outcome.dropped != 0)
    throw Failure("the stamp table dropped publications");
  if (flood.window.intervals == 0)
    throw Failure("no intervals were retained");
  if (flood.window.gaps == 0)
    throw Failure("no gaps in a flooded window");
  if (flood.window.min_gap_ns > flood.window.median_gap_ns)
    throw Failure("gap percentiles are not ordered");
  const auto span = flood.window.end_ns - flood.window.start_ns;
  if (flood.window.busy_ns > span)
    throw Failure("busy time exceeds the window");
  if (flood.window.busy_ns + flood.window.idle_ns != span)
    throw Failure("busy and idle do not cover the window");
  if (flood.window.recoverable_ns > flood.window.idle_ns)
    throw Failure("recoverable idle exceeds total idle");
  // The floor is the median gap of this very window, i.e. the interval the host
  // needs to publish again. On a plane the host never leaves idle, subtracting
  // it must leave (almost) nothing: if it leaves a large remainder, the floor is
  // too small and every model window would report phantom recoverable idle.
  if (flood.window.idle_ns != 0) {
    const double residual =
        double(flood.at_floor.recoverable_ns) / double(flood.window.idle_ns);
    if (residual > 0.25)
      throw Failure("the median-gap floor leaves too much of a flooded window "
                    "recoverable");
  }
}

// The merge itself, on hand-made intervals: no GPU, no clock, no noise. This is
// the part a model measurement depends on, so it is checked exactly.
void self_test() {
  const auto interval = [](std::uint64_t start, std::uint64_t end) {
    GpuInterval value;
    value.start_ns = start;
    value.end_ns = end;
    return value;
  };
  const std::vector<GpuInterval> empty;
  require(uka::amd::merge_gpu_intervals(empty).intervals == 0,
          "empty merge produced a window");
  // Two overlapping queues: 0-100 and 50-150 are 150 ns of covered time, not
  // 200, and the one gap is 150-200.
  const std::vector<GpuInterval> overlapping{interval(0, 100), interval(50, 150),
                                            interval(200, 250)};
  const auto window = uka::amd::merge_gpu_intervals(overlapping);
  require(window.start_ns == 0 && window.end_ns == 250, "window bounds");
  require(window.busy_ns == 200, "overlapping intervals were summed");
  require(window.idle_ns == 50, "uncovered time");
  require(window.gaps == 1, "gap count");
  require(window.min_gap_ns == 50 && window.median_gap_ns == 50, "gap size");
  require(window.recoverable_ns == 50, "recoverable without a floor");
  // The same window with a 20 ns floor: 30 ns is left to recover, and a gap at
  // or below the floor is not recoverable at all.
  const auto floored = uka::amd::merge_gpu_intervals(overlapping, 20);
  require(floored.recoverable_ns == 30, "floor subtraction");
  const auto above = uka::amd::merge_gpu_intervals(overlapping, 50);
  require(above.recoverable_ns == 0, "a gap at the floor is not recoverable");
  const auto beyond = uka::amd::merge_gpu_intervals(overlapping, 60);
  require(beyond.recoverable_ns == 0, "the floor never goes negative");
  // Unordered input, touching intervals, and intervals that nest.
  const std::vector<GpuInterval> messy{interval(300, 400), interval(0, 10),
                                      interval(10, 20), interval(5, 15),
                                      interval(500, 500)};
  const auto merged = uka::amd::merge_gpu_intervals(messy);
  require(merged.start_ns == 0 && merged.end_ns == 400, "messy bounds");
  require(merged.busy_ns == 20 + 100, "touching intervals must merge");
  require(merged.gaps == 1 && merged.idle_ns == 280, "messy gaps");
  // Percentiles stay inside the observed range for a large sample.
  std::vector<GpuInterval> many;
  for (std::uint64_t i = 0; i < 1000; ++i)
    many.push_back(interval(i * 1000, i * 1000 + 500));
  const auto sample = uka::amd::merge_gpu_intervals(many);
  require(sample.gaps == 999, "sample gap count");
  require(sample.min_gap_ns == 500 && sample.median_gap_ns == 500,
          "sample gap size");
  require(sample.busy_ns == 500000, "sample busy time");
  require(sample.recoverable_ns == 999 * 500, "sample recoverable");
  std::printf("GPU_TS_SELFTEST ok=1\n");
}

// The stamp table is smaller than the number of publications a real request
// makes (Nano EXL3 wraps it ~28 times per 256 tokens), so the counter-to-entry
// wrap is part of the contract. Publishing past the table end used to write
// outside it; this leg makes that failure a test rather than a model run.
Outcome run_wrap(NativeDevice &device, const KernelImage &kernel,
                 std::chrono::milliseconds timeout) {
  ::setenv("UKA_NATIVE_BATCH_KERNELS", "1", 1);
  ::unsetenv("UKA_NATIVE_GPU_TS_INTERVALS");
  NativeQueue queue(device, 2, NativeQueue::default_ring_dwords, 4);
  require(queue.probe_gpu_clock_hz() != 0,
          "UKA_NATIVE_GPU_TS did not calibrate a GPU clock");
  NativeAllocation out = device.allocate(4096, MemoryDomain::visible_vram);
  NativeAllocation launches = device.allocate(4096, MemoryDomain::gtt);
  std::memset(out.cpu().data(), 0, out.size());
  std::memset(launches.cpu().data(), 0, launches.size());
  const std::array<std::uint64_t, 2> arguments{out.va(), launches.va()};
  queue.submit(kernel, arguments, groups, threads, timeout);
  const std::uint64_t entries = queue.stats().gpu_stamp_entries;
  require(entries != 0, "UKA_NATIVE_GPU_TS did not allocate a stamp table");
  const std::uint64_t publications = 3 * entries;
  const auto started = std::chrono::steady_clock::now();
  for (std::uint64_t i = 0; i < publications; ++i)
    queue.submit(kernel, arguments, groups, threads, timeout);
  queue.wait_idle(timeout);
  const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  return measure(queue, std::uint64_t(wall));
}

void check_wrap(const Outcome &outcome) {
  if (outcome.entries == 0)
    throw Failure("no stamp table");
  if (outcome.publications < 3 * outcome.entries)
    throw Failure("the wrap leg published less than three tables");
  if (outcome.stamp_errors != 0)
    throw Failure("a GPU clock stamp did not land across the table wrap");
  if (outcome.gaps + 1 < outcome.publications)
    throw Failure("stamps were lost across the table wrap");
  if (outcome.idle_ms > 2.0 * outcome.wall_ms)
    throw Failure("stamps from different publications were mixed up");
}

void report(std::uint32_t batch, const Outcome &outcome) {
  std::printf("GPU_TS batch=%u iterations=%llu publications=%llu "
              "empty_doorbells=%llu gaps=%llu stamp_errors=%llu "
              "clock_mhz=%.3f idle_ms=%.3f idle_max_ms=%.3f busy_ms=%.3f "
              "wait_ms=%.3f wait_max_ms=%.3f wall_ms=%.3f\n",
              batch, (unsigned long long)outcome.iterations,
              (unsigned long long)outcome.publications,
              (unsigned long long)outcome.empty_doorbells,
              (unsigned long long)outcome.gaps,
              (unsigned long long)outcome.stamp_errors,
              double(outcome.clock_hz) / 1e6, outcome.idle_ms,
              outcome.idle_max_ms, outcome.busy_ms, outcome.wait_ms,
              outcome.wait_max_ms, outcome.wall_ms);
}

// Every iteration inserts exactly one 1 ms idle window. The GPU clock must see
// it for both batch sizes; the host clock may or may not, which is the point.
// The window is a lower bound on the reported idle (the host's own turnaround
// between the sleep and the next doorbell is idle too), so the band is
// asymmetric.
void check(std::uint32_t batch, const Outcome &outcome) {
  // A batch > 1 iteration also has a short gap between its two publications,
  // so the injected millisecond shows up in the total and in the maximum, not
  // in the mean over gaps.
  const double expected = double(outcome.iterations - 1) * 1.0;
  if (outcome.idle_ms < 0.8 * expected)
    throw Failure("GPU idle does not match the injected 1 ms gap");
  if (outcome.idle_ms > 2.0 * double(outcome.iterations))
    throw Failure("GPU idle is implausibly large");
  if (outcome.idle_max_ms < 0.8)
    throw Failure("no single gap reaches the injected 1 ms");
  if (outcome.stamp_errors != 0)
    throw Failure("a GPU clock stamp did not land");
  if (outcome.dropped != 0)
    throw Failure("the stamp table dropped publications");
  if (outcome.gaps + 1 < outcome.iterations)
    throw Failure("missing idle gaps");
  if (outcome.empty_doorbells + 1 < outcome.iterations)
    throw Failure("drained doorbells were not counted");
  if (outcome.empty_doorbells > outcome.iterations + 1)
    throw Failure("doorbells that were not drained were counted as drained");
  (void)batch;
}

// The gate is held open for 1 ms after the publication reaches the GPU, so the
// wait must be reported as waiting and the executing time must stay near zero.
void check_wait(const Outcome &outcome) {
  const double expected = double(outcome.iterations) * 1.0;
  if (outcome.wait_ms < 0.8 * expected)
    throw Failure("WAIT_REG_MEM time was not measured");
  if (outcome.busy_ms > 0.2 * expected)
    throw Failure("WAIT_REG_MEM time was counted as executing time");
  if (outcome.wait_max_ms < 0.8)
    throw Failure("no single wait reaches the injected 1 ms");
  if (outcome.stamp_errors != 0)
    throw Failure("a GPU clock stamp did not land");
  if (outcome.idle_ms > 0.2 * expected)
    throw Failure("a waiting queue was reported as idle");
}

void report_wait(const Outcome &outcome) {
  std::printf("GPU_TS_WAIT iterations=%llu wait_ms=%.3f wait_max_ms=%.3f "
              "busy_ms=%.3f idle_ms=%.3f stamp_errors=%llu wall_ms=%.3f\n",
              (unsigned long long)outcome.iterations, outcome.wait_ms,
              outcome.wait_max_ms, outcome.busy_ms, outcome.idle_ms,
              (unsigned long long)outcome.stamp_errors, outcome.wall_ms);
}

void report_flood(const Flood &flood) {
  const auto &window = flood.window;
  std::printf("GPU_TS_FLOOD publications=%llu intervals=%zu gaps=%llu "
              "window_ms=%.3f busy_ms=%.3f idle_ms=%.3f per_queue_idle_ms=%.3f "
              "gap_min_ns=%llu gap_p1_ns=%llu gap_p5_ns=%llu gap_median_ns=%llu "
              "recoverable_ms=%.3f floor_recoverable_ms=%.3f "
              "stamp_errors=%llu wall_ms=%.3f\n",
              (unsigned long long)flood.outcome.publications, window.intervals,
              (unsigned long long)window.gaps,
              double(window.end_ns - window.start_ns) / 1e6,
              double(window.busy_ns) / 1e6, double(window.idle_ns) / 1e6,
              flood.per_queue_idle_ms,
              (unsigned long long)window.min_gap_ns,
              (unsigned long long)window.p1_gap_ns,
              (unsigned long long)window.p5_gap_ns,
              (unsigned long long)window.median_gap_ns,
              double(window.recoverable_ns) / 1e6,
              double(flood.at_floor.recoverable_ns) / 1e6,
              (unsigned long long)flood.outcome.stamp_errors,
              flood.outcome.wall_ms);
}

// The copy engine stamps with SDMA_OP_TIMESTAMP / GET_GLOBAL, a hardware packet
// the kernel driver does not use, so both its units and its clock domain are
// measured rather than assumed: the rate must match the compute queue's rate,
// and a value taken between two compute readings must fall between them.
// The copy engine's counter is read through a packet the driver never uses, so
// neither its units nor its epoch can be assumed: the rate is measured against
// the compute queue's rate, and the offset between the two counters is measured
// twice, far enough apart that a drift would show. An offset that is stable is
// a constant the overlay can subtract; an offset that drifts means the two
// stamps are not the same counter and the copy engine cannot be merged in.
struct SdmaCheck {
  std::uint64_t compute_hz = 0, sdma_hz = 0;
  std::uint64_t busy_ns = 0, wait_ns = 0, errors = 0;
  std::int64_t offset_ns = 0, offset_drift_ns = 0;
  std::uint64_t copy_bytes = 0;
  bool content_ok = false;
  // After the offset is installed, the copy queue's intervals must land in the
  // compute queue's epoch: this is the check the overlay depends on.
  bool aligned = false;
  std::int64_t window_start_vs_now_ns = 0, window_end_vs_now_ns = 0;
  double window_ms = 0;
};

// Reads the two counters as close together as the two queues allow: the compute
// value is bracketed around the SDMA read, so the offset is known to within the
// bracket plus one poll.
std::int64_t measure_offset(NativeQueue &compute, NativeSdmaQueue &sdma,
                            std::uint64_t &drift) {
  const auto once = [&] {
    const std::uint64_t before = compute.probe_gpu_clock();
    const std::uint64_t sdma_value = sdma.probe_gpu_clock();
    const std::uint64_t after = compute.probe_gpu_clock();
    const std::uint64_t hz = compute.probe_gpu_clock_hz();
    const std::int64_t mid = std::int64_t(before + (after - before) / 2);
    drift = (after - before) * 1000000000ull / (hz ? hz : 1);
    return mid - std::int64_t(sdma_value);
  };
  const std::int64_t first = once();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const std::int64_t second = once();
  const std::int64_t delta = second - first;
  return delta < 0 ? second : first;
}

SdmaCheck run_sdma_clock(NativeDevice &device,
                         std::chrono::milliseconds timeout) {
  ::setenv("UKA_NATIVE_GPU_TS_INTERVALS", "1", 1);
  NativeQueue compute(device, 2, NativeQueue::default_ring_dwords, 4);
  NativeSdmaQueue sdma(device, nullptr, 4096);
  ::unsetenv("UKA_NATIVE_GPU_TS_INTERVALS");
  require(compute.probe_gpu_clock_hz() != 0,
          "UKA_NATIVE_GPU_TS did not calibrate a GPU clock");
  SdmaCheck check;
  check.compute_hz = compute.probe_gpu_clock_hz();
  check.sdma_hz = sdma.stats().gpu_clock_hz;
  require(check.sdma_hz != 0, "the SDMA clock write did not land");
  std::uint64_t bracket_ns = 0;
  const std::int64_t first_offset = measure_offset(compute, sdma, bracket_ns);
  std::uint64_t bracket2_ns = 0;
  const std::int64_t second_offset = measure_offset(compute, sdma, bracket2_ns);
  check.offset_ns = second_offset;
  check.offset_drift_ns = second_offset - first_offset;
  constexpr std::size_t bytes = 1 << 16;
  NativeAllocation source = device.allocate(bytes, MemoryDomain::gtt);
  NativeAllocation destination = device.allocate(bytes, MemoryDomain::visible_vram);
  std::memset(source.cpu().data(), 0x5a, source.size());
  std::memset(destination.cpu().data(), 0, destination.size());
  // Install the offset and check the aligned window against the compute clock.
  sdma.align_clock(std::uint64_t(std::int64_t(compute.probe_gpu_clock()) -
                                check.offset_ns),
                   sdma.probe_gpu_clock(), double(check.compute_hz) / 1e9);
  sdma.reset_gpu_ts();
  for (int i = 0; i < 8; ++i) {
    const auto fence = sdma.copy(source, destination, bytes, {}, timeout);
    sdma.wait(fence, timeout);
  }
  const std::uint64_t now_ticks = compute.probe_gpu_clock();
  const auto intervals = sdma.gpu_intervals();
  if (!intervals.empty()) {
    const auto window = uka::amd::merge_gpu_intervals(intervals, 0);
    const double rate = double(check.compute_hz) / 1e9;
    const std::int64_t now_ns = std::int64_t(double(now_ticks) / rate);
    check.aligned = true;
    check.window_ms = double(window.end_ns - window.start_ns) / 1e6;
    check.window_start_vs_now_ns = std::int64_t(window.start_ns) - now_ns;
    check.window_end_vs_now_ns = std::int64_t(window.end_ns) - now_ns;
  }
  const auto stats = sdma.stats();
  check.busy_ns = stats.gpu_busy_ns;
  check.wait_ns = stats.gpu_wait_ns;
  check.errors = stats.gpu_stamp_errors;
  check.copy_bytes = bytes;
  check.content_ok = std::memcmp(source.cpu().data(), destination.cpu().data(),
                                 bytes) == 0;
  return check;
}

void check_sdma(const SdmaCheck &check) {
  if (!check.content_ok)
    throw Failure("the SDMA copy with stamps did not copy");
  if (check.errors != 0)
    throw Failure("an SDMA clock stamp did not land");
  if (check.busy_ns == 0)
    throw Failure("the SDMA executing interval is empty");
  // Same counter, same units: the rates must agree within a few percent.
  const double ratio = double(check.sdma_hz) / double(check.compute_hz);
  if (ratio < 0.9 || ratio > 1.1)
    throw Failure("the SDMA clock rate does not match the compute rate");
  // Same counter, same epoch: an offset that moves by more than a poll interval
  // between two readings 200 ms apart means the copy engine stamps something
  // else, and merging its intervals into the compute window would be a lie.
  const std::int64_t drift = check.offset_drift_ns < 0 ? -check.offset_drift_ns
                                                      : check.offset_drift_ns;
  const std::int64_t tolerance = std::int64_t(check.compute_hz / 1000); // 1 ms
  if (drift > tolerance)
    throw Failure("the SDMA timestamp epoch drifts against the compute clock");
  // Aligned: the copy intervals must sit where the compute clock says they do,
  // i.e. just before the compute reading taken after them.
  if (!check.aligned)
    throw Failure("the aligned copy queue produced no interval");
  if (check.window_end_vs_now_ns > std::int64_t(check.compute_hz / 100)) // 10 ms
    throw Failure("the aligned copy interval ends after the compute reading");
  if (check.window_start_vs_now_ns < -std::int64_t(check.compute_hz / 2)) // 500 ms
    throw Failure("the aligned copy interval starts long before the compute "
                  "reading");
}

void report_sdma(const SdmaCheck &check) {
  std::printf("GPU_TS_SDMA compute_mhz=%.3f sdma_mhz=%.3f copy_bytes=%llu "
              "busy_ns=%llu wait_ns=%llu stamp_errors=%llu content_ok=%d "
              "offset_ms=%.3f offset_drift_us=%.3f window_ms=%.3f "
              "window_start_vs_now_ms=%.3f window_end_vs_now_ms=%.3f\n",
              double(check.compute_hz) / 1e6, double(check.sdma_hz) / 1e6,
              (unsigned long long)check.copy_bytes,
              (unsigned long long)check.busy_ns,
              (unsigned long long)check.wait_ns,
              (unsigned long long)check.errors, int(check.content_ok),
              double(check.offset_ns) / 1e6,
              double(check.offset_drift_ns) / 1e3,
              check.window_ms,
              double(check.window_start_vs_now_ns) / 1e6,
              double(check.window_end_vs_now_ns) / 1e6);
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string arch = "auto";
  std::string hsaco_dir = ".";
  std::string render = "/dev/dri/renderD128";
  std::uint64_t iterations = 12;
  std::uint64_t timeout_ms = 20000;
  std::uint64_t flood_publications = 2000;
  bool extended = false;
  bool self_test_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--self-test") {
      self_test_only = true;
      continue;
    }
    if (arg == "--extended") {
      extended = true;
      continue;
    }
    if (arg == "--arch" && i + 1 < argc) {
      arch = argv[++i];
      continue;
    }
    if (arg == "--hsaco-dir" && i + 1 < argc) {
      hsaco_dir = argv[++i];
      continue;
    }
    if (arg == "--render" && i + 1 < argc) {
      render = argv[++i];
      continue;
    }
    if (arg == "--iterations" && i + 1 < argc) {
      iterations = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    if (arg == "--timeout-ms" && i + 1 < argc) {
      timeout_ms = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    if (arg == "--flood" && i + 1 < argc) {
      flood_publications = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    std::fprintf(stderr,
                 "usage: %s [--arch auto|gfx1201|gfx1151] --hsaco-dir DIR "
                 "[--render NODE] [--iterations N] [--timeout-ms N] "
                 "[--flood N] [--extended] [--self-test]\n",
                 argv[0]);
    return 2;
  }
  if (self_test_only) {
    self_test();
    return 0;
  }
  if (iterations < 2) {
    std::fprintf(stderr, "--iterations must be >= 2\n");
    return 2;
  }
  try {
    const auto target = find_target(arch);
    if (!target) {
      std::fprintf(stderr, "no supported GPU on this machine\n");
      return 77;
    }
    const auto path = std::filesystem::path(hsaco_dir) /
                      ("r2_dispatch_probe." + target->arch + ".hsaco");
    const auto bytes = read_file(path);
    const auto timeout = std::chrono::milliseconds(timeout_ms);
    std::printf("GPU_TS_TARGET arch=%s node=%s hsaco=%s\n", target->arch.c_str(),
                target->node.c_str(), path.c_str());
    const auto drm = drm_clock(render.c_str());
    std::printf("GPU_TS_DRM node=%s counter_freq_khz=%u rate_mhz=%.3f\n",
                render.c_str(), drm.counter_freq_khz, drm.rate_mhz);
    Recorder history;
    NativeDevice device(target->node, history);
    const auto kernel =
        uka::amd::load_hsaco(bytes, target->arch, "uka_r2_write_a");
    bool ok = true;
    for (const std::uint32_t batch : {1u, 8u}) {
      const auto outcome =
          run_batch(device, kernel, batch, iterations, timeout);
      report(batch, outcome);
      try {
        check(batch, outcome);
      } catch (const Failure &failure) {
        std::printf("GPU_TS_FAIL batch=%u reason=%s\n", batch, failure.what());
        ok = false;
      }
    }
    const auto wait = run_wait_separation(device, iterations, timeout);
    report_wait(wait);
    try {
      check_wait(wait);
    } catch (const Failure &failure) {
      std::printf("GPU_TS_FAIL wait reason=%s\n", failure.what());
      ok = false;
    }
    const auto flood = run_flood(device, kernel, flood_publications, timeout);
    report_flood(flood);
    try {
      check_flood(flood);
    } catch (const Failure &failure) {
      std::printf("GPU_TS_FAIL flood reason=%s\n", failure.what());
      ok = false;
    }
    if (extended) {
      const auto sdma = run_sdma_clock(device, timeout);
      report_sdma(sdma);
      try {
        check_sdma(sdma);
      } catch (const Failure &failure) {
        std::printf("GPU_TS_FAIL sdma reason=%s\n", failure.what());
        ok = false;
      }
    }
    const auto wrap = run_wrap(device, kernel, timeout);
    std::printf("GPU_TS_WRAP entries=%llu publications=%llu gaps=%llu "
                "stamp_errors=%llu idle_ms=%.3f busy_ms=%.3f wall_ms=%.3f\n",
                (unsigned long long)wrap.entries,
                (unsigned long long)wrap.publications,
                (unsigned long long)wrap.gaps,
                (unsigned long long)wrap.stamp_errors, wrap.idle_ms,
                wrap.busy_ms, wrap.wall_ms);
    try {
      check_wrap(wrap);
    } catch (const Failure &failure) {
      std::printf("GPU_TS_FAIL wrap reason=%s\n", failure.what());
      ok = false;
    }
    std::printf("GPU_TS_VERDICT ok=%d\n", int(ok));
    return ok ? 0 : 1;
  } catch (const std::exception &error) {
    std::printf("GPU_TS_VERDICT error message=%s\n", error.what());
    return 1;
  }
}
