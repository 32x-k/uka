// GPU-timestamp validation probe.
//
// The exposed-stall counter in NativeQueue answers "did the GPU have anything
// to run when the host rang the doorbell". Answering it on the host clock is
// wrong: the host only learns about a completion when it polls the fence word,
// so an idle window shorter than the polling delay reads as zero. This probe
// checks the GPU-clock version of the same measurement against a gap the host
// inserts on purpose.
//
// The test is deliberately shaped so that a wrong implementation cannot pass:
//
//   * one iteration = submit a bounded spin, then (batch-1) trivial kernels,
//     then wait for the queue to drain, then sleep 1 ms;
//   * the spin keeps the first publication in flight while the host submits
//     the rest, so with batch > 1 the second publication really carries
//     several fences (this is the shape that made the old
//     "publication count == fence word" drain test read as never drained);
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

using uka::amd::KernelImage;
using uka::amd::MemoryDomain;
using uka::amd::NativeAllocation;
using uka::amd::NativeDevice;
using uka::amd::NativeQueue;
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
  double idle_ms = 0, idle_max_ms = 0, busy_ms = 0, exposed_idle_ms = 0;
  double wall_ms = 0;
};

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
  const auto stats = queue.stats();
  Outcome outcome;
  outcome.iterations = iterations;
  outcome.publications = stats.submitted;
  outcome.empty_doorbells = stats.empty_submits;
  outcome.gaps = stats.gpu_gaps;
  outcome.stamp_errors = stats.gpu_stamp_errors;
  outcome.clock_hz = stats.gpu_clock_hz;
  outcome.idle_ms = double(stats.gpu_idle_ns) / 1e6;
  outcome.idle_max_ms = double(stats.gpu_idle_max_ns) / 1e6;
  outcome.busy_ms = double(stats.gpu_busy_ns) / 1e6;
  outcome.exposed_idle_ms = double(stats.exposed_idle_ns) / 1e6;
  outcome.wall_ms = double(wall) / 1e6;
  return outcome;
}

// The stamp table is smaller than the number of publications a real request
// makes (Nano EXL3 wraps it ~28 times per 256 tokens), so the counter-to-entry
// wrap is part of the contract. Publishing past the table end used to write
// outside it; this leg makes that failure a test rather than a model run.
Outcome run_wrap(NativeDevice &device, const KernelImage &kernel,
                 std::chrono::milliseconds timeout) {
  ::setenv("UKA_NATIVE_BATCH_KERNELS", "1", 1);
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
  const auto stats = queue.stats();
  Outcome outcome;
  outcome.iterations = 0;
  outcome.publications = stats.submitted;
  outcome.empty_doorbells = stats.empty_submits;
  outcome.gaps = stats.gpu_gaps;
  outcome.stamp_errors = stats.gpu_stamp_errors;
  outcome.clock_hz = stats.gpu_clock_hz;
  outcome.idle_ms = double(stats.gpu_idle_ns) / 1e6;
  outcome.idle_max_ms = double(stats.gpu_idle_max_ns) / 1e6;
  outcome.busy_ms = double(stats.gpu_busy_ns) / 1e6;
  outcome.exposed_idle_ms = double(stats.exposed_idle_ns) / 1e6;
  outcome.wall_ms = double(wall) / 1e6;
  outcome.entries = entries;
  return outcome;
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
              "exposed_idle_ms=%.3f wall_ms=%.3f\n",
              batch, (unsigned long long)outcome.iterations,
              (unsigned long long)outcome.publications,
              (unsigned long long)outcome.empty_doorbells,
              (unsigned long long)outcome.gaps,
              (unsigned long long)outcome.stamp_errors,
              double(outcome.clock_hz) / 1e6, outcome.idle_ms,
              outcome.idle_max_ms, outcome.busy_ms, outcome.exposed_idle_ms,
              outcome.wall_ms);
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
  if (outcome.gaps + 1 < outcome.iterations)
    throw Failure("missing idle gaps");
  if (outcome.empty_doorbells + 1 < outcome.iterations)
    throw Failure("drained doorbells were not counted");
  if (outcome.empty_doorbells > outcome.iterations + 1)
    throw Failure("doorbells that were not drained were counted as drained");
  (void)batch;
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string arch = "auto";
  std::string hsaco_dir = ".";
  std::string render = "/dev/dri/renderD128";
  std::uint64_t iterations = 12;
  std::uint64_t timeout_ms = 20000;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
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
    std::fprintf(stderr,
                 "usage: %s [--arch auto|gfx1201|gfx1151] --hsaco-dir DIR "
                 "[--render NODE] [--iterations N] [--timeout-ms N]\n",
                 argv[0]);
    return 2;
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
