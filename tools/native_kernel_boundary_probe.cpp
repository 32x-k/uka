// Kernel-boundary cost probe.
//
// One publication carries N launches of an empty kernel. With UKA_NATIVE_GPU_TS
// on, the queue brackets the whole packet stream with two GPU-clock writes, so
// the interval is the time the GPU spent executing N boundaries back to back.
// Running the same variant at N and at 1 and differencing removes every fixed
// term (the two clock writes, the doorbell, the completion signal):
//
//     per_boundary = (t(N) - t(1)) / (N - 1)
//
// Four packet shapes are compared, cumulatively, exactly as the audit asked:
//
//   a  current:   acquire preamble + DISPATCH_DIRECT + CS_PARTIAL_FLUSH
//                 + a RELEASE_MEM fence for this dispatch
//   b  a minus the per-dispatch RELEASE_MEM
//   c  b minus the acquire preamble's cache control (the packet stays, its GCR
//      word is zeroed: the preamble also carries dispatch state, so deleting it
//      would test a different packet stream)
//   d  c minus CS_PARTIAL_FLUSH (dispatch packet only)
//
// Every variant still ends with the publication's own completion signal: that
// is the fence the host waits on, and no experiment may drop it.
//
// This is a measurement tool, not a serving path. It needs UKA_NATIVE_GPU_TS=1
// and refuses to run without it, because without the GPU clock the interval
// would be the host's polling delay.
#include "native.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "abi/pm4.hpp"

namespace {

using uka::amd::GpuInterval;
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

constexpr std::array<std::uint32_t, 3> groups{1, 1, 1};
constexpr std::array<std::uint32_t, 3> threads{1, 1, 1};

struct Variant {
  const char *name;
  bool release;  // a RELEASE_MEM fence after this dispatch
  bool acquire;  // the acquire preamble's cache control word
  bool flush;    // CS_PARTIAL_FLUSH after this dispatch
};

// Cumulative ladder: each step removes exactly one packet from the previous.
constexpr std::array<Variant, 4> variants{{
    {"a-current", true, true, true},
    {"b-no-release", false, true, true},
    {"c-no-acquire", false, false, true},
    {"d-no-flush", false, false, false},
}};

std::vector<std::uint32_t> build_stream(const uka::amd::abi::Pm4 &traits,
                                       const KernelImage &kernel,
                                       std::uint64_t entry_va,
                                       std::uint64_t kernarg_va,
                                       std::uint64_t fence_va,
                                       const Variant &variant,
                                       std::uint32_t count) {
  const uka::amd::abi::ComputeDispatch spec{
      entry_va, kernarg_va, 0, kernel.rsrc1, kernel.rsrc2,
      kernel.rsrc3, kernel.lds_bytes, groups, threads};
  auto dispatch = uka::amd::abi::dispatch_program_packet(traits, spec);
  // Word 7 of the preamble is the GCR control of the acquire packet. Zeroing
  // it keeps the packet and the dispatch state around it but removes the cache
  // maintenance, which is the cost being measured.
  if (!variant.acquire)
    dispatch[7] = 0;
  const auto flush = uka::amd::abi::execution_barrier_packet();
  const auto signal =
      uka::amd::abi::completion_signal_packet(traits, fence_va, 0);
  std::vector<std::uint32_t> stream;
  stream.reserve(size_t(count) *
                 (dispatch.size() + flush.size() + signal.size()));
  for (std::uint32_t i = 0; i < count; ++i) {
    stream.insert(stream.end(), dispatch.begin(), dispatch.end());
    if (variant.flush)
      stream.insert(stream.end(), flush.begin(), flush.end());
    if (variant.release)
      stream.insert(stream.end(), signal.begin(), signal.end());
  }
  return stream;
}

// One publication: reset the window, publish the stream, drain, read the single
// interval the GPU clock produced for it.
double measure_once(NativeQueue &queue, const std::vector<std::uint32_t> &stream,
                    std::chrono::milliseconds timeout) {
  queue.reset_gpu_ts();
  queue.submit_probe_ib(stream, timeout);
  if (std::getenv("BOUNDARY_DEBUG")) {
    const auto st = queue.stats();
    std::fprintf(stderr,
                 "BOUNDARY_SUBMIT submitted=%llu completed=%llu wptr=%llu "
                 "rptr=%llu dwords=%zu\n",
                 (unsigned long long)st.submitted,
                 (unsigned long long)st.completed,
                 (unsigned long long)st.write_pointer,
                 (unsigned long long)st.read_pointer, stream.size());
  }
  queue.wait_idle(timeout);
  const auto intervals = queue.gpu_intervals();
  if (intervals.size() != 1)
    throw Failure("expected exactly one publication interval");
  return double(intervals.front().end_ns - intervals.front().start_ns);
}

double median(std::vector<double> values) {
  if (values.empty())
    return 0;
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

struct Row {
  std::string variant;
  std::uint32_t kernels = 0;
  double min_ns = 0, median_ns = 0, max_ns = 0;
};

} // namespace

int main(int argc, char **argv) {
  std::string arch = "auto";
  std::string kernel_name = "uka_r2_nop";
  std::string hsaco_dir = ".";
  std::uint32_t kernels = 100;
  std::uint32_t reps = 9;
  std::int64_t timeout_ms = 30000;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--arch" && i + 1 < argc)
      arch = argv[++i];
    else if (arg == "--kernel" && i + 1 < argc)
      kernel_name = argv[++i];
    else if (arg == "--hsaco-dir" && i + 1 < argc)
      hsaco_dir = argv[++i];
    else if (arg == "--kernels" && i + 1 < argc)
      kernels = std::uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (arg == "--reps" && i + 1 < argc)
      reps = std::uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (arg == "--timeout-ms" && i + 1 < argc)
      timeout_ms = std::strtoll(argv[++i], nullptr, 10);
    else {
      std::fprintf(stderr,
                   "usage: %s [--arch auto|gfx1201|gfx1151] --hsaco-dir DIR "
                   "[--kernels N] [--reps R] [--timeout-ms T]\n",
                   argv[0]);
      return 2;
    }
  }
  if (kernels < 1 || reps < 1) {
    std::fprintf(stderr, "--kernels must be >= 1 and --reps >= 1\n");
    return 2;
  }
  const char *ts = std::getenv("UKA_NATIVE_GPU_TS");
  if (!ts || ts[0] == '0') {
    std::fprintf(stderr,
                 "UKA_NATIVE_GPU_TS=1 is required: without the GPU clock the "
                 "interval is the host's polling delay\n");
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
    Recorder history;
    NativeDevice device(target->node, history);
    const auto kernel =
        uka::amd::load_hsaco(bytes, target->arch, kernel_name);
    NativeAllocation kernarg = device.allocate(256, MemoryDomain::gtt);
    NativeAllocation fence = device.allocate(256, MemoryDomain::gtt);
    NativeAllocation out = device.allocate(4096, MemoryDomain::visible_vram);
    NativeAllocation launches = device.allocate(4096, MemoryDomain::gtt);
    std::memset(fence.cpu().data(), 0, fence.size());
    std::memset(out.cpu().data(), 0, out.size());
    std::memset(launches.cpu().data(), 0, launches.size());
    // A zeroed kernarg is right for the empty kernel; the write_a variant needs
    // two real pointers, and both shapes read only what they are given.
    const std::array<std::uint64_t, 2> arguments{out.va(), launches.va()};
    std::memset(kernarg.cpu().data(), 0, kernarg.size());
    std::memcpy(kernarg.cpu().data(), arguments.data(), sizeof(arguments));
    NativeQueue queue(device, 2, NativeQueue::default_ring_dwords, 4);
    const auto clock_hz = queue.probe_gpu_clock_hz();
    require(clock_hz != 0, "UKA_NATIVE_GPU_TS did not calibrate a GPU clock");
    const auto traits = uka::amd::abi::pm4(arch_value(target->arch));
    // Map the code object into this queue's VM and take the entry address the
    // mapping produced. A raw indirect buffer that names the ELF entry offset
    // instead would dispatch into an unmapped VA.
    const auto entry_va = queue.probe_code_entry(kernel);
    if (std::getenv("BOUNDARY_DEBUG"))
      std::fprintf(stderr, "BOUNDARY_ENTRY clock_hz=%llu va=%llu elf=%llu\n",
                   (unsigned long long)clock_hz,
                   (unsigned long long)entry_va,
                   (unsigned long long)kernel.entry);
    std::printf("BOUNDARY_TARGET arch=%s node=%s hsaco=%s clock_mhz=%.3f "
                "kernels=%u reps=%u\n",
                target->arch.c_str(), target->node.c_str(), path.c_str(),
                double(clock_hz) / 1e6, kernels, reps);

    // Warm-up: the first publication pays for page faults on the probe buffer
    // and the kernarg, which would otherwise land in the N=1 baseline.
    for (int i = 0; i < 3; ++i) {
      const auto warm = build_stream(traits, kernel, entry_va, kernarg.va(),
                                     fence.va(), variants[0], 1);
      measure_once(queue, warm, timeout);
    }

    std::vector<Row> rows;
    if (std::getenv("BOUNDARY_DEBUG"))
      std::fprintf(stderr, "BOUNDARY_LAYOUT entry_va=%llu image_va=%llu "
                           "ib_va=%llu kernarg_va=%llu\n",
                   (unsigned long long)entry_va,
                   (unsigned long long)queue.image_va(kernel),
                   (unsigned long long)queue.probe_ib_va(),
                   (unsigned long long)kernarg.va());
    std::vector<double> per_boundary(variants.size(), 0.0);
    // The ladder runs N=1 first as its own rung: one dispatch per publication is
    // the only shape where the fixed cost of the publication is the whole
    // measurement, so it has to survive on its own before N>1 is asked for.
    // With kernels == 1 there is no second rung to difference against, so the
    // per-boundary column stays zero instead of dividing by zero.
    std::vector<std::uint32_t> counts{1u};
    if (kernels > 1)
      counts.push_back(kernels);
    for (size_t v = 0; v < variants.size(); ++v) {
      for (const std::uint32_t count : counts) {
        std::vector<double> samples;
        samples.reserve(reps);
        const auto stream = build_stream(traits, kernel, entry_va,
                                         kernarg.va(), fence.va(), variants[v],
                                         count);
        for (std::uint32_t rep = 0; rep < reps; ++rep)
          samples.push_back(measure_once(queue, stream, timeout));
        Row row;
        row.variant = variants[v].name;
        row.kernels = count;
        row.min_ns = *std::min_element(samples.begin(), samples.end());
        row.median_ns = median(samples);
        row.max_ns = *std::max_element(samples.begin(), samples.end());
        rows.push_back(row);
      }
      const auto &one = rows[rows.size() - counts.size()];
      const auto &many = rows[rows.size() - 1];
      per_boundary[v] = kernels > 1
                            ? (many.median_ns - one.median_ns) /
                                  double(kernels - 1)
                            : 0.0;
    }
    for (const auto &row : rows)
      std::printf("BOUNDARY variant=%s kernels=%u min_ns=%.1f median_ns=%.1f "
                  "max_ns=%.1f\n",
                  row.variant.c_str(), row.kernels, row.min_ns, row.median_ns,
                  row.max_ns);
    for (size_t v = 0; v < variants.size(); ++v) {
      std::printf("BOUNDARY_PER_KERNEL variant=%s ns=%.2f delta_vs_a_ns=%+.2f\n",
                  variants[v].name, per_boundary[v],
                  per_boundary[v] - per_boundary[0]);
    }
    const auto stats = queue.stats();
    std::printf("BOUNDARY_QUEUE gpu=%u queue=%u submitted=%llu "
                "stamp_errors=%llu dropped=%llu entries=%llu\n",
                stats.gpu, stats.queue,
                (unsigned long long)stats.submitted,
                (unsigned long long)stats.gpu_stamp_errors,
                (unsigned long long)stats.gpu_stamp_dropped,
                (unsigned long long)stats.gpu_stamp_entries);
    return 0;
  } catch (const Failure &failure) {
    std::fprintf(stderr, "BOUNDARY_FAIL %s\n", failure.what());
    return 1;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "BOUNDARY_ERROR %s\n", error.what());
    return 1;
  }
}
