#include "kernel_parity_fixture.hpp"
#include "native.hpp"
#include "p2_sha.hpp"
#include "p2_workload.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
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

struct Samples {
  std::vector<double> submit_us, latency_us;
};
void add_sample(Samples &samples, Clock::time_point start,
                Clock::time_point submitted, Clock::time_point complete) {
  samples.submit_us.push_back(
      std::chrono::duration<double, std::micro>(submitted - start).count());
  samples.latency_us.push_back(
      std::chrono::duration<double, std::micro>(complete - start).count());
}
void write_metric(std::ostringstream &out, std::string_view prefix,
                  const Samples &samples) {
  const auto submission = p2work::percentiles(samples.submit_us);
  const auto latency = p2work::percentiles(samples.latency_us);
  out << std::fixed << std::setprecision(3)
      << prefix << "_submit_us_p50=" << submission.p50 << "\n"
      << prefix << "_submit_us_p95=" << submission.p95 << "\n"
      << prefix << "_submit_us_p99=" << submission.p99 << "\n"
      << prefix << "_submit_us_mean=" << submission.mean << "\n"
      << prefix << "_latency_us_p50=" << latency.p50 << "\n"
      << prefix << "_latency_us_p95=" << latency.p95 << "\n"
      << prefix << "_latency_us_p99=" << latency.p99 << "\n"
      << prefix << "_latency_us_mean=" << latency.mean << "\n";
}

void write_report(const std::filesystem::path &path, const std::string &text) {
  if (path.empty())
    return;
  std::ofstream file(path);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file << text;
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

int cpu_self_test(const std::filesystem::path &report_path) {
  std::array<uint32_t, p2work::total_elements> input{}, output{};
  p2work::initialize(input, output);
  const auto initial = output;
  p2work::reference(input, output, 16);
  require(output != initial, "P2 CPU reference did not evolve output state");
  const std::string hash = p2work::sha256_hex(output);
  require(hash == "3359c65b957315a8fe1e25941e70f65951a37c56d83acea87d4a812e97200036",
          "P2 CPU reference SHA-256 mismatch");
  const auto stats = p2work::percentiles({1.0, 2.0, 3.0, 4.0});
  require(stats.p50 > 2.0 && stats.p50 < 3.0 && stats.p99 > 3.9 &&
              stats.p99 <= 4.0,
          "P2 percentile calculation mismatch");
  std::ostringstream report;
  report << "UKA_NATIVE_P2_BENCH_CPU_SELFTEST_V1\n"
         << "mode=cpu-self-test\n"
         << "gpu_execution=not_attempted\n"
         << "workload_iterations=16\n"
         << "workload_sha256=" << hash << "\n"
         << "reference_model=pass\n"
         << "percentile_model=pass\n"
         << "result=pass\n";
  write_report(report_path, report.str());
  std::cout << "P2 native benchmark CPU self-test passed\n";
  return 0;
}

struct Options {
  uint32_t iterations = 256, warmup = 16, signal_iterations = 128;
  std::string build = "unknown";
};
uint32_t parse_unsigned(const char *text, const char *name) {
  size_t end = 0;
  const auto value = std::stoull(text, &end);
  if (!end || text[end] || value > UINT32_MAX)
    throw std::invalid_argument(std::string("invalid ") + name);
  return uint32_t(value);
}
Options parse_options(int argc, char **argv, int first) {
  Options result;
  for (int i = first; i < argc; ++i) {
    const std::string_view option(argv[i]);
    auto value = [&](const char *name) {
      if (++i == argc)
        throw std::invalid_argument(std::string("missing ") + name + " value");
      return argv[i];
    };
    if (option == "--iterations")
      result.iterations = parse_unsigned(value("iterations"), "iterations");
    else if (option == "--warmup")
      result.warmup = parse_unsigned(value("warmup"), "warmup");
    else if (option == "--signal-iterations")
      result.signal_iterations =
          parse_unsigned(value("signal-iterations"), "signal-iterations");
    else if (option == "--build")
      result.build = value("build");
    else
      throw std::invalid_argument("unknown option " + std::string(option));
  }
  if (!result.iterations || !result.signal_iterations)
    throw std::invalid_argument("iterations must be positive");
  return result;
}

using WorkloadWords = std::array<uint32_t, p2work::total_elements>;

int gpu_bench(std::string_view arch_name, const std::filesystem::path &hsaco,
              const std::filesystem::path &report_path, Options options) {
  const auto target = parity::target(arch_name);
  constexpr std::string_view kernel_name = "p2_verify_step";
  auto image = load_hsaco(parity::read(hsaco), arch_name, kernel_name);

  WorkloadWords input{}, reference_output{};
  p2work::initialize(input, reference_output);
  Recorder recorder;
  NativeDevice device(find_node(target), recorder);
  NativeAllocation input_gpu =
      device.allocate(sizeof(input), MemoryDomain::visible_vram);
  NativeAllocation output_gpu =
      device.allocate(sizeof(reference_output), MemoryDomain::visible_vram);
  require(input_gpu.cpu().size() >= sizeof(input) &&
              output_gpu.cpu().size() >= sizeof(reference_output),
          "P2 benchmark allocations are not CPU-visible");
  std::memcpy(input_gpu.cpu().data(), input.data(), sizeof(input));
  std::memcpy(output_gpu.cpu().data(), reference_output.data(),
              sizeof(reference_output));

  NativeQueue queue(device, 8, NativeQueue::default_ring_dwords, 4);
  constexpr std::array<uint32_t, 3> threads{p2work::block_threads, 1, 1};
  const auto first = p2work::cases[0];
  std::vector<HcqChainStep> chain_steps;
  chain_steps.reserve(p2work::chain_steps);
  for (size_t step = 0; step < p2work::chain_steps; ++step) {
    const size_t byte_offset = p2work::lane_offset(first.lane) * sizeof(uint32_t);
    chain_steps.push_back(
        {&image,
         {input_gpu.va() + byte_offset, output_gpu.va() + byte_offset,
          first.width, p2work::round_value(step)},
         {p2work::groups_for_width(first.width), 1, 1}, threads});
  }
  NativeHcqChain chain(queue, chain_steps, 8);
  const auto template_before = chain.immutable_template();

  Samples signal_samples;
  const uint64_t signal_total = uint64_t(options.warmup) + options.signal_iterations;
  for (uint64_t iteration = 0; iteration < signal_total; ++iteration) {
    const auto start = Clock::now();
    const uint64_t fence = queue.submit_signal();
    const auto submitted = Clock::now();
    queue.wait(fence);
    const auto complete = Clock::now();
    if (iteration >= options.warmup)
      add_sample(signal_samples, start, submitted, complete);
  }

  Samples replay_samples;
  std::array<std::array<uint64_t, 4>, p2work::chain_steps> argument_values{};
  std::array<HcqReplayStep, p2work::chain_steps> updates{};
  const uint64_t replay_total = uint64_t(options.warmup) + options.iterations;
  for (uint64_t iteration = 0; iteration < replay_total; ++iteration) {
    const auto &current = p2work::cases[size_t(iteration % p2work::cases.size())];
    const size_t byte_offset = p2work::lane_offset(current.lane) * sizeof(uint32_t);
    const std::array<uint32_t, 3> groups{
        p2work::groups_for_width(current.width), 1, 1};
    for (size_t step = 0; step < p2work::chain_steps; ++step) {
      argument_values[step] = {input_gpu.va() + byte_offset,
                               output_gpu.va() + byte_offset, current.width,
                               p2work::round_value(step)};
      updates[step].arguments = std::span<const uint64_t>(
          argument_values[step].data(), argument_values[step].size());
      updates[step].groups = groups;
    }
    const auto start = Clock::now();
    const uint64_t fence = chain.replay(updates);
    const auto submitted = Clock::now();
    queue.wait(fence);
    const auto complete = Clock::now();
    if (iteration >= options.warmup)
      add_sample(replay_samples, start, submitted, complete);
  }

  p2work::reference(input, reference_output, replay_total);
  const auto *actual = reinterpret_cast<const uint32_t *>(output_gpu.cpu().data());
  require(std::memcmp(actual, reference_output.data(), sizeof(reference_output)) == 0,
          "native HCQ output differs from the CPU reference");
  const std::string hash = p2work::sha256_hex({actual, p2work::total_elements});
  const auto final_template = chain.immutable_template();
  require(final_template == template_before,
          "native HCQ replay mutated the immutable PM4 template");
  const auto stats = chain.stats();
  require(stats.replay_count == replay_total && stats.last_fence == queue.last_submitted(),
          "native HCQ replay accounting mismatch");
  const auto snapshot = recorder.snapshot();
  require(!snapshot.empty() && snapshot.size() <= 256,
          "native HCQ Flight Recorder is empty or unbounded");

  std::ostringstream report;
  report << "UKA_NATIVE_P2_HCQ_BENCH_V1\n"
         << "mode=native-hcq-replay\n"
         << "arch=" << arch_name << "\n"
         << "build=" << options.build << "\n"
         << "kfd=" << device.kfd_version() << "\n"
         << "iterations=" << options.iterations << "\n"
         << "warmup=" << options.warmup << "\n"
         << "chain_steps=" << p2work::chain_steps << "\n"
         << "slot_count=" << stats.slot_count << "\n"
         << "template_dwords=" << stats.template_dwords << "\n"
         << "template_hash=" << std::hex << stats.template_hash << std::dec << "\n"
         << "p2a_signal_iterations=" << options.signal_iterations << "\n";
  write_metric(report, "p2a_signal", signal_samples);
  report << "p2b_replay_iterations=" << options.iterations << "\n";
  write_metric(report, "p2b_replay", replay_samples);
  report << "width_sequence";
  for (const auto &c : p2work::cases)
    report << " " << c.width << "@lane" << c.lane;
  report << "\n"
         << "output_sha256=" << hash << "\n"
         << "cpu_reference=pass\n"
         << "immutable_template=pass\n"
         << "generation_retired_patch_guard=pass\n"
         << "flight_recorder_events=" << snapshot.size() << "\n"
         << "result=pass\n";
  write_report(report_path, report.str());
  std::cout << arch_name << " P2 native HCQ benchmark passed sha256=" << hash << "\n";
  return 0;
}

int check_hsaco(std::string_view arch_name, const std::filesystem::path &path) {
  auto image = load_hsaco(parity::read(path), arch_name, "p2_verify_step");
  validate_hcq_dispatch(image, 4, {4, 1, 1}, {p2work::block_threads, 1, 1});
  std::cout << arch_name << " COV5 descriptor=" << image.descriptor
            << " entry=" << image.entry << " kernarg=" << image.kernarg_size
            << "\n";
  return 0;
}

void usage() {
  std::cerr << "Usage: uka-native-p2-hcq-bench [--self-test [REPORT]]\n"
               "       uka-native-p2-hcq-bench --check-hsaco ARCH HSACO\n"
               "       uka-native-p2-hcq-bench ARCH HSACO REPORT "
               "[--iterations N] [--warmup N] [--signal-iterations N] [--build TEXT]\n";
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 1)
    return cpu_self_test({});
  if (std::string_view(argv[1]) == "--check-hsaco") {
    if (argc != 4) {
      usage();
      return 2;
    }
    return check_hsaco(argv[2], argv[3]);
  }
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
  return gpu_bench(argv[1], argv[2], argv[3], parse_options(argc, argv, 4));
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
