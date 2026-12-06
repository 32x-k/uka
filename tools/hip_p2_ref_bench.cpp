#include "kernel_parity_fixture.hpp"
#include "p2_sha.hpp"
#include "p2_workload.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime_api.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

void check(hipError_t result, const char *operation) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(result));
}
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void select_device(std::string_view arch) {
  parity::target(arch);
  int count = 0;
  check(hipGetDeviceCount(&count), "hipGetDeviceCount");
  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, i), "hipGetDeviceProperties");
    if (std::string_view(props.gcnArchName)
            .substr(0, std::string_view(props.gcnArchName).find(':')) == arch) {
      check(hipSetDevice(i), "hipSetDevice");
      return;
    }
  }
  throw std::runtime_error("requested HIP architecture unavailable");
}

struct Buffer {
  void *ptr = nullptr;
  explicit Buffer(size_t bytes) { check(hipMalloc(&ptr, bytes), "hipMalloc"); }
  ~Buffer() { (void)hipFree(ptr); }
  Buffer(const Buffer &) = delete;
};
struct Module {
  hipModule_t handle{};
  explicit Module(const void *image) {
    check(hipModuleLoadData(&handle, image), "hipModuleLoadData");
  }
  ~Module() { (void)hipModuleUnload(handle); }
  Module(const Module &) = delete;
};
struct Stream {
  hipStream_t handle{};
  Stream() { check(hipStreamCreate(&handle), "hipStreamCreate"); }
  ~Stream() { (void)hipStreamDestroy(handle); }
  Stream(const Stream &) = delete;
};

struct StepArgs {
  void *input = nullptr, *output = nullptr;
  uint64_t width = 0, round = 0;
  void *params[4] = {};
  StepArgs() {
    params[0] = &input;
    params[1] = &output;
    params[2] = &width;
    params[3] = &round;
  }
  void set(void *in, void *out, uint64_t w, uint64_t r) {
    input = in;
    output = out;
    width = w;
    round = r;
  }
};

hipKernelNodeParams node_params(hipFunction_t function, StepArgs &args,
                                uint32_t width) {
  hipKernelNodeParams params{};
  params.blockDim = dim3(p2work::block_threads, 1, 1);
  params.extra = nullptr;
  params.func = function;
  params.gridDim = dim3(p2work::groups_for_width(width), 1, 1);
  params.kernelParams = args.params;
  params.sharedMemBytes = 0;
  return params;
}

struct ChainGraph {
  hipGraph_t graph{};
  hipGraphExec_t exec{};
  hipFunction_t function{};
  std::array<hipGraphNode_t, p2work::chain_steps> nodes{};
  std::array<StepArgs, p2work::chain_steps> args{};
  std::array<hipKernelNodeParams, p2work::chain_steps> params{};

  ChainGraph(hipFunction_t kernel, const p2work::VerifyCase &c,
             uint32_t *input_base, uint32_t *output_base)
      : function(kernel) {
    check(hipGraphCreate(&graph, 0), "hipGraphCreate");
    try {
      configure(c, input_base, output_base);
      for (size_t step = 0; step < p2work::chain_steps; ++step) {
        const hipGraphNode_t *dependency = step ? &nodes[step - 1] : nullptr;
        check(hipGraphAddKernelNode(&nodes[step], graph, dependency,
                                    step ? 1 : 0, &params[step]),
              "hipGraphAddKernelNode");
      }
      check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
            "hipGraphInstantiate");
    } catch (...) {
      if (graph)
        (void)hipGraphDestroy(graph);
      graph = nullptr;
      throw;
    }
  }
  ~ChainGraph() {
    if (exec)
      (void)hipGraphExecDestroy(exec);
    if (graph)
      (void)hipGraphDestroy(graph);
  }
  ChainGraph(const ChainGraph &) = delete;

  void configure(const p2work::VerifyCase &c, uint32_t *input_base,
                 uint32_t *output_base) {
    const size_t offset = p2work::lane_offset(c.lane);
    for (size_t step = 0; step < p2work::chain_steps; ++step) {
      args[step].set(input_base + offset, output_base + offset, c.width,
                     p2work::round_value(step));
      params[step] = node_params(function, args[step], c.width);
    }
  }
};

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

struct Options {
  uint32_t iterations = 256, warmup = 16;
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
    else if (option == "--build")
      result.build = value("build");
    else
      throw std::invalid_argument("unknown option " + std::string(option));
  }
  if (!result.iterations)
    throw std::invalid_argument("iterations must be positive");
  return result;
}

using WorkloadWords = std::array<uint32_t, p2work::total_elements>;
WorkloadWords make_initial_output() {
  WorkloadWords output{};
  for (uint32_t lane = 0; lane < p2work::lanes; ++lane)
    for (uint32_t i = 0; i < p2work::lane_elements; ++i)
      output[p2work::lane_offset(lane) + i] = p2work::initial_output_at(lane, i);
  return output;
}
struct ModeResult {
  Samples samples;
  std::string sha256;
};

void copy_initial_output(Buffer &output, const WorkloadWords &initial) {
  check(hipMemcpy(output.ptr, initial.data(), sizeof(initial),
                  hipMemcpyHostToDevice),
        "restore initial output");
}
void prepare_reference(const WorkloadWords &input, WorkloadWords &output,
                       uint64_t iterations) {
  p2work::reference(input, output, iterations);
}
std::string finish_output(Buffer &output, const WorkloadWords &expected) {
  WorkloadWords actual{};
  check(hipMemcpy(actual.data(), output.ptr, sizeof(actual),
                  hipMemcpyDeviceToHost),
        "copy benchmark output");
  require(std::memcmp(actual.data(), expected.data(), sizeof(actual)) == 0,
          "HIP output differs from the CPU reference");
  return p2work::sha256_hex(actual);
}

ModeResult run_launch(hipFunction_t function, hipStream_t stream,
                      uint32_t *input_base, uint32_t *output_base,
                      const WorkloadWords &input, Buffer &output,
                      const Options &options) {
  WorkloadWords expected = make_initial_output();
  copy_initial_output(output, expected);
  const uint64_t total = uint64_t(options.warmup) + options.iterations;
  prepare_reference(input, expected, total);

  ModeResult result;
  std::array<StepArgs, p2work::chain_steps> args{};
  for (uint64_t iteration = 0; iteration < total; ++iteration) {
    const auto &current = p2work::cases[size_t(iteration % p2work::cases.size())];
    const size_t offset = p2work::lane_offset(current.lane);
    for (size_t step = 0; step < p2work::chain_steps; ++step)
      args[step].set(input_base + offset, output_base + offset, current.width,
                     p2work::round_value(step));
    const uint32_t groups = p2work::groups_for_width(current.width);
    const auto start = Clock::now();
    for (size_t step = 0; step < p2work::chain_steps; ++step)
      check(hipModuleLaunchKernel(function, groups, 1, 1,
                                  p2work::block_threads, 1, 1, 0, stream,
                                  args[step].params, nullptr),
            "hipModuleLaunchKernel");
    const auto submitted = Clock::now();
    check(hipStreamSynchronize(stream), "hipStreamSynchronize");
    const auto complete = Clock::now();
    if (iteration >= options.warmup)
      add_sample(result.samples, start, submitted, complete);
  }
  result.sha256 = finish_output(output, expected);
  return result;
}

void configure_graph_args(ChainGraph &chain, const p2work::VerifyCase &c,
                          uint32_t *input_base, uint32_t *output_base) {
  chain.configure(c, input_base, output_base);
}

ModeResult run_graph_update(hipFunction_t function, hipStream_t stream,
                            uint32_t *input_base, uint32_t *output_base,
                            const WorkloadWords &input, Buffer &output,
                            const Options &options) {
  WorkloadWords expected = make_initial_output();
  copy_initial_output(output, expected);
  const uint64_t total = uint64_t(options.warmup) + options.iterations;
  prepare_reference(input, expected, total);

  ChainGraph chain(function, p2work::cases[0], input_base, output_base);
  ModeResult result;
  for (uint64_t iteration = 0; iteration < total; ++iteration) {
    const auto &current = p2work::cases[size_t(iteration % p2work::cases.size())];
    configure_graph_args(chain, current, input_base, output_base);
    const auto start = Clock::now();
    for (size_t step = 0; step < p2work::chain_steps; ++step)
      check(hipGraphExecKernelNodeSetParams(chain.exec, chain.nodes[step],
                                            &chain.params[step]),
            "hipGraphExecKernelNodeSetParams");
    check(hipGraphLaunch(chain.exec, stream), "hipGraphLaunch");
    const auto submitted = Clock::now();
    check(hipStreamSynchronize(stream), "hipStreamSynchronize");
    const auto complete = Clock::now();
    if (iteration >= options.warmup)
      add_sample(result.samples, start, submitted, complete);
  }
  result.sha256 = finish_output(output, expected);
  return result;
}

ModeResult run_prebuilt(hipFunction_t function, hipStream_t stream,
                        uint32_t *input_base, uint32_t *output_base,
                        const WorkloadWords &input, Buffer &output,
                        const Options &options) {
  WorkloadWords expected = make_initial_output();
  copy_initial_output(output, expected);
  const uint64_t total = uint64_t(options.warmup) + options.iterations;
  prepare_reference(input, expected, total);

  std::vector<std::unique_ptr<ChainGraph>> graphs;
  graphs.reserve(p2work::cases.size());
  for (const auto &c : p2work::cases)
    graphs.push_back(std::make_unique<ChainGraph>(function, c, input_base,
                                                  output_base));

  ModeResult result;
  for (uint64_t iteration = 0; iteration < total; ++iteration) {
    const size_t index = size_t(iteration % p2work::cases.size());
    const auto start = Clock::now();
    check(hipGraphLaunch(graphs[index]->exec, stream), "hipGraphLaunch");
    const auto submitted = Clock::now();
    check(hipStreamSynchronize(stream), "hipStreamSynchronize");
    const auto complete = Clock::now();
    if (iteration >= options.warmup)
      add_sample(result.samples, start, submitted, complete);
  }
  result.sha256 = finish_output(output, expected);
  return result;
}

void write_report(const std::filesystem::path &path, const std::string &text) {
  std::ofstream file(path);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file << text;
}

int run(std::string_view arch_name, const std::filesystem::path &hsaco_path,
        const std::filesystem::path &report_path, const Options &options) {
  auto hsaco = parity::read(hsaco_path);
  require(!hsaco.empty(), "empty P2 HSACO input");
  select_device(arch_name);
  Module module(hsaco.data());
  hipFunction_t function{};
  check(hipModuleGetFunction(&function, module.handle, "p2_verify_step"),
        "hipModuleGetFunction");

  WorkloadWords input{}, initial_output{};
  p2work::initialize(input, initial_output);
  Buffer input_gpu(sizeof(input)), output_gpu(sizeof(initial_output));
  check(hipMemcpy(input_gpu.ptr, input.data(), sizeof(input),
                  hipMemcpyHostToDevice),
        "copy benchmark input");
  Stream stream;
  auto *input_base = static_cast<uint32_t *>(input_gpu.ptr);
  auto *output_base = static_cast<uint32_t *>(output_gpu.ptr);

  const auto launch = run_launch(function, stream.handle, input_base, output_base,
                                 input, output_gpu, options);
  const auto graph_update = run_graph_update(function, stream.handle, input_base,
                                             output_base, input, output_gpu,
                                             options);
  const auto prebuilt = run_prebuilt(function, stream.handle, input_base,
                                     output_base, input, output_gpu, options);
  require(launch.sha256 == graph_update.sha256 &&
              launch.sha256 == prebuilt.sha256,
          "HIP P2 benchmark mode SHA-256 mismatch");

  std::ostringstream report;
  report << "UKA_HIP_P2_REF_BENCH_V1\n"
         << "mode=hip-reference\n"
         << "arch=" << arch_name << "\n"
         << "build=" << options.build << "\n"
         << "iterations=" << options.iterations << "\n"
         << "warmup=" << options.warmup << "\n"
         << "chain_steps=" << p2work::chain_steps << "\n";
  write_metric(report, "hip_launch", launch.samples);
  write_metric(report, "hip_graph_update", graph_update.samples);
  write_metric(report, "hip_prebuilt_graphs", prebuilt.samples);
  report << "width_sequence";
  for (const auto &c : p2work::cases)
    report << " " << c.width << "@lane" << c.lane;
  report << "\n"
         << "hip_launch_sha256=" << launch.sha256 << "\n"
         << "hip_graph_update_sha256=" << graph_update.sha256 << "\n"
         << "hip_prebuilt_graphs_sha256=" << prebuilt.sha256 << "\n"
         << "cpu_reference=pass\n"
         << "mode_parity=pass\n"
         << "result=pass\n";
  write_report(report_path, report.str());
  std::cout << arch_name << " HIP P2 reference benchmark passed sha256="
            << launch.sha256 << "\n";
  return 0;
}

void usage() {
  std::cerr << "Usage: uka-hip-p2-ref-bench ARCH HSACO REPORT "
               "[--iterations N] [--warmup N] [--build TEXT]\n";
}
} // namespace

int main(int argc, char **argv) try {
  if (argc < 4) {
    usage();
    return 2;
  }
  return run(argv[1], argv[2], argv[3], parse_options(argc, argv, 4));
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
