#include "uka/rope.hpp"
#include "hsaco.hpp"
#include "hsaco_audit.hpp"
#include "native.hpp"
#include "uka/exl3.hpp"
#include "uka/hip_backend_boundary.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <hip/hip_runtime_api.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <openssl/sha.h>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/wait.h>
#include <unistd.h>
#include <type_traits>
#include <vector>

namespace {

static_assert(!std::is_polymorphic_v<uka::backend::HipKernelLauncher<
              uka::backend::StaticKernelSpec<int32_t>>>);

using Bytes = std::vector<std::byte>;
using Clock = std::chrono::steady_clock;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void hip_check(hipError_t result, const char *operation) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(result));
}

template <class T> void append_pod(Bytes &out, const T &value) {
  const auto *bytes = reinterpret_cast<const std::byte *>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <class T> Bytes pod_bytes(const T &value) {
  Bytes out(sizeof(T));
  std::memcpy(out.data(), &value, sizeof(T));
  return out;
}

Bytes random_bytes(size_t count, uint64_t seed) {
  Bytes out(count);
  uint64_t state = seed ? seed : 1;
  for (auto &byte : out) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    byte = static_cast<std::byte>(state >> 32);
  }
  return out;
}

Bytes fill_bytes(size_t count, uint32_t seed) {
  Bytes out(count);
  for (size_t i = 0; i < count; ++i)
    out[i] = static_cast<std::byte>((seed + i * 37 + (i >> 3) * 11) & 0xff);
  return out;
}

Bytes float_data(size_t count, uint32_t seed, bool positive = false) {
  Bytes out;
  out.reserve(count * sizeof(float));
  for (size_t i = 0; i < count; ++i) {
    const int pattern = int((i * 29 + seed * 17 + (i >> 5) * 7) % 61);
    float value = (float(pattern) - 30.0f) / 64.0f;
    if (positive)
      value = 0.75f + float((i * 13 + seed) % 17) / 64.0f;
    append_pod(out, value);
  }
  return out;
}

Bytes u16_data(size_t count, uint32_t seed, bool signs = false) {
  Bytes out;
  out.reserve(count * sizeof(uint16_t));
  constexpr uint16_t values[] = {0x3800, 0x3c00, 0xbc00, 0x4000,
                                 0xb800, 0x3d00, 0xbd00, 0x3555};
  for (size_t i = 0; i < count; ++i) {
    uint16_t value = values[(i + seed) % 8];
    if (signs)
      value = (i + seed) % 5 == 0 ? 0xbc00 : 0x3c00;
    append_pod(out, value);
  }
  return out;
}

Bytes scalar_u32(uint32_t value) {
  Bytes out(sizeof(uint32_t));
  std::memcpy(out.data(), &value, sizeof(value));
  return out;
}

struct BufferSpec {
  Bytes initial;
  bool output = false;
};

using BuildArgs = std::function<std::vector<Bytes>(const std::vector<uint64_t> &)>;
struct Fixture {
  std::string name;
  std::string source;
  std::string kernel_match;
  std::array<uint32_t, 3> groups{}, threads{};
  std::vector<BufferSpec> buffers;
  BuildArgs build_args;
};

Bytes ptr_bytes(uint64_t address) { return pod_bytes(address); }

std::vector<Fixture> make_fixtures() {
  std::vector<Fixture> fixtures;

  {
    constexpr uint32_t rows = 4, cols = 1024, gamma_rows = 2;
    Fixture f{"rms_norm_grouped", "src/kernels/qwen4_ops.hip",
              "rms_norm_grouped_kernel", {rows, 1, 1}, {256, 1, 1},
              {{float_data(rows * cols, 1), false},
               {float_data(gamma_rows * cols, 2, true), false},
               {fill_bytes(rows * cols * sizeof(float), 3), true}},
              [](const std::vector<uint64_t> &a) {
                return std::vector<Bytes>{
                    ptr_bytes(a[0]), ptr_bytes(a[1]), ptr_bytes(a[2]),
                    pod_bytes(int32_t(cols)), pod_bytes(int32_t(gamma_rows)),
                    pod_bytes(1.0e-6f)};
              }};
    fixtures.push_back(std::move(f));
  }

  {
    constexpr uint32_t heads = 4, head_dim = 256, n_rot = 64;
    Fixture f{"qsa_q_norm_rope", "src/kernels/qwen4_ops.hip",
              "qsa_q_norm_rope_kernel", {heads, 1, 1}, {32, 1, 1},
              {{float_data(heads * 2 * head_dim, 4), false},
               {float_data(head_dim, 5, true), false},
               {fill_bytes(heads * head_dim * sizeof(uint16_t), 6), true},
               {scalar_u32(17), false}},
              [](const std::vector<uint64_t> &a) {
                return std::vector<Bytes>{
                    ptr_bytes(a[0]), ptr_bytes(a[1]), ptr_bytes(a[2]),
                    pod_bytes(int32_t(head_dim)), pod_bytes(int32_t(n_rot)),
                    ptr_bytes(a[3]), pod_bytes(uka::RopeParams{10000.0f}), pod_bytes(1.0e-6f)};
              }};
    fixtures.push_back(std::move(f));
  }

  {
    constexpr uint32_t hk = 2, hv = 4, s = 128;
    Fixture f{"gdn_step", "src/kernels/qwen4_ops.hip", "gdn_step_kernel",
              {hv, s / 4, 1}, {128, 1, 1},
              {{float_data(s * hv * s, 7), false},
               {fill_bytes(s * hv * s * sizeof(float), 8), true},
               {float_data(hk * s, 9), false},
               {float_data(hk * s, 10), false},
               {float_data(hv * s, 11), false},
               {float_data(hv, 12), false},
               {float_data(hv, 13, true), false},
               {fill_bytes(hv * s * sizeof(float), 14), true}},
              [](const std::vector<uint64_t> &a) {
                return std::vector<Bytes>{
                    ptr_bytes(a[0]), ptr_bytes(a[1]), ptr_bytes(a[2]),
                    ptr_bytes(a[3]), ptr_bytes(a[4]), ptr_bytes(a[5]),
                    ptr_bytes(a[6]), ptr_bytes(a[7]), pod_bytes(int32_t(hk)),
                    pod_bytes(int32_t(hv))};
              }};
    fixtures.push_back(std::move(f));
  }

  {
    constexpr uint32_t n = 128, k = 2048, nb = k / 32;
    Bytes scales;
    scales.reserve(n * nb * sizeof(uint16_t));
    for (size_t i = 0; i < size_t(n) * nb; ++i) {
      const uint16_t bits = uint16_t(0x3c00 + int(i % 7) - 3);
      append_pod(scales, bits);
    }
    Fixture f{"gemv_uka_q8_f32", "src/kernels/gemv_q.hip",
              "gemv_uka_q8_f32_kernel", {(n + 3) / 4, 1, 1}, {128, 1, 1},
              {{random_bytes(size_t(n) * k, 15), false},
               {std::move(scales), false},
               {float_data(k, 16), false},
               {fill_bytes(n * sizeof(float), 17), true}},
              [](const std::vector<uint64_t> &a) {
                return std::vector<Bytes>{
                    ptr_bytes(a[0]), ptr_bytes(a[1]), ptr_bytes(a[2]),
                    ptr_bytes(a[3]), pod_bytes(int32_t(n)), pod_bytes(int32_t(k))};
              }};
    fixtures.push_back(std::move(f));
  }

  {
    constexpr uint32_t rows = 128, cols = 128, m = 2, rate_x2 = 3;
    constexpr size_t trellis_bytes = size_t(rows) * cols / 16 * rate_x2;
    static_assert(sizeof(uka::Exl3Matrix) == 48);
    Fixture f{"exl3_fused_part_rows_mul1", "src/kernels/exl3_ops.hip",
              "fused_part_rows<3, 2, true, true>", {rows / 128, 1, 1},
              {1024, 1, 1},
              {{random_bytes(trellis_bytes, 18), false},
               {u16_data(cols, 19, true), false},
               {u16_data(rows, 20, true), false},
               {u16_data(m * cols, 21), false},
               {fill_bytes(m * rows * sizeof(float), 22), true}},
              [](const std::vector<uint64_t> &a) {
                uka::Exl3Matrix matrix{};
                matrix.trellis = reinterpret_cast<const void *>(uintptr_t(a[0]));
                matrix.suh = reinterpret_cast<const void *>(uintptr_t(a[1]));
                matrix.svh = reinterpret_cast<const void *>(uintptr_t(a[2]));
                matrix.rows = int32_t(rows);
                matrix.cols = int32_t(cols);
                matrix.bits = 1;
                matrix.half_k = true;
                matrix.cb = uka::Exl3Codebook::MUL1;
                matrix.trellis_bytes = trellis_bytes;
                return std::vector<Bytes>{
                    pod_bytes(matrix), ptr_bytes(a[3]), ptr_bytes(a[4]),
                    pod_bytes(int32_t(cols)), pod_bytes(int32_t(m))};
              }};
    fixtures.push_back(std::move(f));
  }

  return fixtures;
}

Bytes read_binary(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  input.seekg(0, std::ios::end);
  Bytes out(size_t(input.tellg()));
  input.seekg(0);
  input.read(reinterpret_cast<char *>(out.data()), out.size());
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  return out;
}

struct Manifest {
  std::map<std::pair<std::string, std::string>, std::filesystem::path> rows;
};

Manifest read_manifest(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open manifest " + path.string());
  Manifest result;
  std::string line;
  size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty() || line[0] == '#')
      continue;
    const auto first = line.find('\t');
    const auto second = first == std::string::npos ? std::string::npos
                                                   : line.find('\t', first + 1);
    require(first != std::string::npos && second != std::string::npos,
            "malformed manifest row " + std::to_string(line_number));
    const std::string target = line.substr(0, first);
    const std::string source = line.substr(first + 1, second - first - 1);
    result.rows[{target, source}] = line.substr(second + 1);
  }
  require(!result.rows.empty(), "empty HSACO manifest");
  return result;
}

struct Artifact {
  Bytes bytes;
  uka::amd::HsacoAudit audit;
};

struct PreparedCase {
  Fixture fixture;
  const Artifact *artifact = nullptr;
  const uka::amd::KernelAudit *metadata = nullptr;
  uka::amd::KernelImage image;
};

const uka::amd::KernelAudit &find_kernel(const Artifact &artifact,
                                         const Fixture &fixture) {
  const uka::amd::KernelAudit *found = nullptr;
  for (const auto &kernel : artifact.audit.kernels)
    if (kernel.demangled_name.find(fixture.kernel_match) != std::string::npos) {
      require(!found, "ambiguous kernel match for " + fixture.name);
      found = &kernel;
    }
  require(found, "kernel not found for " + fixture.name);
  require(found->loader_accepted && found->readiness == "ready",
          fixture.name + " is not native-loader ready: " + found->loader_error);
  require(!found->hidden_argument_count && !found->private_segment_fixed_size &&
              !found->uses_dynamic_stack && !found->unsupported_argument_count,
          fixture.name + " uses an unsupported kernel ABI");
  return *found;
}

struct PreparedSuite {
  std::map<std::string, Artifact> artifacts;
  std::vector<PreparedCase> cases;
};

PreparedSuite prepare_suite(const Manifest &manifest, std::string_view target) {
  PreparedSuite suite;
  for (const auto &fixture : make_fixtures()) {
    const auto it = manifest.rows.find({std::string(target), fixture.source});
    require(it != manifest.rows.end(),
            "manifest lacks " + fixture.source + " for " + std::string(target));
    auto [artifact_it, inserted] = suite.artifacts.emplace(fixture.source, Artifact{});
    if (inserted) {
      artifact_it->second.bytes = read_binary(it->second);
      artifact_it->second.audit = uka::amd::audit_hsaco(
          artifact_it->second.bytes, target, true);
    }
    const auto &metadata = find_kernel(artifact_it->second, fixture);
    auto image = uka::amd::load_hsaco(artifact_it->second.bytes, target,
                                      metadata.name);
    suite.cases.push_back(
        {fixture, &artifact_it->second, &metadata, std::move(image)});
  }
  return suite;
}

Bytes pack_arguments(const uka::amd::KernelAudit &metadata,
                     const uka::amd::KernelImage &image,
                     const std::vector<Bytes> &arguments) {
  require(arguments.size() == metadata.arguments.size(),
          "argument count mismatch: harness=" +
              std::to_string(arguments.size()) + " metadata=" +
              std::to_string(metadata.arguments.size()));
  Bytes packed(image.kernarg_size);
  for (size_t i = 0; i < arguments.size(); ++i) {
    const auto &arg = metadata.arguments[i];
    require(arguments[i].size() == arg.size,
            "argument size mismatch at index " + std::to_string(i));
    require(arg.offset <= packed.size() && arg.size <= packed.size() - arg.offset,
            "metadata argument escapes the kernarg block");
    std::memcpy(packed.data() + arg.offset, arguments[i].data(), arg.size);
  }
  return packed;
}

std::vector<uint64_t> fake_addresses(size_t count) {
  std::vector<uint64_t> result(count);
  for (size_t i = 0; i < count; ++i)
    result[i] = 0x10000000 + i * 0x200000;
  return result;
}

std::vector<unsigned char> output_bytes(const std::vector<Bytes> &outputs) {
  std::vector<unsigned char> joined;
  size_t total = 0;
  for (const auto &output : outputs)
    total += output.size();
  joined.reserve(total);
  for (const auto &output : outputs)
    for (auto byte : output)
      joined.push_back(static_cast<unsigned char>(byte));
  return joined;
}

std::string sha256_hex(const std::vector<unsigned char> &bytes) {
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  if (!SHA256(bytes.data(), bytes.size(), digest.data()))
    throw std::runtime_error("SHA-256 failed");
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (auto byte : digest)
    out << std::setw(2) << unsigned(byte);
  return out.str();
}

struct RunResult {
  std::vector<Bytes> outputs;
  std::string sha256;
  double microseconds_per_launch = 0;
};

struct HipBuffer {
  void *ptr = nullptr;
  explicit HipBuffer(size_t bytes) {
    hip_check(hipMalloc(&ptr, bytes), "hipMalloc");
  }
  ~HipBuffer() { (void)hipFree(ptr); }
  HipBuffer(const HipBuffer &) = delete;
};

struct HipModule {
  hipModule_t handle{};
  explicit HipModule(const void *image) {
    hip_check(hipModuleLoadData(&handle, image), "hipModuleLoadData");
  }
  ~HipModule() { (void)hipModuleUnload(handle); }
  HipModule(const HipModule &) = delete;
};

struct HipStream {
  hipStream_t handle{};
  HipStream() { hip_check(hipStreamCreate(&handle), "hipStreamCreate"); }
  ~HipStream() { (void)hipStreamDestroy(handle); }
  HipStream(const HipStream &) = delete;
};

RunResult run_hip_case(const PreparedCase &test, unsigned iterations) {
  HipModule module(test.artifact->bytes.data());
  hipFunction_t function{};
  hip_check(hipModuleGetFunction(&function, module.handle,
                                 test.metadata->name.c_str()),
            "hipModuleGetFunction");
  std::vector<std::unique_ptr<HipBuffer>> buffers;
  std::vector<uint64_t> addresses;
  buffers.reserve(test.fixture.buffers.size());
  addresses.reserve(test.fixture.buffers.size());
  for (const auto &buffer : test.fixture.buffers) {
    buffers.push_back(std::make_unique<HipBuffer>(buffer.initial.size()));
    hip_check(hipMemcpy(buffers.back()->ptr, buffer.initial.data(),
                        buffer.initial.size(), hipMemcpyHostToDevice),
              "copy HIP input");
    addresses.push_back(uint64_t(buffers.back()->ptr));
  }
  auto arguments = test.fixture.build_args(addresses);
  (void)pack_arguments(*test.metadata, test.image, arguments);
  std::vector<void *> params;
  params.reserve(arguments.size());
  for (auto &argument : arguments)
    params.push_back(argument.data());

  HipStream stream;
  const auto launch = [&] {
    hip_check(hipModuleLaunchKernel(
                  function, test.fixture.groups[0], test.fixture.groups[1],
                  test.fixture.groups[2], test.fixture.threads[0],
                  test.fixture.threads[1], test.fixture.threads[2], 0,
                  stream.handle, params.data(), nullptr),
              "hipModuleLaunchKernel");
  };
  const auto start = Clock::now();
  for (unsigned i = 0; i < iterations; ++i)
    launch();
  hip_check(hipStreamSynchronize(stream.handle), "hipStreamSynchronize");
  const auto end = Clock::now();

  RunResult result;
  for (size_t i = 0; i < test.fixture.buffers.size(); ++i) {
    if (!test.fixture.buffers[i].output)
      continue;
    Bytes output(test.fixture.buffers[i].initial.size());
    hip_check(hipMemcpy(output.data(), buffers[i]->ptr, output.size(),
                        hipMemcpyDeviceToHost),
              "copy HIP output");
    result.outputs.push_back(std::move(output));
  }
  result.sha256 = sha256_hex(output_bytes(result.outputs));
  result.microseconds_per_launch =
      std::chrono::duration<double, std::micro>(end - start).count() /
      iterations;
  return result;
}

RunResult run_native_case(const PreparedCase &test, uka::amd::NativeDevice &device,
                          uka::amd::NativeQueue &queue, unsigned iterations) {
  std::vector<uka::amd::NativeAllocation> buffers;
  std::vector<uint64_t> addresses;
  buffers.reserve(test.fixture.buffers.size());
  addresses.reserve(test.fixture.buffers.size());
  for (const auto &buffer : test.fixture.buffers) {
    const auto domain = device.arch() == 120001
                            ? uka::amd::MemoryDomain::visible_vram
                            : uka::amd::MemoryDomain::gtt;
    buffers.push_back(device.allocate(buffer.initial.size(), domain));
    auto cpu = buffers.back().cpu();
    require(cpu.size() >= buffer.initial.size(),
            "native allocation is smaller than its fixture buffer");
    std::memcpy(cpu.data(), buffer.initial.data(), buffer.initial.size());
    addresses.push_back(buffers.back().va());
  }
  const auto arguments = test.fixture.build_args(addresses);
  const auto packed = pack_arguments(*test.metadata, test.image, arguments);
  uka::amd::validate_dispatch_bytes(test.image, packed.size(),
                                    test.fixture.groups, test.fixture.threads);

  const auto start = Clock::now();
  uint64_t fence = 0;
  for (unsigned i = 0; i < iterations; ++i)
    fence = queue.submit_bytes(test.image, packed, test.fixture.groups,
                               test.fixture.threads);
  queue.wait(fence);
  const auto end = Clock::now();

  RunResult result;
  for (size_t i = 0; i < test.fixture.buffers.size(); ++i) {
    if (!test.fixture.buffers[i].output)
      continue;
    Bytes output(test.fixture.buffers[i].initial.size());
    auto cpu = buffers[i].cpu();
    require(cpu.size() >= output.size(), "native output allocation is too small");
    std::memcpy(output.data(), cpu.data(), output.size());
    result.outputs.push_back(std::move(output));
  }
  result.sha256 = sha256_hex(output_bytes(result.outputs));
  result.microseconds_per_launch =
      std::chrono::duration<double, std::micro>(end - start).count() /
      iterations;
  return result;
}

void select_device(std::string_view arch) {
  int count = 0;
  hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t props{};
    hip_check(hipGetDeviceProperties(&props, i), "hipGetDeviceProperties");
    const std::string_view name(props.gcnArchName);
    if (name.substr(0, name.find(':')) == arch) {
      hip_check(hipSetDevice(i), "hipSetDevice");
      return;
    }
  }
  throw std::runtime_error("requested HIP architecture unavailable");
}

size_t output_size(const Fixture &fixture) {
  size_t total = 0;
  for (const auto &buffer : fixture.buffers)
    if (buffer.output)
      total += buffer.initial.size();
  return total;
}

enum class WorkerBackend { hip_pre, native, hip_post };

std::string_view worker_prefix(WorkerBackend backend) {
  switch (backend) {
  case WorkerBackend::hip_pre:
    return "hip-pre";
  case WorkerBackend::native:
    return "native";
  case WorkerBackend::hip_post:
    return "hip-post";
  }
  throw std::logic_error("unknown worker backend");
}

void write_bytes_file(const std::filesystem::path &path, const Bytes &bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output.write(reinterpret_cast<const char *>(bytes.data()),
               std::streamsize(bytes.size()));
}

void write_backend_results(const std::filesystem::path &directory,
                           const std::string &prefix,
                           std::span<const PreparedCase> cases,
                           const std::vector<RunResult> &results) {
  require(cases.size() == results.size(), "worker result count mismatch");
  std::ofstream index(directory / (prefix + ".txt"), std::ios::trunc);
  index.exceptions(std::ios::failbit | std::ios::badbit);
  for (size_t i = 0; i < results.size(); ++i) {
    Bytes joined;
    for (const auto &output : results[i].outputs)
      joined.insert(joined.end(), output.begin(), output.end());
    write_bytes_file(directory / (prefix + "." + cases[i].fixture.name + ".bin"),
                     joined);
    index << "case=" << cases[i].fixture.name << "\n"
          << "sha256=" << results[i].sha256 << "\n"
          << "us_per_launch=" << std::fixed << std::setprecision(6)
          << results[i].microseconds_per_launch << "\n"
          << "output_bytes=" << joined.size() << "\n";
  }
}

std::vector<RunResult> read_backend_results(
    const std::filesystem::path &directory, const std::string &prefix,
    const std::vector<PreparedCase> &cases) {
  std::ifstream index(directory / (prefix + ".txt"));
  require(bool(index), "missing worker result index for " + prefix);
  std::vector<RunResult> results;
  results.reserve(cases.size());
  for (const auto &test : cases) {
    auto field = [&](std::string_view expected) {
      std::string line;
      require(bool(std::getline(index, line)),
              "truncated worker result index for " + prefix);
      require(line.rfind(std::string(expected), 0) == 0,
              "malformed worker result index for " + prefix);
      return line.substr(expected.size());
    };
    require(field("case=") == test.fixture.name,
            "worker result order mismatch for " + prefix);
    const std::string sha = field("sha256=");
    const std::string timing_text = field("us_per_launch=");
    const std::string bytes_text = field("output_bytes=");
    size_t end = 0;
    const double timing = std::stod(timing_text, &end);
    require(end == timing_text.size(), "invalid worker timing for " + prefix);
    end = 0;
    const size_t byte_count = std::stoull(bytes_text, &end);
    require(end == bytes_text.size(), "invalid worker byte count for " + prefix);
    const auto raw = read_binary(
        directory / (prefix + "." + test.fixture.name + ".bin"));
    require(raw.size() == byte_count && byte_count == output_size(test.fixture),
            "worker output byte count mismatch for " + prefix);
    RunResult result;
    size_t offset = 0;
    for (const auto &buffer : test.fixture.buffers) {
      if (!buffer.output)
        continue;
      Bytes output(buffer.initial.size());
      std::memcpy(output.data(), raw.data() + offset, output.size());
      offset += output.size();
      result.outputs.push_back(std::move(output));
    }
    require(offset == raw.size(), "worker output split mismatch for " + prefix);
    result.sha256 = sha256_hex(output_bytes(result.outputs));
    require(result.sha256 == sha, "worker output digest mismatch for " + prefix);
    result.microseconds_per_launch = timing;
    results.push_back(std::move(result));
  }
  std::string extra;
  require(!(index >> extra), "trailing worker result data for " + prefix);
  return results;
}

void execute_worker(WorkerBackend backend, std::string_view arch,
                    const PreparedSuite &suite,
                    const std::filesystem::path &directory,
                    unsigned iterations) {
  const std::string prefix(worker_prefix(backend));
  std::vector<RunResult> results;
  if (backend == WorkerBackend::native) {
    uka::amd::Recorder recorder;
    const auto target = arch == "gfx1151" ? 110501u : 120001u;
    const auto node = uka::amd::find_native_node(
        target, "/sys/class/kfd/kfd/topology/nodes");
    uka::amd::NativeDevice device(node, recorder);
    uka::amd::NativeQueue queue(device, 8);
    for (const auto &test : suite.cases) {
      std::cerr << prefix << " begin case=" << test.fixture.name << "\n"
                << std::flush;
      results.push_back(run_native_case(test, device, queue, iterations));
      write_backend_results(
          directory, prefix,
          std::span<const PreparedCase>(suite.cases.data(), results.size()),
          results);
      std::cerr << prefix << " end case=" << test.fixture.name << "\n"
                << std::flush;
    }
    return;
  }

  select_device(arch);
  for (const auto &test : suite.cases) {
    std::cerr << prefix << " begin case=" << test.fixture.name << "\n"
              << std::flush;
    results.push_back(run_hip_case(test, iterations));
    write_backend_results(
        directory, prefix,
        std::span<const PreparedCase>(suite.cases.data(), results.size()),
        results);
    std::cerr << prefix << " end case=" << test.fixture.name << "\n"
              << std::flush;
  }
}

void fork_worker(WorkerBackend backend, std::string_view arch,
                 const PreparedSuite &suite,
                 const std::filesystem::path &directory, unsigned iterations) {
  const pid_t pid = fork();
  if (pid < 0)
    throw std::system_error(errno, std::generic_category(), "fork worker");
  if (pid == 0) {
    try {
      execute_worker(backend, arch, suite, directory, iterations);
    } catch (const std::exception &error) {
      std::cerr << worker_prefix(backend) << " worker error: " << error.what()
                << "\n"
                << std::flush;
      _exit(1);
    } catch (...) {
      std::cerr << worker_prefix(backend) << " worker error: unknown\n"
                << std::flush;
      _exit(1);
    }
    _exit(0);
  }

  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno == EINTR)
      continue;
    throw std::system_error(errno, std::generic_category(), "wait worker");
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
    return;
  std::string detail = "status " + std::to_string(status);
  if (WIFEXITED(status))
    detail = "exit " + std::to_string(WEXITSTATUS(status));
  else if (WIFSIGNALED(status))
    detail = "signal " + std::to_string(WTERMSIG(status));
  throw std::runtime_error(std::string(worker_prefix(backend)) +
                           " worker failed: " + detail);
}

struct WorkerOutcome {
  std::vector<RunResult> results;
  std::string error;
  bool passed() const { return error.empty(); }
};

WorkerOutcome run_backend_isolated(WorkerBackend backend, std::string_view arch,
                                   const PreparedSuite &suite,
                                   const std::filesystem::path &directory,
                                   unsigned iterations) {
  const std::string prefix(worker_prefix(backend));
  try {
    fork_worker(backend, arch, suite, directory, iterations);
    return {read_backend_results(directory, prefix, suite.cases), {}};
  } catch (const std::exception &error) {
    return {{}, error.what()};
  }
}

int self_test(const std::optional<std::filesystem::path> &manifest_path) {
  const auto first = make_fixtures();
  const auto second = make_fixtures();
  require(first.size() == 5, "expected five P4c parity fixtures");
  require(first.size() == second.size(), "fixture regeneration count mismatch");
  for (size_t i = 0; i < first.size(); ++i) {
    const auto &a = first[i], &b = second[i];
    require(a.buffers.size() == b.buffers.size(),
            a.name + ": fixture regeneration buffer count mismatch");
    for (size_t j = 0; j < a.buffers.size(); ++j)
      require(a.buffers[j].initial == b.buffers[j].initial,
              a.name + ": fixture input generation is not deterministic");
    require(!a.build_args(fake_addresses(a.buffers.size())).empty(),
            a.name + ": argument builder returned no arguments");
    require(output_size(a) != 0, a.name + ": no output bytes selected");
    uint32_t workgroup = 1;
    for (uint32_t threads : a.threads)
      workgroup *= threads;
    require(workgroup <= 1024, a.name + ": workgroup exceeds 1024 threads");
  }

  size_t audited = 0;
  if (manifest_path) {
    const auto manifest = read_manifest(*manifest_path);
    for (const std::string_view target : {std::string_view("gfx1201"),
                                          std::string_view("gfx1151")}) {
      auto suite = prepare_suite(manifest, target);
      require(suite.cases.size() == first.size(),
              "prepared case count mismatch for " + std::string(target));
      for (const auto &test : suite.cases) {
        const auto args = test.fixture.build_args(
            fake_addresses(test.fixture.buffers.size()));
        const auto packed = pack_arguments(*test.metadata, test.image, args);
        uka::amd::validate_dispatch_bytes(test.image, packed.size(),
                                          test.fixture.groups,
                                          test.fixture.threads);
        ++audited;
      }
    }
  }
  std::cout << "P4C_SELFTEST cases=" << first.size() << " audited_launches="
            << audited << " result=pass\n";
  return 0;
}

int run_gpu(std::string_view arch, const std::filesystem::path &manifest_path,
            const std::filesystem::path &report_path, unsigned iterations) {
  require(iterations > 0, "iterations must be positive");
  const auto manifest = read_manifest(manifest_path);
  auto suite = prepare_suite(manifest, arch);
  std::filesystem::path worker_dir = report_path;
  worker_dir += ".workers";
  std::filesystem::create_directories(worker_dir);

  std::ostringstream report;
  report << "UKA_P4_KERNEL_PARITY_V2\n"
         << "arch=" << arch << "\n"
         << "iterations=" << iterations << "\n"
         << "cases=" << suite.cases.size() << "\n";

  const auto pre = run_backend_isolated(WorkerBackend::hip_pre, arch, suite,
                                        worker_dir, iterations);
  WorkerOutcome native{{}, "not run"};
  WorkerOutcome post{{}, "not run"};
  if (pre.passed()) {
    native = run_backend_isolated(WorkerBackend::native, arch, suite,
                                  worker_dir, iterations);
    post = run_backend_isolated(WorkerBackend::hip_post, arch, suite,
                                worker_dir, iterations);
  }

  report << "pre_hip_worker=" << (pre.passed() ? "pass" : "FAIL") << "\n"
         << "native_worker=" << (native.passed() ? "pass" : "FAIL") << "\n"
         << "post_hip_worker=" << (post.passed() ? "pass" : "FAIL") << "\n";
  if (!pre.passed())
    report << "pre_hip_error=" << pre.error << "\n";
  if (!native.passed())
    report << "native_error=" << native.error << "\n";
  if (!post.passed())
    report << "post_hip_error=" << post.error << "\n";

  const auto write_report = [&] {
    std::ofstream output(report_path);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << report.str();
  };

  if (!pre.passed() || !native.passed() || !post.passed()) {
    report << "passed_cases=0\nresult=FAIL\n";
    write_report();
    return 1;
  }

  size_t passed = 0;
  for (size_t i = 0; i < suite.cases.size(); ++i) {
    const auto &test = suite.cases[i];
    const auto &hip = pre.results[i];
    const auto &native_result = native.results[i];
    const auto &hip_post = post.results[i];
    const bool hip_native_same =
        hip.outputs == native_result.outputs &&
        hip.sha256 == native_result.sha256;
    const bool post_control_same = hip.outputs == hip_post.outputs &&
                                   hip.sha256 == hip_post.sha256;
    const bool same = hip_native_same && post_control_same;
    passed += same;
    report << "case=" << test.fixture.name << "\n"
           << "kernel=" << test.metadata->name << "\n"
           << "output_bytes=" << output_size(test.fixture) << "\n"
           << "hip_sha256=" << hip.sha256 << "\n"
           << "native_sha256=" << native_result.sha256 << "\n"
           << "hip_post_sha256=" << hip_post.sha256 << "\n"
           << "hip_us_per_launch=" << std::fixed << std::setprecision(3)
           << hip.microseconds_per_launch << "\n"
           << "native_us_per_launch=" << std::fixed << std::setprecision(3)
           << native_result.microseconds_per_launch << "\n"
           << "hip_post_us_per_launch=" << std::fixed << std::setprecision(3)
           << hip_post.microseconds_per_launch << "\n"
           << "parity=" << (hip_native_same ? "pass" : "FAIL") << "\n"
           << "post_hip_control=" << (post_control_same ? "pass" : "FAIL")
           << "\n";
    std::cout << arch << " " << test.fixture.name << " hip=" << hip.sha256
              << " native=" << native_result.sha256
              << " post=" << hip_post.sha256 << " parity="
              << (hip_native_same ? "pass" : "FAIL") << " post_control="
              << (post_control_same ? "pass" : "FAIL") << "\n";
  }
  report << "passed_cases=" << passed << "\n"
         << "result=" << (passed == suite.cases.size() ? "pass" : "FAIL") << "\n";
  write_report();
  return passed == suite.cases.size() ? 0 : 1;
}

void usage(const char *program) {
  std::cerr << "usage:\n"
            << "  " << program << " --self-test [MANIFEST]\n"
            << "  " << program << " ARCH MANIFEST REPORT [ITERATIONS]\n";
}

} // namespace

int main(int argc, char **argv) try {
  if (argc >= 2 && std::string_view(argv[1]) == "--self-test") {
    std::optional<std::filesystem::path> manifest;
    if (argc == 3)
      manifest = argv[2];
    else if (argc != 2) {
      usage(argv[0]);
      return 2;
    }
    return self_test(manifest);
  }
  if (argc < 4 || argc > 5) {
    usage(argv[0]);
    return 2;
  }
  const unsigned iterations = argc == 5 ? unsigned(std::stoul(argv[4])) : 8;
  return run_gpu(argv[1], argv[2], argv[3], iterations);
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
