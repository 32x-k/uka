#include "p3_sdma_bench_common.hpp"
#include "p3_sdma_transform.hip"
#include <optional>

namespace {
void check(hipError_t status, const char *operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(status));
}
#define HIP_CHECK(call) check((call), #call)

int find_device(std::string_view arch) {
  p3work::architecture(arch);
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  int result = -1;
  for (int id = 0; id < count; ++id) {
    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, id));
    const std::string_view name(props.gcnArchName);
    if (name.substr(0, name.find(':')) != arch)
      continue;
    if (result != -1)
      throw std::runtime_error("ambiguous HIP device architecture");
    result = id;
  }
  if (result == -1)
    throw std::runtime_error("requested HIP device unavailable");
  return result;
}

struct PinnedBuffer {
  uint32_t *cpu = nullptr;
  void allocate() {
    HIP_CHECK(hipHostMalloc(&cpu, p3work::bytes,
                            hipHostMallocPortable | hipHostMallocMapped |
                                hipHostMallocCoherent));
  }
  uint32_t *device_address() const {
    void *address = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&address, cpu, 0));
    return static_cast<uint32_t *>(address);
  }
  std::span<uint32_t> words() const { return {cpu, p3work::words}; }
  ~PinnedBuffer() {
    if (cpu)
      (void)hipHostFree(cpu);
  }
};

struct Device {
  int id;
  hipStream_t compute = nullptr, copy = nullptr;
  hipEvent_t produced = nullptr, transferred = nullptr;
  uint32_t *buffer = nullptr, *local_copy = nullptr;

  explicit Device(int ordinal) : id(ordinal) {}
  void select() const { HIP_CHECK(hipSetDevice(id)); }
  void initialize(bool local) {
    select();
    HIP_CHECK(hipStreamCreateWithFlags(&compute, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&copy, hipStreamNonBlocking));
    HIP_CHECK(hipEventCreateWithFlags(&produced, hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(
        &transferred, hipEventDisableTiming | hipEventReleaseToSystem));
    HIP_CHECK(hipMalloc(&buffer, p3work::bytes));
    if (local)
      HIP_CHECK(hipMalloc(&local_copy, p3work::bytes));
  }
  ~Device() {
    (void)hipSetDevice(id);
    if (compute)
      (void)hipStreamSynchronize(compute);
    if (copy)
      (void)hipStreamSynchronize(copy);
    if (produced)
      (void)hipEventDestroy(produced);
    if (transferred)
      (void)hipEventDestroy(transferred);
    if (compute)
      (void)hipStreamDestroy(compute);
    if (copy)
      (void)hipStreamDestroy(copy);
    if (buffer)
      (void)hipFree(buffer);
    if (local_copy)
      (void)hipFree(local_copy);
  }
};

void launch(const Device &device, const uint32_t *input, uint32_t *output) {
  hipLaunchKernelGGL(p3_sdma_transform, dim3(p3work::groups),
                     dim3(p3work::threads), 0, device.compute, input, output);
  HIP_CHECK(hipGetLastError());
}

void benchmark(std::string_view source_arch, std::string_view destination_arch,
               unsigned count) {
  const bool cross = source_arch != destination_arch;
  PinnedBuffer input, output, stage;
  Device source(find_device(source_arch));
  std::optional<Device> peer;
  source.initialize(!cross);
  input.allocate();
  const auto *device_input = input.device_address();
  if (cross) {
    stage.allocate();
    peer.emplace(find_device(destination_arch));
    peer->initialize(false);
  }
  auto &destination = cross ? *peer : source;
  output.allocate();
  auto *device_output = output.device_address();
  auto *copied = cross ? destination.buffer : source.local_copy;

  std::cout << "path=" << (cross ? "pinned-host" : "local") << '\n';
  p3work::measure("compute", count, input.words(), output.words(), false, [&] {
    if (cross)
      source.select();
    launch(source, device_input, source.buffer);
    HIP_CHECK(hipEventRecord(source.produced, source.compute));
    HIP_CHECK(hipStreamWaitEvent(source.copy, source.produced, 0));
    if (cross) {
      HIP_CHECK(hipMemcpyAsync(stage.cpu, source.buffer, p3work::bytes,
                               hipMemcpyDeviceToHost, source.copy));
      HIP_CHECK(hipEventRecord(source.transferred, source.copy));
      destination.select();
      HIP_CHECK(hipStreamWaitEvent(destination.copy, source.transferred, 0));
      HIP_CHECK(hipMemcpyAsync(copied, stage.cpu, p3work::bytes,
                               hipMemcpyHostToDevice, destination.copy));
    } else {
      HIP_CHECK(hipMemcpyAsync(copied, source.buffer, p3work::bytes,
                               hipMemcpyDeviceToDevice, source.copy));
    }
    HIP_CHECK(hipEventRecord(destination.transferred, destination.copy));
    HIP_CHECK(
        hipStreamWaitEvent(destination.compute, destination.transferred, 0));
    launch(destination, copied, device_output);
    HIP_CHECK(hipStreamSynchronize(destination.compute));
  });
  if (!cross) {
    p3work::measure("host", count, input.words(), output.words(), true, [&] {
      launch(source, device_input, source.buffer);
      HIP_CHECK(hipEventRecord(source.produced, source.compute));
      HIP_CHECK(hipStreamWaitEvent(source.copy, source.produced, 0));
      HIP_CHECK(hipMemcpyAsync(output.cpu, source.buffer, p3work::bytes,
                               hipMemcpyDeviceToHost, source.copy));
      HIP_CHECK(hipStreamSynchronize(source.copy));
    });
  }
  std::cout << "result=pass\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3 && argc != 4)
      throw std::invalid_argument(
          "usage: uka-hip-p3-ref-bench SRC_ARCH DST_ARCH [ITERATIONS]");
    benchmark(argv[1], argv[2], argc == 4 ? p3work::iterations(argv[3]) : 256);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
