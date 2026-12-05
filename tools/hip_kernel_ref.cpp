#include "kernel_parity_fixture.hpp"
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <iostream>
#include <string>

namespace {
void check(hipError_t result, const char *operation) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(result));
}

struct Buffer {
  void *ptr{};
  Buffer() { check(hipMalloc(&ptr, sizeof(parity::Data)), "hipMalloc"); }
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
} // namespace

int main(int argc, char **argv) try {
  if (argc != 4) {
    std::cerr << "Usage: uka-hip-kernel-ref ARCH HSACO NATIVE_OUTPUT\n";
    return 2;
  }
  auto image = parity::read(argv[2]);
  auto native = parity::read(argv[3]);
  if (image.empty() || native.size() != sizeof(parity::Data))
    throw std::runtime_error("invalid HSACO or native output length");
  select_device(argv[1]);
  Module module(image.data());
  hipFunction_t function{};
  check(hipModuleGetFunction(&function, module.handle, parity::kernel.data()),
        "hipModuleGetFunction");
  parity::Inputs inputs;
  Buffer a, b, out;
  check(hipMemcpy(a.ptr, inputs.a.data(), sizeof(inputs.a),
                  hipMemcpyHostToDevice),
        "copy input a");
  check(hipMemcpy(b.ptr, inputs.b.data(), sizeof(inputs.b),
                  hipMemcpyHostToDevice),
        "copy input b");
  check(hipMemset(out.ptr, 0xa5, sizeof(parity::Data)), "initialize output");
  std::array<void *, 3> args{a.ptr, b.ptr, out.ptr};
  size_t size = sizeof(args);
  void *config[]{HIP_LAUNCH_PARAM_BUFFER_POINTER, args.data(),
                 HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  check(hipModuleLaunchKernel(function, parity::groups, 1, 1, parity::threads,
                              1, 1, 0, nullptr, nullptr, config),
        "hipModuleLaunchKernel");
  check(hipDeviceSynchronize(), "hipDeviceSynchronize");
  parity::Data output{};
  check(
      hipMemcpy(output.data(), out.ptr, sizeof(output), hipMemcpyDeviceToHost),
      "copy HIP output");
  if (std::memcmp(native.data(), output.data(), sizeof(output)) != 0)
    throw std::runtime_error("native and HIP outputs differ");
  for (size_t i = 0; i < output.size(); ++i)
    if (output[i] != inputs.a[i] + inputs.b[i])
      throw std::runtime_error(
          "HIP and native output differ from CPU vector sum");
  std::cout << argv[1] << " bitwise parity passed (" << sizeof(output)
            << " bytes)\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
