// R3 prerequisite probe: do the HIP runtime and uka's own KFD compute queue
// share one GPU VM inside one process?
//
// Both runtimes open /dev/kfd, and KFD keys its per-process state on the
// process's mm, so a second open finds the process the first one created and
// both ends up in the same GPU page tables. The claims below are what the
// serving path would rely on if the GPU-originated launch channel is to work on
// the model's own buffers instead of on a private copy:
//
//   I1  a native queue kernel writes a buffer HIP allocated
//   I2  a HIP module kernel writes a buffer the native queue allocated
//   I3  hipStreamWriteValue32 reaches a native GTT address
//   I4  hipStreamWaitValue32 orders a HIP stream behind a native queue store
//   I5  hipMemcpy accepts a native GTT address as a device pointer
//
// Each claim prints one IOP_ line with its result; the tool exits non-zero when
// a claim the launch channel needs (I1, I2) fails. Everything is measured, not
// assumed: a claim that fails is reported with the error code instead of being
// retried.
#include "hsaco.hpp"
#include "native.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using uka::amd::MemoryDomain;
using uka::amd::NativeAllocation;
using uka::amd::NativeDevice;
using uka::amd::NativeQueue;
using uka::amd::Recorder;

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

std::vector<std::byte> read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    fail("cannot open " + path);
  std::vector<char> raw((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  if (raw.empty())
    fail("empty file " + path);
  std::vector<std::byte> bytes(raw.size());
  std::memcpy(bytes.data(), raw.data(), raw.size());
  return bytes;
}

void hip_require(hipError_t result, const char *what) {
  if (result != hipSuccess)
    fail(std::string(what) + ": " + hipGetErrorString(result));
}

std::uint32_t arch_value(std::string_view arch) {
  if (arch == "gfx1201")
    return 120001;
  if (arch == "gfx1151")
    return 110501;
  fail("unsupported arch");
}

int hip_device_for(std::string_view arch) {
  int count = 0;
  hip_require(hipGetDeviceCount(&count), "hipGetDeviceCount");
  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t props{};
    hip_require(hipGetDeviceProperties(&props, i), "hipGetDeviceProperties");
    const std::string_view name(props.gcnArchName);
    if (name.substr(0, name.find(':')) == arch)
      return i;
  }
  fail("requested HIP architecture unavailable");
}

struct HipBuffer {
  void *ptr = nullptr;
  explicit HipBuffer(std::size_t bytes) {
    hip_require(hipMalloc(&ptr, bytes), "hipMalloc");
  }
  ~HipBuffer() { (void)hipFree(ptr); }
  HipBuffer(const HipBuffer &) = delete;
};

struct HipModule {
  hipModule_t handle{};
  explicit HipModule(const std::vector<std::byte> &image) {
    hip_require(hipModuleLoadData(&handle, image.data()), "hipModuleLoadData");
  }
  ~HipModule() { (void)hipModuleUnload(handle); }
  HipModule(const HipModule &) = delete;
  hipFunction_t function(const char *name) const {
    hipFunction_t out{};
    hip_require(hipModuleGetFunction(&out, handle, name), "hipModuleGetFunction");
    return out;
  }
};

struct Results {
  bool native_into_hip = false;
  bool hip_into_native = false;
  bool hip_write_value = false;
  bool hip_wait_value = false;
  bool hip_memcpy_native = false;
  std::uint64_t failures = 0;
  void record(bool ok, const char *claim, const std::string &detail) {
    std::printf("IOP_%s %s=%d %s\n", claim, ok ? "ok" : "fail", int(ok),
                detail.c_str());
    if (!ok)
      ++failures;
  }
};

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string arch = "gfx1201";
  std::string hsaco;
  std::uint64_t timeout_ms = 5000;
  bool kfd_first = false;
  bool queue_matrix = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--arch" && i + 1 < argc) {
      arch = argv[++i];
      continue;
    }
    if (arg == "--hsaco" && i + 1 < argc) {
      hsaco = argv[++i];
      continue;
    }
    if (arg == "--kfd-first") {
      kfd_first = true;
      continue;
    }
    if (arg == "--queue-matrix") {
      queue_matrix = true;
      continue;
    }
    if (arg == "--timeout-ms" && i + 1 < argc) {
      timeout_ms = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    std::fprintf(stderr, "usage: %s --arch gfx1201|gfx1151 --hsaco PATH "
                         "[--timeout-ms N]\n", argv[0]);
    return 2;
  }
  if (hsaco.empty()) {
    std::fprintf(stderr, "--hsaco is required\n");
    return 2;
  }

  Results results;
  try {
    const std::uint32_t arch_number = arch_value(arch);
    const auto node = uka::amd::find_native_node(arch_number);
    const auto bytes = read_file(hsaco);
    if (kfd_first) {
      // Ordering experiment: take the GPU VM with the native runtime before
      // HIP initialises, to tell a shared-VM problem from an ordering one.
      Recorder early_history;
      NativeDevice early_device(node, early_history);
      std::printf("IOP_VM_EARLY shared=%d\n", int(early_device.vm_shared()));
      NativeQueue early_queue(early_device, 1, 32768, 4);
      std::printf("IOP_QUEUE_EARLY created=1\n");
    }
    const int ordinal = hip_device_for(arch);
    hip_require(hipSetDevice(ordinal), "hipSetDevice");
    hipDeviceProp_t props{};
    hip_require(hipGetDeviceProperties(&props, ordinal), "hipGetDeviceProperties");
    int wait_value_supported = 0;
    hip_require(hipDeviceGetAttribute(&wait_value_supported,
                                      hipDeviceAttributeCanUseStreamWaitValue,
                                      ordinal),
                "hipDeviceGetAttribute");
    std::printf("IOP_DEVICE hip=%d arch=%s wait_value=%d\n", ordinal,
                props.gcnArchName, wait_value_supported);

    if (queue_matrix) {
      // Which queue creations the kernel still allows once HIP owns the VM.
      Recorder matrix_history;
      NativeDevice matrix_device(node, matrix_history);
      std::printf("IOP_VM_MATRIX shared=%d\n", int(matrix_device.vm_shared()));
      for (const auto &[label, dwords, slots] :
           std::array<std::tuple<const char *, std::uint32_t, std::uint32_t>,
                      4>{{{"ring32k_slots4", 32768, 4},
                          {"ring64k_slots8", 65536, 8},
                          {"ring4k_slots1", 4096, 1},
                          {"ring32k_slots4_again", 32768, 4}}}) {
        try {
          NativeQueue probe(matrix_device, 1, dwords, slots);
          std::printf("IOP_QUEUE_MATRIX %s ok\n", label);
        } catch (const std::exception &error) {
          std::printf("IOP_QUEUE_MATRIX %s fail=%s\n", label, error.what());
        }
      }
      return 0;
    }

    {
      // Diagnostic: which render node files this process holds, and how they
      // relate to the device this probe drives.
      struct stat target {};
      std::ifstream props(node / "properties");
      std::string key;
      unsigned long long value = 0, minor = 0;
      while (props >> key >> value)
        if (key == "drm_render_minor")
          minor = value;
      const std::string node_path =
          "/dev/dri/renderD" + std::to_string(minor);
      ::stat(node_path.c_str(), &target);
      std::printf("IOP_FDS render_node=%s rdev=%llu\n", node_path.c_str(),
                  (unsigned long long)target.st_rdev);
      std::error_code ec;
      for (std::filesystem::directory_iterator it("/proc/self/fd", ec), end;
           !ec && it != end; it.increment(ec)) {
        struct stat status {};
        if (::fstat(std::atoi(it->path().filename().c_str()), &status) != 0)
          continue;
        if (!S_ISCHR(status.st_mode))
          continue;
        char link[256] = {};
        const auto path = it->path().string();
        const auto length = ::readlink(path.c_str(), link, sizeof(link) - 1);
        std::printf("IOP_FD %s rdev=%llu match=%d -> %.*s\n",
                    it->path().filename().c_str(),
                    (unsigned long long)status.st_rdev,
                    int(status.st_rdev == target.st_rdev), int(length),
                    link);
      }
    }

    const auto write_a = uka::amd::load_hsaco(bytes, arch, "uka_r2_write_a");
    Recorder history;
    NativeDevice device(node, history);
    std::printf("IOP_VM shared=%d\n", int(device.vm_shared()));
    NativeQueue queue(device, 1, 32768, 4);
    const auto timeout = std::chrono::milliseconds(timeout_ms);
    const std::array<std::uint32_t, 3> one{1, 1, 1};

    // I1: the native queue dispatches a kernel that stores into a HIP
    // allocation. This is the claim the launch channel stands on: the model's
    // weights, activations and job descriptors stay where HIP put them.
    {
      HipBuffer buffer(4096);
      hip_require(hipMemset(buffer.ptr, 0, 4096), "hipMemset");
      const std::array<std::uint64_t, 2> args{
          reinterpret_cast<std::uintptr_t>(buffer.ptr), 0};
      const auto fence = queue.submit(write_a, args, one, one, timeout);
      queue.wait(fence, timeout);
      std::uint32_t seen = 0;
      hip_require(hipMemcpy(&seen, buffer.ptr, sizeof(seen),
                            hipMemcpyDeviceToHost),
                  "hipMemcpy");
      results.native_into_hip = seen == 0xa5a5a5a5u;
      results.record(results.native_into_hip, "NATIVE_INTO_HIP",
                     "value=0x" + [&] {
                       char text[16];
                       std::snprintf(text, sizeof(text), "%08x", seen);
                       return std::string(text);
                     }() + " want=0xa5a5a5a5");
    }

    // I2: the mirror direction, a HIP module kernel storing into a native GTT
    // allocation. The serving path needs it for the completion flags the HIP
    // side writes before a device-authored step may run.
    {
      auto buffer = device.allocate(4096, MemoryDomain::gtt);
      auto *word = reinterpret_cast<volatile std::uint32_t *>(buffer.cpu().data());
      *word = 0;
      HipModule module(bytes);
      const auto function = module.function("uka_r2_write_a");
      std::uint64_t address = buffer.va();
      std::uint64_t launches = 0;
      void *params[2] = {&address, &launches};
      hip_require(hipModuleLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr,
                                        params, nullptr),
                  "hipModuleLaunchKernel");
      hip_require(hipDeviceSynchronize(), "hipDeviceSynchronize");
      results.hip_into_native = *word == 0xa5a5a5a5u;
      results.record(results.hip_into_native, "HIP_INTO_NATIVE",
                     "value=0x" + [&] {
                       char text[16];
                       std::snprintf(text, sizeof(text), "%08x", *word);
                       return std::string(text);
                     }() + " want=0xa5a5a5a5");
    }

    // I3: a HIP stream packet writes a native address. Without it the HIP side
    // cannot hand the queue a "go" epoch without a kernel launch of its own.
    {
      auto buffer = device.allocate(4096, MemoryDomain::gtt);
      auto *word = reinterpret_cast<volatile std::uint32_t *>(buffer.cpu().data());
      *word = 0;
      const hipError_t status = hipStreamWriteValue32(
          nullptr, reinterpret_cast<void *>(buffer.va() + 8), 0x11223344u, 0);
      const hipError_t sync = status == hipSuccess ? hipDeviceSynchronize()
                                                   : hipErrorInvalidValue;
      const bool ok = status == hipSuccess && sync == hipSuccess &&
                      *reinterpret_cast<const volatile std::uint32_t *>(
                          buffer.cpu().data() + 8) == 0x11223344u;
      results.hip_write_value = ok;
      results.record(ok, "HIP_WRITE_VALUE",
                     "status=" + std::to_string(int(status)) + " sync=" +
                         std::to_string(int(sync)) + " value=0x" +
                         [&] {
                           char text[16];
                           std::snprintf(text, sizeof(text), "%08x",
                                         *reinterpret_cast<const volatile std::uint32_t *>(
                                             buffer.cpu().data() + 8));
                           return std::string(text);
                         }());
    }

    // I4: the ordering claim in the other direction. The HIP wait is enqueued
    // first and the native queue writes the flag afterwards, so a passing claim
    // means the wait really blocked on device memory rather than on a value
    // that was already there. The native submission follows immediately, which
    // bounds the wait even if the claim fails.
    {
      auto buffer = device.allocate(4096, MemoryDomain::gtt);
      auto *word = reinterpret_cast<volatile std::uint32_t *>(buffer.cpu().data());
      *word = 0;
      const hipError_t wait_status = hipStreamWaitValue32(
          nullptr, reinterpret_cast<void *>(buffer.va() + 16), 0xa5a5a5a5u,
          hipStreamWaitValueEq, 0xffffffffu);
      const std::array<std::uint64_t, 2> args{buffer.va() + 16, 0};
      const auto fence = queue.submit(write_a, args, one, one, timeout);
      queue.wait(fence, timeout);
      const hipError_t sync =
          wait_status == hipSuccess ? hipDeviceSynchronize() : hipErrorInvalidValue;
      const bool ok = wait_status == hipSuccess && sync == hipSuccess &&
                      *reinterpret_cast<const volatile std::uint32_t *>(
                          buffer.cpu().data() + 16) == 0xa5a5a5a5u;
      results.hip_wait_value = ok;
      results.record(ok, "HIP_WAIT_VALUE",
                     "status=" + std::to_string(int(wait_status)) + " sync=" +
                         std::to_string(int(sync)));
    }

    // I5: hipMemcpy treats a native address as a device pointer. Informative
    // only: the launch channel never copies through the host, but a passing
    // claim means the two runtimes agree on the address space even in the copy
    // engine path.
    {
      auto buffer = device.allocate(4096, MemoryDomain::gtt);
      std::memset(buffer.cpu().data(), 0, 64);
      const std::array<std::uint32_t, 4> pattern{1, 2, 3, 4};
      const hipError_t status = hipMemcpy(
          reinterpret_cast<void *>(buffer.va() + 32), pattern.data(),
          sizeof(pattern), hipMemcpyHostToDevice);
      hipError_t sync = status;
      if (status == hipSuccess)
        sync = hipDeviceSynchronize();
      const bool ok =
          status == hipSuccess && sync == hipSuccess &&
          std::memcmp(buffer.cpu().data() + 32, pattern.data(),
                      sizeof(pattern)) == 0;
      results.hip_memcpy_native = ok;
      results.record(ok, "HIP_MEMCPY_NATIVE",
                     "status=" + std::to_string(int(status)) + " sync=" +
                         std::to_string(int(sync)));
    }

    const auto stats = queue.stats();
    std::printf("IOP_QUEUE submitted=%llu host_waits=%llu ring_dwords=%u\n",
                (unsigned long long)stats.submitted,
                (unsigned long long)stats.host_waits, stats.ring_dwords);
    std::printf("IOP_VERDICT shared_vm=%d failures=%llu\n",
                int(results.native_into_hip && results.hip_into_native),
                (unsigned long long)results.failures);
  } catch (const std::exception &error) {
    std::printf("IOP_VERDICT error message=%s\n", error.what());
    return 1;
  }
  return results.native_into_hip && results.hip_into_native ? 0 : 1;
}
