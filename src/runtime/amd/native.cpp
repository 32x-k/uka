#include "native.hpp"
#include "native_experiments.hpp"
#include "hcq_template.hpp"
#include "abi/kfd.hpp"
#include "abi/pm4.hpp"
#include "abi/sdma.hpp"
#include "ref/ring.hpp"
#include "submission.hpp"
#include "sdma_submission.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <optional>
#include <vector>

namespace uka::amd {
namespace {
// The shim owns the counter dump; the queue only keeps the exposed-stall
// probe when the same switch is on. Reading the environment once keeps the
// default path free of any extra branch in the doorbell.
bool perf_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("UKA_NATIVE_PERF");
    return env && env[0] != '0';
  }();
  return enabled;
}

// GPU-timestamp probe. Off by default: it adds two command-processor packets to
// every publication and calibrates the counter once per queue, which is fine
// for a measurement run and wrong for serving. The host-observed stall probe
// above cannot see the fence write or the host turnaround, so this is the only
// way to put the idle gap on the GPU timeline.
bool gpu_ts_enabled() {
  const char *env = std::getenv("UKA_NATIVE_GPU_TS");
  return env && env[0] != '0';
}

// Retaining every executing interval is what turns the per-queue stamps into a
// GPU-wide overlay (compute and SDMA queues of one device merged). It is only
// useful with UKA_NATIVE_GPU_TS and it makes the stamp table big enough that a
// window is not lost to the wrap.
bool intervals_enabled() {
  // Read per call, not cached: a queue decides at construction whether it
  // retains intervals, and a probe that measures both modes in one process
  // flips the switch between two queues.
  const char *env = std::getenv("UKA_NATIVE_GPU_TS_INTERVALS");
  return gpu_ts_enabled() && env && env[0] != '0';
}

// Per-dispatch GPU-clock probe. Off by default: it inserts a RELEASE_MEM start
// and end stamp around every dispatch, which is a full cache-flushing barrier
// and therefore changes the very boundary it is meant to measure. It is a
// diagnostic for the kernel table, never a serving mode, and it implies the
// publication clock (UKA_NATIVE_GPU_TS) because it borrows its calibration.
bool kernel_ts_enabled() {
  const char *env = std::getenv("UKA_NATIVE_GPU_KERNELS");
  return gpu_ts_enabled() && env && env[0] != '0';
}

// Stamp table size. The default is the ring's publication capacity plus a
// margin, which is enough for the per-queue counters and wraps on purpose so a
// probe can exercise the wrap. An overlay window must not wrap, so the
// interval mode raises the default and UKA_NATIVE_GPU_TS_ENTRIES overrides both.
constexpr size_t kOverlayStampEntries = 1u << 20;
constexpr size_t kMaxStampEntries = 1u << 22;

void check(bool ok, const char *op) {
  if (!ok)
    throw std::system_error(errno, std::generic_category(), op);
}
struct File {
  int fd = -1;
  File() = default;
  explicit File(const std::string &path)
      : fd(open(path.c_str(), O_RDWR | O_CLOEXEC)) {
    check(fd >= 0, path.c_str());
  }
  // Take over a descriptor. Duplicating one this process already has keeps the
  // kernel-side file object shared, which is what lets a second runtime join a
  // GPU VM instead of trying to acquire a fresh one.
  void adopt(int existing) { fd = existing; }
  ~File() {
    if (fd >= 0)
      close(fd);
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
};
template <class T>
void call(int fd, unsigned long op, T &args, const char *name) {
  check(ioctl(fd, op, &args) == 0, name);
}
struct NodeInfo {
  std::map<std::string, uint64_t> props;
  uint32_t gpu, arch;
  uint64_t cwsr, stack, debug;
};
NodeInfo read_node(const std::filesystem::path &node) {
  NodeInfo result{};
  std::ifstream input(node / "properties");
  std::string key;
  uint64_t value;
  while (input >> key >> value)
    result.props[key] = value;
  result.arch = abi::pm4(result.props.at("gfx_target_version")).gfx;
  if (!(std::ifstream(node / "gpu_id") >> result.gpu) || !result.gpu)
    throw std::runtime_error("invalid GPU ID");
  result.cwsr = result.props.at("cwsr_size");
  result.stack = result.props.at("ctl_stack_size");
  result.debug =
      result.props.at("simd_count") * result.props.at("max_waves_per_simd") * 32;
  if (!result.stack || result.stack >= result.cwsr ||
      result.cwsr > UINT32_MAX || result.props.at("num_xcc") != 1 ||
      sysconf(_SC_PAGESIZE) != 4096)
    throw std::runtime_error("unsupported context layout");
  return result;
}
// Render node files this process already has open for the same device.
//
// KFD binds a process's GPU VM to the render node file that acquired it, so
// every runtime in one process that wants to share that VM has to reach the
// same file object: duplicating a descriptor this process already owns does
// that, while opening the node again would create a second VM and be refused.
std::vector<int> same_device_render_fds(const std::string &path) {
  std::vector<int> fds;
  struct stat target {};
  if (::stat(path.c_str(), &target) != 0 || !S_ISCHR(target.st_mode))
    return fds;
  std::error_code ec;
  for (std::filesystem::directory_iterator it("/proc/self/fd", ec), end;
       !ec && it != end; it.increment(ec)) {
    const std::string name = it->path().filename().string();
    char *stop = nullptr;
    const long fd = std::strtol(name.c_str(), &stop, 10);
    if (!stop || *stop || fd < 0 || fd > INT_MAX)
      continue;
    struct stat status {};
    if (::fstat(int(fd), &status) != 0 || !S_ISCHR(status.st_mode) ||
        status.st_rdev != target.st_rdev)
      continue;
    const int adopted = ::dup(int(fd));
    if (adopted >= 0)
      fds.push_back(adopted);
  }
  return fds;
}
// Join the GPU VM this process already owns for the device, and fall back to a
// private VM when no other runtime has one. Both outcomes are normal: a
// standalone tool owns its VM, a runtime embedded in a HIP process joins the
// one HIP acquired.
bool acquire_render_node(File &drm, int kfd_fd, uint32_t gpu,
                         const std::string &path) {
  std::vector<int> candidates = same_device_render_fds(path);
  candidates.push_back(-1);
  int refused = -1;
  for (const int candidate : candidates) {
    const bool own = candidate < 0;
    const int fd = own ? ::open(path.c_str(), O_RDWR | O_CLOEXEC) : candidate;
    if (fd < 0)
      continue;
    kfd_ioctl_acquire_vm_args vm{uint32_t(fd), gpu};
    if (::ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &vm) == 0) {
      for (const int other : candidates)
        if (other >= 0 && other != fd)
          ::close(other);
      drm.adopt(fd);
      return !own;
    }
    const int error = errno;
    if (error == EBUSY) {
      if (refused >= 0)
        ::close(refused);
      refused = fd;
      continue;
    }
    ::close(fd);
  }
  for (const int other : candidates)
    if (other >= 0 && other != refused)
      ::close(other);
  if (refused < 0)
    throw std::system_error(ENODEV, std::generic_category(), "acquire VM");
  // Every file this process has for the device is a different VM from ours and
  // the kernel will not hand one over. Keep the descriptor so allocations still
  // reach the right device, and let the caller see the address space is shared.
  drm.adopt(refused);
  return true;
}
size_t page_size(size_t bytes) {
  if (!bytes || bytes > SIZE_MAX - 4095)
    throw std::invalid_argument("invalid allocation size");
  return (bytes + 4095) & ~size_t(4095);
}
void validate_dimensions(const KernelImage &kernel, abi::Dimensions groups,
                         abi::Dimensions threads);
} // namespace

struct detail::DeviceImpl {
  NodeInfo info;
  std::shared_ptr<File> process;
  File &kfd;
  File drm;
  Recorder &recorder;
  uint32_t kfd_major = 0, kfd_minor = 0;
  std::atomic<uint64_t> live_allocations{0}, live_bytes{0},
      total_allocations{0};

  DeviceImpl(const std::filesystem::path &node, Recorder &history,
             const std::shared_ptr<DeviceImpl> &other = {})
      : info(read_node(node)),
        process(other ? other->process : std::make_shared<File>("/dev/kfd")),
        kfd(*process),
        recorder(history) {
    if (other && other->info.gpu == info.gpu)
      throw std::invalid_argument("duplicate KFD GPU in native context");
    kfd_ioctl_get_version_args version{};
    call(kfd.fd, AMDKFD_IOC_GET_VERSION, version, "KFD version");
    kfd_major = version.major_version;
    kfd_minor = version.minor_version;
    // KFD keys its process state on the process's mm, so a second runtime in
    // the same process finds the first one's kfd_process and its per-GPU page
    // tables. What it does not share automatically is the render node file the
    // VM was acquired with, so this joins that file when one is open and only
    // creates a VM when nothing else in the process has one.
    vm_shared = acquire_render_node(
        drm, kfd.fd, info.gpu,
        "/dev/dri/renderD" + std::to_string(info.props.at("drm_render_minor")));
    // The VM owner enabled the runtime (MES/HWS) when it acquired the VM, and a
    // second request is rejected because there is nothing left to enable.
    if (!other && !vm_shared) {
      kfd_ioctl_runtime_enable_args enable{};
      if (ioctl(kfd.fd, AMDKFD_IOC_RUNTIME_ENABLE, &enable) != 0 &&
          errno != EBUSY && errno != EEXIST)
        check(false, "runtime enable");
    }
  }
  // True when this process already had a GPU VM for this node before this
  // context opened it, so the address space is shared with another runtime.
  bool vm_shared = false;
  void log(Action action, uint64_t va, uint64_t value, uint32_t queue,
           uint64_t completed) {
    recorder.add(info.gpu, info.arch, queue, action, va, value, completed);
  }
};
// Host-visible GPU memory. Standalone contexts use a KFD GTT BO and map it
// through their own render node. A context that adopted a VM another runtime
// acquired cannot: the BO belongs to that runtime's render node file, so the
// CPU mapping is refused, and only registered user pages are both host-visible
// and GPU-addressable. The two domains differ in nothing else the queue needs.
MemoryDomain host_domain(const detail::DeviceImpl &device) {
  return device.vm_shared ? MemoryDomain::userptr : MemoryDomain::gtt;
}

NativeDevice::NativeDevice(const std::filesystem::path &node,
                           Recorder &history)
    : impl(std::make_shared<detail::DeviceImpl>(node, history)) {}
NativeDevice::NativeDevice(const std::filesystem::path &node, Recorder &history,
                           const NativeDevice &other)
    : impl(std::make_shared<detail::DeviceImpl>(node, history, other.impl)) {}
NativeDevice::~NativeDevice() = default;

std::filesystem::path find_native_node(
    uint32_t arch, const std::filesystem::path &topology) {
  abi::pm4(arch);
  std::filesystem::path result;
  for (const auto &entry : std::filesystem::directory_iterator(topology)) {
    uint32_t gpu = 0;
    if (!(std::ifstream(entry.path() / "gpu_id") >> gpu) || !gpu)
      continue;
    std::ifstream properties(entry.path() / "properties");
    std::string key;
    uint64_t value;
    while (properties >> key >> value) {
      if (key != "gfx_target_version" || value != arch)
        continue;
      if (!result.empty())
        throw std::runtime_error("ambiguous KFD node for architecture " +
                                 std::to_string(arch));
      result = entry.path();
    }
  }
  if (result.empty())
    throw std::runtime_error("missing KFD node for architecture " +
                             std::to_string(arch));
  return result;
}

namespace {
class Memory {
  std::shared_ptr<detail::DeviceImpl> device;
  size_t length;
  uint64_t handle = 0;
  uint32_t queue = 0;
  std::shared_ptr<detail::DeviceImpl> peer;
  std::array<uint32_t, 2> gpu_ids;
  uint32_t mapped_count = 0;
  bool allocated = false, cpu_visible = false, accounted = false,
       external_userptr = false;
  void release() {
    if (!va)
      return;
    if (mapped_count) {
      kfd_ioctl_unmap_memory_from_gpu_args args{
          handle, uint64_t(gpu_ids.data()), mapped_count, 0};
      if (ioctl(device->kfd.fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &args) ||
          args.n_success != mapped_count)
        std::terminate();
      for (uint32_t i = 0; i < mapped_count; ++i)
        device->log(Action::unmap, va, gpu_ids[i], queue, 0);
      mapped_count = 0;
    }
    if (allocated) {
      kfd_ioctl_free_memory_of_gpu_args args{handle};
      if (ioctl(device->kfd.fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &args))
        std::terminate();
      device->log(Action::free, va, length, queue, 0);
      allocated = false;
    }
    if (!external_userptr)
      munmap(reinterpret_cast<void *>(va), length);
    if (accounted) {
      device->live_allocations.fetch_sub(1, std::memory_order_relaxed);
      device->live_bytes.fetch_sub(length, std::memory_order_relaxed);
      accounted = false;
    }
    va = 0;
  }

public:
  uint64_t va = 0;
  Memory(std::shared_ptr<detail::DeviceImpl> owner, size_t bytes,
         MemoryDomain domain, bool executable, uint32_t queue_id,
         std::shared_ptr<detail::DeviceImpl> other = {},
         void *external = nullptr)
      : device(std::move(owner)), length(bytes), queue(queue_id),
        peer(std::move(other)),
        gpu_ids{device->info.gpu, peer ? peer->info.gpu : 0},
        external_userptr(external != nullptr) {
    if (peer && (device == peer || device->process != peer->process ||
                 domain != MemoryDomain::gtt))
      throw std::invalid_argument("shared GTT requires distinct GPUs in one KFD context");
    if (external_userptr && domain != MemoryDomain::userptr)
      throw std::invalid_argument("external memory requires the userptr domain");
    void *reservation = external;
    if (!external_userptr) {
      reservation =
          mmap(nullptr, length,
               domain == MemoryDomain::userptr ? PROT_READ | PROT_WRITE
                                               : PROT_NONE,
               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      check(reservation != MAP_FAILED, "reserve GPUVA");
    }
    va = uint64_t(reservation);
    try {
      kfd_ioctl_alloc_memory_of_gpu_args args{};
      args.va_addr = va;
      args.size = length;
      args.gpu_id = device->info.gpu;
      args.flags = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                   KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
      if (executable)
        args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
      switch (domain) {
      case MemoryDomain::visible_vram:
        args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        [[fallthrough]];
      case MemoryDomain::vram:
        args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
        break;
      case MemoryDomain::gtt:
        args.flags |=
            KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        break;
      case MemoryDomain::userptr:
        args.flags |=
            KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        args.mmap_offset = va;
        break;
      }
      call(device->kfd.fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, args, "alloc");
      allocated = true;
      handle = args.handle;
      device->log(Action::allocate, va, length, queue, 0);
      if (domain == MemoryDomain::gtt ||
          domain == MemoryDomain::visible_vram) {
        check(mmap(reservation, length, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_FIXED, device->drm.fd,
                   args.mmap_offset) != MAP_FAILED,
              "map CPU-visible GPU allocation");
        cpu_visible = true;
      } else if (domain == MemoryDomain::userptr) {
        cpu_visible = true;
      }
      const uint32_t targets = peer ? 2 : 1;
      kfd_ioctl_map_memory_to_gpu_args mapping{
          handle, uint64_t(gpu_ids.data()), targets, 0};
      const int rc = ioctl(device->kfd.fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mapping);
      mapped_count = mapping.n_success;
      check(rc == 0 && mapped_count == targets, "map GPUVA");
      for (uint32_t i = 0; i < mapped_count; ++i)
        device->log(Action::map, va, gpu_ids[i], queue, 0);
      device->live_allocations.fetch_add(1, std::memory_order_relaxed);
      device->live_bytes.fetch_add(length, std::memory_order_relaxed);
      device->total_allocations.fetch_add(1, std::memory_order_relaxed);
      accounted = true;
    } catch (...) {
      release();
      throw;
    }
  }
  ~Memory() { release(); }
  Memory(const Memory &) = delete;
  Memory &operator=(const Memory &) = delete;
  size_t size() const { return length; }
  bool accessible(const std::shared_ptr<detail::DeviceImpl> &target) const {
    return target == device || target == peer;
  }
  void set_queue(uint32_t queue_id) { queue = queue_id; }
  std::span<std::byte> cpu() {
    if (!cpu_visible)
      return {};
    return {reinterpret_cast<std::byte *>(va), length};
  }
};

// Diagnostic-only: the process doorbell page as a KFD BO that the GPU can
// write. KFD exposes this with KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL (the size must
// equal kfd_doorbell_process_slice, 8192 bytes on current kernels) and maps it
// into a GPU VM like any other BO. libhsakmt uses the same path in
// map_doorbell_dgpu().
struct GpuDoorbell {
  std::shared_ptr<detail::DeviceImpl> device;
  uint32_t queue = 0;
  uint64_t va = 0, handle = 0, mmap_offset = 0;
  size_t length = 0;
  void *cpu = nullptr;
  bool allocated = false, mapped = false, cpu_from_bo = false;

  GpuDoorbell(std::shared_ptr<detail::DeviceImpl> owner, uint32_t queue_id,
              uint64_t kfd_doorbell_offset)
      : device(std::move(owner)), queue(queue_id) {
    // KFD rounds up 8 bytes * KFD_MAX_NUM_OF_QUEUES_PER_PROCESS (1024) to a
    // page, and MES uses the same 1024 * 8 slice. Older kernels used 512
    // queues, so fall back to 4096 only when the size check rejects 8192.
    for (const size_t candidate : {size_t(8192), size_t(4096)}) {
      void *reservation = mmap(nullptr, candidate, PROT_NONE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      check(reservation != MAP_FAILED, "reserve doorbell VA");
      kfd_ioctl_alloc_memory_of_gpu_args args{};
      args.va_addr = uint64_t(reservation);
      args.size = candidate;
      args.gpu_id = device->info.gpu;
      args.flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL |
                   KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                   KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
      if (ioctl(device->kfd.fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args)) {
        const int error = errno;
        munmap(reservation, candidate);
        if (error == EINVAL)
          continue;
        throw std::system_error(error, std::generic_category(),
                                "allocate GPU-visible doorbell");
      }
      va = uint64_t(reservation);
      handle = args.handle;
      mmap_offset = args.mmap_offset;
      length = candidate;
      allocated = true;
      break;
    }
    if (!allocated)
      throw std::runtime_error(
          "doorbell slice size rejected (tried 8192 and 4096)");
    try {
      const std::array<uint32_t, 1> gpus{device->info.gpu};
      kfd_ioctl_map_memory_to_gpu_args mapping{handle,
                                               uint64_t(gpus.data()), 1, 0};
      if (ioctl(device->kfd.fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mapping) ||
          mapping.n_success != 1)
        throw std::system_error(errno, std::generic_category(),
                                "map GPU-visible doorbell");
      mapped = true;
      device->log(Action::map, va, device->info.gpu, queue, 0);
      // The BO is GPU-only. create_sg_table() fills sg_dma_address but not a
      // struct page, so mapping its GEM mmap_offset on the render node faults
      // with SIGBUS on first touch. libhsakmt maps the same doorbell page
      // through /dev/kfd for host access; do the same here. The BO's
      // mmap_offset is kept for the record, not for a CPU mapping.
      const uint64_t within = kfd_doorbell_offset % length;
      void *by_kfd = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED,
                          device->kfd.fd, kfd_doorbell_offset - within);
      if (by_kfd != MAP_FAILED)
        cpu = by_kfd;
    } catch (...) {
      release();
      throw;
    }
  }
  ~GpuDoorbell() { release(); }
  GpuDoorbell(const GpuDoorbell &) = delete;
  GpuDoorbell &operator=(const GpuDoorbell &) = delete;
  void release() {
    if (cpu) {
      munmap(cpu, length);
      cpu = nullptr;
    }
    if (mapped) {
      const std::array<uint32_t, 1> gpus{device->info.gpu};
      kfd_ioctl_unmap_memory_from_gpu_args args{handle,
                                                uint64_t(gpus.data()), 1, 0};
      if (ioctl(device->kfd.fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &args) ||
          args.n_success != 1)
        std::terminate();
      mapped = false;
    }
    if (allocated) {
      kfd_ioctl_free_memory_of_gpu_args args{handle};
      if (ioctl(device->kfd.fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &args))
        std::terminate();
      allocated = false;
    }
    if (va) {
      munmap(reinterpret_cast<void *>(va), length);
      va = 0;
    }
  }
};

} // namespace

struct detail::AllocationImpl {
public:
  Memory memory;
  AllocationImpl(std::shared_ptr<detail::DeviceImpl> device, size_t bytes,
                 MemoryDomain domain, bool executable,
                 std::shared_ptr<detail::DeviceImpl> peer = {},
                 void *external = nullptr)
      : memory(std::move(device), bytes, domain, executable, 0,
               std::move(peer), external) {}
};

NativeAllocation::NativeAllocation(
    std::shared_ptr<detail::AllocationImpl> value) noexcept
    : impl(std::move(value)) {}
NativeAllocation::NativeAllocation(NativeAllocation &&) noexcept = default;
NativeAllocation &
NativeAllocation::operator=(NativeAllocation &&) noexcept = default;
NativeAllocation::~NativeAllocation() = default;
namespace {
Memory &allocation_memory(
    const std::shared_ptr<detail::AllocationImpl> &impl) {
  if (!impl)
    throw std::logic_error("empty native allocation");
  return impl->memory;
}
} // namespace
uint64_t NativeAllocation::va() const { return allocation_memory(impl).va; }
size_t NativeAllocation::size() const { return allocation_memory(impl).size(); }
std::span<std::byte> NativeAllocation::cpu() {
  return allocation_memory(impl).cpu();
}
std::span<const std::byte> NativeAllocation::cpu() const {
  return allocation_memory(impl).cpu();
}
NativeAllocation NativeDevice::allocate(size_t bytes, MemoryDomain domain,
                                        bool executable) {
  return NativeAllocation(std::make_shared<detail::AllocationImpl>(
      impl, page_size(bytes), domain, executable));
}
NativeAllocation NativeDevice::register_userptr(void *ptr, size_t bytes) {
  const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  if (!ptr || !bytes || reinterpret_cast<uintptr_t>(ptr) % page ||
      bytes % page)
    throw std::invalid_argument("userptr registration requires page alignment");
  return NativeAllocation(std::make_shared<detail::AllocationImpl>(
      impl, bytes, MemoryDomain::userptr, false, nullptr, ptr));
}

NativeAllocation NativeDevice::allocate_shared_gtt(size_t bytes,
                                                    const NativeDevice &other) {
  return NativeAllocation(std::make_shared<detail::AllocationImpl>(
      impl, page_size(bytes), MemoryDomain::gtt, false, other.impl));
}

struct detail::FenceState {
  const uint32_t owner;
  const Producer engine;
  Memory control;
  explicit FenceState(const std::shared_ptr<DeviceImpl> &device,
                      const std::shared_ptr<DeviceImpl> &peer,
                      Producer source = Producer::compute)
      : owner(device->info.gpu), engine(source), control(device, 4096, host_domain(*device), true, 0, peer) {
    std::ranges::fill(control.cpu(), std::byte{0});
  }

  uint64_t address() const { return control.va + 256; }
  volatile uint32_t &word() const {
    return *reinterpret_cast<volatile uint32_t *>(address());
  }
};

NativeFence::NativeFence(std::shared_ptr<detail::FenceState> storage, uint32_t value)
    : state(std::move(storage)), generation(value) {}

bool NativeFence::ready() const {
  if (!state)
    return true;
  if (state->word() < generation)
    return false;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  return true;
}

bool NativeFence::wait(std::chrono::milliseconds timeout) const {
  if (!state)
    return true;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!ready()) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::yield();
  }
  return true;
}

DeviceStats NativeDevice::stats() const {
  return {impl->live_allocations.load(std::memory_order_relaxed),
          impl->live_bytes.load(std::memory_order_relaxed),
          impl->total_allocations.load(std::memory_order_relaxed),
          impl->kfd_major, impl->kfd_minor};
}
std::string NativeDevice::kfd_version() const {
  return std::to_string(impl->kfd_major) + "." +
         std::to_string(impl->kfd_minor);
}
uint32_t NativeDevice::gpu() const { return impl->info.gpu; }
uint32_t NativeDevice::arch() const { return impl->info.arch; }
bool NativeDevice::vm_shared() const { return impl->vm_shared; }

QueueTimeout::QueueTimeout(uint64_t target, uint64_t done, uint64_t write,
                           uint64_t read)
    : std::runtime_error("completion fence timeout fence=" +
                         std::to_string(target) +
                         " completed=" + std::to_string(done) +
                         " rptr=" + std::to_string(read) +
                         " wptr=" + std::to_string(write)),
      fence(target), completed(done), write_pointer(write), read_pointer(read) {
}

namespace {
struct ExceptionEvent {
  std::shared_ptr<detail::DeviceImpl> device;
  uint32_t queue;
  kfd_ioctl_create_event_args create{};
  ExceptionEvent(std::shared_ptr<detail::DeviceImpl> owner, uint32_t queue_id,
                 uint32_t type)
      : device(std::move(owner)), queue(queue_id) {
    create.event_type = type;
    call(device->kfd.fd, AMDKFD_IOC_CREATE_EVENT, create,
         "create exception event");
  }
  void poll() {
    kfd_event_data data{};
    data.event_id = create.event_id;
    kfd_ioctl_wait_events_args wait{uint64_t(&data), 1, 0, 0, 0};
    call(device->kfd.fd, AMDKFD_IOC_WAIT_EVENTS, wait, "poll exception");
    if (wait.wait_result == KFD_IOC_WAIT_RESULT_COMPLETE) {
      device->log(Action::exception,
                  create.event_type == KFD_IOC_EVENT_MEMORY
                      ? data.memory_exception_data.va
                      : 0,
                  create.event_type, queue, 0);
      if (create.event_type == KFD_IOC_EVENT_MEMORY) {
        const auto &m = data.memory_exception_data;
        throw std::runtime_error(
            "KFD queue memory exception va=" + std::to_string(m.va) +
            " error=" + std::to_string(m.ErrorType) +
            " notpresent=" + std::to_string(m.failure.NotPresent) +
            " readonly=" + std::to_string(m.failure.ReadOnly) +
            " noexec=" + std::to_string(m.failure.NoExecute) +
            " imprecise=" + std::to_string(m.failure.imprecise));
      }
      throw std::runtime_error("KFD queue exception");
    }
    if (wait.wait_result == KFD_IOC_WAIT_RESULT_FAIL)
      throw std::runtime_error("KFD exception poll failed");
  }
  ~ExceptionEvent() {
    kfd_ioctl_destroy_event_args args{create.event_id, 0};
    ioctl(device->kfd.fd, AMDKFD_IOC_DESTROY_EVENT, &args);
  }
  ExceptionEvent(const ExceptionEvent &) = delete;
};
struct QueueHandle {
  std::shared_ptr<detail::DeviceImpl> device;
  uint32_t id;
  QueueHandle(std::shared_ptr<detail::DeviceImpl> owner,
              kfd_ioctl_create_queue_args &args)
      : device(std::move(owner)) {
    call(device->kfd.fd, AMDKFD_IOC_CREATE_QUEUE, args, "create queue");
    id = args.queue_id;
  }
  ~QueueHandle() {
    kfd_ioctl_destroy_queue_args args{id, 0};
    if (ioctl(device->kfd.fd, AMDKFD_IOC_DESTROY_QUEUE, &args))
      std::terminate();
  }
  QueueHandle(const QueueHandle &) = delete;
};
struct DoorbellMapping {
  void *page;
  uint64_t offset;
  DoorbellMapping(int fd, uint64_t doorbell_offset) {
    offset = doorbell_offset % 8192;
    if (offset % 8)
      throw std::runtime_error("unaligned doorbell");
    page = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                doorbell_offset - offset);
    check(page != MAP_FAILED, "map doorbell");
  }
  ~DoorbellMapping() {
    if (page != MAP_FAILED)
      munmap(page, 8192);
  }
  DoorbellMapping(const DoorbellMapping &) = delete;
  void ring(uint64_t value) {
    *reinterpret_cast<volatile uint64_t *>(uint64_t(page) + offset) = value;
  }
};
struct CodeEntry {
  LoadImage image;
  std::vector<ImageRelocation> relocations;
  uint64_t descriptor, entry;
  uint64_t image_hash = 0;
  std::unique_ptr<Memory> memory;
};
MemoryDomain queue_local_memory_domain(
    const std::shared_ptr<detail::DeviceImpl> &device) {
  // Kernarg memory has to be host writable; a shared VM only leaves user pages
  // for that, and user pages are system memory on both architectures.
  if (device->vm_shared)
    return MemoryDomain::userptr;
  return device->info.arch == 120001 ? MemoryDomain::visible_vram
                                     : MemoryDomain::gtt;
}

void store16(std::byte *out, uint32_t value) {
  const uint16_t v = uint16_t(value);
  std::memcpy(out, &v, sizeof(v));
}
void store32(std::byte *out, uint32_t value) {
  std::memcpy(out, &value, sizeof(value));
}
void store64(std::byte *out, uint64_t value) {
  std::memcpy(out, &value, sizeof(value));
}

// Kernels compiled with ENABLE_SGPR_DISPATCH_PTR read launch geometry from
// an HSA kernel-dispatch-packet-shaped record. Direct PM4 has no AQL packet,
// so materialize the small read-only subset in unused IB storage.
void write_hsa_dispatch_record(std::byte *out, abi::Dimensions groups,
                               abi::Dimensions threads, uint32_t lds_bytes,
                               uint64_t kernarg) {
  std::memset(out, 0, 64);
  store16(out + 2, 3); // three-dimensional dispatch setup
  for (size_t i = 0; i < 3; ++i) {
    store16(out + 4 + i * 2, threads[i]);
    store32(out + 12 + i * 4, groups[i] * threads[i]);
  }
  store32(out + 24, 0);
  store32(out + 28, lds_bytes);
  store64(out + 40, kernarg);
}

abi::Pm4 submission_pm4(uint32_t arch, uint32_t mode) {
  auto traits = abi::pm4(arch);
  if (!mode) return traits;
  if (arch == 120001) {
    constexpr uint32_t gli = 1u, glk_inv = 1u << 7, glv_inv = 1u << 8;
    constexpr uint32_t gl2_inv = 1u << 14, gl2_wb = 1u << 15;
    traits.acquire_gcr = mode == 1 ? (gli | glk_inv | glv_inv)
                                   : (gli | glk_inv | glv_inv | gl2_inv);
    traits.release_cache = mode == 1 ? 0 : gl2_wb;
  } else {
    constexpr uint32_t gli = 1u, glk_inv = 1u << 7, glv_inv = 1u << 8, gl1_inv = 1u << 9;
    constexpr uint32_t gl2_inv = 1u << 14, gl2_wb = 1u << 15;
    traits.acquire_gcr = mode == 1 ? (gli | glk_inv | glv_inv | gl1_inv)
                                   : (gli | glk_inv | glv_inv | gl1_inv | gl2_inv);
    traits.release_cache = mode == 1 ? 0 : gl2_wb;
  }
  return traits;
}

struct Slot {
  std::unique_ptr<Memory> ib, kernarg;
  std::shared_ptr<detail::FenceState> dependency;
  uint64_t retirement = 0;
  bool in_use = false;
};
} // namespace

struct NativeQueue::Impl {
  std::shared_ptr<detail::DeviceImpl> device;
  uint32_t ring_dwords, publication_dwords;
  std::unique_ptr<Memory> ring, eop, save;
  std::shared_ptr<detail::FenceState> timeline;
  std::vector<CodeEntry> code_cache;
  std::unordered_map<uint64_t, std::vector<size_t>> code_hash_index;
  std::unordered_set<uint64_t> validated_kernel_hashes;
  std::vector<Slot> slots;
  std::unique_ptr<ExceptionEvent> fault, hardware;
  std::optional<DoorbellMapping> doorbell;
  std::optional<GpuDoorbell> gpu_doorbell;
  uint64_t doorbell_mmap_offset = 0, doorbell_offset = 0;
  std::optional<QueueHandle> queue;
  uint64_t write = 0, completed = 0, next_fence = 0, submitted_count = 0,
      ring_wait_count = 0, slot_wait_count = 0, host_wait_count = 0,
      host_wait_ns = 0;
  // Drained doorbell: a doorbell published after the last published fence
  // generation had already retired means the GPU had nothing to run at that
  // instant. The count is exact. The host-clock idle *time* that used to be
  // accumulated next to it is gone: it measured the host's polling delay, not
  // GPU idle (a deliberate 1 ms gap read as 0.000). See native.hpp.
  uint64_t empty_submit_count = 0;
  // The fence generation of the last publication. Drain is "this generation
  // has retired", not "the publication count equals the fence word".
  uint64_t last_published_fence = 0;
  // GPU-timestamp probe, see gpu_ts_enabled(). One entry per publication, four
  // 64-bit words: the GPU clock at the publication's first packet, the clock
  // just after a WAIT_REG_MEM packet when the publication has one, the clock
  // just before its completion fence, and a reserved word. Entries are
  // committed at the doorbell and read back when their fence retires, in
  // publication order.
  const bool gpu_ts = gpu_ts_enabled();
  std::unique_ptr<Memory> stamps;
  std::vector<uint64_t> stamp_fence;
  // Whether that publication carries a WAIT_REG_MEM stamp. Host bookkeeping:
  // the second word is only written when there is a wait, so a stale value
  // from the previous occupant of the slot must never be read as this one's.
  std::vector<uint8_t> stamp_wait;
  size_t stamp_entries = 0;
  uint64_t stamp_write = 0, stamp_read = 0;
  bool stamp_have_prev = false, stamp_calibrating = false;
  uint64_t stamp_prev_end = 0, stamp_clock_hz = 0;
  double stamp_ticks_per_ns = 0.0;
  // Epoch shift and shared rate installed by align_clock(); see native.hpp.
  int64_t stamp_offset_ticks = 0;
  double aligned_ticks_per_ns = 0.0;
  double clock_ticks_per_ns() const {
    return aligned_ticks_per_ns > 0 ? aligned_ticks_per_ns : stamp_ticks_per_ns;
  }
  uint64_t gpu_idle_ticks = 0, gpu_idle_max_ticks = 0, gpu_busy_ticks = 0;
  uint64_t gpu_wait_ticks = 0, gpu_wait_max_ticks = 0;
  uint64_t gpu_gaps = 0, gpu_stamp_errors = 0, gpu_stamp_dropped = 0;
  uint64_t gpu_stamp_skipped = 0;
  // Executing intervals since the last reset, in ticks. Merged per device by
  // hip_shim; a per-queue total must never be summed into GPU-wide idle.
  std::vector<std::pair<uint64_t, uint64_t>> intervals;
  const bool retain_intervals = intervals_enabled();
  // Per-dispatch GPU-clock probe, see kernel_ts_enabled(). Two 64-bit words per
  // dispatch (start, end), committed at the doorbell and read back when the
  // dispatch's fence retires. It is separate from the publication table above
  // because one publication can carry several dispatches.
  const bool kernel_ts = kernel_ts_enabled();
  std::unique_ptr<Memory> kernel_stamps;
  std::vector<uint64_t> kernel_fence;
  std::vector<std::string> kernel_names;
  std::vector<KernelTiming> kernel_collected;
  size_t kernel_entries = 0;
  uint64_t kernel_write = 0, kernel_read = 0, kernel_dropped = 0,
           kernel_stamp_errors = 0;
  static constexpr size_t kernel_stamp_words = 2;
  static constexpr size_t kernel_field_start = 0;
  static constexpr size_t kernel_field_end = 1;
  // One raw indirect buffer for the kernel-boundary probe, grown on demand. It
  // is not a slot: the probe publishes it directly, so it can be much larger
  // than a slot's ring publication and the experiment controls the whole packet
  // stream. Nothing on the serving path allocates it.
  std::unique_ptr<Memory> probe_ib;
  size_t probe_ib_dwords = 0;
  void ensure_probe_ib(size_t dwords) {
    if (probe_ib && probe_ib_dwords >= dwords) return;
    probe_ib_dwords = std::max<size_t>(dwords, size_t(1) << 16);
    probe_ib = std::make_unique<Memory>(device, probe_ib_dwords * 4,
                                        host_domain(*device), true, queue->id);
    std::memset(probe_ib->cpu().data(), 0, probe_ib->size());
  }
  size_t acquire_cursor = 0, retire_cursor = 0, in_use_slots = 0;
  detail::Dependencies dependencies;
  detail::DependencyStats dependency_stats;
  bool batch_open = false;
  size_t batch_slot = 0, batch_count = 0, batch_kernarg_used = 0;
  uint64_t batch_stamp_index = SIZE_MAX;
  uint64_t batch_last_fence = 0;
  uint32_t *batch_end = nullptr;
  static constexpr uint32_t indirect_dwords = 4;
  // Switches and their measured verdicts live in native_experiments.hpp.
  const detail::NativeExperiments experiments =
      detail::NativeExperiments::from_environment();
  const bool batching_enabled = experiments.batching;
  // A decode step resubmits the same (kernel, kernarg slot, grid, LDS) tuples in
  // the same order, so the 48-dword execution packet can be replayed instead of
  // re-encoded. Measured below the wall-clock noise of this workload, so it is
  // off unless UKA_NATIVE_IB_REPLAY is set; the counters let a run say what the
  // host command build still costs.
  static constexpr size_t ib_cache_size = 4096;
  struct IbCacheEntry {
    uint64_t key = 0;
    std::array<uint32_t, 48> words{};
  };
  std::vector<IbCacheEntry> ib_cache;
  const bool ib_replay_enabled = experiments.ib_replay;
  // Step cap: a replay that somehow ran away stops replaying and falls back to
  // encoding instead of looping.
  const uint64_t ib_replay_cap = experiments.ib_replay_cap;
  bool ib_replay_capped = false;
  uint64_t ib_replays = 0, ib_builds = 0;
  static uint64_t ib_key(uint64_t entry_point, uint64_t kernarg, uint64_t rsrc1,
                         uint64_t rsrc2, uint64_t rsrc3, uint32_t lds,
                         abi::Dimensions groups, abi::Dimensions threads) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto mix = [&h](uint64_t value) {
      for (int i = 0; i < 8; ++i)
        h = (h ^ ((value >> (8 * i)) & 0xffu)) * 0x100000001b3ull;
    };
    mix(entry_point);
    mix(kernarg);
    mix(rsrc1);
    mix(rsrc2);
    mix(rsrc3);
    mix(lds);
    mix(groups[0] | (uint64_t(groups[1]) << 21) | (uint64_t(groups[2]) << 42));
    mix(threads[0] | (uint64_t(threads[1]) << 11) | (uint64_t(threads[2]) << 22));
    return h ? h : 1;
  }
  const size_t batch_kernel_limit = experiments.kernel_limit();

  Impl(std::shared_ptr<detail::DeviceImpl> owner, size_t slot_count,
       uint32_t capacity, uint32_t publication,
       const std::shared_ptr<detail::DeviceImpl> &peer = {})
      : device(std::move(owner)), ring_dwords(capacity),
        publication_dwords(publication) {
    if (!slot_count || slot_count > 1024 ||
        !std::has_single_bit(ring_dwords) || ring_dwords < 1024 ||
        ring_dwords > (1u << 20) || ring_dwords * 4 % 4096 ||
        publication_dwords < indirect_dwords || publication_dwords > 512 ||
        publication_dwords % 4 || publication_dwords >= ring_dwords)
      throw std::invalid_argument("unsupported queue geometry");
    ring = std::make_unique<Memory>(device, ring_dwords * 4,
                                    host_domain(*device), true, 0);
    timeline = std::make_shared<detail::FenceState>(device, peer);
    eop = std::make_unique<Memory>(device, 4096, MemoryDomain::vram, true, 0);
    save = std::make_unique<Memory>(
        device, (device->info.cwsr + device->info.debug + 4095) & ~uint64_t(4095),
        MemoryDomain::vram, true, 0);
    read_pointer() = 0;
    write_pointer() = 0;
    kfd_ioctl_create_queue_args args{};
    args.gpu_id = device->info.gpu;
    args.ring_base_address = ring->va;
    args.ring_size = ring_dwords * 4;
    args.queue_percentage = 100;
    args.queue_priority = 7;
    args.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
    args.read_pointer_address = timeline->control.va + 128;
    args.write_pointer_address = timeline->control.va + 56;
    args.eop_buffer_address = eop->va;
    args.eop_buffer_size = 4096;
    args.ctx_save_restore_address = save->va;
    args.ctx_save_restore_size = device->info.cwsr;
    args.ctl_stack_size = device->info.stack;
    queue.emplace(device, args);
    ring->set_queue(queue->id);
    timeline->control.set_queue(queue->id);
    eop->set_queue(queue->id);
    save->set_queue(queue->id);
    if (ib_replay_enabled) ib_cache.resize(ib_cache_size);
    slots.resize(slot_count);
    for (auto &slot : slots) {
      slot.ib = std::make_unique<Memory>(device, 4096, host_domain(*device),
                                         true, queue->id);
      slot.kernarg = std::make_unique<Memory>(device, 4096,
                                              queue_local_memory_domain(device),
                                              false, queue->id);
    }
    fault = std::make_unique<ExceptionEvent>(device, queue->id,
                                             KFD_IOC_EVENT_MEMORY);
    hardware = std::make_unique<ExceptionEvent>(device, queue->id,
                                                KFD_IOC_EVENT_HW_EXCEPTION);
    doorbell.emplace(device->kfd.fd, args.doorbell_offset);
    doorbell_mmap_offset = args.doorbell_offset;
    doorbell_offset = args.doorbell_offset % 8192;
    if (gpu_ts) calibrate_gpu_clock();
  }
  volatile uint32_t &read_pointer() const {
    return *reinterpret_cast<volatile uint32_t *>(timeline->control.va + 128);
  }
  volatile uint64_t &write_pointer() const {
    return *reinterpret_cast<volatile uint64_t *>(timeline->control.va + 56);
  }
  uint64_t fence_address() const { return timeline->address(); }
  // RELEASE_MEM with DATA_SEL(3) writes the 64-bit GPU clock where the
  // completion fence would write its value. It is the form the kernel driver
  // and Mesa use for timestamps; COPY_DATA with SRC_SEL(5) did not land on
  // either installed ASIC (see docs/internal/uka-reaudit-gpu-ts-dispatch-jp-*.md).
  static constexpr size_t stamp_dwords = 10;
  // One table entry per publication: [start][wait_end][end][reserved]. The
  // wait word is only written when the publication has a WAIT_REG_MEM packet,
  // and the host records whether it did (stamp_wait) so a stale word is never
  // read as a wait.
  static constexpr size_t stamp_words = 4;
  static constexpr size_t stamp_field_start = 0;
  static constexpr size_t stamp_field_wait = 1;
  static constexpr size_t stamp_field_end = 2;
  std::array<uint32_t, stamp_dwords> stamp_packet(uint64_t address) const {
    return abi::clock_release_packet(abi::pm4(device->info.arch), address);
  }
  // `index` is the monotonic publication counter; only the low bits select the
  // entry. Wrapping here and not at the call sites is deliberate: the ring and
  // the stamp table wrap at different points, and mixing the two turned into a
  // write past the end of the table once the counter passed `stamp_entries`.
  uint64_t stamp_address(uint64_t index, size_t field) const {
    return stamps->va + (index % stamp_entries) * (stamp_words * 8) + field * 8;
  }
  size_t configured_stamp_entries() const {
    if (const char *env = std::getenv("UKA_NATIVE_GPU_TS_ENTRIES")) {
      const auto requested = strtoull(env, nullptr, 10);
      if (requested >= 64)
        return std::min<size_t>(size_t(requested), kMaxStampEntries);
    }
    if (retain_intervals) return kOverlayStampEntries;
    // One entry per publication the command ring can hold, plus a margin for
    // the lag between the device read pointer and the fence word.
    return size_t(ring_dwords / publication_dwords) + 8;
  }
  void allocate_stamps() {
    if (stamps) return;
    stamp_entries = configured_stamp_entries();
    stamps = std::make_unique<Memory>(device, stamp_entries * stamp_words * 8,
                                      host_domain(*device), false, queue->id);
    stamp_fence.assign(stamp_entries, 0);
    stamp_wait.assign(stamp_entries, 0);
    std::memset(stamps->cpu().data(), 0, stamps->size());
  }
  // Reserves the entry for the next publication. SIZE_MAX means this
  // publication goes out without stamps, which can only happen when the host
  // is more than a full window ahead of the fence word. The drop is counted so
  // a window that lost publications cannot be reported as complete.
  uint64_t stamp_reserve() {
    if (!gpu_ts || stamp_calibrating || !stamps) return SIZE_MAX;
    if (stamp_write - stamp_read >= stamp_entries) {
      update_completed();
      if (stamp_write - stamp_read >= stamp_entries) {
        ++gpu_stamp_dropped;
        return SIZE_MAX;
      }
    }
    return stamp_write;
  }
  // A publication that reserved an entry and then failed must not leave the
  // sequence stalled: stamp_commit() only accepts the entry at stamp_write, so
  // one abandoned reservation would silently disable stamping for every later
  // publication on this queue. The entry is marked skipped instead, which keeps
  // the alignment and is counted.
  void stamp_skip(uint64_t index, uint64_t fence) {
    if (index == SIZE_MAX || index != stamp_write) return;
    stamp_fence[index % stamp_entries] = fence;
    stamp_wait[index % stamp_entries] = 2;
    ++stamp_write;
    ++gpu_stamp_skipped;
  }
  void stamp_commit(uint64_t index, uint64_t fence, bool has_wait = false) {
    if (index == SIZE_MAX || index != stamp_write) return;
    stamp_fence[index % stamp_entries] = fence;
    stamp_wait[index % stamp_entries] = has_wait ? 1 : 0;
    ++stamp_write;
  }
  // ---- per-dispatch clock probe (UKA_NATIVE_GPU_KERNELS) ------------------
  size_t configured_kernel_entries() const {
    if (const char *env = std::getenv("UKA_NATIVE_GPU_KERNELS_ENTRIES")) {
      const auto requested = strtoull(env, nullptr, 10);
      if (requested >= 64)
        return std::min<size_t>(size_t(requested), kMaxStampEntries);
    }
    // One token of Nano decode is ~1.3k dispatches and a 256-token window is
    // ~350k, so a million entries (16 MiB) covers a whole decode without a
    // wrap. A run that drops entries says so instead of silently shortening.
    return size_t(1) << 20;
  }
  void allocate_kernel_stamps() {
    if (kernel_stamps) return;
    kernel_entries = configured_kernel_entries();
    kernel_stamps = std::make_unique<Memory>(
        device, kernel_entries * kernel_stamp_words * 8, host_domain(*device),
        false, queue->id);
    kernel_fence.assign(kernel_entries, 0);
    kernel_names.assign(kernel_entries, std::string{});
    std::memset(kernel_stamps->cpu().data(), 0, kernel_stamps->size());
  }
  uint64_t kernel_stamp_address(uint64_t index, size_t field) const {
    return kernel_stamps->va +
           (index % kernel_entries) * (kernel_stamp_words * 8) + field * 8;
  }
  // Reserves the entry for the next dispatch. SIZE_MAX means this dispatch goes
  // out without stamps because the host is a full window ahead of the fence
  // word; the drop is counted so a table that lost entries is not quoted as
  // complete.
  uint64_t kernel_stamp_reserve() {
    if (!kernel_ts) return SIZE_MAX;
    allocate_kernel_stamps();
    if (kernel_write - kernel_read >= kernel_entries) {
      update_completed();
      if (kernel_write - kernel_read >= kernel_entries) {
        ++kernel_dropped;
        return SIZE_MAX;
      }
    }
    return kernel_write;
  }
  void kernel_stamp_commit(uint64_t index, uint64_t fence,
                           const std::string &name) {
    if (index == SIZE_MAX || index != kernel_write) return;
    kernel_fence[index % kernel_entries] = fence;
    kernel_names[index % kernel_entries] = name;
    ++kernel_write;
  }
  // A dispatch that reserved an entry and then failed must not stall the
  // sequence. An empty name marks the entry skipped, keeping the alignment.
  void kernel_stamp_skip(uint64_t index, uint64_t fence) {
    if (index == SIZE_MAX || index != kernel_write) return;
    kernel_fence[index % kernel_entries] = fence;
    kernel_names[index % kernel_entries].clear();
    ++kernel_write;
  }
  void read_kernel_stamps() {
    if (!kernel_stamps) return;
    const auto *words =
        reinterpret_cast<const volatile uint64_t *>(kernel_stamps->cpu().data());
    const double rate = clock_ticks_per_ns();
    while (kernel_read != kernel_write) {
      const size_t slot = kernel_read % kernel_entries;
      if (kernel_fence[slot] > completed) break;
      const uint64_t start = words[slot * kernel_stamp_words + kernel_field_start];
      const uint64_t end = words[slot * kernel_stamp_words + kernel_field_end];
      std::string name = std::move(kernel_names[slot]);
      kernel_names[slot].clear();
      const uint64_t index = kernel_read;
      ++kernel_read;
      if (name.empty()) continue;
      if (!start || !end || end < start || rate <= 0.0) {
        ++kernel_stamp_errors;
        continue;
      }
      KernelTiming timing;
      timing.index = index;
      timing.gpu = device->info.gpu;
      timing.queue = queue->id;
      timing.start_ns = uint64_t(double(start) / rate);
      timing.end_ns = uint64_t(double(end) / rate);
      timing.name = std::move(name);
      kernel_collected.push_back(std::move(timing));
    }
  }
  // Converts retired stamps into executing, waiting and idle time. Called with
  // `completed` already advanced, in publication order, so entry n is only read
  // after its fence is visible; the GPU writes every stamp before that fence.
  //
  // The WAIT_REG_MEM word is what separates a queue that is blocked on memory
  // from a GPU that has nothing to do: the wait is reported on its own and the
  // executing interval starts after it, so a queue parked on a gate does not
  // inflate busy time and does not look like idle either.
  void read_stamps() {
    if (!stamps) return;
    const auto *words =
        reinterpret_cast<const volatile uint64_t *>(stamps->cpu().data());
    while (stamp_read != stamp_write) {
      const size_t slot = stamp_read % stamp_entries;
      if (stamp_fence[slot] > completed) break;
      const uint64_t start = words[slot * stamp_words + stamp_field_start];
      const uint64_t wait_end = stamp_wait[slot]
                                    ? words[slot * stamp_words + stamp_field_wait]
                                    : 0;
      const uint64_t end = words[slot * stamp_words + stamp_field_end];
      // 0 = no wait, 1 = waited, 2 = the publication was abandoned after it
      // reserved the entry; it has no stamps to read.
      const bool skipped = stamp_wait[slot] == 2;
      const bool has_wait = stamp_wait[slot] == 1;
      ++stamp_read;
      if (skipped) continue;
      const uint64_t begin = has_wait ? wait_end : start;
      if (!start || !end || end < start || (has_wait && !wait_end) ||
          end < begin) {
        ++gpu_stamp_errors;
        continue;
      }
      if (has_wait) {
        const uint64_t wait = wait_end - start;
        gpu_wait_ticks += wait;
        if (wait > gpu_wait_max_ticks) gpu_wait_max_ticks = wait;
      }
      if (stamp_have_prev) {
        // Per-queue idle starts at the next publication's first packet, not at
        // its post-wait boundary: the wait is reported on its own, and counting
        // it as idle too would report the same time twice.
        const uint64_t gap = start > stamp_prev_end ? start - stamp_prev_end : 0;
        gpu_idle_ticks += gap;
        if (gap > gpu_idle_max_ticks) gpu_idle_max_ticks = gap;
        ++gpu_gaps;
      }
      stamp_prev_end = end;
      stamp_have_prev = true;
      gpu_busy_ticks += end - begin;
      if (retain_intervals) intervals.emplace_back(begin, end);
    }
  }
  // One publication whose only packet is a clock write, used by the probe and
  // by the rate calibration. The stamp machinery is bypassed.
  uint64_t publish_clock_probe() {
    allocate_stamps();
    const uint64_t index = stamp_write;
    const uint64_t address = stamp_address(index, stamp_field_end);
    const auto packet = stamp_packet(address);
    const auto timeout = std::chrono::milliseconds(5000);
    const bool previous = stamp_calibrating;
    stamp_calibrating = true;
    uint64_t fence = 0;
    try {
      fence = submit_control(packet, timeout);
      wait_until(fence, std::chrono::steady_clock::now() + timeout);
    } catch (...) {
      stamp_calibrating = previous;
      throw;
    }
    stamp_calibrating = previous;
    return *reinterpret_cast<const volatile uint64_t *>(
        stamps->cpu().data() +
        (index % stamp_entries) * (stamp_words * 8) + stamp_field_end * 8);
  }
  // The counter rate comes from one ~50 ms window on the GPU timeline. The
  // host clock brackets each probe, so the window is measured rather than
  // assumed: sleep_for(50ms) overshoots, and an assumed window would bias every
  // idle figure by the same amount. The bracket is closed when the fence
  // retires, which is a poll interval (<=100 us) after the GPU executed the
  // write; that lateness is the same for both probes and cancels. A warm-up
  // probe runs first because the very first publication into an empty queue
  // pays page faults that would otherwise land inside the first bracket and
  // shorten the measured window by percent.
  void calibrate_gpu_clock() {
    allocate_stamps();
    using Clock = std::chrono::steady_clock;
    (void)publish_clock_probe();
    const auto bracket = [this] {
      const uint64_t value = publish_clock_probe();
      return std::pair{value, Clock::now()};
    };
    const auto [first, first_at] = bracket();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto [second, second_at] = bracket();
    const auto window_ns = uint64_t(std::chrono::duration_cast<
        std::chrono::nanoseconds>(second_at - first_at).count());
    if (second <= first || window_ns == 0) {
      std::fprintf(stderr,
                   "[native-gpu-ts] gpu=%u queue=%u clock write did not "
                   "advance (first=%llu second=%llu); idle stamps disabled\n",
                   device->info.gpu, queue->id, (unsigned long long)first,
                   (unsigned long long)second);
      stamps.reset();
      stamp_fence.clear();
      stamp_wait.clear();
      stamp_entries = 0;
      return;
    }
    stamp_clock_hz = uint64_t((second - first) / double(window_ns) * 1e9);
    stamp_ticks_per_ns = double(second - first) / double(window_ns);
    stamp_prev_end = second;
    stamp_have_prev = true;
    // The probes are not part of the measured window.
    stamp_read = stamp_write = 0;
    submitted_count = 0;
    empty_submit_count = 0;
    gpu_stamp_dropped = 0;
    intervals.clear();
    last_published_fence = next_fence;
    std::fprintf(stderr,
                 "[native-gpu-ts] gpu=%u queue=%u clock=%.3f MHz "
                 "kind=release window_ms=%.3f\n",
                 device->info.gpu, queue->id,
                 double(stamp_clock_hz) / 1e6, double(window_ns) / 1e6);
  }
  void update_completed() {
    const uint32_t observed = timeline->word();
    if (observed > completed) {
      completed = observed;
      std::atomic_thread_fence(std::memory_order_seq_cst);
      // Slots are acquired in FIFO circular order and the queue retires in
      // submission order, so only the contiguous completed prefix needs
      // inspection. Failed unpublished submissions can leave a trailing hole;
      // skip it without changing the in-flight count.
      size_t scanned = 0;
      while (in_use_slots && scanned < slots.size()) {
        auto &slot = slots[retire_cursor];
        if (slot.in_use) {
          if (slot.retirement > completed) break;
          slot.in_use = false;
          slot.dependency.reset();
          --in_use_slots;
        }
        retire_cursor = (retire_cursor + 1) % slots.size();
        ++scanned;
      }
      device->log(Action::complete, fence_address(), observed, queue->id,
                  completed);
      read_stamps();
      read_kernel_stamps();
    }
  }
  size_t slots_in_use() const {
    return size_t(std::count_if(slots.begin(), slots.end(), [](const Slot &s) {
      return s.in_use;
    }));
  }
  QueueTimeout timeout_error(uint64_t target) const {
    return QueueTimeout(target, completed, write, read_pointer());
  }
  void poll_exceptions() {
    fault->poll();
    hardware->poll();
  }
  void wait_until(uint64_t target,
                  std::chrono::steady_clock::time_point deadline) {
    const auto started = std::chrono::steady_clock::now();
    ++host_wait_count;
    for (;;) {
      update_completed();
      if (completed >= target) {
        host_wait_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
        return;
      }
      poll_exceptions();
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline)
        throw timeout_error(target);
      if (now - started < std::chrono::milliseconds(2))
        std::this_thread::yield();
      else
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  size_t acquire_slot(uint64_t fence,
                      std::chrono::steady_clock::time_point deadline) {
    for (;;) {
      update_completed();
      if (in_use_slots < slots.size()) {
        for (size_t n = 0; n < slots.size(); ++n) {
          const size_t i = acquire_cursor;
          acquire_cursor = (acquire_cursor + 1) % slots.size();
          if (!slots[i].in_use) {
            slots[i].in_use = true;
            slots[i].retirement = fence;
            ++in_use_slots;
            return i;
          }
        }
      }
      uint64_t oldest = UINT64_MAX;
      for (size_t n = 0; n < slots.size(); ++n) {
        const auto &slot = slots[(retire_cursor + n) % slots.size()];
        if (slot.in_use) {
          oldest = slot.retirement;
          break;
        }
      }
      ++slot_wait_count;
      wait_until(oldest, deadline);
    }
  }
  void wait_ring_space(std::chrono::steady_clock::time_point deadline) {
    if (!has_ring_space(write, read_pointer(), publication_dwords, ring_dwords))
      ++ring_wait_count;
    while (!has_ring_space(write, read_pointer(), publication_dwords,
                           ring_dwords)) {
      poll_exceptions();
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error(
            "ring backpressure timeout rptr=" +
            std::to_string(read_pointer()) + " wptr=" + std::to_string(write));
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  void write_ring_dword(uint64_t &position, uint32_t value) {
    reinterpret_cast<volatile uint32_t *>(
        ring->va)[tinygrad_ref::ring_index(position++, ring_dwords)] = value;
  }
  void write_tail_nop(uint64_t &position, uint32_t count) {
    if (!count)
      return;
    if (count == 1) {
      write_ring_dword(position, 0xffff1002u);
      return;
    }
    write_ring_dword(position, abi::packet3(0x10, count - 1));
    for (uint32_t i = 1; i < count; ++i)
      write_ring_dword(position, 0xffff1002u);
  }
  void publish_indirect(uint64_t ib_va, uint32_t ib_dwords, uint64_t fence,
                        uint64_t stamp_index,
                        std::chrono::steady_clock::time_point deadline,
                        bool stamped_wait = false) {
    if (perf_enabled() || gpu_ts) {
      // The queue is drained when the last published fence generation has
      // retired. The GPU is then idle from that point until this doorbell,
      // which is the window a GPU-originated launch could remove and a
      // host-only change cannot.
      update_completed();
      if (last_published_fence && completed >= last_published_fence)
        ++empty_submit_count;
    }
    wait_ring_space(deadline);
    std::array<uint32_t, 512> publication;
    size_t words = 0;
    if (const uint32_t padding = publication_dwords - indirect_dwords) {
      publication[words++] = abi::packet3(0x10, padding - 1);
      while (words < padding) publication[words++] = 0xffff1002u;
    }
    publication[words++] = 0xc0023f00;
    publication[words++] = uint32_t(ib_va);
    publication[words++] = uint32_t(ib_va >> 32);
    publication[words++] = ib_dwords | (1u << 23);
    if (words != publication_dwords)
      throw std::logic_error("invalid ring publication stride");
    uint64_t position = write;
    write_tail_nop(position,
                   ring_tail_padding(write, publication_dwords, ring_dwords));
    for (uint32_t i = 0; i < publication_dwords; ++i)
      write_ring_dword(position, publication[i]);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    write = position;
    write_pointer() = write;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    doorbell->ring(write);
    ++submitted_count;
    last_published_fence = fence;
    stamp_commit(stamp_index, fence, stamped_wait);
    device->log(Action::submit, ring->va, write, queue->id, completed);
  }
  void publish(size_t slot, uint32_t ib_dwords, uint64_t fence,
               uint64_t stamp_index,
               std::chrono::steady_clock::time_point deadline,
               bool stamped_wait = false) {
    publish_indirect(slots[slot].ib->va, ib_dwords, fence, stamp_index,
                     deadline, stamped_wait);
  }
  CodeEntry &code_for(const KernelImage &kernel) {
    if (!kernel.image)
      throw std::invalid_argument("missing native code image");
    const auto matches = [&](const CodeEntry &entry) {
      // The mapping contains the complete module. Dispatch adds the selected
      // kernel's entry offset separately, after all relocations are applied.
      if (entry.image == kernel.image && entry.relocations == kernel.relocations)
        return true;
      if (entry.descriptor != kernel.descriptor || entry.entry != kernel.entry ||
          entry.image->size() != kernel.image->size())
        return false;
      if (entry.image_hash && kernel.image_hash)
        return entry.image_hash == kernel.image_hash;
      return entry.relocations == kernel.relocations && *entry.image == *kernel.image;
    };
    if (kernel.image_hash) {
      const auto indexed = code_hash_index.find(kernel.image_hash);
      if (indexed != code_hash_index.end())
        for (const size_t index : indexed->second)
          if (matches(code_cache[index]))
            return code_cache[index];
    } else {
      for (auto &entry : code_cache)
        if (!entry.image_hash && matches(entry))
          return entry;
    }
    if (code_cache.size() >= 512)
      throw std::runtime_error("too many kernels on one native queue");
    CodeEntry entry{kernel.image, kernel.relocations, kernel.descriptor,
                    kernel.entry, kernel.image_hash,
                    std::make_unique<Memory>(device,
                                             page_size(kernel.image->size()),
                                             queue_local_memory_domain(device), true,
                                             queue->id)};
    std::memcpy(reinterpret_cast<void *>(entry.memory->va), kernel.image->data(),
                kernel.image->size());
    for (const auto relocation : entry.relocations) {
      if (relocation.target >= entry.image->size() ||
          entry.memory->va > UINT64_MAX - relocation.target)
        throw std::runtime_error("invalid internal image relocation");
      const uint64_t value = entry.memory->va + relocation.target;
      std::memcpy(reinterpret_cast<std::byte *>(entry.memory->va) +
                      relocation.offset,
                  &value, sizeof(value));
    }
    if (entry.image_hash)
      code_hash_index[entry.image_hash].push_back(code_cache.size());
    code_cache.push_back(std::move(entry));
    return code_cache.back();
  }
  void flush_batch(std::chrono::steady_clock::time_point deadline) {
    if (!batch_open)
      return;
    auto &batch_memory = slots[batch_slot].ib;
    auto *begin = reinterpret_cast<uint32_t *>(batch_memory->va);
    const auto signal = abi::completion_signal_packet(
        submission_pm4(device->info.arch, experiments.cache_mode),
        fence_address(), uint32_t(batch_last_fence));
    const bool stamping = batch_stamp_index != SIZE_MAX;
    const size_t used = size_t(batch_end - begin);
    const size_t capacity = batch_memory->size() / sizeof(uint32_t);
    if (used + (stamping ? stamp_dwords : 0) + signal.size() > capacity)
      throw std::logic_error("batched indirect buffer overflow");
    if (stamping) {
      const auto stamp = stamp_packet(stamp_address(batch_stamp_index, stamp_field_end));
      batch_end = std::copy(stamp.begin(), stamp.end(), batch_end);
    }
    batch_end = std::copy(signal.begin(), signal.end(), batch_end);
    publish(batch_slot, uint32_t(batch_end - begin), batch_last_fence,
            batch_stamp_index, deadline);
    slots[batch_slot].retirement = batch_last_fence;
    batch_open = false;
    batch_end = nullptr;
    batch_count = 0;
    batch_kernarg_used = 0;
    batch_last_fence = 0;
    batch_stamp_index = SIZE_MAX;
  }

  void append_batch(const KernelImage &kernel, std::span<const std::byte> arguments,
                    uint64_t entry_point, abi::Dimensions groups,
                    abi::Dimensions threads, uint32_t lds_bytes, uint64_t fence,
                    std::span<const detail::Region> regions,
                    std::chrono::steady_clock::time_point deadline) {
    const auto pm4_traits =
        submission_pm4(device->info.arch, experiments.cache_mode);
    const size_t completion_dwords = abi::completion_signal_packet(
                                         pm4_traits, 0, 0)
                                         .size();
    // Room a publication needs after its last dispatch: the end stamp and the
    // completion fence. A per-dispatch probe adds its own start and end stamp
    // to every dispatch, so the fit check charges both.
    const size_t dispatch_stamp_dwords =
        kernel_ts ? 2 * stamp_dwords : 0;
    const size_t tail_dwords =
        completion_dwords + (gpu_ts ? stamp_dwords : 0);
    for (;;) {
      if (batch_open) {
        auto *begin = reinterpret_cast<uint32_t *>(slots[batch_slot].ib->va);
        const size_t capacity = slots[batch_slot].ib->size() / sizeof(uint32_t);
        const size_t used = size_t(batch_end - begin);
        const size_t kernarg_offset =
            hcq::align_kernarg(batch_kernarg_used, kernel.kernarg_alignment);
        const size_t execution_dwords = 48 + dispatch_stamp_dwords;
        const bool fits = batch_count < batch_kernel_limit &&
            used + execution_dwords + tail_dwords <= capacity &&
            kernarg_offset + arguments.size() <= slots[batch_slot].kernarg->size();
        if (fits) break;
        flush_batch(deadline);
      }
      if (!batch_open) {
        const size_t slot = acquire_slot(fence, deadline);
        dependencies.reset();
        batch_open = true;
        batch_slot = slot;
        batch_end = reinterpret_cast<uint32_t *>(slots[slot].ib->va);
        batch_count = 0;
        batch_kernarg_used = 0;
        batch_last_fence = 0;
        batch_stamp_index = stamp_reserve();
        if (batch_stamp_index != SIZE_MAX) {
          const auto stamp = stamp_packet(stamp_address(batch_stamp_index, stamp_field_start));
          batch_end = std::copy(stamp.begin(), stamp.end(), batch_end);
        }
      }
    }
    const size_t kernarg_offset =
        hcq::align_kernarg(batch_kernarg_used, kernel.kernarg_alignment);
    const uint64_t kernarg_va = slots[batch_slot].kernarg->va + kernarg_offset;
    auto *kernarg = reinterpret_cast<std::byte *>(slots[batch_slot].kernarg->va) +
                    kernarg_offset;
    if (!arguments.empty())
      std::memcpy(kernarg, arguments.data(), arguments.size());
    const abi::ComputeDispatch dispatch_spec{
        entry_point, kernarg_va, 0, kernel.rsrc1, kernel.rsrc2,
        kernel.rsrc3, lds_bytes, groups, threads};
    // The start stamp is written immediately before the dispatch packet, so the
    // interval covers the dispatch and the boundary after it, not the host-side
    // packet build. The entry is committed with this dispatch's fence; the
    // whole batch retires on its last fence, which is >= this one.
    const uint64_t kernel_index = kernel_stamp_reserve();
    if (kernel_index != SIZE_MAX) {
      const auto stamp = stamp_packet(
          kernel_stamp_address(kernel_index, kernel_field_start));
      batch_end = std::copy(stamp.begin(), stamp.end(), batch_end);
    }
    if (experiments.dependencies) {
      const auto boundary = kernel_ts ? detail::Boundary{} :
          dependencies.next(device->info.gpu, queue->id, regions);
      batch_end = abi::append_dispatch(batch_end, pm4_traits, dispatch_spec,
                                       boundary.acquire, boundary.flush);
      dependency_stats.record(boundary);
    } else if (ib_replay_enabled && ib_replays < ib_replay_cap) [[unlikely]] {
      const uint64_t key = ib_key(entry_point, kernarg_va, kernel.rsrc1,
                                  kernel.rsrc2, kernel.rsrc3, lds_bytes, groups,
                                  threads);
      IbCacheEntry &cached = ib_cache[size_t(key) & (ib_cache_size - 1)];
      if (cached.key == key) {
        batch_end = std::copy(cached.words.begin(), cached.words.end(), batch_end);
        ++ib_replays;
      } else {
        const auto execution =
            abi::dispatch_execution_packet(pm4_traits, dispatch_spec);
        batch_end = std::copy(execution.begin(), execution.end(), batch_end);
        cached.key = key;
        std::copy(execution.begin(), execution.end(), cached.words.begin());
        ++ib_builds;
      }
    } else {
      if (ib_replay_enabled && !ib_replay_capped) {
        ib_replay_capped = true;
        std::fprintf(stderr,
                     "[native] ib replay stopped after %llu publications; "
                     "encoding from here on\n",
                     (unsigned long long)ib_replay_cap);
      }
      const auto execution =
          abi::dispatch_execution_packet(pm4_traits, dispatch_spec);
      static_assert(std::tuple_size_v<decltype(execution)> == 48);
      batch_end = std::copy(execution.begin(), execution.end(), batch_end);
    }
    if (kernel_index != SIZE_MAX) {
      const auto stamp =
          stamp_packet(kernel_stamp_address(kernel_index, kernel_field_end));
      batch_end = std::copy(stamp.begin(), stamp.end(), batch_end);
    }
    kernel_stamp_commit(kernel_index, fence, kernel.name);
    batch_kernarg_used = kernarg_offset + arguments.size();
    ++batch_count;
    batch_last_fence = fence;
    device->recorder.add(device->info.gpu, device->info.arch, queue->id,
                         Action::dispatch, entry_point, fence, completed,
                         {kernarg_va, fence_address(), groups, threads});
  }

  uint64_t submit_kernel(const KernelImage &kernel,
                         std::span<const std::byte> arguments,
                         abi::Dimensions groups, abi::Dimensions threads,
                         std::chrono::milliseconds timeout,
                         bool packed_buffer_args_only,
                         const std::shared_ptr<detail::FenceState> &dependency = {},
                         uint32_t wait_value = 0, uint32_t dynamic_lds = 0,
                         std::span<const detail::Region> regions = {}) {
    if (kernel.lds_bytes > 65536 || dynamic_lds > 65536 - kernel.lds_bytes)
      throw std::invalid_argument("unsupported native LDS size");
    const uint32_t lds_bytes = kernel.lds_bytes + dynamic_lds;
    if (dependency && !dependency->control.accessible(device))
      throw std::invalid_argument("compute fence is outside this GPU VM");
    const bool validation_cached =
        kernel.image_hash && validated_kernel_hashes.count(kernel.image_hash);
    if (!validation_cached) {
      if (packed_buffer_args_only)
        validate_dispatch(kernel, arguments.size() / sizeof(uint64_t), groups, threads);
      else
        validate_dispatch_bytes(kernel, arguments.size(), groups, threads);
      if (kernel.image_hash)
        validated_kernel_hashes.insert(kernel.image_hash);
    } else {
      const size_t expected = arguments.size();
      if ((packed_buffer_args_only && expected % sizeof(uint64_t)) ||
          kernel.kernarg_size != expected)
        throw std::invalid_argument("unsupported native kernarg layout");
      validate_dimensions(kernel, groups, threads);
    }
    if (timeout.count() < 0)
      throw std::invalid_argument("negative timeout");
    if (next_fence == UINT32_MAX)
      throw std::runtime_error("fence counter exhausted");
    auto &code = code_for(kernel);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const uint64_t fence = next_fence + 1;
    const uint64_t entry_point = code.memory->va + kernel.entry;
    if (entry_point >> 48)
      throw std::runtime_error("shader entry does not fit COMPUTE_PGM_HI");
    const bool uses_dispatch_ptr = (kernel.properties & 0x2u) != 0;
    const auto pm4_traits =
        submission_pm4(device->info.arch, experiments.cache_mode);
    if (batching_enabled && !dependency && !uses_dispatch_ptr) {
      append_batch(kernel, arguments, entry_point, groups, threads, lds_bytes, fence, regions, deadline);
      if (batch_count == 1 && in_use_slots == 1)
        flush_batch(deadline);
      next_fence = fence;
      return fence;
    }
    flush_batch(deadline);
    const size_t slot = acquire_slot(fence, deadline);
    const uint64_t stamp_index = stamp_reserve();
    const size_t stamping = stamp_index != SIZE_MAX ? stamp_dwords : 0;
    bool published = false;
    uint64_t kernel_index = SIZE_MAX;
    try {
      auto *kernarg = reinterpret_cast<std::byte *>(slots[slot].kernarg->va);
      if (!arguments.empty())
        std::memcpy(kernarg, arguments.data(), arguments.size());
      uint32_t dependency_dwords = 0;
      std::array<uint32_t, 7> wait{};
      if (dependency) {
        wait = abi::wait_memory_packet(dependency->address(), wait_value);
        dependency_dwords = uint32_t(wait.size());
      }
      const abi::ComputeDispatch dispatch_spec{
          entry_point, slots[slot].kernarg->va, 0, kernel.rsrc1, kernel.rsrc2,
          kernel.rsrc3, lds_bytes, groups, threads};
      const auto execution =
          abi::dispatch_execution_packet(pm4_traits, dispatch_spec);
      const auto signal = abi::completion_signal_packet(
          pm4_traits, fence_address(), uint32_t(fence));
      // A publication that has to wait for another queue carries a second stamp
      // right after its WAIT_REG_MEM packet, so the wait is measured on the GPU
      // timeline and taken out of the executing interval instead of being
      // reported as work.
      const size_t wait_stamp_dwords = dependency ? stamping : 0;
      // Per-dispatch probe: a start stamp just before the dispatch packet and
      // an end stamp just after it. The start goes after any WAIT_REG_MEM, so a
      // dispatch parked on another queue is not charged to the kernel.
      const size_t kernel_stamping = kernel_ts ? 2 * stamp_dwords : 0;
      const size_t payload_dwords = stamping + dependency_dwords +
                                    wait_stamp_dwords + kernel_stamping +
                                    execution.size() + stamping + signal.size();
      const size_t dispatch_offset = uses_dispatch_ptr
          ? ((payload_dwords * sizeof(uint32_t)) + 63u) & ~size_t(63u)
          : size_t(0);
      if (uses_dispatch_ptr && dispatch_offset + 64 > slots[slot].ib->size())
        throw std::runtime_error("dispatch record does not fit indirect buffer");
      const uint64_t dispatch_record =
          uses_dispatch_ptr ? slots[slot].ib->va + dispatch_offset : 0;
      auto packet = abi::dispatch_execution_packet(
          pm4_traits,
          {entry_point, slots[slot].kernarg->va, dispatch_record, kernel.rsrc1,
           kernel.rsrc2, kernel.rsrc3, lds_bytes, groups, threads});
      kernel_index = kernel_stamp_reserve();
      auto *commands = reinterpret_cast<uint32_t *>(slots[slot].ib->va);
      auto *end = commands;
      if (stamping) {
        const auto stamp = stamp_packet(stamp_address(stamp_index, stamp_field_start));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      if (dependency) {
        end = std::copy(wait.begin(), wait.end(), end);
        slots[slot].dependency = dependency;
        device->log(Action::wait_fence, dependency->address(), wait_value,
                    queue->id, completed);
        if (wait_stamp_dwords) {
          const auto stamp = stamp_packet(stamp_address(stamp_index, stamp_field_wait));
          end = std::copy(stamp.begin(), stamp.end(), end);
        }
      }
      if (kernel_index != SIZE_MAX) {
        const auto stamp =
            stamp_packet(kernel_stamp_address(kernel_index, kernel_field_start));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      end = std::copy(packet.begin(), packet.end(), end);
      if (kernel_index != SIZE_MAX) {
        const auto stamp =
            stamp_packet(kernel_stamp_address(kernel_index, kernel_field_end));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      if (stamping) {
        const auto stamp = stamp_packet(stamp_address(stamp_index, stamp_field_end));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      end = std::copy(signal.begin(), signal.end(), end);
      if (uses_dispatch_ptr)
        write_hsa_dispatch_record(
            reinterpret_cast<std::byte *>(slots[slot].ib->va) + dispatch_offset,
            groups, threads, lds_bytes, slots[slot].kernarg->va);
      device->recorder.add(device->info.gpu, device->info.arch, queue->id,
                           Action::dispatch, entry_point, fence, completed,
                           {slots[slot].kernarg->va, fence_address(), groups,
                            threads});
      publish(slot, uint32_t(end - commands), fence, stamp_index, deadline,
              dependency != nullptr);
      published = true;
      kernel_stamp_commit(kernel_index, fence, kernel.name);
      if (experiments.dependencies)
        dependency_stats.record(dependency
            ? detail::fence_boundary(dependency->owner, device->info.gpu, dependency->engine)
            : detail::Boundary{});
      next_fence = fence;
      return fence;
    } catch (...) {
      if (!published) {
        stamp_skip(stamp_index, fence);
        kernel_stamp_skip(kernel_index, fence);
        slots[slot].in_use = false;
        slots[slot].retirement = 0;
        slots[slot].dependency.reset();
        if (in_use_slots) --in_use_slots;
      }
      throw;
    }
  }
  uint64_t submit_control(std::span<const uint32_t> prefix,
                          std::chrono::milliseconds timeout,
                          const std::shared_ptr<detail::FenceState> &dependency = {},
                          uint32_t dependency_value = 0,
                          bool prefix_waits = false) {
    if (timeout.count() < 0)
      throw std::invalid_argument("negative timeout");
    if (next_fence == UINT32_MAX)
      throw std::runtime_error("fence counter exhausted");
    if (dependency && !dependency->control.accessible(device))
      throw std::invalid_argument("control dependency is outside this GPU VM");
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    flush_batch(deadline);
    const uint64_t fence = next_fence + 1;
    const size_t slot = acquire_slot(fence, deadline);
    const uint64_t stamp_index = stamp_reserve();
    const size_t stamping = stamp_index != SIZE_MAX ? stamp_dwords : 0;
    bool published = false;
    try {
      auto packet = abi::signal_packet(abi::pm4(device->info.arch),
                                       fence_address(), uint32_t(fence));
      std::array<uint32_t, 7> wait{};
      const size_t wait_dwords = dependency ? wait.size() : 0;
      // The wait stamp goes after the WAIT_REG_MEM packet, whichever of the two
      // shapes the wait has: a dependency fence, or a wait packet passed as the
      // prefix (submit_wait32). An empty control publication that waits on a
      // fence is the clearest case: its executing interval is ~0 and the wait
      // is the whole publication, which the old single-interval reading
      // reported as busy time.
      const bool waits = dependency != nullptr || prefix_waits;
      const size_t wait_stamp_dwords = waits ? stamping : 0;
      const size_t total_dwords = stamping + wait_dwords + prefix.size() +
                                  wait_stamp_dwords + stamping + packet.size();
      if (total_dwords > size_t(1024))
        throw std::invalid_argument("control packet exceeds indirect buffer");
      auto *commands = reinterpret_cast<uint32_t *>(slots[slot].ib->va);
      auto *end = commands;
      if (stamping) {
        const auto stamp = stamp_packet(stamp_address(stamp_index, stamp_field_start));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      if (dependency) {
        wait = abi::wait_memory_packet(dependency->address(), dependency_value);
        end = std::copy(wait.begin(), wait.end(), end);
        slots[slot].dependency = dependency;
        device->log(Action::wait_fence, dependency->address(), dependency_value,
                    queue->id, completed);
      }
      end = std::copy(prefix.begin(), prefix.end(), end);
      if (wait_stamp_dwords) {
        const auto stamp = stamp_packet(stamp_address(stamp_index, stamp_field_wait));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      if (stamping) {
        const auto stamp = stamp_packet(stamp_address(stamp_index, stamp_field_end));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      end = std::copy(packet.begin(), packet.end(), end);
      publish(slot, uint32_t(end - commands), fence, stamp_index, deadline,
              waits);
      published = true;
      next_fence = fence;
      return fence;
    } catch (...) {
      if (!published) {
        stamp_skip(stamp_index, fence);
        slots[slot].in_use = false;
        slots[slot].retirement = 0;
        slots[slot].dependency.reset();
        if (in_use_slots) --in_use_slots;
      }
      throw;
    }
  }
  uint64_t submit_only_signal(std::chrono::milliseconds timeout) {
    return submit_control({}, timeout);
  }
  // Raw PM4 publication for the kernel-boundary probe. The caller owns every
  // packet in `commands` except the completion signal, which is appended here
  // so the publication retires normally and, with UKA_NATIVE_GPU_TS on, the
  // GPU clock brackets the whole stream in one interval.
  uint64_t submit_probe_ib(std::span<const uint32_t> commands,
                           std::chrono::milliseconds timeout) {
    if (timeout.count() < 0)
      throw std::invalid_argument("negative timeout");
    if (next_fence == UINT32_MAX)
      throw std::runtime_error("fence counter exhausted");
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    flush_batch(deadline);
    const uint64_t fence = next_fence + 1;
    const size_t slot = acquire_slot(fence, deadline);
    const uint64_t stamp_index = stamp_reserve();
    const size_t stamping = stamp_index != SIZE_MAX ? stamp_dwords : 0;
    const auto pm4_traits =
        submission_pm4(device->info.arch, experiments.cache_mode);
    const auto signal = abi::completion_signal_packet(
        pm4_traits, fence_address(), uint32_t(fence));
    ensure_probe_ib(stamping + commands.size() + stamping + signal.size());
    bool published = false;
    try {
      auto *begin = reinterpret_cast<uint32_t *>(probe_ib->va);
      auto *end = begin;
      if (stamping) {
        const auto stamp =
            stamp_packet(stamp_address(stamp_index, stamp_field_start));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      end = std::copy(commands.begin(), commands.end(), end);
      if (stamping) {
        const auto stamp =
            stamp_packet(stamp_address(stamp_index, stamp_field_end));
        end = std::copy(stamp.begin(), stamp.end(), end);
      }
      end = std::copy(signal.begin(), signal.end(), end);
      publish_indirect(probe_ib->va, uint32_t(end - begin), fence, stamp_index,
                       deadline);
      published = true;
      next_fence = fence;
      return fence;
    } catch (...) {
      if (!published) {
        stamp_skip(stamp_index, fence);
        slots[slot].in_use = false;
        slots[slot].retirement = 0;
        slots[slot].dependency.reset();
        if (in_use_slots) --in_use_slots;
      }
      throw;
    }
  }
  QueueStats snapshot() const {
    const auto to_ns = [this](uint64_t ticks) {
      return clock_ticks_per_ns() > 0
                 ? uint64_t(double(ticks) / clock_ticks_per_ns())
                 : uint64_t(0);
    };
    return {.write_pointer = write,
            .submitted = submitted_count,
            .completed = completed,
            .last_published = next_fence,
            .read_pointer = read_pointer(),
            .ring_waits = ring_wait_count,
            .slot_waits = slot_wait_count,
            .ring_dwords = ring_dwords,
            .publication_dwords = publication_dwords,
            .gpu = device->info.gpu,
            .arch = device->info.arch,
            .queue = queue->id,
            .slot_count = slots.size(),
            .slots_in_use = slots_in_use(),
            .host_waits = host_wait_count,
            .host_wait_ns = host_wait_ns,
            .ib_replays = ib_replays,
            .ib_builds = ib_builds,
            .empty_submits = empty_submit_count,
            .gpu_idle_ns = to_ns(gpu_idle_ticks),
            .gpu_idle_max_ns = to_ns(gpu_idle_max_ticks),
            .gpu_busy_ns = to_ns(gpu_busy_ticks),
            .gpu_wait_ns = to_ns(gpu_wait_ticks),
            .gpu_wait_max_ns = to_ns(gpu_wait_max_ticks),
            .gpu_gaps = gpu_gaps,
            .gpu_stamp_errors = gpu_stamp_errors,
            .gpu_clock_hz = stamp_clock_hz,
            .gpu_stamp_dropped = gpu_stamp_dropped,
            .gpu_stamp_entries = stamp_entries,
            .gpu_stamp_written = stamp_write,
            .gpu_stamp_read = stamp_read,
            .gpu_stamp_skipped = gpu_stamp_skipped,
            .dependencies = dependency_stats};
  }
};

NativeQueue::NativeQueue(const NativeDevice &device, size_t slot_count,
                         uint32_t ring_dwords, uint32_t publication_dwords,
                         const NativeDevice *fence_peer)
    : impl(std::make_unique<Impl>(device.impl, slot_count, ring_dwords,
                                  publication_dwords,
                                  fence_peer ? fence_peer->impl : nullptr)) {}
NativeQueue::~NativeQueue() = default;
uint64_t NativeQueue::submit_probe_ib(std::span<const uint32_t> commands,
                                     std::chrono::milliseconds timeout) {
  return impl->submit_probe_ib(commands, timeout);
}
uint64_t NativeQueue::poll_completed() {
  impl->update_completed();
  return impl->completed;
}
void NativeQueue::flush(std::chrono::milliseconds timeout) {
  if (timeout.count() < 0)
    throw std::invalid_argument("negative timeout");
  impl->flush_batch(std::chrono::steady_clock::now() + timeout);
}
uint64_t NativeQueue::submit(const KernelImage &kernel,
                             std::span<const uint64_t> arguments,
                             std::array<uint32_t, 3> groups,
                             std::array<uint32_t, 3> threads,
                             std::chrono::milliseconds timeout) {
  return impl->submit_kernel(kernel, std::as_bytes(arguments), groups, threads,
                             timeout, true);
}
bool NativeQueue::tracks_dependencies() const {
  return impl->experiments.dependencies;
}
uint64_t NativeQueue::submit_bytes(const KernelImage &kernel,
                                   std::span<const std::byte> arguments,
                                   std::array<uint32_t, 3> groups,
                                   std::array<uint32_t, 3> threads,
                                   std::chrono::milliseconds timeout,
                                   uint32_t dynamic_lds,
                                   std::span<const detail::Region> regions) {
  return impl->submit_kernel(kernel, arguments, groups, threads, timeout, false,
                             {}, 0, dynamic_lds, regions);
}
NativeFence NativeQueue::published_fence(uint64_t fence) {
  impl->flush_batch(std::chrono::steady_clock::now() + std::chrono::milliseconds(5000));
  if (!fence || fence > impl->next_fence)
    throw std::invalid_argument("compute fence has not been published");
  return NativeFence(impl->timeline, uint32_t(fence));
}
uint64_t NativeQueue::submit_after(const NativeFence &dependency,
                                  const KernelImage &kernel,
                                  std::span<const uint64_t> arguments,
                                  std::array<uint32_t, 3> groups,
                                  std::array<uint32_t, 3> threads,
                                  std::chrono::milliseconds timeout) {
  if (!dependency.state)
    throw std::invalid_argument("missing compute dependency");
  return impl->submit_kernel(kernel, std::as_bytes(arguments), groups, threads,
                             timeout, true, dependency.state, dependency.generation);
}
uint64_t NativeQueue::submit_after_bytes(const NativeFence &dependency,
                                         const KernelImage &kernel,
                                         std::span<const std::byte> arguments,
                                         std::array<uint32_t, 3> groups,
                                         std::array<uint32_t, 3> threads,
                                         std::chrono::milliseconds timeout) {
  if (!dependency.state)
    throw std::invalid_argument("missing compute dependency");
  return impl->submit_kernel(kernel, arguments, groups, threads, timeout, false,
                             dependency.state, dependency.generation);
}
uint64_t NativeQueue::submit_signal(std::chrono::milliseconds timeout) {
  return impl->submit_only_signal(timeout);
}
uint64_t NativeQueue::submit_write32(uint64_t address, uint32_t value,
                                     std::chrono::milliseconds timeout) {
  const auto packet = abi::write_memory_packet(address, value);
  return impl->submit_control(packet, timeout);
}
uint64_t NativeQueue::submit_wait32(uint64_t address, uint32_t value,
                                    uint32_t function, uint32_t mask,
                                    std::chrono::milliseconds timeout) {
  const auto packet = abi::wait_memory_packet(address, value, function, mask);
  return impl->submit_control(packet, timeout, {}, 0, true);
}
uint64_t NativeQueue::submit_wait(const NativeFence &dependency,
                                  std::chrono::milliseconds timeout) {
  if (!dependency.state)
    throw std::invalid_argument("missing compute dependency");
  return impl->submit_control({}, timeout, dependency.state, dependency.generation);
}
void NativeQueue::wait(uint64_t fence, std::chrono::milliseconds timeout) {
  if (timeout.count() < 0)
    throw std::invalid_argument("negative timeout");
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  impl->flush_batch(deadline);
  impl->wait_until(fence, deadline);
}
void NativeQueue::wait_idle(std::chrono::milliseconds timeout) {
  wait(impl->next_fence, timeout);
}
QueueStats NativeQueue::stats() const {
  impl->update_completed();
  return impl->snapshot();
}
std::vector<GpuInterval> NativeQueue::gpu_intervals() const {
  impl->update_completed();
  impl->read_stamps();
  std::vector<GpuInterval> result;
  result.reserve(impl->intervals.size());
  const double rate = impl->clock_ticks_per_ns();
  if (rate <= 0.0) return result;
  for (const auto &[begin, end] : impl->intervals) {
    GpuInterval interval;
    interval.start_ns =
        uint64_t(double(int64_t(begin) + impl->stamp_offset_ticks) / rate);
    interval.end_ns =
        uint64_t(double(int64_t(end) + impl->stamp_offset_ticks) / rate);
    if (interval.end_ns < interval.start_ns) continue;
    result.push_back(interval);
  }
  return result;
}
std::vector<KernelTiming> NativeQueue::kernel_timings() const {
  impl->update_completed();
  impl->read_kernel_stamps();
  std::vector<KernelTiming> result;
  result.swap(impl->kernel_collected);
  return result;
}
void NativeQueue::reset_gpu_ts() {
  // Only the accumulators restart: the stamp table and its monotonic counter
  // keep running, so a window that starts between a publication's start and end
  // stamp cannot make the next gap look like idle from before the window. The
  // previous end stamp is dropped instead, because the gap that spans the reset
  // is the host's own window boundary, not a queue idle.
  //
  // Publications that were still in the table are dropped with it: every entry
  // below stamp_write was published before the window opened, and reading one
  // later would put an interval from the weight load inside a decode window.
  impl->stamp_read = impl->stamp_write;
  impl->gpu_idle_ticks = 0;
  impl->gpu_idle_max_ticks = 0;
  impl->gpu_busy_ticks = 0;
  impl->gpu_wait_ticks = 0;
  impl->gpu_wait_max_ticks = 0;
  impl->gpu_gaps = 0;
  impl->gpu_stamp_errors = 0;
  impl->gpu_stamp_dropped = 0;
  impl->gpu_stamp_skipped = 0;
  impl->intervals.clear();
  impl->stamp_have_prev = false;
  // The per-dispatch table restarts with the window: an entry published before
  // the window opened must not land inside it.
  impl->kernel_read = impl->kernel_write;
  impl->kernel_collected.clear();
  impl->kernel_dropped = 0;
  impl->kernel_stamp_errors = 0;
}
GpuWindow merge_gpu_intervals(std::span<const GpuInterval> intervals,
                              uint64_t floor_ns) {
  GpuWindow window;
  window.intervals = intervals.size();
  std::vector<GpuInterval> sorted;
  sorted.reserve(intervals.size());
  for (const auto &interval : intervals)
    if (interval.end_ns > interval.start_ns) sorted.push_back(interval);
  if (sorted.empty())
    return window;
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    return a.start_ns != b.start_ns ? a.start_ns < b.start_ns
                                    : a.end_ns < b.end_ns;
  });
  // Union: busy time is the covered length, and an uncovered stretch only
  // counts when every queue is between intervals. Summing the per-queue idle
  // figures would count the same wall time once per overlapping queue, which is
  // exactly the number a GPU-originated launch cannot recover.
  std::vector<uint64_t> gaps;
  window.start_ns = sorted.front().start_ns;
  uint64_t covered_from = sorted.front().start_ns;
  uint64_t covered_to = sorted.front().end_ns;
  for (size_t i = 1; i < sorted.size(); ++i) {
    const auto &interval = sorted[i];
    if (interval.start_ns > covered_to) {
      gaps.push_back(interval.start_ns - covered_to);
      window.busy_ns += covered_to - covered_from;
      covered_from = interval.start_ns;
      covered_to = interval.end_ns;
    } else if (interval.end_ns > covered_to) {
      covered_to = interval.end_ns;
    }
  }
  window.busy_ns += covered_to - covered_from;
  window.end_ns = covered_to;
  window.idle_ns = (window.end_ns - window.start_ns) - window.busy_ns;
  window.gaps = gaps.size();
  if (gaps.empty())
    return window;
  std::sort(gaps.begin(), gaps.end());
  const auto percentile = [&gaps](size_t percent) {
    return gaps[(gaps.size() - 1) * percent / 100];
  };
  window.min_gap_ns = gaps.front();
  window.p1_gap_ns = percentile(1);
  window.p5_gap_ns = percentile(5);
  window.median_gap_ns = gaps[gaps.size() / 2];
  // A gap shorter than the floor is the hardware's own submission interval,
  // not an opportunity: no launch mechanism, host- or device-originated, can
  // put work into it. Only the excess is recoverable idle.
  for (const auto gap : gaps)
    if (gap > floor_ns) window.recoverable_ns += gap - floor_ns;
  return window;
}

void NativeQueue::align_clock(uint64_t reference_ticks, uint64_t own_ticks,
                              double ticks_per_ns) {
  if (!impl->stamps || ticks_per_ns <= 0.0) return;
  impl->stamp_offset_ticks = int64_t(reference_ticks) - int64_t(own_ticks);
  impl->aligned_ticks_per_ns = ticks_per_ns;
}
uint64_t NativeQueue::probe_gpu_clock() { return impl->publish_clock_probe(); }
uint64_t NativeQueue::probe_gpu_clock_hz() const { return impl->stamp_clock_hz; }
RingProbeView NativeQueue::probe_ring() const {
  RingProbeView view;
  view.ring_va = impl->ring->va;
  view.wptr_va = impl->timeline->control.va + 56;
  view.rptr_va = impl->timeline->control.va + 128;
  view.fence_va = impl->fence_address();
  view.write = impl->write;
  view.host = reinterpret_cast<const uint32_t *>(impl->ring->cpu().data());
  view.ring_dwords = impl->ring_dwords;
  view.publication_dwords = impl->publication_dwords;
  view.gpu = impl->device->info.gpu;
  view.arch = impl->device->info.arch;
  view.queue = impl->queue->id;
  return view;
}
uint64_t NativeQueue::probe_control_wptr() {
  return impl->write_pointer();
}
uint64_t NativeQueue::probe_ib_va() const {
  return impl->probe_ib ? impl->probe_ib->va : 0;
}
uint64_t NativeQueue::probe_code_entry(const KernelImage &kernel) {
  return impl->code_for(kernel).memory->va + kernel.entry;
}
uint64_t NativeQueue::image_va(const KernelImage &kernel) {
  return impl->code_for(kernel).memory->va;
}
uint64_t NativeQueue::submit_write_bytes(uint64_t address,
                                        std::span<const std::byte> bytes,
                                        std::chrono::milliseconds timeout) {
  if (address == 0 || address % 4 || bytes.empty() || bytes.size() % 4)
    throw std::invalid_argument("bad write block");
  std::vector<uint32_t> values(bytes.size() / 4);
  std::memcpy(values.data(), bytes.data(), bytes.size());
  const auto packet = abi::write_memory_block_packet(address, values);
  return impl->submit_control(packet, timeout);
}
uint64_t NativeQueue::probe_ring_doorbell() {
  if (!impl->doorbell)
    throw std::runtime_error("queue has no doorbell mapping");
  const uint64_t position = impl->write_pointer();
  impl->doorbell->ring(position);
  return position;
}
uint64_t NativeQueue::probe_gpu_doorbell() {
  if (!impl->gpu_doorbell)
    impl->gpu_doorbell.emplace(impl->device, impl->queue->id,
                               impl->doorbell_mmap_offset);
  return impl->gpu_doorbell->va;
}
uint64_t NativeQueue::probe_doorbell_offset() const {
  return impl->doorbell_offset;
}
uint64_t NativeQueue::probe_doorbell_mmap_offset() const {
  return impl->gpu_doorbell ? impl->gpu_doorbell->mmap_offset : 0;
}
bool NativeQueue::probe_doorbell_cpu_from_bo() const {
  return impl->gpu_doorbell && impl->gpu_doorbell->cpu_from_bo;
}
bool NativeQueue::probe_ring_gpu_doorbell(uint64_t value) {
  if (!impl->gpu_doorbell || !impl->gpu_doorbell->cpu)
    return false;
  *reinterpret_cast<volatile uint64_t *>(
      uint64_t(impl->gpu_doorbell->cpu) + impl->doorbell_offset) = value;
  return true;
}
void NativeQueue::probe_reserve_fence(uint64_t fence) {
  if (fence > impl->next_fence)
    impl->next_fence = fence;
}
void NativeQueue::probe_poll_exceptions() { impl->poll_exceptions(); }
void NativeQueue::probe_sync_write() { impl->write = impl->write_pointer(); }
uint64_t NativeQueue::last_submitted() const { return impl->next_fence; }

struct NativeSdmaQueue::Impl {
  struct Pending {
    uint32_t generation;
    std::shared_ptr<detail::AllocationImpl> source, destination;
    std::shared_ptr<detail::FenceState> dependency;
  };
  std::shared_ptr<detail::DeviceImpl> device;
  uint32_t capacity;
  std::unique_ptr<Memory> ring;
  std::shared_ptr<detail::FenceState> timeline;
  std::deque<Pending> pending;
  std::optional<DoorbellMapping> doorbell;
  std::optional<ExceptionEvent> fault, hardware;
  std::optional<QueueHandle> queue;
  uint64_t write_bytes = 0;
  uint32_t submitted = 0, completed = 0;
  // GPU-timestamp probe for the copy engine, enabled by the overlay mode
  // (UKA_NATIVE_GPU_TS_INTERVALS). An SDMA publication is
  // [start][POLL_REGMEM][wait_end][flush][copies][end][fence], so the same
  // three numbers come out of it as out of a compute publication. Entries are
  // three 64-bit words: start, wait_end, end.
  const bool gpu_ts = intervals_enabled();
  std::unique_ptr<Memory> stamps;
  std::vector<uint32_t> stamp_generation;
  std::vector<uint8_t> stamp_wait;
  size_t stamp_entries = 0;
  uint64_t stamp_write = 0, stamp_read = 0;
  uint64_t stamp_clock_hz = 0;
  double stamp_ticks_per_ns = 0.0;
  bool stamp_calibrating = false;
  // Offset into the device's compute-clock epoch, and the rate both queues use
  // once the shim has aligned them. Without an alignment the raw global counter
  // is used as-is, which is right for one queue and wrong to merge with a
  // compute queue.
  bool clock_aligned = false;
  int64_t stamp_offset_ticks = 0;
  double aligned_ticks_per_ns = 0.0;
  double clock_ticks_per_ns() const {
    return aligned_ticks_per_ns > 0 ? aligned_ticks_per_ns : stamp_ticks_per_ns;
  }
  uint64_t to_ns(int64_t ticks) const {
    const double rate = clock_ticks_per_ns();
    if (rate <= 0 || ticks <= 0) return 0;
    return uint64_t(double(ticks) / rate);
  }
  uint64_t gpu_busy_ticks = 0, gpu_wait_ticks = 0;
  uint64_t gpu_stamp_errors = 0, gpu_stamp_dropped = 0;
  std::vector<std::pair<uint64_t, uint64_t>> intervals;

  Impl(std::shared_ptr<detail::DeviceImpl> owner,
       const std::shared_ptr<detail::DeviceImpl> &peer, uint32_t dwords)
      : device(std::move(owner)), capacity(dwords) {
    if (!std::has_single_bit(capacity) || capacity < 1024 || capacity > (1u << 20))
      throw std::invalid_argument("unsupported SDMA ring geometry");
    ring = std::make_unique<Memory>(device, capacity * 4u,
                                    host_domain(*device), true, 0);
    timeline = std::make_shared<detail::FenceState>(device, peer, detail::Producer::sdma);
    kfd_ioctl_create_queue_args args{};
    args.gpu_id = device->info.gpu;
    args.ring_base_address = ring->va;
    args.ring_size = capacity * 4u;
    args.queue_type = KFD_IOC_QUEUE_TYPE_SDMA;
    args.queue_percentage = 100;
    args.queue_priority = 7;
    args.read_pointer_address = timeline->control.va + 128;
    args.write_pointer_address = timeline->control.va + 56;
    queue.emplace(device, args);
    ring->set_queue(queue->id);
    timeline->control.set_queue(queue->id);
    fault.emplace(device, queue->id, KFD_IOC_EVENT_MEMORY);
    hardware.emplace(device, queue->id, KFD_IOC_EVENT_HW_EXCEPTION);
    doorbell.emplace(device->kfd.fd, args.doorbell_offset);
    if (gpu_ts) calibrate_gpu_clock();
  }

  static constexpr size_t stamp_words = 3;
  static constexpr size_t stamp_field_start = 0;
  static constexpr size_t stamp_field_wait = 1;
  static constexpr size_t stamp_field_end = 2;
  uint64_t stamp_address(uint64_t index, size_t field) const {
    return stamps->va + (index % stamp_entries) * (stamp_words * 8) + field * 8;
  }
  void allocate_stamps() {
    if (stamps) return;
    stamp_entries = intervals_enabled() ? kOverlayStampEntries : 64;
    if (const char *env = std::getenv("UKA_NATIVE_GPU_TS_ENTRIES")) {
      const auto requested = strtoull(env, nullptr, 10);
      if (requested >= 64)
        stamp_entries = std::min<size_t>(size_t(requested), kMaxStampEntries);
    }
    stamps = std::make_unique<Memory>(device, stamp_entries * stamp_words * 8,
                                      host_domain(*device), false, queue->id);
    stamp_generation.assign(stamp_entries, 0);
    stamp_wait.assign(stamp_entries, 0);
    std::memset(stamps->cpu().data(), 0, stamps->size());
  }
  // Publishes `packets` followed by the completion fence, waits for the fence,
  // and returns. Only the calibration uses the blocking form.
  void publish_and_wait(std::vector<uint32_t> packets,
                        std::chrono::milliseconds timeout) {
    const uint32_t generation = submitted + 1;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
      retire();
      const auto plan = plan_sdma_publication(write_bytes, read_pointer(),
                                             uint32_t(packets.size()), capacity);
      if (plan) {
        write_sdma_ring({reinterpret_cast<uint32_t *>(ring->va), capacity},
                        packets, *plan);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        write_bytes = plan->next_bytes;
        *reinterpret_cast<volatile uint64_t *>(timeline->control.va + 56) =
            write_bytes;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        doorbell->ring(write_bytes);
        submitted = generation;
        break;
      }
      wait_step(generation, deadline);
    }
    while (completed < generation) {
      retire();
      if (completed >= generation) break;
      wait_step(generation, deadline);
    }
  }
  // One publication whose only packets are a clock write and the fence. Used by
  // the rate calibration, so the stamp machinery is bypassed.
  uint64_t publish_clock_probe() {
    allocate_stamps();
    const uint64_t index = stamp_write;
    std::vector<uint32_t> packets;
    const auto stamp = abi::sdma::timestamp(stamp_address(index, stamp_field_end));
    packets.insert(packets.end(), stamp.begin(), stamp.end());
    const auto fence = abi::sdma::fence(timeline->address(), submitted + 1);
    packets.insert(packets.end(), fence.begin(), fence.end());
    const bool previous = stamp_calibrating;
    stamp_calibrating = true;
    try {
      publish_and_wait(std::move(packets), std::chrono::milliseconds(5000));
    } catch (...) {
      stamp_calibrating = previous;
      throw;
    }
    stamp_calibrating = previous;
    return *reinterpret_cast<const volatile uint64_t *>(
        stamps->cpu().data() +
        (index % stamp_entries) * (stamp_words * 8) + stamp_field_end * 8);
  }
  // The copy engine's clock is the same counter the compute queues stamp with
  // (the probe checks the two against each other), but the rate is measured per
  // queue rather than assumed: SDMA_OP_TIMESTAMP GET_GLOBAL is a hardware
  // packet the kernel driver does not use, so nothing guarantees the units.
  void calibrate_gpu_clock() {
    allocate_stamps();
    using Clock = std::chrono::steady_clock;
    (void)publish_clock_probe();
    const uint64_t first = publish_clock_probe();
    const auto first_at = Clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const uint64_t second = publish_clock_probe();
    const auto second_at = Clock::now();
    const auto window_ns = uint64_t(std::chrono::duration_cast<
        std::chrono::nanoseconds>(second_at - first_at).count());
    if (second <= first || window_ns == 0) {
      std::fprintf(stderr,
                   "[native-gpu-ts-sdma] gpu=%u queue=%u clock write did not "
                   "advance (first=%llu second=%llu); SDMA intervals disabled\n",
                   device->info.gpu, queue->id, (unsigned long long)first,
                   (unsigned long long)second);
      stamps.reset();
      stamp_generation.clear();
      stamp_wait.clear();
      stamp_entries = 0;
      return;
    }
    stamp_clock_hz = uint64_t((second - first) / double(window_ns) * 1e9);
    stamp_ticks_per_ns = double(second - first) / double(window_ns);
    std::fprintf(stderr,
                 "[native-gpu-ts-sdma] gpu=%u queue=%u clock=%.3f MHz "
                 "kind=sdma-get-global window_ms=%.3f\n",
                 device->info.gpu, queue->id, double(stamp_clock_hz) / 1e6,
                 double(window_ns) / 1e6);
  }
  void read_stamps() {
    if (!stamps) return;
    const auto *words =
        reinterpret_cast<const volatile uint64_t *>(stamps->cpu().data());
    while (stamp_read != stamp_write) {
      const size_t slot = stamp_read % stamp_entries;
      if (stamp_generation[slot] > completed) break;
      const uint64_t start = words[slot * stamp_words + stamp_field_start];
      const bool has_wait = stamp_wait[slot] != 0;
      const uint64_t wait_end =
          has_wait ? words[slot * stamp_words + stamp_field_wait] : 0;
      const uint64_t end = words[slot * stamp_words + stamp_field_end];
      ++stamp_read;
      const uint64_t begin = has_wait ? wait_end : start;
      if (!start || !end || end < start || (has_wait && !wait_end) ||
          end < begin) {
        ++gpu_stamp_errors;
        continue;
      }
      if (has_wait) gpu_wait_ticks += wait_end - start;
      gpu_busy_ticks += end - begin;
      intervals.emplace_back(begin, end);
    }
  }
  uint64_t reserve_stamp() {
    if (!gpu_ts || stamp_calibrating || !stamps) return SIZE_MAX;
    if (stamp_write - stamp_read >= stamp_entries) {
      retire();
      if (stamp_write - stamp_read >= stamp_entries) {
        ++gpu_stamp_dropped;
        return SIZE_MAX;
      }
    }
    return stamp_write;
  }
  void commit_stamp(uint64_t index, uint32_t generation, bool has_wait) {
    if (index == SIZE_MAX || index != stamp_write) return;
    stamp_generation[index % stamp_entries] = generation;
    stamp_wait[index % stamp_entries] = has_wait ? 1 : 0;
    ++stamp_write;
  }

  uint64_t read_pointer() const {
    return *reinterpret_cast<volatile uint64_t *>(timeline->control.va + 128);
  }

  void retire() {
    const auto observed = timeline->word();
    if (observed <= completed)
      return;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    completed = observed;
    while (!pending.empty() && pending.front().generation <= completed)
      pending.pop_front();
    read_stamps();
    device->log(Action::complete, timeline->address(), observed, queue->id,
                completed);
  }

  void wait_step(uint32_t target, std::chrono::steady_clock::time_point deadline) {
    fault->poll();
    hardware->poll();
    if (std::chrono::steady_clock::now() >= deadline)
      throw QueueTimeout(target, completed, write_bytes, read_pointer());
    std::this_thread::yield();
  }

  NativeFence copy(const std::shared_ptr<detail::AllocationImpl> &source,
                   size_t source_offset,
                   const std::shared_ptr<detail::AllocationImpl> &destination,
                   size_t destination_offset, size_t bytes,
                   const NativeFence &dependency,
                   std::chrono::milliseconds timeout) {
    const auto &src = allocation_memory(source);
    const auto &dst = allocation_memory(destination);
    if (timeout.count() < 0 || source_offset > src.size() ||
        destination_offset > dst.size() || bytes > src.size() - source_offset ||
        bytes > dst.size() - destination_offset ||
        src.va + source_offset == dst.va + destination_offset ||
        !src.accessible(device) || !dst.accessible(device))
      throw std::invalid_argument("invalid SDMA copy buffers or timeout");
    if (dependency.state && !dependency.state->control.accessible(device))
      throw std::invalid_argument("SDMA fence is outside this GPU VM");
    if (submitted == UINT32_MAX)
      throw std::overflow_error("SDMA fence counter exhausted");
    const uint32_t generation = submitted + 1;
    const uint64_t wait_address = dependency.state ? dependency.state->address() : 0;
    const uint64_t stamp_index = reserve_stamp();
    SdmaStampPlan stamps_plan;
    if (stamp_index != SIZE_MAX) {
      stamps_plan.start = stamp_address(stamp_index, stamp_field_start);
      stamps_plan.wait_end = stamp_address(stamp_index, stamp_field_wait);
      stamps_plan.end = stamp_address(stamp_index, stamp_field_end);
    }
    if (sdma_copy_dwords(bytes, wait_address != 0, stamp_index != SIZE_MAX) >
        capacity / 2)
      throw std::invalid_argument("SDMA submission exceeds ring capacity");
    const auto packets = sdma_copy_commands(src.va + source_offset,
                                           dst.va + destination_offset, bytes,
                                           timeline->address(), generation,
                                           wait_address, dependency.value(),
                                           device->info.arch == 120001,
                                           stamps_plan);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    retire();
    auto plan = plan_sdma_publication(write_bytes, read_pointer(),
                                      uint32_t(packets.size()), capacity);
    while (!plan) {
      wait_step(generation, deadline);
      retire();
      plan = plan_sdma_publication(write_bytes, read_pointer(),
                                   uint32_t(packets.size()), capacity);
    }
    pending.push_back({generation, source, destination, dependency.state});
    write_sdma_ring({reinterpret_cast<uint32_t *>(ring->va), capacity},
                    packets, *plan);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    write_bytes = plan->next_bytes;
    *reinterpret_cast<volatile uint64_t *>(timeline->control.va + 56) = write_bytes;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    doorbell->ring(write_bytes);
    submitted = generation;
    // The wait word is only written when the publication has a POLL_REGMEM
    // packet; the host records which shape it was so a stale word from the
    // slot's previous occupant is never read as this publication's wait.
    commit_stamp(stamp_index, generation, wait_address != 0);
    if (wait_address)
      device->log(Action::wait_fence, wait_address, dependency.value(),
                  queue->id, completed);
    device->log(Action::sdma_copy, dst.va + destination_offset, bytes, queue->id,
                completed);
    device->log(Action::sdma_signal, timeline->address(), generation, queue->id,
                completed);
    device->log(Action::submit, ring->va, write_bytes, queue->id, completed);
    return NativeFence(timeline, generation);
  }
};

NativeSdmaQueue::NativeSdmaQueue(const NativeDevice &device,
                                 const NativeDevice *peer, uint32_t dwords)
    : impl(std::make_unique<Impl>(device.impl, peer ? peer->impl : nullptr, dwords)) {
}
NativeSdmaQueue::~NativeSdmaQueue() = default;

NativeFence NativeSdmaQueue::copy(const NativeAllocation &source,
                                 const NativeAllocation &destination,
                                 size_t bytes, const NativeFence &dependency,
                                 std::chrono::milliseconds timeout) {
  return impl->copy(source.impl, 0, destination.impl, 0, bytes, dependency,
                    timeout);
}

NativeFence NativeSdmaQueue::copy(const NativeAllocation &source,
                                 size_t source_offset,
                                 const NativeAllocation &destination,
                                 size_t destination_offset, size_t bytes,
                                 const NativeFence &dependency,
                                 std::chrono::milliseconds timeout) {
  return impl->copy(source.impl, source_offset, destination.impl,
                    destination_offset, bytes, dependency, timeout);
}

bool NativeSdmaQueue::complete(const NativeFence &fence) {
  if (!fence.state)
    return true;
  if (fence.state != impl->timeline)
    return fence.ready();
  impl->retire();
  return impl->completed >= fence.value();
}

bool NativeSdmaQueue::owns(const NativeFence &fence) const {
  return fence.state && fence.state == impl->timeline;
}
SdmaQueueStats NativeSdmaQueue::stats() const {
  impl->retire();
  SdmaQueueStats stats;
  stats.submitted = impl->submitted;
  stats.completed = impl->completed;
  stats.queue = impl->queue ? impl->queue->id : 0;
  stats.gpu = impl->device->info.gpu;
  stats.gpu_clock_hz = impl->stamp_clock_hz;
  stats.gpu_stamp_errors = impl->gpu_stamp_errors;
  stats.gpu_stamp_dropped = impl->gpu_stamp_dropped;
  stats.gpu_stamp_entries = impl->stamp_entries;
  stats.gpu_busy_ns = impl->to_ns(int64_t(impl->gpu_busy_ticks));
  stats.gpu_wait_ns = impl->to_ns(int64_t(impl->gpu_wait_ticks));
  stats.clock_aligned = impl->clock_aligned;
  return stats;
}
void NativeSdmaQueue::align_clock(uint64_t reference_ticks, uint64_t own_ticks,
                                  double ticks_per_ns) {
  if (!impl->stamps || ticks_per_ns <= 0.0) return;
  impl->stamp_offset_ticks = int64_t(reference_ticks) - int64_t(own_ticks);
  impl->aligned_ticks_per_ns = ticks_per_ns;
  impl->clock_aligned = true;
}

std::vector<GpuInterval> NativeSdmaQueue::gpu_intervals() const {
  impl->retire();
  std::vector<GpuInterval> result;
  result.reserve(impl->intervals.size());
  if (impl->clock_ticks_per_ns() <= 0.0) return result;
  for (const auto &[begin, end] : impl->intervals) {
    GpuInterval interval;
    interval.start_ns = impl->to_ns(int64_t(begin) + impl->stamp_offset_ticks);
    interval.end_ns = impl->to_ns(int64_t(end) + impl->stamp_offset_ticks);
    if (interval.end_ns < interval.start_ns) continue;
    result.push_back(interval);
  }
  return result;
}
uint64_t NativeSdmaQueue::probe_gpu_clock() {
  return impl->publish_clock_probe();
}
void NativeSdmaQueue::reset_gpu_ts() {
  // Same rule as the compute queue: an entry published before the window opened
  // is not part of the window, so it is dropped rather than read later.
  impl->stamp_read = impl->stamp_write;
  impl->gpu_busy_ticks = 0;
  impl->gpu_wait_ticks = 0;
  impl->gpu_stamp_errors = 0;
  impl->gpu_stamp_dropped = 0;
  impl->intervals.clear();
}

void NativeSdmaQueue::wait(const NativeFence &fence,
                           std::chrono::milliseconds timeout) {
  if (timeout.count() < 0 || fence.state != impl->timeline || !fence.generation)
    throw std::invalid_argument("invalid SDMA completion fence or timeout");
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  for (;;) {
    impl->retire();
    if (impl->completed >= fence.generation)
      return;
    impl->wait_step(fence.generation, deadline);
  }
}

namespace {
void validate_dimensions(const KernelImage &kernel, abi::Dimensions groups,
                         abi::Dimensions threads) {
  const auto max_workgroup = std::min(1024u, kernel.max_workgroup);
  uint32_t workgroup = 1;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!threads[i] || threads[i] > max_workgroup / workgroup || !groups[i] ||
        groups[i] > UINT32_MAX / threads[i])
      throw std::invalid_argument("invalid dispatch dimensions");
    workgroup *= threads[i];
  }
}
void validate_common_kernel(const KernelImage &kernel) {
  auto reject = [&](const char *reason) {
    throw std::invalid_argument("unsupported PM4 kernel ABI: " +
                                (kernel.name.empty() ? std::string("<unknown>") : kernel.name) +
                                ": " + reason);
  };
  if (!std::has_single_bit(kernel.kernarg_alignment) ||
      kernel.kernarg_alignment > 4096)
    reject("kernarg alignment");
  if (kernel.properties != 0x408 && kernel.properties != 0x40a)
    reject("kernel-code properties");
  const uint32_t user_sgprs = (kernel.rsrc2 >> 1) & 31;
  if (user_sgprs != ((kernel.properties & 0x2u) ? 4u : 2u))
    reject("user SGPR count");
  if (!kernel.image || kernel.entry >= kernel.image->size() || kernel.entry % 256)
    reject("entry point");
  if (kernel.lds_bytes > 65536)
    reject("LDS size");
  for (const auto relocation : kernel.relocations)
    if (relocation.offset % 8 || relocation.offset >= kernel.image->size() ||
        sizeof(uint64_t) > kernel.image->size() - relocation.offset ||
        relocation.target >= kernel.image->size())
      throw std::invalid_argument("unsupported kernel image relocation");
}
void validate_hcq_kernel(const KernelImage &kernel, size_t argument_words,
                         abi::Dimensions groups, abi::Dimensions threads) {
  validate_common_kernel(kernel);
  if (kernel.properties & 0x2u)
    throw std::invalid_argument("HCQ templates do not yet support dispatch-pointer kernels");
  if (!argument_words || argument_words > 256 || !kernel.kernarg_size ||
      kernel.kernarg_size > argument_words * sizeof(uint64_t) ||
      argument_words * sizeof(uint64_t) - kernel.kernarg_size >= sizeof(uint64_t))
    throw std::invalid_argument("unsupported HCQ kernarg layout");
  validate_dimensions(kernel, groups, threads);
}
void validate_hcq_grid(const hcq::TemplateStep &step,
                       abi::Dimensions groups) {
  const auto max_workgroup = std::min(1024u, step.max_workgroup);
  uint32_t workgroup = 1;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!groups[i] || !step.threads[i] ||
        step.threads[i] > max_workgroup / workgroup ||
        groups[i] > UINT32_MAX / step.threads[i])
      throw std::invalid_argument("invalid HCQ replay grid dimensions");
    workgroup *= step.threads[i];
  }
}
} // namespace

namespace {
struct PreparedHcqSteps {
  std::vector<hcq::TemplateStep> specs;
  std::vector<std::vector<uint64_t>> arguments;
  std::vector<const KernelImage *> kernels;
};
PreparedHcqSteps prepare_hcq_steps(std::span<const HcqChainStep> input) {
  if (input.empty() || input.size() > hcq::max_steps)
    throw std::invalid_argument("invalid HCQ IB length");
  PreparedHcqSteps prepared;
  prepared.specs.reserve(input.size());
  prepared.arguments.reserve(input.size());
  prepared.kernels.reserve(input.size());
  for (const auto &step : input) {
    if (!step.kernel)
      throw std::invalid_argument("HCQ step has no kernel image");
    validate_hcq_kernel(*step.kernel, step.arguments.size(), step.groups,
                        step.threads);
    prepared.specs.push_back({step.kernel->entry, step.kernel->rsrc1,
                              step.kernel->rsrc2, step.kernel->rsrc3,
                              step.kernel->lds_bytes, step.kernel->kernarg_size,
                              step.kernel->kernarg_alignment,
                              step.kernel->max_workgroup, step.groups,
                              step.threads});
    prepared.arguments.push_back(step.arguments);
    prepared.kernels.push_back(step.kernel);
  }
  return prepared;
}
} // namespace

struct NativeHcqChain::Impl {
  struct Storage {
    std::unique_ptr<Memory> ib, kernarg;
  };
  NativeQueue::Impl &queue;
  PreparedHcqSteps prepared;
  hcq::TemplateImage image;
  GenerationSlots generations;
  std::vector<Storage> storage;
  std::vector<uint64_t> entry_points;
  uint64_t replay_count = 0, last_fence = 0;

  Impl(NativeQueue::Impl &owner, std::span<const HcqChainStep> steps,
       size_t slot_count)
      : queue(owner), prepared(prepare_hcq_steps(steps)),
        image(owner.device->info.arch, prepared.specs),
        generations(slot_count ? slot_count : owner.slots.size()) {
    const size_t count = slot_count ? slot_count : owner.slots.size();
    if (count > 16 || image.dword_count() > hcq::max_ib_dwords)
      throw std::invalid_argument("unsupported HCQ replay geometry");
    entry_points.reserve(prepared.kernels.size());
    for (const auto *kernel : prepared.kernels) {
      auto &code = queue.code_for(*kernel);
      const uint64_t entry_point = code.memory->va + kernel->entry;
      if (entry_point >> 48)
        throw std::runtime_error("shader entry does not fit COMPUTE_PGM_HI");
      entry_points.push_back(entry_point);
    }
    storage.reserve(count);
    for (size_t index = 0; index < count; ++index) {
      Storage slot{std::make_unique<Memory>(queue.device, page_size(image.dword_count() * 4),
                                            MemoryDomain::gtt, true,
                                            queue.queue->id),
                   std::make_unique<Memory>(queue.device, page_size(image.kernarg_bytes()),
                                            queue_local_memory_domain(queue.device), false,
                                            queue.queue->id)};
      std::span<uint32_t> ib_words(
          reinterpret_cast<uint32_t *>(slot.ib->va), slot.ib->size() / 4);
      std::span<std::byte> kernarg_bytes(
          reinterpret_cast<std::byte *>(slot.kernarg->va), slot.kernarg->size());
      image.materialize(ib_words, entry_points, slot.kernarg->va,
                        queue.fence_address());
      for (size_t step = 0; step < prepared.arguments.size(); ++step)
        image.patch_arguments(kernarg_bytes, step, prepared.arguments[step]);
      storage.push_back(std::move(slot));
    }
  }
};

NativeHcqChain::NativeHcqChain(NativeQueue &owner,
                               std::span<const HcqChainStep> steps,
                               size_t slot_count)
    : impl(std::make_unique<Impl>(*owner.impl, steps, slot_count)) {}
NativeHcqChain::~NativeHcqChain() = default;

uint64_t NativeHcqChain::replay(std::span<const HcqReplayStep> updates,
                                std::chrono::milliseconds timeout) {
  auto &queue = impl->queue;
  if (updates.size() != impl->image.step_count())
    throw std::invalid_argument("HCQ replay update count mismatch");
  if (timeout.count() < 0)
    throw std::invalid_argument("negative timeout");
  if (queue.next_fence == UINT32_MAX)
    throw std::runtime_error("fence counter exhausted");
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  queue.flush_batch(deadline);
  const uint64_t fence = queue.next_fence + 1;

  std::optional<std::pair<size_t, uint64_t>> acquired;
  for (;;) {
    queue.update_completed();
    acquired = impl->generations.acquire(queue.completed);
    if (acquired)
      break;
    const uint64_t oldest = impl->generations.oldest_in_flight();
    if (oldest == UINT64_MAX)
      throw std::logic_error("HCQ slot ring has no in-flight retirement fence");
    queue.wait_until(oldest, deadline);
  }
  const auto [slot_index, generation] = *acquired;
  bool published = false;
  try {
    if (!impl->generations.patch_allowed(slot_index, generation,
                                         queue.completed))
      throw std::logic_error("attempted to patch a non-retired HCQ slot");
    auto &slot = impl->storage[slot_index];
    std::span<uint32_t> ib_words(reinterpret_cast<uint32_t *>(slot.ib->va),
                                 slot.ib->size() / 4);
    std::span<std::byte> kernarg_bytes(
        reinterpret_cast<std::byte *>(slot.kernarg->va), slot.kernarg->size());
    std::vector<abi::Dimensions> replay_groups(updates.size());
    for (size_t step = 0; step < updates.size(); ++step) {
      const auto &update = updates[step];
      if (update.arguments)
        impl->image.patch_arguments(kernarg_bytes, step, *update.arguments);
      replay_groups[step] = update.groups.value_or(impl->image.step(step).groups);
      if (update.groups) {
        validate_hcq_grid(impl->image.step(step), *update.groups);
        impl->image.patch_grid(ib_words, step, *update.groups);
      }
    }
    impl->image.patch_completion(ib_words, uint32_t(fence));
    std::atomic_thread_fence(std::memory_order_seq_cst);

    for (size_t step = 0; step < updates.size(); ++step) {
      const auto &spec = impl->image.step(step);
      queue.device->recorder.add(
          queue.device->info.gpu, queue.device->info.arch, queue.queue->id,
          Action::dispatch, impl->entry_points[step], fence, queue.completed,
          {slot.kernarg->va + impl->image.kernarg_offset(step),
           queue.fence_address(), replay_groups[step], spec.threads});
    }
    queue.publish_indirect(slot.ib->va, uint32_t(impl->image.dword_count()),
                           fence, SIZE_MAX, deadline);
    impl->generations.publish(slot_index, generation, fence);
    published = true;
    queue.next_fence = fence;
    impl->last_fence = fence;
    ++impl->replay_count;
    return fence;
  } catch (...) {
    if (!published)
      impl->generations.abort(slot_index, generation);
    throw;
  }
}

HcqChainStats NativeHcqChain::stats() const {
  impl->queue.update_completed();
  impl->generations.retire(impl->queue.completed);
  return {impl->image.hash(),       impl->replay_count, impl->last_fence,
          impl->image.step_count(), impl->image.dword_count(),
          impl->generations.size(), impl->generations.in_flight()};
}
std::vector<uint32_t> NativeHcqChain::immutable_template() const {
  return impl->image.words();
}

void validate_hcq_dispatch(const KernelImage &kernel, size_t argument_words,
                           abi::Dimensions groups, abi::Dimensions threads) {
  validate_hcq_kernel(kernel, argument_words, groups, threads);
}

void validate_dispatch_bytes(const KernelImage &kernel, size_t argument_bytes,
                             abi::Dimensions groups, abi::Dimensions threads) {
  validate_common_kernel(kernel);
  if (argument_bytes > 4096 || kernel.kernarg_size != argument_bytes)
    throw std::invalid_argument("unsupported native kernarg layout");
  validate_dimensions(kernel, groups, threads);
}

void validate_dispatch(const KernelImage &kernel, size_t buffers,
                       abi::Dimensions groups, abi::Dimensions threads) {
  // Wave32 with exactly the kernarg pointer in user SGPRs 0 and 1.
  validate_common_kernel(kernel);
  if (buffers > 4096 / sizeof(uint64_t) ||
      kernel.kernarg_size != buffers * sizeof(uint64_t) ||
      !kernel.packed_buffer_args)
    throw std::invalid_argument("unsupported PM4 kernel ABI");
  validate_dimensions(kernel, groups, threads);
}

void dispatch(const std::filesystem::path &node, Recorder &history,
              const KernelImage &kernel,
              std::span<const DispatchBuffer> buffers, abi::Dimensions groups,
              abi::Dimensions threads) {
  validate_dispatch(kernel, buffers.size(), groups, threads);
  for (const auto &buffer : buffers)
    if (buffer.input.empty() && buffer.output.empty())
      throw std::invalid_argument("empty dispatch buffer");
  NativeDevice device(node, history);
  NativeQueue queue(device, 2);
  std::vector<NativeAllocation> data;
  std::vector<uint64_t> arguments;
  data.reserve(buffers.size());
  arguments.reserve(buffers.size());
  for (const auto &buffer : buffers) {
    const auto size = std::max(buffer.input.size(), buffer.output.size());
    data.push_back(device.allocate(size, buffer.vram ? MemoryDomain::visible_vram
                                                     : MemoryDomain::gtt));
    auto &memory = data.back();
    std::memset(memory.cpu().data(), 0xa5, memory.size());
    if (!buffer.input.empty())
      std::memcpy(memory.cpu().data(), buffer.input.data(),
                  buffer.input.size());
    arguments.push_back(memory.va());
  }
  const auto fence = queue.submit(kernel, arguments, groups, threads);
  queue.wait(fence);
  for (size_t i = 0; i < buffers.size(); ++i)
    if (!buffers[i].output.empty())
      std::memcpy(buffers[i].output.data(), data[i].cpu().data(),
                  buffers[i].output.size());
}

void smoke(const std::filesystem::path &node, Recorder &history) {
  NativeDevice device(node, history);
  NativeQueue queue(device, 1);
  queue.wait(queue.submit_signal());
}
} // namespace uka::amd
