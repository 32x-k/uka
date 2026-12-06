#include "native.hpp"
#include "hcq_template.hpp"
#include "abi/kfd.hpp"
#include "abi/pm4.hpp"
#include "abi/sdma.hpp"
#include "ref/ring.hpp"
#include "submission.hpp"
#include "sdma_submission.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <optional>
#include <vector>

namespace uka::amd {
namespace {
void check(bool ok, const char *op) {
  if (!ok)
    throw std::system_error(errno, std::generic_category(), op);
}
struct File {
  int fd;
  explicit File(const std::string &path)
      : fd(open(path.c_str(), O_RDWR | O_CLOEXEC)) {
    check(fd >= 0, path.c_str());
  }
  ~File() { close(fd); }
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
size_t page_size(size_t bytes) {
  if (!bytes || bytes > SIZE_MAX - 4095)
    throw std::invalid_argument("invalid allocation size");
  return (bytes + 4095) & ~size_t(4095);
}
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
        drm("/dev/dri/renderD" +
            std::to_string(info.props.at("drm_render_minor"))),
        recorder(history) {
    if (other && other->info.gpu == info.gpu)
      throw std::invalid_argument("duplicate KFD GPU in native context");
    kfd_ioctl_get_version_args version{};
    call(kfd.fd, AMDKFD_IOC_GET_VERSION, version, "KFD version");
    kfd_major = version.major_version;
    kfd_minor = version.minor_version;
    kfd_ioctl_acquire_vm_args vm{uint32_t(drm.fd), info.gpu};
    call(kfd.fd, AMDKFD_IOC_ACQUIRE_VM, vm, "acquire VM");
    if (!other) {
      kfd_ioctl_runtime_enable_args enable{};
      call(kfd.fd, AMDKFD_IOC_RUNTIME_ENABLE, enable, "runtime enable");
    }
  }
  void log(Action action, uint64_t va, uint64_t value, uint32_t queue,
           uint64_t completed) {
    recorder.add(info.gpu, info.arch, queue, action, va, value, completed);
  }
};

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
  bool allocated = false, cpu_visible = false, accounted = false;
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
         std::shared_ptr<detail::DeviceImpl> other = {})
      : device(std::move(owner)), length(bytes), queue(queue_id),
        peer(std::move(other)),
        gpu_ids{device->info.gpu, peer ? peer->info.gpu : 0} {
    if (peer && (device == peer || device->process != peer->process ||
                 domain != MemoryDomain::gtt))
      throw std::invalid_argument("shared GTT requires distinct GPUs in one KFD context");
    void *reservation =
        mmap(nullptr, length,
             domain == MemoryDomain::userptr ? PROT_READ | PROT_WRITE
                                             : PROT_NONE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(reservation != MAP_FAILED, "reserve GPUVA");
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

} // namespace

struct detail::AllocationImpl {
public:
  Memory memory;
  AllocationImpl(std::shared_ptr<detail::DeviceImpl> device, size_t bytes,
                 MemoryDomain domain, bool executable,
                 std::shared_ptr<detail::DeviceImpl> peer = {})
      : memory(std::move(device), bytes, domain, executable, 0,
               std::move(peer)) {}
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
NativeAllocation NativeDevice::allocate_shared_gtt(size_t bytes,
                                                    const NativeDevice &other) {
  return NativeAllocation(std::make_shared<detail::AllocationImpl>(
      impl, page_size(bytes), MemoryDomain::gtt, false, other.impl));
}

struct detail::FenceState {
  Memory control;
  explicit FenceState(const std::shared_ptr<DeviceImpl> &device,
                      const std::shared_ptr<DeviceImpl> &peer = {})
      : control(device, 4096, MemoryDomain::gtt, true, 0, peer) {
    std::ranges::fill(control.cpu(), std::byte{0});
  }

  uint64_t address() const { return control.va + 256; }
  volatile uint32_t &word() const {
    return *reinterpret_cast<volatile uint32_t *>(address());
  }
};

NativeFence::NativeFence(std::shared_ptr<detail::FenceState> storage, uint32_t value)
    : state(std::move(storage)), generation(value) {}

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
  std::vector<std::byte> image;
  std::vector<ImageRelocation> relocations;
  uint64_t descriptor, entry;
  std::unique_ptr<Memory> memory;
};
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
  std::vector<Slot> slots;
  std::unique_ptr<ExceptionEvent> fault, hardware;
  std::optional<DoorbellMapping> doorbell;
  std::optional<QueueHandle> queue;
  uint64_t write = 0, completed = 0, next_fence = 0, submitted_count = 0,
      ring_wait_count = 0, slot_wait_count = 0;
  static constexpr uint32_t indirect_dwords = 4;

  Impl(std::shared_ptr<detail::DeviceImpl> owner, size_t slot_count,
       uint32_t capacity, uint32_t publication)
      : device(std::move(owner)), ring_dwords(capacity),
        publication_dwords(publication) {
    if (!slot_count || slot_count > 64 ||
        !std::has_single_bit(ring_dwords) || ring_dwords < 1024 ||
        ring_dwords > (1u << 20) || ring_dwords * 4 % 4096 ||
        publication_dwords < indirect_dwords || publication_dwords > 512 ||
        publication_dwords % 4 || publication_dwords >= ring_dwords)
      throw std::invalid_argument("unsupported queue geometry");
    ring = std::make_unique<Memory>(device, ring_dwords * 4,
                                    MemoryDomain::gtt, true, 0);
    timeline = std::make_shared<detail::FenceState>(device);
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
    slots.resize(slot_count);
    for (auto &slot : slots) {
      slot.ib = std::make_unique<Memory>(device, 4096, MemoryDomain::gtt, true,
                                         queue->id);
      slot.kernarg = std::make_unique<Memory>(device, 4096, MemoryDomain::gtt,
                                              false, queue->id);
    }
    fault = std::make_unique<ExceptionEvent>(device, queue->id,
                                             KFD_IOC_EVENT_MEMORY);
    hardware = std::make_unique<ExceptionEvent>(device, queue->id,
                                                KFD_IOC_EVENT_HW_EXCEPTION);
    doorbell.emplace(device->kfd.fd, args.doorbell_offset);
  }
  volatile uint32_t &read_pointer() const {
    return *reinterpret_cast<volatile uint32_t *>(timeline->control.va + 128);
  }
  volatile uint64_t &write_pointer() const {
    return *reinterpret_cast<volatile uint64_t *>(timeline->control.va + 56);
  }
  uint64_t fence_address() const { return timeline->address(); }
  void update_completed() {
    const uint32_t observed = timeline->word();
    if (observed > completed) {
      completed = observed;
      std::atomic_thread_fence(std::memory_order_seq_cst);
      for (auto &slot : slots)
        if (slot.in_use && slot.retirement <= completed) {
          slot.in_use = false;
          slot.dependency.reset();
        }
      device->log(Action::complete, fence_address(), observed, queue->id,
                  completed);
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
    for (;;) {
      update_completed();
      if (completed >= target)
        return;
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
      for (size_t i = 0; i < slots.size(); ++i)
        if (!slots[i].in_use) {
          slots[i].in_use = true;
          slots[i].retirement = fence;
          return i;
        }
      uint64_t oldest = UINT64_MAX;
      for (const auto &slot : slots)
        oldest = std::min(oldest, slot.retirement);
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
  void publish_indirect(uint64_t ib_va, uint32_t ib_dwords,
                        std::chrono::steady_clock::time_point deadline) {
    wait_ring_space(deadline);
    std::array<uint32_t, 512> publication{};
    size_t words = 0;
    if (const uint32_t padding = publication_dwords - indirect_dwords) {
      publication[words++] = abi::packet3(0x10, padding - 1);
      words = padding;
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
    device->log(Action::submit, ring->va, write, queue->id, completed);
  }
  void publish(size_t slot, uint32_t ib_dwords,
               std::chrono::steady_clock::time_point deadline) {
    publish_indirect(slots[slot].ib->va, ib_dwords, deadline);
  }
  CodeEntry &code_for(const KernelImage &kernel) {
    for (auto &entry : code_cache)
      if (entry.descriptor == kernel.descriptor && entry.entry == kernel.entry &&
          entry.image == kernel.image && entry.relocations == kernel.relocations)
        return entry;
    if (code_cache.size() >= 8)
      throw std::runtime_error("too many kernels on one native queue");
    CodeEntry entry{kernel.image, kernel.relocations, kernel.descriptor,
                    kernel.entry,
                    std::make_unique<Memory>(device,
                                             page_size(kernel.image.size()),
                                             MemoryDomain::gtt, true,
                                             queue->id)};
    std::memcpy(reinterpret_cast<void *>(entry.memory->va), kernel.image.data(),
                kernel.image.size());
    for (const auto relocation : entry.relocations) {
      if (relocation.target >= entry.image.size() ||
          entry.memory->va > UINT64_MAX - relocation.target)
        throw std::runtime_error("invalid internal image relocation");
      const uint64_t value = entry.memory->va + relocation.target;
      std::memcpy(reinterpret_cast<std::byte *>(entry.memory->va) +
                      relocation.offset,
                  &value, sizeof(value));
    }
    code_cache.push_back(std::move(entry));
    return code_cache.back();
  }
  uint64_t submit_kernel(const KernelImage &kernel,
                         std::span<const std::byte> arguments,
                         abi::Dimensions groups, abi::Dimensions threads,
                         std::chrono::milliseconds timeout,
                         bool packed_buffer_args_only,
                         const std::shared_ptr<detail::FenceState> &dependency = {},
                         uint32_t wait_value = 0) {
    if (dependency && !dependency->control.accessible(device))
      throw std::invalid_argument("compute fence is outside this GPU VM");
    if (packed_buffer_args_only)
      validate_dispatch(kernel, arguments.size() / sizeof(uint64_t), groups, threads);
    else
      validate_dispatch_bytes(kernel, arguments.size(), groups, threads);
    if (timeout.count() < 0)
      throw std::invalid_argument("negative timeout");
    if (next_fence == UINT32_MAX)
      throw std::runtime_error("fence counter exhausted");
    auto &code = code_for(kernel);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const uint64_t fence = next_fence + 1;
    const size_t slot = acquire_slot(fence, deadline);
    bool published = false;
    try {
      auto *kernarg = reinterpret_cast<std::byte *>(slots[slot].kernarg->va);
      if (!arguments.empty())
        std::memcpy(kernarg, arguments.data(), arguments.size());
      const uint64_t entry_point = code.memory->va + kernel.entry;
      if (entry_point >> 48)
        throw std::runtime_error("shader entry does not fit COMPUTE_PGM_HI");
      auto packet = abi::dispatch_packet(
          abi::pm4(device->info.arch),
          {entry_point, slots[slot].kernarg->va, kernel.rsrc1, kernel.rsrc2,
           kernel.rsrc3, kernel.lds_bytes, groups, threads},
          fence_address(), uint32_t(fence));
      auto *commands = reinterpret_cast<uint32_t *>(slots[slot].ib->va);
      auto *end = commands;
      if (dependency) {
        const auto wait = abi::wait_memory_packet(dependency->address(), wait_value);
        end = std::copy(wait.begin(), wait.end(), end);
        slots[slot].dependency = dependency;
        device->log(Action::wait_fence, dependency->address(), wait_value,
                    queue->id, completed);
      }
      end = std::copy(packet.begin(), packet.end(), end);
      device->recorder.add(device->info.gpu, device->info.arch, queue->id,
                           Action::dispatch, entry_point, fence, completed,
                           {slots[slot].kernarg->va, fence_address(), groups,
                            threads});
      publish(slot, uint32_t(end - commands), deadline);
      published = true;
      next_fence = fence;
      return fence;
    } catch (...) {
      if (!published) {
        slots[slot].in_use = false;
        slots[slot].retirement = 0;
        slots[slot].dependency.reset();
      }
      throw;
    }
  }
  uint64_t submit_only_signal(std::chrono::milliseconds timeout) {
    if (timeout.count() < 0)
      throw std::invalid_argument("negative timeout");
    if (next_fence == UINT32_MAX)
      throw std::runtime_error("fence counter exhausted");
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const uint64_t fence = next_fence + 1;
    const size_t slot = acquire_slot(fence, deadline);
    bool published = false;
    try {
      auto packet = abi::signal_packet(abi::pm4(device->info.arch),
                                       fence_address(), uint32_t(fence));
      auto *commands = reinterpret_cast<uint32_t *>(slots[slot].ib->va);
      auto end = std::copy(packet.begin(), packet.end(), commands);
      publish(slot, uint32_t(end - commands), deadline);
      published = true;
      next_fence = fence;
      return fence;
    } catch (...) {
      if (!published) {
        slots[slot].in_use = false;
        slots[slot].retirement = 0;
      }
      throw;
    }
  }
  QueueStats snapshot() const {
    return {write,
            submitted_count,
            completed,
            read_pointer(),
            ring_wait_count,
            slot_wait_count,
            ring_dwords,
            publication_dwords,
            device->info.gpu,
            device->info.arch,
            queue->id,
            slots.size(),
            slots_in_use()};
  }
};

NativeQueue::NativeQueue(const NativeDevice &device, size_t slot_count,
                         uint32_t ring_dwords, uint32_t publication_dwords)
    : impl(std::make_unique<Impl>(device.impl, slot_count, ring_dwords,
                                  publication_dwords)) {}
NativeQueue::~NativeQueue() = default;
uint64_t NativeQueue::submit(const KernelImage &kernel,
                             std::span<const uint64_t> arguments,
                             std::array<uint32_t, 3> groups,
                             std::array<uint32_t, 3> threads,
                             std::chrono::milliseconds timeout) {
  return impl->submit_kernel(kernel, std::as_bytes(arguments), groups, threads,
                             timeout, true);
}
uint64_t NativeQueue::submit_bytes(const KernelImage &kernel,
                                   std::span<const std::byte> arguments,
                                   std::array<uint32_t, 3> groups,
                                   std::array<uint32_t, 3> threads,
                                   std::chrono::milliseconds timeout) {
  return impl->submit_kernel(kernel, arguments, groups, threads, timeout, false);
}
NativeFence NativeQueue::published_fence(uint64_t fence) const {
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
void NativeQueue::wait(uint64_t fence, std::chrono::milliseconds timeout) {
  if (timeout.count() < 0)
    throw std::invalid_argument("negative timeout");
  impl->wait_until(fence, std::chrono::steady_clock::now() + timeout);
}
void NativeQueue::wait_idle(std::chrono::milliseconds timeout) {
  wait(impl->next_fence, timeout);
}
QueueStats NativeQueue::stats() const { return impl->snapshot(); }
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

  Impl(std::shared_ptr<detail::DeviceImpl> owner,
       const std::shared_ptr<detail::DeviceImpl> &peer, uint32_t dwords)
      : device(std::move(owner)), capacity(dwords) {
    if (!std::has_single_bit(capacity) || capacity < 1024 || capacity > (1u << 20))
      throw std::invalid_argument("unsupported SDMA ring geometry");
    ring = std::make_unique<Memory>(device, capacity * 4u, MemoryDomain::gtt,
                                    true, 0);
    timeline = std::make_shared<detail::FenceState>(device, peer);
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
                   const std::shared_ptr<detail::AllocationImpl> &destination,
                   size_t bytes, const NativeFence &dependency,
                   std::chrono::milliseconds timeout) {
    const auto &src = allocation_memory(source);
    const auto &dst = allocation_memory(destination);
    if (timeout.count() < 0 || bytes > std::min(src.size(), dst.size()) ||
        src.va == dst.va || !src.accessible(device) || !dst.accessible(device))
      throw std::invalid_argument("invalid SDMA copy buffers or timeout");
    if (dependency.state && !dependency.state->control.accessible(device))
      throw std::invalid_argument("SDMA fence is outside this GPU VM");
    if (submitted == UINT32_MAX)
      throw std::overflow_error("SDMA fence counter exhausted");
    const uint32_t generation = submitted + 1;
    const uint64_t wait_address = dependency.state ? dependency.state->address() : 0;
    if (sdma_copy_dwords(bytes, wait_address != 0) > capacity / 2)
      throw std::invalid_argument("SDMA submission exceeds ring capacity");
    const auto packets = sdma_copy_commands(src.va, dst.va, bytes,
                                           timeline->address(), generation,
                                           wait_address, dependency.value());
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
    if (wait_address)
      device->log(Action::wait_fence, wait_address, dependency.value(),
                  queue->id, completed);
    device->log(Action::sdma_copy, dst.va, bytes, queue->id, completed);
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
  return impl->copy(source.impl, destination.impl, bytes, dependency, timeout);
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
  if (!std::has_single_bit(kernel.kernarg_alignment) ||
      kernel.kernarg_alignment > 4096 || kernel.properties != 0x408 ||
      ((kernel.rsrc2 >> 1) & 31) != 2 || kernel.entry >= kernel.image.size() ||
      kernel.entry % 256 || kernel.lds_bytes > 65536)
    throw std::invalid_argument("unsupported PM4 kernel ABI");
  for (const auto relocation : kernel.relocations)
    if (relocation.offset % 8 || relocation.offset >= kernel.image.size() ||
        sizeof(uint64_t) > kernel.image.size() - relocation.offset ||
        relocation.target >= kernel.image.size())
      throw std::invalid_argument("unsupported kernel image relocation");
}
void validate_hcq_kernel(const KernelImage &kernel, size_t argument_words,
                         abi::Dimensions groups, abi::Dimensions threads) {
  validate_common_kernel(kernel);
  if (!argument_words || argument_words > 256 ||
      kernel.kernarg_size != argument_words * sizeof(uint64_t))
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
  if (input.empty() || input.size() > 16)
    throw std::invalid_argument("HCQ chain must contain 1..16 dispatches");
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
    if (count > 16 || image.dword_count() > 1024)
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
      Storage slot{std::make_unique<Memory>(queue.device, 4096,
                                            MemoryDomain::gtt, true,
                                            queue.queue->id),
                   std::make_unique<Memory>(queue.device, 4096,
                                            MemoryDomain::gtt, false,
                                            queue.queue->id)};
      std::span<uint32_t> ib_words(
          reinterpret_cast<uint32_t *>(slot.ib->va), 1024);
      std::span<std::byte> kernarg_bytes(
          reinterpret_cast<std::byte *>(slot.kernarg->va), 4096);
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
                                 1024);
    std::span<std::byte> kernarg_bytes(
        reinterpret_cast<std::byte *>(slot.kernarg->va), 4096);
    std::array<abi::Dimensions, 16> replay_groups{};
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
                           deadline);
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
