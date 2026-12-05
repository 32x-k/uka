#include "native.hpp"
#include "abi/kfd.hpp"
#include "abi/pm4.hpp"
#include "ref/ring.hpp"
#include "submission.hpp"
#include <atomic>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace uka::amd {
namespace {
void check(bool ok, const char *op) {
  if (!ok)
    throw std::system_error(errno, std::generic_category(), op);
}
template <class F> struct Finally {
  F cleanup;
  ~Finally() { cleanup(); }
};
struct File {
  int fd;
  explicit File(std::string path) : fd(open(path.c_str(), O_RDWR | O_CLOEXEC)) {
    check(fd >= 0, path.c_str());
  }
  ~File() { close(fd); }
  File(const File &) = delete;
};
template <class T>
void call(int fd, unsigned long op, T &args, const char *name) {
  check(ioctl(fd, op, &args) == 0, name);
}
struct Context {
  int kfd, drm;
  uint32_t gpu, arch, queue = 0;
  Recorder &recorder;
  uint64_t completed = 0;
  void log(Action action, uint64_t va, uint64_t value) {
    recorder.add(gpu, arch, queue, action, va, value, completed);
  }
};
enum class Domain { vram, gtt, userptr };
class Memory {
  Context &c;
  size_t size;
  uint64_t handle{};
  bool allocated = false, mapped = false;
  void release() {
    if (mapped) {
      kfd_ioctl_unmap_memory_from_gpu_args args{handle, uint64_t(&c.gpu), 1, 0};
      if (ioctl(c.kfd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &args) ||
          args.n_success != 1)
        std::terminate();
      c.log(Action::unmap, va, c.gpu);
    }
    if (allocated) {
      kfd_ioctl_free_memory_of_gpu_args args{handle};
      if (ioctl(c.kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &args))
        std::terminate();
      c.log(Action::free, va, size);
    }
    munmap(reinterpret_cast<void *>(va), size);
  }

public:
  uint64_t va;
  Memory(Context &ctx, size_t length, Domain domain, bool executable = false)
      : c(ctx), size(length) {
    void *reservation =
        mmap(nullptr, size,
             domain == Domain::userptr ? PROT_READ | PROT_WRITE : PROT_NONE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(reservation != MAP_FAILED, "reserve GPUVA");
    va = uint64_t(reservation);
    try {
      kfd_ioctl_alloc_memory_of_gpu_args args{};
      args.va_addr = va;
      args.size = size;
      args.gpu_id = c.gpu;
      args.flags = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                   KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
      if (executable)
        args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
      switch (domain) {
      case Domain::vram:
        args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
        break;
      case Domain::gtt:
        args.flags |=
            KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        break;
      case Domain::userptr:
        args.flags |=
            KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        args.mmap_offset = va;
        break;
      }
      call(c.kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, args, "alloc");
      allocated = true;
      handle = args.handle;
      c.log(Action::allocate, va, size);
      if (domain == Domain::gtt)
        check(mmap(reservation, size, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_FIXED, c.drm,
                   args.mmap_offset) != MAP_FAILED,
              "map GTT CPU");
      kfd_ioctl_map_memory_to_gpu_args mapping{handle, uint64_t(&c.gpu), 1, 0};
      int rc = ioctl(c.kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mapping);
      mapped = mapping.n_success == 1;
      check(rc == 0 && mapped, "map GPUVA");
      c.log(Action::map, va, c.gpu);
    } catch (...) {
      release();
      throw;
    }
  }
  ~Memory() { release(); }
  Memory(const Memory &) = delete;
};
struct ExceptionEvent {
  Context &c;
  kfd_ioctl_create_event_args create{};
  ExceptionEvent(Context &ctx, uint32_t type) : c(ctx) {
    create.event_type = type;
    call(c.kfd, AMDKFD_IOC_CREATE_EVENT, create, "create exception event");
  }
  void poll() {
    kfd_event_data data{};
    data.event_id = create.event_id;
    kfd_ioctl_wait_events_args wait{uint64_t(&data), 1, 0, 0, 0};
    call(c.kfd, AMDKFD_IOC_WAIT_EVENTS, wait, "poll exception");
    if (wait.wait_result == KFD_IOC_WAIT_RESULT_COMPLETE) {
      c.log(Action::exception,
            create.event_type == KFD_IOC_EVENT_MEMORY
                ? data.memory_exception_data.va
                : 0,
            create.event_type);
      throw std::runtime_error("KFD queue exception");
    }
  }
  ~ExceptionEvent() {
    kfd_ioctl_destroy_event_args args{create.event_id, 0};
    ioctl(c.kfd, AMDKFD_IOC_DESTROY_EVENT, &args);
  }
};
} // namespace
void smoke(const std::filesystem::path &node, Recorder &history) {
  std::map<std::string, uint64_t> props;
  std::ifstream input(node / "properties");
  std::string key;
  uint64_t value;
  while (input >> key >> value)
    props[key] = value;
  auto arch = abi::pm4(props.at("gfx_target_version"));
  uint32_t gpu{};
  if (!(std::ifstream(node / "gpu_id") >> gpu) || !gpu)
    throw std::runtime_error("invalid GPU ID");
  auto ctx = props.at("cwsr_size"), stack = props.at("ctl_stack_size");
  // gfx1151 VGPR context sizing varies by ASIC. Trust only kernel-reported
  // sizes; kernel execution remains gated on a future preemption test.
  if (!stack || stack >= ctx || ctx > UINT32_MAX || props.at("num_xcc") != 1 ||
      sysconf(_SC_PAGESIZE) != 4096)
    throw std::runtime_error("unsupported context layout");
  File kfd("/dev/kfd"),
      drm("/dev/dri/renderD" + std::to_string(props.at("drm_render_minor")));
  Context c{kfd.fd, drm.fd, gpu, arch.gfx, 0, history};
  kfd_ioctl_acquire_vm_args vm{uint32_t(drm.fd), gpu};
  call(kfd.fd, AMDKFD_IOC_ACQUIRE_VM, vm, "acquire VM");
  kfd_ioctl_runtime_enable_args enable{};
  call(kfd.fd, AMDKFD_IOC_RUNTIME_ENABLE, enable, "runtime enable");
  ExceptionEvent fault(c, KFD_IOC_EVENT_MEMORY),
      hardware(c, KFD_IOC_EVENT_HW_EXCEPTION);
  constexpr unsigned capacity = 16384;
  // Linux kfd_queue.c reserves 32 debugger bytes per resident wave.
  auto debug = props.at("simd_count") * props.at("max_waves_per_simd") * 32;
  Memory ring(c, capacity * 4, Domain::gtt, true),
      control(c, 4096, Domain::gtt, true), eop(c, 4096, Domain::vram, true),
      save(c, (ctx + debug + 4095) & ~uint64_t(4095), Domain::vram, true);
  Memory ib(c, 4096, Domain::gtt, true);
  Memory kernarg(
      c, 4096,
      Domain::userptr); // Reserved alongside the IB until its fence retires.
  auto words = reinterpret_cast<volatile uint64_t *>(control.va);
  // amd_queue_t read_dispatch_id and write_dispatch_id byte offsets.
  auto &read_pointer = *reinterpret_cast<volatile uint32_t *>(control.va + 128);
  auto &write_pointer = words[56 / 8];
  auto &fence = *reinterpret_cast<volatile uint32_t *>(control.va + 256);
  read_pointer = 0;
  write_pointer = 0;
  fence = 0;
  kfd_ioctl_create_queue_args q{};
  q.gpu_id = gpu;
  q.ring_base_address = ring.va;
  q.ring_size = capacity * 4;
  q.queue_percentage = 100;
  q.queue_priority = 7;
  q.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
  q.read_pointer_address = control.va + 128;
  q.write_pointer_address = control.va + 56;
  q.eop_buffer_address = eop.va;
  q.eop_buffer_size = 4096;
  q.ctx_save_restore_address = save.va;
  q.ctx_save_restore_size = ctx;
  q.ctl_stack_size = stack;
  call(kfd.fd, AMDKFD_IOC_CREATE_QUEUE, q, "create queue");
  c.queue = q.queue_id;
  Finally destroy{[&] {
    kfd_ioctl_destroy_queue_args args{q.queue_id, 0};
    if (ioctl(kfd.fd, AMDKFD_IOC_DESTROY_QUEUE, &args))
      std::terminate();
  }};
  auto offset = q.doorbell_offset % 8192;
  if (offset % 8)
    throw std::runtime_error("unaligned doorbell");
  void *page = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, kfd.fd,
                    q.doorbell_offset - offset);
  check(page != MAP_FAILED, "map doorbell");
  Finally unmap{[&] { munmap(page, 8192); }};
  uint64_t write = 0;
  FenceSlots<1> slots;
  if (!slots.reserve(1, c.completed))
    throw std::runtime_error("IB in flight");
  auto packet = abi::signal_packet(arch, control.va + 256, 1);
  std::copy(packet.begin(), packet.end(), reinterpret_cast<uint32_t *>(ib.va));
  std::array<uint32_t, 4> indirect{0xc0023f00, uint32_t(ib.va),
                                   uint32_t(ib.va >> 32),
                                   uint32_t(packet.size()) | (1u << 23)};
  if (!has_ring_space(write, read_pointer, indirect.size(), capacity))
    throw std::runtime_error("ring full");
  for (auto word : indirect)
    reinterpret_cast<volatile uint32_t *>(
        ring.va)[tinygrad_ref::ring_index(write++, capacity)] = word;
  c.log(Action::submit, ring.va, write);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  write_pointer = write;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  *reinterpret_cast<volatile uint64_t *>(uint64_t(page) + offset) = write;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (fence != 1) {
    fault.poll();
    hardware.poll();
    if (std::chrono::steady_clock::now() >= deadline)
      throw std::runtime_error(
          "completion fence timeout rptr=" + std::to_string(read_pointer) +
          " wptr=" + std::to_string(write_pointer));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  c.completed = 1;
  c.log(Action::complete, control.va + 256, 1);
}
} // namespace uka::amd
