#include "native.hpp"
#include "abi/kfd.hpp"
#include "abi/pm4.hpp"
#include "ref/ring.hpp"
#include "submission.hpp"
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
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
enum class Domain { vram, visible_vram, gtt, userptr };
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
      case Domain::visible_vram:
        args.flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        [[fallthrough]];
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
      if (domain == Domain::gtt || domain == Domain::visible_vram)
        check(mmap(reservation, size, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_FIXED, c.drm,
                   args.mmap_offset) != MAP_FAILED,
              "map CPU-visible GPU allocation");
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
size_t page_size(size_t bytes) {
  if (bytes > SIZE_MAX - 4095)
    throw std::invalid_argument("allocation size overflow");
  return (bytes + 4095) & ~size_t(4095);
}

void execute(const std::filesystem::path &node, Recorder &history,
             const KernelImage *kernel, std::span<const DispatchBuffer> buffers,
             abi::Dimensions groups, abi::Dimensions threads) {
  std::map<std::string, uint64_t> props;
  std::ifstream input(node / "properties");
  std::string key;
  uint64_t value;
  while (input >> key >> value)
    props[key] = value;
  auto arch = abi::pm4(props.at("gfx_target_version"));
  if (kernel && kernel->arch != arch.gfx)
    throw std::invalid_argument("HSACO and KFD node architectures differ");
  uint32_t gpu{};
  if (!(std::ifstream(node / "gpu_id") >> gpu) || !gpu)
    throw std::runtime_error("invalid GPU ID");
  auto ctx = props.at("cwsr_size"), stack = props.at("ctl_stack_size");
  // gfx1151 VGPR context sizing varies by ASIC. Use kernel-reported
  // sizes for this single-dispatch queue.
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
  Memory kernarg(c, 4096, kernel ? Domain::gtt : Domain::userptr);
  // Declare all storage before the queue guard, so even a timeout or exception
  // destroys the queue before any storage it may still reference is unmapped.
  std::optional<Memory> code;
  std::vector<std::unique_ptr<Memory>> data;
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
  constexpr uint32_t fence_value = 1;
  if (!slots.reserve(fence_value, c.completed))
    throw std::runtime_error("IB in flight");
  const uint64_t fence_address = control.va + 256;
  auto *commands = reinterpret_cast<uint32_t *>(ib.va);
  uint32_t *end;
  if (kernel) {
    code.emplace(c, page_size(kernel->image.size()), Domain::gtt, true);
    std::memcpy(reinterpret_cast<void *>(code->va), kernel->image.data(),
                kernel->image.size());
    auto *args = reinterpret_cast<uint64_t *>(kernarg.va);
    for (const auto &buffer : buffers) {
      const auto size = std::max(buffer.input.size(), buffer.output.size());
      auto mem = std::make_unique<Memory>(
          c, page_size(size), buffer.vram ? Domain::visible_vram : Domain::gtt);
      std::memset(reinterpret_cast<void *>(mem->va), 0xa5, size);
      if (!buffer.input.empty())
        std::memcpy(reinterpret_cast<void *>(mem->va), buffer.input.data(),
                    buffer.input.size());
      *args++ = mem->va;
      data.push_back(std::move(mem));
    }
    const uint64_t entry = code->va + kernel->entry;
    if (entry >> 48)
      throw std::runtime_error("shader entry does not fit COMPUTE_PGM_HI");
    auto packet = abi::dispatch_packet(arch,
                                       {entry, kernarg.va, kernel->rsrc1,
                                        kernel->rsrc2, kernel->rsrc3,
                                        kernel->lds_bytes, groups, threads},
                                       fence_address, fence_value);
    end = std::copy(packet.begin(), packet.end(), commands);
    history.add(gpu, arch.gfx, c.queue, Action::dispatch, entry, fence_value,
                c.completed, {kernarg.va, fence_address, groups, threads});
  } else {
    auto packet = abi::signal_packet(arch, fence_address, fence_value);
    end = std::copy(packet.begin(), packet.end(), commands);
  }
  std::array<uint32_t, 4> indirect{0xc0023f00, uint32_t(ib.va),
                                   uint32_t(ib.va >> 32),
                                   uint32_t(end - commands) | (1u << 23)};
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
  while (fence != fence_value) {
    fault.poll();
    hardware.poll();
    if (std::chrono::steady_clock::now() >= deadline)
      throw std::runtime_error(
          "completion fence timeout rptr=" + std::to_string(read_pointer) +
          " wptr=" + std::to_string(write_pointer));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  c.completed = fence_value;
  c.log(Action::complete, fence_address, fence_value);
  for (size_t i = 0; i < buffers.size(); ++i)
    if (!buffers[i].output.empty())
      std::memcpy(buffers[i].output.data(),
                  reinterpret_cast<void *>(data[i]->va),
                  buffers[i].output.size());
}
} // namespace

void validate_dispatch(const KernelImage &kernel, size_t buffers,
                       abi::Dimensions groups, abi::Dimensions threads) {
  // Wave32 with exactly the kernarg pointer in user SGPRs 0 and 1.
  if (buffers > 4096 / sizeof(uint64_t) ||
      kernel.kernarg_size != buffers * sizeof(uint64_t) ||
      !std::has_single_bit(kernel.kernarg_alignment) ||
      kernel.kernarg_alignment > 4096 || !kernel.packed_buffer_args ||
      kernel.properties != 0x408 || ((kernel.rsrc2 >> 1) & 31) != 2 ||
      kernel.entry >= kernel.image.size() || kernel.entry % 256 ||
      kernel.lds_bytes > 65536)
    throw std::invalid_argument("unsupported PM4 kernel ABI");
  const auto max_workgroup = std::min(1024u, kernel.max_workgroup);
  uint32_t workgroup = 1;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!threads[i] || threads[i] > max_workgroup / workgroup || !groups[i] ||
        groups[i] > UINT32_MAX / threads[i])
      throw std::invalid_argument("invalid dispatch dimensions");
    workgroup *= threads[i];
  }
}

void dispatch(const std::filesystem::path &node, Recorder &history,
              const KernelImage &kernel,
              std::span<const DispatchBuffer> buffers, abi::Dimensions groups,
              abi::Dimensions threads) {
  validate_dispatch(kernel, buffers.size(), groups, threads);
  for (const auto &buffer : buffers)
    if (buffer.input.empty() && buffer.output.empty())
      throw std::invalid_argument("empty dispatch buffer");
  execute(node, history, &kernel, buffers, groups, threads);
}

void smoke(const std::filesystem::path &node, Recorder &history) {
  execute(node, history, nullptr, {}, {}, {});
}
} // namespace uka::amd
