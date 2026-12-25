#pragma once
#include "diagnostics.hpp"
#include "hsaco.hpp"
#include "native_dependencies.hpp"
#include <array>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
namespace uka::amd {
namespace detail {
struct DeviceImpl;
struct FenceState;
struct AllocationImpl;
} // namespace detail
enum class MemoryDomain { vram, visible_vram, gtt, userptr };
struct DeviceStats {
  uint64_t live_allocations, live_bytes, total_allocations;
  uint32_t kfd_major, kfd_minor;
};
class NativeAllocation {
public:
  NativeAllocation(NativeAllocation &&) noexcept;
  NativeAllocation &operator=(NativeAllocation &&) noexcept;
  ~NativeAllocation();
  NativeAllocation(const NativeAllocation &) = delete;
  NativeAllocation &operator=(const NativeAllocation &) = delete;
  uint64_t va() const;
  size_t size() const;
  std::span<std::byte> cpu();
  std::span<const std::byte> cpu() const;

private:
  explicit NativeAllocation(std::shared_ptr<detail::AllocationImpl>) noexcept;
  std::shared_ptr<detail::AllocationImpl> impl;
  friend class NativeDevice;
  friend class NativeSdmaQueue;
};
class NativeDevice {
public:
  NativeDevice(const std::filesystem::path &node, Recorder &history);
  // Acquire another GPU VM on the same KFD file.
  NativeDevice(const std::filesystem::path &node, Recorder &history,
               const NativeDevice &other);
  ~NativeDevice();
  NativeDevice(const NativeDevice &) = delete;
  NativeDevice &operator=(const NativeDevice &) = delete;
  NativeAllocation allocate(size_t bytes, MemoryDomain domain,
                            bool executable = false);
  // Register an existing page-aligned user range without taking ownership of
  // its CPU mapping. The caller must keep the range alive until destruction.
  NativeAllocation register_userptr(void *ptr, size_t bytes);
  NativeAllocation allocate_shared_gtt(size_t bytes, const NativeDevice &other);
  DeviceStats stats() const;
  std::string kfd_version() const;
  uint32_t gpu() const;
  uint32_t arch() const;
  // True when this process already owned the GPU VM for this node, so this
  // context shares the address space (and the page tables) with the runtime
  // that acquired it first. A native queue can then dispatch onto that
  // runtime's buffers by address.
  bool vm_shared() const;

private:
  std::shared_ptr<detail::DeviceImpl> impl;
  friend class NativeQueue;
  friend class NativeSdmaQueue;
};
// Resolve a supported architecture from KFD topology, independently of HIP ordinals.
std::filesystem::path find_native_node(
    uint32_t arch, const std::filesystem::path &topology =
                       "/sys/devices/virtual/kfd/kfd/topology/nodes");

// A token refers to an already published submission. Dependencies can only
// point back to published work, so submissions cannot introduce a cycle.
class NativeFence {
public:
  NativeFence() = default;
  uint32_t value() const { return state ? generation : 0; }
  // Poll the fence's own completion word. A fence lives in a GTT page mapped
  // into every VM this process owns, so the component that awaits one need not
  // be the component that submitted it: a cross-device copy retires on the
  // destination card's SDMA timeline while the issuing stream belongs to the
  // source card. ready() is the poll, wait() is the bounded host wait.
  bool ready() const;
  bool wait(std::chrono::milliseconds timeout) const;

private:
  NativeFence(std::shared_ptr<detail::FenceState> storage, uint32_t value);
  std::shared_ptr<detail::FenceState> state;
  uint32_t generation = 0;
  friend class NativeQueue;
  friend class NativeSdmaQueue;
};

struct QueueStats {
  // `submitted` counts publications and `completed` is the retired fence
  // generation, so they are different units: one publication can carry more
  // than one fence, and a skipped generation never appears in `completed`.
  // `last_published` is the generation of the most recent publication, which is
  // the only thing a drain test may compare `completed` against.
  uint64_t write_pointer, submitted, completed, last_published, read_pointer,
      ring_waits, slot_waits;
  uint32_t ring_dwords, publication_dwords, gpu, arch, queue;
  size_t slot_count, slots_in_use;
  uint64_t host_waits = 0, host_wait_ns = 0;
  // Prebuilt dispatch packets replayed from the queue's cache, see
  // UKA_NATIVE_IB_REPLAY. Both are zero unless that switch is on.
  uint64_t ib_replays = 0, ib_builds = 0;
  // Drained-doorbell count (UKA_NATIVE_PERF): a doorbell that found the last
  // *published fence generation* already retired, i.e. the GPU had nothing to
  // run when the host published. The count is exact. There is deliberately no
  // idle *time* next to it: the only clock this thread can read is the host
  // clock, and it observes a completion when it polls, not when the GPU wrote
  // it. The host-clock accumulator that used to live here (`exposed_idle_ns`)
  // read 0.000 for a deliberate 1 ms gap, so it is removed rather than kept as
  // a number nobody should use. Idle time is measured on the GPU clock below.
  uint64_t empty_submits = 0;
  // GPU-timestamp probe (UKA_NATIVE_GPU_TS): the drain question answered on the
  // GPU timeline. Every publication writes a clock stamp at its first packet,
  // one after a WAIT_REG_MEM packet when it has one, and one before its
  // completion fence. `gpu_busy_ns` is executing time only (the wait is taken
  // out), `gpu_wait_ns` is the WAIT_REG_MEM time, and `gpu_idle_ns` is the time
  // between one publication's executing end and the next one's executing
  // start, so busy + wait + idle covers the window. All of these are per queue:
  // two queues that overlap must not be summed into a GPU-wide figure. Use
  // gpu_intervals() and merge_gpu_intervals() for the GPU-wide answer.
  uint64_t gpu_idle_ns = 0, gpu_idle_max_ns = 0, gpu_busy_ns = 0;
  uint64_t gpu_wait_ns = 0, gpu_wait_max_ns = 0;
  uint64_t gpu_gaps = 0, gpu_stamp_errors = 0, gpu_clock_hz = 0;
  // Publications that went out without stamps because the table was a full
  // window behind. Nonzero means the window is incomplete.
  uint64_t gpu_stamp_dropped = 0;
  // Entries in the per-publication stamp table. A probe that publishes more
  // than this exercises the wrap.
  uint64_t gpu_stamp_entries = 0;
  // Publications that took a stamp entry, publications whose entry has been
  // read back, and publications that were abandoned between reserving an entry
  // and publishing (a failed submission). `written` larger than `read` means
  // the window has publications whose stamps were never collected, so the
  // window is incomplete and must not be quoted as an idle figure.
  uint64_t gpu_stamp_written = 0, gpu_stamp_read = 0, gpu_stamp_skipped = 0;
  detail::DependencyStats dependencies{};
};
// One interval of real execution, on the GPU clock of one device, converted to
// nanoseconds with the calibrating queue's measured rate. Intervals from
// different queues of the same device share a clock and can be merged; see
// merge_gpu_intervals().
struct GpuInterval {
  uint64_t start_ns = 0, end_ns = 0;
};
// One dispatch measured between two GPU-clock writes (UKA_NATIVE_GPU_KERNELS).
// Diagnostic-only: each dispatch gets a RELEASE_MEM start and end stamp, so an
// instrumented run is slower than the default path and the interval includes
// that stamp's boundary. `index` is monotonic in submission order on one queue.
struct KernelTiming {
  uint64_t index = 0;
  uint32_t gpu = 0, queue = 0;
  uint64_t start_ns = 0, end_ns = 0;
  std::string name;
};
// The GPU-wide answer for one device: the union of every queue's executing
// intervals (compute and SDMA), the uncovered time inside the window, and the
// same uncovered time after subtracting the smallest gap the hardware leaves
// when the host feeds it continuously.
struct GpuWindow {
  uint64_t start_ns = 0, end_ns = 0;
  uint64_t busy_ns = 0;        // union of executing intervals
  uint64_t idle_ns = 0;        // uncovered time inside [start_ns, end_ns]
  uint64_t recoverable_ns = 0; // uncovered minus one floor gap per gap
  uint64_t gaps = 0;
  uint64_t min_gap_ns = 0, p1_gap_ns = 0, p5_gap_ns = 0, median_gap_ns = 0;
  size_t intervals = 0, queues = 0;
};
// `floor_ns` is the hardware submission interval measured when the host feeds
// the queue back to back (probe `GPU_TS_FLOOD`, or UKA_NATIVE_MIN_GAP_NS). A gap
// shorter than that cannot be recovered by any launch mechanism, so it is not
// counted as opportunity. `floor_ns == 0` subtracts nothing.
GpuWindow merge_gpu_intervals(std::span<const GpuInterval> intervals,
                              uint64_t floor_ns = 0);
// A queue is drained when every fence generation it published has retired and
// no slot is still in flight. Comparing `submitted` with `completed` was a unit
// mismatch that read as "never drained" once a publication carried more than
// one fence, and as "drained" for a queue that had published nothing yet.
inline bool queue_drained(const QueueStats &stats) {
  return !stats.slots_in_use &&
         (!stats.last_published || stats.completed >= stats.last_published);
}
struct QueueTimeout final : std::runtime_error {
  uint64_t fence, completed, write_pointer;
  uint64_t read_pointer;
  QueueTimeout(uint64_t fence, uint64_t completed, uint64_t write_pointer,
               uint64_t read_pointer);
};
// Diagnostic-only view of one compute queue, for the R2 capability probe. The
// serving path never calls it: it exists so a probe can build and publish a
// command from the device and establish whether the host doorbell write is the
// only remaining step of a GPU-initiated launch.
struct RingProbeView {
  uint64_t ring_va = 0;
  uint64_t wptr_va = 0;
  uint64_t rptr_va = 0;
  uint64_t fence_va = 0;
  uint64_t write = 0;
  const uint32_t *host = nullptr; // CPU mapping of the ring
  uint32_t ring_dwords = 0;
  uint32_t publication_dwords = 0;
  uint32_t gpu = 0;
  uint32_t arch = 0;
  uint32_t queue = 0;
};
class NativeQueue {
public:
  static constexpr uint32_t default_ring_dwords = 16384;
  NativeQueue(const NativeDevice &device, size_t slot_count = 2,
              uint32_t ring_dwords = default_ring_dwords,
              uint32_t publication_dwords = 4,
              const NativeDevice *fence_peer = nullptr);
  ~NativeQueue();
  NativeQueue(const NativeQueue &) = delete;
  NativeQueue &operator=(const NativeQueue &) = delete;
  uint64_t submit(const KernelImage &kernel, std::span<const uint64_t> arguments,
                  std::array<uint32_t, 3> groups,
                  std::array<uint32_t, 3> threads,
                  std::chrono::milliseconds timeout =
                      std::chrono::milliseconds(5000));
  uint64_t submit_bytes(const KernelImage &kernel,
                        std::span<const std::byte> arguments,
                        std::array<uint32_t, 3> groups,
                        std::array<uint32_t, 3> threads,
                        std::chrono::milliseconds timeout =
                            std::chrono::milliseconds(5000),
                        uint32_t dynamic_lds = 0,
                        std::span<const detail::Region> regions = {});
  bool tracks_dependencies() const;
  NativeFence published_fence(uint64_t fence);
  void flush(std::chrono::milliseconds timeout =
                 std::chrono::milliseconds(5000));
  uint64_t submit_after(const NativeFence &dependency, const KernelImage &kernel,
                        std::span<const uint64_t> arguments,
                        std::array<uint32_t, 3> groups,
                        std::array<uint32_t, 3> threads,
                        std::chrono::milliseconds timeout =
                            std::chrono::milliseconds(5000));
  uint64_t submit_after_bytes(const NativeFence &dependency,
                              const KernelImage &kernel,
                              std::span<const std::byte> arguments,
                              std::array<uint32_t, 3> groups,
                              std::array<uint32_t, 3> threads,
                              std::chrono::milliseconds timeout =
                                  std::chrono::milliseconds(5000));
  uint64_t submit_signal(std::chrono::milliseconds timeout =
                             std::chrono::milliseconds(5000));
  // Hardware-only memory synchronization primitives. Both packets retire in
  // queue order and publish this queue's ordinary completion fence.
  uint64_t submit_write32(uint64_t address, uint32_t value,
                          std::chrono::milliseconds timeout =
                              std::chrono::milliseconds(5000));
  uint64_t submit_wait32(uint64_t address, uint32_t value, uint32_t function,
                         uint32_t mask,
                         std::chrono::milliseconds timeout =
                             std::chrono::milliseconds(5000));
  uint64_t submit_wait(const NativeFence &dependency,
                       std::chrono::milliseconds timeout =
                           std::chrono::milliseconds(5000));
  void wait(uint64_t fence, std::chrono::milliseconds timeout =
                                std::chrono::milliseconds(5000));
  void wait_idle(std::chrono::milliseconds timeout =
                     std::chrono::milliseconds(5000));
  QueueStats stats() const;
  // Executing intervals retained since the last reset, on this queue's GPU
  // clock. Diagnostic-only; empty unless UKA_NATIVE_GPU_TS is on. Merge the
  // queues of one device with merge_gpu_intervals() to get the GPU-wide idle.
  std::vector<GpuInterval> gpu_intervals() const;
  // Diagnostic-only: one entry per dispatch since the last reset, empty unless
  // UKA_NATIVE_GPU_KERNELS is on. The start and end stamps are RELEASE_MEM
  // packets, so the interval is the dispatch plus the stamp boundary and a run
  // with this on is slower than the default path; pair it with an uninstrumented
  // run of the same shape. Kernel names come from the loaded image.
  std::vector<KernelTiming> kernel_timings() const;
  // Diagnostic-only: publish one raw PM4 indirect buffer, appending this
  // queue's completion signal, and return its fence. The buffer is copied into
  // a queue-owned allocation, so the caller keeps ownership of its own vector.
  // It exists for the kernel-boundary probe and is not part of the serving
  // path; nothing calls it unless an experiment asks.
  uint64_t submit_probe_ib(std::span<const uint32_t> commands,
                           std::chrono::milliseconds timeout);
  // GPU address of the allocation that carries that raw PM4 stream. A memory
  // exception names an address, and the first question is whether it is this
  // buffer (the command processor could not read its commands) or the code
  // image (the dispatch named the wrong entry). Diagnostic-only, zero before
  // the first submit_probe_ib().
  uint64_t probe_ib_va() const;
  // Restart the GPU-timestamp accumulators (including the retained intervals)
  // at a measurement window boundary. Diagnostic-only, and only meaningful with
  // UKA_NATIVE_GPU_TS.
  void reset_gpu_ts();
  uint64_t poll_completed();
  uint64_t last_submitted() const;
  // Diagnostic-only, see RingProbeView.
  RingProbeView probe_ring() const;
  // The write pointer as the control page currently holds it. After a
  // device-authored publication this is ahead of the host's own counter.
  uint64_t probe_control_wptr();
  // Diagnostic-only: publish one GPU-clock write and return the raw counter
  // value. Lets a probe validate the timestamp packet and measure the counter
  // rate without a kernel. Returns 0 when the GPU-clock write did not land.
  uint64_t probe_gpu_clock();
  // Diagnostic-only: the GPU clock rate this queue calibrated at creation,
  // in Hz. Zero when UKA_NATIVE_GPU_TS is off or the calibration failed.
  uint64_t probe_gpu_clock_hz() const;
  // Every queue on one device must report intervals in the same epoch and at
  // the same rate, or the overlay's union is meaningless: the counter's
  // absolute value is ~1e9 s (machine uptime), so a 2e-5 relative rate
  // difference between two queues puts their epochs tens of seconds apart. The
  // shim measures the tick offset once, bracketed by readings on the device's
  // reference queue, and installs it here.
  void align_clock(uint64_t reference_ticks, uint64_t own_ticks,
                   double ticks_per_ns);
  // Ring the doorbell with probe_control_wptr(). Returns the value written.
  uint64_t probe_ring_doorbell();
  // Diagnostic-only: allocate the process doorbell page as a KFD BO with
  // KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL and map it into this queue's GPU VM.
  // Returns the GPU VA of the page base; add probe_doorbell_offset() for this
  // queue's doorbell. The allocation is owned by the queue and freed with it.
  uint64_t probe_gpu_doorbell();
  // This queue's offset within the process doorbell page.
  uint64_t probe_doorbell_offset() const;
  // The BO's mmap offset and whether the CPU mapping came from the BO. Current
  // kernels map doorbell BOs as sg tables without a struct page, so this is
  // false and the CPU mapping comes from /dev/kfd. Diagnostic only.
  uint64_t probe_doorbell_mmap_offset() const;
  bool probe_doorbell_cpu_from_bo() const;
  // Write the doorbell through the process doorbell page mapping. The GPU sees
  // the same page through the BO; the host sees it through /dev/kfd because
  // the BO's GEM mmap is not CPU-faultable. Returns false when no CPU mapping
  // exists.
  bool probe_ring_gpu_doorbell(uint64_t value);
  // Reserve a completion-fence number for a packet the device publishes. The
  // next host submission starts after it, so a device-authored signal does not
  // collide with the queue's ordinary fence sequence.
  void probe_reserve_fence(uint64_t fence);
  // Poll the queue's memory and hardware exception events. Throws on a fault.
  void probe_poll_exceptions();
  // Adopt the control write pointer as the host publication position after a
  // device-authored packet advanced it. Diagnostic only.
  void probe_sync_write();
  // Load a kernel image into this queue's VM and return its entry address, so a
  // device-authored packet can name a kernel the host never launched.
  uint64_t probe_code_entry(const KernelImage &kernel);
  // Base GPU address of the load image that carries this kernel, so an ELF
  // symbol value from the same module resolves to a device address.
  uint64_t image_va(const KernelImage &kernel);
  // Copy host bytes to an arbitrary GPU address in this queue's VM (a module's
  // device globals, for instance). Retires in queue order.
  uint64_t submit_write_bytes(uint64_t address, std::span<const std::byte> bytes,
                              std::chrono::milliseconds timeout =
                                  std::chrono::milliseconds(5000));

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  friend class NativeHcqChain;
};

// The SDMA queue's half of the GPU-timestamp probe. An SDMA publication is
// [start stamp][POLL_REGMEM][wait stamp][flush][copies][end stamp][fence], so
// the same three numbers as a compute publication: executing time, WAIT_REGMEM
// time, and the interval the overlay merges. All zero unless
// UKA_NATIVE_GPU_TS is on.
struct SdmaQueueStats {
  uint32_t submitted = 0, completed = 0, queue = 0, gpu = 0;
  uint64_t gpu_busy_ns = 0, gpu_wait_ns = 0, gpu_clock_hz = 0;
  uint64_t gpu_stamp_errors = 0, gpu_stamp_dropped = 0;
  uint64_t gpu_stamp_entries = 0;
  // False until the shim has shifted this queue's global counter into the
  // device's compute-clock epoch. Intervals from an unaligned copy queue must
  // not be merged with compute intervals: the epochs differ by a constant that
  // can be tens of minutes.
  bool clock_aligned = false;
};

// Single producer, like NativeQueue. Allocations and dependencies are retained
// until the submitted copies complete or the queue is destroyed.
class NativeSdmaQueue {
public:
  explicit NativeSdmaQueue(const NativeDevice &device,
                           const NativeDevice *fence_peer = nullptr,
                           uint32_t ring_dwords = 16384);
  ~NativeSdmaQueue();
  NativeSdmaQueue(const NativeSdmaQueue &) = delete;
  NativeSdmaQueue &operator=(const NativeSdmaQueue &) = delete;
  NativeFence copy(const NativeAllocation &source,
                   const NativeAllocation &destination, size_t bytes,
                   const NativeFence &dependency = {},
                   std::chrono::milliseconds timeout =
                       std::chrono::milliseconds(5000));
  NativeFence copy(const NativeAllocation &source, size_t source_offset,
                   const NativeAllocation &destination, size_t destination_offset,
                   size_t bytes, const NativeFence &dependency = {},
                   std::chrono::milliseconds timeout =
                       std::chrono::milliseconds(5000));
  void wait(const NativeFence &fence, std::chrono::milliseconds timeout =
                                         std::chrono::milliseconds(5000));
  bool complete(const NativeFence &fence);
  // True when this queue's timeline is the one that retires `fence`.
  bool owns(const NativeFence &fence) const;
  // The copy engine reads a global counter and the compute queue reads the
  // device's own clock: the same rate, a different epoch (measured, not
  // assumed -- tools/native_gpu_ts_probe.cpp --extended). The overlay needs one
  // epoch per device, so the shim measures the offset once and installs it
  // here. `reference_ticks` is the compute queue's reading taken around
  // `own_ticks`, and `ticks_per_ns` is that queue's calibrated rate, which both
  // queues then share so their intervals cannot drift apart.
  void align_clock(uint64_t reference_ticks, uint64_t own_ticks,
                   double ticks_per_ns);
  // Diagnostic-only, see SdmaQueueStats.
  SdmaQueueStats stats() const;
  // Executing intervals retained since the last reset, on the GPU clock this
  // queue calibrated at creation. Merge with the compute queues of the same
  // device via merge_gpu_intervals().
  std::vector<GpuInterval> gpu_intervals() const;
  void reset_gpu_ts();
  // One publication whose only packet is a clock write, and the counter value
  // it produced. Diagnostic-only, for checking that the copy engine and the
  // compute queues read the same counter.
  uint64_t probe_gpu_clock();

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

struct HcqChainStep {
  const KernelImage *kernel;
  std::vector<uint64_t> arguments;
  std::array<uint32_t, 3> groups, threads;
};
struct HcqReplayStep {
  std::optional<std::span<const uint64_t>> arguments;
  std::optional<std::array<uint32_t, 3>> groups;
};
struct HcqChainStats {
  uint64_t template_hash, replay_count, last_fence;
  size_t steps, template_dwords, slot_count, slots_in_flight;
};
class NativeHcqChain {
public:
  NativeHcqChain(NativeQueue &queue, std::span<const HcqChainStep> steps,
                 size_t slot_count = 0);
  ~NativeHcqChain();
  NativeHcqChain(const NativeHcqChain &) = delete;
  NativeHcqChain &operator=(const NativeHcqChain &) = delete;
  uint64_t replay(std::span<const HcqReplayStep> updates,
                  std::chrono::milliseconds timeout =
                      std::chrono::milliseconds(5000));
  HcqChainStats stats() const;
  std::vector<uint32_t> immutable_template() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
// A single process owns one VM and one compute queue for the smoke transaction.
void smoke(const std::filesystem::path &node, Recorder &history);
// P1b supports kernels whose entire explicit argument list is buffer pointers.
// Input data is copied in before publication; output is copied out after EOP.
struct DispatchBuffer {
  std::span<const std::byte> input;
  std::span<std::byte> output;
  bool vram;
};
void validate_dispatch(const KernelImage &kernel, size_t buffers,
                       std::array<uint32_t, 3> groups,
                       std::array<uint32_t, 3> threads);
void validate_hcq_dispatch(const KernelImage &kernel, size_t argument_words,
                           std::array<uint32_t, 3> groups,
                           std::array<uint32_t, 3> threads);
void validate_dispatch_bytes(const KernelImage &kernel, size_t argument_bytes,
                             std::array<uint32_t, 3> groups,
                             std::array<uint32_t, 3> threads);
void dispatch(const std::filesystem::path &node, Recorder &history,
              const KernelImage &kernel,
              std::span<const DispatchBuffer> buffers,
              std::array<uint32_t, 3> groups, std::array<uint32_t, 3> threads);
} // namespace uka::amd
