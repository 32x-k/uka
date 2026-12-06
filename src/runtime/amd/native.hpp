#pragma once
#include "diagnostics.hpp"
#include "hsaco.hpp"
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
  explicit NativeAllocation(std::unique_ptr<detail::AllocationImpl>) noexcept;
  std::unique_ptr<detail::AllocationImpl> impl;
  friend class NativeDevice;
};
class NativeDevice {
public:
  NativeDevice(const std::filesystem::path &node, Recorder &history);
  ~NativeDevice();
  NativeDevice(const NativeDevice &) = delete;
  NativeDevice &operator=(const NativeDevice &) = delete;
  NativeAllocation allocate(size_t bytes, MemoryDomain domain,
                            bool executable = false);
  DeviceStats stats() const;
  std::string kfd_version() const;
  uint32_t gpu() const;
  uint32_t arch() const;

private:
  std::shared_ptr<detail::DeviceImpl> impl;
  friend class NativeQueue;
};
struct QueueStats {
  uint64_t write_pointer, submitted, completed, read_pointer, ring_waits, slot_waits;
  uint32_t ring_dwords, publication_dwords, gpu, arch, queue;
  size_t slot_count, slots_in_use;
};
struct QueueTimeout final : std::runtime_error {
  uint64_t fence, completed, write_pointer;
  uint64_t read_pointer;
  QueueTimeout(uint64_t fence, uint64_t completed, uint64_t write_pointer,
               uint64_t read_pointer);
};
class NativeQueue {
public:
  static constexpr uint32_t default_ring_dwords = 16384;
  NativeQueue(const NativeDevice &device, size_t slot_count = 2,
              uint32_t ring_dwords = default_ring_dwords,
              uint32_t publication_dwords = 4);
  ~NativeQueue();
  NativeQueue(const NativeQueue &) = delete;
  NativeQueue &operator=(const NativeQueue &) = delete;
  uint64_t submit(const KernelImage &kernel, std::span<const uint64_t> arguments,
                  std::array<uint32_t, 3> groups,
                  std::array<uint32_t, 3> threads,
                  std::chrono::milliseconds timeout =
                      std::chrono::milliseconds(5000));
  uint64_t submit_signal(std::chrono::milliseconds timeout =
                             std::chrono::milliseconds(5000));
  void wait(uint64_t fence, std::chrono::milliseconds timeout =
                                std::chrono::milliseconds(5000));
  void wait_idle(std::chrono::milliseconds timeout =
                     std::chrono::milliseconds(5000));
  QueueStats stats() const;
  uint64_t last_submitted() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  friend class NativeHcqChain;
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
void dispatch(const std::filesystem::path &node, Recorder &history,
              const KernelImage &kernel,
              std::span<const DispatchBuffer> buffers,
              std::array<uint32_t, 3> groups, std::array<uint32_t, 3> threads);
} // namespace uka::amd
