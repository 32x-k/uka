// R2 capability probe: can a GPU kernel initiate the next GPU kernel launch on
// this machine, through public interfaces only?
//
// The mechanism under test is the one libhsakmt uses for MES user queues: KFD
// lets a process allocate its doorbell page as a BO with
// KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL and map that BO into a GPU VM. A shader can
// then write the queue's doorbell with one 64-bit store.
//
// The probe separates the claims:
//
//   1. The doorbell BO can be allocated and mapped into the GPU VM.
//   2. A host write through the doorbell page still dispatches a GPU-authored
//      packet.
//   3. A GPU store to the same address dispatches that packet with no host
//      doorbell write at all.
//   4. Repeating (3) a thousand times loses, duplicates, or faults nothing.
//   5. A bounded device-side chain re-arms itself with no host writes.
//
// The verdict follows from (3), never from the DRM userqueue advertisement.
#include "abi/pm4.hpp"
#include "hsaco.hpp"
#include "native.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <drm/amdgpu_drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {

using uka::amd::KernelImage;
using uka::amd::MemoryDomain;
using uka::amd::NativeAllocation;
using uka::amd::NativeDevice;
using uka::amd::NativeQueue;
using uka::amd::RingProbeView;

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void require(bool condition, const char *message) {
  if (!condition)
    throw Failure(message);
}

std::uint32_t arch_value(std::string_view name) {
  if (name == "gfx1201")
    return 120001;
  if (name == "gfx1151")
    return 110501;
  throw Failure("unsupported arch name");
}

std::vector<std::byte> read_file(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw Failure("cannot open HSACO");
  const std::string data{std::istreambuf_iterator<char>(file),
                         std::istreambuf_iterator<char>()};
  const auto *first = reinterpret_cast<const std::byte *>(data.data());
  return {first, first + data.size()};
}

std::uint32_t signature_of(std::uint64_t choice) {
  return choice ? 0x5a5a5a5au : 0xa5a5a5a5u;
}

std::uint32_t checksum_of(const std::uint64_t *selector,
                          std::size_t words) {
  std::uint64_t checksum = 0;
  for (std::size_t i = 0; i < words; ++i)
    checksum ^= selector[i] + i * 0x9e3779b97f4a7c15ull;
  return std::uint32_t(checksum & 1ull);
}

// --- question 1: DRM userqueue advertisement (informational only) ----------

struct DrmCapability {
  std::string node;
  std::uint32_t device_id = 0;
  std::uint32_t family = 0;
  std::uint32_t userq_ip_mask = 0;
  std::array<std::uint32_t, 3> userq_slots{};
  std::uint32_t shadow_size = 0, csa_size = 0;
  std::string error;
};

bool drm_query(int fd, std::uint32_t query, void *out, std::uint32_t size,
               std::uint32_t ip = 0) {
  drm_amdgpu_info info{};
  info.return_pointer = reinterpret_cast<std::uint64_t>(out);
  info.return_size = size;
  info.query = query;
  info.query_hw_ip.type = ip;
  return ::ioctl(fd, DRM_IOCTL_AMDGPU_INFO, &info) == 0;
}

DrmCapability query_drm(const std::string &node) {
  DrmCapability result;
  result.node = node;
  const int fd = ::open(node.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    result.error = std::strerror(errno);
    return result;
  }
  drm_amdgpu_info_device device{};
  if (!drm_query(fd, AMDGPU_INFO_DEV_INFO, &device, sizeof device)) {
    result.error = std::strerror(errno);
    ::close(fd);
    return result;
  }
  result.device_id = device.device_id;
  result.family = device.family;
  result.userq_ip_mask = device.userq_ip_mask;
  result.shadow_size = device.shadow_size;
  result.csa_size = device.csa_size;
  for (std::uint32_t ip = 0; ip < 3; ++ip) {
    drm_amdgpu_info_hw_ip hw{};
    if (drm_query(fd, AMDGPU_INFO_HW_IP_INFO, &hw, sizeof hw, ip))
      result.userq_slots[ip] = hw.userq_num_slots;
  }
  ::close(fd);
  return result;
}

std::vector<DrmCapability> probe_capability() {
  std::vector<DrmCapability> out;
  for (int index = 128; index <= 130; ++index) {
    const std::string node = "/dev/dri/renderD" + std::to_string(index);
    if (!std::filesystem::exists(node))
      continue;
    out.push_back(query_drm(node));
  }
  return out;
}

struct BusySample {
  bool available = false;
  std::uint32_t percent = 0;
};

// gpu_busy_percent lives on the card node, so match the render node through the
// card's own drm/ directory rather than assuming an index.
BusySample sample_busy(const std::string &render_node) {
  BusySample result;
  const std::string name = std::filesystem::path(render_node).filename();
  std::error_code error;
  for (const auto &entry :
       std::filesystem::directory_iterator("/sys/class/drm", error)) {
    const std::string file = entry.path().filename();
    if (file.rfind("card", 0) != 0 || file.find('-') != std::string::npos)
      continue;
    if (!std::filesystem::exists(entry.path() / "device" / "drm" / name))
      continue;
    std::ifstream in(entry.path() / "device" / "gpu_busy_percent");
    in >> result.percent;
    result.available = bool(in);
    return result;
  }
  return result;
}

// --- shared setup ----------------------------------------------------------

struct Kernels {
  KernelImage author, write_a, write_b, chain;
};

Kernels load_kernels(const std::vector<std::byte> &bytes,
                     std::string_view arch) {
  return {uka::amd::load_hsaco(bytes, arch, "uka_r2_author"),
          uka::amd::load_hsaco(bytes, arch, "uka_r2_write_a"),
          uka::amd::load_hsaco(bytes, arch, "uka_r2_write_b"),
          uka::amd::load_hsaco(bytes, arch, "uka_r2_chain")};
}

constexpr std::array<std::uint32_t, 3> groups{1, 1, 1};
constexpr std::array<std::uint32_t, 3> threads{1, 1, 1};

struct QueueSetup {
  QueueSetup(NativeDevice &device, std::uint32_t ring_dwords)
      : queue(device, 2, ring_dwords, 4) {}
  NativeQueue queue;
};

std::array<std::uint64_t, 12>
author_arguments(const RingProbeView &view, std::uint64_t selector,
                 std::uint64_t ib_a, std::uint64_t ib_a_dwords,
                 std::uint64_t ib_b, std::uint64_t ib_b_dwords,
                 std::uint64_t status, std::uint64_t doorbell,
                 std::uint64_t ring_doorbell) {
  return {view.ring_va, view.ring_dwords, view.wptr_va, selector, 8,
          ib_a,          ib_a_dwords,       ib_b,         ib_b_dwords,
          status,        doorbell,          ring_doorbell};
}

struct PacketPair {
  std::vector<std::uint32_t> a, b;
};

PacketPair build_packets(NativeQueue &queue, const Kernels &kernels,
                         std::uint32_t arch, std::uint64_t fence_va,
                         std::uint32_t fence_value, std::uint64_t args_a,
                         std::uint64_t args_b) {
  const auto traits = uka::amd::abi::pm4(arch);
  const auto a = uka::amd::abi::dispatch_packet(
      traits,
      {queue.probe_code_entry(kernels.write_a), args_a, 0, kernels.write_a.rsrc1,
       kernels.write_a.rsrc2, kernels.write_a.rsrc3, kernels.write_a.lds_bytes,
       groups, threads},
      fence_va, fence_value);
  const auto b = uka::amd::abi::dispatch_packet(
      traits,
      {queue.probe_code_entry(kernels.write_b), args_b, 0, kernels.write_b.rsrc1,
       kernels.write_b.rsrc2, kernels.write_b.rsrc3, kernels.write_b.lds_bytes,
       groups, threads},
      fence_va, fence_value);
  return {{a.begin(), a.end()}, {b.begin(), b.end()}};
}

void upload_packets(NativeAllocation &ib_a, NativeAllocation &ib_b,
                    const PacketPair &packets) {
  std::memcpy(ib_a.cpu().data(), packets.a.data(),
              packets.a.size() * sizeof(std::uint32_t));
  std::memcpy(ib_b.cpu().data(), packets.b.data(),
              packets.b.size() * sizeof(std::uint32_t));
}

struct Prepared {
  explicit Prepared(NativeDevice &device)
      : out(device.allocate(4096, MemoryDomain::visible_vram)),
        selector(device.allocate(4096, MemoryDomain::gtt)),
        status(device.allocate(4096, MemoryDomain::gtt)),
        launches(device.allocate(4096, MemoryDomain::gtt)),
        ib_a(device.allocate(4096, MemoryDomain::gtt, true)),
        ib_b(device.allocate(4096, MemoryDomain::gtt, true)),
        args_a(device.allocate(4096, MemoryDomain::gtt)),
        args_b(device.allocate(4096, MemoryDomain::gtt)) {}
  NativeAllocation out, selector, status, launches, ib_a, ib_b, args_a, args_b;
  RingProbeView view;
  std::uint64_t doorbell_va = 0, doorbell = 0;
  std::uint32_t expected = 0, unexpected = 0;
  std::uint64_t choice = 0;
};

Prepared prepare(NativeDevice &device, NativeQueue &queue,
                 const Kernels &kernels, std::uint64_t selector_seed,
                 bool flip_selector) {
  Prepared p(device);
  p.view = queue.probe_ring();
  p.doorbell_va = queue.probe_gpu_doorbell();
  p.doorbell = p.doorbell_va + queue.probe_doorbell_offset();
  std::printf("R2_DOORBELL va=0x%llx offset=0x%llx mmap_offset=0x%llx "
              "cpu_from_bo=%d\n",
              (unsigned long long)p.doorbell_va,
              (unsigned long long)queue.probe_doorbell_offset(),
              (unsigned long long)queue.probe_doorbell_mmap_offset(),
              int(queue.probe_doorbell_cpu_from_bo()));

  auto *out_words = reinterpret_cast<std::uint32_t *>(p.out.cpu().data());
  out_words[0] = 0xdeadbeefu;
  auto *selector_words = reinterpret_cast<std::uint64_t *>(p.selector.cpu().data());
  for (std::size_t i = 0; i < 8; ++i)
    selector_words[i] = selector_seed * (i + 1);
  if (flip_selector)
    selector_words[0] ^= 1ull;
  std::memset(p.status.cpu().data(), 0, p.status.size());
  std::memset(p.launches.cpu().data(), 0, p.launches.size());
  std::memset(p.args_a.cpu().data(), 0, p.args_a.size());
  std::memset(p.args_b.cpu().data(), 0, p.args_b.size());
  const std::uint64_t out_va = p.out.va();
  const std::uint64_t launches_va = p.launches.va();
  const std::array<std::uint64_t, 2> args_a{out_va, launches_va};
  const std::array<std::uint64_t, 2> args_b{out_va, launches_va};
  std::memcpy(p.args_a.cpu().data(), args_a.data(), sizeof args_a);
  std::memcpy(p.args_b.cpu().data(), args_b.data(), sizeof args_b);

  p.choice = checksum_of(selector_words, 8);
  p.expected = signature_of(p.choice);
  p.unexpected = signature_of(!p.choice);
  (void)kernels;
  return p;
}

// --- host write through the doorbell page -----------------------------------

struct HostWriteResult {
  bool used_gpu_page = false;
  std::uint64_t position = 0;
  std::uint64_t completed_after = 0;
  std::uint32_t out_after = 0;
  std::uint32_t expected = 0;
  std::uint64_t host_writes = 0;
};

HostWriteResult run_host_write(NativeDevice &device,
                               uka::amd::Recorder &history,
                               const Kernels &kernels, std::uint32_t arch,
                               std::chrono::milliseconds timeout) {
  QueueSetup setup(device, NativeQueue::default_ring_dwords);
  (void)history;
  auto &queue = setup.queue;
  auto p = prepare(device, queue, kernels, 0x0101010101010101ull, false);

  const std::uint64_t f_author = queue.last_submitted() + 1;
  const std::uint64_t f_gpu = f_author + 1;
  const auto packets = build_packets(queue, kernels, arch, p.view.fence_va,
                                     std::uint32_t(f_gpu), p.args_a.va(),
                                     p.args_b.va());
  upload_packets(p.ib_a, p.ib_b, packets);

  const auto args = author_arguments(p.view, p.selector.va(), p.ib_a.va(),
                                     std::uint32_t(packets.a.size()),
                                     p.ib_b.va(),
                                     std::uint32_t(packets.b.size()),
                                     p.status.va(), p.doorbell, 0);
  const std::uint64_t submitted = queue.submit_bytes(
      kernels.author, std::as_bytes(std::span(args)), groups, threads, timeout);
  require(submitted == f_author, "author fence");
  queue.probe_reserve_fence(f_gpu);
  queue.wait(f_author, timeout);

  HostWriteResult result;
  result.position = queue.probe_control_wptr();
  std::printf("R2_HOSTWRITE_BEGIN position=%llu\n",
              (unsigned long long)result.position);
  result.used_gpu_page = queue.probe_ring_gpu_doorbell(result.position);
  if (!result.used_gpu_page)
    queue.probe_ring_doorbell();
  std::printf("R2_HOSTWRITE_END used_gpu_page=%d\n",
              int(result.used_gpu_page));
  result.host_writes = 1;
  queue.wait(f_gpu, timeout);
  result.completed_after = queue.poll_completed();
  result.out_after =
      *reinterpret_cast<const std::uint32_t *>(p.out.cpu().data());
  result.expected = p.expected;
  require(result.out_after == p.expected, "host-mapped doorbell dispatch");
  return result;
}

// --- device store to the doorbell ------------------------------------------

struct DeviceResult {
  bool author_completed = false;
  bool packet_published = false;
  std::uint64_t device_choice = 0;
  std::uint64_t checksum = 0;
  std::uint64_t position = 0;
  std::uint64_t control_wptr = 0;
  std::uint32_t packet[4]{};
  std::uint64_t chosen_ib = 0;
  std::uint32_t chosen_ib_dwords = 0;
  std::uint64_t host_doorbells = 0;
  std::uint64_t completed_after = 0;
  std::uint32_t out_after = 0;
  std::uint32_t expected = 0;
  std::uint32_t unexpected = 0;
  std::uint64_t launches = 0;
};

DeviceResult run_device_write(NativeDevice &device,
                              uka::amd::Recorder &history,
                              const Kernels &kernels, std::uint32_t arch,
                              bool flip_selector,
                              std::chrono::milliseconds timeout) {
  QueueSetup setup(device, NativeQueue::default_ring_dwords);
  (void)history;
  auto &queue = setup.queue;
  auto p = prepare(device, queue, kernels, 0x0101010101010101ull,
                   flip_selector);

  const std::uint64_t f_author = queue.last_submitted() + 1;
  const std::uint64_t f_gpu = f_author + 1;
  const auto packets = build_packets(queue, kernels, arch, p.view.fence_va,
                                     std::uint32_t(f_gpu), p.args_a.va(),
                                     p.args_b.va());
  upload_packets(p.ib_a, p.ib_b, packets);

  const auto args = author_arguments(p.view, p.selector.va(), p.ib_a.va(),
                                     std::uint32_t(packets.a.size()),
                                     p.ib_b.va(),
                                     std::uint32_t(packets.b.size()),
                                     p.status.va(), p.doorbell, 1);
  const std::uint64_t submitted = queue.submit_bytes(
      kernels.author, std::as_bytes(std::span(args)), groups, threads, timeout);
  require(submitted == f_author, "author fence");
  queue.probe_reserve_fence(f_gpu);
  queue.wait(f_gpu, timeout);

  DeviceResult result;
  result.author_completed = true;
  const auto *status_words =
      reinterpret_cast<const std::uint64_t *>(p.status.cpu().data());
  result.checksum = status_words[1];
  result.position = status_words[2];
  result.device_choice = status_words[3];
  result.control_wptr = queue.probe_control_wptr();
  const std::uint32_t index =
      std::uint32_t(result.position & (p.view.ring_dwords - 1));
  for (int i = 0; i < 4; ++i)
    result.packet[i] = p.view.host[index + i];
  result.chosen_ib =
      (std::uint64_t(result.packet[2]) << 32) | result.packet[1];
  result.chosen_ib_dwords = result.packet[3] & 0xffffffu;
  result.packet_published = result.packet[0] == 0xc0023f00u &&
                            result.control_wptr == result.position + 4;
  result.host_doorbells = 0;
  result.completed_after = queue.poll_completed();
  result.out_after =
      *reinterpret_cast<const std::uint32_t *>(p.out.cpu().data());
  result.expected = p.expected;
  result.unexpected = p.unexpected;
  result.launches =
      *reinterpret_cast<const std::uint64_t *>(p.launches.cpu().data());
  require(result.packet_published, "device-authored packet was not published");
  require(result.device_choice == p.choice, "device choice disagrees with host");
  require(result.out_after == p.expected, "device doorbell dispatch");
  require(result.out_after != p.unexpected, "device dispatched the other kernel");
  require(result.launches == 1, "device dispatch count");
  return result;
}

// --- 1000 repetitions ------------------------------------------------------

struct LoopResult {
  std::uint64_t iterations = 0;
  std::uint64_t misses = 0;
  std::uint64_t duplicates = 0;
  std::uint64_t faults = 0;
  std::uint64_t host_doorbells = 0;
  std::uint64_t final_wptr = 0;
  std::uint64_t launches = 0;
};

LoopResult run_loop(NativeDevice &device, uka::amd::Recorder &history,
                    const Kernels &kernels, std::uint32_t arch,
                    std::uint64_t iterations,
                    std::chrono::milliseconds timeout) {
  QueueSetup setup(device, 1u << 16);
  (void)history;
  auto &queue = setup.queue;
  auto p = prepare(device, queue, kernels, 0x0101010101010101ull, false);
  auto *out_words = reinterpret_cast<std::uint32_t *>(p.out.cpu().data());
  auto *launch_words = reinterpret_cast<std::uint64_t *>(p.launches.cpu().data());

  LoopResult result;
  result.iterations = iterations;
  for (std::uint64_t i = 0; i < iterations; ++i) {
    out_words[0] = 0xdeadbeefu;
    const std::uint64_t f_author = queue.last_submitted() + 1;
    const std::uint64_t f_gpu = f_author + 1;
    const auto packets = build_packets(queue, kernels, arch, p.view.fence_va,
                                       std::uint32_t(f_gpu), p.args_a.va(),
                                       p.args_b.va());
    upload_packets(p.ib_a, p.ib_b, packets);
    const auto args = author_arguments(p.view, p.selector.va(), p.ib_a.va(),
                                       std::uint32_t(packets.a.size()),
                                       p.ib_b.va(),
                                       std::uint32_t(packets.b.size()),
                                       p.status.va(), p.doorbell, 1);
    const std::uint64_t submitted = queue.submit_bytes(
        kernels.author, std::as_bytes(std::span(args)), groups, threads,
        timeout);
    require(submitted == f_author, "author fence");
    queue.probe_reserve_fence(f_gpu);
    try {
      queue.wait(f_gpu, timeout);
    } catch (...) {
      ++result.faults;
      throw;
    }
    if (out_words[0] != p.expected)
      ++result.misses;
    if (launch_words[0] != i + 1)
      ++result.duplicates;
    if (queue.probe_control_wptr() != (i + 1) * 8)
      ++result.misses;
    // The device advanced the control write pointer by four dwords. Adopt it
    // so the next host publication does not model the ring as full.
    queue.probe_sync_write();
  }
  queue.probe_poll_exceptions();
  result.host_doorbells = 0;
  result.final_wptr = queue.probe_control_wptr();
  result.launches = launch_words[0];
  require(result.misses == 0, "lost device dispatch");
  require(result.duplicates == 0, "duplicate device dispatch");
  require(result.faults == 0, "device dispatch fault");
  require(result.launches == iterations, "launch counter mismatch");
  return result;
}

// --- bounded device-side chain ---------------------------------------------

struct ChainResult {
  std::uint64_t steps = 0;
  std::uint64_t max_steps = 0;
  std::uint64_t stop_after = 0;
  std::uint64_t final_wptr = 0;
  std::uint64_t expected_wptr = 0;
  bool stopped = false;
  bool error = false;
  std::uint64_t host_doorbells = 0;
  std::uint64_t launches = 0;
  std::uint32_t status = 0;
};

ChainResult run_chain(NativeDevice &device, uka::amd::Recorder &history,
                      const Kernels &kernels, std::uint32_t arch,
                      std::uint64_t max_steps, std::uint64_t stop_after,
                      std::chrono::milliseconds timeout) {
  QueueSetup setup(device, 1u << 16);
  (void)history;
  auto &queue = setup.queue;
  auto status = device.allocate(4096, MemoryDomain::gtt);
  auto steps = device.allocate(4096, MemoryDomain::gtt);
  auto stop = device.allocate(4096, MemoryDomain::gtt);
  auto signal = device.allocate(4096, MemoryDomain::gtt);
  auto ib_a = device.allocate(4096, MemoryDomain::gtt, true);
  auto ib_b = device.allocate(4096, MemoryDomain::gtt, true);
  auto args_ab = device.allocate(4096, MemoryDomain::gtt);
  auto args_chain = device.allocate(4096, MemoryDomain::gtt);
  auto out = device.allocate(4096, MemoryDomain::visible_vram);
  auto launches = device.allocate(4096, MemoryDomain::gtt);
  const std::size_t sequence_bytes =
      std::max<std::size_t>(4096, std::size_t(max_steps) * sizeof(std::uint64_t));
  auto sequence = device.allocate(sequence_bytes, MemoryDomain::gtt);
  std::memset(status.cpu().data(), 0, status.size());
  std::memset(steps.cpu().data(), 0, steps.size());
  std::memset(stop.cpu().data(), 0, stop.size());
  std::memset(signal.cpu().data(), 0, signal.size());
  std::memset(launches.cpu().data(), 0, launches.size());
  std::memset(sequence.cpu().data(), 0, sequence.size());

  const auto view = queue.probe_ring();
  const std::uint64_t doorbell_va = queue.probe_gpu_doorbell();
  const std::uint64_t doorbell = doorbell_va + queue.probe_doorbell_offset();
  const auto traits = uka::amd::abi::pm4(arch);
  const std::array<std::uint64_t, 2> ab_args{out.va(), launches.va()};
  std::memcpy(args_ab.cpu().data(), ab_args.data(), sizeof ab_args);
  const auto packet_a = uka::amd::abi::dispatch_packet(
      traits,
      {queue.probe_code_entry(kernels.write_a), args_ab.va(), 0,
       kernels.write_a.rsrc1, kernels.write_a.rsrc2, kernels.write_a.rsrc3,
       kernels.write_a.lds_bytes, groups, threads},
      signal.va(), 0);
  const auto packet_b = uka::amd::abi::dispatch_packet(
      traits,
      {queue.probe_code_entry(kernels.write_b), args_ab.va(), 0,
       kernels.write_b.rsrc1, kernels.write_b.rsrc2, kernels.write_b.rsrc3,
       kernels.write_b.lds_bytes, groups, threads},
      signal.va(), 0);
  const auto packet_chain = uka::amd::abi::dispatch_packet(
      traits,
      {queue.probe_code_entry(kernels.chain), args_chain.va(), 0,
       kernels.chain.rsrc1, kernels.chain.rsrc2, kernels.chain.rsrc3,
       kernels.chain.lds_bytes, groups, threads},
      signal.va(), 1);
  const std::uint64_t ib_dwords = packet_a.size() + packet_chain.size();
  std::memcpy(ib_a.cpu().data(), packet_a.data(), packet_a.size() * 4);
  std::memcpy(ib_a.cpu().data() + packet_a.size() * 4, packet_chain.data(),
              packet_chain.size() * 4);
  std::memcpy(ib_b.cpu().data(), packet_b.data(), packet_b.size() * 4);
  std::memcpy(ib_b.cpu().data() + packet_b.size() * 4, packet_chain.data(),
              packet_chain.size() * 4);
  const std::array<std::uint64_t, 15> args{
      view.ring_va, view.ring_dwords, view.wptr_va,
      ib_a.va(), ib_dwords, ib_b.va(), ib_dwords,
      doorbell, status.va(), max_steps, stop.va(), steps.va(),
      out.va(), sequence.va(), launches.va()};
  std::memcpy(args_chain.cpu().data(), args.data(), sizeof args);

  const std::uint64_t fence = queue.submit_bytes(
      kernels.chain, std::as_bytes(std::span(args)), groups, threads, timeout);
  queue.wait(fence, timeout);

  auto *status_words = reinterpret_cast<std::uint64_t *>(status.cpu().data());
  auto *step_words = reinterpret_cast<std::uint64_t *>(steps.cpu().data());
  auto *stop_words = reinterpret_cast<std::uint32_t *>(stop.cpu().data());
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  ChainResult result;
  result.max_steps = max_steps;
  result.stop_after = stop_after;
  bool stop_set = false;
  for (;;) {
    queue.probe_poll_exceptions();
    if (status_words[0] == 0xffffffffffffffffull) {
      result.stopped = true;
      break;
    }
    if ((status_words[0] & 0xfffffffffffffff0ull) ==
        0xeeeeeeeeeeeeeee0ull) {
      result.error = true;
      result.status = std::uint32_t(status_words[0]);
      break;
    }
    if (stop_after && !stop_set && step_words[0] >= stop_after) {
      *stop_words = 1;
      stop_set = true;
    }
    if (std::chrono::steady_clock::now() >= deadline)
      throw Failure("chain timeout");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  queue.probe_poll_exceptions();
  result.steps = step_words[0];
  result.final_wptr = queue.probe_control_wptr();
  result.expected_wptr = 4 + 4 * (result.steps - 1);
  result.host_doorbells = 0;
  result.status = std::uint32_t(status_words[0]);
  result.launches =
      *reinterpret_cast<const std::uint64_t *>(launches.cpu().data());
  require(!result.error, "chain step saw an unexpected write pointer");
  require(result.final_wptr == result.expected_wptr,
          "chain write pointer does not match its step count");
  const auto *sequence_words =
      reinterpret_cast<const std::uint64_t *>(sequence.cpu().data());
  for (std::uint64_t i = 0; i < result.steps; ++i) {
    const std::uint32_t want = (i & 1ull) ? 0x5a5a5a5au : 0xa5a5a5a5u;
    require(std::uint32_t(sequence_words[i]) == want,
            "chain did not alternate A and B");
  }
  const std::uint32_t final_want =
      ((result.steps - 1) & 1ull) ? 0x5a5a5a5au : 0xa5a5a5a5u;
  require(*reinterpret_cast<const std::uint32_t *>(out.cpu().data()) ==
              final_want,
          "chain final output");
  require(result.launches == result.steps, "chain launch counter");
  if (stop_after) {
    require(result.steps < max_steps, "stop flag did not stop the chain");
    require(result.steps >= stop_after, "stop flag stopped before its request");
  } else {
    require(result.steps == max_steps, "step limit mismatch");
  }
  return result;
}

// --- CPU-only self test ----------------------------------------------------

// The PM4 INDIRECT_BUFFER dword the author kernel writes: the command count in
// the low 22 bits, with bit 23 set so the command processor iterates the buffer.
constexpr std::uint32_t indirect_buffer_count(std::uint32_t dwords) {
  return dwords | (1u << 23);
}

int self_test() {
  using uka::amd::abi::dispatch_packet;
  using uka::amd::abi::pm4;
  for (const std::uint32_t arch : {120001u, 110501u}) {
    const auto packet = dispatch_packet(
        pm4(arch), {0x1000, 0x2000, 0, 0x1234, 0x5678, 0, 0, {1, 1, 1}, {1, 1, 1}},
        0x00001234dead0000ull, 7);
    require(packet.size() == 58, "dispatch packet is not 58 dwords");
    constexpr std::uint32_t signal = 48;
    require(packet[signal + 0] == 0xc0001000u, "signal packet opcode");
    require(packet[signal + 5] == 0xdead0000u, "signal va low");
    require(packet[signal + 6] == 0x00001234u, "signal va high");
    require(packet[signal + 7] == 7u, "signal value");
    require((packet[signal + 3] & 0x3u) == 0u, "signal is a release");
    // The device-authored INDIRECT_BUFFER header the author kernel writes.
    require(indirect_buffer_count(58) == 0x0080003au,
            "indirect buffer count encoding");
    require(indirect_buffer_count(58) != 58u, "count carries the ITERATE bit");
  }
  require(signature_of(0) == 0xa5a5a5a5u, "kernel A signature");
  require(signature_of(1) == 0x5a5a5a5au, "kernel B signature");
  require(signature_of(0) != signature_of(1), "signatures must differ");
  std::puts("r2-probe self test ok");
  return 0;
}

void print_capability(const std::vector<DrmCapability> &capabilities) {
  for (const auto &capability : capabilities) {
    if (!capability.error.empty()) {
      std::printf("R2_DRM node=%s error=%s\n", capability.node.c_str(),
                  capability.error.c_str());
      continue;
    }
    std::printf("R2_DRM node=%s device_id=0x%04x family=0x%02x "
                "userq_ip_mask=0x%x userq_slots=%u/%u/%u shadow_size=%u "
                "csa_size=%u\n",
                capability.node.c_str(), capability.device_id,
                capability.family, capability.userq_ip_mask,
                capability.userq_slots[0], capability.userq_slots[1],
                capability.userq_slots[2], capability.shadow_size,
                capability.csa_size);
  }
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string arch = "gfx1201";
  std::string hsaco;
  std::string render = "/dev/dri/renderD128";
  std::string mode = "single";
  std::uint64_t iterations = 1000;
  std::uint64_t steps = 100;
  std::uint64_t stop_after = 0;
  std::uint64_t timeout_ms = 5000;
  bool capability_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--self-test")
      return self_test();
    if (arg == "--capability-only") {
      capability_only = true;
      continue;
    }
    if (arg == "--arch" && i + 1 < argc) {
      arch = argv[++i];
      continue;
    }
    if (arg == "--hsaco" && i + 1 < argc) {
      hsaco = argv[++i];
      continue;
    }
    if (arg == "--render" && i + 1 < argc) {
      render = argv[++i];
      continue;
    }
    if (arg == "--mode" && i + 1 < argc) {
      mode = argv[++i];
      continue;
    }
    if (arg == "--iterations" && i + 1 < argc) {
      iterations = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    if (arg == "--steps" && i + 1 < argc) {
      steps = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    if (arg == "--stop-after" && i + 1 < argc) {
      stop_after = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    if (arg == "--timeout-ms" && i + 1 < argc) {
      timeout_ms = std::strtoull(argv[++i], nullptr, 10);
      continue;
    }
    std::fprintf(stderr,
                 "usage: %s [--self-test] [--capability-only] [--arch gfx1201] "
                 "[--hsaco PATH] [--render NODE] "
                 "[--mode single|loop|chain] [--iterations N] [--steps N] "
                 "[--stop-after N] [--timeout-ms N]\n",
                 argv[0]);
    return 2;
  }

  const auto capabilities = probe_capability();
  print_capability(capabilities);
  bool userq_advertised = false;
  for (const auto &capability : capabilities)
    if (capability.userq_ip_mask != 0)
      userq_advertised = true;
  std::printf("R2_USERQ advertised=%d\n", int(userq_advertised));
  const auto busy = sample_busy(render);
  std::printf("R2_BUSY node=%s available=%d percent=%u\n", render.c_str(),
              int(busy.available), busy.percent);
  if (capability_only)
    return 0;

  if (hsaco.empty()) {
    std::fprintf(stderr, "--hsaco is required for the dispatch experiment\n");
    return 2;
  }

  try {
    const std::uint32_t arch_number = arch_value(arch);
    const auto node = uka::amd::find_native_node(arch_number);
    const auto bytes = read_file(hsaco);
    const auto kernels = load_kernels(bytes, arch);
    uka::amd::Recorder history;
    const auto timeout = std::chrono::milliseconds(timeout_ms);

    if (mode == "single") {
      NativeDevice device(node, history);
      const auto host = run_host_write(device, history, kernels, arch_number,
                                       timeout);
      std::printf("R2_HOSTMAP used_gpu_page=%d host_writes=%llu position=%llu "
                  "completed_after=%llu out_after=0x%08x expected=0x%08x\n",
                  int(host.used_gpu_page),
                  (unsigned long long)host.host_writes,
                  (unsigned long long)host.position,
                  (unsigned long long)host.completed_after, host.out_after,
                  host.expected);

      const auto a = run_device_write(device, history, kernels, arch_number,
                                      false, timeout);
      std::printf("R2_DEVICE choice=%llu host_writes=%llu completed_after=%llu "
                  "out_after=0x%08x expected=0x%08x other=0x%08x "
                  "launches=%llu wptr=%llu\n",
                  (unsigned long long)a.device_choice,
                  (unsigned long long)a.host_doorbells,
                  (unsigned long long)a.completed_after, a.out_after,
                  a.expected, a.unexpected, (unsigned long long)a.launches,
                  (unsigned long long)a.control_wptr);
      std::printf("R2_PACKET dwords=0x%08x va=0x%llx count=%u published=%d\n",
                  a.packet[0], (unsigned long long)a.chosen_ib,
                  a.chosen_ib_dwords, int(a.packet_published));

      const auto b = run_device_write(device, history, kernels, arch_number,
                                      true, timeout);
      std::printf("R2_DEVICE_SELECTOR choice=%llu host_writes=%llu "
                  "completed_after=%llu out_after=0x%08x expected=0x%08x "
                  "other=0x%08x\n",
                  (unsigned long long)b.device_choice,
                  (unsigned long long)b.host_doorbells,
                  (unsigned long long)b.completed_after, b.out_after,
                  b.expected, b.unexpected);
      std::printf("R2_VERDICT supported mechanism=kfd-doorbell-bo "
                  "host_writes=0 completed_after=%llu out_after=0x%08x\n",
                  (unsigned long long)a.completed_after, a.out_after);
      return 0;
    }

    if (mode == "loop") {
      NativeDevice device(node, history);
      const auto loop =
          run_loop(device, history, kernels, arch_number, iterations, timeout);
      std::printf("R2_LOOP iterations=%llu misses=%llu duplicates=%llu "
                  "faults=%llu host_writes=%llu launches=%llu final_wptr=%llu\n",
                  (unsigned long long)loop.iterations,
                  (unsigned long long)loop.misses,
                  (unsigned long long)loop.duplicates,
                  (unsigned long long)loop.faults,
                  (unsigned long long)loop.host_doorbells,
                  (unsigned long long)loop.launches,
                  (unsigned long long)loop.final_wptr);
      std::printf("R2_VERDICT supported mechanism=kfd-doorbell-bo "
                  "loop=%llu\n",
                  (unsigned long long)loop.iterations);
      return 0;
    }

    if (mode == "chain") {
      NativeDevice device(node, history);
      const auto chain = run_chain(device, history, kernels, arch_number, steps,
                                   stop_after, timeout);
      std::printf("R2_CHAIN steps=%llu max_steps=%llu stop_after=%llu "
                  "final_wptr=%llu expected_wptr=%llu host_writes=%llu "
                  "launches=%llu status=0x%08x stopped=%d\n",
                  (unsigned long long)chain.steps,
                  (unsigned long long)chain.max_steps,
                  (unsigned long long)chain.stop_after,
                  (unsigned long long)chain.final_wptr,
                  (unsigned long long)chain.expected_wptr,
                  (unsigned long long)chain.host_doorbells,
                  (unsigned long long)chain.launches, chain.status,
                  int(chain.stopped));
      std::printf("R2_VERDICT supported mechanism=kfd-doorbell-bo chain=%llu\n",
                  (unsigned long long)chain.steps);
      return 0;
    }

    throw Failure("unknown mode");
  } catch (const std::exception &error) {
    std::printf("R2_VERDICT error message=%s\n", error.what());
    return 1;
  }
}
