#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <vector>
namespace uka::amd {
enum class Action {
  allocate,
  map,
  unmap,
  free,
  submit,
  complete,
  exception,
  dispatch
};
struct DispatchRecord {
  uint64_t kernarg, fence_address;
  std::array<uint32_t, 3> groups, threads;
};
struct Record {
  uint64_t sequence, nanos;
  uint32_t gpu, arch, queue;
  Action action;
  uint64_t address, value, completed;
  DispatchRecord dispatch;
};
class Recorder {
  std::mutex lock;
  std::array<Record, 256> entries{};
  uint64_t next = 0;

public:
  void add(uint32_t gpu, uint32_t arch, uint32_t queue, Action action,
           uint64_t address, uint64_t value, uint64_t completed,
           DispatchRecord dispatch = {}) {
    std::lock_guard guard(lock);
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    entries[next % entries.size()] = {
        next + 1,
        static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()),
        gpu,
        arch,
        queue,
        action,
        address,
        value,
        completed,
        dispatch};
    ++next;
  }
  std::vector<Record> snapshot() {
    std::lock_guard guard(lock);
    std::vector<Record> result;
    for (auto i = next > entries.size() ? next - entries.size() : 0; i < next;
         ++i)
      result.push_back(entries[i % entries.size()]);
    return result;
  }
};
} // namespace uka::amd
