#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <string>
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
  dispatch,
  wait_fence,
  sdma_copy,
  sdma_signal
};
constexpr const char *action_name(Action action) {
  switch (action) {
  case Action::allocate:
    return "allocate";
  case Action::map:
    return "map";
  case Action::unmap:
    return "unmap";
  case Action::free:
    return "free";
  case Action::submit:
    return "submit";
  case Action::complete:
    return "complete";
  case Action::exception:
    return "exception";
  case Action::dispatch:
    return "dispatch";
  case Action::wait_fence:
    return "wait_fence";
  case Action::sdma_copy:
    return "sdma_copy";
  case Action::sdma_signal:
    return "sdma_signal";
  }
  return "unknown";
}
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
  uint64_t total() {
    std::lock_guard guard(lock);
    return next;
  }
};
struct CrashContext {
  std::string build = "unknown";
  std::string kfd = "unknown";
  uint32_t gpu = 0, arch = 0, queue = 0;
  uint64_t read_pointer = 0, write_pointer = 0, completed = 0, pending_fence = 0;
  std::string pending_pm4 = "none";
  std::string pending_sdma = "none";
  std::string signals = "none";
  std::string va_fault = "none";
};
inline std::string crash_token(std::string value) {
  for (auto &c : value)
    if (c == '\n' || c == '\r' || c == '\t')
      c = ' ';
  return value;
}
inline std::string crash_bundle(Recorder &recorder, const CrashContext &ctx) {
  const auto records = recorder.snapshot();
  std::ostringstream out;
  out << "UKA_NATIVE_CRASH_BUNDLE_V1\n";
  out << "build=" << crash_token(ctx.build) << "\n";
  out << "kfd=" << crash_token(ctx.kfd) << "\n";
  out << "queue gpu=" << ctx.gpu << " arch=" << ctx.arch
      << " id=" << ctx.queue << " rptr=" << ctx.read_pointer
      << " wptr=" << ctx.write_pointer << " completed=" << ctx.completed
      << " pending_fence=" << ctx.pending_fence << "\n";
  out << "pending_pm4=" << crash_token(ctx.pending_pm4) << "\n";
  out << "pending_sdma=" << crash_token(ctx.pending_sdma) << "\n";
  out << "signals=" << crash_token(ctx.signals) << "\n";
  out << "va_fault=" << crash_token(ctx.va_fault) << "\n";
  out << "recorder_events=" << records.size()
      << " recorder_total=" << recorder.total() << "\n";
  out << "recorder_begin\n";
  for (const auto &record : records) {
    out << record.sequence << " ns=" << record.nanos << " gpu=" << record.gpu
        << " arch=" << record.arch << " queue=" << record.queue
        << " action=" << action_name(record.action) << " address=0x"
        << std::hex << record.address << std::dec << " value=" << record.value
        << " completed=" << record.completed;
    if (record.action == Action::dispatch) {
      const auto &d = record.dispatch;
      out << " kernarg=0x" << std::hex << d.kernarg << " fence_address=0x"
          << d.fence_address << std::dec << " grid=" << d.groups[0] << ","
          << d.groups[1] << "," << d.groups[2] << " block=" << d.threads[0]
          << "," << d.threads[1] << "," << d.threads[2];
    }
    out << "\n";
  }
  out << "recorder_end\n";
  return out.str();
}
} // namespace uka::amd
