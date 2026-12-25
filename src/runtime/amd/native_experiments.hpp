#pragma once
// Experimental switches of the native AMD compute queue.
//
// Everything here is read once, when a queue is created. The defaults are the
// shipped decode configuration; a switch is kept so a rejected experiment stays
// reproducible, never because the serving path needs it. New experiments belong
// in this struct, so that a branch cannot appear in the launch path without
// being listed and audited in one place.
//
//   variable                   default    verdict
//   UKA_NATIVE_BATCH           on         production batching; off is the stop
//                                         switch for the batching path
//   UKA_NATIVE_BATCH_KERNELS   8          plateau over 4..16; 1 is slower
//                                         (phase C report, R9700, 256 tok)
//   UKA_NATIVE_IB_REPLAY       off        rejected: removes 33% of the packet
//                                         builds, does not move the wall clock
//   UKA_NATIVE_IB_REPLAY_MAX   4000000    replay cap, then encode again
//   UKA_NATIVE_LAUNCH_SAFE     unset      forces every launch experiment off
//   UKA_NATIVE_DEPENDENCIES    off        experimental intra-batch barriers
//   UKA_NATIVE_CACHE_MODE      full       diagnostic: narrow/minimal trim the
//                                         per-dispatch GL2 invalidation and
//                                         writeback bits; never measured on
//                                         the decode path, default is the ABI
//                                         value
//
// The device doorbell probes are not switches: they are out-of-line diagnostic
// entry points on NativeQueue (probe_*), used only by tools/native_r2_probe.cpp.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace uka::amd::detail {

struct NativeExperiments {
  bool batching = true;
  std::size_t batch_kernels = 8;
  bool dependencies = false;
  bool launch_safe = false;
  bool ib_replay = false;
  std::uint64_t ib_replay_cap = 4000000;
  // 0 = ABI default (full), 1 = narrow, 2 = minimal.
  std::uint32_t cache_mode = 0;

  // Disabled batching is the same as a limit of one kernel per publication.
  std::size_t kernel_limit() const { return batching ? batch_kernels : 1; }

  static NativeExperiments from_environment() {
    NativeExperiments experiments;
    if (const char *env = std::getenv("UKA_NATIVE_BATCH"))
      experiments.batching = std::string(env) != "0";
    if (const char *env = std::getenv("UKA_NATIVE_LAUNCH_SAFE"))
      experiments.launch_safe = std::string(env) != "0";
    if (!experiments.launch_safe)
      if (const char *env = std::getenv("UKA_NATIVE_IB_REPLAY"))
        experiments.ib_replay = std::string(env) != "0";
    if (const char *env = std::getenv("UKA_NATIVE_IB_REPLAY_MAX")) {
      if (*env) {
        const auto value = std::strtoull(env, nullptr, 10);
        if (value)
          experiments.ib_replay_cap = value;
      }
    }
    if (const char *env = std::getenv("UKA_NATIVE_CACHE_MODE")) {
      if (!std::strcmp(env, "narrow"))
        experiments.cache_mode = 1;
      else if (!std::strcmp(env, "minimal"))
        experiments.cache_mode = 2;
    }
    if (const char *env = std::getenv("UKA_NATIVE_DEPENDENCIES"))
      experiments.dependencies = !experiments.launch_safe && !std::strcmp(env, "1");
    if (experiments.dependencies || experiments.launch_safe) {
      experiments.cache_mode = 0;
      experiments.ib_replay = false;
    }
    if (experiments.batching) {
      if (const char *env = std::getenv("UKA_NATIVE_BATCH_KERNELS")) {
        char *end = nullptr;
        const unsigned long value = std::strtoul(env, &end, 10);
        if (!end || *end || value < 1 || value > 16)
          throw std::invalid_argument("invalid UKA_NATIVE_BATCH_KERNELS");
        experiments.batch_kernels = std::size_t(value);
      }
    }
    return experiments;
  }
};

} // namespace uka::amd::detail
