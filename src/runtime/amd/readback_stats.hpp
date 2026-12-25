#pragma once
#include <cstdint>

namespace uka::amd {
struct ReadbackStats {
  uint64_t pinned = 0, drafts = 0;

  // Count successful asynchronous submissions only, never a CPU fallback.
  void submitted(bool host, bool synchronous, bool draft) {
    if (host && !synchronous) {
      ++pinned;
      drafts += draft;
    }
  }
};
} // namespace uka::amd
