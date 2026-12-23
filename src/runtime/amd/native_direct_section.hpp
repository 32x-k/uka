#pragma once

// N5: the model-facing half of the direct path.
//
// `hcp_begin`/`hcp_finish` in the EXL3 MoE path already describe one device's
// share of a layer as a straight line of launches, optionally followed by the
// DMAs that hand the result on, all on one stream. This header is the bracket
// that turns such a run into the types the N1-N4 contract validates: a U1
// Subplan, a Registry entry per kernel spelling, and a Binding whose operations
// are exactly the commands the model issued. Nothing here decides placement.
// The section is the sequence the model already runs; the direct path only
// changes who submits it.
//
// Two shapes the binding refuses, both by design, so a model that needs them
// keeps the shim path for that window:
//  - a plan on the primary GPU names one kernel implementation, so a run whose
//    passes use different kernels is not a single section there;
//  - a copy has one queue, so a cross-device peer copy (which is a transfer on
//    each card's engine) is not a section command.
//
// The bracket is fail-closed and never a second execution model:
//  - `section_begin` returns false for anything it cannot represent (one GPU,
//    graph capture, a shape the router does not admit). The caller then runs
//    the shim path unchanged, because nothing was captured.
//  - a command the bracket does not represent closes it: everything captured so
//    far is submitted through the shim in order, and the rest of the section
//    runs as it does today.
//  - a rejected binding is replayed through the shim, again in order.
// Only a `SinkFailure` stops the process: there the failing command may already
// have been issued, so continuing would run a half-submitted layer.
//
// Capture is per process and single-threaded by construction: the shim already
// serializes every HIP entry point behind one producer lock, and the section
// holds that same lock for its whole life.

#include "native_direct_native.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace uka::amd::direct {

// One captured command, stored as the submission it must reproduce. A run is
// zero or more dispatches followed by zero or more copies: the first copy
// carries the edge out of the dispatches, and later copies follow it on the same
// SDMA FIFO.
struct SectionOp {
  enum class Kind { Dispatch, Copy };
  Kind kind = Kind::Dispatch;
  hipStream_t stream = nullptr;
  int device = 0;
  // Dispatch. The image carries the dynamic LDS the launch added, and `packed`
  // is the complete kernarg segment, so a replay and a direct issue are the
  // same submission.
  std::unique_ptr<KernelImage> image;
  std::vector<std::byte> packed;
  std::array<uint32_t, 3> groups{1, 1, 1};
  std::array<uint32_t, 3> threads{1, 1, 1};
  // Copy, in the terms the allocation table uses. Both records are stable
  // pointers into it and neither can be freed inside a bracket.
  int queue_device = 0;
  void *destination = nullptr;
  const void *source = nullptr;
  size_t destination_offset = 0, source_offset = 0, bytes = 0;

  SectionOp() = default;
  SectionOp(const SectionOp &) = delete;
  SectionOp &operator=(const SectionOp &) = delete;
  SectionOp(SectionOp &&) = default;
  SectionOp &operator=(SectionOp &&) = default;
};

struct SectionState {
  bool active = false;
  // Set once the bracket has fallen back. The recorded prefix was already
  // submitted in order, so the remainder must not be captured again.
  bool passthrough = false;
  const char *why = "";
  int device = -1;
  hipStream_t stream = nullptr;
  uint32_t rows = 1;
  std::vector<SectionOp> ops;
};

// Implemented by the shim, the only code that owns the queues, the allocation
// table and the stream map.
bool section_begin(hipStream_t stream, uint32_t rows);
bool section_end();

} // namespace uka::amd::direct
