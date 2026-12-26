// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

// Device-resident job descriptors, host side: how many slots a pass needs and
// when a slot may be reused without comparing it byte for byte.
//
// The pool is keyed by *site*: every target layer owns a fixed range of slots
// and its sublayers use fixed offsets, so the identity of a slot does not
// depend on how many submits a data-dependent routed layer made. That identity
// is only valid while the pass shape (rows, workload) and the workspace
// pointers are unchanged, so every slot carries the epoch it was uploaded
// under. A reallocation, a new pass shape or a plan change bumps the epoch and
// every slot has to be written again before it can be trusted.
//
// This header is host-only and allocation-free apart from the shadow copy, so
// the slot arithmetic and the reuse contract can be tested without a GPU.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nano::descriptor {

enum class Class : uint8_t {
  // Byte-identical for the whole epoch. The submit site guarantees it by
  // construction (fixed shape, pointer-stable workspaces, fixed call order),
  // so a repeat submit skips the comparison entirely.
  Immutable,
  // Only the window at `partial.offset` of every `partial.stride`-sized record
  // can change; the rest is fixed for the epoch. Compare those windows, not the
  // whole array.
  Partial,
  // Any byte can change (a routed expert set is picked per token). Compare the
  // whole array and upload when it differs.
  Dynamic,
};

struct PartialRange {
  size_t offset = 0;
  size_t bytes = 0;
  // 0 means one window at `offset`. Non-zero means a window of `bytes` at
  // `offset` inside every `stride`-sized record, which is how a batch of job
  // descriptors keeps its pointer block separate from its scalar tail.
  size_t stride = 0;
};

// One pool slot. `shadow` holds the last uploaded bytes and is also the
// validity record: `valid` is false after an epoch bump or a reallocation.
struct Slot {
  Class kind = Class::Dynamic;
  uint32_t epoch = 0;
  bool valid = false;
  size_t bytes = 0;
  PartialRange partial{};
  std::vector<std::byte> shadow;

  void invalidate() {
    valid = false;
    epoch = 0;
    bytes = 0;
  }
};

// Returns true when the caller has to copy `data` to the device. On true the
// slot records the new epoch and a copy of the data, so the caller only has to
// perform the copy; on false the device already holds this content.
//
// Immutable deliberately ignores `data` on a matching epoch: the classification
// is the caller's promise that the array cannot have changed. A slot reused by
// a different shape is caught by the epoch, not by a comparison.
inline bool needs_upload(Slot &slot, Class kind, uint32_t epoch,
                         const void *data, size_t bytes,
                         PartialRange partial = {}) {
  const bool reusable = slot.valid && slot.epoch == epoch &&
                        slot.kind == kind && slot.bytes == bytes;
  if (reusable) {
    if (kind == Class::Immutable)
      return false;
    if (kind == Class::Partial) {
      const size_t step = partial.stride ? partial.stride : bytes;
      bool same = true;
      for (size_t base = 0; base < bytes && step; base += step) {
        const size_t off = std::min(base + partial.offset, bytes);
        const size_t n = std::min(partial.bytes, bytes - off);
        if (n && std::memcmp(slot.shadow.data() + off,
                             static_cast<const std::byte *>(data) + off,
                             n) != 0) {
          same = false;
          break;
        }
      }
      if (same)
        return false;
    } else if (std::memcmp(slot.shadow.data(), data, bytes) == 0) {
      return false;
    }
  }
  slot.kind = kind;
  slot.epoch = epoch;
  slot.valid = true;
  slot.bytes = bytes;
  slot.partial = partial;
  const auto *first = static_cast<const std::byte *>(data);
  slot.shadow.assign(first, first + bytes);
  return true;
}

inline void invalidate_all(std::vector<Slot> &slots) {
  for (auto &slot : slots)
    slot.invalidate();
}

// Epoch bookkeeping. `bump()` is for events that invalidate every slot
// (reallocation, reset, plan change). `note(signature)` only bumps when the
// pass shape or workload actually changes, so a steady decode run keeps its
// slots and a prefill/decode transition does not.
struct Epoch {
  uint32_t value = 1;
  uint64_t signature = 0;
  bool have_signature = false;

  void bump() {
    ++value;
    if (value == 0)
      value = 1; // 0 is the "never uploaded" epoch
  }

  void note(uint64_t sig) {
    if (have_signature && sig == signature)
      return;
    have_signature = true;
    signature = sig;
    bump();
  }
};

// ---------------------------------------------------------------------------
// Slot planning
// ---------------------------------------------------------------------------

enum class Quant : uint8_t { Mxfp4, Exl3Int8, GlimmerInt4 };

enum class Bank : size_t { Plain, Draft, Verify2, Verify4, Prefill, Count };

constexpr Bank bank(size_t rows, bool prefill) {
  if (prefill) return Bank::Prefill;
  if (rows == 2) return Bank::Verify2;
  if (rows == 4) return Bank::Verify4;
  return Bank::Plain;
}

enum class Phase : uint8_t { Plain, Verify, Prefill };

// The model shape and the pass being planned. `gdp_layers` is the 'M' count,
// `qsa_layers` the '*' count, `routed_layers` the 'E' count and
// `dense_layers` every other ffn-only sublayer ('-').
struct Request {
  uint32_t gdp_layers = 0;
  uint32_t qsa_layers = 0;
  uint32_t routed_layers = 0;
  uint32_t dense_layers = 0;
  uint32_t mtp_depth = 0;
  Quant quant = Quant::Exl3Int8;
  Phase phase = Phase::Plain;
};

// A quant format that needs extra descriptor arrays per sublayer. EXL3-INT8
// batches every matrix of a sublayer into one array, so it needs none. The
// other formats get a conservative padding so a future loader that emits a
// scale array cannot under-run the pool.
inline size_t quant_padding(Quant quant) {
  switch (quant) {
  case Quant::Mxfp4:
    return 1;
  case Quant::GlimmerInt4:
    return 1;
  case Quant::Exl3Int8:
    return 0;
  }
  return 0;
}

// Slots are keyed by *site*, not by call order: a routed layer submits a
// variable number of expert arrays depending on which device owns the chosen
// experts, so "the n-th submit of the pass" is not a stable identity. Each
// target layer owns a stride of key slots and the sublayers use fixed offsets:
//   gdp       exl3 0,1  dense 2
//   attention exl3 0,1
//   shared ffn/dense ffn exl3 0,1
//   moe begin dense 0
//   moe finish exl3 2,3 dense 1
// Four offsets cover every target layer. A format that needs an extra array per
// sublayer widens the stride instead of shifting the next layer.
inline size_t key_stride(Quant quant) { return 4 + quant_padding(quant); }

inline size_t target_slots(const Request &r) {
  const size_t layers = size_t(r.gdp_layers) + size_t(r.qsa_layers) +
                        size_t(r.routed_layers) + size_t(r.dense_layers);
  return layers * key_stride(r.quant);
}

// One draft layer uses its own stride: mtp_linear 0, attention 2,3, shared ffn
// 4,5, moe begin dense 0, moe finish exl3 6,7 dense 1. The draft call rewinds to
// its own base for each candidate, so the live region is per call; multiplying
// by the depth is a conservative reservation in case a future scheduler keeps
// candidates in flight. Depth zero means the draft layer is not loaded.
inline size_t draft_slots(const Request &r) {
  if (!r.mtp_depth)
    return 0;
  constexpr size_t draft_stride = 8;
  // A verify round can keep one candidate per depth in flight; a prefill step
  // runs one draft call at a time.
  const size_t calls = r.phase == Phase::Prefill ? 1 : size_t(r.mtp_depth);
  return draft_stride * calls;
}

struct SlotPlan {
  size_t target_base = 0;
  size_t target_slots = 0;
  size_t draft_base = 0;
  size_t draft_slots = 0;
  size_t total_slots = 0;
  size_t stride_bytes = 0;
  size_t pool_bytes = 0;
  size_t pool_cap = 0;
  bool fits = false;
  bool collision_free = false;
};

// Allocates [0, target_slots) to the target pass and the next range to the
// draft. When the reservation does not fit the pool cap `fits` is false and the
// caller must fall back to the shared scratch upload; the slot arithmetic is
// still reported so the caller can say how far over it is.
inline SlotPlan plan_slots(const Request &r, size_t stride_bytes,
                           size_t pool_cap) {
  SlotPlan plan;
  plan.target_slots = target_slots(r);
  plan.draft_slots = draft_slots(r);
  plan.target_base = 0;
  plan.draft_base = plan.target_slots;
  plan.total_slots = plan.target_slots + plan.draft_slots;
  plan.stride_bytes = stride_bytes;
  plan.pool_cap = pool_cap;
  plan.collision_free =
      plan.draft_base >= plan.target_base + plan.target_slots &&
      plan.draft_base + plan.draft_slots == plan.total_slots;
  plan.fits = plan.total_slots > 0 && stride_bytes > 0 &&
              plan.total_slots <= pool_cap / stride_bytes;
  plan.pool_bytes = plan.fits ? plan.total_slots * stride_bytes : pool_cap + 1;
  return plan;
}

// True when `key` belongs to the target or draft region. The runtime uses this
// instead of a hard-coded 512-slot limit.
inline bool slot_in_range(const SlotPlan &plan, size_t key) {
  return key < plan.total_slots;
}

inline bool is_draft_slot(const SlotPlan &plan, size_t key) {
  return key >= plan.draft_base && key < plan.total_slots;
}

} // namespace nano::descriptor
