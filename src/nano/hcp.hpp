#pragma once
// uka-hcp — the uka HeteroControlPlane for the gfx1201 + gfx1151 EXL3-INT8
// decode path.
//
// Inspired by Shelf's GPU-MCU (kusuriya-labs): Shelf keeps a micro-controller
// resident on one WGP and lets the GPU publish AQL packets and dispatch its own
// work instead of asking the CPU at every step. uka keeps its kernels, its
// weight placement and its SDMA/Cross-GPU transport, and takes the one piece of
// that idea its decode loop still needs: the MoE router and the routed-expert
// dispatch move to the device, so a decode layer no longer hands its routing
// decision to the CPU and waits for the answer. The CPU keeps request
// admission, allocation, monitoring and fault handling; nothing here replaces
// the host scheduler, and every mechanism is off unless asked for.
//
// This header is host-only (no HIP) so the ring/epoch/credit contract and the
// router's rank formulation are unit tested without a GPU. The device half
// lives in hcp_kernels.hpp and shares the POD types below.
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

// The placement rule below is shared by the CPU test and the device kernel, so
// it has to be callable from both. This header stays free of HIP otherwise.
#if defined(HCP_DEVICE_CODE)
#define HCP_HOST_DEVICE __host__ __device__
#else
#define HCP_HOST_DEVICE
#endif

namespace nano::hcp {

// ---------------------------------------------------------------------------
// Modes. `off` is the default and keeps the existing host-driven path exactly
// as it was; `probe` measures the capabilities and then behaves like `off`.
// ---------------------------------------------------------------------------
enum class Mode : int { Off = 0, Probe = 1, Dispatch = 2, Auto = 3 };

inline Mode parse_mode(std::string_view s, bool &ok) {
  ok = true;
  if (s == "off" || s == "0")
    return Mode::Off;
  if (s == "probe")
    return Mode::Probe;
  if (s == "dispatch" || s == "1")
    return Mode::Dispatch;
  if (s == "auto")
    return Mode::Auto;
  ok = false;
  return Mode::Off;
}
inline const char *mode_name(Mode m) {
  switch (m) {
  case Mode::Off: return "off";
  case Mode::Probe: return "probe";
  case Mode::Dispatch: return "dispatch";
  case Mode::Auto: return "auto";
  }
  return "off";
}
// `dispatch` demands the probe; `auto` asks for it and silently keeps the host
// path when it fails. Both are the same mechanism once admitted.
inline bool wants_dispatch(Mode m) {
  return m == Mode::Dispatch || m == Mode::Auto;
}

// The EXL3 Nano generator's default. `dispatch` is the path this machine was
// measured faster on, and admission stays fail-closed: when the 8060S is absent
// or the probe rejects the pair, the Supervisor stays inactive and the run uses
// the host path, so the default can never dispatch on an unproven placement.
inline constexpr Mode nano_default = Mode::Dispatch;

// ---------------------------------------------------------------------------
// Capability record. Admission is fail-closed: every field has to be proven by
// the probe before a single layer is dispatched from the device.
// ---------------------------------------------------------------------------
struct Caps {
  int devices = 0;
  bool r9700 = false;      // a gfx1201 device was found
  bool igpu = false;       // a gfx1151 device was found
  bool copy_to_igpu = false;  // dGPU -> 8060S peer copy verified byte for byte
  bool copy_to_dgpu = false;  // 8060S -> dGPU peer copy verified byte for byte
  bool dual_moe = false;      // the 8060S carries every routed expert
  // Asymmetric placement: the 8060S carries the cold experts only, so a
  // dispatch is admissible for a single decode row (the placement rule never
  // sends a hot job there without a split) but not for a four row block.
  bool asym = false;
  bool uniform_rate = false;  // one trellis rate per expert pass
  bool workspace = false;     // batch scratch fits the VRAM budget
  bool admissible() const {
    return devices >= 2 && r9700 && igpu && copy_to_igpu && copy_to_dgpu &&
           (dual_moe || asym) && uniform_rate && workspace;
  }
  // Why admission failed, empty when it did not.
  std::string reason() const {
    if (devices < 2 || !r9700 || !igpu)
      return "both gfx1201 and gfx1151 are required";
    if (!copy_to_igpu || !copy_to_dgpu)
      return "peer copy between the two cards is not usable";
    if (!dual_moe && !asym)
      return "the 8060S carries neither every routed expert nor the cold set";
    if (!uniform_rate)
      return "routed experts mix trellis rates";
    if (!workspace)
      return "dispatch scratch does not fit";
    return {};
  }
};

// ---------------------------------------------------------------------------
// Completion ring. One 64-byte record per dispatched layer, written by the
// device when it publishes a plan and validated by the host at the next wait it
// already performs (the head argmax), so the check costs no extra round trip.
// The contract mirrors the queue rules a device-side dispatcher needs: one
// producer, strictly increasing epochs, a bounded window of live slots, and
// stale or duplicated records rejected rather than trusted.
// ---------------------------------------------------------------------------
constexpr uint32_t tag_magic = 0x48435031u; // "HCP1"

enum Fault : uint32_t {
  fault_none = 0,
  fault_non_finite = 1u << 0, // a router logit or bias was not finite
  fault_empty_plan = 1u << 1, // the plan's weights summed to <= 0
  fault_ring_overrun = 1u << 2, // the slot still held an unretired epoch
  fault_bad_expert = 1u << 3, // the router produced an id outside [0, E)
  fault_peer_plan = 1u << 4, // the second card rejected the plan mailbox
};

struct Record {
  uint32_t epoch;   // plan sequence number; the first one is `slots`
  uint32_t tag;     // tag_magic ^ epoch
  int32_t layer;    // pattern index of the MoE layer that published it
  int32_t rows;     // M of the batch the plan was built for
  uint32_t fault;   // Fault bits
  uint32_t published; // 1 once the plan is visible to the dispatch kernels
  uint32_t pad[10];
};
static_assert(sizeof(Record) == 64, "one record per AQL packet slot");

class CommandRing {
public:
  // A ring wider than the slot array would wrap into memory it does not own.
  explicit CommandRing(uint32_t slots = 64)
      : slots_(slots > 64 ? 64 : (slots ? slots : 1)), next_(slots_),
        // The first epoch is `slots`, so the epoch before it is `slots - 1`.
        // A zeroed ring can then never be mistaken for a published record, and
        // `retired()` starts out meaning "nothing has been dispatched yet".
        retired_(slots_ - 1) {}

  uint32_t slots() const { return slots_; }
  // The epoch reserve() will hand out next.
  uint32_t next_epoch() const { return next_; }
  // The highest epoch whose record was validated.
  uint32_t retired() const { return retired_; }
  // How many layers may still be in flight.
  uint32_t credit() const { return slots_ - (next_ - 1 - retired_); }
  uint32_t slot_of(uint32_t epoch) const { return epoch % slots_; }

  // Reserve the slot for the next layer. Returns 0 when the ring has no credit
  // left, which the caller must treat as a fault, not as a reason to wait.
  uint32_t reserve(int32_t layer, int32_t rows) {
    if (credit() == 0)
      return 0;
    const uint32_t epoch = next_++;
    Slot &s = slot_[slot_of(epoch)];
    s.epoch = epoch;
    s.layer = layer;
    s.rows = rows;
    s.live = true;
    return epoch;
  }

  // Validate the record the device published for the oldest outstanding epoch.
  bool accept(const Record &r) {
    if (r.epoch - retired_ != 1)
      return false; // stale, duplicated or skipped
    if (r.tag != (tag_magic ^ r.epoch))
      return false;
    if (r.fault != fault_none || !r.published)
      return false;
    Slot &s = slot_[slot_of(r.epoch)];
    // `live` alone is not enough: an epoch nobody reserved can still land in a
    // slot whose previous occupant was retired. The reserved epoch number is
    // what ties the record to a reservation, and clearing it on acceptance
    // makes a second record for the same slot impossible.
    if (!s.live || s.epoch != r.epoch || s.layer != r.layer ||
        s.rows != r.rows)
      return false;
    s.live = false;
    retired_ = r.epoch;
    return true;
  }

private:
  struct Slot {
    uint32_t epoch = 0;
    int32_t layer = -1;
    int32_t rows = 0;
    bool live = false;
  };
  uint32_t slots_;
  uint32_t next_;
  uint32_t retired_ = 0;
  Slot slot_[64] = {};
};

// ---------------------------------------------------------------------------
// Plan mailbox. The card that runs the router publishes the plan it decided
// into one slot, the host enqueues a 256-byte peer copy of that slot, and the
// second card builds its batch from the copy instead of recomputing the router.
// That is the whole cross-card control traffic of a layer: the plan crosses
// once, as data, with the epoch that produced it, so the two cards cannot
// disagree about which expert runs where and the second card's batch never
// depends on a second sort.
//
// The record is validated on arrival. A stale slot (an epoch other than the one
// the consumer was told to expect), a withdrawn plan (`abort`) and an id or a
// mask outside its range are all rejected, which leaves the card with an empty
// batch and a fault bit for the host rather than a read of the wrong expert.
// ---------------------------------------------------------------------------
inline constexpr int max_rows = 4; // a Plain row or a four row Verify block
inline constexpr int max_top = 10; // routed experts per row (A in reference.hpp)

struct Mailbox {
  uint32_t epoch;   // plan sequence number, equal to the ring's epoch
  uint32_t tag;     // tag_magic ^ epoch
  int32_t layer;    // pattern index of the publishing layer
  int32_t rows;     // M of the plan
  int32_t per_row;  // experts per row
  uint32_t valid;   // 1 once every field below is written
  uint32_t abort;   // 1 when the producer withdrew the plan
  uint32_t pad0;
  int32_t ids[max_rows * max_top];
  int8_t mask[max_rows * max_top]; // 0: the publishing card, 1: this one
  uint8_t pad1[24];
};
static_assert(sizeof(Mailbox) == 256, "one mailbox slot is one cache line pair");

HCP_HOST_DEVICE inline bool mailbox_ok(const Mailbox &m, uint32_t epoch,
                                       int32_t layer, int32_t rows,
                                       int32_t per_row, int experts) {
  if (!m.valid || m.abort || m.epoch != epoch ||
      m.tag != (tag_magic ^ epoch))
    return false;
  if (m.layer != layer || m.rows != rows || m.per_row != per_row || rows < 1 ||
      rows > max_rows || per_row != max_top || experts < 1)
    return false;
  for (int i = 0; i < rows * per_row; i++) {
    if (unsigned(m.ids[i]) >= unsigned(experts))
      return false;
    if (m.mask[i] != 0 && m.mask[i] != 1)
      return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Supervisor: mode, admission, fallback and the counters the report quotes.
// ---------------------------------------------------------------------------
class Supervisor {
public:
  Supervisor(Mode mode, const Caps &caps) : mode_(mode), caps_(caps) {
    if (!wants_dispatch(mode)) {
      status_ = std::string(mode_name(mode));
      return;
    }
    if (!caps.admissible()) {
      status_ = std::string(mode_name(mode)) + ": off (" + caps.reason() + ")";
      return;
    }
    active_ = true;
    status_ = mode_name(mode);
  }
  Mode mode() const { return mode_; }
  bool active() const { return active_; }
  const std::string &status() const { return status_; }
  const Caps &caps() const { return caps_; }
  // A fault turns dispatch off for the rest of the session: the existing host
  // path takes over at the next layer, which is bit identical by construction.
  void fault(std::string_view why) {
    if (!active_)
      return;
    active_ = false;
    ++faults_;
    status_ = std::string(mode_name(mode_)) + ": off (" + std::string(why) + ")";
  }
  void note_layer() { ++layers_; }
  uint64_t layers() const { return layers_; }
  uint64_t faults() const { return faults_; }

private:
  Mode mode_;
  Caps caps_;
  bool active_ = false;
  uint64_t layers_ = 0, faults_ = 0;
  std::string status_;
};

// ---------------------------------------------------------------------------
// The router's weight, written exactly as reference.hpp's sigmoid(): a double
// exponential, a double add, a double divide, one rounding to float. expf is
// the obvious spelling and is wrong, for the reason recorded there: the device's
// float exp and the host's expf differ in the last bit for a small minority of
// inputs, and the weight a dispatched layer publishes has to be the host
// router's weight, because it decides a top-A order when two keys tie.
// device_test.cpp compares the two on the machine over 262144 inputs.
// ---------------------------------------------------------------------------
HCP_HOST_DEVICE inline float sigmoid(float x) {
  return float(1 / (1 + exp(double(-x))));
}

// ---------------------------------------------------------------------------
// Placement. Mirrors the residency rule exl3_model.hpp already uses: a cold
// expert always runs on the 8060S, and an M=4 verify block also spreads one job
// in `stride` of the hot set there, because the batch is wide enough to keep
// both cards busy.
// ---------------------------------------------------------------------------
HCP_HOST_DEVICE inline int expert_device(int row, int slot, bool hot,
                                         int stride, int rows, int per_row) {
  if (!hot)
    return 1;
  if (rows == 4 && stride > 0)
    return (row * per_row + slot) % stride == stride - 1 ? 1 : 0;
  return 0;
}

// ---------------------------------------------------------------------------
// The router's rank formulation, shared by the CPU test and the device kernel:
// an entry's rank is its position in the (key descending, id ascending) order,
// so the top-k set is exactly the ranks below k and the published order is the
// rank order. A bitonic sort of the (key, id) pairs yields that order directly;
// the comparator is a strict total order, which is the stability the host's
// bounded insertion gets from scanning ids in ascending order. Returns false on
// a non-finite logit/bias or a plan whose weights do not sum to a positive
// value, the two conditions reference.hpp's route() asserts.
// ---------------------------------------------------------------------------
template <class Sigmoid>
bool rank_route(const float *logits, const float *bias, int experts, int top,
                float scale, Sigmoid sigmoid, int *ids, float *weight) {
  if (experts <= 0 || top <= 0 || top > experts || experts > 1024 ||
      top > 64)
    return false;
  // The sort needs a power-of-two width; the kernel is instantiated for E = 512.
  int n = 2;
  while (n < experts)
    n <<= 1;
  float sk[1024];
  int si[1024];
  for (int i = 0; i < n; i++) {
    // Padding sorts below every real entry and is rejected if it surfaces.
    const float v = i < experts ? sigmoid(logits[i]) : -INFINITY;
    const float b = i < experts ? bias[i] : 0.f;
    if (v - v != 0.f || b - b != 0.f)
      return false; // NaN or infinity
    sk[i] = v + b;
    si[i] = i < experts ? i : -1;
  }
  for (int size = 2; size <= n; size <<= 1)
    for (int step = size >> 1; step > 0; step >>= 1)
      for (int p = 0; p < n / 2; p++) {
        const int low = p + (p / step) * step;
        const int high = low + step;
        const bool down = (low & size) == 0;
        const bool better =
            sk[low] > sk[high] || (sk[low] == sk[high] && si[low] < si[high]);
        if (better != down) {
          const float tk = sk[low];
          sk[low] = sk[high];
          sk[high] = tk;
          const int ti = si[low];
          si[low] = si[high];
          si[high] = ti;
        }
      }
  float sw[64];
  for (int i = 0; i < top; i++) {
    const int id = si[i];
    if (id < 0 || id >= experts)
      return false; // a padded slot reached the top: the plan is not usable
    ids[i] = id;
    sw[i] = sigmoid(logits[id]);
  }
  float sum = 0;
  for (int i = 0; i < top; i++)
    sum += sw[i];
  if (!(sum > 0))
    return false;
  for (int i = 0; i < top; i++)
    weight[i] = sw[i] * (scale / sum);
  return true;
}

} // namespace nano::hcp
