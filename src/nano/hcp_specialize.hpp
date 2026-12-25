// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

// R1/U1: cost-based execution-plan specialization.
//
// The plan cache in hcp_autotune.hpp keys on the workload only. This header
// answers a different question: given the quantization format, the context
// length, where the weights and the state actually live, and the directional
// cost of moving a partial result between those devices, which plan should be
// built in the first place?
//
// The engine is host-only (no HIP, no KFD, no allocation), deterministic, and
// fail-closed: a candidate that cannot be shown to be feasible is rejected with
// a reason instead of being selected, and an empty survivor set yields the
// caller's existing baseline plan rather than an invented one.
//
// Costs are a bandwidth-bound first-order model: the decode path on an
// A7B-class MoE is bandwidth bound, not FLOP bound. Coefficients are nominal
// and overridable through Costs; PlanSelection::margin reports how far ahead
// the winner is, so a caller can tell a robust choice from a fragile one.
//
// R1/R2/R3 candidates are folded in on the same terms: a fixed-shape sublayer
// that resubmits the same job descriptors every step (R1), a prebuilt IB
// replayed for a fixed sublayer sequence (R2), a command published from the
// device instead of the host (R2), and folding the output Hadamard into the
// decode matvec (R3). Each one is scored with the coefficient it was measured
// at, so a candidate that measured slower loses the selection instead of being
// assumed to win.

#include "hcp_autotune.hpp"
#include "hcp_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

namespace nano::hcp {
namespace specialize {

inline constexpr size_t npos = std::numeric_limits<size_t>::max();
inline constexpr size_t max_layers = 512;

enum class QuantFormat : uint8_t { Mxfp4, Exl3Int8, GlimmerInt4 };

struct QuantProfile {
  QuantFormat format;
  double weight_bits;        // effective bits per weight, scales included
  double decode_efficiency;  // fraction of peak bandwidth a decode kernel keeps
  double prefill_efficiency;
  uint64_t workspace_per_row; // activation scratch, bytes
};

// Nominal values. weight_bits counts the scale/zero-point overhead of each
// format, which is what decides whether a layer fits in the small GPU.
constexpr QuantProfile quant_profile(QuantFormat format) {
  switch (format) {
  case QuantFormat::Mxfp4:
    return {format, 4.25, 0.58, 0.78, 64u << 10};
  case QuantFormat::Exl3Int8:
    return {format, 8.50, 0.54, 0.74, 128u << 10};
  case QuantFormat::GlimmerInt4:
    return {format, 4.50, 0.56, 0.76, 96u << 10};
  }
  return {QuantFormat::Exl3Int8, 8.50, 0.54, 0.74, 128u << 10};
}

inline constexpr QuantFormat quant_of(Model model) {
  switch (model) {
  case Model::MXFP4:
    return QuantFormat::Mxfp4;
  case Model::Exl3Int8:
    return QuantFormat::Exl3Int8;
  case Model::Glimmer:
    return QuantFormat::GlimmerInt4;
  }
  return QuantFormat::Exl3Int8;
}

enum class PlanPhase : uint8_t { Decode, Verify, Prefill };

inline constexpr PlanPhase plan_phase(Workload workload) {
  switch (workload) {
  case Workload::Prefill:
    return PlanPhase::Prefill;
  case Workload::Mtp:
    return PlanPhase::Verify;
  default:
    return PlanPhase::Decode;
  }
}

enum class LinkKind : uint8_t { None, Xgmi, Pcie, Host };

// One heterogeneous device as it actually presents itself to the planner.
struct DeviceProfile {
  uint32_t arch = 0;
  double bandwidth_gbps = 0;   // 1 GB/s == 1 byte/ns
  uint64_t usable_bytes = 0;   // capacity available to this process
  bool device_publish = false; // GPU can publish the next command (R2)
  bool quiesce = false;        // control loop can be suspended (U4)
  uint32_t queues = 0;
};

struct LinkProfile {
  LinkKind kind = LinkKind::None;
  double latency_ns = 0;
  double bandwidth_gbps = 0;
};

// Per-layer demand. weight_bytes is the whole layer; hot_bytes is the part that
// stays resident on the layer's device (MoE hot set) and the remainder is
// streamed from cold_device when the router selects a cold expert.
struct LayerDemand {
  Layer layer = Layer::Dense;
  uint64_t weight_bytes = 0;
  uint64_t hot_bytes = 0;
  uint64_t kv_bytes_per_token = 0;
  uint32_t experts = 0;
  uint32_t active_experts = 0;
  uint64_t activation_bytes = 0;
  // Asymmetric placement: `split` says this layer runs on both cards at once
  // (the four-row block mirrors every routed expert on the 8060S and gives it
  // the jobs the placement rule sends there), and `replica_bytes` is the copy
  // the second card holds for it. Both are zero for the decode placement, where
  // the 8060S carries the cold experts only and a layer runs on one card.
  bool split = false;
  uint64_t replica_bytes = 0;
};

struct Costs {
  double launch_ns = 4500;             // host-submitted kernel dispatch
  double sync_ns = 1800;               // cross-device handoff bookkeeping
  double expert_ns = 900;              // router + gather latency per active expert
  double chunk_tokens = 2048;          // prefill chunk size
  double host_stage_efficiency = 0.35; // host staging fraction of link bandwidth
  double joule_per_byte = 0.0;         // 0 disables the energy term (U5)
  double energy_weight = 0.0;          // ns per joule, 0 keeps selection latency-only
  double async_overlap = 0.75;         // fraction of a transfer hidden by U3
  double publish_launch_scale = 0.85;  // device-side launch cost (U2)
  double elastic_launch_scale = 0.90;  // wave packing gain (U6)
  // R1: one job-descriptor upload costs a staging copy, a copy-kernel dispatch
  // and the acquire/release pair the queue wraps around it. Measured at 2.5 us
  // on the Nano EXL3-INT8 decode path, where 230 fewer copies per step were
  // worth 3.5% of the step time.
  double descriptor_ns = 2500;
  double descriptors_per_layer = 5.8;   // measured uploads per sublayer
  double fixed_descriptor_share = 0.55; // share byte-identical across steps
  // R2: the host command build is pipelined behind the GPU, so replaying a
  // prebuilt IB or moving the doorbell to the device only removes work that is
  // already hidden. The submit/fence tail is what stays exposed, which is why a
  // replay-only candidate has no critical-path gain (see NoCriticalPathGain).
  double host_overlap = 0.92;
  double ib_replay_share = 0.35;    // command-build share a replay removes
  double publish_host_share = 0.60; // doorbell share the device takes over
  // R3: folding the output Hadamard removes two of the three launches of an
  // EXL3 sublayer. Measured at +1.0% on a plain single-row decode step and
  // -3.9% on a step that also drafts, so it is a plain-decode candidate only.
  double fusion_saving_ns = 2200; // per layer, plain single-row decode
  // U1, MTP: a round is a draft chain followed by one Verify block. Measured on
  // the Nano EXL3-INT8 path (R9700, 72 layers, 256-token answers): a Plain step
  // is 17.3 ms, a two-row round 26.4 ms and a four-row round 39.7 ms, and the
  // draft chain is 1.5 ms per draft - 4.5 ms of a 38.7 ms four-row round. The
  // block is 88% of the round and the host-side synchronisation between rounds
  // is the GPU doing that block, not work on top of it, so a draft pass is
  // charged here and the round's host bookkeeping is not.
  double draft_ns = 1500000; // one draft pass, once per round
  // Phase B split the round into the components above on the same path, one
  // two-row round of 28 layers being 23.1 ms. Per layer: the head-of-layer
  // read-back that waits for the dense half is 0.40 ms, the routed expert
  // passes are 0.22 ms of GPU time (waited for at the cross-device sync), the
  // host command build is 0.08 ms, and the weighted sum with its norm is
  // 0.003 ms. The host is therefore not the critical path, and the constants
  // here are confirmed rather than retuned.
  //
  // The cross-card handoff is charged by `sync_ns`: the R9700 waits 0.6-2.1 us
  // on the 8060S output event of a dispatched layer, and the 8060S's whole
  // peer pass - plan, both expert passes, activation - is 4.2-5.8 us. A layer
  // whose experts are all resident on the R9700 still queues that pass, but at
  // 3% of layers and a few microseconds each, skipping it is bounded by 0.002%
  // of a round and did not separate from noise. The expert output copy-back is
  // charged at its full M*A*L length for the same reason: a second copy of it
  // measured inside noise, so no part of it is on the critical path.
  //
  // Those copies are off the critical path because they are asynchronous, not
  // because they are cheap. While the shim lowered a cross-device exchange to a
  // host memcpy behind a drain of both devices, each copy cost 0.16 ms of
  // drained time, four copies a layer and 112 a token, and dispatch ran 35%
  // behind the host route it replaces. The shim now bounces them through a
  // shared GTT surface: 28 560 copies of a 256-token answer with zero drains,
  // and the same run is 2.9-6.5% ahead of the host route. The coefficients
  // below are unchanged - the event wait they charge was never the drain.
  //
  // Rows of a verify block that route to the same expert do not share a job, so
  // 29% of the (row, expert) pairs of a four-row block repeat a tile read. After
  // the depth policy settles on one draft a four-row block is 4 of 151 rounds,
  // which puts the sharing opportunity near 1% of a round even if it were free,
  // and a two-row block - the shape the policy actually picks - repeats almost
  // none. Sharing them needs a grouped descriptor build on the device, so it is
  // not a candidate at that size.
};

enum Feature : uint32_t {
  NoFeature = 0,
  AsyncPipeline = 1u << 0,   // U3
  DevicePublish = 1u << 1,   // U2
  QuiesceControl = 1u << 2,  // U4
  EnergyAware = 1u << 3,     // U5
  ElasticOccupancy = 1u << 4, // U6
  ResidentDescriptors = 1u << 5, // R1
  FixedIbReplay = 1u << 6,       // R2
  KernelFusion = 1u << 7         // R3
};

constexpr std::string_view feature_name(uint32_t feature) {
  switch (feature) {
  case NoFeature: return "baseline";
  case AsyncPipeline: return "u3-async";
  case DevicePublish: return "u2-publish";
  case QuiesceControl: return "u4-quiesce";
  case EnergyAware: return "u5-energy";
  case ElasticOccupancy: return "u6-elastic";
  case ResidentDescriptors: return "r1-desc";
  case FixedIbReplay: return "r2-replay";
  case KernelFusion: return "r3-fuse";
  case ResidentDescriptors | KernelFusion: return "r1-desc+r3-fuse";
  case ResidentDescriptors | FixedIbReplay: return "r1-desc+r2-replay";
  case ResidentDescriptors | FixedIbReplay | DevicePublish:
    return "r1-desc+r2-replay+u2-publish";
  }
  return "unknown";
}

enum class RejectReason : uint8_t {
  None,
  UnsupportedModel,
  EmptyGraph,
  NonFiniteCost,
  InfeasibleVram,
  FeatureUnsupported,
  InvalidPlan,
  NoCriticalPathGain,
  ContextOutOfRange,
  NoCandidate
};

constexpr std::string_view describe(RejectReason reason) {
  switch (reason) {
  case RejectReason::None: return "none";
  case RejectReason::UnsupportedModel: return "unsupported-model";
  case RejectReason::EmptyGraph: return "empty-graph";
  case RejectReason::NonFiniteCost: return "non-finite-cost";
  case RejectReason::InfeasibleVram: return "infeasible-vram";
  case RejectReason::FeatureUnsupported: return "feature-unsupported";
  case RejectReason::InvalidPlan: return "invalid-plan";
  case RejectReason::NoCriticalPathGain: return "no-critical-path-gain";
  case RejectReason::ContextOutOfRange: return "context-out-of-range";
  case RejectReason::NoCandidate: return "no-candidate";
  }
  return "unknown";
}

// The request latency is described by the four components the critical path
// actually cares about. `cpu_build_ns` and `overlap_ns` are reported for
// diagnosis but are deliberately *not* part of `critical_ns`: host work that
// the GPU hides behind its own arithmetic cannot shorten the wall clock, and a
// selector that scores it would pick a change the measurement says is free.
struct Estimate {
  double ns = 0;                  // end-to-end for the request
  double critical_ns = 0;          // exposed path the request waits on
  double cpu_build_ns = 0;         // CPU command build + descriptor staging
  double overlap_ns = 0;           // CPU build hidden behind GPU arithmetic
  double gpu_exposed_stall_ns = 0; // GPU waits on CPU / descriptor uploads
  double comm_wait_ns = 0;         // inter-device critical-path waits
  double joules = 0;
  uint64_t vram[3] = {};
  uint64_t host_bytes = 0;
  uint64_t comm_bytes = 0;
  // Bytes the split placement keeps resident on the second card. They are part
  // of vram[] and are repeated here so a caller can see what the mirror costs
  // without subtracting two layouts.
  uint64_t replica_bytes = 0;
  bool finite = true;
};

struct Request {
  Model model = Model::Exl3Int8;
  Workload workload = Workload::Plain;
  int rows = 1;
  // `ctx` is the context the cost model prices; `ctx_capacity` is the context
  // the runtime reserved and allocated. They are separate because the KV
  // reservation decides what is feasible (the validity signature) while the
  // sequence actually read decides the per-step cost (the performance key). A
  // plan built for the reserved capacity stays valid as the sequence grows.
  uint32_t ctx = 8192;
  uint32_t ctx_capacity = 0; // 0: same as ctx
  uint32_t output = 256;
  uint32_t mtp_depth = 0;
  double acceptance = 0;
  std::vector<LayerDemand> layers;
  std::array<DeviceProfile, 3> devices{}; // indexed by Device
  std::array<std::array<LinkProfile, 3>, 3> links{};
  Costs costs{};
  uint64_t reserve_bytes = 1536ull << 20;
  ExecutionPlan baseline{}; // returned unchanged when nothing survives
};

inline VerifyCost verify_cost(const Request &req, size_t weight_bytes,
                              size_t send_bytes, size_t return_bytes) {
  auto copy = [](const LinkProfile &link, size_t bytes) {
    return link.latency_ns + bytes / link.bandwidth_gbps;
  };
  auto service = [&](int d) {
    return unsigned(req.costs.expert_ns + weight_bytes / req.devices[d].bandwidth_gbps);
  };
  double transfer = copy(req.links[0][1], send_bytes) +
                    copy(req.links[1][0], return_bytes);
  return {service(0), service(1),
          unsigned(req.costs.sync_ns + (1 - req.costs.async_overlap) * transfer),
          unsigned(req.costs.expert_ns)};
}

struct Candidate {
  std::string_view name;
  std::string_view feature;
  std::vector<Device> layer_device;
  std::vector<Device> cold_device;
  uint32_t features = NoFeature;
  Estimate est{};
  // Critical-path nanoseconds this candidate saves against the same layout
  // without any feature. A feature that only removes overlapped CPU work has
  // a gain of zero and is not eligible.
  double critical_gain_ns = 0;
  std::optional<RejectReason> rejection;
  ExecutionPlan plan{};
  uint32_t devices_used = 0;
};

// A validity signature: when any of these change the cached plan must be
// rebuilt. Link and load classes are deliberately absent, because they only
// re-rank candidates that remain valid.
struct Signature {
  Model model = Model::MXFP4;
  QuantFormat quant = QuantFormat::Mxfp4;
  // Ordered, not ORed: swapping which card is the primary is a different
  // placement even when the same two architectures are present.
  std::array<uint32_t, 3> arch{};
  uint32_t plan_abi = 1;
  PlanPhase phase = PlanPhase::Decode;
  uint32_t rows = 0;
  uint32_t ctx_class = 0; // class of the reserved capacity
  uint32_t layers = 0;
  uint64_t residency = 0;
  bool operator==(const Signature &) const = default;
};

struct PerfKey {
  Signature validity{};
  uint32_t link_class = 0;
  uint32_t load_class = 0;
  uint32_t ctx_active_class = 0; // class of the sequence actually decoded
  bool operator==(const PerfKey &) const = default;
};

struct PlanSelection {
  bool ok = false;
  RejectReason failure = RejectReason::None;
  Signature signature{};
  PerfKey key{};
  std::vector<Candidate> candidates;
  size_t chosen = npos;
  double margin = 0; // (runner-up - winner) / winner
  ExecutionPlan fallback{};

  bool using_fallback() const { return !ok || chosen == npos; }
  const Candidate *selected() const {
    return using_fallback() ? nullptr : &candidates[chosen];
  }
};

namespace impl {

constexpr uint32_t ctx_class(uint32_t ctx) {
  if (ctx <= 8192) return 8192;
  if (ctx <= 16384) return 16384;
  if (ctx <= 32768) return 32768;
  if (ctx <= 65536) return 65536;
  return 131072;
}

constexpr uint64_t fnv1a(uint64_t hash, uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    hash ^= (value >> shift) & 0xffu;
    hash *= 0x100000001b3ull;
  }
  return hash;
}

inline uint64_t residency_hash(const std::vector<Device> &layers,
                               const std::vector<Device> &cold) {
  uint64_t hash = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < layers.size(); ++i) {
    hash = fnv1a(hash, uint64_t(layers[i]) * 8u + uint64_t(cold[i]));
    hash = fnv1a(hash, i);
  }
  return hash;
}

inline uint32_t link_class(const Request &request) {
  // Only device-to-device paths: a host staging link is a fallback, not the
  // fabric the placement decision is about.
  double lowest = std::numeric_limits<double>::max();
  for (size_t a = 0; a < 2; ++a)
    for (size_t b = 0; b < 2; ++b)
      if (a != b && request.links[a][b].kind != LinkKind::None &&
          request.links[a][b].kind != LinkKind::Host &&
          request.links[a][b].bandwidth_gbps > 0)
        lowest = std::min(lowest, request.links[a][b].bandwidth_gbps);
  if (lowest == std::numeric_limits<double>::max())
    return 0;
  // 4 GB/s buckets, saturating at 65535. The OCuLink pair measures 7.5 GB/s
  // and an XGMI pair an order of magnitude more, so 32 GB/s buckets put both
  // the measured fabric and the next one down in the same class and hid a real
  // link change; 4 GB/s separates them and still absorbs measurement noise.
  return std::min<uint32_t>(65535, uint32_t(std::lround(lowest / 4.0)));
}

inline double link_bytes_per_ns(const LinkProfile &link, double staging) {
  if (link.kind == LinkKind::None || link.bandwidth_gbps <= 0)
    return 0;
  return link.bandwidth_gbps * (link.kind == LinkKind::Host ? staging : 1.0);
}

// Rows a Verify round commits: the first row always, then one per draft the
// target reproduces. The acceptance belongs to the draft's position in the
// chain, so the rows are 1 + a + a^2 + ..., not 1 + a * depth. Measured on the
// English prompt (a = 0.66) a four-row round committed 2.18 rows: the chain
// says 2.34 and the linear form says 2.98, which would credit a deep block with
// rows it does not return.
inline double committed_rows(double acceptance, uint32_t depth) {
  const double a = std::clamp(acceptance, 0.0, 1.0);
  double rows = 1, p = 1;
  for (uint32_t i = 0; i < depth; ++i) {
    p *= a;
    rows += p;
  }
  return rows;
}

// Per-layer cost in nanoseconds for one request phase.
struct LayerCost {
  double compute_ns = 0;
  double transfer_ns = 0;
  uint64_t transfer_bytes = 0;
  uint64_t resident_bytes = 0;
  uint64_t state_bytes = 0;
  // Four explicitly separated components. `cpu_build_ns` is the host work to
  // encode a submit; `overlap_ns` is the part of it the GPU hides; the
  // descriptor uploads and the submit tail are on the GPU timeline and show up
  // as `gpu_exposed_stall_ns`; `comm_wait_ns` is a device-to-device wait.
  double cpu_build_ns = 0;
  double overlap_ns = 0;
  double gpu_exposed_stall_ns = 0;
  double comm_wait_ns = 0;
};

// One layer on one card, with `job_share` of its (row, expert) jobs. A single
// card runs all of them; the split placement gives each card a share and the
// layer finishes when the slower share does.
inline LayerCost layer_cost_of(const Request &request, const QuantProfile &quant,
                               const LayerDemand &demand, Device device,
                               Device cold, PlanPhase phase, uint32_t features,
                               double job_share) {
  const auto &profile = request.devices[size_t(device)];
  LayerCost cost;
  const double bandwidth = profile.bandwidth_gbps;
  const bool prefill = phase == PlanPhase::Prefill;
  const double efficiency = prefill ? quant.prefill_efficiency
                                    : quant.decode_efficiency;
  const uint64_t hot = std::min(demand.hot_bytes, demand.weight_bytes);
  const uint64_t resident = cold == device ? demand.weight_bytes : hot;
  const uint64_t cold_bytes = demand.weight_bytes - resident;
  cost.resident_bytes = resident;
  cost.state_bytes = demand.kv_bytes_per_token * request.ctx;

  // Tokens that touch the weights in one step. Plain/MTP reuse the same weight
  // stream across rows; prefill re-streams it once per chunk.
  double weight_streams = 1;
  double state_multiplier = double(request.rows);
  if (prefill) {
    const double chunks = std::ceil(
        double(request.ctx) / std::max(1.0, request.costs.chunk_tokens));
    weight_streams = chunks;
    state_multiplier = 1; // KV is written once per prompt token
  }
  const double bytes = double(resident) * weight_streams +
                       double(cost.state_bytes) * state_multiplier +
                       double(demand.activation_bytes) * state_multiplier *
                           job_share;
  cost.compute_ns =
      request.costs.launch_ns +
      (bandwidth > 0 ? bytes / (bandwidth * efficiency)
                     : std::numeric_limits<double>::infinity());
  if (!prefill && demand.active_experts)
    cost.compute_ns +=
        double(demand.active_experts) * job_share * request.costs.expert_ns;

  if (cold_bytes) {
    const auto &link = request.links[size_t(device)][size_t(cold)];
    const double transfer_bw =
        link_bytes_per_ns(link, request.costs.host_stage_efficiency);
    cost.transfer_ns =
        transfer_bw > 0
            ? link.latency_ns + request.costs.sync_ns +
                  double(cold_bytes) * weight_streams / transfer_bw
            : std::numeric_limits<double>::infinity();
    cost.transfer_bytes = cold_bytes;
  }

  // Descriptor uploads are a GPU-side cost: each one is a staging copy plus a
  // copy-kernel dispatch, so it sits on the same timeline as the layer. A draft
  // pass runs the MTP layer only, not the model, so it does not upload a
  // descriptor set per layer; its measured cost is `draft_ns` once per round
  // (see estimate), and multiplying the upload count by the depth would charge
  // a full model pass of staging for one layer of work.
  double descriptor_gpu = request.costs.descriptor_ns *
                          request.costs.descriptors_per_layer;
  if (features & ResidentDescriptors)
    descriptor_gpu *= 1.0 - request.costs.fixed_descriptor_share;
  // The host command build is pipelined behind the GPU. A prebuilt IB replay
  // or a device-published doorbell removes encoding work, but only the part
  // that is hidden: the submit/fence tail stays on the timeline. That is why a
  // replay-only candidate reduces cpu_build_ns and leaves the critical path
  // exactly where it was.
  double host_build = request.costs.launch_ns;
  if (features & FixedIbReplay)
    host_build *= 1.0 - request.costs.ib_replay_share;
  if (features & DevicePublish)
    host_build *= 1.0 - request.costs.publish_host_share;
  cost.cpu_build_ns = host_build + descriptor_gpu;
  cost.overlap_ns = host_build * request.costs.host_overlap;
  double exposed = descriptor_gpu +
                   request.costs.launch_ns * (1.0 - request.costs.host_overlap);
  if (features & KernelFusion)
    exposed -= request.costs.fusion_saving_ns;
  cost.gpu_exposed_stall_ns = std::max(0.0, exposed);
  // A cold shard is streamed over the link before the layer can finish, so the
  // transfer is a communication wait on the critical path, not hidden work.
  cost.comm_wait_ns = cost.transfer_ns;
  return cost;
}

inline LayerCost layer_cost(const Request &request, const QuantProfile &quant,
                            size_t index, Device device, Device cold,
                            PlanPhase phase, uint32_t features = NoFeature) {
  return layer_cost_of(request, quant, request.layers[index], device, cold,
                       phase, features, 1.0);
}

inline uint32_t devices_used(const std::vector<Device> &layers) {
  uint32_t mask = 0;
  for (auto device : layers)
    mask |= 1u << uint32_t(device);
  uint32_t count = 0;
  while (mask) {
    count += mask & 1u;
    mask >>= 1;
  }
  return count;
}

// Only the devices a candidate actually uses have to support its features.
inline bool feature_supported(uint32_t features, const Request &request,
                              const std::vector<Device> &layers) {
  if (features == NoFeature)
    return true;
  uint32_t mask = 0;
  for (auto device : layers)
    mask |= 1u << uint32_t(device);
  for (size_t i = 0; i < 3; ++i) {
    if (!(mask & (1u << i)))
      continue;
    const auto &device = request.devices[i];
    if ((features & DevicePublish) && !device.device_publish)
      return false;
    if ((features & QuiesceControl) && !device.quiesce)
      return false;
    if ((features & (AsyncPipeline | ElasticOccupancy)) && device.queues < 2)
      return false;
    // Replaying a prebuilt IB still needs one queue to publish it on.
    if ((features & FixedIbReplay) && device.queues < 1)
      return false;
    // The folded spelling of the decode matvec exists for a single row only and
    // measured slower on a step that drafts, so it is a plain-decode candidate
    // and says so instead of assuming a win.
    if ((features & KernelFusion) &&
        !(request.rows == 1 && request.workload == Workload::Plain))
      return false;
  }
  return true;
}

// Serial-layer pipeline: every layer consumes the previous layer's output, so
// the makespan is the sum of per-layer time plus the handoff cost whenever the
// producing device changes.
inline Estimate estimate(const Request &request, const std::vector<Device> &layers,
                         const std::vector<Device> &cold, uint32_t features) {
  const auto quant = quant_profile(quant_of(request.model));
  const PlanPhase phase = plan_phase(request.workload);
  Estimate total;
  std::array<double, 3> ready{};
  double finish = 0;
  Device previous = layers.empty() ? Device::R9700 : layers.front();
  double overlap_credit = 0;
  for (size_t i = 0; i < layers.size(); ++i) {
    const Device device = layers[i];
    const auto &demand = request.layers[i];
    // The split placement runs one layer on both cards at once. It is only
    // modelled when the layer says so and the peer has a compute device; every
    // other layer is the single-card cost it always was.
    Device peer = Device::Host;
    if (demand.split && demand.replica_bytes && device != Device::Host) {
      peer = device == Device::R9700 ? Device::Igpu : Device::R9700;
      // Only a layout that actually places the cold set on the peer is the
      // split placement; a single-card layout keeps its single-card cost even
      // when the shape could be split.
      if (request.devices[size_t(peer)].arch == 0 || cold[i] != peer)
        peer = Device::Host;
    }
    const double workspace =
        double(quant.workspace_per_row) * double(request.rows);
    LayerCost cost;
    uint64_t vram_here = 0, vram_peer = 0;
    if (peer != Device::Host) {
      // The primary keeps its hot set; the peer holds a full copy and takes
      // the jobs the placement rule sends there. Each card runs half of the
      // (row, expert) jobs, so the layer ends with the slower half, the host
      // submits both batches, and the peer's output has to come back before
      // the next layer's dense half can consume it.
      LayerDemand hot = demand;
      hot.weight_bytes = std::min(demand.hot_bytes, demand.weight_bytes);
      hot.hot_bytes = hot.weight_bytes;
      LayerDemand full = demand;
      full.hot_bytes = demand.weight_bytes;
      const auto a = layer_cost_of(request, quant, hot, device, device, phase,
                                   features, 0.5);
      const auto b = layer_cost_of(request, quant, full, peer, peer, phase,
                                   features, 0.5);
      cost.compute_ns = std::max(a.compute_ns, b.compute_ns);
      cost.gpu_exposed_stall_ns =
          std::max(a.gpu_exposed_stall_ns, b.gpu_exposed_stall_ns);
      cost.cpu_build_ns = a.cpu_build_ns + b.cpu_build_ns;
      cost.overlap_ns = a.overlap_ns + b.overlap_ns;
      cost.resident_bytes = a.resident_bytes;
      cost.state_bytes = a.state_bytes;
      vram_here = a.resident_bytes + a.state_bytes + uint64_t(workspace);
      vram_peer = b.resident_bytes + b.state_bytes + uint64_t(workspace);
      const auto &link = request.links[size_t(peer)][size_t(device)];
      const double link_bw =
          link_bytes_per_ns(link, request.costs.host_stage_efficiency);
      cost.comm_wait_ns =
          link.latency_ns + request.costs.sync_ns +
          (link_bw > 0 ? double(demand.activation_bytes) / link_bw
                       : std::numeric_limits<double>::infinity());
      total.replica_bytes += b.resident_bytes;
    } else {
      cost = layer_cost(request, quant, i, device, cold[i], phase, features);
      vram_here =
          cost.resident_bytes + cost.state_bytes + uint64_t(workspace);
    }
    double start = ready[size_t(device)];
    if (i && device != previous) {
      // The previous layer's output has to cross the link before this layer can
      // start, so the directional bandwidth of that ordered pair is part of the
      // decision, not just its latency.
      const auto &link = request.links[size_t(previous)][size_t(device)];
      const double link_bw =
          link_bytes_per_ns(link, request.costs.host_stage_efficiency);
      const double handoff =
          link.latency_ns + request.costs.sync_ns +
          (link_bw > 0
               ? double(request.layers[i].activation_bytes) / link_bw
               : std::numeric_limits<double>::infinity());
      start = std::max(start, finish + handoff);
      total.comm_wait_ns += handoff;
      if (features & AsyncPipeline)
        overlap_credit +=
            std::min(cost.transfer_ns, 0.5 * cost.compute_ns) *
            request.costs.async_overlap;
    }
    double launch = request.costs.launch_ns;
    if (features & DevicePublish)
      launch *= request.costs.publish_launch_scale;
    if ((features & ElasticOccupancy) && phase == PlanPhase::Prefill)
      launch *= request.costs.elastic_launch_scale;
    const double span =
        std::max(0.0, cost.compute_ns - request.costs.launch_ns) +
        cost.comm_wait_ns + launch + cost.gpu_exposed_stall_ns;
    total.cpu_build_ns += cost.cpu_build_ns;
    total.overlap_ns += cost.overlap_ns;
    total.gpu_exposed_stall_ns += cost.gpu_exposed_stall_ns;
    total.comm_wait_ns += cost.comm_wait_ns;
    finish = start + span;
    ready[size_t(device)] = finish;
    previous = device;
    total.vram[size_t(device)] += vram_here;
    if (peer != Device::Host)
      total.vram[size_t(peer)] += vram_peer;
    total.comm_bytes += cost.transfer_bytes;
    if (cold[i] == Device::Host && cost.transfer_bytes)
      total.host_bytes += cost.transfer_bytes;
    total.joules += double(cost.resident_bytes) * request.costs.joule_per_byte;
  }
  // The draft chain is one pass over the MTP layer per draft, so it is a cost
  // of the round and not of a layer: charge it once, before the round is
  // divided by the rows it commits.
  if (phase == PlanPhase::Verify)
    finish += double(request.mtp_depth) * request.costs.draft_ns;
  finish = std::max(0.0, finish - overlap_credit);

  // Convert one pass into a per-request latency. Every component is scaled by
  // the same factor so the reported parts stay comparable with `ns`; they are
  // not a partition of it, because compute and launch are separate terms.
  double per_request = finish;
  double scale = 1.0;
  if (request.workload == Workload::Prefill) {
    per_request = finish; // one prompt, already chunked
  } else if (request.workload == Workload::Mtp) {
    const double committed =
        committed_rows(request.acceptance, request.mtp_depth);
    per_request = finish / std::max(1.0, committed);
    scale = double(std::max(1u, request.output)) / std::max(1.0, committed);
  } else {
    scale = double(std::max(1u, request.output));
  }
  total.ns = request.workload == Workload::Prefill
                 ? finish
                 : per_request * double(std::max(1u, request.output));
  total.critical_ns = total.ns;
  total.cpu_build_ns *= scale;
  total.overlap_ns *= scale;
  total.gpu_exposed_stall_ns *= scale;
  total.comm_wait_ns *= scale;
  total.finite = std::isfinite(total.ns) && std::isfinite(total.joules);
  return total;
}

inline ExecutionPlan to_plan(const Request &request,
                             const std::vector<Device> &layers,
                             const std::vector<Device> &cold) {
  ExecutionPlan plan;
  plan.model = request.model;
  plan.rows = request.rows;
  plan.recovery = Recovery::Stop;
  plan.steps.reserve(layers.size());
  // A split layer is two steps on two devices that both wait for the previous
  // layer and are both waited on by the next one: the plan states the real
  // dependency, not a linearised stand-in for it.
  std::vector<size_t> last;
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto &demand = request.layers[i];
    Step step{demand.layer, layers[i], int(layers[i]), last};
    if (cold[i] == Device::Host)
      plan.recovery = Recovery::RestoreHost;
    plan.steps.push_back(std::move(step));
    std::vector<size_t> done{plan.steps.size() - 1};
    // A layer whose cold set sits on the other card runs a second half there,
    // whether that half is the mirrored copy of a four-row block or the cold
    // experts the placement already put on the 8060S. The next layer consumes
    // both halves, so the plan states the dual dependency instead of a
    // linearised stand-in for it.
    if (layers[i] != Device::Host && cold[i] != layers[i] &&
        cold[i] != Device::Host) {
      const Device peer = cold[i];
      if (request.devices[size_t(peer)].arch != 0) {
        Step second{demand.layer, peer, int(peer), last};
        second.waits.push_back(plan.steps.size() - 1);
        plan.steps.push_back(std::move(second));
        done.push_back(plan.steps.size() - 1);
      }
    }
    last = std::move(done);
  }
  return plan;
}

inline bool finite_estimate(const Estimate &estimate) {
  if (!estimate.finite || !std::isfinite(estimate.ns) || estimate.ns <= 0)
    return false;
  for (auto bytes : estimate.vram)
    if (bytes == std::numeric_limits<uint64_t>::max())
      return false;
  return true;
}

} // namespace impl

// A layout is a candidate placement before features are attached.
struct Layout {
  std::string_view name;
  std::vector<Device> layers;
  std::vector<Device> cold;
};

// Greedy depth split: place each layer where it finishes earliest given what
// has already been assigned. This is the "balanced" candidate, not a search.
inline Layout balanced(const Request &request) {
  Layout layout{"balanced", std::vector<Device>(request.layers.size(), Device::R9700),
                std::vector<Device>(request.layers.size(), Device::R9700)};
  const auto quant = quant_profile(quant_of(request.model));
  const PlanPhase phase = plan_phase(request.workload);
  std::array<double, 3> ready{};
  for (size_t i = 0; i < request.layers.size(); ++i) {
    double best = std::numeric_limits<double>::max();
    Device choice = Device::R9700;
    for (Device device : {Device::R9700, Device::Igpu}) {
      const auto &profile = request.devices[size_t(device)];
      if (profile.arch == 0)
        continue;
      const auto cost = impl::layer_cost(request, quant, i, device, device, phase);
      const double candidate = ready[size_t(device)] + cost.compute_ns;
      if (candidate < best) {
        best = candidate;
        choice = device;
      }
    }
    layout.layers[i] = choice;
    layout.cold[i] = choice;
    ready[size_t(choice)] = best;
  }
  return layout;
}

inline std::vector<Layout> layouts(const Request &request) {
  std::vector<Layout> out;
  const size_t n = request.layers.size();
  out.push_back({"primary", std::vector<Device>(n, Device::R9700),
                 std::vector<Device>(n, Device::R9700)});
  out.push_back({"secondary", std::vector<Device>(n, Device::Igpu),
                 std::vector<Device>(n, Device::Igpu)});
  out.push_back(balanced(request));

  // Attention and dense layers keep the fast device; MoE expert weights split
  // hot/cold. The cold set is streamed only when the router reaches it.
  Layout split{"hot-cold", std::vector<Device>(n, Device::R9700),
               std::vector<Device>(n, Device::R9700)};
  for (size_t i = 0; i < n; ++i) {
    const auto &demand = request.layers[i];
    if (demand.experts && demand.hot_bytes < demand.weight_bytes)
      split.cold[i] = Device::Igpu;
  }
  out.push_back(std::move(split));

  if (request.workload == Workload::Prefill) {
    Layout prefill{"prefill-split", std::vector<Device>(n, Device::R9700),
                   std::vector<Device>(n, Device::R9700)};
    for (size_t i = 0; i < n; ++i) {
      const bool attention = request.layers[i].kv_bytes_per_token != 0;
      prefill.layers[i] = attention ? Device::R9700 : Device::Igpu;
      prefill.cold[i] = prefill.layers[i];
    }
    out.push_back(std::move(prefill));
  }
  return out;
}

inline PlanSelection specialize_plan(const Request &request) {
  PlanSelection result;
  result.fallback = request.baseline;
  if (request.model < Model::MXFP4 || request.model > Model::Glimmer) {
    result.failure = RejectReason::UnsupportedModel;
    return result;
  }
  if (request.layers.empty() || request.layers.size() > max_layers ||
      request.rows <= 0 || !request.ctx) {
    result.failure = RejectReason::EmptyGraph;
    return result;
  }
  if (request.workload == Workload::Unsupported) {
    result.failure = RejectReason::UnsupportedModel;
    return result;
  }
  // The reserved capacity is what the KV cache was allocated for; a request
  // whose active context exceeds it, or whose capacity the class table cannot
  // express, is refused rather than rounded into a class that would let the
  // plan look feasible for an allocation that does not exist.
  const uint32_t capacity = request.ctx_capacity ? request.ctx_capacity
                                                 : request.ctx;
  if (request.ctx > capacity || capacity > 131072) {
    result.failure = RejectReason::ContextOutOfRange;
    return result;
  }

  const auto quant = quant_profile(quant_of(request.model));
  result.signature.model = request.model;
  result.signature.quant = quant.format;
  for (size_t d = 0; d < 3; ++d)
    result.signature.arch[d] = request.devices[d].arch;
  result.signature.plan_abi = 1;
  result.signature.phase = plan_phase(request.workload);
  result.signature.rows = uint32_t(request.rows);
  result.signature.ctx_class = impl::ctx_class(capacity);
  result.signature.layers = uint32_t(request.layers.size());
  result.key.validity = result.signature;
  result.key.link_class = impl::link_class(request);
  result.key.ctx_active_class = impl::ctx_class(request.ctx);

  static constexpr std::array<uint32_t, 11> feature_sets{
      NoFeature,     AsyncPipeline,    DevicePublish,
      QuiesceControl, EnergyAware,     ElasticOccupancy,
      ResidentDescriptors, FixedIbReplay,
      ResidentDescriptors | KernelFusion,
      ResidentDescriptors | FixedIbReplay,
      ResidentDescriptors | FixedIbReplay | DevicePublish};

  const auto base_layouts = layouts(request);
  for (const auto &layout : base_layouts) {
    // The critical path of this layout without any feature is the reference a
    // feature has to beat. It is computed once per layout, not per candidate.
    const Estimate layout_base =
        impl::estimate(request, layout.layers, layout.cold, NoFeature);
    for (const uint32_t features : feature_sets) {
      if (features == DevicePublish && request.workload == Workload::Prefill)
        continue; // prefill already owns the device for the whole prompt
      Candidate candidate;
      candidate.name = layout.name;
      candidate.feature = feature_name(features);
      candidate.layer_device = layout.layers;
      candidate.cold_device = layout.cold;
      candidate.features = features;
      candidate.devices_used = impl::devices_used(layout.layers);
      candidate.est =
          impl::estimate(request, layout.layers, layout.cold, features);
      candidate.plan = impl::to_plan(request, layout.layers, layout.cold);
      if (features != NoFeature)
        candidate.critical_gain_ns =
            layout_base.critical_ns - candidate.est.critical_ns;
      if (!impl::feature_supported(features, request, layout.layers)) {
        candidate.rejection = RejectReason::FeatureUnsupported;
      } else if (!impl::finite_estimate(candidate.est)) {
        candidate.rejection = RejectReason::NonFiniteCost;
      } else if (!candidate.plan.valid()) {
        candidate.rejection = RejectReason::InvalidPlan;
      } else if (features != NoFeature &&
                 candidate.est.cpu_build_ns < layout_base.cpu_build_ns &&
                 candidate.est.gpu_exposed_stall_ns >=
                     layout_base.gpu_exposed_stall_ns &&
                 candidate.est.critical_ns >= layout_base.critical_ns) {
        // The candidate removes host work the GPU already hides. CPU time is
        // not a win on its own, so it is rejected instead of being selected
        // on a number the wall clock never sees. This is the measured IB
        // replay case; ResidentDescriptors removes GPU-exposed uploads and
        // stays eligible.
        candidate.rejection = RejectReason::NoCriticalPathGain;
      } else {
        for (size_t d = 0; d < 3; ++d)
          if (candidate.est.vram[d] &&
              candidate.est.vram[d] + request.reserve_bytes >
                  request.devices[d].usable_bytes)
            candidate.rejection = RejectReason::InfeasibleVram;
      }
      result.candidates.push_back(std::move(candidate));
    }
  }

  double best = std::numeric_limits<double>::max();
  double runner_up = std::numeric_limits<double>::max();
  size_t best_index = npos;
  uint32_t best_devices = 0;
  size_t best_steps = 0;
  for (size_t i = 0; i < result.candidates.size(); ++i) {
    const auto &candidate = result.candidates[i];
    if (candidate.rejection)
      continue;
    // Selection is on the exposed critical path, never on overlapped CPU work.
    const double score = candidate.est.critical_ns +
                         candidate.est.joules * request.costs.energy_weight;
    const size_t steps = candidate.plan.steps.size();
    const bool better =
        score < best ||
        (score == best && candidate.devices_used < best_devices) ||
        (score == best && candidate.devices_used == best_devices &&
         steps < best_steps);
    if (better) {
      if (best_index != npos)
        runner_up = std::min(runner_up, best);
      best = score;
      best_index = i;
      best_devices = candidate.devices_used;
      best_steps = steps;
    } else {
      runner_up = std::min(runner_up, score);
    }
  }

  if (best_index == npos) {
    result.failure = RejectReason::NoCandidate;
    return result;
  }
  result.ok = true;
  result.chosen = best_index;
  result.margin = std::isfinite(runner_up) && best > 0
                      ? (runner_up - best) / best
                      : 0.0;
  result.signature.residency = impl::residency_hash(
      result.candidates[best_index].layer_device,
      result.candidates[best_index].cold_device);
  result.key.validity = result.signature;
  return result;
}

} // namespace specialize
} // namespace nano::hcp
