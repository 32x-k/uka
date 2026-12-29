#pragma once
// End-to-end EXL3-INT8 (Mistral5-Nano 3.25bpw) trunk for the Nano generator:
// loader, hot/cold placement, chunked Prefill and Plain/MTP decode.
//
// Every projection of the published checkpoint is either a 16x16 tail-biting
// trellis (attention, GDP scan, shared experts, dense FFN, MTP linear and the
// routed experts), an Int8W32 table (tok_embeddings, output) or a dense BF16
// matrix (routers, latent projections, conv taps). The kernels in
// exl3_kernels.hpp execute the trellis and Int8W32 forms; this file only
// decides placement and drives the same reference arithmetic the MXFP4 path
// uses for the residual, routing, GDP recurrence and head selection.
#include "uka/common_sampling.hpp"
#include "uka/vision_injection.hpp"
#include "commit.hpp"
#include "draft_readback.hpp"
#include "descriptor_slots.hpp"
#include "prefill_layout.hpp"
#include "prompt_prefix.hpp"
#include "device.hpp"
#include "engram_sidecar.hpp"
#include "exl3_kernels.hpp"
#include "exl3_grouped.hpp"
#include "exl3_head.hpp"
#include "weight_upload.hpp"
#ifdef UKA_NATIVE_PROCESS
#include "uka/direct_reader.hpp"
#include <thread>
#endif
// hcp_kernels.hpp defines HCP_DEVICE_CODE before it includes hcp.hpp, so it has
// to come first: otherwise the shared POD helpers are parsed host-only and the
// router kernels cannot call them.
#include "hcp_kernels.hpp"
#include "hcp_autotune.hpp"
#include "hcp_control.hpp"
#include "hcp_plan.hpp"
#include "hcp_specialize.hpp"
#include "hcp_exec.hpp"
#include "hcp_layout.hpp"
#include "hcp_memory_lifecycle.hpp"
#include "hcp_multidim.hpp"
#include "hcp_op_registry.hpp"
#include "hcp_selective_gpu.hpp"
#include "hcp_state_tx.hpp"
#include "exl3_dsa.hpp"
#include "dsa_bound.hpp"
#include "kv_store.hpp"
#if defined(UKA_NATIVE_PROCESS)
// N5: only the native shim can bracket a model section; the HIP build has no
// direct path and takes the launches below unchanged.
#include "native_direct_section.hpp"
extern "C" hipError_t uka_native_draft_readback(void *, const void *, size_t);
#endif
#include "mtp_depth.hpp"
#include "short_mqa.hpp"
#include "exl3_gdp.hpp"
#include "gdp_prefill.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace nano {

// Diagnostic for the kernel-boundary measurement: report the weight bytes a
// batched projection is about to read, so the per-kernel GPU-time table can be
// joined with the bytes that kernel moved. Off by default; it only prints, and
// it never runs unless UKA_NATIVE_KERNEL_BYTES is set.
inline bool kernel_bytes_enabled() {
  static const bool enabled = std::getenv("UKA_NATIVE_KERNEL_BYTES") != nullptr;
  return enabled;
}

// Shift the convolution bank once per chunk: the three positions after the
// chunk are the last three live rows of the projections, or the old tail
// for a block shorter than three rows. Pure copies, so the bank the sequential
// form would have built row by row is reproduced exactly.
__global__ __launch_bounds__(512) void gdp_shift(
    const float *__restrict__ proj, float *__restrict__ history, int M,
    int live) {
  constexpr int width = Conv4::width;
  const int ko = M * D, vo = M * (D + R * D);
  for (int j = 0; j < 3; j++) {
    const int p = live - 3 + j;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
      history[j * width + i] =
          p < 0 ? history[(p + 3) * width + i]
                : *gdp_proj_at(proj, ko, vo, p, i);
  }
}

// ---------------------------------------------------------------------------
// Device-resident residual tails.
//
// The residual stream, the sublayer input and every sublayer output stay in
// device memory, so a layer becomes one burst of launches and no host round
// trip. The arithmetic mirrors reference.hpp exactly: the stream weights are
// sigmoid() of the read logits, the expf behind every sigmoid is the ported
// glibc one above, and the RMS reduction accumulates float products into a
// double. The host reference seeds std::inner_product with 0.0, and for these
// magnitudes every partial sum of that double accumulation is exact, so any
// deterministic reduction order lands on the same value.
// ---------------------------------------------------------------------------

// x[m] = rms(sum_s sigmoid(logit[s]) * wide[m][s], gain)
__global__ __launch_bounds__(256) void wide_read(
    const float *__restrict__ wide, const float *__restrict__ logits,
    const float *__restrict__ gain, float *__restrict__ x, int dim,
    int32_t *finite_row = nullptr) {
  const float *base = wide + size_t(blockIdx.x) * 3 * dim;
  float *dst = x + size_t(blockIdx.x) * dim;
  const float w0 = gdp_sigmoid(logits[0]), w1 = gdp_sigmoid(logits[1]),
              w2 = gdp_sigmoid(logits[2]);
  double acc = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = (w0 * base[i] + w1 * base[dim + i]) + w2 * base[2 * dim + i];
    dst[i] = v;
    acc += double(v * v);
  }
  __shared__ double sd[256];
  __shared__ float sinv;
  sd[threadIdx.x] = acc;
  __syncthreads();
  for (int step = 1; step < 256; step *= 2) {
    if (!(threadIdx.x & (2 * step - 1)))
      sd[threadIdx.x] += sd[threadIdx.x + step];
    __syncthreads();
  }
  if (!threadIdx.x) {
    sinv = float(1.0 / sqrt(sd[0] / dim + 1e-5f));
    if (finite_row && blockIdx.x + 1 == gridDim.x)
      *finite_row = __builtin_isfinite(sd[0]);
  }
  __syncthreads();
  const float inv = sinv;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    dst[i] = dst[i] * inv * gain[i];
}

// Fixed-width reader for the mixer layers. Keep each component in a
// register and reproduce wide_read's adjacent-pair tree: five steps within
// each wave and the last three over the eight wave sums.
__global__ __launch_bounds__(256) void wide_read_cached(
    const float *__restrict__ wide, const float *__restrict__ coeff,
    const float *__restrict__ gain, float *__restrict__ output,
    float *__restrict__ shortcut) {
  if (blockIdx.y) {
    coeff += 3;
    gain += D;
  }
  const int t = threadIdx.x;
  const float *base = wide + size_t(blockIdx.x) * 3 * D;
  float *dst = (blockIdx.y ? shortcut : output) + size_t(blockIdx.x) * D;
  static_assert(D % 256 == 0);
  float value[D / 256];
  double acc = 0;
#pragma unroll
  for (int i = 0; i < D / 256; i++) {
    int c = i * 256 + t;
    float x = (coeff[0] * base[c] + coeff[1] * base[D + c]) +
              coeff[2] * base[2 * D + c];
    value[i] = x;
    acc += double(x * x);
  }
  const float inv = rms_inverse_256(acc);
#pragma unroll
  for (int i = 0; i < D / 256; i++) {
    int c = i * 256 + t;
    dst[c] = value[i] * inv * gain[c];
  }
}

// wide[m][s] = keep[s] * wide[m][s] + weight[s] * y[m]
__global__ void wide_write(float *__restrict__ wide,
                           const float *__restrict__ y,
                           const float *__restrict__ logits,
                           const float *__restrict__ retention, int dim) {
  int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  float *base = wide + size_t(blockIdx.x) * 3 * dim;
  const float v = y[size_t(blockIdx.x) * dim + i];
  for (int s = 0; s < 3; s++) {
    const float keep = 1.f - .1f * gdp_sigmoid(-retention[s]);
    const float w = 2.f * gdp_sigmoid(logits[s]);
    base[size_t(s) * dim + i] = keep * base[size_t(s) * dim + i] + w * v;
  }
}

// The residual coefficients depend only on layer metadata. Evaluate them
// once on the same device with exactly the scalar writer's math.
__global__ void prepare_wide_coefficients(float *meta, int stride) {
  int s = threadIdx.x;
  float *row = meta + blockIdx.x * stride;
  row[12 + s] = 2.f * gdp_sigmoid(row[3 + s]);
  row[15 + s] = 1.f - .1f * gdp_sigmoid(-row[6 + s]);
  row[18 + s] = gdp_sigmoid(row[s]);
  row[21 + s] = gdp_sigmoid(row[9 + s]);
}

__global__ void wide_write_cached(float *__restrict__ wide,
                                  const float *__restrict__ y,
                                  const float *__restrict__ coeff, int dim,
                                  const float *__restrict__ routed) {
  int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  float *base = wide + size_t(blockIdx.x) * 3 * dim;
  const size_t k = size_t(blockIdx.x) * dim + i;
  const float v = routed ? y[k] + routed[k] : y[k];
#pragma unroll
  for (int s = 0; s < 3; s++)
    base[s * dim + i] = coeff[3 + s] * base[s * dim + i] + coeff[s] * v;
}

// Feed a layer's residual update straight into the next layer's reader.
// Shortcut and principal readers must both see the new triple. Save it once
// for the next writer and use its register values for both ordered norms.
template <bool Carry, bool Routed>
__global__ __launch_bounds__(256) void wide_advance(
    float *__restrict__ wide, const float *__restrict__ y,
    const float *__restrict__ routed, const float *__restrict__ write,
    const float *__restrict__ read, const float *__restrict__ gain,
    float *__restrict__ output, float *__restrict__ shortcut) {
  constexpr int readers = Carry ? 2 : 1;
  const int t = threadIdx.x;
  const int row = blockIdx.x * D;
  float *base = wide + 3 * row;
  float values[readers][D / 256];
  double sum[readers]{};
#pragma unroll
  for (int j = 0; j < D / 256; ++j) {
    int c = j * 256 + t;
    float v = Routed ? y[row + c] + routed[row + c] : y[row + c];
    float b[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      b[s] = write[s + 3] * base[s * D + c] + write[s] * v;
      base[s * D + c] = b[s];
    }
#pragma unroll
    for (int r = 0; r < readers; ++r) {
      const auto *w = read + 3 * r;
      float x = (w[0] * b[0] + w[1] * b[1]) + w[2] * b[2];
      values[r][j] = x;
      sum[r] += double(x * x);
    }
  }

  // Reproduce wide_read_cached's tree, including the eight wave sums.
  __shared__ double waves[readers][8];
  __shared__ float inv[readers];
#pragma unroll
  for (int r = 0; r < readers; ++r) {
    double x = sum[r];
#pragma unroll
    for (int s = 1; s < 32; s *= 2)
      x += __shfl_down(x, s, 32);
    if (t % 32 == 0)
      waves[r][t / 32] = x;
  }
  __syncthreads();
  if (t < 32 * readers) {
    int r = t / 32;
    double x = t % 32 < 8 ? waves[r][t % 32] : 0.;
#pragma unroll
    for (int s = 1; s < 8; s *= 2)
      x += __shfl_down(x, s, 32);
    if (t % 32 == 0)
      inv[r] = float(1.0 / sqrt(x / D + 1e-5f));
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < readers; ++r) {
    float *dst = (r ? shortcut : output) + row;
#pragma unroll
    for (int j = 0; j < D / 256; ++j) {
      int c = j * 256 + t;
      dst[c] = values[r][j] * inv[r] * gain[r * D + c];
    }
  }
}

// Seed all three streams with the token embedding of each row.
__global__ void wide_init(float *__restrict__ wide, const float *__restrict__ e,
                          int dim) {
  int i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const float v = e[size_t(blockIdx.x) * dim + i];
  float *base = wide + size_t(blockIdx.x) * 3 * dim;
  base[i] = v;
  base[dim + i] = v;
  base[2 * dim + i] = v;
}

__global__ void add_inplace(float *__restrict__ a, const float *__restrict__ b,
                            int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    a[i] += b[i];
}

// a += b + c, the association the host residual loops use.
__global__ void add2_inplace(float *__restrict__ a, const float *__restrict__ b,
                             const float *__restrict__ c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    a[i] = a[i] + (b[i] + c[i]);
}

// r[m] = rms(sum_j weight[m][j] * eout[m][j], gain)
__global__ __launch_bounds__(256) void moe_combine(
    const float *__restrict__ eout, const float *__restrict__ weight,
    const float *__restrict__ gain, float *__restrict__ r, int experts,
    int dim) {
  const float *src = eout + size_t(blockIdx.x) * experts * dim;
  float *dst = r + size_t(blockIdx.x) * dim;
  double acc = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float s = 0;
    for (int j = 0; j < experts; j++)
      s += src[size_t(j) * dim + i] * weight[blockIdx.x * experts + j];
    dst[i] = s;
    acc += double(s * s);
  }
  __shared__ double sd[256];
  __shared__ float sinv;
  sd[threadIdx.x] = acc;
  __syncthreads();
  for (int step = 1; step < 256; step *= 2) {
    if (!(threadIdx.x & (2 * step - 1)))
      sd[threadIdx.x] += sd[threadIdx.x + step];
    __syncthreads();
  }
  if (!threadIdx.x)
    sinv = float(1.0 / sqrt(sd[0] / dim + 1e-5f));
  __syncthreads();
  const float inv = sinv;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    dst[i] = dst[i] * inv * gain[i];
}


// One EXL3 matrix resident on one device.
struct Exl3Mat {
  int rows = 0, cols = 0, rate = 0, dev = 0;
  const uint32_t *trellis = nullptr;
  const __half *suh = nullptr, *svh = nullptr;
};

struct Exl3Dense {
  int rows = 0, cols = 0;
  const BF *p = nullptr;
};

struct Exl3Int8 {
  int rows = 0, cols = 0;
  const int8_t *q = nullptr;
  const __half *scales = nullptr;
};

// The widest prefill block, and the row count the chunk-scaled buffers are
// sized for. UKA_NANO_PREFILL_CHUNK caps the block a run actually uses.
#ifndef UKA_NANO_CHUNK
#define UKA_NANO_CHUNK 256
#endif

struct Exl3Model {
  // Prefill batch, and the row count every chunk-scaled buffer is sized for.
  // The kernels carry the row count in their accumulators, so no single launch
  // is wider than 64 rows: a wider chunk is split into 64-row sub-batches by
  // submit_exl3 and 32-row ones by submit_dense, which is bit-exact because the
  // rows are independent. The prefill loop can also pick a smaller projection
  // tile for the tail. UKA_NANO_PREFILL_CHUNK caps the width for comparisons.
  static constexpr int chunk = UKA_NANO_CHUNK;
  static_assert(chunk >= 64 && chunk <= 512 && (chunk & (chunk - 1)) == 0);
  // GDP recurrent banks. Plain decode updates the live bank in place; Verify
  // advances through the others and accepts by moving the live index.
  static constexpr int banks = 5;
  static constexpr int stride = H * V * K;
  static constexpr size_t state_size = size_t(32) * stride;
  static constexpr size_t history_size = size_t(32) * 3 * Conv4::width;
  static constexpr int cap_in = chunk * 4 * D;
  static constexpr size_t hidden_rows = prefill_layout::hidden_floats(chunk);
  // The widest burst one row writes into the residual buffer is the GDP
  // layer's six projections, which land side by side: D + R*D + R*H*V + H*R +
  // H + H*V floats. A chunk-width pass writes that burst once per row, so the
  // buffer is sized by the row count and not by the widest single row.
  static constexpr int out_row = prefill_layout::out_row;
  static constexpr int cap_out = chunk * out_row;
  static constexpr int tap_count = 4 * Conv4::width;
  // Four convolution taps, A_log, dt_bias and the output norm of one GDP
  // layer, packed so the device tail reads them with one pointer.
  static constexpr int meta_stride = tap_count + 2 * H + H * V;

  Exl3Checkpoint &ck;
  Native cfg;
  std::string pattern;
  bool mtp;
  Arena gpu[2];
  hipStream_t streams[2]{};
  // N5: a bracket around one device's share of a dispatched layer. It records
  // the launches, then issues them through the direct sink instead of the shim.
  // Fail-closed: when it is not admitted nothing was recorded and the same
  // launches run through the shim.
  static bool direct_section_begin(hipStream_t stream, size_t rows) {
#if defined(UKA_NATIVE_PROCESS)
    return uka::amd::direct::section_begin(stream, uint32_t(rows));
#else
    (void)stream;
    (void)rows;
    return false;
#endif
  }
  static bool direct_section_end() {
#if defined(UKA_NATIVE_PROCESS)
    return uka::amd::direct::section_end();
#else
    return false;
#endif
  }
  int current = -1;

  std::map<std::string, Exl3Mat> mats;
  std::map<std::string, Exl3Dense> dense;
  std::map<std::string, Exl3Int8> int8;
  std::map<std::string, Vec> vectors;
  std::map<std::string, std::vector<std::array<Exl3Mat, 2>>> experts;
  // The 8060S copy of every routed expert. The R9700 keeps only the hot
  // experts, so a layer whose jobs are split across the two cards can still
  // send any (row, expert) pair to either one. Empty unless the split is on.
  std::map<std::string, std::vector<std::array<Exl3Mat, 2>>> experts_uma;
  std::map<std::string, std::array<bool, E>> hot_set;
  std::map<std::string, std::array<uint64_t, E>> hits;
  bool record_hits = false;
  bool serial = false;
  // Split the routed-expert jobs of an M=4 verify block across both cards
  // instead of running every hot expert on the R9700 and leaving the 8060S
  // idle. Plain decode and the M=8 prefill batch keep the residency placement.
  bool dual_moe = true;
  // Every `dual_stride`-th hot job of the verify block goes to the 8060S.
  // Stride 8 measured best: the 8060S's batch bandwidth is roughly one fifth
  // of the R9700's, so the nominal 3:1 split (stride 4) over-subscribes it.
  // Cold jobs always go there.
  int dual_stride = 8;
  bool balance_checked = false;
  std::vector<hcp::VerifyCost> verify_costs;
  uint64_t balanced_blocks = 0;
  EngramSidecar *engram = nullptr;
  EngramTokens engram_tokens{};

  // ---- uka-hcp (HeteroControlPlane) -------------------------------------
  // Off by default. When the mode asks for dispatch and the probe admits it,
  // the MoE router runs on the device and the routed-expert dispatch never
  // comes home; see hcp.hpp for the ring/epoch contract. Nothing below is
  // allocated or touched unless that happened.
  hcp::Mode hcp_mode = hcp::Mode::Off;
  std::optional<hcp::Supervisor> hcp_sup;
  hcp::CommandRing hcp_ring{64};
  std::map<std::string, int> hcp_index;
  std::vector<char> hcp_cold;   // per group: a cold expert exists
  // Per group: the trellis rate of w1/w2 on each card. A batch is one launch,
  // so every expert a pass can reach has to share a rate.
  std::vector<std::array<int, 2>> hcp_rate, hcp_rate_uma;
  HcpGroup *hcp_group_dev[2]{};
  HcpExpert *hcp_expert_dev[2]{};
  float *hcp_bias_dev[2]{};
  unsigned char *hcp_hot_dev[2]{};
  int *hcp_ids[2]{};
  float *hcp_w[2]{};
  int8_t *hcp_mask[2]{};
  // Per card, per row: the fault bits the router (R9700) and the plan mailbox
  // check (8060S) accumulated. The host reads both at the head wait it already
  // performs and fails the request if either is non-zero, so one card's bad
  // plan can never turn into tokens.
  unsigned *hcp_rowfault[2]{};
  HcpRecord *hcp_ring_dev = nullptr, *hcp_rec_pin = nullptr;
  // The second half of the pinned buffer receives secondary faults directly
  // from a mapped plan, or via the peer copy in the device-local path.
  unsigned *hcp_fault_dev = nullptr, *hcp_fault_pin = nullptr;
  // Device-local mailboxes for the peer/staged paths. Each 256-byte slot
  // carries the plan the 8060S uses to build its batch.
  HcpMailbox *hcp_mbox[2]{};
  // Native maps pinned GTT in both VMs. A shared mailbox selects direct
  // producer/consumer access to the matching pinned staging slots.
  HcpMailbox *hcp_shared = nullptr;
  // Mirror the tail and optional witness rows in UMA. Keep the entire
  // primary copy for fallback, non-dispatched execution and larger batches.
  static constexpr int head_tail = 3 * 16384;
  static constexpr int cut_tail = head_tail - 4096;
  static constexpr int indexed_tail = 65536;
  static constexpr int witness_start = 1024, witness_rows = 3072;
  static constexpr int helper_rows = indexed_tail + witness_rows;
  int8_t *head_replica = nullptr;
  uint32_t *peer_hi = nullptr;
  float *peer_rad = nullptr;
  head_index::State *peer_bound = nullptr;
  uint32_t *head_hi = nullptr;
  uint32_t *head_fifth = nullptr;
  float *head_rad5 = nullptr;
  float *head_rad = nullptr;
  head_index::State *head_bound = nullptr;
  // At most three drafts followed by one target before the host reads IDs.
  struct HeadEvents {
    hipEvent_t ready{}, copied{}, returned{};
  };
  std::array<HeadEvents, 4> head_events{};
  // true: the second card reads the mailbox; false: it reruns the router, the
  // control path the A/B measures against.
  bool hcp_mbox_route = true;
  // Send only the latent rows to a card that reads the plan from the mailbox
  // (R4.2). Measured and not adopted: it cuts the projection payload 40%
  // (34.86 -> 20.92 MiB per 256 Plain tokens) and moves decode by nothing
  // (53.11 vs 53.14 tok/s, four alternating runs). Inside the async-output
  // experiment it also cost 2x on the Plain path (26.4 vs 53.7 tok/s); that
  // experiment is gone and the regression does not reproduce, so the 2x is not
  // charged to the reduction. It stays available for a link where the payload
  // really is the cost, but the default is the full projection.
  bool hcp_latent_only = false;
  // 0 peer DMA for both payloads, 1 staged through pinned host memory, 2 peer
  // above hcp_peer_min bytes and staged below it. The measured default is 0:
  // on this OCuLink pair a peer DMA is faster even for the 2 KiB M=1 payload
  // (53.1 vs 52.1 decode_tps Plain, 59.4 vs 57.9 MTP), so the size heuristic of
  // 2 only ever bought the slower copy. It stays available for a link where a
  // small peer copy really is expensive.
  int hcp_transfer = 0;
  // A dispatched layer is a Plain row or a four row Verify block.
  static constexpr int hcp_rows_max = 4, hcp_jobs_max = 2 * 4 * A;
  static constexpr size_t hcp_peer_min = 8192;
  // One staging slot: the widest payload a layer can stage.
  static constexpr size_t hcp_proj_slot = size_t(hcp_rows_max) * (E + L);
  static constexpr size_t hcp_eout_slot = size_t(hcp_rows_max) * A * L;
  // One pinned staging buffer per ring slot and direction, so a copy still in
  // flight is never overwritten by the next layer's.
  float *hcp_stage_proj = nullptr, *hcp_stage_eout = nullptr;
  // Dispatch scratch of its own: sharing batch_xh/batch_raw with the host path
  // would let a queued plan point into a buffer the host path reallocates when
  // it takes a layer back after a fault.
  float *hcp_xh[2]{}, *hcp_raw[2]{};
  Exl3Job *hcp_jobs[2]{};
  // One arrival count per (job slot, row tile) for the fused pass, zeroed once
  // at start-up: the arriving block puts its own back, so a batch never has to
  // clear them between layers.
  unsigned *hcp_tickets[2]{};
  float *hcp_proj1 = nullptr, *hcp_eout1 = nullptr;
  hipStream_t hcp_copy = nullptr;
#ifndef UKA_NATIVE_PROCESS
  hipEvent_t hcp_latent_ready{};
#endif
  // One event set per ring slot. The ring allows at most `slots` layers in
  // flight, so a slot's events are only reused after the host validated the
  // record that owns them: an event is never re-recorded while an outstanding
  // wait on it is still in the queue.
  static constexpr int hcp_events = 64;
  hipEvent_t hcp_ev[3][hcp_events]{};   // 0 dense-ready, 1 copy, 2 eout
  // R4: cross-device payload accounting. The host path moves a projection
  // (router logits + latents) to the 8060S, brings the expert output back and
  // carries the plan and the fault words with them; these counters say how
  // many bytes and copies of each a run actually paid, so a reduction can be
  // compared on bytes and on time instead of by assertion.
  uint64_t hcp_comm_proj_bytes = 0, hcp_comm_proj_copies = 0;
  uint64_t hcp_comm_eout_bytes = 0, hcp_comm_eout_copies = 0;
  uint64_t hcp_comm_mbox_bytes = 0, hcp_comm_mbox_copies = 0;
  uint64_t hcp_comm_fault_bytes = 0, hcp_comm_fault_copies = 0;
  uint64_t hcp_comm_peer_layers = 0;
  int hcp_checked = 0;
  int moe_dumped = 0;
  bool hcp_ready = false;

  // ---- kernel-byte diagnostic (UKA_NATIVE_KERNEL_BYTES) -------------------
  // The router decides on the device which jobs each card reads, so the host
  // cannot name the weight bytes of an expert pass at submit time without a
  // wait inside the layer. Each router run instead increments one counter per
  // job it owns, and each pass records the shape it read; the two are joined
  // at the end of the run, when the GPU is idle anyway. Off by default.
  struct HcpByteRec {
    uint64_t seq;
    int dev, layer, pass, jobs, rate, rows, cols, fused;
  };
  std::vector<HcpByteRec> hcp_byte_log;
  unsigned *hcp_owned[2]{};
  uint64_t hcp_route_calls[2]{}, hcp_route_slot[2]{};
  static constexpr size_t hcp_owned_slots = size_t(1) << 14;

  // The counter this router run increments, or nullptr when the diagnostic is
  // off. Each run takes the next ring entry, so a pass that is submitted later
  // can still be joined with the count its own router produced. The ring is
  // allocated once at start-up, never inside a layer's direct section.
  unsigned *hcp_owned_next(int d) {
    if (!kernel_bytes_enabled() || !hcp_owned[d])
      return nullptr;
    hcp_route_slot[d] = hcp_route_calls[d]++;
    return hcp_owned[d] + size_t(hcp_route_slot[d] % hcp_owned_slots);
  }
  // One line per expert pass: the bytes are the weight tiles the card's own
  // job count reads, so the per-dispatch clock table and this line describe the
  // same work. `fused=1` means the pass was one kernel, not input/matvec/output.
  void dump_moe_bytes() {
    if (!kernel_bytes_enabled() || hcp_byte_log.empty())
      return;
    HIP(hipDeviceSynchronize());
    std::vector<unsigned> counts;
    for (int d = 0; d < 2; d++) {
      if (!hcp_owned[d])
        continue;
      use(d);
      counts.assign(hcp_owned_slots, 0);
      HIP(hipMemcpy(counts.data(), hcp_owned[d],
                    hcp_owned_slots * sizeof(unsigned), hipMemcpyDeviceToHost));
      if (hcp_route_calls[d] > hcp_owned_slots)
        std::fprintf(stderr,
                     "[native-moe-bytes] dev=%d WARNING %llu router runs "
                     "wrapped %zu counters\n",
                     d, (unsigned long long)hcp_route_calls[d],
                     hcp_owned_slots);
      for (const auto &r : hcp_byte_log) {
        if (r.dev != d)
          continue;
        const unsigned owned = counts[size_t(r.seq % hcp_owned_slots)];
        const size_t bytes =
            size_t(owned) * exl3_weight_bytes(r.rows, r.cols, r.rate);
        std::fprintf(stderr,
                     "[native-moe-bytes] dev=%d layer=%d pass=%d jobs=%d "
                     "owned=%u rate=%d rows=%d cols=%d fused=%d bytes=%zu\n",
                     r.dev, r.layer, r.pass, r.jobs, owned, r.rate, r.rows,
                     r.cols, r.fused, bytes);
      }
    }
    use(0);
    hcp_byte_log.clear();
  }

  bool hcp_active() const { return hcp_ready && hcp_sup && hcp_sup->active(); }

  // ---- uka-hcp: common plan ABI and per-workload autotune -----------------
  // The model adapter describes its own layer DAG once, in the plan ABI of
  // hcp_plan.hpp, and the runtime admits a workload only when that description
  // validates. The description schedules nothing: the existing launches stay
  // exactly as they are, and PlanRun only restates the Verify commit rule the
  // decode loop already follows (commit.hpp). A disagreement between the two
  // fails the request instead of emitting a token.
  //
  // `--hcp=auto` measures the host path against the dispatched path in
  // chronological ABBA order, per workload (Plain M=1, MTP M=4), and only then
  // selects. Until the ten blocks are in, the candidate arm is the only one
  // that dispatches, so a fresh session starts fail-closed on the host path.
  // Prefill M>=8 has no dispatched plan at all: hcp_begin only accepts M=1 and
  // M=4, so that workload is recorded as off rather than left ambiguous.
  static constexpr int hcp_no_match = hcp::no_match; // a draft that cannot match

  // The shape slots, in the order the arrays below use them. Slot 1 stays the
  // four-row plan because the Verify commit rule reads it.
  static constexpr int hcp_shapes = 3;
  static constexpr int hcp_shape_rows(int k) {
    return k == 0 ? 1 : k == 1 ? 4 : 2;
  }
  static constexpr int hcp_shape_slot(size_t M) {
    return M == 1 ? 0 : M == hcp_rows_max ? 1 : M == 2 ? 2 : -1;
  }
  hcp::ExecutionPlan hcp_plan[hcp_shapes]; // rows 1, 4 and 2
  bool hcp_plan_ok[hcp_shapes] = {false, false, false};

  struct HcpTune {
    hcp::Workload workload = hcp::Workload::Unsupported;
    int rows = 0;
    std::array<hcp::Abba, 10> blocks{};
    size_t have = 0;
    int step = 0; // 0..3 inside the current ABBA block
    double a1 = 0, b1 = 0, b2 = 0, a2 = 0;
    bool candidate = false; // the arm this step would take if undecided
    bool decided = false;
    hcp::Mode selected = hcp::Mode::Off;
    hcp::Reason reason = hcp::Reason::Missing;
    double median = 0, p = 1;
  };
  HcpTune hcp_tune[4]; // Plain, MTP M=4, Prefill, MTP M=2
  int hcp_tune_in_flight = -1;
  bool hcp_prompt_done = false;

  // ---- U1: cost-based plan specialization on the real checkpoint ----------
  // hcp_plan.hpp says what the adapter will launch; hcp_specialize.hpp asks
  // whether that placement is the one the cost model would build, and refuses
  // to admit a placement it cannot show feasible. The request is filled from
  // the checkpoint's own byte counts (one routed expert, the non-routed
  // remainder) and from the placement that was actually built, so the answer
  // is about this model on this pair of cards, not a nominal one.
  hcp::specialize::Signature hcp_sig[hcp_shapes]{};
  bool hcp_sig_ok[hcp_shapes] = {false, false, false};
  double hcp_sig_margin[hcp_shapes] = {0, 0, 0};
  std::string hcp_sig_choice[hcp_shapes], hcp_sig_feature[hcp_shapes];
  // U1/S2: the executable subplans for each shape, the variant bound to the
  // current allocation epoch, and the counters the run reports. `hcp_exec` is
  // built once per shape; a bind only re-validates what already exists.
  hcp::exec::Selection hcp_exec[hcp_shapes];
  hcp::exec::RuntimeFacts hcp_exec_facts[hcp_shapes];
  size_t hcp_exec_bound[hcp_shapes] = {hcp::exec::npos, hcp::exec::npos,
                                       hcp::exec::npos};
  size_t hcp_exec_route[hcp_shapes] = {hcp::exec::npos, hcp::exec::npos,
                                       hcp::exec::npos};
  uint64_t hcp_exec_epoch[hcp_shapes] = {0, 0, 0};
  hcp::exec::Trace hcp_exec_trace;
  // The allocation epoch moves whenever a device pointer does, so a bound
  // subplan is re-validated at the next pass instead of being trusted.
  uint64_t hcp_alloc_epoch = 1;
  uint32_t hcp_ctx_active = 0; // sequence length the next pass will read
  // The execution policy the runtime was built and measured with. A bound
  // subplan may replace it, but an operator's explicit env choice wins.
  bool desc_resident_ = true;
  int desc_fuse_ = 0;
  bool desc_resident_forced_ = false;
  bool desc_fuse_forced_ = false;
  Exl3Stats hcp_stats{};
  // U4: the control loop's governor. On hardware where the loop cannot live on
  // the GPU (R2 unsupported) its suspend action has nothing to stop, so what it
  // contributes here is the accounting and the stop-on-fault path.
  hcp::control::Governor hcp_gov;
  std::chrono::steady_clock::time_point hcp_gov_t0;

  // ---- U1 v3.3 S3-S10: the foundation contracts on the live runtime --------
  using Flayout = hcp::foundation::Layout;
  using ExecMode = hcp::ExecutionMode;
  //
  // Each of these is a contract the existing decode path now runs *through*,
  // not a second implementation beside it:
  //
  //   S7  a kernel spelling is executable only if the verified catalog holds an
  //       entry for this operation, architecture, phase and tensor geometry;
  //   S8  the peer payload is checked as a layout conversion before the pass, so
  //       a view the kernels cannot read refuses the dispatched plane instead of
  //       corrupting a tile;
  //   S9  the scratch a pass uses is leased from a single-owner ledger and
  //       cannot be leased again before the completion that pass needs;
  //   S10 the committed prefix is published as one snapshot per step, and a
  //       step whose state does not match the contract fails the request.
  //
  // None of them changes arithmetic: they are gates and accounting, so a run
  // that passes them is bit-identical to the same binary without them. That is
  // what lets the foundation work land before any of it is an optimization.
  static constexpr uint64_t hcp_plan_abi = 1;
  // The build the catalog was verified against. A change to a kernel's spelling
  // or reduction order has to move this, otherwise a stale id would resolve to
  // a kernel with different arithmetic.
  static constexpr uint64_t hcp_kernel_build = 0x3300;
  // The OCuLink class the planner prices (`hcp_spec_request`): one handoff
  // latency and the measured peer bandwidth. A cross-device exchange copy is
  // two DMA halves through a shared GTT surface, so this latency is what the
  // transfer path now achieves; before the shim bounced it, the copy was a host
  // memcpy behind a full drain (0.16 ms a copy) and the planner's link was two
  // orders of magnitude optimistic about the implementation, not about the
  // fabric.
  static constexpr double hcp_link_ns = 1200.0;
  static constexpr double hcp_link_gbs = 7.5;

  // S7: the verified implementations of this build, keyed by spelling, arch and
  // phase.
  hcp::foundation::Registry hcp_catalog;
  uint32_t hcp_catalog_size = 0;

  // S8: the peer payload views of the shape being bound.
  mutable uint32_t hcp_layout_checks = 0;
  mutable uint64_t hcp_layout_xfer = 0;

  // S9: the scratch ledger and the leases of the pass that is running. The
  // regions are registered in the order they are leased, so the i-th lease of a
  // size class is the i-th buffer of that class.
  hcp::foundation::ReusePool hcp_pool;
  static constexpr int hcp_pool_slots = 11;
  std::array<hcp::foundation::Allocation, hcp_pool_slots> hcp_lease{};
  std::array<uint64_t, hcp_pool_slots> hcp_pool_bytes{};
  bool hcp_leased = false;
  uint64_t hcp_pool_step = 0, hcp_pool_leases = 0, hcp_pool_reuses = 0;

  // S10: one transaction per request, armed at the first step that has a budget.
  std::optional<hcp::foundation::StateTx> hcp_tx;
  uint64_t hcp_tx_commits = 0, hcp_tx_plain = 0;

  // S3: the post-commit interval and the shadow chain.
  uint64_t hcp_s3_rounds = 0, hcp_s3_chain_ok = 0, hcp_s3_chain_fault = 0;
  double hcp_s3_exposed_ns = 0, hcp_s3_exposed_max_ns = 0;
  hcp::ExecutionMode hcp_s3_mode = ExecMode::HostDriven;

  // S4/S5: the multidimensional key of each shape and what it decided.
  std::optional<hcp::multidim::PerfKey> hcp_md_last[hcp_shapes];
  hcp::multidim::Change hcp_md_change[hcp_shapes] = {
      hcp::multidim::Change::Rebuild, hcp::multidim::Change::Rebuild,
      hcp::multidim::Change::Rebuild};
  uint64_t hcp_md_rebuilds = 0, hcp_md_reranks = 0, hcp_md_reuses = 0;
  uint64_t hcp_topology = 0, hcp_generation = 0;
  // S7/S8: resolved once per shape at load, because the catalog and the payload
  // are properties of the build and the placement rather than of the control
  // plane's mode. A run with the control plane off still reports what the
  // catalog resolved and whether the peer payload binds.
  uint64_t hcp_kid_unfused[hcp_shapes] = {0, 0, 0};
  uint64_t hcp_kid_fold[hcp_shapes] = {0, 0, 0};
  bool hcp_lay_ok[hcp_shapes] = {true, true, true};
  uint64_t hcp_lay_bytes[hcp_shapes] = {0, 0, 0};

  static uint64_t hcp_hash(uint64_t h, uint64_t v) {
    return hcp::specialize::impl::fnv1a(h, v);
  }

  // S7: a spelling's catalog id. One entry exists per launchable combination,
  // so the id names the spelling, the card it runs on and the phase.
  static uint64_t hcp_kernel_key(uint64_t spelling, int dev,
                                 hcp::specialize::PlanPhase phase) {
    return spelling | (uint64_t(dev + 1) << 8) | (uint64_t(phase) << 12);
  }

  // The EXL3 trellis holds rate*16 bytes per 256 weights in 128-wide blocks, so
  // a 128-wide block is 8*rate bytes and a row is cols*rate/16 bytes. The
  // kernels load whole 16-byte units, which is the alignment they are verified
  // at; the arena itself is 256-byte aligned.
  hcp::foundation::Encoding hcp_expert_encoding(int rate) const {
    return {hcp::specialize::QuantFormat::Exl3Int8, 1, 128,
            uint32_t(8 * rate)};
  }
  // An int8w32 table is one int8 per weight in 32-wide blocks with one half
  // scale; the rows start on a 32-byte boundary.

  // S7: build the catalog from the spellings this build launches. Every entry
  // claims the resources the build was audited at (no scratch buffer, no
  // dynamic stack, no register spill), so a variant that needs one is not
  // admissible on this hardware.
  void hcp_catalog_build() {
    using namespace hcp::foundation;
    using hcp::specialize::PlanPhase;
    for (int dev = 0; dev < 2; dev++) {
      const Arch arch = dev ? Arch::gfx1151 : Arch::gfx1201;
      for (PlanPhase phase : {PlanPhase::Decode, PlanPhase::Verify}) {
        const int rate = hcp_expert_rate(dev);
        if (!rate)
          continue;
        auto add = [&](uint64_t spelling, Op op, const Encoding &enc,
                       Flayout layout, bool alias, uint32_t min_rows,
                       uint32_t max_rows, uint32_t col_multiple,
                       uint64_t alignment) {
          const uint64_t id = hcp_kernel_key(spelling, dev, phase);
          const Contract contract{op,           arch,
                                  phase,        Precision::StrictLossless,
                                  ExecMode::HostDriven, enc,
                                  layout,       hcp_plan_abi,
                                  hcp_kernel_build, id};
          if (hcp_catalog.add(Kernel{id, contract, min_rows, max_rows,
                                     col_multiple, alignment, alias,
                                     Resources{0, 0}}))
            ++hcp_catalog_size;
        };
        // The routed-expert matvec has two spellings: three launches with the
        // output Hadamard separate, or the folded one that stages the Hadamard
        // of its own tile in LDS and can therefore read and write the same
        // tile (it needs no activation buffer of its own).
        add(1, Op::Moe, hcp_expert_encoding(rate), Flayout::Exl3Trellis, false,
            128, 65536, 128, 16);
        add(2, Op::Moe, hcp_expert_encoding(rate), Flayout::Exl3Trellis, true,
            128, 65536, 128, 16);
      }
    }
  }

  // The trellis rate of the routed experts on one card. Zero when the card
  // holds none, which is the honest answer for a card the placement does not
  // use.
  int hcp_expert_rate(int dev) const {
    const auto &tables = dev ? experts_uma : experts;
    for (const auto &[name, group] : tables) {
      if (group.empty())
        continue;
      const auto &m = group.front().at(0);
      if (m.dev == dev && m.rate)
        return m.rate;
    }
    return 0;
  }

  // S8: the weight view of one routed expert on one card, as the kernels read
  // it. The payload is the trellis the kernel indexes; suh/svh are separate
  // allocations named by the encoding's metadata.
  std::optional<hcp::foundation::View> hcp_expert_view(int dev) const {
    using namespace hcp::foundation;
    const auto &tables = dev ? experts_uma : experts;
    for (const auto &[name, group] : tables) {
      if (group.empty())
        continue;
      const auto &m = group.front().at(0);
      if (m.dev != dev || m.rows <= 0 || m.cols <= 0 || !m.rate)
        continue;
      View v;
      v.allocation = {0x3000 + uint64_t(dev), hcp_alloc_epoch,
                      uint64_t(m.rows) * uint64_t(m.cols) * uint64_t(m.rate) /
                          16,
                      256, dev ? hcp::Device::Igpu : hcp::Device::R9700};
      v.encoding = hcp_expert_encoding(m.rate);
      v.layout = Flayout::Exl3Trellis;
      v.rows = uint32_t(m.rows);
      v.cols = uint32_t(m.cols);
      v.offset = 0;
      v.stride = uint64_t(m.cols) * uint64_t(m.rate) / 16;
      return v;
    }
    return std::nullopt;
  }

  // S7: whether a routed layer of this shape runs on the 8060S as well, which is
  // what makes the peer architecture part of the shape's admissibility.
  bool hcp_peer_shape(int rows) const {
    if (rows == 4)
      return dual_moe;
    for (char c : hcp_cold)
      if (c)
        return true;
    return false;
  }

  // S7: resolve the two spellings of the routed-expert matvec to the entries
  // this placement can launch. A spelling that is not registered for every card
  // the block runs on resolves to zero, and the selector refuses it instead of
  // launching a kernel the build was not verified with.
  void hcp_kernel_ids(int rows, uint64_t &unfused, uint64_t &fold) const {
    using namespace hcp::foundation;
    using hcp::specialize::PlanPhase;
    unfused = fold = 0;
    const auto phase = rows == 1   ? PlanPhase::Decode
                       : rows >= 8 ? PlanPhase::Prefill
                                   : PlanPhase::Verify;
    const bool peer = hcp_peer_shape(rows);
    for (int dev = 0; dev < 2; dev++) {
      if (dev && !peer)
        break;
      const auto view = hcp_expert_view(dev);
      if (!view)
        return;
      const Arch arch = dev ? Arch::gfx1151 : Arch::gfx1201;
      auto resolve = [&](uint64_t spelling, bool alias) -> uint64_t {
        const uint64_t id = hcp_kernel_key(spelling, dev, phase);
        const Contract contract{Op::Moe,     arch,
                                phase,       Precision::StrictLossless,
                                ExecMode::HostDriven,
                                view->encoding,
                                Flayout::Exl3Trellis, hcp_plan_abi,
                                hcp_kernel_build, id};
        const auto ids = hcp_catalog.candidates(contract, *view, alias);
        return ids.empty() ? uint64_t(0) : ids.front();
      };
      const uint64_t u = resolve(1, false), f = resolve(2, true);
      if (!dev) {
        unfused = u;
        fold = f;
      } else if (!u || !f) {
        unfused = fold = 0;
      }
    }
  }

  // S8: the peer payload of one routed layer, as the layout contract sees it.
  // The projection crosses to the 8060S and the expert output crosses back, so
  // the plan prices two conversions of the bytes the copies actually move. An
  // f32 tile has no quantization, so its encoding is the identity packing: one
  // element per block of four bytes and no side metadata. A view that cannot
  // carry the payload refuses the dispatched plane.
  bool hcp_layout_check(int rows, uint64_t &xfer) const {
    using namespace hcp::foundation;
    xfer = 0;
    ++hcp_layout_checks;
    if (!hcp_peer_shape(rows))
      return true; // this shape crosses no device
    const Encoding f32{hcp::specialize::QuantFormat::Exl3Int8, 1, 1, 4};
    auto tile = [&](hcp::Device device, uint64_t id, uint64_t bytes,
                    uint32_t r, uint32_t c) {
      View v;
      v.allocation = {id, hcp_alloc_epoch, bytes, 256, device};
      v.encoding = f32;
      v.layout = Flayout::RowMajor;
      v.rows = r;
      v.cols = c;
      v.offset = 0;
      v.stride = uint64_t(c) * 4;
      return v;
    };
    // Forward: the projection the 8060S builds its batch from. Return: the
    // expert output the R9700 combines.
    const auto proj = tile(hcp::Device::R9700, 0x1000,
                           uint64_t(chunk) * (E + L) * sizeof(float),
                           uint32_t(rows), uint32_t(E + L));
    const auto proj1 = tile(hcp::Device::Igpu, 0x1001,
                            uint64_t(chunk) * (E + L) * sizeof(float),
                            uint32_t(rows), uint32_t(E + L));
    const auto eout1 = tile(hcp::Device::Igpu, 0x1002,
                            uint64_t(chunk) * A * L * sizeof(float),
                            uint32_t(rows), uint32_t(A * L));
    const auto eout = tile(hcp::Device::R9700, 0x1003,
                           uint64_t(chunk) * A * L * sizeof(float),
                           uint32_t(rows), uint32_t(A * L));
    const auto fwd = conversion(proj, proj1);
    const auto back = conversion(eout1, eout);
    if (!fwd || !back)
      return false;
    // Every candidate binding of this payload needs a copy: the peer has no
    // view of the source allocation, so the contract cannot offer a free one.
    // The plan therefore records the bytes it has to move, and a zero-copy
    // binding would have to be proven by the adapter before it could win.
    if (fwd->kind != Conversion::Copy || back->kind != Conversion::Copy ||
        !fwd->transfer_bytes || !back->transfer_bytes)
      return false;
    xfer = fwd->transfer_bytes + back->transfer_bytes;
    hcp_layout_xfer = xfer;
    return true;
  }

  // S9 tracks distinct physical arena regions. When draft uses wide, its
  // former slot tracks the shared mixer/grouped block instead. One lease
  // covers all serial uses until the existing head wait retires the pass.
  void hcp_pool_init() {
    hcp_pool_bytes = {uint64_t(chunk) * D * sizeof(float),
                      uint64_t(chunk) * D * sizeof(float),
                      uint64_t(chunk) * D * sizeof(float),
                      uint64_t(chunk) * D * sizeof(float),
                      uint64_t(chunk) * (E + L) * sizeof(float),
                      uint64_t(chunk) * L * sizeof(float),
                      uint64_t(chunk) * (dtmp == wide ? A * L : 2 * D) *
                          sizeof(float),
                      uint64_t(chunk) * 3 * D * sizeof(float),
                      uint64_t(chunk) * A * F * sizeof(float),
                      uint64_t(chunk) * A * L * sizeof(float),
                      uint64_t(cap_in) * sizeof(float)};
    for (int i = 0; i < hcp_pool_slots; i++)
      require(hcp_pool.insert({uint64_t(0x2000 + i), 1, hcp_pool_bytes[i], 256,
                               hcp::Device::R9700}));
  }

  // S9: lease the regions this pass uses for its own step, then give them back
  // once the head wait has retired them. A lease that cannot be taken means a
  // region is still owned by an earlier pass, which is a fault, not a reason to
  // run with an unaccounted buffer.
  void hcp_pool_open() {
    const hcp::foundation::Lifetime life{hcp_pool_step, hcp_pool_step, 1};
    for (int i = 0; i < hcp_pool_slots; i++) {
      auto lease = hcp_pool.acquire(hcp::Device::R9700, hcp_pool_bytes[i], 256,
                                    life);
      if (!lease)
        throw std::runtime_error(
            "uka-hcp scratch ledger refused a lease: a region is still owned");
      if (lease->epoch > 1)
        ++hcp_pool_reuses;
      hcp_lease[i] = *lease;
      ++hcp_pool_leases;
    }
    hcp_leased = true;
  }
  void hcp_pool_close() {
    if (!hcp_leased)
      return;
    for (int i = 0; i < hcp_pool_slots; i++)
      if (!hcp_pool.complete(hcp_lease[i], 1) ||
          !hcp_pool.retire(hcp_lease[i], hcp_pool_step))
        throw std::runtime_error(
            "uka-hcp scratch ledger could not retire a region");
    hcp_leased = false;
    ++hcp_pool_step;
  }

  // S10: the committed state as the transaction contract sees it. A bank handle
  // is the state version plus the bank kind, so a handle from an earlier commit
  // never compares equal; the physical ring slot is the version modulo the ring
  // size, which is exactly what the contract's wrap arithmetic checks. The
  // model keeps no sampling state (greedy), so `rng` stays zero.
  hcp::foundation::State hcp_state(uint64_t at, uint64_t remaining,
                                   bool eos_now) const {
    auto handle = [](uint64_t kind, uint64_t version) {
      return (version << 3) | kind;
    };
    hcp::foundation::State s{};
    s.banks = {handle(0, at), handle(1, at), handle(2, at), handle(3, at)};
    s.position = at;
    s.ring = at % uint64_t(state_banks);
    s.rng = 0;
    s.remaining = remaining;
    s.eos = eos_now;
    return s;
  }

  // S10: open the transaction for one step. The request arms it at its first
  // step, with the state the prefill left behind and the number of tokens the
  // request can still commit.
  std::optional<hcp::foundation::Ticket> hcp_tx_open(uint64_t proposed,
                                                    int budget) {
    if (!hcp_tx)
      hcp_tx.emplace(1, hcp_state(uint64_t(position), uint64_t(std::max(0, budget)),
                                  false),
                     uint64_t(limit), uint64_t(state_banks));
    if (budget <= 0)
      return std::nullopt; // the request is over; the loop stops on its own
    auto ticket = hcp_tx->begin(proposed);
    if (!ticket)
      throw std::runtime_error(
          "uka-hcp state transaction refused the step: the position or the "
          "remaining budget left the committed contract");
    return ticket;
  }

  // The snapshot at the verified prefix boundary: the position and budget the
  // step actually reached. The writes it covers (the recurrent and convolution
  // banks of the new slot) completed at the head wait, which is why the
  // retirement is visible here.
  void hcp_tx_close(hcp::foundation::Ticket ticket, uint64_t accepted,
                    int budget, bool eos_now) {
    const auto prefix =
        hcp_state(uint64_t(position), uint64_t(std::max(0, budget - int(accepted))),
                  eos_now);
    if (!hcp_tx->commit(ticket, accepted, prefix, true, true))
      throw std::runtime_error(
          "uka-hcp state transaction rejected the committed prefix");
    ++hcp_tx_commits;
  }

  // S3: the post-commit interval. The host work between the head wait and the
  // next round's issue is the only part a GPU-origin chain could remove, so it
  // is measured here, and the chain contract is replayed in shadow against the
  // decision the host just made: no device dispatch, only the decision compared.
  void hcp_s3_note(std::span<const int> committed, double exposed_ns,
                   int budget, bool fixed_run) {
    hcp_s3_exposed_ns += exposed_ns;
    hcp_s3_exposed_max_ns = std::max(hcp_s3_exposed_max_ns, exposed_ns);
    ++hcp_s3_rounds;
    // The measured policy: this driver cannot publish a decision from the
    // device (R2), so `publish_verified` stays false and the publication cost is
    // unknown. The contract therefore refuses the mode on the capability, not on
    // a cost estimate.
    hcp::selective::Policy policy;
    policy.requested = ExecMode::Hybrid;
    policy.publish_verified = false;
    policy.next_round_verified = false;
    policy.max_chain_steps = size_t(committed.size() + 1);
    policy.exposed_saving_ns = exposed_ns;
    hcp_s3_mode = hcp::selective::choose(policy);
    // Shadow: the same commit through the contract the mode would use, with the
    // capability granted and the publication priced at its lower bound of zero.
    // What is checked is that the interval the host just walked satisfies the
    // chain contract, not that the device could have published it.
    auto shadow = policy;
    shadow.publish_verified = true;
    shadow.dispatch_ns = 0;
    shadow.release_ns = 0;
    shadow.max_chain_steps = 4;
    const int eos_chain = fixed_run ? hcp::no_eos : eos;
    hcp::selective::Chain chain(shadow, size_t(std::max(0, budget)), eos_chain,
                                int8.at("output").rows);
    if (chain.mode() == hcp::ExecutionMode::HostDriven) {
      ++hcp_s3_chain_ok; // the contract kept the host decision for this interval
      return;
    }
    auto action =
        chain.commit({committed, int(committed.size()) - 1, depth});
    while (action == hcp::selective::Action::Replay)
      action = chain.retired(true);
    // The contract's terminal states: a round that can be followed by another,
    // one that spent the last token of the budget, and one that ended at EOS.
    // All three are answers the host must honour, so all three are accepted;
    // any other exit (Fault, Stopped, Host after a partial replay) is not.
    bool ok = false;
    if (action == hcp::selective::Action::Finalize)
      ok = chain.replayed() == int(committed.size()) - 1 &&
           chain.finalized(true, true) == hcp::selective::Action::Host;
    else if (action == hcp::selective::Action::Budget)
      ok = !chain.replayed() && !chain.remaining();
    else if (action == hcp::selective::Action::Eos)
      ok = !fixed_run && !committed.empty() && committed.back() == eos;
    if (ok) {
      ++hcp_s3_chain_ok;
      return;
    }
    ++hcp_s3_chain_fault;
    std::fprintf(stderr,
                 "uka-hcp selective chain: n=%zu accepted=%d depth=%d budget=%d "
                 "action=%d replayed=%d eos=%d vocab=%d left=%zu\n",
                 committed.size(), int(committed.size()) - 1, depth, budget,
                 int(action), chain.replayed(), eos_chain,
                 int8.at("output").rows, chain.remaining());
    throw std::runtime_error(
        "uka-hcp selective chain rejected the round: the commit interval does "
        "not satisfy the chain contract");
  }

  // S4/S5: the multidimensional key of a pass. It carries the ordered
  // architecture, the plan ABI, the quantization, the context bucket, the
  // placement, the direction-specific cost of the payload that crosses and a
  // generation for the immutable catalog. A validity change rebuilds the
  // binding; a perf-key change only re-ranks it.
  std::optional<hcp::multidim::Input> hcp_md_input(int rows) const {
    const int k = hcp_shape_slot(rows);
    if (k < 0)
      return std::nullopt;
    const auto &facts = hcp_exec_facts[k];
    if (!facts.residency || !facts.layers)
      return std::nullopt;
    hcp::multidim::Input in;
    in.signature.base = hcp::exec::impl::live_signature(facts);
    in.signature.topology = hcp_topology;
    in.signature.generation = hcp_generation;
    in.signature.context_limit = facts.ctx_capacity;
    in.signature.weights = hcp::Device::R9700;
    in.signature.kv = hcp::Device::R9700;
    in.ctx = std::max(1u, facts.ctx);
    in.load_class = 1;
    // Direction-specific: the projection crosses to the 8060S and the expert
    // output crosses back. Both are priced from the payload this shape moves and
    // the OCuLink class the planner uses, and a shape with no peer half pays
    // nothing in either direction.
    const double ns_per_byte = 1e9 / (hcp_link_gbs * 1e9);
    if (hcp_peer_shape(rows)) {
      const double out_bytes = double(rows) * double(E + L) * 4.0;
      const double back_bytes = double(rows) * double(A) * double(L) * 4.0;
      in.links[size_t(hcp::Device::R9700)][size_t(hcp::Device::Igpu)].read =
          hcp_link_ns + out_bytes * ns_per_byte;
      in.links[size_t(hcp::Device::Igpu)][size_t(hcp::Device::R9700)].write =
          hcp_link_ns + back_bytes * ns_per_byte;
    } else {
      in.links[size_t(hcp::Device::R9700)][size_t(hcp::Device::Igpu)].read = 0;
      in.links[size_t(hcp::Device::Igpu)][size_t(hcp::Device::R9700)].write = 0;
    }
    return in;
  }

  // The decision for one shape, with the counters the run reports.
  hcp::multidim::Change hcp_md_note(int rows) {
    const int k = hcp_shape_slot(rows);
    if (k < 0)
      return hcp::multidim::Change::Rebuild;
    auto in = hcp_md_input(rows);
    if (!in)
      return hcp::multidim::Change::Rebuild;
    const auto now = hcp::multidim::key(*in);
    if (!now)
      return hcp::multidim::Change::Rebuild;
    auto decision = hcp::multidim::Change::Rebuild;
    if (hcp_md_last[k])
      decision = hcp::multidim::change(*now, *hcp_md_last[k]);
    if (decision == hcp::multidim::Change::Rebuild)
      ++hcp_md_rebuilds;
    else if (decision == hcp::multidim::Change::Rerank)
      ++hcp_md_reranks;
    else
      ++hcp_md_reuses;
    hcp_md_last[k] = *now;
    hcp_md_change[k] = decision;
    return decision;
  }

  static const char *hcp_md_name(hcp::multidim::Change c) {
    switch (c) {
    case hcp::multidim::Change::Rebuild: return "rebuild";
    case hcp::multidim::Change::Rerank: return "rerank";
    case hcp::multidim::Change::Reuse: return "reuse";
    }
    return "unknown";
  }

  // Built after load: the catalog, the topology/generation the multidimensional
  // key needs, and the scratch ledger.
  void hcp_foundation_init() {
    hcp_catalog_build();
    hcp_pool_init();
    // Resolve the spellings and validate the peer payload for every shape the
    // decode loop can run, whatever the control plane is set to.
    for (int k = 0; k < hcp_shapes; k++) {
      const int rows = hcp_shape_rows(k);
      hcp_kernel_ids(rows, hcp_kid_unfused[k], hcp_kid_fold[k]);
      hcp_lay_ok[k] = hcp_layout_check(rows, hcp_lay_bytes[k]);
    }
    for (char c : pattern)
      hcp_topology = hcp_hash(hcp_topology, uint64_t(uint8_t(c)));
    hcp_generation = hcp_hash(hcp_topology, hcp_plan_abi);
    hcp_generation = hcp_hash(hcp_generation, hcp_kernel_build);
    hcp_generation = hcp_hash(hcp_generation, hcp_catalog_size);
  }

  hcp::specialize::Request hcp_spec_request(int rows) const {
    hcp::specialize::Request req;
    req.model = hcp::Model::Exl3Int8;
    // Two rows is a Verify block with one draft, not a Plain row: the depth
    // policy settles on it for English, so it is priced as the round it is.
    req.workload = rows == 1   ? hcp::Workload::Plain
                   : rows >= 8 ? hcp::Workload::Prefill
                               : hcp::Workload::Mtp;
    req.rows = rows;
    // The plan is valid for the KV reservation that was allocated. The sequence
    // actually decoded is a cost input and can grow inside it without
    // invalidating the plan, which is why the two are separate fields.
    req.ctx = uint32_t(limit);
    req.ctx_capacity = uint32_t(limit);
    req.output = 256;
    req.reserve_bytes = 0;
    req.baseline = hcp_plan_of_rows(rows);
    // The peer link is OCuLink: a PCIe fabric, not XGMI. Host staging is the
    // fallback path, so it is modelled as the slower link it is.
    for (int a = 0; a < 2; a++)
      for (int b = 0; b < 2; b++)
        if (a != b)
          req.links[size_t(a)][size_t(b)] = {hcp::specialize::LinkKind::Pcie,
                                             1200.0, 7.5};
    for (int d = 0; d < 2; d++)
      req.links[size_t(d)][size_t(hcp::Device::Host)] = {
          hcp::specialize::LinkKind::Host, 2000.0, 40.0};
    for (int d = 0; d < 2; d++)
      req.links[size_t(hcp::Device::Host)][size_t(d)] = {
          hcp::specialize::LinkKind::Host, 2000.0, 40.0};
    // R2 measured that a device cannot publish the next command on this
    // driver, so device_publish stays false and every candidate that needs it
    // is rejected by the planner instead of by a runtime surprise. U3's overlap
    // credit is set to zero because the measured gain was zero, which keeps the
    // selected feature honest.
    req.costs.async_overlap = 0;
    // R3 was measured on both runtimes and both decode shapes: the HIP runtime
    // is 5.3% faster with the output Hadamard folded on a Plain row and 0.3%
    // faster on a round that drafts; the native runtime is 1.0% and 3.9%
    // slower. The coefficient carries that difference, so the selector
    // reproduces the measurement instead of assuming one runtime's answer for
    // the other. A saving of 2200 ns is 1.0% of a 17.3 ms step over 72 layers.
#ifdef UKA_NATIVE_PROCESS
    req.costs.fusion_saving_ns = rows == 1 ? -2400.0 : -9300.0;
#else
    req.costs.fusion_saving_ns = rows == 1 ? 2200.0 : 120.0;
#endif
    for (int d = 0; d < 2; d++) {
      hipDeviceProp_t prop{};
      HIP(hipGetDeviceProperties(&prop, gpu[d].id));
      req.devices[size_t(d)] = {d ? 0x1151u : 0x1201u,
                                d ? 256.0 : 640.0,
                                uint64_t(prop.totalGlobalMem),
                                false, true, 2};
    }
    int routed = 0;
    for (char kind : pattern)
      routed += kind == 'E' ? 1 : 0;
    const int others = int(pattern.size()) - routed;
    const uint64_t share =
        others > 0 ? hcp_stats.resident() / uint64_t(others) : 0;
    for (int i = 0; i < int(pattern.size()); i++) {
      const char kind = pattern[size_t(i)];
      hcp::specialize::LayerDemand demand;
      demand.layer = kind == 'E'   ? hcp::Layer::Moe
                     : kind == 'M' ? hcp::Layer::Gdp
                     : kind == '*' ? hcp::Layer::Qsa
                                   : hcp::Layer::Dense;
      demand.activation_bytes =
          uint64_t(kind == 'E' ? E + L : D) * sizeof(float);
      if (kind == '*') // the short-context KV row this layer appends
        demand.kv_bytes_per_token = 512 * sizeof(float);
      if (kind == 'E') {
        uint64_t hot = 0;
        auto it = hot_set.find("layers." + std::to_string(i - 1) + ".");
        if (it != hot_set.end())
          for (bool resident : it->second)
            hot += resident ? 1 : 0;
        demand.weight_bytes = uint64_t(E) * hcp_stats.expert;
        demand.hot_bytes = hot * hcp_stats.expert;
        demand.experts = uint32_t(E);
        demand.active_experts = uint32_t(A);
        // The four-row block mirrors every routed expert on the 8060S and the
        // placement rule sends it one job in `stride` of the hot set, so the
        // layer really runs on both cards. The decode placement does not: the
        // 8060S carries the cold set only and a layer runs on one card.
        demand.split = rows == 4 && dual_moe;
        demand.replica_bytes = demand.split ? demand.weight_bytes : 0;
      } else {
        demand.weight_bytes = share;
        demand.hot_bytes = share;
      }
      req.layers.push_back(demand);
    }
    return req;
  }

  // The placement the adapter actually built, as the planner's hash: every
  // layer on the R9700 with the routed cold set on the 8060S. It is fixed after
  // load, so it is hashed once and the hash is what a subplan is checked
  // against.
  uint64_t hcp_residency_hash() const {
    std::vector<hcp::Device> layers(pattern.size(), hcp::Device::R9700);
    std::vector<hcp::Device> cold = layers;
    // `hcp_cold` is per expert table; the ordinal comes from the same index the
    // build used, so the hash describes the placement that exists rather than
    // an assumed layer order.
    for (size_t i = 1; i < pattern.size(); i++) {
      const int ordinal = hcp_routed_ordinal(int(i));
      if (ordinal >= 0 && size_t(ordinal) < hcp_cold.size())
        cold[i] = hcp_cold[size_t(ordinal)] ? hcp::Device::Igpu
                                            : hcp::Device::R9700;
    }
    return hcp::specialize::impl::residency_hash(layers, cold);
  }

  // The facts a subplan is validated against. Everything here is either
  // allocated or measured; nothing is inferred from the plan being checked.
  hcp::exec::RuntimeFacts hcp_runtime_facts(int rows) const {
    hcp::exec::RuntimeFacts facts;
    facts.model = hcp::Model::Exl3Int8;
    facts.quant = hcp::specialize::quant_of(facts.model);
    facts.plan_abi = hcp_plan_abi;
    facts.workload = rows == 1   ? hcp::Workload::Plain
                     : rows >= 8 ? hcp::Workload::Prefill
                                 : hcp::Workload::Mtp;
    facts.rows = uint32_t(rows);
    for (int d = 0; d < 2; d++) {
      hipDeviceProp_t prop{};
      HIP(hipGetDeviceProperties(&prop, gpu[d].id));
      facts.arch[size_t(d)] = d ? 0x1151u : 0x1201u;
      facts.queues[size_t(d)] = 2;
      facts.usable_bytes[size_t(d)] = uint64_t(prop.totalGlobalMem);
    }
    facts.ctx = hcp_ctx_active ? hcp_ctx_active : uint32_t(limit);
    facts.ctx_capacity = uint32_t(limit);
    facts.layers = uint32_t(pattern.size());
    facts.residency = hcp_residency_hash();
    facts.allocation_epoch = hcp_alloc_epoch;
    facts.descriptor_fits = desc_plan_.fits;
    facts.descriptor_slots = desc_plan_.total_slots;
    facts.descriptor_stride = desc_plan_.stride_bytes;
    facts.route_admissible = hcp_active() && (rows != 4 || dual_moe);
    facts.descriptor_resident = desc_resident_;
    facts.kernel_fold = desc_fuse_ > 0;
    // S7/S8: the verified implementation each spelling of this shape launches,
    // and whether the payload the pass hands over is a legal binding. A shape
    // whose spelling the catalog cannot resolve, or whose payload cannot be
    // converted, is refused by the selector instead of running a kernel the
    // build was not verified with.
    const int k = hcp_shape_slot(size_t(rows));
    if (k >= 0) {
      facts.kernel_unfused_id = hcp_kid_unfused[k];
      facts.kernel_fold_id = hcp_kid_fold[k];
      facts.layout_ok = hcp_lay_ok[k];
      facts.layout_bytes = hcp_lay_bytes[k];
    }
    return facts;
  }

  // Bind the executable subplan for this pass shape. Nothing is generated here:
  // the variants were built once per shape, and a new allocation epoch only
  // re-validates them, falling through to the next variant the same selection
  // already offered when the bound one no longer fits.
  void hcp_exec_bind(size_t M) {
    const int k = hcp_shape_slot(M);
    if (k < 0 || hcp_exec[k].candidates.empty())
      return;
    auto &facts = hcp_exec_facts[k];
    facts.rows = uint32_t(M);
    facts.workload = M == 1   ? hcp::Workload::Plain
                     : M >= 8 ? hcp::Workload::Prefill
                              : hcp::Workload::Mtp;
    facts.allocation_epoch = hcp_alloc_epoch;
    facts.ctx = hcp_ctx_active ? hcp_ctx_active : facts.ctx_capacity;
    facts.descriptor_fits = desc_plan_.fits;
    facts.descriptor_slots = desc_plan_.total_slots;
    facts.descriptor_stride = desc_plan_.stride_bytes;
    facts.route_admissible = hcp_active() && (M != 4 || dual_moe);
    // S4/S5: the multidimensional key of this pass decides whether the binding
    // still holds. A reuse means the validity and the perf key are unchanged, so
    // there is nothing to re-validate; a rebuild or a re-rank re-runs the same
    // validation, which is where a placement, a context bucket or a catalog
    // change turns into a different variant instead of a stale one.
    const auto md = hcp_md_note(int(M));
    if (md == hcp::multidim::Change::Reuse &&
        hcp_exec_epoch[k] == hcp_alloc_epoch)
      return; // already bound (or already refused) for this epoch
    const auto &selection = hcp_exec[k];
    auto rebind = [&](size_t index) {
      if (index == hcp::exec::npos)
        return hcp::exec::npos;
      if (!hcp::exec::validate(selection.candidates[index], facts))
        return index;
      for (size_t i = 0; i < selection.candidates.size(); i++)
        if (selection.candidates[i].plane == selection.candidates[index].plane &&
            !hcp::exec::validate(selection.candidates[i], facts))
          return i;
      return hcp::exec::npos;
    };
    const size_t host = rebind(selection.host);
    const size_t route = rebind(selection.route);
    const bool moved = (host != hcp_exec_bound[k] || route != hcp_exec_route[k]) &&
                       hcp_exec_epoch[k] != 0;
    if (moved)
      ++hcp_exec_trace.switches;
    hcp_exec_bound[k] = host;
    hcp_exec_route[k] = route;
    hcp_exec_epoch[k] = hcp_alloc_epoch;
    ++hcp_exec_trace.passes;
    // S7/S8: what the pass actually resolved, for the run summary. A rejected
    // spelling is counted where it was refused, so the run can say the catalog
    // or the payload was the reason the dispatched plane was not taken.
    hcp_exec[k].layout_bytes = facts.layout_bytes;
    if (host != hcp::exec::npos) {
      const auto &bound = selection.candidates[host];
      hcp_exec[k].kernel_bound = bound.kernel_id;
    }
    // The bound variant is what the pass runs: its descriptor policy and, where
    // the shape has a measured kernel alternative, its kernel spelling.
    if (host != hcp::exec::npos) {
      const auto &plan = selection.candidates[host];
      if (!desc_resident_forced_)
        desc_resident_ = plan.descriptor == hcp::exec::DescriptorPolicy::Resident;
      bool kernel_selectable = false;
      for (const auto &candidate : selection.candidates)
        if (candidate.plane == plan.plane &&
            candidate.kernel == hcp::exec::KernelVariant::FoldOutput &&
            !candidate.rejection)
          kernel_selectable = true;
      if (kernel_selectable && !desc_fuse_forced_)
        desc_fuse_ = plan.kernel == hcp::exec::KernelVariant::FoldOutput ? 1 : 0;
    }
    if (route == hcp::exec::npos && hcp_prompt_done)
      hcp_exec_trace.note_fallback();
  }

  bool hcp_exec_route_ok(size_t M) const {
    const int k = hcp_shape_slot(M);
    return k >= 0 && hcp_exec_route[k] != hcp::exec::npos &&
           hcp_exec[k].candidates[hcp_exec_route[k]].valid();
  }

  // Run the specialization once, after placement, and report what it decided.
  // Every shape the decode loop can run is specialised and bound: a Plain row,
  // a four-row Verify block and a two-row one.
  void hcp_specialize() {
    for (int k = 0; k < hcp_shapes; k++) {
      const int rows = hcp_shape_rows(k);
      if (rows == 4 && !dual_moe)
        continue; // no split to dispatch without the 8060S copy
      const auto req = hcp_spec_request(rows);
      const auto sel = hcp::specialize::specialize_plan(req);
      hcp_sig[k] = sel.signature;
      hcp_sig_ok[k] = sel.ok;
      hcp_sig_margin[k] = sel.margin;
      if (const auto *chosen = sel.selected()) {
        hcp_sig_choice[k] = std::string(chosen->name);
        hcp_sig_feature[k] = std::string(chosen->feature);
      }
      hcp_exec_facts[k] = hcp_runtime_facts(rows);
      hcp_exec[k] = hcp::exec::select(req, hcp_exec_facts[k]);
      // S7/S8: how many variants the catalog and the payload refused. The
      // selection is built once, so these counts are a property of it.
      for (const auto &candidate : hcp_exec[k].candidates) {
        if (candidate.rejection == hcp::exec::Reject::Kernel)
          ++hcp_exec[k].kernel_rejects;
        if (candidate.rejection == hcp::exec::Reject::Layout)
          ++hcp_exec[k].layout_rejects;
      }
      hcp_exec[k].layout_bytes = hcp_exec_facts[k].layout_bytes;
      hcp_exec_bound[k] = hcp::exec::npos;
      hcp_exec_route[k] = hcp::exec::npos;
      hcp_exec_epoch[k] = 0;
      const auto *host = hcp_exec[k].bound(hcp::exec::Plane::Host);
      const auto *route = hcp_exec[k].bound(hcp::exec::Plane::DeviceRoute);
      // Dispatch is admitted only on a subplan that validated against this
      // placement, this device order, this descriptor pool and this KV
      // reservation. Anything else keeps the host path.
      hcp_plan_ok[k] = route != nullptr && route->valid();
      if (hcp_plan_ok[k])
        ++hcp_exec_trace.selected;
      if (!hcp_plan_ok[k]) {
        HcpTune &tune = hcp_tune[hcp_tune_slot(size_t(rows))];
        tune.decided = true;
        tune.reason = hcp::Reason::Unsafe;
      }
      std::cout << "hcp_plan rows=" << rows << " specialize="
                << (sel.ok ? "ok" : "no-match");
      if (!sel.ok)
        std::cout << " reason=" << hcp::specialize::describe(sel.failure);
      std::cout << " exec=";
      if (route)
        std::cout << route->name << "/"
                  << hcp::exec::descriptor_name(route->descriptor) << "/"
                  << hcp::exec::kernel_name(route->kernel);
      else
        std::cout << "none";
      std::cout << " host=";
      if (host)
        std::cout << host->name << "/"
                  << hcp::exec::descriptor_name(host->descriptor) << "/"
                  << hcp::exec::kernel_name(host->kernel);
      else
        std::cout << "none";
      if (!sel.ok || !route)
        std::cout << " fail=" << hcp::exec::reject_name(hcp_exec[k].failure);
      std::cout << " best=" << hcp_sig_choice[k] << "/" << hcp_sig_feature[k]
                << " margin=" << hcp_sig_margin[k];
      if (const auto *est = route ? route : host) {
        std::cout << " vram_GiB="
                  << double(est->est.vram[0]) / double(size_t(1) << 30) << "/"
                  << double(est->est.vram[1]) / double(size_t(1) << 30)
                  << " comm_MiB="
                  << double(est->est.comm_bytes) / (1024.0 * 1024.0);
        if (est->est.replica_bytes)
          std::cout << " replica_GiB="
                    << double(est->est.replica_bytes) /
                           double(size_t(1) << 30);
      }
      std::cout << " ctx_class=" << hcp_sig[k].ctx_class
                << " layers=" << hcp_sig[k].layers << std::endl;
    }
    // The plan the run actually uses is part of the descriptor identity: a
    // different plan can reorder the submits, so every slot is stale.
    desc_invalidate();
  }

  // The ordinal of a routed layer among the expert tables, which is the order
  // `hcp_cold` was filled in. -1 for a layer that has no experts.
  int hcp_routed_ordinal(int i) const {
    if (i < 1 || size_t(i) >= pattern.size() || pattern[size_t(i)] != 'E')
      return -1;
    // The expert tables are keyed by the layer name the checkpoint uses, so the
    // ordinal is whatever index the build assigned, not the position of the
    // layer in the trunk.
    auto it = hcp_index.find("layers." + std::to_string(i - 1) + ".");
    return it == hcp_index.end() ? -1 : it->second;
  }

  hcp::ExecutionPlan hcp_plan_of_rows(int rows) const {
    hcp::ExecutionPlan plan;
    plan.model = hcp::Model::Exl3Int8;
    plan.rows = rows;
    plan.recovery = hcp::Recovery::RestoreHost;
    std::vector<size_t> last;
    for (int i = 0; i < int(pattern.size()); i++) {
      const char kind = pattern[size_t(i)];
      const hcp::Layer layer = kind == 'E'   ? hcp::Layer::Moe
                               : kind == 'M' ? hcp::Layer::Gdp
                               : kind == '*' ? hcp::Layer::Qsa
                                             : hcp::Layer::Dense;
      plan.steps.push_back({layer, hcp::Device::R9700, 0, last});
      last.assign(1, plan.steps.size() - 1);
      // A routed layer runs a second half on the 8060S when the placement put
      // its cold experts there (decode) or when the four-row block mirrors the
      // hot set (M=4 with the full copy). A layer whose experts are all
      // resident has no peer half, so the plan does not invent a wait edge for
      // work that will not be submitted.
      const int ordinal = hcp_routed_ordinal(i);
      const bool peer =
          kind == 'E' &&
          (rows == 4 ? dual_moe
                     : ordinal >= 0 && hcp_cold[size_t(ordinal)] != 0);
      if (!peer)
        continue;
      plan.steps.push_back({hcp::Layer::Moe, hcp::Device::Igpu, 1, last});
      last.assign(1, plan.steps.size() - 1);
    }
    plan.steps.push_back({hcp::Layer::Head, hcp::Device::R9700, 0, last});
    return plan;
  }

  static const char *hcp_workload_name(hcp::Workload w, size_t rows = 0) {
    switch (w) {
    case hcp::Workload::Plain: return "plain";
    // Two shapes draft, and the depth policy settles on one draft or three, so
    // the block width is part of the name: they have separate profiles.
    case hcp::Workload::Mtp: return rows == 2 ? "mtp2" : "mtp4";
    case hcp::Workload::Prefill: return "prefill";
    case hcp::Workload::Unsupported: break;
    }
    return "unsupported";
  }
  static const char *hcp_reason_name(hcp::Reason r) {
    switch (r) {
    case hcp::Reason::Manual: return "manual";
    case hcp::Reason::Unsafe: return "unsafe";
    case hcp::Reason::Missing: return "missing";
    case hcp::Reason::Invalid: return "invalid";
    case hcp::Reason::TailRegression: return "tail";
    case hcp::Reason::Noise: return "noise";
    case hcp::Reason::BelowThreshold: return "below";
    case hcp::Reason::Selected: return "selected";
    }
    return "invalid";
  }

  // The plan is built once, after placement, because whether the 8060S half is
  // part of a layer depends on the residency that was actually chosen.
  void hcp_plan_build() {
    // One profile per shape the decode loop can run. A two-row block is a
    // Verify block with one draft and the depth policy settles on it for
    // English, so it gets its own profile instead of borrowing the four-row
    // one, which the same policy reaches only in the probe.
    hcp_tune[0].workload = hcp::Workload::Plain;
    hcp_tune[0].rows = 1;
    hcp_tune[1].workload = hcp::Workload::Mtp;
    hcp_tune[1].rows = 4;
    hcp_tune[2].workload = hcp::Workload::Prefill;
    hcp_tune[2].rows = 8;
    hcp_tune[3].workload = hcp::Workload::Mtp;
    hcp_tune[3].rows = 2;
    // No dispatched plan exists for a Prefill batch, so that workload is off
    // from the start instead of "still calibrating" forever.
    hcp_tune[2].decided = true;
    hcp_tune[2].reason = hcp::Reason::Unsafe;
    for (int k = 0; k < hcp_shapes; k++) {
      const int rows = hcp_shape_rows(k);
      HcpTune &tune = hcp_tune[hcp_tune_slot(size_t(rows))];
      hcp_plan[k] = hcp_plan_of_rows(rows);
      hcp_plan_ok[k] = hcp_plan[k].valid();
      if (rows == 4 && !dual_moe) {
        // A four-row block without the 8060S copy has no split to run, so its
        // slot is decided off rather than left calibrating. The plan still
        // exists: the Verify commit rule describes the block it would submit.
        hcp_plan_ok[k] = false;
        tune.decided = true;
        tune.reason = hcp::Reason::Unsafe;
      } else if (!hcp_plan_ok[k]) {
        tune.decided = true;
        tune.reason = hcp::Reason::Unsafe;
      }
    }
  }

  int hcp_tune_slot(size_t M) const {
    return M == 1 ? 0 : M == hcp_rows_max ? 1 : M == 2 ? 3 : -1;
  }

  // Arm the policy for the forward pass that is about to run. Only a pass the
  // host timed can dispatch while undecided; a nested pass (the M=1 draft layer
  // inside an M=4 verify round) follows the settled decision or stays on the
  // host path.
  void hcp_tune_start(size_t M) {
    hcp_tune_in_flight = -1;
    if (hcp_mode != hcp::Mode::Auto || !hcp_prompt_done || !hcp_active())
      return;
    const int k = hcp_tune_slot(M);
    const int shape = hcp_shape_slot(M);
    if (k < 0 || shape < 0 || !hcp_plan_ok[shape])
      return;
    HcpTune &t = hcp_tune[k];
    if (!t.decided)
      t.candidate = t.step == 1 || t.step == 2;
    hcp_tune_in_flight = k;
  }

  bool hcp_allow(size_t M) {
    if (!hcp_active())
      return false;
    if (hcp_mode != hcp::Mode::Auto)
      return true;
    const int k = hcp_tune_slot(M);
    const int shape = hcp_shape_slot(M);
    if (k < 0 || shape < 0 || !hcp_plan_ok[shape] || !hcp_exec_route_ok(M))
      return false;
    const HcpTune &t = hcp_tune[k];
    if (t.decided)
      return t.selected == hcp::Mode::Dispatch;
    return hcp_tune_in_flight == k && t.candidate;
  }

  void hcp_tune_note(size_t M, double seconds) {
    const int k = hcp_tune_slot(M);
    if (hcp_mode != hcp::Mode::Auto || k < 0 || hcp_tune_in_flight != k)
      return;
    hcp_tune_in_flight = -1;
    HcpTune &t = hcp_tune[k];
    if (t.decided)
      return;
    if (!hcp_active()) {
      t.decided = true;
      t.selected = hcp::Mode::Off;
      t.reason = hcp::Reason::Unsafe;
      std::cout << "hcp_tune workload=" << hcp_workload_name(t.workload, t.rows)
                << " rows=" << t.rows << " decision=off reason=unsafe"
                << std::endl;
      return;
    }
    switch (t.step) {
    case 0: t.a1 = seconds; break;
    case 1: t.b1 = seconds; break;
    case 2: t.b2 = seconds; break;
    default: t.a2 = seconds; break;
    }
    if (t.step != 3) {
      ++t.step;
      return;
    }
    t.blocks[t.have++] = {t.a1, t.b1, t.b2, t.a2};
    t.step = 0;
    if (t.have < t.blocks.size())
      return;
    // A profile is only evidence for this build and this placement: the plan
    // had to validate, the plane had to be admitted, and the run must not have
    // faulted while the blocks were taken.
    const int shape = hcp_shape_slot(size_t(t.rows));
    const bool verified = shape >= 0 && hcp_plan_ok[shape] && hcp_active() &&
                          hcp_sup->faults() == 0;
    hcp::Profile profile{t.rows, verified, std::span(t.blocks), t.selected};
    const auto sel =
        hcp::select_mode(hcp::Mode::Auto, t.rows, hcp_sup->active(), profile);
    t.decided = true;
    t.selected = sel.mode;
    t.reason = sel.reason;
    t.median = sel.median_speedup;
    t.p = sel.p_value;
    std::cout << "hcp_tune workload=" << hcp_workload_name(t.workload, t.rows)
              << " rows=" << t.rows << " blocks=" << t.have
              << " speedup=" << t.median << " p=" << t.p
              << " decision="
              << (t.selected == hcp::Mode::Dispatch ? "dispatch" : "off")
              << " reason=" << hcp_reason_name(t.reason) << std::endl;
  }

  float *stage[2]{}, *pre[2]{}, *eout[2]{};
  float *out = nullptr, *act = nullptr, *mqa = nullptr, *gdp_out = nullptr;
  float *state = nullptr, *cache = nullptr;
  float *upload = nullptr, *download = nullptr, *upin[2]{}, *hout[2]{};
  Token *tokens = nullptr;
  int32_t *ids_dev = nullptr;
  // Device-resident residual stream (three weighted streams per row) and the
  // per-sublayer scratch that replaces the host round trips.
  float *wide = nullptr, *dx = nullptr, *dshort = nullptr, *dproj = nullptr,
        *dcomb = nullptr, *dmoe = nullptr, *dhid = nullptr, *dtmp = nullptr;
  // Cache-only replay reads dhid without writing it. A full draft overwrites
  // dhid, so only the committed row needs a separate slot between rounds.
  float *dcarry = nullptr;
  int32_t *idpin = nullptr, *idpin_dev = nullptr;
  bool bounded_head = true;
  // Token ids are staged through a rotating pinned ring. An async copy reads
  // the pinned source, so a slot must not be rewritten until the copy has
  // landed: writing idpin[0] again on the next round is exactly that mistake,
  // and it is invisible until the timing shifts. A slot run is one pass wide,
  // so the ring holds two chunks: a block of `chunk` rows always fits, and the
  // drain on wrap keeps a run from being reused while its copy is in flight.
  static constexpr int id_ring = prefill_layout::id_slots(chunk);
  int32_t *id_stage = nullptr;
  int id_at = 0;
  void put_ids(int32_t *dst, const int *ids, int n) {
    require(n > 0 && n <= id_ring);
    if (id_at + n > id_ring) {
      HIP(hipStreamSynchronize(0));
      id_at = 0;
    }
    std::memcpy(id_stage + id_at, ids, size_t(n) * sizeof(int32_t));
    HIP(hipMemcpyAsync(dst, id_stage + id_at, size_t(n) * sizeof(int32_t),
                       hipMemcpyHostToDevice, 0));
    id_at += n;
  }
  // argmax staging: 64 partial (value, index) pairs per row.
  float *hval = nullptr;
  int *hidx = nullptr, *hbest = nullptr;
  // Per-layer reader/writer logits and the two gains, packed so a layer reads
  // them with one base pointer; plus the readout logit and final gain.
  float *dmeta = nullptr, *dread = nullptr, *dnorm = nullptr;
  // 12 raw logits, six writer coefficients, then the main and
  // shortcut reader coefficients. Gains stay 16-byte aligned.
  static constexpr int meta_logits = 24;
  int meta_layer = 0;
  // Device copy of the small BF16 vectors, materialised on first use.
  std::map<std::string, const float *> vdev_cache;
  // Token IDs of the last Verify batch, read back with its head argmax.
  const bool pinned_draft = [] {
    const char *flag = std::getenv("UKA_NATIVE_PINNED_DRAFT");
    return flag && !std::strcmp(flag, "1");
  }();
  DraftReadback draft_readback;

  // Convolution history banks, one 3*width window per GDP layer. Bank k holds
  // the history after k rows of the current speculation round; the live bank
  // advances by the committed length instead of copying 6 MiB per round.
  float *conv_banks = nullptr, *gdp_meta = nullptr;
  int conv_live = 0;
  int position = 0, live_slot = 0, limit = dsa::top, eos = -1;
  bool long_ctx = false;
  DsaLong long_buf{};
  int hot = 0, hot_total = 0;
  float *eout1c = nullptr;
  // The (row, expert) visit order of a chunked layer, kept across calls so a
  // step never allocates.
  std::vector<std::pair<int, int>> moe_order;
  // The same list folded by expert: one run of rows per expert, then split into
  // jobs of the widest supported width that fills each run. `moe_gjobs[d]` is
  // {expert id, first compact row, rows}; `moe_gidx` and `moe_gpos` map a
  // compact row back to its latent row and its (row, expert) slot.
  std::array<std::vector<std::array<int, 3>>, 2> moe_gjobs;
  std::array<std::vector<int>, 2> moe_gidx, moe_gpos;
  // Gathered latent rows and the compact expert output, one run per expert.
  float *gmoe_x[2] = {}, *gmoe_e[2] = {};
  int *gmoe_idx[2] = {}, *gmoe_pos[2] = {};
  int *gmoe_idx_pin[2] = {}, *gmoe_pos_pin[2] = {};
  // Submit one pass of a grouped routed layer. A run is one job and a submit
  // carries a single M, so the runs of a width go out together; the diagnostic
  // spellings keep the one-row shape (`per_row`), which is the batch the
  // grouped path replaces. Either way a submit carries at most `jobs_cap` jobs,
  // and every row of a run is reduced in the order a single row reduces it.
  void grouped_submit(int d, int pass, int rate, uint32_t key,
                      descriptor::Class kind, bool per_row,
                      const std::vector<std::array<Exl3Mat, 2>> &moe,
                      bool activate = false) {
    auto &gjobs = moe_gjobs[size_t(d)];
    float *xs = pass ? pre[d] : gmoe_x[d];
    float *ys = pass ? gmoe_e[d] : pre[d];
    const size_t sx = size_t(pass ? F : L), sy = size_t(pass ? L : F);
    int n = 0, w = 1;
    auto flush = [&] {
      if (n)
        submit_exl3(d, per_row ? 1 : w, rate, key, kind, activate);
      n = 0;
    };
    for (int b : {32, 16, 8, 4, 2, 1}) {
      w = b;
      const int cap = int(prefill_layout::submit_limit(chunk, per_row ? 1 : w));
      for (auto &job : gjobs) {
        if (job[2] != b)
          continue;
        auto &e = moe.at(size_t(job[0]))[pass];
        for (int r = 0; r < (per_row ? job[2] : 1); r++) {
          push_exl3(e, xs + size_t(job[1] + r) * sx,
                    ys + size_t(job[1] + r) * sy);
          if (++n == cap)
            flush();
        }
      }
      // One batch per width, because a submit carries a single M.
      flush();
    }
  }

  // Submit both directions together. Each run has one descriptor per
  // direction and both use the same raw workspace on the same stream.
  // Gather and Down may share storage since each job touches only its
  // own compact rows, and the up projection consumes them first.
  int grouped_pairs(int d, uint32_t key, const float *src, bool peer, bool overlap,
                     const std::vector<std::array<Exl3Mat, 2>> &moe) {
    int packed = 0, prefix = 0;
    constexpr int raw_stride = exl3_splits(F) * F;
    static_assert(raw_stride >= exl3_splits(L) * L);
    require(jobs.empty());
    std::array<const std::array<int, 3> *, jobs_cap / 2> runs;
    // Split exchange needs enough workgroups to cover the device.
    // Small runs and explicit slicing retain the original partials.
    static const bool automatic = !std::getenv("UKA_NANO_EXPERT_SLICE");
    auto launch = [&]<int M>(int n) {
      const bool exchange = automatic && M >= 16 && n >= (d ? 6 : 16);
      if (!exchange)
        ensure(batch_raw[d], size_t(n) * M * raw_stride * sizeof(float));
      for (int pass = 0; pass < 2; ++pass) {
        for (int b = 0; b < n; ++b) {
          const auto &[id, base, width] = *runs[b];
          const auto &mat = moe.at(size_t(id))[pass];
          require(width == M && mat.rate == (pass ? 7 : 6) &&
                  mat.rows == (pass ? L : F) && mat.cols == (pass ? F : L));
          float *xh = pass ? pre[d] + base * F : gmoe_x[d] + base * L;
          float *y = pass ? gmoe_e[d] + base * L : pre[d] + base * F;
          if (overlap && pass) {
            // Gather and bridge stay in expert order. Compact the final
            // peer results and their inverse map in submission order.
            std::copy_n(moe_gpos[d].data() + base, M, gmoe_pos_pin[d] + packed);
            y = gmoe_e[d] + packed * L;
            packed += M;
          }
          push_exl3(mat, xh, y);
          auto &j = jobs.back();
          j.xh = xh;
          j.splits = splits_of(j.rows);
          j.per = (j.cols / 16 + j.splits - 1) / j.splits;
          if (!exchange)
            j.raw = static_cast<float *>(batch_raw[d].p) +
                    size_t(b) * M * raw_stride;
        }
      }
      const auto *p = desc_device<Exl3Job>(
          d, desc_exl3[d], jobs, jobs_dev[d], jobs_pin[d], key,
          descriptor::Class::Dynamic);
      // Large 8060S dispatches still have long latency outliers
      // under concurrent mixer work. Slice the cooperative pass
      // without uploading the descriptors again.
      const int cap = exchange ? (d ? 8 : 0) : expert_slice(d, M, 6, true);
      const int step = cap ? cap : n;
      for (int off = 0; off < n; off += step) {
        const int count = std::min(step, n - off);
        const int *slots = peer ? nullptr : gmoe_pos[d];
        if (exchange) {
          if constexpr (M >= 16)
            grouped_split_pair<M>(p + off, p + n + off, count, src, gmoe_idx[d],
                                  pre[d], eout[d], slots, stream_of(d));
        } else {
          grouped_pair<M>(p + off, p + n + off, count, src, gmoe_idx[d], pre[d],
                          eout[d], slots, stream_of(d));
        }
        HIP(hipGetLastError());
      }
      if (kernel_bytes_enabled())
        std::fprintf(stderr,
                     "[native-bytes] dev=%d kind=exl3 jobs=%d path=3 bytes=%zu\n",
                     d, int(jobs.size()), pending_exl3_bytes);
      jobs.clear();
      pending_exl3_bytes = 0;
    };
    auto submit = [&]<int M> {
      // Without global partials only the paired descriptor count
      // bounds the batch. A short tail still fits the raw workspace.
      static_assert(15 * 32 <= prefill_layout::jobs_cap);
      const int cap = automatic && M >= 16
                          ? int(runs.size())
                          : int(std::min(runs.size(),
                                         prefill_layout::submit_limit(chunk, M)));
      int n = 0;
      for (auto &job : moe_gjobs[size_t(d)]) {
        if (job[2] != M)
          continue;
        runs[n++] = &job;
        if (n == cap) {
          launch.template operator()<M>(n);
          n = 0;
        }
      }
      if (n)
        launch.template operator()<M>(n);
    };
    submit.template operator()<32>();
    if (overlap && packed && size_t(packed) < moe_gpos[d].size()) {
      prefix = packed;
      HIP(hipEventRecord(runs_ready, streams[1]));
      HIP(hipStreamWaitEvent(expert_return, runs_ready, 0));
      HIP(hipMemcpyPeerAsync(eout1c, gpu[0].id, gmoe_e[1], gpu[1].id,
                             size_t(prefix) * L * sizeof(float), expert_return));
      HIP(hipEventRecord(runs_copied, expert_return));
    }
    submit.template operator()<16>();
    submit.template operator()<8>();
    submit.template operator()<4>();
    submit.template operator()<2>();
    submit.template operator()<1>();
    require(!overlap || size_t(packed) == moe_gpos[d].size());
    return prefix;
  }

  int8_t *moe_devs = nullptr, *moe_devs_pin = nullptr;
  float *moe_w = nullptr, *moe_w_pin = nullptr;
  hipEvent_t moe_ev{}, runs_ready{}, runs_copied{};
  hipStream_t expert_return{};
  double load_seconds = 0;
  // Speculative rows are candidates until Verify commits a prefix, so their
  // GDP convolution history and recurrent banks are staged separately.
  bool speculative = false;
  int state_banks = 1;
  int accepted = 0, proposed = 0, rounds = 0, plain = 0;
  std::array<int, 3> accepted_by_depth{};
  // ---- MTP depth ---------------------------------------------------------
  // A round proposes `depth` drafts and verifies `depth + 1` rows in one block.
  // The tokens it commits are the same for every depth, so the depth is only a
  // cost choice: a fixed depth is the configured shape, and --mtp-auto replaces
  // it with the measured choice of mtp_depth.hpp (0 is a Plain step).
  int depth_max = 3;
  int depth = 3;
  bool auto_depth = false;
  mtp_depth::DepthPolicy depth_policy;
  // The wall clock of the last round, which is the cost the depth policy
  // divides the rows of a round by.
  double round_ns = 0;
  int verify_rows() const { return depth + 1; }
  // Arm the policy for a request. The budget decides whether the probes fit:
  // a short answer keeps the fixed depth instead of spending itself on
  // calibration. A `decided` depth comes from a previous launch (mtp_depth_cache
  // .hpp) and skips the probes entirely.
  void arm_depth(int remaining, int decided = -1) {
    depth = depth_max;
    depth_policy = mtp_depth::DepthPolicy(depth_max, remaining);
    if (decided >= 0)
      depth_policy.adopt(decided);
  }
  // The depth the next round should run at, 0 for a Plain step. A fixed depth
  // answers with itself, so --mtp is exactly the shape it was.
  int next_depth(int remaining) {
    const int d = auto_depth ? depth_policy.next(remaining) : depth;
    // A round commits at most d + 1 rows, so a round the remaining budget
    // cannot cover is a Plain step: it must not run past the count. The policy
    // holds this rule while it probes and the fixed path holds it always; after
    // the decision it is the model that has to, so the tail of an answer is the
    // same Plain tail the fixed path has.
    if (d < 1 || remaining < d + 1)
      return 0;
    depth = d;
    return d;
  }
  // The depth the request settled on, for the run summary.
  int chosen_depth() const {
    return auto_depth && depth_policy.decided() ? depth_policy.depth() : depth;
  }
  std::string depth_status() const { return depth_policy.status(); }
  // A Plain step in the decode loop. It is timed here because it is the unit
  // the depth policy divides every round by.
  void plain_step(std::vector<int> &out, int budget, bool fixed_run) {
    // S10: one token is the proposal of a Plain step, and the committed prefix
    // is that token. The transaction is opened before the pass so the position
    // it records is the one the pass reads.
    const auto ticket = hcp_tx_open(1, budget);
    const auto t0 = std::chrono::steady_clock::now();
    out.push_back(forward<1>({out.back()})[0]);
    const double ns = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (ticket) {
      hcp_tx_close(*ticket, 1, budget, !fixed_run && out.back() == eos);
      ++hcp_tx_plain;
    }
    if (auto_depth)
      depth_policy.note(0, ns * 1e9, 1);
    ++plain;
  }
  // What the control plane ended up doing, for the run summary.
  std::string hcp_status() const {
    if (!hcp_sup)
      return "off" + hcp_foundation_status();
    std::string s = hcp_sup->status();
    if (hcp_mode == hcp::Mode::Auto) {
      // Name every workload the selection covers, including the one that is
      // off because no dispatched plan exists for it.
      s += " [";
      bool first = true;
      for (const auto &t : hcp_tune) {
        if (t.rows == 4 && !dual_moe)
          continue; // M=4 is not admissible without the 8060S copy
        if (t.workload == hcp::Workload::Unsupported)
          continue;
        if (!first)
          s += " ";
        first = false;
        s += hcp_workload_name(t.workload, t.rows);
        s += "=";
        if (!t.decided)
          s += "calibrating";
        else if (t.selected == hcp::Mode::Dispatch)
          s += "dispatch";
        else
          s += std::string("off(") + hcp_reason_name(t.reason) + ")";
      }
      s += "]";
    }
    // An admitted plane that never published a plan is a silent fallback: the
    // run has to say so instead of claiming dispatch. Only after a prompt, so
    // the startup line does not report the state before any work has run.
    if (hcp_prompt_done && hcp_sup->active() && hcp_sup->layers() == 0)
      s += " (no layer dispatched)";
    // R4: what actually crossed the link, so a payload reduction shows up in
    // the run summary instead of only in the timing.
    if (hcp_comm_proj_copies || hcp_comm_eout_copies) {
      char buf[192];
      std::snprintf(buf, sizeof(buf),
                    " comm proj=%.2fMiB/%llu eout=%.2fMiB/%llu "
                    "mbox=%llu fault=%llu",
                    double(hcp_comm_proj_bytes) / (1024.0 * 1024.0),
                    (unsigned long long)hcp_comm_proj_copies,
                    double(hcp_comm_eout_bytes) / (1024.0 * 1024.0),
                    (unsigned long long)hcp_comm_eout_copies,
                    (unsigned long long)hcp_comm_mbox_copies,
                    (unsigned long long)hcp_comm_fault_copies);
      s += buf;
    }
    // U4: the control loop's state and the time it held nothing. U1: what the
    // cost model decided about the placement this run actually uses.
    if (hcp_active()) {
      char buf[192];
      const auto &c = hcp_gov.counters();
      std::snprintf(buf, sizeof(buf), " gov=%s occ=%u susp=%llu q_ms=%.1f",
                    std::string(hcp::control::describe(hcp_gov.state())).c_str(),
                    hcp_gov.occupancy(), (unsigned long long)c.suspends,
                    double(c.quiesced_ns) / 1e6);
      s += buf;
    }
    if (hcp_sig_ok[0]) {
      char buf[192];
      std::snprintf(buf, sizeof(buf), " plan=%s/%s margin=%.3f",
                    hcp_sig_choice[0].c_str(), hcp_sig_feature[0].c_str(),
                    hcp_sig_margin[0]);
      s += buf;
    }
    // U1/S2: what the executable subplans actually did, so a run reports the
    // path it took rather than the path the planner intended.
    if (hcp_exec_trace.selected)
      s += " " + hcp_exec_trace.summary();
    return s + hcp_foundation_status();
  }

  // v3.3 S3-S10: the foundation contracts, each on the pass that ran. The
  // counts are decisions, not passes: a reuse is a pass the binding survived.
  std::string hcp_foundation_status() const {
    if (hcp_prompt_done) {
      char buf[320];
      std::snprintf(
          buf, sizeof(buf),
          " s3=%s exposed_us=%.1f/%.1f chain=%llu/%llu"
          " s4=%s md=%llu/%llu/%llu"
          " s7=%llx/%llx"
          " s8=%s xfer=%.1fKiB"
          " s9=%llu/%llu"
          " s10=%llu/%llu",
          hcp_s3_mode == hcp::ExecutionMode::Hybrid ? "hybrid" : "host",
          hcp_s3_rounds ? hcp_s3_exposed_ns / double(hcp_s3_rounds) / 1e3 : 0.0,
          hcp_s3_exposed_max_ns / 1e3, (unsigned long long)hcp_s3_chain_ok,
          (unsigned long long)(hcp_s3_chain_ok + hcp_s3_chain_fault),
          hcp_md_rebuilds + hcp_md_reranks + hcp_md_reuses
              ? hcp_md_name(hcp_md_change[0])
              : "none",
          (unsigned long long)hcp_md_rebuilds,
          (unsigned long long)hcp_md_reranks, (unsigned long long)hcp_md_reuses,
          (unsigned long long)hcp_kid_unfused[0],
          (unsigned long long)hcp_kid_fold[0],
          hcp_lay_ok[0] ? "ok" : "refused",
          double(hcp_lay_bytes[0]) / 1024.0,
          (unsigned long long)hcp_pool_leases,
          (unsigned long long)hcp_pool_reuses,
          (unsigned long long)hcp_tx_commits,
          (unsigned long long)hcp_tx_plain);
      return buf;
    }
    return {};
  }

  void note_round(int committed_rows, double ns) {
    round_ns = ns;
    if (auto_depth)
      depth_policy.note(depth, ns * 1e9, committed_rows);
  }

  Exl3Model(Exl3Checkpoint &checkpoint, bool enable_mtp, int capacity,
            const std::map<std::string, std::array<uint64_t, E>> *profile =
                nullptr,
            hcp::Mode hcp = hcp::Mode::Off)
      : ck(checkpoint), cfg(checkpoint.cfg), pattern(checkpoint.cfg.pattern),
        mtp(enable_mtp), limit(capacity), long_ctx(capacity > dsa::top) {
    hcp_mode = hcp;
    // The execution policy this binary was built and measured with, before any
    // descriptor or kernel is used. A bound subplan may replace the default at
    // the first pass; an explicit env choice is never overridden.
    if (const char *e = std::getenv("UKA_EXL3_RESIDENT_DESC")) {
      desc_resident_ = std::string(e) != "0";
      desc_resident_forced_ = true;
    }
    desc_fuse_ = env_fuse_mode(desc_fuse_forced_);
    if (const char *e = std::getenv("UKA_DUAL_MOE"))
      dual_moe = std::atoi(e) != 0;
    if (const char *e = std::getenv("UKA_DUAL_STRIDE"))
      dual_stride = std::clamp(std::atoi(e), 1, 16);
    build_desc_plan();
    auto start = std::chrono::steady_clock::now();
    require(pattern.size() == 72);
    require(limit > 0 && limit <= int(cfg.context) && limit <= 1048576);
    int count = 0;
    HIP(hipGetDeviceCount(&count));
    for (int i = 0; i < count; i++) {
      hipDeviceProp_t prop{};
      HIP(hipGetDeviceProperties(&prop, i));
      std::string arch = prop.gcnArchName;
      if (arch.starts_with("gfx1201"))
        gpu[0].id = i;
      if (arch.starts_with("gfx1151"))
        gpu[1].id = i;
    }
    for (int d = 0; d < 2; d++) {
      auto &g = gpu[d];
      require(g.id >= 0);
      g.select();
      if (!d)
        g.primary = g.id;
      HIP(hipStreamCreateWithFlags(&streams[d], hipStreamNonBlocking));
    }
    // Place the resident trunk and as many routed experts as fit on the
    // R9700; the rest of the experts stay in the 8060S UMA arena.
    hcp_stats = ck.stats();
    Exl3Stats stats = hcp_stats;
    long_buf.cfg = dsa::execution_config(limit);
    // Freeze placement at the previous capacity, including the legacy
    // reinvest option. Additional savings belong exclusively to prefill.
    constexpr int placement_rows = std::min(chunk, 256);
    Exl3Sizes sizes = exl3_sizes(stats, 3 * GiB / 2 + DsaLong::workspace_extra(
        limit, mtp, placement_rows, long_buf.cfg));
    namespace pl = prefill_layout;
    const pl::Layout layout{chunk, dsa::env_flag("UKA_NANO_SHARE_SCRATCH")};
    if (layout.share && dsa::env_flag("UKA_NANO_REINVEST"))
      sizes.workspace -= size_t(placement_rows) * (H * V + 2 * D) * sizeof(float);
    if (layout.share)
      std::cout << "scratch_saved_bytes=" << layout.saved()
                << " scratch_saved_MiB=" << double(layout.saved()) / (1 << 20)
                << std::endl;
    // The workspace estimate excludes HIP runtime allocations and arena
    // fragmentation. Leave four 128 MiB chunks outside expert placement.
    constexpr size_t placement_guard = GiB / 2;
    Exl3Plan plan = plan_exl3(sizes, 31 * GiB - placement_guard);
    std::vector<std::string> groups;
    for (int i = 1; i < 72; i++)
      if (pattern[i] == 'E')
        groups.push_back("layers." + std::to_string(i - 1) + ".");
    require(groups.size() + 1 == plan.hot.size());
    // Without MTP the draft layer is not loaded, so hand its slots to the
    // trunk layers: the R9700 still carries the same number of experts, all
    // of them used by the trunk.
    int spare = mtp ? 0 : plan.hot.back();
    int spread = spare / int(groups.size()),
        extra = spare % int(groups.size());
    // A recorded profile reorders the resident experts by access frequency;
    // without one the planner's ID order is used.
    auto choose = [&](const std::string &layer, int slots) {
      std::array<int, E> order;
      for (int j = 0; j < E; j++)
        order[size_t(j)] = j;
      if (profile) {
        auto it = profile->find(layer);
        if (it != profile->end())
          std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return it->second[size_t(a)] > it->second[size_t(b)];
          });
      }
      std::array<bool, E> set{};
      for (int j = 0; j < slots; j++)
        set[size_t(order[size_t(j)])] = true;
      hot_set[layer] = set;
      hot_total += slots;
    };
    for (size_t i = 0; i < groups.size(); i++) {
      int slots = plan.hot[i] + spread + (int(i) < extra ? 1 : 0);
      choose(groups[i], slots);
      if (!i)
        hot = slots;
    }
    if (mtp)
      choose("mtp_layers.0.", plan.hot.back());
    require(hot_total == plan.hot_experts());
    // Activations, recurrent state and the KV cache.
    gpu[0].select();
    out = layout.allocate(gpu[0], pl::Out);
    act = (float *)gpu[0].alloc(cap_in * sizeof(float));
    // GDP and attention run in distinct layers. Draft starts only after
    // forward has exported the residual into dhid/dcarry.
    mqa = layout.allocate(gpu[0], pl::Mqa);
    gdp_out = layout.allocate(gpu[0], pl::Gdp);
    tokens = (Token *)gpu[0].alloc(chunk * sizeof(Token));
    ids_dev = (int32_t *)gpu[0].alloc(chunk * sizeof(int32_t));
    state = (float *)gpu[0].alloc(size_t(mtp ? banks : 1) * state_size *
                                  sizeof(float));
    state_banks = mtp ? banks : 1;
    conv_banks =
        (float *)gpu[0].alloc(size_t(state_banks) * history_size * sizeof(float));
    HIP(hipMemset(conv_banks, 0,
                  size_t(state_banks) * history_size * sizeof(float)));
    // The short path keeps eight DSA layers plus the MTP draft layer in one
    // float cache. Past 2048 the same block holds the FP8 Row8 cache, the
    // draft rows and the indexer scratch, so the allocator chunk is unchanged.
    if (long_ctx)
      long_buf.init(gpu[0], gpu[1], limit, mtp, chunk);
    else
      cache = (float *)gpu[0].alloc(9 * dsa::top * 512 * sizeof(float));
    wide = layout.allocate(gpu[0], pl::Wide);
    dx = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    dshort = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    dproj = (float *)gpu[0].alloc(chunk * (E + L) * sizeof(float));
    dcomb = (float *)gpu[0].alloc(chunk * L * sizeof(float));
    dmoe = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    dhid = (float *)gpu[0].alloc(hidden_rows * sizeof(float));
    dcarry = (float *)gpu[0].alloc(D * sizeof(float));
    dtmp = layout.allocate(gpu[0], pl::Draft);
    hval = (float *)gpu[0].alloc(size_t(chunk) * 64 * sizeof(float));
    hidx = (int *)gpu[0].alloc(size_t(chunk) * 64 * sizeof(int));
    hbest = (int *)gpu[0].alloc(size_t(chunk) * sizeof(int));
    stage[0] = (float *)gpu[0].alloc(cap_in * sizeof(float));
    pre[0] = layout.allocate(gpu[0], pl::Pre);
    eout[0] = layout.allocate(gpu[0], pl::Eout);
    gmoe_x[0] = layout.allocate(gpu[0], pl::Gather);
    gmoe_e[0] = layout.allocate(gpu[0], pl::Down);
    gmoe_idx[0] = (int *)gpu[0].alloc(chunk * A * sizeof(int));
    gmoe_pos[0] = (int *)gpu[0].alloc(chunk * A * sizeof(int));
    // The cold half of a chunk's expert output, peer-copied here so the
    // weighted sum runs on the R9700 instead of the host.
    eout1c = layout.allocate(gpu[0], pl::Peer);
    layout.bind({&mqa, &gdp_out, &gmoe_x[0], &gmoe_e[0], &wide, &dtmp,
                 &pre[0], &eout[0], &eout1c, &out});
    moe_devs = (int8_t *)gpu[0].alloc(chunk * A);
    moe_w = (float *)gpu[0].alloc(chunk * A * sizeof(float));
    gpu[1].select();
    // The peer-combine event is recorded on the 8060S queue and waited on by the
    // R9700, so it belongs to the 8060S's context: an event created on the other
    // device cannot be recorded on this stream.
    HIP(hipEventCreateWithFlags(&moe_ev, hipEventDisableTiming));
#ifdef UKA_NATIVE_PROCESS
    if (chunk == 512 && dual_moe && hcp != hcp::Mode::Off) {
      HIP(hipStreamCreateWithFlags(&expert_return, hipStreamNonBlocking));
      HIP(hipEventCreateWithFlags(&runs_ready, hipEventDisableTiming));
      HIP(hipEventCreateWithFlags(&runs_copied, hipEventDisableTiming));
    }
#endif
    stage[1] = (float *)gpu[1].alloc(chunk * L * sizeof(float));
    pre[1] = (float *)gpu[1].alloc(size_t(chunk) * A * F * sizeof(float));
    eout[1] = (float *)gpu[1].alloc(chunk * A * L * sizeof(float));
    gmoe_x[1] = (float *)gpu[1].alloc(chunk * A * L * sizeof(float));
    gmoe_e[1] = (float *)gpu[1].alloc(chunk * A * L * sizeof(float));
    gmoe_idx[1] = (int *)gpu[1].alloc(chunk * A * sizeof(int));
    gmoe_pos[1] = (int *)gpu[1].alloc(chunk * A * sizeof(int));
    gpu[0].select();
    HIP(hipHostMalloc(&upload, cap_in * sizeof(float)));
    HIP(hipHostMalloc(&download, cap_out * sizeof(float)));
    if (pinned_draft)
      HIP(hipHostMalloc(&draft_readback.pinned,
                        draft_readback.ids.size() * sizeof(int32_t)));
    HIP(hipHostMalloc(&idpin, chunk * sizeof(int32_t)));
    HIP(hipHostGetDevicePointer(reinterpret_cast<void **>(&idpin_dev), idpin, 0));
    HIP(hipHostMalloc(&id_stage, id_ring * sizeof(int32_t)));
    HIP(hipHostMalloc(&upin[0], cap_in * sizeof(float)));
    HIP(hipHostMalloc(&upin[1], chunk * L * sizeof(float)));
    for (int d = 0; d < 2; d++)
      HIP(hipHostMalloc(&hout[d], chunk * A * L * sizeof(float)));
    moe_order.reserve(size_t(chunk) * A);
    for (int d = 0; d < 2; d++) {
      moe_gjobs[d].reserve(size_t(chunk) * A);
      moe_gidx[d].reserve(size_t(chunk) * A);
      moe_gpos[d].reserve(size_t(chunk) * A);
    }
    for (int d = 0; d < 2; d++) {
      HIP(hipHostMalloc(&gmoe_idx_pin[d], chunk * A * sizeof(int)));
      HIP(hipHostMalloc(&gmoe_pos_pin[d], chunk * A * sizeof(int)));
    }
    HIP(hipHostMalloc(&moe_devs_pin, chunk * A));
    HIP(hipHostMalloc(&moe_w_pin, chunk * A * sizeof(float)));
    for (int d = 0; d < 2; d++)
      for (int r = 0; r < ring; r++) {
        HIP(hipHostMalloc(&jobs_pin[d][r], jobs_cap * sizeof(Exl3Job)));
        HIP(hipHostMalloc(&dense_pin[d][r], jobs_cap * sizeof(DenseJob)));
      }
#ifdef UKA_NATIVE_PROCESS
    // Warm only cold files. Keep all tensor validation, upload slots and GPU
    // work on the loading thread and join the reader before inference.
    std::jthread prefetch;
    if (dual_moe && !ck.metadata_only) {
      try {
        prefetch = std::jthread([this](std::stop_token stop) {
          for (const auto &path : ck.shard_paths) {
            if (stop.stop_requested())
              break;
            uka::prefetch_checkpoint_file(stop, path);
          }
        });
      } catch (const std::system_error &) {
        // Continue with the original synchronous reader.
      }
    }
#endif
    load();
#ifdef UKA_NATIVE_PROCESS
    if (prefetch.joinable()) {
      prefetch.request_stop();
      prefetch.join();
    }
#endif
    // The indexer norms are small BF16 vectors. Copy them into the long block
    // once, before the expert weights fill the card, instead of letting the
    // first forward pass ask the arena for a new chunk under pressure.
    if (long_ctx) {
      auto copy = [&](const std::string &name, float *dst, size_t n) {
        auto &v = vectors.at(name);
        require(v.size() == n);
        HIP(hipMemcpy(dst, v.data(), n * sizeof(float),
                      hipMemcpyHostToDevice));
      };
      int a = 0;
      for (int i = 0; i < 72; i++) {
        if (pattern[size_t(i)] != '*')
          continue;
        auto b = "layers." + std::to_string(i) + ".attention.indexer.";
        float *p = long_buf.norm + size_t(a) * DsaLong::norm_stride;
        copy(b + "q_input_norm.weight", p, D);
        copy(b + "q_input_norm.bias", p + D, D);
        copy(b + "k_norm.weight", p + 2 * D, 128);
        copy(b + "k_norm.bias", p + 2 * D + 128, 128);
        ++a;
      }
      require(a == 8);
      if (mtp) {
        auto b = std::string("mtp_layers.0.attention.indexer.");
        float *p = long_buf.norm + size_t(8) * DsaLong::norm_stride;
        copy(b + "q_input_norm.weight", p, D);
        copy(b + "q_input_norm.bias", p + D, D);
        copy(b + "k_norm.weight", p + 2 * D, 128);
        copy(b + "k_norm.bias", p + 2 * D + 128, 128);
      }
    }
    upload_gdp_meta();
    upload_layer_meta();
    preload_dense();
    hcp_init();
    init_head_replica();
    if (long_buf.shards.cut && !hcp_active()) {
      // HCP normally probes peer payload integrity in both directions.
      use(0);
      (void)hipDeviceEnablePeerAccess(gpu[1].id, 0);
      use(1);
      (void)hipDeviceEnablePeerAccess(gpu[0].id, 0);
      require(hcp_peer_copy(0, 1) && hcp_peer_copy(1, 0));
      use(0);
    }
    // S7-S9: the verified catalog, the topology/generation the multidimensional
    // key needs, and the scratch ledger. Built before the plan so the plan's
    // kernel spellings and payload layouts are resolved against them.
    hcp_foundation_init();
    hcp_gov_t0 = std::chrono::steady_clock::now();
    // The plan depends on the placement that was just built: which routed
    // layers kept a cold set on the 8060S decides whether they have a second
    // half to submit. It is therefore described after the load, and the Verify
    // path still has it even when the control plane is off.
    hcp_plan_build();
    if (hcp::wants_dispatch(hcp_mode) || hcp_mode == hcp::Mode::Probe)
      hcp_specialize();
    if (dsa::env_flag("UKA_NANO_BALANCE_VERIFY") && mtp && hcp_active() &&
        dual_moe && hcp_mbox_route && !kernel_bytes_enabled())
      preflight_verify();
    load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }
  ~Exl3Model() {
    if (balance_checked)
      std::cout << "hcp balanced_verify_layers=" << balanced_blocks << std::endl;
    use(0);
    HIP(hipHostFree(upload));
    HIP(hipHostFree(download));
    if (saved_recurrence) {
      if (device_snapshots)
        HIP(hipFree(saved_recurrence));
      else
        HIP(hipHostFree(saved_recurrence));
    }
    if (draft_readback.pinned)
      HIP(hipHostFree(draft_readback.pinned));
    HIP(hipHostFree(idpin));
    HIP(hipHostFree(id_stage));
    HIP(hipHostFree(upin[0]));
    HIP(hipHostFree(upin[1]));
    HIP(hipHostFree(hout[0]));
    HIP(hipHostFree(hout[1]));
    for (int d = 0; d < 2; d++) {
      HIP(hipHostFree(gmoe_idx_pin[d]));
      HIP(hipHostFree(gmoe_pos_pin[d]));
    }
    for (int d = 0; d < 2; d++)
      for (int r = 0; r < ring; r++) {
        HIP(hipHostFree(jobs_pin[d][r]));
        HIP(hipHostFree(dense_pin[d][r]));
      }
    hcp_release();
    // The per-device scratch is not part of an Arena, so nothing else frees it:
    // a session that loads and unloads the model would leak the batch buffers
    // and the GDP metadata every time.
    for (int d : {1, 0}) {
      gpu[d].select();
      for (DevBuf *b : {&jobs_dev[d], &batch_xh[d], &batch_raw[d],
                        &dense_dev[d], &desc_exl3[d].buf, &desc_dense[d].buf}) {
        if (!b->p)
          continue;
        HIP(hipFree(b->p));
        b->p = nullptr;
        b->bytes = 0;
      }
    }
    gpu[0].select();
    if (gdp_meta) {
      HIP(hipFree(gdp_meta));
      gdp_meta = nullptr;
    }
    for (int d : {1, 0}) {
      gpu[d].select();
      if (d == 1) {
        HIP(hipEventDestroy(moe_ev));
        if (expert_return) {
          HIP(hipEventDestroy(runs_ready));
          HIP(hipEventDestroy(runs_copied));
          HIP(hipStreamDestroy(expert_return));
        }
      }
      HIP(hipStreamDestroy(streams[d]));
    }
  }

  // Pack the GDP layer metadata (four convolution taps, A_log, dt_bias and the
  // output norm) into one device buffer, so the device tail of a layer reads
  // it with a single base pointer.
  void upload_gdp_meta() {
    std::vector<float> meta(size_t(32) * meta_stride, 0.f);
    int layer = 0;
    for (int i = 0; i < 72; i++) {
      if (pattern[size_t(i)] != 'M')
        continue;
      auto base = "layers." + std::to_string(i) + ".attention.";
      float *row = meta.data() + size_t(layer) * meta_stride;
      int at = 0;
      for (std::string c : {"q", "k", "v"}) {
        auto &w = vectors.at(base + c + "_conv1d.weight");
        std::copy(w.begin(), w.end(), row + at);
        at += int(w.size());
      }
      require(at == tap_count);
      auto put = [&](const std::string &name, int n) {
        auto &w = vectors.at(base + name);
        require(int(w.size()) == n);
        std::copy(w.begin(), w.end(), row + at);
        at += n;
      };
      put("decay.A_log", H);
      put("decay.dt_bias", H);
      put("o_norm.weight", H * V);
      require(at == meta_stride);
      layer++;
    }
    require(layer == 32);
    HIP(hipMalloc(&gdp_meta, meta.size() * sizeof(float)));
    HIP(hipMemcpy(gdp_meta, meta.data(), meta.size() * sizeof(float),
                  hipMemcpyHostToDevice));
  }

  // Pack the wide-residual read/write logits and the two norms of every layer
  // into one device buffer, so a layer's tail needs one base pointer instead
  // of six host lookups.
  void upload_layer_meta() {
    meta_layer = meta_logits + 2 * D;
    std::vector<float> meta(size_t(72) * meta_layer, 0.f);
    auto put3 = [](float *row, int at, const Vec &v) {
      require(v.size() == 3);
      std::copy(v.begin(), v.end(), row + at);
    };
    auto putn = [](float *row, int at, const Vec &v, int n) {
      require(int(v.size()) == n);
      std::copy(v.begin(), v.end(), row + at);
    };
    for (int i = 0; i < 72; i++) {
      char kind = pattern[size_t(i)];
      bool mixer = kind == 'M' || kind == '*';
      auto base = "layers." + std::to_string(i - (kind == 'E')) + ".";
      auto part = base + (mixer ? "attention" : "ffn");
      auto conn = part + "_connection.";
      bool carry = mixer && pattern[size_t(i) + 1] == 'E';
      float *row = meta.data() + size_t(i) * meta_layer;
      put3(row, 0, vectors.at(conn + "reader.read_logit"));
      put3(row, 3, vectors.at(conn + "writer.write_logit"));
      put3(row, 6, vectors.at(conn + "writer.discount.retention_logit"));
      if (carry)
        put3(row, 9, vectors.at(base + "shortcut_moe_reader.read_logit"));
      putn(row, meta_logits, vectors.at(part + "_norm.weight"), D);
      if (carry)
        putn(row, meta_logits + D,
             vectors.at(base + "shortcut_moe_pre_norm.weight"), D);
    }
    dmeta = (float *)gpu[0].alloc(meta.size() * sizeof(float));
    HIP(hipMemcpy(dmeta, meta.data(), meta.size() * sizeof(float),
                  hipMemcpyHostToDevice));
    prepare_wide_coefficients<<<72, 3>>>(dmeta, meta_layer);
    HIP(hipGetLastError());
    auto put = [this](const Vec &v, float *&dst) {
      dst = (float *)gpu[0].alloc(v.size() * sizeof(float));
      HIP(hipMemcpy(dst, v.data(), v.size() * sizeof(float),
                    hipMemcpyHostToDevice));
    };
    put(vectors.at("wide_residual_readout.read_logit"), dread);
    const auto &gain = vectors.at("norm.weight");
    require(gain.size() == D);
    put(gain, dnorm);
    // RMS-normalized components are bounded by sqrt(D). Even with maximal
    // finite half scales, 3072 products of 128 * 65504 * 64 * 1e20 fit FP32.
    for (float x : gain)
      bounded_head &= std::abs(x) <= 1e20f;
  }

  const float *layer_meta(int i) const { return dmeta + size_t(i) * meta_layer; }

  // Device copy of a small BF16 vector, uploaded once.
  const float *vdev(const std::string &key) {
    auto it = vdev_cache.find(key);
    if (it != vdev_cache.end())
      return it->second;
    auto &v = vectors.at(key);
    use(0);
    float *p = (float *)gpu[0].alloc(v.size() * sizeof(float));
    HIP(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    vdev_cache[key] = p;
    return p;
  }

  void use(int dev) {
    if (current != dev) {
      gpu[dev].select();
      current = dev;
    }
  }
  hipStream_t stream_of(int dev) const { return dev ? streams[1] : nullptr; }

  // Which device owns a tensor. Routed experts follow the hot set of their
  // MoE group; everything else is part of the resident trunk.
  int device_of(const std::string &name) const {
    auto at = name.find(".experts.");
    if (at == std::string::npos)
      return 0;
    auto it = hot_set.find(name.substr(0, at + 1));
    require(it != hot_set.end());
    return it->second.at(std::stoi(name.substr(at + 9))) ? 0 : 1;
  }

  WeightUpload::Targets read_weight(WeightUpload &batch, const Exl3Tensor &t,
                                    int dev, bool mirror = false,
                                    bool head_scales = false) {
    require(!mirror || dev == 0);
    WeightUpload::Targets dst{};
    for (int i = dev; i <= (mirror ? 1 : dev); ++i) {
      auto &arena = gpu[i];
      auto *p = arena.alloc(size_t(t.bytes));
      dst[i] = {arena.id, arena.buffers.back(), p};
    }
    auto &in = ck.files.at(size_t(t.shard));
    bool *check = head_scales ? &bounded_head : nullptr;
#ifdef UKA_NATIVE_PROCESS
    if (dual_moe) {
      batch.enqueue(in, std::streamoff(t.pos), dst, size_t(t.bytes), check);
      return dst;
    }
#endif
    in.seekg(std::streamoff(t.pos));
    batch.read(in, dst, size_t(t.bytes), check);
    return dst;
  }

  void load_module(WeightUpload &batch, const std::string &prefix, int dev,
                   Exl3Mat &m, Exl3Mat *mirror = nullptr) {
    auto &t = ck.entry(prefix + ".trellis");
    require(t.dtype == "I16" && t.shape.size() == 3 && t.shape[2] % 8 == 0);
    m.cols = int(t.shape[0]) * exl3_tile;
    m.rows = int(t.shape[1]) * exl3_tile;
    m.rate = int(t.shape[2]) / 8;
    m.dev = dev;
    require(exl3_rate_ok(m.rate) && m.rows % 128 == 0 && m.cols % 128 == 0 &&
            t.bytes % 4 == 0);
    auto &suh = ck.entry(prefix + ".suh");
    auto &svh = ck.entry(prefix + ".svh");
    require(suh.dtype == "F16" &&
            suh.shape == std::vector<uint64_t>{uint64_t(m.cols)});
    require(svh.dtype == "F16" &&
            svh.shape == std::vector<uint64_t>{uint64_t(m.rows)});
    auto mul1 = ck.read_as<uint32_t>(prefix + ".mul1");
    require(mul1.size() == 1 && mul1[0] == exl3_mul1);
    auto codes = read_weight(batch, t, dev, mirror != nullptr);
    auto up = read_weight(batch, suh, dev, mirror != nullptr);
    auto down = read_weight(batch, svh, dev, mirror != nullptr);
    for (int i = dev; i <= (mirror ? 1 : dev); ++i) {
      auto &dst = i == dev ? m : *mirror;
      dst = {m.rows,
             m.cols,
             m.rate,
             i,
             reinterpret_cast<const uint32_t *>(codes[i].ptr),
             reinterpret_cast<const __half *>(up[i].ptr),
             reinterpret_cast<const __half *>(down[i].ptr)};
    }
  }

  void load() {
    {
      WeightUpload batch;
      read_weights(batch);
      batch.finish();
    }
    // Teardown can select either consumer. Restore the real device before
    // publishing the cached ordinal or using an existing primary arena.
    gpu[0].select();
    int selected = -1;
    HIP(hipGetDevice(&selected));
    require(selected == gpu[0].id);
    current = 0;
  }

  void read_weights(WeightUpload &batch) {
    // Allocate in the same per-device order as two independent passes.
    // The portable staging slots serve both default streams, even when
    // the next arena allocation has selected the other device.
    for (auto &[name, t] : ck.tensors) {
      if (!mtp && name.starts_with("mtp_layers."))
        continue;
      int dev = device_of(name);
      if (name.ends_with(".mul1") || name.ends_with(".suh") ||
          name.ends_with(".svh") || name.ends_with(".int8_w32_scales"))
        continue;
      if (name.ends_with(".trellis")) {
        auto prefix = name.substr(0, name.size() - 8);
        auto at = prefix.find(".experts.");
        if (at == std::string::npos)
          load_module(batch, prefix, dev, mats[prefix]);
        else {
          auto base = prefix.substr(0, at + 1);
          auto rest = prefix.substr(at + 9);
          int id = std::stoi(rest);
          int slot = rest.ends_with(".w2") ? 1 : 0;
          require(rest == std::to_string(id) + (slot ? ".w2" : ".w1"));
          auto entry = [&](auto &table) -> Exl3Mat & {
            auto &group = table[base];
            if (group.empty())
              group.resize(E);
            return group.at(size_t(id)).at(size_t(slot));
          };
          auto &primary = entry(dev && dual_moe ? experts_uma : experts);
          auto *mirror = !dev && dual_moe ? &entry(experts_uma) : nullptr;
          load_module(batch, prefix, dev, primary, mirror);
        }
        continue;
      }
      if (name.ends_with(".int8_w32")) {
        auto prefix = name.substr(0, name.size() - 9);
        auto &m = int8[prefix];
        m.rows = int(t.shape.at(0));
        m.cols = int(t.shape.at(1));
        require(t.dtype == "I8" && t.shape.size() == 2 && m.cols % 32 == 0);
        auto &scales = ck.entry(prefix + ".int8_w32_scales");
        require(scales.dtype == "F16" &&
                scales.shape == std::vector<uint64_t>{uint64_t(m.rows),
                                                      uint64_t(m.cols / 32)});
        auto q = read_weight(batch, t, dev);
        auto s = read_weight(batch, scales, dev, false, prefix == "output");
        m.q = reinterpret_cast<const int8_t *>(q[dev].ptr);
        m.scales = reinterpret_cast<const __half *>(s[dev].ptr);
        continue;
      }
      require(dev == 0);
      if (t.shape.size() == 1) {
        auto &v = vectors[name];
        require(t.dtype == "BF16" || t.dtype == "F32");
        if (t.dtype == "F32") {
          v = ck.read_as<float>(name);
        } else {
          auto raw = ck.read_as<BF>(name);
          v.resize(raw.size());
          std::transform(raw.begin(), raw.end(), v.begin(), expand);
        }
        finite(v);
        continue;
      }
      if (t.shape.back() == 4) {
        require(t.dtype == "BF16");
        auto raw = ck.read_as<BF>(name);
        auto &v = vectors[name];
        v.resize(raw.size());
        std::transform(raw.begin(), raw.end(), v.begin(), expand);
        finite(v);
        continue;
      }
      require(t.dtype == "BF16" && t.shape.size() == 2);
      auto &m = dense[name];
      m.rows = int(t.shape.at(0));
      m.cols = int(t.shape.at(1));
      m.p = reinterpret_cast<const BF *>(read_weight(batch, t, dev)[dev].ptr);
    }
    require(!mats.empty() && !experts.empty() && int8.size() == 2);
    require(!dual_moe || experts_uma.size() == experts.size());
  }

  // Optional Layer 1 Stream 2 hook. Without a sidecar the forward loop keeps
  // its original arithmetic; the caller passes the tokenizer piece callback so
  // the causal UTF-8 suffix can be rebuilt per row.
  void attach_engram(EngramSidecar *sidecar, EngramTokens tokens) {
    require(!mtp || sidecar == nullptr);
    if (sidecar)
      require(sidecar->adapter().recipient_dim == uint32_t(D));
    engram = sidecar;
    engram_tokens = tokens;
    if (engram)
      engram->reset_suffix();
  }

  void reset(std::span<const int> next = {}) {
    // Verify can rotate the live banks. Preserve their indices only for an
    // exact continuation. Reset all request bookkeeping, including HCP.
    if (!can_continue() || !committed.matches(next, position)) {
      committed.clear();
      HIP(hipMemset(state, 0, size_t(state_banks) * state_size * sizeof(float)));
      HIP(hipMemset(conv_banks, 0,
                    size_t(state_banks) * history_size * sizeof(float)));
      position = live_slot = conv_live = 0;
    }
    speculative = false;
    accepted = proposed = rounds = plain = 0;
    accepted_by_depth.fill(0);
    // The depth is re-armed per request from the configured maximum; the policy
    // itself is armed by the decode loop, which knows how many tokens are left.
    depth = depth_max;
    round_ns = 0;
    // A new request may start from any id ring slot, so drain the copies the
    // previous request left in flight before the ring is written again.
    HIP(hipStreamSynchronize(0));
    id_at = 0;
    if (engram)
      engram->reset_suffix();
    // Calibration is per request: a new prompt is a new measurement context,
    // so the decode steps that follow it re-arm the timer. A decision already
    // taken stays, because it was taken for this session and workload.
    hcp_prompt_done = false;
    // A new request starts with no row fault carried over from the previous
    // one. The plan mailbox is deliberately not cleared: its slots are read and
    // written on the copy stream and on both devices' default streams, so a
    // memset here can land between a publish and the copy that reads it and
    // blank a record this request is about to use (observed as a peer-plan
    // fault on the first layer of a second prompt). The epoch is the guard
    // instead: it only ever increases, so a record from an earlier request
    // never matches the layer about to run.
    if (hcp_ready) {
      HIP(hipStreamSynchronize(hcp_copy));
      for (int d = 0; d < 2; d++) {
        use(d);
        HIP(hipMemsetAsync(hcp_rowfault[d], 0, hcp_rows_max * sizeof(unsigned),
                           0));
      }
      use(0);
      HIP(hipMemsetAsync(hcp_fault_dev, 0, 2 * hcp_rows_max * sizeof(unsigned),
                         0));
      std::memset(hcp_fault_pin, 0, 2 * hcp_rows_max * sizeof(unsigned));
    }
    // A new request may reuse the pool from a different prompt, so no slot is
    // trusted across reset().
    desc_invalidate();
    // S10: a request is one session. The transaction is armed again at its first
    // step with the state this reset leaves behind, so a snapshot from the
    // previous request can never be resumed.
    hcp_tx.reset();
  }

  // ---- launches -----------------------------------------------------------
  void upload_stage(int dev, const float *x, size_t n) {
    require(n <= size_t(cap_in));
    use(dev);
    std::copy_n(x, n, upin[dev]);
    HIP(hipMemcpyAsync(stage[dev], upin[dev], n * sizeof(float),
                       hipMemcpyHostToDevice, stream_of(dev)));
  }

  // ---- batched launches ---------------------------------------------------
  // A batch is one launch per pass over a list of independent matrices: the
  // input Hadamard, the trellis matvec and the output Hadamard each get one
  // grid whose z axis is the job. All jobs of a batch share M and the trellis
  // rate; each keeps its own tile pointers, split count and workspace offsets,
  // so a matrix is reduced exactly as it would be on its own and the batch is
  // bit identical to the per-matrix launches.
  //
  // The reason is memory-level parallelism: one 4096x768 expert GEMV produces
  // 128 workgroups, i.e. eight waves per CU, which leaves the trellis loads
  // latency bound at ~30 GB/s. Ten experts in one grid fill the card.
  struct DevBuf {
    void *p = nullptr;
    size_t bytes = 0;
  };
  DevBuf jobs_dev[2], batch_xh[2], batch_raw[2], dense_dev[2];
  DevBuf chk_xh, chk_raw, chk_y, chk_jobs;
  // One arrival counter per (job, tile) for the fused pass. The kernel resets
  // the counter it took, so the buffer only has to be zeroed once.
  DevBuf tickets[2];
  // CPU capacity replay uses these descriptor sizes for both backends.
  static_assert(sizeof(Exl3Job) == 88 && sizeof(DenseJob) == 32);
  static_assert(sizeof(HcpExpert) == 32 && sizeof(HcpGroup) == 24);
  static constexpr int ticket_tiles = 256;
  static constexpr int ticket_jobs = prefill_layout::jobs_cap; // per submit
  // The descriptor copy is asynchronous, so the host staging buffer has to
  // outlive the enqueue. A device-resident layer enqueues a dozen batches
  // between two waits, so the ring is sized past that and `ring_slot` drains
  // the stream if a longer run ever wraps it.
  static constexpr int ring = 64;
  Exl3Job *jobs_pin[2][ring] = {};
  DenseJob *dense_pin[2][ring] = {};
  int ring_at[2] = {0, 0};
  int ring_pending[2] = {0, 0};
  std::vector<Exl3Job> jobs;
  std::vector<DenseJob> dense_jobs;
  // A slot holds 64 * A job descriptors,
  // independent of the number of submits. Grouped runs can repeat an expert
  // within a width bucket. Limit both the descriptor count and, for 512,
  // the live raw split workspace (640 rows x 32768 floats = 80 MiB).
  static constexpr size_t jobs_cap = prefill_layout::jobs_cap;

  // ---- device-resident job descriptors -------------------------------------
  // A fixed-shape sublayer resubmits a byte-identical descriptor array on every
  // token: the weight pointers, the tile shape and the workspace offsets are all
  // fixed, so only the first submit needs a host copy. A slot is identified by
  // its *site* (layer index plus sublayer offset), not by call order, because a
  // routed layer submits a data-dependent number of expert arrays. A repeat
  // submit is classified instead of always compared:
  //   Immutable - fixed by construction, reuse without memcmp;
  //   Partial   - only each job's pointer block can change, compare those
  //               windows and leave the shape tail alone;
  //   Dynamic   - a routed expert set is picked per token, compare the array.
  // The slot counts are derived from the model shape and pass (descriptor_slots
  // .hpp), not from a fixed 512, and the draft gets the range after the target
  // so it cannot evict it. Over the pool cap the path falls back to the shared
  // scratch upload exactly as before.
  struct DescPool {
    DevBuf buf;
    std::vector<descriptor::Slot> slots;
  };
  using Bank = descriptor::Bank;
  const bool split_desc = dsa::env_flag("UKA_NANO_DESC_BANKS");
  const bool compact_verify = !std::getenv("UKA_NANO_DESC_BANKS");
  Bank active_bank = Bank::Plain;
  // Compact fixed sites avoid multiplying the routed jobs_cap stride by five.
  struct FixedBank {
    void *device = nullptr;
    std::vector<descriptor::Slot> slots;
  };
  FixedBank fixed_dense[size_t(Bank::Count)], fixed_exl3[size_t(Bank::Count)];

  template <class J>
  J *fixed_slot(FixedBank &bank, uint32_t key, const J *data, size_t count,
                bool preload = false) {
    constexpr size_t stride = 4;
    const size_t n = desc_plan_.total_slots;
    if (!bank.device) {
      bank.device = gpu[0].alloc(n * stride * sizeof(J));
      bank.slots.resize(n);
    }
    require(key < n && count <= stride);
    auto dst = static_cast<J *>(bank.device) + key * stride;
    // Compare complete records, including pointers after workspace growth
    // and offsets for a partial final prefill chunk.
    if (descriptor::needs_upload(bank.slots[key], descriptor::Class::Dynamic,
                                 1, data, count * sizeof(J))) {
      if (preload) {
        HIP(hipMemcpy(dst, data, count * sizeof(J), hipMemcpyHostToDevice));
      } else {
        auto pin = desc_staging<J>(0, staging_pins(data)[0]);
        std::copy_n(data, count, pin);
        HIP(hipMemcpyAsync(dst, pin, count * sizeof(J), hipMemcpyHostToDevice,
                           stream_of(0)));
        ++hcp_exec_trace.descriptor_uploads;
      }
    } else if (!preload) {
      ++hcp_exec_trace.descriptor_reuses;
    }
    return dst;
  }
  auto &staging_pins(const DenseJob *) { return dense_pin; }
  auto &staging_pins(const Exl3Job *) { return jobs_pin; }

  void preload_dense() {
    if (!split_desc || (desc_resident_forced_ && !resident_desc())) return;
    use(0);
    size_t uploads = 0;
    for (int i = 1; i < 72; ++i) {
      if (pattern[i] != 'E') continue;
      auto base = "layers." + std::to_string(i - 1) + ".";
      auto job = [&](const char *name, const float *x, float *y) {
        const auto &m = dense.at(base + name);
        return DenseJob{m.p, x, y, m.rows, m.cols};
      };
      for (int rows : {1, 2, 4, int(chunk)}) {
        if (!mtp && (rows == 2 || rows == 4)) continue;
        auto &bank = fixed_dense[size_t(descriptor::bank(rows, rows == chunk))];
        DenseJob down[] = {job("gate.weight", dshort, dproj),
                           job("routed_expert_down_proj.weight", dshort, dproj + rows * E)};
        auto up = job("routed_expert_up_proj.weight", dcomb, dmoe);
        fixed_slot(bank, i * 4, down, 2, true);
        fixed_slot(bank, i * 4 + 1, &up, 1, true);
        uploads += 2;
      }
    }
    std::cout << "descriptor_preloads=" << uploads << std::endl;
  }
  DescPool desc_exl3[2], desc_dense[2];
  static constexpr size_t desc_pool_cap = size_t(16) << 20;
  descriptor::SlotPlan desc_plan_{};
  descriptor::Epoch desc_epoch_{};

  // The measured default is resident descriptors; a bound subplan may say
  // otherwise (the pool did not fit), and an operator's env choice wins.
  bool resident_desc() const { return desc_resident_; }

  // The pointer block of every job is the only part a routed expert set can
  // change; the shape tail is fixed for the epoch. `rows` is the first tail
  // field of both job types, and `stride` makes the window repeat per job.
  template <class J> static descriptor::PartialRange desc_partial() {
    return {0, offsetof(J, rows), sizeof(J)};
  }

  // Target and draft slot counts from the model shape, quantization and MTP
  // depth. Each device owns its own pool, so a routed layer split over both
  // cards uses the same keys on each and does not widen the plan.
  void build_desc_plan() {
    descriptor::Request r;
    for (char kind : pattern) {
      if (kind == 'M')
        ++r.gdp_layers;
      else if (kind == '*')
        ++r.qsa_layers;
      else if (kind == 'E')
        ++r.routed_layers;
      else
        ++r.dense_layers;
    }
    r.mtp_depth = mtp ? uint32_t(cfg.depth) : 0;
    r.quant = descriptor::Quant::Exl3Int8;
    r.phase = mtp ? descriptor::Phase::Verify : descriptor::Phase::Plain;
    desc_plan_ = descriptor::plan_slots(
        r, jobs_cap * sizeof(Exl3Job), desc_pool_cap);
    if (std::getenv("UKA_EXL3_RESIDENT_DESC_DEBUG"))
      std::cout << "resident_desc target=" << desc_plan_.target_slots
                << " draft=" << desc_plan_.draft_slots
                << " total=" << desc_plan_.total_slots
                << " bytes=" << desc_plan_.pool_bytes
                << " fits=" << desc_plan_.fits << std::endl;
  }

  // Every resident descriptor array holds pointers into the workspaces, so a
  // reallocation, a reset or a plan change has to invalidate all of them.
  void desc_invalidate() {
    desc_epoch_.bump();
    // Device pointers may have moved, so every bound subplan is re-validated at
    // the next pass instead of being trusted across the boundary.
    ++hcp_alloc_epoch;
    for (DescPool *pool :
         {&desc_exl3[0], &desc_exl3[1], &desc_dense[0], &desc_dense[1]})
      descriptor::invalidate_all(pool->slots);
  }

  // A pass shape change (prefill chunk -> decode, verify width) moves the
  // workspace offsets a slot points at, so it is an epoch boundary even when
  // nothing was reallocated. The keys themselves are site-stable, so no counter
  // is reset here.
  void desc_begin_pass(size_t M) { desc_epoch_.note(uint64_t(M)); }

  template <class J> J *desc_staging(int dev, J *(&pins)[ring]) {
    ring_slot(dev);
    J *pin = pins[ring_at[dev]];
    ring_at[dev] = (ring_at[dev] + 1) % ring;
    return pin;
  }

  // Returns a device copy of `jobs` for the current position in the pass. The
  // copy is only issued when the slot no longer holds this array under the
  // current epoch. `fallback` is the shared scratch that keeps the old
  // behaviour once the pool is full or the plan does not fit.
  template <class J>
  const J *desc_device(int dev, DescPool &pool, const std::vector<J> &jobs,
                       DevBuf &fallback, J *(&pins)[ring], uint32_t key,
                       descriptor::Class kind) {
    const size_t bytes = jobs.size() * sizeof(J);
    const size_t stride = jobs_cap * sizeof(J);
    const size_t index = size_t(key);
    // A full verification pool can exceed the cap solely because its
    // stride includes routed experts. Fixed projections need at most four
    // records. Keep the large prefill folds and the operator overrides.
    const bool verify = compact_verify && mtp && !desc_plan_.fits &&
                        active_bank != Bank::Prefill;
    if ((split_desc || verify) && (!desc_resident_forced_ || resident_desc()) &&
        dev == 0 && kind == descriptor::Class::Immutable &&
        jobs.size() <= 4 && index < desc_plan_.total_slots) {
      auto &bank = std::is_same_v<J, DenseJob> ? fixed_dense[size_t(active_bank)]
                                              : fixed_exl3[size_t(active_bank)];
      return fixed_slot(bank, key, jobs.data(), jobs.size());
    }
    if (resident_desc() && desc_plan_.fits &&
        descriptor::slot_in_range(desc_plan_, index)) {
      const size_t need = (index + 1) * stride;
      if (need > pool.buf.bytes) {
        size_t cap = size_t(1) << 20;
        while (cap < need)
          cap *= 2;
        if (cap <= desc_pool_cap) {
          if (pool.buf.p)
            HIP(hipFree(pool.buf.p));
          HIP(hipMalloc(&pool.buf.p, cap));
          pool.buf.bytes = cap;
          // The device copy went with the old allocation, so every slot has to
          // be uploaded again.
          desc_invalidate();
        }
      }
      if (need <= pool.buf.bytes) {
        if (index >= pool.slots.size())
          pool.slots.resize(index + 1);
        descriptor::Slot &slot = pool.slots[index];
        std::byte *dst = static_cast<std::byte *>(pool.buf.p) + index * stride;
        if (descriptor::needs_upload(slot, kind, desc_epoch_.value, jobs.data(),
                                     bytes, desc_partial<J>())) {
          J *pin = desc_staging<J>(dev, pins);
          std::copy(jobs.begin(), jobs.end(), pin);
          HIP(hipMemcpyAsync(dst, pin, bytes, hipMemcpyHostToDevice,
                             stream_of(dev)));
          ++hcp_exec_trace.descriptor_uploads;
        } else {
          ++hcp_exec_trace.descriptor_reuses;
        }
        return reinterpret_cast<const J *>(dst);
      }
    }
    ensure(fallback, bytes);
    J *pin = desc_staging<J>(dev, pins);
    std::copy(jobs.begin(), jobs.end(), pin);
    HIP(hipMemcpyAsync(fallback.p, pin, bytes, hipMemcpyHostToDevice,
                       stream_of(dev)));
    ++hcp_exec_trace.descriptor_scratch;
    return reinterpret_cast<const J *>(fallback.p);
  }

  void ring_slot(int dev) {
    if (++ring_pending[dev] < ring)
      return;
    HIP(hipStreamSynchronize(stream_of(dev)));
    ring_pending[dev] = 0;
  }

  void ensure(DevBuf &b, size_t bytes) {
    if (bytes <= b.bytes)
      return;
    if (b.p)
      HIP(hipFree(b.p));
    HIP(hipMalloc(&b.p, bytes));
    b.bytes = bytes;
    desc_invalidate();
  }
  void ensure_tickets(int dev) {
    if (tickets[dev].p)
      return;
    ensure(tickets[dev], size_t(ticket_jobs) * ticket_tiles * sizeof(unsigned));
    HIP(hipMemset(tickets[dev].p, 0, tickets[dev].bytes));
  }
  // 0: the three launches of the unfused path, 1: the output Hadamard folded
  // into the matvec, 2: the input Hadamard folded in as well. UKA_EXL3_NO_FUSE
  // keeps the old path and UKA_EXL3_FUSE=out|full picks a folded one, so all
  // three can be measured apart.
  // The runtime's measured default, captured once. `forced` says an operator
  // picked a spelling explicitly, which a bound subplan must not override.
  static int env_fuse_mode(bool &forced) {
    forced = false;
    if (std::getenv("UKA_EXL3_NO_FUSE")) {
      forced = true;
      return 0;
    }
    if (const char *e = std::getenv("UKA_EXL3_FUSE")) {
      std::string s(e);
      forced = true;
      if (s == "out" || s == "output")
        return 1;
      if (s == "full" || s == "all")
        return 2;
      if (s == "none" || s == "off" || s == "0")
        return 0;
    }
    // These are the generic batch defaults. Native uses a compact
    // output grid for short rate-12 projections and the HCP bridge on
    // eligible experts, unless the caller chose an explicit mode.
#ifdef UKA_NATIVE_PROCESS
    return 0;
#else
    return 1;
#endif
  }

  int fuse_mode() const { return desc_fuse_; }
  // One warp per 32 rows, so a pass has rows/32 warps; the k dimension is
  // split to put enough warps in flight per matrix. The split depends on the
  // matrix's rows only: a batch must reduce in exactly the order a single row
  // does, otherwise Plain decode, a Verify block and a prefill chunk reach
  // different rounding steps and stop agreeing token by token.
  static int splits_of(int rows) { return exl3_splits(rows); }

  void push_exl3(const Exl3Mat &m, const float *dx, float *dy) {
    require(m.rows % 128 == 0 && m.cols % 128 == 0 && m.dev == current);
    Exl3Job j{};
    j.trellis = m.trellis;
    j.suh = m.suh;
    j.svh = m.svh;
    j.x = dx;
    j.y = dy;
    j.rows = m.rows;
    j.cols = m.cols;
    j.nblocks = m.rows / 128;
    jobs.push_back(j);
    pending_exl3_bytes += exl3_weight_bytes(m.rows, m.cols, m.rate);
  }
  // Bytes one batched projection reads: the trellis tile is rate*16 B per
  // 16x16 tile, plus the two F16 Hadamard scales of its row/column count.
  static size_t exl3_weight_bytes(int rows, int cols, int rate) {
    return size_t(rows) * size_t(cols) / 256 * exl3_tile_bytes(rate) +
           2 * (size_t(rows) + size_t(cols)) * sizeof(_Float16);
  }
  size_t pending_exl3_bytes = 0, pending_dense_bytes = 0;

  int batch_n = 0, batch_maxb = 0, batch_maxs = 1, batch_maxc = 0;
  int batch_maxw = 0;

  // Grouped expert runs can still exceed the per-launch job limit.
  // The 8060S is much slower per byte
  // once a single launch carries more than about eight rows of jobs: its
  // per-launch time at 78 jobs measured 3.6x the 40-job one, while the R9700
  // stayed flat. Splitting the same descriptor array into launches of at most
  // `expert_slice()` jobs keeps every reduction's splits and offsets unchanged
  // (the kernel reads jobs[blockIdx.z] from the slice it is handed), so the
  // results stay bit identical and the wider chunk still amortises the
  // attention and dense passes.
  static int expert_slice(int dev, int width = 1, int rate = 0,
                          bool paired = false) {
    static const std::array<int, 2> n = [] {
      const char *e = std::getenv("UKA_NANO_EXPERT_SLICE");
      const int igpu = e ? std::atoi(e) : 8;
      return std::array<int, 2>{0, igpu > 0 ? igpu : 8};
    }();
    // Each M=32 run writes 4 MiB of up partials. Finish at most ten
    // such runs at once on the R9700 so they stay hot for the bridge.
    if (paired && !dev && width == 32)
      return 10;
    // The tiled path on the 8060S consumes its up and down
    // partials together. Retain the 128-row working set (4x32 or
    // 8x16), and leave the separate passes at two up jobs.
    static const bool override_slice = std::getenv("UKA_NANO_EXPERT_SLICE");
    if (!override_slice && dev == 1 && width == 32 && rate == 6)
      return paired ? 4 : 2;
    return n[size_t(dev ? 1 : 0)];
  }

  // Group the (row, expert) pairs of a routed layer by expert, so a trellis
  // tile is read once for every row that needs it instead of once per row.
  // UKA_NANO_GROUPED_MOE=0 restores the one-row-per-job spelling for an A/B.
  static int grouped_moe() {
    static const int mode = [] {
      const char *e = std::getenv("UKA_NANO_GROUPED_MOE");
      return e ? std::atoi(e) : 1;
    }();
    return mode;
  }

  // Compare opt-in WMMA prefill against scalar matvec on matching inputs.
  static bool wmma_check() {
    static const bool on = std::getenv("UKA_NANO_PREFILL_WMMA_CHECK") != nullptr;
    return on;
  }
  // Off unless asked for: the pass is accurate to the rounding of its own
  // accumulation, but a prefill that is not bit-identical to the scalar one
  // moves the model's output at long context, so it is opt-in until that is
  // settled. See docs/internal/uka-nano-wmma-prefill-20261225.md.
  static bool prefill_wmma() {
    static const bool on = [] {
      const char *e = std::getenv("UKA_NANO_PREFILL_WMMA");
      return e && std::atoi(e) != 0;
    }();
    return on;
  }

  // Only the one-row pass has a fused spelling; a wider batch keeps the three
  // launches, so it never instantiates one.
  template <int M>
  void dispatch_batch(int dev, int rate, int mode, const Exl3Job *desc,
                      bool activate) {
    const int cap = expert_slice(dev, M, rate);
    const int slice = cap > 0 ? cap : batch_n;
    for (int off = 0; off < batch_n; off += slice) {
      const int n = std::min(slice, batch_n - off);
      if constexpr (M <= 32) {
        if (activate) {
          exl3_batch_launch_plain<M, 6, true>(
              desc + off, n, batch_maxb, batch_maxs, batch_maxc, stream_of(dev));
          continue;
        }
      }
      if constexpr (M == 1)
        exl3_batch_launch_rate<M>(
            desc + off,
            mode ? static_cast<unsigned *>(tickets[dev].p) + size_t(off) * batch_maxb
                 : nullptr,
            n, batch_maxb, batch_maxs, batch_maxc, rate, mode, stream_of(dev));
      else
        exl3_batch_launch_rate_plain<M>(desc + off, n, batch_maxb, batch_maxs,
                                        batch_maxc, rate, stream_of(dev));
    }
  }

  // Submit the queued matrices on `dev` and clear the queue. Does not sync.
  // `kind` says how the slot may be reused; the default is the fixed-shape
  // sublayer whose array is byte-identical across steps.
  template <int M>
  void dispatch_wmma(int dev, int rate, const Exl3Job *desc) {
    const int cap = expert_slice(dev);
    const int slice = cap > 0 ? cap : batch_n;
    for (int off = 0; off < batch_n; off += slice) {
      const int n = std::min(slice, batch_n - off);
      exl3_wmma_launch_rate<M>(desc + off, n, batch_maxw, batch_maxs,
                               batch_maxb, batch_maxc, rate, stream_of(dev));
    }
  }
  // Run both passes over the same activations and report how far the
  // matrix-core result is from the reference, which the bench's random input
  // cannot say for the shapes the model actually hands the kernel.
  template <int MM>
  void check_wmma(int dev, int rate, std::vector<Exl3Job> &chk) {
    size_t nx = 0, nr = 0, ny = 0;
    for (auto &j : chk) {
      nx += size_t(MM) * j.cols;
      nr += size_t(j.splits) * MM * j.rows;
      ny += size_t(MM) * j.rows;
    }
    ensure(chk_xh, nx * sizeof(float));
    ensure(chk_raw, nr * sizeof(float));
    ensure(chk_y, ny * sizeof(float));
    ensure(chk_jobs, chk.size() * sizeof(Exl3Job));
    size_t ax = 0, ar = 0, ay = 0;
    for (auto &j : chk) {
      j.xh = (float *)chk_xh.p + ax;
      ax += size_t(MM) * j.cols;
      j.raw = (float *)chk_raw.p + ar;
      ar += size_t(j.splits) * MM * j.rows;
      j.y = (float *)chk_y.p + ay;
      ay += size_t(MM) * j.rows;
    }
    const Exl3Job *cd = (const Exl3Job *)chk_jobs.p;
    HIP(hipMemcpyAsync(chk_jobs.p, chk.data(), chk.size() * sizeof(Exl3Job),
                       hipMemcpyHostToDevice, stream_of(dev)));
    dispatch_wmma<MM>(dev, rate, cd);
    HIP(hipStreamSynchronize(stream_of(dev)));
    std::vector<float> wa(ny);
    size_t off = 0;
    for (auto &j : chk) {
      HIP(hipMemcpy(wa.data() + off, j.y, size_t(MM) * j.rows * sizeof(float),
                    hipMemcpyDeviceToHost));
      off += size_t(MM) * j.rows;
    }
    exl3_batch_launch_rate_plain<MM>(cd, int(chk.size()), batch_maxb, batch_maxs,
                                     batch_maxc, rate, stream_of(dev));
    HIP(hipStreamSynchronize(stream_of(dev)));
    std::vector<float> wb(ny);
    off = 0;
    for (auto &j : chk) {
      HIP(hipMemcpy(wb.data() + off, j.y, size_t(MM) * j.rows * sizeof(float),
                    hipMemcpyDeviceToHost));
      off += size_t(MM) * j.rows;
    }
    double worst = 0;
    off = 0;
    for (auto &j : chk) {
      const size_t n = size_t(MM) * j.rows;
      double d2 = 0, r2 = 0, mx = 0;
      for (size_t k = 0; k < n; k++) {
        const double d = double(wa[off + k]) - double(wb[off + k]);
        d2 += d * d;
        r2 += double(wb[off + k]) * wb[off + k];
        mx = std::max(mx, std::abs(d));
      }
      const double rel = std::sqrt(d2 / r2);
      worst = std::max(worst, rel);
      std::fprintf(stderr,
                   "[wmma-check] M=%d rate=%d rows=%d cols=%d splits=%d "
                   "rel_l2=%.3e abs_max=%.3e y_rms=%.3e\n",
                   MM, rate, j.rows, j.cols, j.splits, rel, mx,
                   std::sqrt(r2 / double(n)));
      off += n;
    }
    std::fprintf(stderr, "[wmma-check] M=%d worst rel_l2=%.3e\n", MM, worst);
  }

  void submit_exl3(int dev, int M, int rate, uint32_t key,
                   descriptor::Class kind = descriptor::Class::Immutable,
                   bool activate = false, Exl3Ffn ffn = {}) {
    require(!activate || (M <= 32 && rate == 6 && !fuse_mode() &&
                          !prefill_wmma()));
    require(!jobs.empty() && dev >= 0 && dev < 2 && M >= 1 && M <= chunk &&
            jobs.size() <= jobs_cap);
    // A batch wider than 64 rows goes through in 64-row sub-batches with the
    // row offset folded into every job pointer. The kernels carry the row count
    // in their accumulators, so a wider spelling would spill; the rows are
    // independent, so splitting them does not move a value. A job covers its
    // rows with its own `cols` and `rows` strides, so the same fold lands a
    // sub-batch on its own rows whether the site queued one job per matrix or
    // one per row.
    if (M > 64) {
      require(M % 64 == 0);
      // Adjacent descriptors share the same trellis. Single projections
      // fit four folds (two for the 4*D input), QKV fits two. Keep the
      // compact four-slot banks and the 640-row workspace within bounds.
      int folds = 1;
      if (!dev && rate == 12 && !prefill_wmma() && M % 128 == 0) {
        if (jobs.size() == 1)
          folds = M % 256 == 0 && jobs[0].cols <= F ? 4 : 2;
        else if (jobs.size() == 3 && !split_desc)
          folds = 2;
      }
      if (folds > 1) {
        int matrices = int(jobs.size());
        jobs.resize(matrices * folds);
        for (int m = matrices - 1; m >= 0; --m) {
          auto first = jobs[m];
          for (int k = 0; k < folds; k++) {
            auto &j = jobs[m * folds + k];
            j = first;
            j.x += size_t(64 * k) * j.cols;
            j.y += size_t(64 * k) * j.rows;
          }
        }
      }
      for (int off = 0; off < M; off += folds * 64) {
        if (off)
          for (auto &j : jobs) {
            j.x += size_t(64 * folds) * j.cols;
            j.y += size_t(64 * folds) * j.rows;
          }
        // The folded offset is inside the descriptors, so a later sub-batch is
        // not the same descriptor under the same key: it has to be compared and
        // uploaded rather than reused as an immutable slot.
        submit_exl3_rows(dev, 64, rate, key,
                         off ? descriptor::Class::Dynamic : kind, false,
                         folds > 1);
      }
      jobs.clear();
      HIP(hipGetLastError());
      return;
    }
    submit_exl3_rows(dev, M, rate, key, kind, activate, false, ffn);
    jobs.clear();
    HIP(hipGetLastError());
  }

  void submit_exl3_rows(int dev, int M, int rate, uint32_t key,
                        descriptor::Class kind, bool activate = false,
                        bool paired = false, Exl3Ffn ffn = {}) {
    const int mode = fuse_mode();
    // The fused pass closes the output Hadamard of its own tile and, in mode
    // 2, stages the input Hadamard of its own split in LDS, so a folded batch
    // needs no activation buffer.
    const bool wmma = M >= 16 && prefill_wmma();
    batch_n = int(jobs.size());
    batch_maxb = 0;
    batch_maxs = 1;
    batch_maxc = 0;
    batch_maxw = 0;
    size_t raw = 0;
    for (auto &j : jobs) {
      j.splits = splits_of(j.rows);
      j.per = (j.cols / 16 + j.splits - 1) / j.splits;
      raw += size_t(j.splits) * M * j.rows;
      batch_maxb = std::max(batch_maxb, j.nblocks);
      batch_maxs = std::max(batch_maxs, j.splits);
      batch_maxc = std::max(batch_maxc, j.cols / 128);
      batch_maxw = std::max(batch_maxw, (j.rows + 127) / 128);
    }
    // Up to four rows fit the four waves of a closing workgroup.
    // Keep explicit kernel choices and other rates on their original grids.
    static_assert(ticket_tiles == 256);
    const bool compact = dev == 0 && rate == 12 && (M == 1 || M == 2 || M == 4) &&
                         !mode && !desc_fuse_forced_ && batch_maxb <= ticket_tiles;
    require(ffn.step == Exl3Step::Plain || (compact && batch_n == 1));
    const bool fused = compact || (mode > 0 && M == 1 && batch_maxb <= ticket_tiles);
    const bool local_input = compact && M == 1 && batch_maxb <= 32 &&
                             batch_maxc <= 32 && ffn.step != Exl3Step::Down;
    const bool fuse_in = fused && mode > 1;
    const int path = fused ? (fuse_in || local_input ? 2 : 1) : 0;
    size_t xh = 0;
    if (!fuse_in)
      for (auto &j : jobs)
        xh += size_t(M) * j.cols;
    if (fused)
      ensure_tickets(dev);
    // The WMMA pass reads the activation as two FP16 halves, so its buffer is
    // the same bytes as the float one.
    if (!fuse_in)
      ensure(batch_xh[dev], xh * (wmma ? 2 * sizeof(__half) : sizeof(float)));
    ensure(batch_raw[dev], raw * sizeof(float));
    ensure(jobs_dev[dev], jobs.size() * sizeof(Exl3Job));
    size_t xo = 0, ro = 0;
    for (auto &j : jobs) {
      if (!fuse_in) {
        if (wmma) {
          j.xh16 = reinterpret_cast<const __half *>(batch_xh[dev].p) + xo;
          xo += size_t(M) * j.cols;
        } else {
          j.xh = (float *)batch_xh[dev].p + xo;
        }
        xo += size_t(M) * j.cols;
      }
      j.raw = (float *)batch_raw[dev].p + ro;
      ro += size_t(j.splits) * M * j.rows;
    }
    const Exl3Job *desc = desc_device<Exl3Job>(
        dev, desc_exl3[dev], jobs, jobs_dev[dev], jobs_pin[dev], key, kind);
    if (wmma && wmma_check()) {
      std::vector<Exl3Job> chk(jobs.begin(), jobs.end());
      if (M == 16)
        check_wmma<16>(dev, rate, chk);
      else if (M == 32)
        check_wmma<32>(dev, rate, chk);
      else
        check_wmma<64>(dev, rate, chk);
    }
    if (wmma) {
      if (M == 16)
        dispatch_wmma<16>(dev, rate, desc);
      else if (M == 32)
        dispatch_wmma<32>(dev, rate, desc);
      else
        dispatch_wmma<64>(dev, rate, desc);
    } else if (paired) {
      require(M == 64 && rate == 12 && batch_n % 2 == 0);
      auto stream = stream_of(dev);
      exl3_input_batch<64><<<dim3(batch_maxc, 64, batch_n), 32, 0, stream>>>(desc);
      exl3_projection_pair<<<dim3(batch_maxb, batch_maxs, batch_n / 2),
                             projection_threads, 0, stream>>>(desc);
      exl3_output_batch<64><<<dim3(batch_maxb, 64, batch_n), 32, 0, stream>>>(desc);
    } else if (compact) {
      auto *counts = static_cast<unsigned *>(tickets[dev].p);
      auto s = stream_of(dev);
      if (M == 1)
        exl3_compact_launch<1>(desc, counts, batch_n, batch_maxc, s, ffn,
                               local_input);
      else if (M == 2)
        exl3_compact_launch<2>(desc, counts, batch_n, batch_maxc, s, ffn);
      else
        exl3_compact_launch<4>(desc, counts, batch_n, batch_maxc, s, ffn);
    } else if (M == 1)
      dispatch_batch<1>(dev, rate, path, desc, activate);
    else if (M == 2)
      dispatch_batch<2>(dev, rate, path, desc, activate);
    else if (M == 4)
      dispatch_batch<4>(dev, rate, path, desc, activate);
    else if (M == 8)
      dispatch_batch<8>(dev, rate, path, desc, activate);
    else if (M == 16)
      dispatch_batch<16>(dev, rate, path, desc, activate);
    else if (M == 32)
      dispatch_batch<32>(dev, rate, path, desc, activate);
    else
      dispatch_batch<64>(dev, rate, path, desc, activate);
    if (kernel_bytes_enabled()) {
      std::fprintf(stderr,
                   "[native-bytes] dev=%d kind=exl3 jobs=%d path=%d bytes=%zu\n",
                   dev, int(jobs.size()), path, pending_exl3_bytes);
    }
    pending_exl3_bytes = 0;
  }

  void push_dense(const Exl3Dense &m, const float *dx, float *dy) {
    require(m.cols % 8 == 0 && current == 0);
    dense_jobs.push_back(DenseJob{m.p, dx, dy, m.rows, m.cols});
    pending_dense_bytes += size_t(m.rows) * size_t(m.cols) * sizeof(_Float16);
  }
  void push_dense(const std::string &name, const float *dx, float *dy) {
    push_dense(dense.at(name), dx, dy);
  }

  template <int M> void submit_dense_m(int dev, const DenseJob *desc, int off) {
    int maxb = 0;
    for (auto &j : dense_jobs)
      maxb = std::max(maxb, (j.rows + 3) / 4);
    const dim3 grid(maxb, 1, int(dense_jobs.size()));
    auto stream = stream_of(dev);
    if constexpr (M == 2) {
      if (!off && std::all_of(dense_jobs.begin(), dense_jobs.end(),
                              [](const DenseJob &j) { return j.cols == D; })) {
        exl3_dense_decode<M, D><<<grid, 128, 0, stream>>>(desc);
        return;
      }
    }
    if constexpr (M == 1 || M == 2 || M == 4) {
      constexpr int cols = M == 1 ? D : L;
      if (!off && std::all_of(dense_jobs.begin(), dense_jobs.end(),
                              [](const DenseJob &j) { return j.cols == cols; })) {
        exl3_dense_decode<M, cols><<<grid, 128, 0, stream>>>(desc);
        return;
      }
    }
    exl3_dense_batch<M><<<grid, 128, 0, stream>>>(desc, off);
  }

  // Dense BF16 matrices all live on the R9700 and the router/latent pair of a
  // layer reads the same activation, so they share one launch as well.
  void submit_dense(int dev, int M, uint32_t key) {
    require(!dense_jobs.empty() && dev == 0 && dense_jobs.size() <= jobs_cap);
    const DenseJob *desc = desc_device<DenseJob>(
        dev, desc_dense[dev], dense_jobs, dense_dev[dev], dense_pin[dev], key,
        descriptor::Class::Immutable);
    // Grid Y covers disjoint token tiles in one launch. Keep small
    // batches and irregular channel counts on the original path.
    constexpr int channels = 4, tokens_per_tile = 8;
    if (M >= 32 && M % tokens_per_tile == 0 &&
        std::all_of(dense_jobs.begin(), dense_jobs.end(),
                    [](const DenseJob &j) { return j.rows % channels == 0; })) {
      int blocks = 0;
      for (const auto &j : dense_jobs)
        blocks = std::max(blocks, (j.rows / channels + 3) / 4);
      dim3 grid(blocks, M / tokens_per_tile, int(dense_jobs.size()));
      const int cols = dense_jobs.front().cols;
      const bool fixed =
          (cols == D || cols == L) &&
          std::all_of(dense_jobs.begin(), dense_jobs.end(),
                      [cols](const DenseJob &j) { return j.cols == cols; });
      if (fixed && cols == D)
        exl3_dense_prefill<D><<<grid, 128, 0, stream_of(dev)>>>(desc);
      else if (fixed)
        exl3_dense_prefill<L><<<grid, 128, 0, stream_of(dev)>>>(desc);
      else
        exl3_dense_tile<channels, tokens_per_tile>
            <<<grid, 128, 0, stream_of(dev)>>>(desc);
    } else if (M >= 64) {
      require(M % 32 == 0);
      for (int off = 0; off < M; off += 32)
        submit_dense_m<32>(dev, desc, off);
    } else if (M == 1)
      submit_dense_m<1>(dev, desc, 0);
    else if (M == 2)
      submit_dense_m<2>(dev, desc, 0);
    else if (M == 4)
      submit_dense_m<4>(dev, desc, 0);
    else if (M == 8)
      submit_dense_m<8>(dev, desc, 0);
    else if (M == 16)
      submit_dense_m<16>(dev, desc, 0);
    else
      submit_dense_m<32>(dev, desc, 0);
    if (kernel_bytes_enabled()) {
      std::fprintf(stderr,
                   "[native-bytes] dev=%d kind=dense jobs=%d path=0 bytes=%zu\n",
                   dev, int(dense_jobs.size()), pending_dense_bytes);
    }
    pending_dense_bytes = 0;
    dense_jobs.clear();
    HIP(hipGetLastError());
  }

  // ---- device primitives ---------------------------------------------------
  // The residual stream, the sublayer input and every sublayer output stay in
  // device memory: a layer enqueues one burst of launches and reads back
  // nothing. Only the MoE router and the head still come home.
  void sync(int dev) {
    use(dev);
    HIP(hipStreamSynchronize(stream_of(dev)));
    // This wait also retired all earlier staging copies on this stream.
    ring_pending[dev] = 0;
    if (dev == 0)
      id_at = 0;
  }

  Vec take_from(const float *src, size_t n) {
    require(n <= size_t(cap_out));
    use(0);
    HIP(hipMemcpyAsync(download, src, n * sizeof(float), hipMemcpyDeviceToHost,
                       0));
    sync(0);
    Vec y(download, download + n);
    finite(y);
    return y;
  }

  // Borrow only during prefill. The same pad IDs can describe entirely
  // different images, so no token-only snapshot is valid for this pass.
  std::span<const uka::VisionInjection> visual_rows;
  int prefill_images(std::span<const int> ids,
                     std::span<const uka::VisionInjection> images) {
    require(position == 0 && !images.empty() &&
            uka::valid_injections(images, int(ids.size()), D));
    struct Clear {
      decltype(visual_rows) &rows;
      ~Clear() { rows = {}; }
    } clear{visual_rows};
    visual_rows = images;
    return prefill(ids);
  }

  void overlay(float *dst, int offset, int rows) {
    uka::visit_injections(visual_rows, offset, rows, D, [&](int row, auto data, auto) {
      HIP(hipMemcpy(dst + size_t(row) * D, data.data(), data.size_bytes(),
                    hipMemcpyHostToDevice));
      return true;
    });
  }

  template <size_t M> void embed_dev(const std::array<int, M> &ids) {
    auto &e = int8.at("tok_embeddings");
    require(e.rows == 262144 && e.cols == D);
    for (int id : ids)
      require(id >= 0 && id < e.rows);
    use(0);
    put_ids(ids_dev, ids.data(), int(M));
    // A Plain decode probe can be followed by Verify. Pair its input token
    // with the previous target row before embedding replaces the shared
    // draft scratch and forward publishes a new carry. Verify uses embed_ready
    // directly and has already written this row in the draft chain.
    if constexpr (M == 1)
      if (hcp_prompt_done && mtp && !sampler.active())
        draft_dev(0, position - 1, dcarry, true);
    embed_ready<M>();
  }
  // The same, for a batch whose token IDs are already in ids_dev.
  template <size_t M> void embed_ready() {
    auto &e = int8.at("tok_embeddings");
    use(0);
    int8w32_rows<<<int(M), 64, 0, 0>>>(e.q, e.scales, ids_dev, int(M), D, out,
                                     e.rows);
    if (!visual_rows.empty())
      overlay(out, position, int(M));
    wide_init<<<dim3(int(M), (D + 255) / 256), 256, 0, 0>>>(wide, out, D);
    HIP(hipGetLastError());
  }

  // Read the residual of layer `layer` into `dst`, and the same stream through
  // the shortcut reader when the following layer is a routed one.
  template <size_t M> void read_dev(int layer, bool carry) {
    // Both reads consume the same immutable three-stream residual. The
    // second grid row has its own coefficients, norm and output buffer.
    wide_read_cached<<<dim3(M, carry ? 2 : 1), 256>>>(
        wide, layer_meta(layer) + 18, layer_meta(layer) + meta_logits, dx,
        dshort);
  }
  template <size_t M> void advance_dev(int layer, bool carry, bool routed) {
    auto next = layer_meta(layer);
    auto run = [&]<bool Carry, bool Routed>() {
      wide_advance<Carry, Routed><<<int(M), 256>>>(
          wide, out, Routed ? dmoe : nullptr, layer_meta(layer - 1) + 12,
          next + 18, next + meta_logits, dx, Carry ? dshort : nullptr);
    };
    if (carry) {
      if (routed)
        run.template operator()<true, true>();
      else
        run.template operator()<true, false>();
    } else if (routed) {
      run.template operator()<false, true>();
    } else {
      run.template operator()<false, false>();
    }
  }

  template <size_t M> void write_dev(int layer, bool routed) {
    dim3 grid(int(M), (D + 255) / 256);
    wide_write_cached<<<grid, 256>>>(wide, out, layer_meta(layer) + 12, D,
                                     routed ? dmoe : nullptr);
  }

  template <size_t M> void gdp_dev(const std::string &base, const float *src,
                                   int layer, uint32_t key, int live) {
    auto &wq = mats.at(base + "wq");
    auto &wk = mats.at(base + "wk");
    auto &wv = mats.at(base + "wv");
    auto &wo = mats.at(base + "wo");
    auto &wo_gate = mats.at(base + "wo_gate");
    require(wq.rows == D && wq.cols == D && wk.rows == R * D &&
            wk.cols == D && wv.rows == R * H * V && wv.cols == D);
    require(wo.rows == D && wo.cols == H * V && wo_gate.rows == H * V &&
            wo_gate.cols == D);
    require(wq.rate == wk.rate && wq.rate == wv.rate &&
            wq.rate == wo_gate.rate);
    use(0);
    // Block-major projection layout: each matrix owns M contiguous rows, the
    // same order gdp_prepare walks with a running offset.
    int offset = 0;
    auto at = [&](int n) {
      auto p = out + size_t(offset);
      offset += int(M) * n;
      return p;
    };
    // For long chunks each projection can fill a batch by itself. Keep
    // all four shapes together on small batches and the WMMA path.
    const bool per_matrix = M >= 256 && wq.rate == 12 && !prefill_wmma();
    auto project = [&](const Exl3Mat &w) {
      push_exl3(w, src, at(w.rows));
      if (per_matrix)
        submit_exl3(0, int(M), w.rate, key, descriptor::Class::Dynamic);
    };
    project(wq);
    project(wk);
    project(wv);
    require(!speculative || M == 2 || M == 4);
    const bool fused_step = M == 1 || speculative;
    const auto &beta = dense.at(base + "w_beta.weight");
    const auto &decay = dense.at(base + "w_decay.weight");
    // Keep block-major offsets stable. The fused path computes these two
    // projections in registers and never reads their reserved output rows.
    float *pb = at(H * R), *pd = at(H);
    if (fused_step) {
      require(beta.rows == H * R && decay.rows == H && beta.cols == D &&
              decay.cols == D && dense_jobs.empty());
    } else {
      push_dense(beta, src, pb);
      push_dense(decay, src, pd);
    }
    project(wo_gate);
    if (!per_matrix)
      submit_exl3(0, int(M), wq.rate, key);
    if (!fused_step)
      submit_dense(0, int(M), key + 2);
    else if (kernel_bytes_enabled())
      std::fprintf(stderr,
                   "[native-bytes] dev=0 kind=dense jobs=2 path=1 bytes=%zu\n",
                   size_t(H * (R + 1)) * D * sizeof(BF));
    const int total = D + R * D + R * H * V + H * R + H + H * V;
    require(offset == int(M) * total);
    // Speculative rows stage their convolution history per candidate so a
    // rejected suffix can be dropped; prefill and Plain decode advance the
    // live bank directly. Row m reads the bank after m rows and writes the one
    // after m+1, so a commit only moves conv_live.
    constexpr int width = Conv4::width;
    constexpr size_t bank = history_size;
    // A non-speculative chunk shares one bank, so its rows have no history
    // dependency and all of them prepare in one launch. The bank moves once,
    // after the launch, from the chunk's own rows.
    const bool chunked = M > 1 && !speculative;
    if (chunked) {
      auto *b = conv_banks + size_t(conv_live) * bank +
                size_t(layer) * 3 * width;
      gdp_prepare<true><<<live, 512, 0, 0>>>(
          out, gdp_meta + size_t(layer) * meta_stride, b, b, tokens, 0,
          int(M));
      if constexpr (M >= 16) {
        // Each column stays in registers across the chunk. The packed
        // metadata ends with the same gain vector as GdpParams. Save the
        // convolution tail from the still-live projections during norm.
        static_assert(sizeof(GdpParams) == meta_stride * sizeof(float));
        static_assert(offsetof(GdpParams, gain) ==
                      (meta_stride - H * V) * sizeof(float));
        auto *params = reinterpret_cast<const GdpParams *>(
            gdp_meta + size_t(layer) * meta_stride);
        auto *st =
            state + size_t(live_slot) * state_size + size_t(layer) * stride;
        const int split = edit_at - position;
        if (split > 0 && split < live) {
          require(split >= 3 && edit_device);
          gdp_checkpoint<<<H * V / 8, 128>>>(
              tokens, st, gdp_out, live, split, edit_device + size_t(layer) * stride,
              out, int(M), edit_device + state_size + size_t(layer) * 3 * width);
        } else if (live == int(M)) {
          gdp_chunk<M><<<H * V / 8, 128>>>(tokens, st, gdp_out);
        } else {
          gdp_tail<<<H * V / 8, 128>>>(tokens, st, gdp_out, live);
        }
        HIP(hipGetLastError());
        if (live == int(M))
          gdp_norm<M><<<M * H, V>>>(gdp_out, params, out, b);
        else
          gdp_norm<<<live * H, V>>>(gdp_out, params);
        HIP(hipGetLastError());
      }
      if (M < 16 || live != int(M))
        gdp_shift<<<1, 512, 0, 0>>>(out, b, int(M), live);
    }
    if (fused_step) {
      if constexpr (M == 1 || M == 2 || M == 4) {
        // Plain decode advances its current history/state in place, even
        // with an MTP cache. Verify must publish every candidate bank.
        constexpr int slots = M == 1 ? 1 : banks;
        if constexpr (M > 1)
          require(state_banks == slots);
        auto *hist = conv_banks + size_t(layer) * 3 * width;
        auto *st = state + size_t(layer) * stride;
        gdp_step<M, slots><<<H, 1024>>>(
            out, gdp_meta + size_t(layer) * meta_stride,
            hist + (M == 1 ? size_t(conv_live) * bank : 0),
            st + (M == 1 ? size_t(live_slot) * state_size : 0), gdp_out,
            M == 1 ? 0 : conv_live, M == 1 ? 0 : live_slot, src, beta.p, decay.p);
        HIP(hipGetLastError());
      }
    } else if (M < 16) {
      require(chunked);
      auto *st = state + size_t(live_slot) * state_size + size_t(layer) * stride;
      for (int m = 0; m < live; m++) {
        recurrent<<<H, 1024>>>(tokens + m, st, st, gdp_out + size_t(m) * H * V);
        HIP(hipGetLastError());
      }
    }
    if (live < int(M))
      HIP(hipMemsetAsync(gdp_out + live * H * V, 0,
                         (M - live) * H * V * sizeof(float), 0));
    push_exl3(wo, gdp_out, out);
    submit_exl3(0, int(M), wo.rate, key + 1);
    HIP(hipGetLastError());
  }

  // Long-context attention: the query/key/value projections are already in
  // `qkv`, so this adds the indexer pass, the exact top-k and the gathered MQA
  // reduction. It keeps the short path's `qkv` layout and writes the same
  // `mqa_out` rows the caller consumes.
  void long_attention_dev(const std::string &base, const float *src, int layer,
                          int pos, int rows, float *qkv, float *mqa_out,
                          uint32_t key, bool prefill, int pitch) {
    auto &cache = long_buf.cache;
    // The draft has separate storage. Never form a pointer past layer seven.
    size_t offset = layer == 8 ? 0 : size_t(layer) * limit;
    if (cache.keys)
      long_attention_impl(
          base, src, layer, pos, rows, qkv, mqa_out, key, prefill, pitch,
          cache.keys + (long_buf.shards.cut && layer != 8
                            ? size_t(layer) * long_buf.shards.cut
                            : offset),
          cache.values + offset);
    else
      long_attention_impl(base, src, layer, pos, rows, qkv, mqa_out, key,
                          prefill, pitch, cache.rows + offset,
                          cache.rows + offset);
  }

  template <class Key, class KV>
  void long_attention_impl(const std::string &base, const float *src, int layer,
                           int pos, int rows, float *qkv, float *mqa_out,
                           uint32_t key, bool prefill, int pitch, Key *cache,
                           KV *values) {
    const bool draft = layer == 8;
    require(!draft || long_buf.draft_rows);
    const auto b = base + "indexer.";
    const bool select = pos + rows > dsa::top;
    const float *nrm = long_buf.norm + size_t(layer) * DsaLong::norm_stride;
    // The indexer key is a separate 128-wide projection of the same hidden
    // row; normalise it before packing the cache key.
    push_dense(b + "wk.weight", src, long_buf.key_raw);
    submit_dense(0, pitch, key);
    layernorm_rows<<<rows, 256, 0, 0>>>(long_buf.key_norm, nrm + 2 * D,
                                         nrm + 2 * D + 128, long_buf.key_raw,
                                         128, 128);
    if (draft)
      pack_key_rows_t<DraftRow><<<rows, 128, 0, 0>>>(
          long_buf.draft_rows + pos, long_buf.key_norm);
    else {
      auto &shards = long_buf.shards;
      int here = shards.cut ? std::clamp(shards.cut - pos, 0, rows) : rows;
      if (here)
        pack_key_rows_t<Key><<<here, 128, 0, 0>>>(cache + pos, long_buf.key_norm);
      if (here < rows) {
        static_assert(chunk * sizeof(Index8) <=
                      Device::chunk * dsa::top * 16 * sizeof(float));
        auto packed = reinterpret_cast<Index8 *>(long_buf.selected);
        pack_key_rows_t<<<rows - here, 128, 0, 0>>>(
            packed, long_buf.key_norm + here * 128);
        HIP(hipGetLastError());
        shards.append(layer, pos + here - shards.cut, packed, rows - here);
      }
    }
    // Only rows whose causal prefix can exceed top-k need the indexer queries
    // and scores; the earlier rows still get ids 0..n-1 from choose.
    if (select) {
      layernorm_rows<<<pitch, 256, 0, 0>>>(long_buf.z, nrm, nrm + D, src,
                                           D, D);
      push_dense(b + "wq_b.weight", long_buf.z, long_buf.q_raw);
      push_dense(b + "weights_proj.weight", src, long_buf.mix_raw);
      submit_dense(0, pitch, key + 1);
      pack_queries<<<dim3(4, rows), 128, 0, 0>>>(
          long_buf.queries, long_buf.q_raw, long_buf.mix_raw);
    }
    if (draft)
      store_draft_kv<<<rows, 256, 0, 0>>>(long_buf.draft_rows, pos, qkv,
                                          rows * 4096, rows * 4352);
    else
      store_kv_rows<<<rows, 128, 0, 0>>>(
          values, qkv, pitch, pos);
    // The score and selected-row buffers are chunk-sized, so a prefill block is
    // reduced in the same 16-row groups the short path uses. The stream keeps
    // each group's choose/gather/MQA ordered.
    for (int g = 0; g < rows; g += Device::chunk) {
      const int r = std::min<int>(Device::chunk, rows - g);
      const int p = pos + g;
      // DraftRow stores float KV but uses the same packed indexer keys.
      // Its ranking pass can share the tiled path before full-range radix.
      bool distributed =
          !draft && long_buf.shards.cut && p + r > long_buf.shards.cut;
      const auto &dc = long_buf.cfg;
      const bool bounded = select && prefill && !draft && !distributed &&
                           r == 16 && p + 1 >= 32768 && !dc.stream &&
                           !dc.fp8_fusion && !dc.gvr &&
                           dc.selector == dsa::Selector::Plus;
      if (bounded) {
        dsa::dosa::select16(long_buf.queries + g, cache, long_buf.scores,
                            p + 1, limit, long_buf.dosa_work, long_buf.ids,
                            reinterpret_cast<dsa::Sieve *>(long_buf.selected),
                            nullptr);
        HIP(hipGetLastError());
      } else if (distributed) {
        long_buf.shards.select(
            layer, long_buf.queries + g,
            long_buf.cache.keys + size_t(layer) * long_buf.shards.cut, p + 1, r,
            long_buf.scores, long_buf.ids, long_buf.selected);
      } else if (select && !draft && long_buf.cfg.stream) {
        HIP(hipMemsetAsync(long_buf.count, 0, r * sizeof(unsigned)));
        const int ns = dsa::batch_samples(p, r);
        rank_keys_sample<<<dim3((ns + 3) / 4, r), 128, 0, 0>>>(
            long_buf.queries + g, cache, long_buf.sample, dsa::gvr_sample_max,
            p + 1, dsa::gvr::sample_default);
        gvr_estimate_sample<<<r, 256, 0, 0>>>(
            long_buf.sample, dsa::gvr_sample_max, p + 1, dsa::top,
            dsa::gvr::sample_default, long_buf.threshold);
        rank_keys_stream<<<dim3((p + r + 3) / 4, r), 128, 0, 0>>>(
            long_buf.queries + g, cache, long_buf.cand_keys, long_buf.cand_ids,
            long_buf.count, long_buf.threshold, limit, p + 1,
            dsa::gvr::cap_default);
      } else if (select && long_buf.cfg.selector == dsa::Selector::Plus &&
                 (p + 1 > dsa::local_keys ||
                  (!prefill && r <= 4 && p + 1 >= 8192))) {
        // Decode and small verify batches amortize query unpack sooner.
        auto rank = [&](auto *keys) {
          dsa::dosa::rank_long(long_buf.queries + g, keys, long_buf.scores,
                               limit, p + 1, r, long_buf.dosa_work);
        };
        if (draft)
          rank(long_buf.draft_rows);
        else
          rank(cache);
      } else if (select && !draft) {
        dsa::dosa::rank(long_buf.cfg.for_pass(prefill), long_buf.queries + g,
                        cache, long_buf.scores, limit, p + 1, r,
                        long_buf.dosa_work);
      } else if (select) {
        rank_keys_draft<<<dim3((p + r + 3) / 4, r), 128, 0, 0>>>(
            long_buf.queries + g, long_buf.draft_rows, long_buf.scores, limit,
            p + 1);
      }
      if (!distributed && !bounded) {
        if (!draft && long_buf.cfg.stream) {
          // Fills 0..len-1 itself while the prefix still fits the top-k.
          stream_finalize(long_buf.queries + g, cache, long_buf.scores,
                          long_buf.cand_keys, long_buf.cand_ids, long_buf.count,
                          long_buf.ids, limit, p + 1, dsa::gvr::cap_default, r);
        } else if (select && !draft && long_buf.cfg.use_gvr(p + 1)) {
          dsa::radix_launcher(long_buf.cfg.radix)(
              long_buf.scores, limit, p + 1, r, long_buf.ids,
              long_buf.cand_keys, long_buf.threshold, long_buf.count, nullptr);
        } else {
          // The gather buffer is idle until selection finishes on this
          // stream. Fused FP8 attention has a smaller scratch layout.
          static_assert(sizeof(dsa::Sieve) <=
                        dsa::attention_bytes(1, dsa::top, {}));
          const auto &cfg = long_buf.cfg;
          dsa::Sieve *work = nullptr;
          if (!draft && !cfg.fp8_fusion && !cfg.gvr && !cfg.stream &&
              cfg.selector == dsa::Selector::Plus)
            work = reinterpret_cast<dsa::Sieve *>(long_buf.selected);
          dsa::choose_causal(long_buf.scores, p + 1, long_buf.ids, limit, r,
                             nullptr, work);
          HIP(hipGetLastError());
        }
      }
      // Sharing each key across heads also pays for a single long-context
      // query. Tiny prefixes and explicit alternate modes keep their paths.
      if (((prefill && r >= 16) || p + 1 >= 256) && !draft && !distributed &&
          !long_buf.cfg.fp8_fusion && !short_mqa_parallel_enabled() &&
          !short_mqa_f64()) {
        selected_prefill(qkv + size_t(g) * 4096, values, long_buf.ids, p + 1,
                         mqa_out + size_t(g) * 4096, r, long_buf.selected);
        continue;
      }
      if (!long_buf.cfg.fp8_fusion) {
        dim3 grid(std::min(p + r, dsa::top), r);
        if (draft)
          gather_draft<<<grid, 512, 0, 0>>>(long_buf.draft_rows, long_buf.ids,
                                            long_buf.selected, p + 1);
        else if (prefill && r >= 16)
          gather_kv_prefill<<<grid, 128>>>(values, long_buf.ids,
                                           long_buf.selected, p + 1);
        else
          gather_kv<<<grid, 512, 0, 0>>>(values, long_buf.ids,
                                         long_buf.selected, p + 1);
      }
      if (draft && !long_buf.cfg.fp8_fusion && r == 1 && p + 1 >= 256 &&
          !short_mqa_parallel_enabled() && !short_mqa_f64()) {
        // The gathered row is an interleaved float KV prefix. Selection
        // has consumed the index scores, so they can hold the head logits.
        static_assert(Device::chunk >= dsa::heads);
        contiguous_mqa(qkv + size_t(g) * 4096, long_buf.selected,
                       std::min(p + 1, dsa::top), mqa_out + size_t(g) * 4096,
                       1, long_buf.scores);
      } else if (draft && long_buf.cfg.fp8_fusion)
        short_mqa_draft_launch(qkv + size_t(g) * 4096, long_buf.draft_rows,
                               long_buf.ids, p + 1, mqa_out + size_t(g) * 4096,
                               r);
      else if (!draft && long_buf.cfg.fp8_fusion)
        short_mqa_fp8_launch(qkv + size_t(g) * 4096, values, long_buf.ids,
                             p + 1, mqa_out + size_t(g) * 4096, r,
                             long_buf.selected);
      else
        short_mqa_launch(qkv + size_t(g) * 4096, long_buf.selected, p + 1,
                         mqa_out + size_t(g) * 4096, dsa::top * 512, r);
    }
    HIP(hipGetLastError());
  }

  template <size_t M>
  void attention_dev(const std::string &base, const float *src, int layer,
                     int pos, uint32_t key, bool fp8 = true,
                     bool prefill = false, int live = int(M)) {
    auto &wq = mats.at(base + "wq");
    auto &wk = mats.at(base + "wk");
    auto &wv = mats.at(base + "wv");
    auto &wo = mats.at(base + "wo");
    require(wq.rows == 4096 && wk.rows == 256 && wv.rows == 256 &&
            wo.rows == D && wo.cols == 4096);
    require(wq.rate == wk.rate && wq.rate == wv.rate && wq.cols == D &&
            wk.cols == D && wv.cols == D);
    use(0);
    push_exl3(wq, src, out);
    push_exl3(wk, src, out + size_t(M) * 4096);
    push_exl3(wv, src, out + size_t(M) * 4352);
    submit_exl3(0, int(M), wq.rate, key + 0);
    // The three projections are one block-major buffer, so the query rows are
    // already contiguous and K/V follow after them: the KV row is quantised and
    // written in place and the queries feed short_mqa straight out of `out`.
    if (long_ctx) {
      long_attention_dev(base, src, layer, pos, live, out, mqa, key, prefill,
                         int(M));
    } else {
      auto kv = cache + size_t(layer) * dsa::top * 512;
      kv_store<<<live, 128, 0, 0>>>(out, kv, int(M), pos, 4096, fp8);
      // The primary staging buffer is only used later by the host-routed
      // combine, on this same stream. Each tile consumes its scores before
      // the next tile writes them. The peer stream has its own stage.
      static_assert(Device::chunk * dsa::heads * dsa::top <= cap_in);
      if (pos + live >= 256 && !short_mqa_parallel_enabled() &&
          !short_mqa_f64())
        contiguous_mqa(out, kv, pos + 1, mqa, live, stage[0]);
      else
        short_mqa_launch(out, kv, pos + 1, mqa, 0, live);
    }
    if (live < int(M))
      HIP(hipMemsetAsync(mqa + live * 4096, 0,
                         (M - live) * 4096 * sizeof(float), 0));
    push_exl3(wo, mqa, out);
    submit_exl3(0, int(M), wo.rate, key + 1);
    HIP(hipGetLastError());
  }

  // Shared expert or dense FFN: the hidden activation stays on the device
  // between the two trellis passes.
  template <size_t M> void ffn_dev(const std::string &mlp, const float *src,
                                   uint32_t key) {
    auto &w1 = mats.at(mlp + "w1");
    auto &w2 = mats.at(mlp + "w2");
    require(w1.cols == D && w2.rows == D && w2.cols == w1.rows);
    use(0);
    const bool link = (M == 1 || M == 2 || M == 4) && !fuse_mode() &&
                      !desc_fuse_forced_ && w1.rate == 12 && w2.rate == 12 &&
                      w1.rows / 128 <= ticket_tiles && D / 128 <= ticket_tiles;
    constexpr auto fixed = descriptor::Class::Immutable;
    push_exl3(w1, src, act);
    submit_exl3(0, int(M), w1.rate, key, fixed, false,
                link ? Exl3Ffn{Exl3Step::Up, w2.suh} : Exl3Ffn{});
    if (!link) {
      int n = int(M) * w1.rows;
      exl3_activate<<<(n + 255) / 256, 256, 0, 0>>>(act, n);
    }
    push_exl3(w2, act, out);
    submit_exl3(0, int(M), w2.rate, key + 1, fixed, false,
                link ? Exl3Ffn{Exl3Step::Down} : Exl3Ffn{});
    HIP(hipGetLastError());
  }

  // Routed experts: the router and the latent projection read the shortcut,
  // each selected expert maps the latent vector and the sum is restored to D.
  // The two halves straddle the shared expert so the router pass overlaps it.
  struct Route {
    int live = 1; // a draft row, or the actual token count set by forward
    std::array<std::array<Choice, A>, chunk> choices{};
    std::array<std::array<int, A>, chunk> devs{};
    Vec z;
    bool peer_latent = false;
    bool compact = false; // download starts with M * A choices, not logits
    bool used[2] = {false, false};
    bool split = false;
    // >= 0 when uka-hcp published this layer's plan on the device.
    int hcp_group = -1;
    // The epoch the plan was reserved under, so the finish half addresses the
    // same ring slot and mailbox slot without recomputing them.
    unsigned hcp_epoch = 0;
  };

  // ---- uka-hcp: probe, plan, dispatch -------------------------------------
  // Inspired by Shelf's GPU-MCU (kusuriya-labs): the idea that the device can
  // own its own dispatch instead of asking the CPU. uka only takes the piece its
  // decode loop still needed, the MoE router, and keeps its own kernels,
  // placement and transport.
  //
  // A peer copy on this platform can return success and move nothing, so the
  // probe compares the payload byte for byte in both directions and admission
  // fails closed.
  bool hcp_peer_copy(int from, int to) {
    const size_t bytes = 8192;
    void *a = nullptr, *b = nullptr;
    use(from);
    HIP(hipMalloc(&a, bytes));
    HIP(hipMemsetAsync(a, 0x5a, bytes, stream_of(from)));
    sync(from);
    use(to);
    HIP(hipMalloc(&b, bytes));
    HIP(hipMemsetAsync(b, 0, bytes, stream_of(to)));
    sync(to);
    use(from);
    hipError_t rc = hipMemcpyPeerAsync(b, gpu_id(to), a, gpu_id(from), bytes,
                                       stream_of(from));
    sync(from);
    sync(to);
    std::vector<unsigned char> h(bytes, 0);
    if (!rc) {
      use(to);
      HIP(hipMemcpy(h.data(), b, bytes, hipMemcpyDeviceToHost));
    }
    bool ok = !rc;
    for (size_t i = 0; i < bytes; i++)
      ok = ok && h[i] == 0x5a;
    use(from);
    HIP(hipFree(a));
    use(to);
    HIP(hipFree(b));
    return ok;
  }
  int gpu_id(int dev) const { return gpu[dev].id; }

  // Build the per-group expert tables both cards read, the ring, the plan
  // mailbox and the transfer staging. Called once, after the weights are
  // placed, so a dispatch never touches the host.
  void hcp_init() {
    if (!hcp::wants_dispatch(hcp_mode) && hcp_mode != hcp::Mode::Probe)
      return;
    hcp::Caps caps;
    caps.devices = 2;
    for (int d = 0; d < 2; d++) {
      hipDeviceProp_t prop{};
      HIP(hipGetDeviceProperties(&prop, gpu[d].id));
      std::string arch = prop.gcnArchName;
      (d ? caps.igpu : caps.r9700) = d ? arch.starts_with("gfx1151")
                                       : arch.starts_with("gfx1201");
      // The two cards are not symmetric: the 8060S has fewer WGP and draws on
      // the shared UMA pool, so the control kernel's occupancy and the scratch
      // budget are recorded per card instead of being inferred from the R9700.
      std::cout << "hcp_probe d" << d << " arch=" << arch
                << " cu=" << prop.multiProcessorCount
                << " wgp=" << prop.multiProcessorCount / 2
                << " wave=" << prop.warpSize << " vram_GiB=" << std::fixed
                << std::setprecision(1)
                << double(prop.totalGlobalMem) / double(size_t(1) << 30)
                << std::defaultfloat << std::setprecision(6) << std::endl;
    }
    const int groups = int(experts.size());
    caps.dual_moe = dual_moe && experts_uma.size() == experts.size();
    // Asymmetric admission. Without the 8060S copy the card still holds every
    // cold expert, and the placement rule only sends a hot job there when a
    // four row block splits the hot set, which is what needs the copy. A Plain
    // row is therefore admissible on the cold set alone.
    caps.asym = !caps.dual_moe && experts_uma.empty() && groups > 0;
    // A batch is one launch per pass, so the experts a pass can reach have to
    // share a trellis rate. The R9700 only ever runs the hot set, which is
    // loaded; the 8060S runs either its complete copy or the cold set.
    caps.uniform_rate = true;
    hcp_rate.assign(size_t(groups), {0, 0});
    hcp_rate_uma.assign(size_t(groups), {0, 0});
    int idx0 = 0;
    for (auto &[base, group] : experts) {
      require(int(group.size()) == E);
      auto &uma = caps.dual_moe ? experts_uma.at(base) : group;
      auto &hot = hot_set.at(base);
      std::array<int, 2> hot_rate{-1, -1}, uma_rate{-1, -1};
      for (int id = 0; id < E; id++) {
        auto &u = uma[size_t(id)];
        for (int p = 0; p < 2; p++) {
          uma_rate[size_t(p)] = uma_rate[size_t(p)] < 0 ? u[size_t(p)].rate
                                                        : uma_rate[size_t(p)];
          caps.uniform_rate =
              caps.uniform_rate && u[size_t(p)].rate == uma_rate[size_t(p)];
        }
        if (!hot[size_t(id)])
          continue;
        auto &a = group[size_t(id)];
        for (int p = 0; p < 2; p++) {
          hot_rate[size_t(p)] = hot_rate[size_t(p)] < 0 ? a[size_t(p)].rate
                                                        : hot_rate[size_t(p)];
          caps.uniform_rate =
              caps.uniform_rate && a[size_t(p)].rate == hot_rate[size_t(p)];
        }
      }
      // A group whose experts are all cold never runs on the R9700; the rate is
      // then only needed to instantiate the launch.
      hcp_rate[size_t(idx0)] = {hot_rate[0] < 0 ? uma_rate[0] : hot_rate[0],
                                hot_rate[1] < 0 ? uma_rate[1] : hot_rate[1]};
      hcp_rate_uma[size_t(idx0)] = uma_rate;
      idx0++;
    }
    // Both cards have to be able to run any routed expert, and the copies have
    // to be usable in both directions: the 8060S needs the router input and the
    // R9700 needs the expert outputs back.
    use(0);
    (void)hipDeviceEnablePeerAccess(gpu[1].id, 0);
    use(1);
    (void)hipDeviceEnablePeerAccess(gpu[0].id, 0);
    use(0);
    caps.copy_to_igpu = hcp_peer_copy(0, 1);
    caps.copy_to_dgpu = hcp_peer_copy(1, 0);
    // The dispatch scratch is sized from the model dimensions, so the budget is
    // checked against what the cards actually have left instead of a fixed
    // ceiling: the workspace also has to leave room for the host path's own
    // growth and for the 31 GiB limit the R9700 is held to.
    const int jobs = hcp_jobs_max;
    const int rawmax = std::max(splits_of(F) * F, splits_of(L) * L);
    const size_t scratch = size_t(jobs) * F * sizeof(float) +
                           size_t(jobs) * size_t(rawmax) * sizeof(float) +
                           size_t(jobs) * sizeof(Exl3Job) +
                           hcp_ring.slots() * sizeof(HcpRecord) +
                           hcp_ring.slots() * sizeof(HcpMailbox) * 2;
    const size_t margin = size_t(512) << 20;
    caps.workspace = scratch <= (size_t(64) << 20);
    for (int d = 0; d < 2 && caps.workspace; d++) {
      use(d);
      const size_t free_bytes = gpu[d].sample();
      caps.workspace = free_bytes > scratch + margin;
      if (!d)
        caps.workspace = caps.workspace && gpu[0].peak + scratch <= 31 * GiB;
    }
    use(0);
    if (!hcp::wants_dispatch(hcp_mode)) {
      // `probe` measures and then behaves exactly like `off`, so the report can
      // quote what this machine actually allows.
      hcp_sup.emplace(hcp_mode, caps);
      std::cout << "hcp=" << hcp_sup->status() << " to_igpu=" << caps.copy_to_igpu
                << " to_dgpu=" << caps.copy_to_dgpu
                << " dual_moe=" << caps.dual_moe << " asym=" << caps.asym
                << " uniform_rate=" << caps.uniform_rate
                << " workspace=" << caps.workspace << std::endl;
      return;
    }
    if (!caps.admissible()) {
      hcp_sup.emplace(hcp_mode, caps);
      std::cout << "hcp=" << hcp_sup->status() << std::endl;
      return;
    }
    // Route selection and transfer backend are switchable so both control
    // paths and both transports can be measured on the same build.
    if (const char *e = std::getenv("UKA_HCP_ROUTE"))
      hcp_mbox_route = std::string(e) != "both";
    // R4.2: a card that reads the plan from the mailbox needs only the latent
    // rows, so the logits half of the projection is dead weight. The switch
    // keeps the full payload available so the reduction can be A/B'd on the
    // same control path (UKA_HCP_LATENT=0 forces the old copy).
    if (const char *e = std::getenv("UKA_HCP_LATENT"))
      hcp_latent_only = std::atoi(e) != 0;
    if (const char *e = std::getenv("UKA_HCP_TRANSFER")) {
      const std::string v = e;
      hcp_transfer = v == "staged" ? 1 : v == "peer" ? 0 : 2;
    }
    hcp_cold.assign(size_t(groups), 0);
    const size_t n = static_cast<size_t>(groups);
    std::vector<HcpExpert> e0(n * E * 2), e1(n * E * 2);
    std::vector<unsigned char> hot0(n * E), hot1(n * E);
    std::vector<float> bias(n * E);
    int idx = 0;
    for (auto &[base, group] : experts) {
      hcp_index[base] = idx;
      // The second card's table is either its complete copy or the cold set it
      // already holds.
      auto &uma = caps.dual_moe ? experts_uma.at(base) : group;
      auto &hot = hot_set.at(base);
      auto &b = vectors.at(base + "router_biases");
      require(int(b.size()) == E);
      for (int id = 0; id < E; id++) {
        auto &a = group[size_t(id)];
        auto &u = uma[size_t(id)];
        const bool resident = hot[size_t(id)];
        // A cold expert is not resident on the R9700 and is never selected
        // there, so its descriptor keeps only the shape.
        require(u[0].rows == F && u[0].cols == L && u[1].rows == L &&
                u[1].cols == F);
        if (resident)
          require(a[0].rows == F && a[0].cols == L && a[1].rows == L &&
                  a[1].cols == F);
        const size_t at = (size_t(idx) * E + size_t(id)) * 2;
        e0[at] = resident ? HcpExpert{a[0].trellis, a[0].suh, a[0].svh, a[0].rows,
                                      a[0].cols}
                          : HcpExpert{nullptr, nullptr, nullptr, F, L};
        e0[at + 1] = resident
                         ? HcpExpert{a[1].trellis, a[1].suh, a[1].svh, a[1].rows,
                                     a[1].cols}
                         : HcpExpert{nullptr, nullptr, nullptr, L, F};
        e1[at] = {u[0].trellis, u[0].suh, u[0].svh, u[0].rows, u[0].cols};
        e1[at + 1] = {u[1].trellis, u[1].suh, u[1].svh, u[1].rows, u[1].cols};
        hot0[size_t(idx) * E + id] = resident ? 1 : 0;
        hot1[size_t(idx) * E + id] = hot0[size_t(idx) * E + id];
        bias[size_t(idx) * E + id] = b[size_t(id)];
        hcp_cold[size_t(idx)] |= hot[size_t(id)] ? 0 : 1;
      }
      idx++;
    }
    for (int d = 0; d < 2; d++) {
      use(d);
      HIP(hipMalloc(&hcp_expert_dev[d], e0.size() * sizeof(HcpExpert)));
      HIP(hipMalloc(&hcp_group_dev[d], size_t(groups) * sizeof(HcpGroup)));
      HIP(hipMalloc(&hcp_bias_dev[d], bias.size() * sizeof(float)));
      HIP(hipMalloc(&hcp_hot_dev[d], size_t(groups) * E));
      HIP(hipMemcpy(hcp_expert_dev[d], d ? e1.data() : e0.data(),
                    e0.size() * sizeof(HcpExpert), hipMemcpyHostToDevice));
      HIP(hipMemcpy(hcp_bias_dev[d], bias.data(), bias.size() * sizeof(float),
                    hipMemcpyHostToDevice));
      HIP(hipMemcpy(hcp_hot_dev[d], d ? hot1.data() : hot0.data(),
                    size_t(groups) * E, hipMemcpyHostToDevice));
      HIP(hipMalloc(&hcp_ids[d], size_t(chunk) * A * sizeof(int)));
      HIP(hipMalloc(&hcp_w[d], size_t(chunk) * A * sizeof(float)));
      HIP(hipMalloc(&hcp_mask[d], size_t(chunk) * A));
      HIP(hipMalloc(&hcp_rowfault[d], hcp_rows_max * sizeof(unsigned)));
      HIP(hipMemset(hcp_rowfault[d], 0, hcp_rows_max * sizeof(unsigned)));
      HIP(hipMalloc(&hcp_mbox[d], hcp_ring.slots() * sizeof(HcpMailbox)));
      HIP(hipMemset(hcp_mbox[d], 0, hcp_ring.slots() * sizeof(HcpMailbox)));
      std::vector<HcpGroup> gd(static_cast<size_t>(groups));
      for (int i = 0; i < groups; i++)
        gd[size_t(i)] = HcpGroup{hcp_expert_dev[d] + size_t(i) * E * 2,
                                 hcp_bias_dev[d] + size_t(i) * E,
                                 hcp_hot_dev[d] + size_t(i) * E};
      HIP(hipMemcpy(hcp_group_dev[d], gd.data(), size_t(groups) * sizeof(HcpGroup),
                    hipMemcpyHostToDevice));
    }
    use(1);
    HIP(hipMalloc(&hcp_proj1, size_t(chunk) * (E + L) * sizeof(float)));
    use(0);
    HIP(hipMalloc(&hcp_eout1, size_t(chunk) * A * L * sizeof(float)));
    // The 8060S's fault words come home with the expert output, so one wait
    // covers both payloads.
    HIP(hipMalloc(&hcp_fault_dev, 2 * hcp_rows_max * sizeof(unsigned)));
    HIP(hipMemset(hcp_fault_dev, 0, 2 * hcp_rows_max * sizeof(unsigned)));
    HIP(hipMalloc(&hcp_ring_dev, hcp_ring.slots() * sizeof(HcpRecord)));
    // The first lap is numbered from slots, so slot i has to start out holding
    // epoch i: then a slot's "one lap ago" epoch is exactly what a device
    // writes there and a slot that was never retired still looks consistent.
    std::vector<HcpRecord> ring_init(hcp_ring.slots());
    for (size_t i = 0; i < ring_init.size(); i++)
      ring_init[i].epoch = unsigned(i);
    HIP(hipMemcpy(hcp_ring_dev, ring_init.data(),
                  ring_init.size() * sizeof(HcpRecord), hipMemcpyHostToDevice));
    HIP(hipHostMalloc(&hcp_rec_pin, hcp_ring.slots() * sizeof(HcpRecord)));
    std::memset(hcp_rec_pin, 0, hcp_ring.slots() * sizeof(HcpRecord));
    HIP(hipHostMalloc(&hcp_fault_pin, 2 * hcp_rows_max * sizeof(unsigned)));
    std::memset(hcp_fault_pin, 0, 2 * hcp_rows_max * sizeof(unsigned));
    // One staging buffer per ring slot and direction: the staged backend must
    // never have a copy in flight land in a buffer the next layer overwrote.
    const size_t proj_slot = size_t(hcp_rows_max) * (E + L);
    const size_t eout_slot = size_t(hcp_rows_max) * A * L;
    HIP(hipHostMalloc(&hcp_stage_proj,
                      hcp_ring.slots() * proj_slot * sizeof(float)));
    HIP(hipHostMalloc(&hcp_stage_eout,
                      hcp_ring.slots() * eout_slot * sizeof(float)));
#ifdef UKA_NATIVE_PROCESS
    if (hcp_mbox_route && !std::getenv("UKA_HCP_TRANSFER") &&
        !std::getenv("UKA_HCP_LATENT") && !std::getenv("UKA_MOE_DUMP")) {
      HIP(hipHostMalloc(&hcp_shared, hcp_ring.slots() * sizeof(HcpMailbox)));
      bool shared = true;
      for (int d = 0; d < 2; d++) {
        use(d);
        for (void *ptr : {static_cast<void *>(hcp_shared),
                          static_cast<void *>(hcp_stage_proj),
                          static_cast<void *>(hcp_stage_eout),
                          static_cast<void *>(hcp_fault_pin)}) {
          void *mapped = nullptr;
          if (hipHostGetDevicePointer(&mapped, ptr, 0) != hipSuccess ||
              mapped != ptr)
            shared = false;
        }
      }
      use(0);
      if (!shared) {
        HIP(hipHostFree(hcp_shared));
        hcp_shared = nullptr;
      }
    }
#endif
    HIP(hipStreamCreateWithFlags(&hcp_copy, hipStreamNonBlocking));
#ifndef UKA_NATIVE_PROCESS
    HIP(hipEventCreateWithFlags(&hcp_latent_ready, hipEventDisableTiming));
#endif
    // An event belongs to the device it was created on and can only be
    // recorded there, though either stream may wait on it. The two forward
    // signals are the R9700's, the return signal is the 8060S's. One set per
    // ring slot, so a slot's events are only reused after the host validated
    // the record that owns them.
    for (int k = 0; k < 2; k++)
      for (int i = 0; i < hcp_events; i++)
        HIP(hipEventCreateWithFlags(&hcp_ev[k][i], hipEventDisableTiming));
    use(1);
    for (int i = 0; i < hcp_events; i++)
      HIP(hipEventCreateWithFlags(&hcp_ev[2][i], hipEventDisableTiming));
    use(0);
    // The dispatch scratch is allocated once, so a plan never has to resize a
    // buffer while a queued batch still points into it.
    for (int d = 0; d < 2; d++) {
      use(d);
      HIP(hipMalloc(&hcp_xh[d], size_t(jobs) * F * sizeof(float)));
      HIP(hipMalloc(&hcp_raw[d],
                    size_t(jobs) * size_t(rawmax) * sizeof(float)));
      HIP(hipMalloc(&hcp_jobs[d], size_t(jobs) * sizeof(Exl3Job)));
      HIP(hipMalloc(&hcp_tickets[d],
                    size_t(2) * jobs * ticket_tiles * sizeof(unsigned)));
      HIP(hipMemset(hcp_tickets[d], 0,
                    size_t(2) * jobs * ticket_tiles * sizeof(unsigned)));
      // Diagnostic ring: one counter per router run, zeroed once here so a
      // layer never pays for a clear and the join happens after the run.
      if (kernel_bytes_enabled()) {
        HIP(hipMalloc(&hcp_owned[d], hcp_owned_slots * sizeof(unsigned)));
        HIP(hipMemset(hcp_owned[d], 0, hcp_owned_slots * sizeof(unsigned)));
      }
    }
    use(0);
    hcp_sup.emplace(hcp_mode, caps);
    hcp_ready = hcp_sup->active();
    const char *transfer = hcp_transfer == 0 ? "peer"
                           : hcp_transfer == 1 ? "staged"
                                               : "auto";
    std::cout << "hcp=" << hcp_sup->status() << " ring=" << hcp_ring.slots()
              << " groups=" << groups << " stride=" << dual_stride
              << " route=" << (hcp_mbox_route ? "mailbox" : "both")
              << " transfer=" << (hcp_shared ? "mapped" : transfer)
              << std::endl;
  }

  void hcp_release() {
    if (!hcp_sup && !hcp_ready)
      return;
    use(0);
    if (head_hi)
      HIP(hipFree(head_hi));
    if (head_replica) {
      for (auto &ev : head_events) {
        HIP(hipEventDestroy(ev.ready));
        HIP(hipEventDestroy(ev.copied));
      }
      use(1);
      for (auto &ev : head_events)
        HIP(hipEventDestroy(ev.returned));
      HIP(hipFree(head_replica));
      use(0);
    }
    if (hcp_copy)
      HIP(hipStreamDestroy(hcp_copy));
#ifndef UKA_NATIVE_PROCESS
    if (hcp_latent_ready)
      HIP(hipEventDestroy(hcp_latent_ready));
#endif
    for (int k = 0; k < 2; k++)
      for (int i = 0; i < hcp_events; i++)
        if (hcp_ev[k][i])
          HIP(hipEventDestroy(hcp_ev[k][i]));
    // The return signal is an event of the 8060S, so it is destroyed with that
    // device selected.
    use(1);
    for (int i = 0; i < hcp_events; i++)
      if (hcp_ev[2][i])
        HIP(hipEventDestroy(hcp_ev[2][i]));
    use(0);
    if (hcp_shared)
      HIP(hipHostFree(hcp_shared));
    if (hcp_rec_pin)
      HIP(hipHostFree(hcp_rec_pin));
    if (hcp_fault_pin)
      HIP(hipHostFree(hcp_fault_pin));
    if (hcp_stage_proj)
      HIP(hipHostFree(hcp_stage_proj));
    if (hcp_stage_eout)
      HIP(hipHostFree(hcp_stage_eout));
    for (int d : {1, 0}) {
      use(d);
      for (void **p : {(void **)&hcp_expert_dev[d], (void **)&hcp_group_dev[d],
                       (void **)&hcp_bias_dev[d], (void **)&hcp_hot_dev[d],
                       (void **)&hcp_ids[d], (void **)&hcp_w[d],
                       (void **)&hcp_mask[d], (void **)&hcp_rowfault[d],
                       (void **)&hcp_mbox[d], (void **)&hcp_xh[d],
                       (void **)&hcp_raw[d], (void **)&hcp_jobs[d],
                       (void **)&hcp_owned[d]})
        if (*p) {
          HIP(hipFree(*p));
          *p = nullptr;
        }
    }
    use(1);
    if (hcp_proj1)
      HIP(hipFree(hcp_proj1));
    use(0);
    if (hcp_eout1)
      HIP(hipFree(hcp_eout1));
    if (hcp_fault_dev)
      HIP(hipFree(hcp_fault_dev));
    if (hcp_ring_dev)
      HIP(hipFree(hcp_ring_dev));
    hcp_ready = false;
  }

  // Publish this layer's plan on the R9700 and start the router input on its way
  // to the 8060S, both before the shared expert runs. Returns false when the
  // layer has to keep the host path; the dense batch is already submitted
  // either way, so the fallback costs nothing extra.
  template <size_t M> bool hcp_begin(const std::string &base, const float *proj,
                                     Route &rt, bool early) {
    rt.hcp_group = -1;
    if (!hcp_active() || !hcp_allow(M) || record_hits ||
        (M != 1 && M != 2 && M != hcp_rows_max))
      return false;
    auto it = hcp_index.find(base);
    if (it == hcp_index.end())
      return false;
    // A Plain row is admissible on the cold set alone; a four row block also
    // needs the 8060S copy, because that is the case that splits the hot set.
    if (M == hcp_rows_max && !dual_moe)
      return false;
    const int idx = it->second;
    hcp_govern();
    const unsigned epoch = hcp_ring.reserve(idx, int(M));
    if (!epoch) {
      hcp_sup->fault("completion ring out of credit");
      return false;
    }
    rt.hcp_group = idx;
    rt.hcp_epoch = epoch;
    rt.split = dual_moe && M == 4;
    // A layer whose subplan validated and whose ring slot was reserved is a
    // dispatched pass: the trace reports passes that ran, not passes planned.
    ++hcp_exec_trace.executed;
    rt.used[1] = hcp_cold[size_t(idx)] || rt.split;
    // Only an early shortcut has an independent mixer and shared FFN
    // to cover work on a complete, mapped secondary replica. Verification
    // shares the input projections, so leave four of ten jobs per row here.
    const bool overlap =
        M <= 2 && early && dual_moe && hcp_shared && rt.used[1] &&
        hcp_bridge() && hcp_rate[idx] == std::array{6, 7} &&
        hcp_rate[idx] == hcp_rate_uma[idx];
    const int local_limit = overlap ? (M == 1 ? 3 : 4) : A;
    rt.used[0] = true;
    const int slot = int(epoch % unsigned(hcp_events));
    use(0);
    const bool dynamic = hcp::multidim::can_balance(
        int(M), rt.split, hcp_mbox_route, balance_checked && hcp_prompt_done);
    auto *mail = hcp_shared ? hcp_shared : hcp_mbox[0];
    auto *latents = hcp_shared && rt.used[1]
                        ? hcp_stage_proj + size_t(slot) * hcp_proj_slot
                        : nullptr;
    auto *owned = hcp_owned_next(0);
    hcp_route<E, A><<<int(M), E, 0, 0>>>(
        hcp_group_dev[0][idx], proj, hcp_plan_of(0, idx, epoch, M), hcp_ids[0],
        hcp_w[0], hcp_mask[0], rt.split ? dual_stride : 0, int(M), A,
        hcp_ring_dev, hcp_ring.slots(), epoch, idx, hcp_rowfault[0],
        mail, unsigned(slot), dynamic ? nullptr : owned, latents, local_limit);
    HIP(hipGetLastError());
    if (dynamic) {
      hcp_balance_verify<<<1, 64>>>(
          mail + slot, hcp_rowfault[0], hcp_hot_dev[0] + size_t(idx) * E,
          hcp_mask[0], hcp_plan_of(0, idx, epoch, M), verify_costs[idx], owned);
      HIP(hipGetLastError());
      ++balanced_blocks;
    }
    // A single row publishes its mailbox from the producer block.
    // Multiple rows need a grid-wide boundary after the final placement.
    if constexpr (M != 1) {
      hcp_publish<<<1, 1, 0, 0>>>(mail, unsigned(slot), epoch, idx, int(M), A);
      HIP(hipGetLastError());
    }
    if (const char *e = std::getenv("UKA_HCP_CHECK"))
      if (std::atoi(e) > hcp_checked) {
        // One-shot cross-check: the same proj read back and routed on the host
        // has to give the same ids, weights and placement, bit for bit.
        hcp_checked++;
        Vec back = take_from(proj, size_t(M) * (E + L));
        std::vector<int> ids(size_t(M) * A);
        Vec w(size_t(M) * A);
        std::vector<int8_t> mask(size_t(M) * A);
        HIP(hipMemcpy(ids.data(), hcp_ids[0], ids.size() * sizeof(int),
                      hipMemcpyDeviceToHost));
        HIP(hipMemcpy(w.data(), hcp_w[0], w.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
        HIP(hipMemcpy(mask.data(), hcp_mask[0], mask.size(),
                      hipMemcpyDeviceToHost));
        auto &hot_of = hot_set.at(base);
        int8_t expected[hcp_jobs_max]{};
        if (dynamic) {
          for (int id : ids)
            require(id >= 0 && id < E);
          hcp::balance_verify(ids.data(), hot_of.data(), expected, verify_costs[idx]);
        }
        int bad = 0;
        for (int m = 0; m < int(M); m++) {
          auto want = route(Input(back).subspan(size_t(m) * E, E),
                            vectors.at(base + "router_biases"));
          int kept = 0;
          for (int j = 0; j < A; j++) {
            const size_t at = size_t(m) * A + size_t(j);
            const bool hot = hot_of.at(size_t(want[size_t(j)].id));
            int want_dev =
                dynamic ? expected[at] :
                hcp::expert_device(m, j, hot, rt.split ? dual_stride : 0,
                                   int(M), A);
            if (hot && ++kept > local_limit)
              want_dev = 1;
            const bool same = ids[at] == want[size_t(j)].id &&
                              w[at] == want[size_t(j)].weight &&
                              mask[at] == want_dev;
            if (!same && !bad) {
              std::cout << "hcp_check dev ids:";
              for (int q = 0; q < A; q++)
                std::cout << " " << ids[size_t(m) * A + size_t(q)];
              std::cout << "\nhost ids:";
              for (int q = 0; q < A; q++)
                std::cout << " " << want[size_t(q)].id;
              std::cout << "\nlogits:";
              for (int q = 0; q < 6; q++)
                std::cout << " " << back[size_t(m) * E + size_t(q)];
              HcpGroup g{};
              HIP(hipMemcpy(&g, hcp_group_dev[0] + idx, sizeof(g),
                            hipMemcpyDeviceToHost));
              std::vector<float> hb(E);
              HIP(hipMemcpy(hb.data(), g.bias, E * sizeof(float),
                            hipMemcpyDeviceToHost));
              std::cout << "\ndev bias:";
              for (int q = 0; q < 6; q++)
                std::cout << " " << hb[size_t(q)];
              std::cout << "\nhost bias:";
              auto &hbb = vectors.at(base + "router_biases");
              for (int q = 0; q < 6; q++)
                std::cout << " " << hbb[size_t(q)];
              std::cout << std::endl;
              std::cout << "hcp_check first: row=" << m << " j=" << j
                        << " id=" << ids[at] << "/" << want[size_t(j)].id
                        << " w=" << w[at] << "/" << want[size_t(j)].weight
                        << " dev=" << int(mask[at]) << "/" << want_dev
                        << std::endl;
            }
            bad += same ? 0 : 1;
          }
        }
        if (latents) {
          const auto &sent = mail[slot];
          require(hcp::mailbox_ok(sent, epoch, idx, int(M), A, E) &&
                  std::equal(ids.begin(), ids.end(), sent.ids) &&
                  std::equal(mask.begin(), mask.end(), sent.mask) &&
                  !std::memcmp(latents, back.data() + size_t(M) * E,
                               size_t(M) * L * sizeof(float)));
        }
        std::cout << "hcp_check group=" << idx << " rows=" << M
                  << " mismatches=" << bad << std::endl;
      }
    if (rt.used[1] && hcp_shared) {
      // The device-side producer has already populated this ring slot.
      // The event publishes both the mailbox and its associated latent.
      HIP(hipEventRecord(hcp_ev[1][slot], 0));
      hcp_submit_peer<M>(rt);
    } else if (rt.used[1]) {
      // When the second card builds its batch from the mailbox it never
      // reroutes, so the router logits of every row are dead weight: only the
      // M latent rows cross. The latents already sit back to back right after
      // the logits, so the smaller payload is the same buffer at an offset and
      // no repacking copy is needed.
      const bool lat = hcp_mbox_route && hcp_latent_only;
      const size_t bytes =
          size_t(M) * (lat ? size_t(L) : size_t(E + L)) * sizeof(float);
      const float *src = lat ? proj + size_t(M) * E : proj;
      hcp_comm_proj_bytes += bytes;
      hcp_comm_proj_copies++;
      hcp_comm_peer_layers++;
      // The copy rides a stream of its own: the source card must not stall on
      // it. `auto` stages a payload below hcp_peer_min through pinned host
      // memory, where a peer DMA of a few kilobytes costs more than the copy.
      const bool peer = hcp_peer(bytes);
      if (!peer)
        HIP(hipMemcpyAsync(hcp_stage_proj + size_t(slot) * hcp_proj_slot, src,
                           bytes, hipMemcpyDeviceToHost, 0));
      HIP(hipEventRecord(hcp_ev[0][slot], 0));
      HIP(hipStreamWaitEvent(hcp_copy, hcp_ev[0][slot], 0));
      // The plan itself always crosses by peer copy: it is 256 bytes and the
      // second card has to have it before it can build a single descriptor.
      // The reroute A/B has no reader for it, so that path skips the copy.
      if (hcp_mbox_route) {
        HIP(hipMemcpyPeerAsync(hcp_mbox[1] + slot, gpu[1].id,
                               hcp_mbox[0] + slot, gpu[0].id,
                               sizeof(HcpMailbox), hcp_copy));
        hcp_comm_mbox_bytes += sizeof(HcpMailbox);
        hcp_comm_mbox_copies++;
      }
      if (peer)
        HIP(hipMemcpyPeerAsync(hcp_proj1, gpu[1].id, src, gpu[0].id, bytes,
                               hcp_copy));
      HIP(hipEventRecord(hcp_ev[1][slot], hcp_copy));
      HIP(hipGetLastError());
    }
    return true;
  }

  // Whether a payload of `bytes` goes by peer DMA rather than through pinned
  // host memory.
  bool hcp_peer(size_t bytes) const {
    return hcp_transfer == 0 ||
           (hcp_transfer == 2 && bytes >= hcp_peer_min);
  }

  // The plan one card needs for one layer: the router fills both passes' job
  // descriptors as it publishes the ids, so a layer costs no extra launch.
  HcpPlan hcp_plan_of(int d, int idx, unsigned epoch, size_t M,
                      bool latent_only = false) {
    HcpPlan p{};
    p.tab = hcp_expert_dev[d] + size_t(idx) * E * 2;
    p.dev = hcp_mask[d];
    p.jobs = hcp_jobs[d];
    p.per_row = A;
    p.m = 1;
    p.dsel = d;
    p.epoch = epoch;
    p.layer = idx;
    const int s1 = splits_of(F), s2 = splits_of(L);
    // The first pass reads the latent of the job's row; the second reads the
    // job's own activation, which is already indexed by (row, expert).
    p.up = HcpPass{d ? hcp_proj1 : dproj, hcp_xh[d], hcp_raw[d], pre[d],
                   F, L, s1, (L / 16 + s1 - 1) / s1, L, 0};
    p.down = HcpPass{pre[d], hcp_xh[d], hcp_raw[d], eout[d],
                     L, F, s2, (F / 16 + s2 - 1) / s2, F, 1};
    // The up pass starts at the latent of row 0, which follows the gate logits
    // of every row. A card that took the plan from the mailbox received only
    // the latents, so they start at offset zero there.
    if (!latent_only)
      p.up.z += size_t(M) * E;
    return p;
  }

  // Exercise every duplicated expert with identical nonzero latents before
  // allowing a single dynamic dispatch. Reuse the production descriptor slots,
  // batch kernels, activation, and ticket buffers. No steady-state readback.
  void preflight_verify() {
    constexpr int rows = hcp::max_rows, jobs = rows * A;
    auto req = hcp_spec_request(rows);
    verify_costs.resize(hcp_index.size());
    Vec input(rows * L);
    for (int i = 0; i < rows * L; ++i)
      input[i] = float((i * 37) % 257 - 128) / 128.f;
    Vec output[2] = {Vec(jobs * L), Vec(jobs * L)};
    int tested = 0;
    for (auto &[base, idx] : hcp_index) {
      const auto &resident = hot_set.at(base);
      std::vector<int> hot;
      for (int i = 0; i < E; ++i)
        if (resident[i])
          hot.push_back(i);
      auto rate = hcp_rate.at(idx);
      verify_costs[idx] = hcp::specialize::verify_cost(
          req, exl3_weight_bytes(F, L, rate[0]) + exl3_weight_bytes(L, F, rate[1]),
          sizeof(HcpMailbox) + rows * (hcp_latent_only ? L : L + E) * sizeof(float),
          jobs * L * sizeof(float));
      for (size_t start = 0; start < hot.size(); start += jobs) {
        int ids[jobs];
        for (int i = 0; i < jobs; ++i)
          ids[i] = hot[std::min(start + i, hot.size() - 1)];
        for (int d = 0; d < 2; ++d) {
          use(d);
          auto stream = stream_of(d);
          auto plan = hcp_plan_of(d, idx, 1, rows);
          HIP(hipMemcpy((d ? hcp_proj1 : dproj) + rows * E, input.data(),
                        input.size() * sizeof(float), hipMemcpyHostToDevice));
          HIP(hipMemcpy(hcp_ids[d], ids, sizeof(ids), hipMemcpyHostToDevice));
          HIP(hipMemset(eout[d], 0xff, jobs * L * sizeof(float)));
          HIP(hipStreamSynchronize(nullptr));
          hcp_check_jobs<<<1, 64, 0, stream>>>(plan, hcp_ids[d]);
          HIP(hipGetLastError());
          hcp_pass<rows>(d, idx, 0);
          if (!hcp_bridge())
            exl3_activate<<<(jobs * F + 255) / 256, 256, 0, stream>>>(pre[d], jobs * F);
          hcp_pass<rows>(d, idx, 1);
          HIP(hipStreamSynchronize(stream));
          HIP(hipMemcpy(output[d].data(), eout[d], jobs * L * sizeof(float),
                        hipMemcpyDeviceToHost));
        }
        use(0);
        for (int i = 0; i < jobs; ++i) {
          const float *a = output[0].data() + i * L;
          const float *b = output[1].data() + i * L;
          if (std::memcmp(a, b, L * sizeof(float)) ||
              !std::all_of(a, a + L, [](float x) { return std::isfinite(x); })) {
            std::cout << "hcp balance rejected layer=" << idx
                      << " expert=" << ids[i] << std::endl;
            return;
          }
        }
        tested += int(std::min(size_t(jobs), hot.size() - start));
      }
    }
    balance_checked = tested > 0;
    std::cout << "hcp balance checked_experts=" << tested << std::endl;
  }

  // One expert pass on one card. The descriptors came from the router, so this
  // is the same launches the host path issues for the same jobs.
  // The folded and explicitly unfused paths keep their original ABI.
  // Otherwise the up pass also prepares the input for the down pass.
  bool hcp_bridge() const {
    return !fuse_mode() && !desc_fuse_forced_;
  }

  template <size_t M> void hcp_pass(int d, int idx, int pass) {
    const bool first = pass == 0;
    const int rows = first ? F : L, cols = first ? L : F;
    const int splits = splits_of(rows);
    const int jobs = int(M) * A;
    const int rate = (d ? hcp_rate_uma : hcp_rate)[size_t(idx)][first ? 0 : 1];
    if (kernel_bytes_enabled())
      hcp_byte_log.push_back(HcpByteRec{
          hcp_route_slot[d], d, idx, pass, jobs, rate, rows, cols,
          fuse_mode() > 0 && rows / 128 <= ticket_tiles ? 1 : 0});
    const Exl3Job *j = hcp_jobs[d] + (first ? 0 : size_t(jobs));
    unsigned *t = hcp_tickets[d] + (first ? 0 : size_t(jobs) * ticket_tiles);
    switch (rate) {
    case 6: hcp_batch<6>(j, stream_of(d), jobs, rows, cols, splits, t); break;
    case 7: hcp_batch<7>(j, stream_of(d), jobs, rows, cols, splits, t); break;
    case 8: hcp_batch<8>(j, stream_of(d), jobs, rows, cols, splits, t); break;
    case 12: hcp_batch<12>(j, stream_of(d), jobs, rows, cols, splits, t); break;
    default: throw std::invalid_argument("unsupported EXL3 rate");
    }
    HIP(hipGetLastError());
  }

  // A dispatched job is one row of one expert, the shape the host path uses for
  // the same work, so the batched kernels run with M = 1 and a job's scratch is
  // a single row wide. The arrival counts live at this pass's slot, so the two
  // passes of a layer never share one.
  template <int RATE>
  void hcp_batch(const Exl3Job *j, hipStream_t s, int jobs, int rows,
                 int cols, int splits, unsigned *tickets) {
    const int maxb = rows / 128, maxc = cols / 128;
    const int mode = fuse_mode();
    if (mode > 0 && maxb <= ticket_tiles)
      exl3_batch_launch<1, RATE>(j, tickets, jobs, maxb, splits, maxc, mode, s);
    else {
      const bool bridge = hcp_bridge();
      if (!bridge || rows == F)
        exl3_input_batch<1><<<dim3(maxc, 1, jobs), 32, 0, s>>>(j);
      const dim3 grid(maxb, splits, jobs);
      if constexpr (RATE == 6 || RATE == 7) {
        constexpr bool up = RATE == 6;
        if (bridge && rows == (up ? F : L))
          hcp_single<RATE, up><<<grid, 128, 0, s>>>(j);
        else
          exl3_matvec_batch<1, RATE><<<grid, 128, 0, s>>>(j);
      } else
        exl3_matvec_batch<1, RATE><<<grid, 128, 0, s>>>(j);
      if (!bridge)
        exl3_output_batch<1><<<dim3(maxb, 1, jobs), 32, 0, s>>>(j);
      else if (rows == F)
        hcp_transform<true><<<dim3(maxb, 1, jobs), 32, 0, s>>>(j);
      else
        hcp_transform<false><<<dim3(maxb, 1, jobs), 32, 0, s>>>(j);
    }
  }

  // Debug only: a checksum of one layer's MoE output, so the two paths can be
  // compared layer by layer instead of by the tokens that come out.
  void dump_moe(const std::string &base) {
    const char *dump_env = std::getenv("UKA_MOE_DUMP");
    if (!dump_env || moe_dumped >= std::atoi(dump_env))
      return;
    moe_dumped++;
    use(0);
    HIP(hipStreamSynchronize(0));
    Vec v(static_cast<size_t>(L));
    HIP(hipMemcpy(v.data(), dcomb, v.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
    double sum = 0, abs = 0, sq = 0;
    for (float x : v) {
      sum += x;
      abs += std::abs(x);
      sq += double(x) * x;
    }
    std::cout << std::setprecision(9) << "moe_dump " << base << " sum=" << sum
              << " abs=" << abs << " sq=" << sq << " first=" << v[0] << ","
              << v[1] << "," << v[2] << std::endl;
    for (int d = 0; d < 2; d++) {
      use(d);
      HIP(hipStreamSynchronize(0));
      std::vector<float> pv(size_t(8) * A * F), ev(size_t(8) * A * L);
      HIP(hipMemcpy(pv.data(), pre[d], pv.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
      HIP(hipMemcpy(ev.data(), eout[d], ev.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
      double ps = 0, pa = 0, es = 0, ea = 0;
      for (float x : pv) {
        ps += x;
        pa += std::abs(x);
      }
      for (float x : ev) {
        es += x;
        ea += std::abs(x);
      }
      std::cout << "moe_dump d" << d << " pre=" << ps << "/" << pa
                << " eout=" << es << "/" << ea << " pre0=" << pv[0] << ","
                << pv[1] << " eout0=" << ev[0] << "," << ev[1] << std::endl;
    }
    use(0);
  }

  // The secondary queue uses its own scratch. The mapped producer can
  // start it immediately after publishing the mailbox. Both transports
  // still join on the completion event before the primary reads eout.
  template <size_t M> void hcp_submit_peer(const Route &rt) {
    const int idx = rt.hcp_group;
    const unsigned epoch = rt.hcp_epoch;
    const int slot = int(epoch % unsigned(hcp_events));
    // Same payload choice as the begin half: a card that reads the plan from
    // the mailbox only needs the latent rows.
    const bool lat = hcp_mbox_route && hcp_latent_only;
    const size_t bytes =
        size_t(M) * (lat ? size_t(L) : size_t(E + L)) * sizeof(float);
    const bool peer = hcp_peer(bytes);
    use(1);
    HIP(hipStreamWaitEvent(streams[1], hcp_ev[1][slot], 0));
    // The consumer and the two expert passes use one secondary stream.
    // End the direct section before any transfer or return event.
    direct_section_begin(streams[1], M);
    if (!hcp_shared && !peer)
      HIP(hipMemcpyAsync(hcp_proj1, hcp_stage_proj + size_t(slot) * hcp_proj_slot,
                         bytes, hipMemcpyHostToDevice, streams[1]));
    if (hcp_shared) {
      auto plan = hcp_plan_of(1, idx, epoch, M, true);
      plan.up.z = hcp_stage_proj + size_t(slot) * hcp_proj_slot;
      plan.down.y = hcp_stage_eout + size_t(slot) * hcp_eout_slot;
      hcp_plan_from<A, true><<<1, 64, 0, streams[1]>>>(
          hcp_shared[slot], plan, int(M), 1, hcp_fault_pin + hcp_rows_max, E,
          hcp_owned_next(1));
    } else if (hcp_mbox_route)
      // The batch is the plan the R9700 decided, not a second opinion: the
      // mailbox record carries the ids and the placement, and the check
      // inside rejects an epoch or a layer that does not match this launch.
      hcp_plan_from<A><<<1, 64, 0, streams[1]>>>(
          hcp_mbox[1][slot], hcp_plan_of(1, idx, epoch, M, lat), int(M), 1,
          hcp_rowfault[1], E, hcp_owned_next(1));
    else
      hcp_route<E, A><<<int(M), E, 0, streams[1]>>>(
          hcp_group_dev[1][idx], hcp_proj1, hcp_plan_of(1, idx, epoch, M),
          hcp_ids[1], hcp_w[1], hcp_mask[1], rt.split ? dual_stride : 0,
          int(M), A, nullptr, 0, 0, idx, hcp_rowfault[1], nullptr, 0,
          hcp_owned_next(1));
    HIP(hipGetLastError());
    hcp_pass<M>(1, idx, 0);
    if (const char *e = std::getenv("UKA_HCP_CHECK"))
      if (!hcp_shared && std::atoi(e) > hcp_checked) {
        hcp_checked++;
        std::vector<int> i0(size_t(M) * A), i1(size_t(M) * A);
        HIP(hipStreamSynchronize(streams[1]));
        HIP(hipMemcpy(i1.data(), hcp_ids[1], i1.size() * sizeof(int),
                      hipMemcpyDeviceToHost));
        use(0);
        HIP(hipMemcpy(i0.data(), hcp_ids[0], i0.size() * sizeof(int),
                      hipMemcpyDeviceToHost));
        int bad = 0;
        for (size_t q = 0; q < i0.size(); q++)
          bad += i0[q] == i1[q] ? 0 : 1;
        std::cout << "hcp_check peer ids: " << bad << "/" << i0.size()
                  << " differ" << std::endl;
        HIP(hipStreamSynchronize(streams[1]));
        const size_t pn = size_t(M) * (lat ? size_t(L) : size_t(E + L));
        std::vector<float> p1(pn);
        HIP(hipMemcpy(p1.data(), hcp_proj1, pn * sizeof(float),
                      hipMemcpyDeviceToHost));
        use(0);
        std::vector<float> p0(pn);
        HIP(hipMemcpy(p0.data(), lat ? dproj + size_t(M) * E : dproj,
                      pn * sizeof(float), hipMemcpyDeviceToHost));
        int fbad = 0;
        for (size_t q = 0; q < p0.size(); q++)
          fbad += p0[q] == p1[q] ? 0 : 1;
        std::cout << "hcp_check peer proj: " << fbad << "/" << p0.size()
                  << " differ; first " << p1[0] << " vs " << p0[0]
                  << std::endl;
        for (int d = 0; d < 2; d++) {
          HcpGroup g{};
          HIP(hipMemcpy(&g, hcp_group_dev[d] + idx, sizeof(g),
                        hipMemcpyDeviceToHost));
          std::vector<float> hb(E);
          std::vector<unsigned char> hh(E);
          HIP(hipMemcpy(hb.data(), g.bias, E * sizeof(float),
                        hipMemcpyDeviceToHost));
          HIP(hipMemcpy(hh.data(), g.hot, E, hipMemcpyDeviceToHost));
          std::cout << "hcp_check tab d" << d << " bias=" << hb[0] << ","
                    << hb[1] << "," << hb[2] << " hot=" << int(hh[0])
                    << int(hh[1]) << int(hh[2]) << std::endl;
        }
      }
    use(1);
    if (!hcp_bridge())
      exl3_activate<<<(size_t(M) * A * F + 255) / 256, 256, 0, streams[1]>>>(
          pre[1], int(size_t(M) * A * F));
    hcp_pass<M>(1, idx, 1);
    direct_section_end();
    const size_t ebytes = size_t(M) * A * L * sizeof(float);
    const bool epeer = hcp_peer(ebytes);
    if (!hcp_shared) {
      hcp_comm_eout_bytes += ebytes;
      hcp_comm_eout_copies++;
      hcp_comm_fault_bytes += hcp_rows_max * sizeof(unsigned);
      hcp_comm_fault_copies++;
      if (epeer)
        HIP(hipMemcpyPeerAsync(hcp_eout1, gpu[0].id, eout[1], gpu[1].id,
                               ebytes, streams[1]));
      else
        HIP(hipMemcpyAsync(hcp_stage_eout + size_t(slot) * hcp_eout_slot,
                           eout[1], ebytes, hipMemcpyDeviceToHost, streams[1]));
      HIP(hipMemcpyPeerAsync(hcp_fault_dev + hcp_rows_max, gpu[0].id,
                             hcp_rowfault[1], gpu[1].id,
                             hcp_rows_max * sizeof(unsigned), streams[1]));
    }
    // The return event covers every output write and sticky row fault.
    HIP(hipEventRecord(hcp_ev[2][slot], streams[1]));
    use(0);
  }

  template <size_t M> void hcp_finish(const std::string &base, Route &rt,
                                     uint32_t key) {
    const int idx = rt.hcp_group;
    // The epoch the begin half reserved, not `next_epoch() - 1`: a layer that
    // reserved nothing must never address a slot it does not own.
    const unsigned epoch = rt.hcp_epoch;
    const int slot = int(epoch % unsigned(hcp_events));
    dbg_epoch = epoch;
    dbg_layer = idx;
    dbg_slot = slot;
    dbg_rows = int(M);
    use(0);
    // The R9700 half is not bracketed. Its two passes each pick their own rate,
    // so the run can mix kernel spellings, and a plan on the primary GPU names
    // exactly one: `bind_direct` refuses a second there. Bracketing it would
    // only add a rejected binding per layer.
    hcp_pass<M>(0, idx, 0);
    if (!hcp_bridge())
      exl3_activate<<<(size_t(M) * A * F + 255) / 256, 256, 0, 0>>>(
          pre[0], int(size_t(M) * A * F));
    hcp_pass<M>(0, idx, 1);
    float *peer_output = hcp_shared
                             ? hcp_stage_eout + size_t(slot) * hcp_eout_slot
                             : hcp_eout1;
    if (rt.used[1]) {
      if (!hcp_shared)
        hcp_submit_peer<M>(rt);
      const size_t ebytes = size_t(M) * A * L * sizeof(float);
      const bool epeer = hcp_peer(ebytes);
      HIP(hipStreamWaitEvent(0, hcp_ev[2][slot], 0));
      if (!hcp_shared && !epeer)
        HIP(hipMemcpyAsync(hcp_eout1, hcp_stage_eout + size_t(slot) * hcp_eout_slot,
                           ebytes, hipMemcpyHostToDevice, 0));
      if (const char *e = std::getenv("UKA_HCP_CHECK"))
        if (!hcp_shared && std::atoi(e) > hcp_checked) {
          hcp_checked++;
          HIP(hipStreamSynchronize(0));
          std::vector<float> a(size_t(M) * A * L), b(a.size());
          HIP(hipMemcpy(a.data(), hcp_eout1, a.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
          use(1);
          HIP(hipMemcpy(b.data(), eout[1], b.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
          use(0);
          int bad = 0;
          for (size_t q = 0; q < a.size(); q++)
            bad += a[q] == b[q] ? 0 : 1;
          std::cout << "hcp_check peer eout: " << bad << "/" << a.size()
                    << " differ; first " << a[0] << " vs " << b[0] << std::endl;
        }
    }
    hcp_combine<<<int(M), 256, 0, 0>>>(
        eout[0], rt.used[1] ? peer_output : nullptr, hcp_mask[0], hcp_w[0],
        vdev(base + "routed_expert_norm.weight"), dcomb);
    push_dense(base + "routed_expert_up_proj.weight", dcomb, dmoe);
    submit_dense(0, int(M), key + 1);
    HIP(hipGetLastError());
    dump_moe(base);
    hcp_sup->note_layer();
  }

  // U4: one observation of the control loop per dispatched layer, taken at
  // submit where the ring depth is the work the loop owes. Sampling at the head
  // wait instead reads zero by construction (that wait is the drain point), and
  // the governor then reports an idle loop during a live run. A governor stop is
  // the same fail-closed transition the ring's own fault path takes.
  void hcp_govern() {
    if (!hcp_active())
      return;
    hcp::control::Sample sample;
    sample.now_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - hcp_gov_t0)
                                 .count());
    const unsigned next = hcp_ring.next_epoch();
    const unsigned done = hcp_ring.retired();
    sample.backlog = next > done ? next - done : 0;
    sample.inflight = sample.backlog;
    if (hcp_gov.observe(sample) == hcp::control::Action::Stop)
      hcp_sup->fault("control loop governor stopped");
  }

  // Queue the ring read-back on the stream the head is about to sync, so the
  // check costs no round trip of its own.
  void hcp_poll() {
    if (!hcp_active() || hcp_ring.retired() == hcp_ring.next_epoch() - 1)
      return;
    use(0);
    HIP(hipMemcpyAsync(hcp_rec_pin, hcp_ring_dev,
                       hcp_ring.slots() * sizeof(HcpRecord),
                       hipMemcpyDeviceToHost, 0));
    // The same wait covers both cards. Mapped secondary faults are already
    // in the pinned buffer and stay set until the next request.
    HIP(hipMemcpyAsync(hcp_fault_pin, hcp_rowfault[0],
                       hcp_rows_max * sizeof(unsigned), hipMemcpyDeviceToHost,
                       0));
    if (!hcp_shared)
      HIP(hipMemcpyAsync(hcp_fault_pin + hcp_rows_max,
                         hcp_fault_dev + hcp_rows_max,
                         hcp_rows_max * sizeof(unsigned), hipMemcpyDeviceToHost,
                         0));
  }

  // Every dispatched layer has to have published a well formed record for the
  // epoch the host handed it. A gap, a duplicate, a stale slot or a fault bit
  // turns dispatch off and the host path takes the next layer.
  // The last layer the dispatcher launched, for the fault report.
  unsigned dbg_epoch = 0;
  int dbg_layer = -1, dbg_slot = -1, dbg_rows = 0;

  void hcp_validate() {
    if (!hcp_active())
      return;
    // A row fault on either card means the plan that ran was not the plan the
    // router decided. Emitting a token from it would be worse than no answer,
    // so the request fails here and the session falls back to the host path.
    unsigned f = 0;
    for (int i = 0; i < 2 * hcp_rows_max; i++)
      f |= hcp_fault_pin[i];
    if (f) {
      for (int d = 0; d < 2; d++)
        for (int r = 0; r < hcp_rows_max; r++)
          if (hcp_fault_pin[d * hcp_rows_max + r])
            std::cerr << "hcp_fault card=" << d << " row=" << r
                      << " bits=" << hcp_fault_pin[d * hcp_rows_max + r]
                      << std::endl;
      if (std::getenv("UKA_HCP_DEBUG")) {
        // The peer card's fault is either a blanked record or one from another
        // layer. Both records and the layer that raised it say which.
        std::cerr << "hcp_dbg last epoch=" << dbg_epoch << " layer=" << dbg_layer
                  << " slot=" << dbg_slot << " rows=" << dbg_rows << std::endl;
        for (int d = 0; d < 2; d++) {
          HcpMailbox m{};
          use(d);
          if (hcp_shared)
            m = hcp_shared[dbg_slot];
          else
            HIP(hipMemcpy(&m, hcp_mbox[d] + dbg_slot, sizeof(m),
                          hipMemcpyDeviceToHost));
          use(0);
          std::cerr << "hcp_dbg mbox" << d << " epoch=" << m.epoch
                    << " tag=" << m.tag << " layer=" << m.layer
                    << " rows=" << m.rows << " per_row=" << m.per_row
                    << " valid=" << m.valid << " abort=" << m.abort << " ids="
                    << m.ids[0] << "," << m.ids[1] << "," << m.ids[2]
                    << std::endl;
        }
      }
      hcp_sup->fault("row plan fault " + std::to_string(f));
      throw std::runtime_error("uka-hcp row plan fault " + std::to_string(f) +
                               ": the dispatched plan was not the one the "
                               "router decided");
    }
    const unsigned last = hcp_ring.next_epoch() - 1;
    while (hcp_ring.retired() != last) {
      const unsigned epoch = hcp_ring.retired() + 1;
      const hcp::Record &r = hcp_rec_pin[hcp_ring.slot_of(epoch)];
      if (!hcp_ring.accept(r)) {
        if (std::getenv("UKA_HCP_DEBUG"))
          std::cout << "hcp reject epoch=" << epoch << " slot="
                    << hcp_ring.slot_of(epoch) << " got_epoch=" << r.epoch
                    << " tag=" << r.tag << " want_tag="
                    << (hcp::tag_magic ^ epoch) << " pub=" << int(r.published)
                    << " fault=" << int(r.fault) << " layer=" << r.layer
                    << " rows=" << int(r.rows) << std::endl;
        hcp_sup->fault("plan record rejected");
        return;
      }
    }
  }

  template <size_t M> void moe_begin(const std::string &base, const float *src,
                                     Route &rt, uint32_t key,
                                     bool early = false) {
    // The caller keeps one route for the entire pass. Each host route
    // overwrites the live rows before any consumer can inspect them.
    rt.peer_latent = rt.compact = rt.split = false;
    rt.used[0] = rt.used[1] = false;
    auto &group = experts.at(base);
    require(int(group.size()) == E);
    use(0);
    push_dense(base + "gate.weight", src, dproj);
    push_dense(base + "routed_expert_down_proj.weight", src,
               dproj + size_t(M) * E);
    submit_dense(0, int(M), key + 0);
    if (hcp_begin<M>(base, dproj, rt, early))
      return;
    if constexpr (M >= 8) {
      // Neither the mixer nor the shared FFN uses the pinned download
      // buffer. Complete D2H here, then select experts on the host
      // while those projections run.
      const size_t count = M * E + size_t(rt.live) * L;
      require(count <= size_t(cap_out));
      auto group_it = hcp_index.find(base);
      if (hcp_allow(M) && group_it != hcp_index.end() && !record_hits) {
        // dcomb is unused until the experts have finished. The choices
        // fit in the prefix formerly occupied by all E scores.
        static_assert(A * sizeof(Choice) <= E * sizeof(float) && E <= L);
        auto *choices = reinterpret_cast<Choice *>(dcomb);
        prefill_choices<<<rt.live, E>>>(
            dproj, hcp_bias_dev[0] + size_t(group_it->second) * E, choices,
            int(M));
        HIP(hipGetLastError());
        HIP(hipMemcpyAsync(download, choices,
                           size_t(rt.live) * A * sizeof(Choice),
                           hipMemcpyDeviceToHost, 0));
        rt.peer_latent =
            dual_moe && hcp_peer(size_t(rt.live) * L * sizeof(float));
        if (!rt.peer_latent)
          HIP(hipMemcpyAsync(download + M * E, dproj + M * E,
                             size_t(rt.live) * L * sizeof(float),
                             hipMemcpyDeviceToHost, 0));
        rt.compact = true;
      } else {
        HIP(hipMemcpyAsync(download, dproj, count * sizeof(float),
                           hipMemcpyDeviceToHost, 0));
      }
      sync(0);
    } else {
      // Draft and verify can do other work before moe_finish. Keep an
      // owned copy of their latent rows and route them immediately.
      auto proj = take_from(dproj, size_t(M) * (E + L));
      route_host<M>(base, rt, proj);
    }
  }

  template <size_t M>
  void route_host(const std::string &base, Route &rt, Input proj) {
    auto &hot_of = hot_set.at(base);
    auto &bias = vectors.at(base + "router_biases");
    if constexpr (M < 8)
      rt.z.assign(proj.begin() + M * E, proj.end());
    else if (!rt.compact)
      finite(proj.subspan(M * E)); // prefill_choices checks compact rows.
    // Only M=4 verify splits individual experts. A full prefill chunk can
    // transfer whole hot runs once the counting sort has sized each run.
    rt.split = dual_moe && M == 4;
    for (int m = 0; m < rt.live; m++) {
      auto &row = rt.choices[size_t(m)];
      if (rt.compact) {
        static_assert(std::is_trivially_copyable_v<Choice>);
        auto *data = reinterpret_cast<const byte *>(proj.data());
        std::memcpy(row.data(), data + size_t(m) * A * sizeof(Choice),
                    A * sizeof(Choice));
        for (auto c : row)
          require(c.id >= 0 && c.id < E && std::isfinite(c.weight));
      } else {
        row = route(proj.subspan(size_t(m) * E, E), bias);
      }
      for (int j = 0; j < A; j++) {
        int id = rt.choices[size_t(m)][size_t(j)].id;
        bool hot = hot_of.at(size_t(id));
        int d;
        if (!rt.split)
          d = hot ? 0 : 1;
        else if (!hot)
          d = 1;
        else
          d = (m * A + j) % dual_stride == dual_stride - 1 ? 1 : 0;
        rt.devs[size_t(m)][size_t(j)] = d;
        rt.used[d] = true;
        if (record_hits)
          ++hits[base][size_t(id)];
      }
    }
  }

  template <size_t M>
  void moe_finish(const std::string &base, Route &rt, uint32_t key,
                  bool attention = false) {
    if (rt.hcp_group >= 0) {
      hcp_finish<M>(base, rt, key);
      return;
    }
    if constexpr (M >= 8)
      route_host<M>(base, rt, Input(download, M * E + size_t(rt.live) * L));
    auto &group = experts.at(base);
    auto &uma = dual_moe ? experts_uma.at(base) : group;
    auto &gain = vectors.at(base + "routed_expert_norm.weight");
    // Enqueue both devices before waiting on either. The two streams touch
    // disjoint buffers, so the second card's reads overlap the first card's
    // tail instead of serialising behind it.
    bool home = rt.used[1];
    // The peer copy and its event are worth it when a block amortises them. One
    // row is 30 KiB and a cross-device wait on top of it, which costs more than
    // the host spelling of the same sum; a chunk of rows does not.
    const bool dev_combine = home && M >= 8;
    if (home) {
      use(1);
      if constexpr (M >= 8) {
        // moe_begin synchronized dproj. The cold kernels and their return
        // event must follow the copy before either buffer can be reused.
        if (rt.peer_latent) {
#ifdef UKA_NATIVE_PROCESS
          // Native schedules the dependency on the receiving queue.
          HIP(hipMemcpyPeerAsync(stage[1], gpu[1].id, dproj + M * E, gpu[0].id,
                                 size_t(rt.live) * L * sizeof(float),
                                 streams[1]));
#else
          // Use the same source-owned stream convention as the HIP peer
          // probe. A destination-stream copy can succeed with stale rows.
          use(0);
          HIP(hipMemcpyPeerAsync(stage[1], gpu[1].id, dproj + M * E, gpu[0].id,
                                 size_t(rt.live) * L * sizeof(float),
                                 hcp_copy));
          HIP(hipEventRecord(hcp_latent_ready, hcp_copy));
          use(1);
          HIP(hipStreamWaitEvent(streams[1], hcp_latent_ready, 0));
#endif
        } else {
          upload_stage(1, download + M * E, rt.live * L);
        }
      } else {
        upload_stage(1, rt.z.data(), rt.z.size());
      }
    }
    // Visit the (row, expert) pairs in expert order. A chunk draws A experts
    // per row from the same 512, so neighbours in this order read the same
    // trellis while it is still in cache; the job list is otherwise
    // independent, so the values do not change. A single row has nothing to
    // reorder and its step is short enough that the sort would be visible, so
    // the ordering is only built for a chunk. The list lives in a member so a
    // step allocates nothing.
    const bool ordered = M >= 8;
    const int pairs = rt.live * A;
    bool overlap = false;
    if (ordered) {
      // IDs are dense in [0,E). Sort in linear time. Ties only
      // permute independent rows, scattered back to their original slots.
      std::array<int, E> cursor{};
      for (int m = 0; m < rt.live; m++)
        for (const auto &c : rt.choices[m])
          ++cursor[c.id];
      int offset = 0;
      for (int &count : cursor) {
        int n = count;
        count = offset;
        offset += n;
      }
      moe_order.resize(pairs);
      for (int m = 0; m < rt.live; m++)
        for (int j = 0; j < A; j++)
          moe_order[cursor[rt.choices[m][j].id]++] = {m, j};
      if constexpr (M == 256 || M == 512) {
        // Cursor now holds the exclusive run ends. A peer latent implies
        // mirrored hot weights and an admitted HCP group. Keep both devices
        // active and each run intact for the grouped gather and scatter.
        if (rt.peer_latent && home && rt.used[0] && grouped_moe() == 1 &&
            !fuse_mode() && !prefill_wmma()) {
          const int idx = hcp_index.at(base);
          constexpr std::array rates{6, 7};
          if (hcp_rate[idx] == rates && hcp_rate_uma[idx] == rates) {
            overlap = M == 512 && expert_return &&
                      !std::getenv("UKA_NANO_EXPERT_SLICE");
            const auto &hot = hot_set.at(base);
            auto move = overlap ? prefill_layout::staged_runs(cursor, hot, attention)
                                : prefill_layout::peer_runs(cursor, hot, attention);
            for (int id = 0, start = 0; id < E; start = cursor[id++])
              if (move[id])
                for (int i = start; i < cursor[id]; ++i) {
                  auto [m, j] = moe_order[i];
                  rt.devs[m][j] = 1;
                }
          }
        }
      }
    }
    // The cold stream can start while the R9700 runs the shared FFN.
    // Only grouped jobs have a compact row-to-slot map.
    const bool packed_peer = dev_combine && grouped_moe() != 0;
    int cold_rows = 0;
    for (int pass = 0; pass < 2; pass++) {
      const int d = packed_peer ? 1 - pass : pass;
      if (!rt.used[d])
        continue;
      use(d);
      const float *zx = d ? stage[1] : dproj + size_t(M) * E;
      // Both passes of a layer share one rate, and a job list carries a single
      // rate, so read them off the pairs this device owns before queueing.
      int rate1 = -1, rate2 = -1, spare = pairs;
      for (int i = 0; i < pairs; i++) {
        const int m = ordered ? moe_order[size_t(i)].first : i / A;
        const int j = ordered ? moe_order[size_t(i)].second : i % A;
        if (rt.devs[size_t(m)][size_t(j)] != d)
          continue;
        --spare;
        auto &e =
            (d ? uma : group).at(size_t(rt.choices[size_t(m)][size_t(j)].id));
        require(e[0].rows == F && e[0].cols == L && e[1].rows == L &&
                e[1].cols == F);
        if (rate1 < 0)
          rate1 = e[0].rate;
        if (rate2 < 0)
          rate2 = e[1].rate;
        require(e[0].rate == rate1 && e[1].rate == rate2);
      }
      // Grouped: a chunk draws A experts per row from the same 512, so the
      // same expert is usually reached by several rows. One job per expert run
      // reads its trellis tiles once for all of them, where the one-row
      // spelling read them once per row. The rows of a run are gathered into a
      // compact [rows][L] block and the result is scattered back into the
      // (row, expert) layout the combine reads; both are copies, and each row
      // is reduced in the same order as before, so the tokens do not move.
      const int gmode = grouped_moe();
      const bool grouped = gmode != 0 && ordered && int(M) >= 8;
      if (grouped) {
        auto &gjobs = moe_gjobs[size_t(d)];
        auto &gidx = moe_gidx[size_t(d)];
        auto &gpos = moe_gpos[size_t(d)];
        gjobs.clear();
        gidx.clear();
        gpos.clear();
        const bool tile = gmode == 1 && M >= 32 && rate1 == 6 && rate2 == 7 &&
                          !fuse_mode() && !prefill_wmma();
        // The visit order is expert-major, so every expert's rows are one run.
        for (int i = 0; i < pairs;) {
          const int m = moe_order[size_t(i)].first;
          const int j = moe_order[size_t(i)].second;
          const int id = rt.choices[size_t(m)][size_t(j)].id;
          int k = i + 1;
          while (k < pairs &&
                 rt.choices[size_t(moe_order[size_t(k)].first)]
                           [size_t(moe_order[size_t(k)].second)]
                               .id == id)
            ++k;
          if (rt.devs[size_t(m)][size_t(j)] == d) {
            int base = int(gidx.size());
            for (int q = i; q < k; q++) {
              gidx.push_back(moe_order[size_t(q)].first);
              gpos.push_back(moe_order[size_t(q)].first * A +
                             moe_order[size_t(q)].second);
            }
            // Repeat a valid input and suppress its scatter. The rows
            // never feed each other, including in the fused activation.
            int extra = 0;
            if (tile)
              extra = overlap ? prefill_layout::staged_padding(k - i, spare, d)
                              : prefill_layout::expert_padding(k - i, spare);
            spare -= extra;
            for (int q = 0; q < extra; ++q) {
              gidx.push_back(m);
              gpos.push_back(-1);
            }
            for (int left = k - i + extra; left > 0;) {
              int w = 1;
              for (int b = 32; b >= 1 && gmode != 4; b >>= 1)
                if (b <= left) {
                  w = b;
                  break;
                }
              gjobs.push_back({id, base, w});
              base += w;
              left -= w;
            }
          }
          i = k;
        }
        const int rows_d = int(gidx.size());
        require(rows_d > 0 && rows_d <= int(M) * A);
        std::copy(gidx.begin(), gidx.end(), gmoe_idx_pin[d]);
        if (!overlap || !d || !tile)
          std::copy(gpos.begin(), gpos.end(), gmoe_pos_pin[d]);
        HIP(hipMemcpyAsync(gmoe_idx[d], gmoe_idx_pin[d],
                           size_t(rows_d) * sizeof(int), hipMemcpyHostToDevice,
                           stream_of(d)));
        if (!packed_peer || !d)
          HIP(hipMemcpyAsync(gmoe_pos[d], gmoe_pos_pin[d],
                             size_t(rows_d) * sizeof(int), hipMemcpyHostToDevice,
                             stream_of(d)));
        int prefix = 0;
        if (tile) {
          prefix = grouped_pairs(d, key + 2, zx, packed_peer && d, overlap && d,
                                 d ? uma : group);
        } else {
          gather_rows<<<rows_d, 256, 0, stream_of(d)>>>(gmoe_x[d], zx,
                                                        gmoe_idx[d], L);
          // The widths are visited in a fixed order and the runs are
          // independent, so the order is a launch count and not an arithmetic
          // choice. The diagnostic modes 2 and 3 keep the one-row shape on the
          // pass they name, which is the spelling the grouped path replaces.
          // A grouped pass mixes widths down to M=1. Only fuse when
          // every width takes the three ordinary batch launches.
          bool activate = gmode == 1 && rate1 == 6 && !fuse_mode() &&
                          !prefill_wmma();
          grouped_submit(d, 0, rate1, key + 2, descriptor::Class::Partial,
                         gmode == 3, d ? uma : group, activate);
          if (!activate)
            exl3_activate<<<(size_t(rows_d) * F + 255) / 256, 256, 0,
                            stream_of(d)>>>(pre[d], int(size_t(rows_d) * F));
          grouped_submit(d, 1, rate2, key + 3, descriptor::Class::Dynamic,
                         gmode == 2, d ? uma : group);
        }
        if (packed_peer && d) {
          cold_rows = rows_d;
          HIP(hipMemcpyPeerAsync(eout1c + prefix * L, gpu[0].id,
                                 gmoe_e[1] + prefix * L, gpu[1].id,
                                 size_t(rows_d - prefix) * L * sizeof(float), streams[1]));
          if (prefix)
            HIP(hipStreamWaitEvent(streams[1], runs_copied, 0));
          HIP(hipEventRecord(moe_ev, streams[1]));
        } else if (!tile) {
          scatter_rows<<<rows_d, 256, 0, stream_of(d)>>>(eout[d], gmoe_e[d],
                                                         gmoe_pos[d], L);
        }
      } else {
        // The one-row spelling submits one row per job, so a chunk wider than
        // the descriptor stride goes out in `jobs_cap`-row groups. The rows are
        // independent and each is reduced in the same order, so the grouping is
        // a launch count.
        int n = 0;
        auto flush = [&](int rate_, uint32_t k_, descriptor::Class kind_) {
          if (n)
            submit_exl3(d, 1, rate_, k_, kind_);
          n = 0;
        };
        for (int i = 0; i < pairs; i++) {
          const int m = ordered ? moe_order[size_t(i)].first : i / A;
          const int j = ordered ? moe_order[size_t(i)].second : i % A;
          if (rt.devs[size_t(m)][size_t(j)] != d)
            continue;
          const auto &e =
              (d ? uma : group).at(size_t(rt.choices[size_t(m)][size_t(j)].id));
          push_exl3(e[0], zx + size_t(m) * L,
                    pre[d] + size_t(m) * A * F + size_t(j) * F);
          if (++n == int(jobs_cap))
            flush(rate1, key + 2, descriptor::Class::Partial);
        }
        flush(rate1, key + 2, descriptor::Class::Partial);
        exl3_activate<<<(size_t(rt.live) * A * F + 255) / 256, 256, 0,
                        stream_of(d)>>>(pre[d], int(size_t(rt.live) * A * F));
        for (int i = 0; i < pairs; i++) {
          const int m = ordered ? moe_order[size_t(i)].first : i / A;
          const int j = ordered ? moe_order[size_t(i)].second : i % A;
          if (rt.devs[size_t(m)][size_t(j)] != d)
            continue;
          const auto &e =
              (d ? uma : group).at(size_t(rt.choices[size_t(m)][size_t(j)].id));
          push_exl3(e[1], pre[d] + size_t(m) * A * F + size_t(j) * F,
                    eout[d] + size_t(m) * A * L + size_t(j) * L);
          if (++n == int(jobs_cap))
            flush(rate2, key + 3, descriptor::Class::Dynamic);
        }
        flush(rate2, key + 3, descriptor::Class::Dynamic);
      }
      if (home && !dev_combine)
        HIP(hipMemcpyAsync(hout[d], eout[d],
                           size_t(rt.live) * A * L * sizeof(float),
                           hipMemcpyDeviceToHost, stream_of(d)));
    }
    // The cold half comes home by peer DMA on the 8060S's own queue, which
    // already carries its expert kernels, and the R9700 waits on an event. The
    // weighted sum then runs on the device: the host spelling costs a full
    // copy of both halves and M*A*L scalar multiply-adds per layer, which is
    // the largest host gap of a chunked pass.
    if (home && dev_combine && !packed_peer) {
      const size_t ebytes = size_t(rt.live) * A * L * sizeof(float);
      HIP(hipMemcpyPeerAsync(eout1c, gpu[0].id, eout[1], gpu[1].id, ebytes,
                             streams[1]));
      HIP(hipEventRecord(moe_ev, streams[1]));
    }
    use(0);
    if (packed_peer) {
      // The hot scatter has consumed gmoe_pos[0] on this stream. Fill
      // the disjoint cold slots in the same output, in original slot order.
      require(cold_rows > 0);
      HIP(hipMemcpyAsync(gmoe_pos[0], gmoe_pos_pin[1],
                         size_t(cold_rows) * sizeof(int), hipMemcpyHostToDevice, 0));
      HIP(hipStreamWaitEvent(0, moe_ev, 0));
      scatter_rows<<<cold_rows, 256>>>(eout[0], eout1c, gmoe_pos[0], L);
      HIP(hipGetLastError());
    }
    if (!home || packed_peer) {
      // All slots are now on the R9700.
      for (int m = 0; m < rt.live; m++) {
        std::array<float, A> wm{};
        for (int j = 0; j < A; j++)
          wm[size_t(j)] = rt.choices[size_t(m)][size_t(j)].weight;
        std::copy(wm.begin(), wm.end(), upin[0] + size_t(m) * A);
      }
      HIP(hipMemcpyAsync(stage[0], upin[0], size_t(rt.live) * A * sizeof(float),
                         hipMemcpyHostToDevice, 0));
      moe_combine<<<rt.live, 256, 0, 0>>>(
          eout[0], stage[0], vdev(base + "routed_expert_norm.weight"), dcomb,
          A, L);
    } else if (dev_combine) {
      for (int m = 0; m < rt.live; m++)
        for (int j = 0; j < A; j++) {
          moe_devs_pin[size_t(m) * A + size_t(j)] =
              int8_t(rt.devs[size_t(m)][size_t(j)]);
          moe_w_pin[size_t(m) * A + size_t(j)] =
              rt.choices[size_t(m)][size_t(j)].weight;
        }
      use(0);
      HIP(hipStreamWaitEvent(0, moe_ev, 0));
      HIP(hipMemcpyAsync(moe_devs, moe_devs_pin, size_t(rt.live) * A,
                         hipMemcpyHostToDevice, 0));
      HIP(hipMemcpyAsync(moe_w, moe_w_pin, size_t(rt.live) * A * sizeof(float),
                         hipMemcpyHostToDevice, 0));
      hcp_combine<<<rt.live, 256, 0, 0>>>(
          eout[0], eout1c, moe_devs, moe_w,
          vdev(base + "routed_expert_norm.weight"), dcomb);
    } else {
      // A block too small to amortise the peer copy: both halves come to the
      // host, which sums them and normalises the row in place.
      for (int d = 0; d < 2; d++)
        if (rt.used[d])
          sync(d);
      use(0);
      Vec r(size_t(rt.live) * L);
      for (int m = 0; m < rt.live; m++)
        for (int j = 0; j < A; j++) {
          auto v = hout[rt.devs[size_t(m)][size_t(j)]] + size_t(m) * A * L +
                   size_t(j) * L;
          const float w = rt.choices[size_t(m)][size_t(j)].weight;
          for (int i = 0; i < L; i++)
            r[size_t(m) * L + size_t(i)] += v[i] * w;
        }
      for (int m = 0; m < rt.live; m++)
        rms(std::span(r).subspan(size_t(m) * L, L), gain);
      std::copy(r.begin(), r.end(), upin[0]);
      HIP(hipMemcpyAsync(dcomb, upin[0], r.size() * sizeof(float),
                         hipMemcpyHostToDevice, 0));
    }
    push_dense(base + "routed_expert_up_proj.weight", dcomb, dmoe);
    submit_dense(0, int(M), key + 1);
    dump_moe(base);
    HIP(hipGetLastError());
  }

  // Head for a batch: one argmax per row, on the device, so only four bytes
  // per row cross the bus.
  // --dump-logits writes the head's rows so two runs can be compared as
  // distributions rather than as token lists: a row is int32 position, int32
  // vocab and then that many floats. Only the rows the head actually computed
  // are written, so a prefill block contributes its last row.
  void dump_head(const float *rows, int n, int first) {
    if (!logit_dump)
      return;
    const int vocab = int8.at("output").rows;
    require(size_t(vocab) <= size_t(cap_out));
    for (int r = 0; r < n; r++) {
      const int32_t head[2] = {first + r, vocab};
      std::fwrite(head, sizeof head, 1, logit_dump);
      HIP(hipMemcpyAsync(download, rows + size_t(r) * vocab,
                         size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost, 0));
      sync(0);
      std::fwrite(download, sizeof(float), size_t(vocab), logit_dump);
    }
  }
  std::FILE *logit_dump = nullptr;
  uka::sampling::Sampler sampler;

  // Keep the index outside the arena. Replacing its allocation cursor
  // here would discard the tail used by subsequent descriptor uploads.
  void init_head_index(const Exl3Int8 &o) {
    static_assert(cut_tail <= head_tail);
    constexpr int local = 262144 - cut_tail;
    static_assert(local % 512 == 0);
    constexpr size_t packed = size_t(local) * D / 2;
    constexpr size_t bytes =
        packed + sizeof(float) * local + sizeof(head_index::State);
    constexpr size_t margin = size_t(128) << 20;
    const size_t free = gpu[0].sample();
    if (free <= bytes + GiB || gpu[0].peak + bytes + margin >= 31 * GiB)
      return;
    // Reserve the optional bit plane only from remaining headroom.
    // Keep expert placement and the greedy index independent of it.
    constexpr size_t words = size_t(local) * D / 32;
    constexpr size_t total = bytes + words * sizeof(uint32_t) + local * sizeof(float);
    const bool fine = free > total + GiB &&
                      gpu[0].peak + total + margin < 31 * GiB;
    HIP(hipMalloc(&head_hi, fine ? total : bytes));
    head_rad = reinterpret_cast<float *>(head_hi + packed / 4);
    head_bound = reinterpret_cast<head_index::State *>(head_rad + local);
    if (fine) {
      head_fifth = reinterpret_cast<uint32_t *>(head_bound + 1);
      head_rad5 = reinterpret_cast<float *>(head_fifth + words);
    }
    HIP(hipMemset(head_bound, 0, sizeof(head_index::State)));
    head_index::pack<<<o.rows / 4, 128>>>(o.q, o.scales, head_hi, head_rad,
                                         head_bound, local, head_fifth, head_rad5);
    HIP(hipGetLastError());
  }

  void init_head_replica() {
    if (!hcp_shared || !dual_moe || !hcp_active() || !hcp_peer(1))
      return;
    auto &o = int8.at("output");
    require(o.rows == 262144 && o.cols == D);
    constexpr size_t per_row = D + D / 32 * sizeof(__half);
    constexpr size_t base = size_t(head_tail) * per_row;
    constexpr size_t weights = size_t(helper_rows) * per_row;
    constexpr size_t total = weights + sizeof(head_index::State) +
                             size_t(helper_rows) * (D / 2 + sizeof(float));
    static_assert(helper_rows % 512 == 0 && indexed_tail >= head_tail &&
                  4 * helper_rows <= chunk * A * F);
    use(1);
    const auto free_bytes = gpu[1].sample();
    if (free_bytes <= base + GiB) {
      use(0);
      return;
    }
    // The two screens use independent lower bounds. Disable the peer
    // screen if any output scale could invalidate an argmax partition.
    const bool extra = bounded_head && free_bytes > total + GiB;
    HIP(hipMalloc(&head_replica, extra ? total : base));
    for (auto &ev : head_events)
      HIP(hipEventCreateWithFlags(&ev.returned, hipEventDisableTiming));
    // Reuse the pinned input buffer before the first forward pass.
    auto mirror = [&](int8_t *dst, const void *src, size_t n) {
      for (size_t i = 0; i < n;) {
        size_t len = std::min(n - i, cap_in * sizeof(float));
        use(0);
        HIP(hipMemcpy(upload, static_cast<const byte *>(src) + i, len,
                      hipMemcpyDeviceToHost));
        use(1);
        HIP(hipMemcpy(dst + i, upload, len, hipMemcpyHostToDevice));
        i += len;
      }
    };
    const int mirrored = extra ? indexed_tail : head_tail;
    const int rows = extra ? helper_rows : head_tail;
    const size_t start = size_t(o.rows - mirrored) * D;
    const size_t bytes = size_t(mirrored) * D;
    auto *scales = head_replica + size_t(rows) * D;
    mirror(head_replica, o.q + start, bytes);
    mirror(scales, o.scales + start / 32, bytes / 32 * sizeof(__half));
    if (extra) {
      // Replicate a small prefix whose exact scores act as additional
      // witnesses for the tail. Only actual tail rows are returned.
      constexpr size_t witness = size_t(witness_start) * D;
      constexpr size_t length = size_t(witness_rows) * D;
      mirror(head_replica + bytes, o.q + witness, length);
      mirror(scales + bytes / 32 * sizeof(__half), o.scales + witness / 32,
             length / 32 * sizeof(__half));
      peer_hi = reinterpret_cast<uint32_t *>(head_replica + weights);
      peer_rad = reinterpret_cast<float *>(peer_hi + size_t(helper_rows) * D / 8);
      peer_bound = reinterpret_cast<head_index::State *>(peer_rad + helper_rows);
      use(1);
      HIP(hipMemset(peer_bound, 0, sizeof(head_index::State)));
      head_index::pack<<<helper_rows / 4, 128>>>(
          head_replica, reinterpret_cast<const __half *>(scales), peer_hi,
          peer_rad, peer_bound, helper_rows);
      HIP(hipGetLastError());
      HIP(hipStreamSynchronize(0));
    }
    use(0);
    init_head_index(o);
    for (auto &ev : head_events) {
      HIP(hipEventCreateWithFlags(&ev.ready, hipEventDisableTiming));
      HIP(hipEventCreateWithFlags(&ev.copied, hipEventDisableTiming));
    }
  }

  enum class HeadResult { Full, Shortlist, Split };

  void pick_head(HeadResult result, int rows, int n, int *ids) {
    const int first = result == HeadResult::Split ? n - indexed_tail : 0;
    argmax_part<<<dim3(64, rows), 256>>>(out, first ? first : n, n, hval, hidx);
    argmax_final<<<dim3(1, rows), 64>>>(hval, hidx, first, ids);
    HIP(hipGetLastError());
  }

  // Split across independent vocabulary rows. The primary keeps the
  // original ordering and resolves ties after the source-queued copies.
  // Greedy argmax and unmasked top-k may skip strictly dominated rows.
  // With two indices each GPU filters its own rows. Only the 64
  // partial maxima and their IDs per row have to cross back for argmax.
  template <int M>
  HeadResult project_head(const Exl3Int8 &o, const float *x, float *y, int slot,
                          int top_k = 0) {
    if (!head_replica || !hcp_active()) {
      int8w32_gemv<M><<<o.rows, 32>>>(o.q, o.scales, x, y, o.rows, o.cols);
      return HeadResult::Full;
    }
    static_assert(M <= 4 && M * D <= chunk * L &&
                  M * head_tail <= chunk * A * F);
    const bool cut = head_hi && !logit_dump && (!sampler.active() || top_k);
    static_assert(uka::sampling::window == 128);
    const auto history = sampler.penalty_window();
    const int recent = cut && top_k ? int(history.size()) : 0;
    if (recent)
      put_ids(head_bound->history, history.data(), recent);
    const bool peer_cut = cut && !top_k && peer_hi;
    const int remote = peer_cut ? indexed_tail : (cut ? cut_tail : head_tail);
    const int local = o.rows - remote;
    // Sampling and full-logit reads use the original, shorter suffix
    // even if the peer owns the larger replica.
    const int off = (peer_hi ? indexed_tail : head_tail) - remote;
    auto &ev = head_events.at(slot);
    // The final expert combine has joined the peer stream. Stage and
    // preactivation storage are idle until the next expert pass.
    HIP(hipEventRecord(ev.ready, 0));
    HIP(hipStreamWaitEvent(hcp_copy, ev.ready, 0));
    HIP(hipMemcpyPeerAsync(stage[1], gpu[1].id, x, gpu[0].id,
                           M * D * sizeof(float), hcp_copy));
    HIP(hipEventRecord(ev.copied, hcp_copy));
    if (cut)
      head_index::launch<M>(o.q, o.scales, head_hi, top_k ? head_rad5 : head_rad,
                            x, y, local, o.rows, head_bound, 0, top_k, head_fifth, recent);
    else
      int8w32_gemv<M><<<local, 32>>>(o.q, o.scales, x, y, o.rows, o.cols);
    HIP(hipGetLastError());
    use(1);
    HIP(hipStreamWaitEvent(streams[1], ev.copied, 0));
    auto *scales = reinterpret_cast<const __half *>(
        head_replica + size_t(peer_hi ? helper_rows : head_tail) * D);
    if (peer_cut)
      head_index::launch<M>(head_replica, scales, peer_hi, peer_rad, stage[1],
                            pre[1], helper_rows, helper_rows, peer_bound, streams[1]);
    else
      int8w32_gemv<M><<<remote, 32, 0, streams[1]>>>(
          head_replica + off * D, scales + off * (D / 32), stage[1], pre[1],
          remote, D);
    HIP(hipGetLastError());
    if (peer_cut) {
      // stage[1] is idle once the projection has consumed its inputs.
      // Reserve the first M*64 values of hval for the local reduction.
      static_assert(3 * M <= chunk && (262144 - indexed_tail) % (64 * 256) == 0);
      constexpr size_t count = M * 64;
      argmax_part<<<dim3(64, M), 256, 0, streams[1]>>>(
          pre[1], remote, helper_rows, stage[1],
          reinterpret_cast<int *>(stage[1] + count));
      HIP(hipGetLastError());
      HIP(hipMemcpyPeerAsync(hval + count, gpu[0].id, stage[1], gpu[1].id,
                             2 * count * sizeof(float), streams[1]));
    } else {
      for (int m = 0; m < M; ++m)
        HIP(hipMemcpyPeerAsync(y + m * o.rows + local, gpu[0].id,
                               pre[1] + m * remote, gpu[1].id,
                               remote * sizeof(float), streams[1]));
    }
    HIP(hipEventRecord(ev.returned, streams[1]));
    use(0);
    HIP(hipStreamWaitEvent(0, ev.returned, 0));
    if (cut && top_k) {
      head_index::collect<<<(o.rows + 255) / 256, 256>>>(y, o.rows, head_bound, recent != 0);
      HIP(hipGetLastError());
      return HeadResult::Shortlist;
    }
    return peer_cut ? HeadResult::Split : HeadResult::Full;
  }

  template <size_t M>
  std::array<int, M> head_dev(bool every_row, bool ids_ready, int live) {
    auto &o = int8.at("output");
    require(o.rows == 262144 && o.cols == D);
    // Single rows advance position inside forward, batches in prefill_block.
    const int end = position + (M == 1 ? 0 : live);
    const int k = sampler.candidate_top_k();
    const int top_k = M == 1 && head_fifth && size_t(end) == sampler.position() &&
                              k > 0 && k <= head_index::max_k
                          ? k : 0;
    auto result = HeadResult::Full;
    const int rows = every_row ? int(M) : 1;
    // Only plain and verify request every row. Prefill emits one prediction.
    static_assert(cap_out >= 4 * 262144);
    const float *src = every_row ? dhid : dhid + size_t(live - 1) * D;
    use(0);
    if (every_row) {
      // 32 rows already sit at the edge of a wave's registers, so a wider batch
      // goes through in 32-row launches with the row offset folded in.
      for (int off = 0; off < int(M); off += 32) {
        const int n = std::min(32, int(M) - off);
        const float *sx = src + size_t(off) * D;
        float *sy = out + size_t(off) * o.rows;
        if (n == 32)
          int8w32_gemv<32><<<o.rows, 32, 0, 0>>>(o.q, o.scales, sx, sy, o.rows,
                                                 o.cols);
        else if (n == 16)
          int8w32_gemv<16><<<o.rows, 32, 0, 0>>>(o.q, o.scales, sx, sy, o.rows,
                                                 o.cols);
        else if (n == 8)
          int8w32_gemv<8><<<o.rows, 32, 0, 0>>>(o.q, o.scales, sx, sy, o.rows,
                                                o.cols);
        else if (n == 4)
          result = project_head<4>(o, sx, sy, 3);
        else if (n == 2)
          result = project_head<2>(o, sx, sy, 3);
        else
          result = project_head<1>(o, sx, sy, 3, top_k);
      }
    } else
      int8w32_gemv<1><<<o.rows, 32, 0, 0>>>(o.q, o.scales, src, out, o.rows,
                                            o.cols);
    dump_head(out, rows, end - rows);
    // Ignore intermediate chunk predictions without advancing the request RNG.
    if (sampler.active() && size_t(end) == sampler.position()) {
      require(rows == 1);
      if (result == HeadResult::Shortlist) {
        using namespace head_index;
        HIP(hipMemcpyAsync(download, &head_bound->list, sizeof(Shortlist),
                           hipMemcpyDeviceToHost, 0));
        sync(0);
        Shortlist list;
        std::memcpy(&list, download, sizeof(list));
        if (list.count >= unsigned(top_k) && list.count <= capacity) {
          std::sort(list.entries, list.entries + list.count,
                    [](Entry a, Entry b) { return a.id < b.id; });
          std::array<float, capacity> scores;
          std::array<int32_t, capacity> ids;
          for (unsigned i = 0; i < list.count; ++i) {
            scores[i] = list.entries[i].score;
            ids[i] = list.entries[i].id;
          }
          std::array<int, M> sampled{};
          sampled.back() = sampler.next_top_k({scores.data(), list.count},
                                              {ids.data(), list.count}, o.rows);
          require(sampled.back() >= 0);
          return sampled;
        }
      }
      // The routing scratch is idle here. Reuse its pinned mapping so
      // Native can read back via SDMA instead of CPU reads from VRAM.
      // dump_head already synchronized the only row when dumping logits.
      if (!logit_dump) {
        HIP(hipMemcpyAsync(download, out, size_t(o.rows) * sizeof(float),
                           hipMemcpyDeviceToHost, 0));
        sync(0);
      }
      std::array<int, M> sampled{};
      sampled.back() = sampler.next({download, size_t(o.rows)});
      require(sampled.back() >= 0);
      return sampled;
    }
    pick_head(result, rows, o.rows, hbest);
    // Queue both D2H transfers after the last compute dispatch. No intervening
    // kernel needs to wait for the draft transfer on the SDMA timeline.
    draft_readback.finish(
        ids_ready && pinned_draft ? M : 0,
        [&](int32_t *dst, size_t bytes) {
#ifdef UKA_NATIVE_PROCESS
          HIP(uka_native_draft_readback(dst, ids_dev, bytes));
#else
          HIP(hipMemcpyAsync(dst, ids_dev, bytes, hipMemcpyDeviceToHost, 0));
#endif
        },
        [&] {
          HIP(hipMemcpyAsync(idpin, hbest, rows * sizeof(int),
                             hipMemcpyDeviceToHost, 0));
          HIP(hipGetLastError());
          sync(0);
        });
    std::array<int, M> best{};
    for (int m = 0; m < rows; m++)
      best[size_t(every_row ? m : int(M) - 1)] = idpin[m];
    // A row whose 262144 logits held no finite value has no token. Picking one
    // anyway (the old code returned index 0) hides a broken head behind a
    // plausible token, so the request fails here, before anything is emitted.
    for (int m = 0; m < rows; m++)
      if (idpin[m] < 0)
        throw std::runtime_error(
            "head argmax found no finite logit; refusing to emit a token");
    return best;
  }

  // The Layer 1 Stream 2 sidecar edits the residual on the host, so the one
  // layer it touches brings the streams home.
  template <size_t M>
  void inject_engram(const std::array<std::string_view, M> &pieces) {
    require(size_t(M) * 3 * D <= size_t(cap_in));
    use(0);
    HIP(hipMemcpyAsync(download, wide, size_t(M) * 3 * D * sizeof(float),
                       hipMemcpyDeviceToHost, 0));
    sync(0);
    for (int m = 0; m < int(M); m++) {
      auto row = std::span(download, size_t(M) * 3 * D)
                     .subspan(size_t(m) * 3 * D, 3 * D);
      std::array<std::span<float>, 3> streams{
          row.subspan(0, D), row.subspan(D, D), row.subspan(2 * D, D)};
      engram->inject_with(
          std::span<const std::string_view>(pieces.data(), size_t(m)), streams);
    }
    std::copy_n(download, size_t(M) * 3 * D, upin[0]);
    HIP(hipMemcpyAsync(wide, upin[0], size_t(M) * 3 * D * sizeof(float),
                       hipMemcpyHostToDevice, 0));
  }

  // Run the single MTP draft layer for one row. The embedding reads ids_dev and
  // the head argmax is written straight back into ids_dev[row + 1], so the
  // three draft rows of a round never leave the device.
  //
  // h points to the committed carry, a previous draft or a target row.
  // Finish normalization into dtmp before overwriting any chain output.
  // `emb` is the slot of ids_dev that holds the token this row embeds, which is
  // `row` for a decode round (the chain numbers its rows from 0) and the chunk
  // offset when a prefill fills several rows at once.
  void draft_dev(int row, int pos, const float *h, bool cache_only,
                 int emb = -1) {
    active_bank = Bank::Draft;
    if (emb < 0)
      emb = row;
    const std::string b = "mtp_layers.0.";
    use(0);
    const uint32_t key =
        uint32_t(desc_plan_.draft_base) + uint32_t(row) * 8;
    auto &te = int8.at("tok_embeddings");
    int8w32_rows<<<1, 64, 0, 0>>>(te.q, te.scales, ids_dev + emb, 1, D, dtmp,
                                 te.rows);
    if (!visual_rows.empty())
      overlay(dtmp, pos + 1, 1);
    rms_norm<<<1, 256, 0, 0>>>(dtmp, vdev("mtp_norm_e.weight"), D);
    rms_from<<<1, 256>>>(h, vdev("mtp_norm_h.weight"), dtmp + D);
    float *x = dtmp + 2 * D;
    push_exl3(mats.at("mtp_linear"), dtmp, x);
    submit_exl3(0, 1, mats.at("mtp_linear").rate, key + 0);
    rms_from<<<1, 256>>>(x, vdev(b + "attention_norm.weight"), dx);
    if (cache_only) {
      auto &wk = mats.at(b + "attention.wk");
      auto &wv = mats.at(b + "attention.wv");
      require(wk.rate == wv.rate);
      push_exl3(wk, dx, out);
      push_exl3(wv, dx, out + 256);
      submit_exl3(0, 1, wk.rate, key + 2);
      if (long_ctx) {
        require(long_buf.draft_rows);
        const auto in = b + "attention.indexer.";
        push_dense(in + "wk.weight", dx, long_buf.key_raw);
        submit_dense(0, 1, key + 2);
        const float *nrm =
            long_buf.norm + size_t(8) * DsaLong::norm_stride;
        layernorm_rows<<<1, 256, 0, 0>>>(
            long_buf.key_norm, nrm + 2 * D, nrm + 2 * D + 128,
            long_buf.key_raw, 128, 128);
        pack_key_rows_t<DraftRow><<<1, 128, 0, 0>>>(
            long_buf.draft_rows + pos, long_buf.key_norm);
        store_draft_kv<<<1, 256, 0, 0>>>(long_buf.draft_rows, pos, out, 0,
                                          256);
      } else {
        HIP(hipMemcpyAsync(cache + size_t(8) * dsa::top * 512 +
                               size_t(pos) * 512,
                           out, 512 * sizeof(float),
                           hipMemcpyDeviceToDevice, 0));
      }
      HIP(hipGetLastError());
      return;
    }
    rms_from<<<1, 256>>>(x, vdev(b + "shortcut_moe_pre_norm.weight"), dshort);
    Route rt;
    moe_begin<1>(b, dshort, rt, key + 0);
    attention_dev<1>(b + "attention.", dx, 8, pos, key + 2, false);
    add_inplace<<<(D + 255) / 256, 256, 0, 0>>>(x, out, D);
    rms_from<<<1, 256>>>(x, vdev(b + "ffn_norm.weight"), dx);
    ffn_dev<1>(b + "shared_experts.", dx, key + 4);
    moe_finish<1>(b, rt, key + 6);
    // x += u + r, the same association the host loop uses.
    add2_inplace<<<(D + 255) / 256, 256, 0, 0>>>(x, out, dmoe, D);
    rms_from<<<1, 256>>>(x, vdev("mtp_norm.weight"), dhid);
    auto &o = int8.at("output");
    auto result = project_head<1>(o, dhid, out, row);
    pick_head(result, 1, o.rows, ids_dev + emb + 1);
  }

  // One MTP round: `depth` drafts, one Verify block of `depth + 1` rows, then
  // commit the matching prefix. The recurrent banks and the convolution history
  // advance by the committed length only.
  //
  // The committed tokens do not depend on the depth: the draft chain is a
  // prefix chain and a target row only depends on the tokens before it, so a
  // shallower round returns the same tokens as a deeper one, just fewer per
  // round. What changes is the cost, which is why the depth is measured
  // (mtp_depth.hpp) instead of assumed.
  int verify(std::vector<int> &out, bool repeat, int budget) {
    // A Verify block is 2 or 4 rows wide, because the EXL3 batch kernels run
    // those shapes: a three-row block would be launched as an eight-row tile
    // over buffers sized for three. A depth with no shape is a fault, not a
    // fallback, so the round cannot silently verify something else.
    if (depth == 1)
      return verify_rows<2>(out, repeat, budget);
    if (depth == 3)
      return verify_rows<4>(out, repeat, budget);
    throw std::runtime_error("uka-nano: MTP depth " + std::to_string(depth) +
                             " has no block shape");
  }

  template <size_t M>
  int verify_rows(std::vector<int> &out, bool repeat, int budget) {
    constexpr int rows = int(M), drafts = int(M) - 1;
    use(0);
    // The round's cost starts at the draft chain and ends where the commit
    // decision is known, which is the head wait: that is the part the next
    // round cannot start before.
    const auto t_round = std::chrono::steady_clock::now();
    // S10: the block is the proposal and the commit is its verified prefix.
    // The transaction is opened before the pass, so the state it records is the
    // one the block reads, and the proposal is the widest prefix the round could
    // possibly commit.
    const auto ticket = hcp_tx_open(uint64_t(rows), budget);
    put_ids(ids_dev, &out.back(), 1);
    // The draft chain starts from the row the last round committed, and each
    // draft then feeds the next through dhid.
    for (int m = 0; m < drafts; m++)
      draft_dev(m, position - 1 + m, m ? dhid : dcarry, false);
    proposed += drafts;
    speculative = true;
    auto target = forward<M>(std::array<int, M>{}, true, true);
    speculative = false;
    auto ids = draft_readback.ids;
    // A draft whose own argmax found no finite logit is reported as -1 and can
    // never match a target row, so it ends the chain here instead of feeding a
    // token id into the next draft. The plan trace only accepts non-negative
    // ids, so the sentinel is a legal id above the vocabulary: it still cannot
    // equal a target row. A row this round did not draft cannot match either,
    // which is what makes the commit rule of a shallow round the same rule as a
    // deep one, with the same four-row trace the plan contract expects.
    for (int m = 1; m < 4; m++)
      if (m >= rows || ids[size_t(m)] < 0)
        ids[size_t(m)] = hcp_no_match;
    const int n = commit_count(target.data(), ids.data(), rows, eos, repeat);
    const auto t_committed = std::chrono::steady_clock::now();
    // The plan contract is written for the four-row block the fixed path runs,
    // so a shallow round hands it a four-row trace. The rows it did not verify
    // hold an id no draft can reproduce, which stops the trace at exactly the
    // row this round stopped at, and keeps the check the same check.
    std::array<int, 4> trace{0, 0, 0, 0};
    std::copy(target.begin(), target.end(), trace.begin());
    // The same round through the common plan ABI: the plan state machine
    // re-derives the committed prefix, the EOS stop and the token budget, and
    // the two results have to agree bit for bit. A disagreement is a contract
    // failure, not a token, so the request fails instead of emitting one.
    {
      const auto committed =
          hcp::plan_commit(hcp_plan[1], trace.data(), ids.data(), eos, repeat,
                           size_t(std::max(4, budget)));
      if (int(committed.size()) != n ||
          !std::equal(committed.begin(), committed.end(), trace.begin())) {
        if (hcp_sup)
          hcp_sup->fault("plan trace rejected");
        throw std::runtime_error(
            "uka-hcp plan trace rejected: the Verify round does not satisfy "
            "the plan contract");
      }
    }
    for (int m = 0; m < n; m++)
      out.push_back(target[size_t(m)]);
    for (int m = 1; m < n; m++) {
      ++accepted_by_depth[size_t(m - 1)];
      ++accepted;
    }
    // Replay the committed rows through the draft layer so its KV cache holds
    // the accepted tokens instead of the rejected candidates. The rows are read
    // from the block's own hidden state on the device, so a round makes no host
    // round trip to replay itself.
    for (int m = 1; m < n; m++)
      draft_dev(m, position - 1 + m, dhid + size_t(m - 1) * D, true);
    HIP(hipMemcpyAsync(dcarry, dhid + size_t(n - 1) * D, D * sizeof(float),
                       hipMemcpyDeviceToDevice, 0));
    conv_live = (conv_live + n) % state_banks;
    live_slot = (live_slot + n) % state_banks;
    position += n;
    ++rounds;
    if (ticket)
      hcp_tx_close(*ticket, uint64_t(n), budget, !repeat && out.back() == eos);
    // The round's cost is the part that is on the critical path: the drafts and
    // the Verify block, both of which end in the head wait. The replay is
    // queued behind it and costs the same at every depth.
    note_round(n, std::chrono::duration<double>(t_committed - t_round).count());
    // S3: the result-dependent interval is what the host did between the head
    // wait and the next round's issue. It is measured here and the chain
    // contract is replayed in shadow against the decision the host just made.
    hcp_s3_note(
        std::span<const int>(target.data(), size_t(n)),
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      t_committed)
                .count() *
            1e9,
        budget, repeat);
    return n;
  }

  // ---- forward ------------------------------------------------------------
  template <size_t M>
  std::array<int, M> forward(const std::array<int, M> &ids,
                             bool every_row = true, bool ids_ready = false,
                             bool intermediate = false, int live = int(M)) {
    // M is the projection pitch. Only a final prompt block may contain
    // padding. Cache writes, expert rows and position use the live count.
    require(live == int(M) ||
            (live >= 5 && live < int(M) && live * 2 > int(M) && !every_row &&
             !ids_ready && !intermediate && !serial && !engram &&
             !speculative));
    // The step the autotuner measures is the whole forward pass: it ends in the
    // head wait, so the elapsed time is the same critical path the decode loop
    // reports, with no extra synchronisation added for the measurement.
    const auto hcp_step_start = std::chrono::steady_clock::now();
    // S9: the pass leases the scratch regions it is about to use. The lease is
    // released once the head wait has retired them, so a region cannot be reused
    // before the completion this pass needs is visible.
    hcp_pool_open();
    // The descriptor slots are keyed by position in the pass, so a new pass
    // starts at slot 0 and a shape change is a new epoch.
    active_bank = descriptor::bank(M, !every_row);
    desc_begin_pass(M);
    // The sequence this pass will read is a cost input; the reservation it has
    // to stay inside is the plan's validity signature.
    hcp_ctx_active = uint32_t(position + live);
    hcp_exec_bind(M);
    hcp_tune_start(M);
    require(position + live <= limit);
    require(!ids_ready || (!engram && M <= draft_readback.ids.size()));
    if (ids_ready)
      embed_ready<M>();
    else
      embed_dev<M>(ids);
    std::array<std::string_view, M> engram_pieces{};
    if (engram)
      for (int m = 0; m < int(M); ++m)
        engram_pieces[size_t(m)] = engram_tokens(ids[size_t(m)]);
    int g = 0, a = 0;
    Route rt;
    rt.live = live;
    // The choice scratch uses only the beginning of dcomb. Zero its
    // inactive rows once for the independent, full-tile up projections.
    static_assert(2 * A * sizeof(Choice) <= L * sizeof(float));
    if (live < int(M))
      HIP(hipMemsetAsync(dcomb + live * L, 0, (M - live) * L * sizeof(float),
                         0));
    bool pending = false;
    const bool early = !serial && !engram && (M >= 8 || hcp_shared) && hcp_allow(M);
    for (int i = 0; i < 72; i++) {
      char kind = pattern[size_t(i)];
      auto base = "layers." + std::to_string(i - (kind == 'E')) + ".";
      bool mixer = kind == 'M' || kind == '*';
      // The shortcut router reads the pre-attention residual of the layer that
      // owns the routed experts, so it is captured one iteration early and
      // consumed by the following 'E' layer.
      bool routed = kind == 'E';
      bool carry = mixer && pattern[size_t(i) + 1] == 'E';
      const uint32_t key = uint32_t(i) * 4;
      // Only the sidecar consumes a residual between consecutive layers.
      // Keep both endpoints explicit, along with the serial reference.
      if (i == 0 || serial || engram)
        read_dev<M>(i, carry);
      else
        advance_dev<M>(i, carry, pattern[size_t(i - 1)] == 'E');
      if (carry && early) {
        // Route from the pre-mixer shortcut. The only values kept live
        // here are the dedicated route payload (including the pinned
        // prefill choices) and the independent secondary queue. The
        // primary experts still wait for the mixer's scratch to retire.
        moe_begin<M>(base, dshort, rt, key + 4, true);
        pending = true;
      }
      if (kind == 'M')
        gdp_dev<M>(base + "attention.", dx, g++, key, live);
      else if (kind == '*')
        attention_dev<M>(base + "attention.", dx, a++, position, key, true,
                         !every_row, live);
      else {
        auto mlp = base + (routed ? "shared_experts." : "ffn.ffn.");
        if (routed && !pending)
          moe_begin<M>(base, dshort, rt, key);
        ffn_dev<M>(mlp, dx, key);
        if (routed) {
          const bool attention = pending && position >= dsa::top &&
                                 i > 0 && pattern[size_t(i - 1)] == '*';
          moe_finish<M>(base, rt, key, attention);
          pending = false;
        }
      }
      if (i == 71 || serial || engram)
        write_dev<M>(i, routed);
      // Layer 1 mHC Stream 2 isolation. The sidecar writes only Stream 2 and
      // is skipped entirely when --engram was not requested.
      if (engram && i == 1)
        inject_engram<M>(engram_pieces);
    }
    if (engram)
      for (int m = 0; m < int(M); m++)
        engram->append(engram_pieces[size_t(m)]);
    // A single decode row advances the position it was written at; wider
    // batches are advanced by the caller once the whole block is committed.
    if constexpr (M == 1)
      ++position;
    static_assert(M * D <= hidden_rows);
    // Sampling advances only on the final prompt row. Intermediate
    // blocks still retire through the same finite check and HCP wait.
    const int end = position + (M == 1 ? 0 : live);
    const bool skip = intermediate && bounded_head && !logit_dump &&
                      (!sampler.active() || size_t(end) < sampler.position()) &&
                      !serial && !ids_ready;
    wide_read<<<live, 256, 0, 0>>>(wide, dread, dnorm, dhid, D,
                                     skip ? idpin_dev : nullptr);
    if (ids_ready && !pinned_draft)
      HIP(hipMemcpyAsync(draft_readback.ids.data(), ids_dev, M * sizeof(int32_t),
                         hipMemcpyDeviceToHost, 0));
    // A wider block publishes its last committed row after the decision.
    if constexpr (M == 1)
      if (mtp)
        HIP(hipMemcpyAsync(dcarry, dhid, D * sizeof(float),
                           hipMemcpyDeviceToDevice, 0));
    hcp_poll();
    // Keep the normal retirement boundary for HCP, scratch and pinned IDs.
    // A non-finite sum (including overflow of v*v) needs the original head
    // to decide whether the row has a finite logit.
    std::array<int, M> result{};
    if (skip) {
      HIP(hipGetLastError());
      sync(0);
    }
    if (!skip || !idpin[0])
      result = head_dev<M>(every_row, ids_ready, live);
    hcp_pool_close();
    hcp_validate();
    hcp_tune_note(M, std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - hcp_step_start)
                         .count());
    return result;
  }

  // Opt-in for a single trusted client of the loopback server. Keep a
  // rollback point and the full prompt state in pinned host memory.
  // Both refer to the same prefix of the live KV, never a second KV cache.
  static constexpr size_t snapshot_floats = state_size + history_size;
  float *saved_recurrence = nullptr;
  float *rollback = nullptr, *endpoint = nullptr, *saved_hidden = nullptr;
  float *edit_snapshot = nullptr, *edit_device = nullptr;
  bool device_snapshots = false;
  int edit_at = 0;
  PromptPrefix prompt_prefix;
  CommittedPrompt committed;

  bool can_reuse() const {
    return saved_recurrence && !serial && !engram && !record_hits &&
           !logit_dump && !prefill_wmma();
  }

  bool can_continue() const {
    return can_reuse() && !speculative;
  }

  void remember_answer(std::span<const int> ids, std::span<const int> reply) {
    // Sampling does not maintain a draft cache.
    if (can_continue() && (!mtp || !sampler.active()))
      committed.remember(ids, reply, position);
  }
  int reused_tokens = 0;

  void enable_prefix_reuse() {
    require(!saved_recurrence);
    use(0);
    // Keep placement and the descriptor arena intact. Leave room for
    // deferred allocations even on a card with spare physical memory.
    constexpr size_t bytes = (3 * snapshot_floats + D) * sizeof(float);
    device_snapshots = gpu[0].sample() > bytes + GiB &&
                       gpu[0].peak + bytes + GiB / 4 < 31 * GiB;
    if (device_snapshots) {
      HIP(hipMalloc(&saved_recurrence, bytes));
      edit_device = saved_recurrence + 2 * snapshot_floats;
    } else {
      HIP(hipHostMalloc(&saved_recurrence, bytes, hipHostMallocMapped));
      void *mapped = nullptr;
      HIP(hipHostGetDevicePointer(&mapped, saved_recurrence, 0));
      edit_device = static_cast<float *>(mapped) + 2 * snapshot_floats;
    }
    rollback = saved_recurrence;
    endpoint = rollback + snapshot_floats;
    edit_snapshot = endpoint + snapshot_floats;
    saved_hidden = edit_snapshot + snapshot_floats;
  }

  enum class Snapshot { Save, Restore };
  void copy_snapshot(float *saved, float *active, size_t n, Snapshot action) {
    bool save = action == Snapshot::Save;
    auto kind = device_snapshots ? hipMemcpyDeviceToDevice
                                 : save ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
    HIP(hipMemcpyAsync(save ? saved : active, save ? active : saved,
                       n * sizeof(float), kind, 0));
  }

  void copy_recurrence(float *snapshot, Snapshot action) {
    // A live continuation can checkpoint a bank selected by Verify.
    require(!speculative && live_slot >= 0 && live_slot < state_banks &&
            conv_live >= 0 && conv_live < state_banks);
    use(0);
    copy_snapshot(snapshot, state + size_t(live_slot) * state_size,
                  state_size, action);
    copy_snapshot(snapshot + state_size,
                  conv_banks + size_t(conv_live) * history_size, history_size,
                  action);
  }

  // Target prefill and large draft cache fills run in chunks.
  // The HTTP server drives the engine through this: it has already reset the
  // state, so this only consumes the prompt and returns the first token.
  int prefill_prompt(std::span<const int> ids, bool) {
    int first = prefill(ids);
    if (saved_recurrence)
      std::cout << "reused_prompt_tokens=" << reused_tokens << std::endl;
    return first;
  }

  // The cache-only pass has no recurrence between draft rows. The target
  // has finished reading act and wide, so dtmp may reuse the latter.
  void draft_cache_block(int base, int block, int pairs) {
    require(block >= 8 && block <= chunk && (block & (block - 1)) == 0 &&
            pairs > 0 && pairs <= block && base + pairs <= limit);
    const std::string b = "mtp_layers.0.attention.";
    const uint32_t key = uint32_t(desc_plan_.draft_base);
    active_bank = Bank::Draft;
    use(0);
    auto &te = int8.at("tok_embeddings");
    int8w32_rows<<<pairs, 64>>>(te.q, te.scales, ids_dev, pairs, D, act, te.rows);
    if (!visual_rows.empty())
      overlay(act, base + 1, pairs);
    rms_norm<<<pairs, 256>>>(act, vdev("mtp_norm_e.weight"), D);
    float *h = act + size_t(pairs) * D;
    rms_from<<<pairs, 256>>>(dhid, vdev("mtp_norm_h.weight"), h);
    draft_join<<<block, 256>>>(act, pairs, dtmp);
    HIP(hipGetLastError());

    // The K/V projection offsets vary with the block. Submit one matrix
    // at a time so each can use the paired FP32 projection kernel.
    auto project = [&](const Exl3Mat &w, const float *x, float *y) {
      push_exl3(w, x, y);
      submit_exl3(0, block, w.rate, key, descriptor::Class::Dynamic);
    };
    project(mats.at("mtp_linear"), dtmp, dx);
    rms_norm<<<block, 256>>>(dx, vdev("mtp_layers.0.attention_norm.weight"), D);
    project(mats.at(b + "wk"), dx, out);
    project(mats.at(b + "wv"), dx, out + block * 256);
    if (long_ctx) {
      push_dense(b + "indexer.wk.weight", dx, long_buf.key_raw);
      submit_dense(0, block, key + 2);
      const float *nrm = long_buf.norm + 8 * DsaLong::norm_stride + 2 * D;
      layernorm_rows<<<pairs, 256>>>(long_buf.key_norm, nrm, nrm + 128,
                                      long_buf.key_raw, 128, 128);
      pack_key_rows_t<DraftRow><<<pairs, 128>>>(long_buf.draft_rows + base,
                                                long_buf.key_norm);
      store_draft_kv<<<pairs, 256>>>(long_buf.draft_rows, base, out, 0,
                                      block * 256);
    } else {
      kv_store<<<pairs, 128>>>(out, cache + size_t(8) * dsa::top * 512,
                                block, base, 0, false);
    }
    HIP(hipGetLastError());
  }

  // A prompt position reads the following token and its own target
  // hidden state. The last target has no successor until decoding.
  void fill_draft_cache(std::span<const int> ids, int base, int block,
                        int pitch) {
    if (!mtp || sampler.active())
      return;
    const auto inputs = prefill_layout::draft_inputs(ids, block);
    const int rows = int(inputs.size());
    if (rows > 0) {
      put_ids(ids_dev, inputs.data(), rows);
      if (pitch >= 8 && !prefill_wmma() && !fuse_mode() &&
          mats.at("mtp_linear").rate == 12 &&
          mats.at("mtp_layers.0.attention.wk").rate == 12 &&
          mats.at("mtp_layers.0.attention.wv").rate == 12)
        draft_cache_block(base, pitch, rows);
      else
        for (int m = 0; m < rows; ++m)
          draft_dev(0, base + m, dhid + size_t(m) * D, true, m);
    }
    // A wider pass does not publish the carry row the way a single row does.
    if (rows < block)
      HIP(hipMemcpyAsync(dcarry, dhid + size_t(block - 1) * D,
                         D * sizeof(float), hipMemcpyDeviceToDevice, 0));
  }

  // Widest prefill block this run may use. The measured default is the full
  // chunk; UKA_NANO_PREFILL_CHUNK=8 restores the old shape for an A/B without
  // a rebuild. The rows a block covers never change a token's arithmetic, so
  // the cap is a performance knob and not a correctness one.
  static int prefill_block_limit() {
    static const int limit = [] {
      const char *e = std::getenv("UKA_NANO_PREFILL_CHUNK");
      const int n = e ? std::atoi(e) : chunk;
      if (n >= 4 && n <= chunk)
        return n;
      return chunk;
    }();
    return limit;
  }

  template <int M> void prefill_block(std::span<const int> ids, int &next) {
    require(!ids.empty());
    const int live = std::min(M, int(ids.size()));
    std::array<int, M> block;
    std::copy_n(ids.begin(), live, block.begin());
    // Independent projections may read a full tile. The duplicate does
    // not consume a token, a KV slot or any recurrent update.
    std::fill(block.begin() + live, block.end(), block[live - 1]);
    auto result = forward<M>(block, false, false, ids.size() > M, live);
    if (ids.size() <= M)
      next = result.back();
    fill_draft_cache(ids, position, live, M);
    position += live;
  }

  int prefill(std::span<const int> ids) {
    require(!position || (can_continue() && committed.matches(ids, position)));
    committed.clear();
    int next = -1;
    const int cap = prefill_block_limit();
    // The sampler tracks the complete prompt. Padding changes only
    // projection pitch, never the live count used to sample its last row.
    const bool full_prompt = !sampler.active() || sampler.position() == ids.size();
    const bool fold = !serial && !engram && !record_hits && full_prompt &&
                      !logit_dump && !prefill_wmma() && !fuse_mode() &&
                      !desc_fuse_forced_ && cap == chunk && hcp_active();
    const bool drafts = mtp && !sampler.active();
    const bool reuse = visual_rows.empty() && can_reuse();
    int save_at = -1, saved = 0, edit = 0;
    edit_at = 0;
    reused_tokens = position;
    if (saved_recurrence) {
      // Even on a live hit, consume the rollback key before overwriting rows.
      const auto hit = prompt_prefix.take(ids, drafts);
      if (reuse) {
        saved = hit.block;
        edit = hit.cut;
        if (!position && hit.end) {
          copy_recurrence(endpoint, Snapshot::Restore);
          position = reused_tokens = hit.end;
          if (drafts)
            copy_snapshot(saved_hidden, dcarry, D, Snapshot::Restore);
          if (size_t(position) == ids.size()) {
            // Reapply the full projection and this request's sampler.
            copy_snapshot(saved_hidden, dhid, D, Snapshot::Restore);
            next = head_dev<1>(false, false, 1)[0];
          }
        }
        if (position && drafts && size_t(position) < ids.size()) {
          // Committed draft rows end one before the target rows. Complete
          // that last pair with the new lookahead, even if Verify left a
          // rejected candidate there. A restored snapshot already has it.
          const int *id = &ids[size_t(position)];
          require(*id >= 0 && *id < int8.at("tok_embeddings").rows);
          put_ids(ids_dev, id, 1);
          draft_dev(0, position - 1, dcarry, true);
        }
        if (hit.end && size_t(hit.end) < ids.size()) {
          // The old endpoint is a better rollback point. The lookahead
          // has just been supplied, or is part of a live continuation.
          std::swap(endpoint, rollback);
          saved = hit.end;
        }
        if (!position && (saved || edit)) {
          copy_recurrence(edit > saved ? edit_snapshot : rollback,
                          Snapshot::Restore);
          position = reused_tokens = std::max(saved, edit);
        }
        // A previous answer can end between chunk boundaries. Schedule a
        // new checkpoint relative to it, keeping a fresh prediction row.
        int span = PromptPrefix::boundary(int(ids.size()) - position, chunk);
        if (span)
          save_at = position + span;
        edit_at = PromptPrefix::edit_point(ids, position, save_at);
      }
    }
    int last = position;
    while (position < int(ids.size())) {
      last = position;
      if (position == edit_at && edit_at > 0)
        copy_recurrence(edit_snapshot, Snapshot::Save);
      // Same stream as the state updates. Save only a new boundary,
      // leaving the snapshot intact when the suffix alone changes.
      if (position == save_at) {
        copy_recurrence(rollback, Snapshot::Save);
        saved = save_at;
        save_at = -1;
      }
      auto rest = ids.subspan(size_t(position));
      int n = int(rest.size());
      if (fold)
        n = prefill_layout::tail_pitch(n, cap);
      if constexpr (chunk >= 512) {
        if (n >= 512 && cap >= 512 && !serial) {
          prefill_block<512>(rest, next);
          continue;
        }
      }
      if (n >= 256 && cap >= 256 && !serial) {
        prefill_block<256>(rest, next);
      } else if (n >= 128 && cap >= 128 && !serial) {
        prefill_block<128>(rest, next);
      } else if (n >= 64 && cap >= 64 && !serial) {
        prefill_block<64>(rest, next);
      } else if (n >= 32 && cap >= 32 && !serial) {
        prefill_block<32>(rest, next);
      } else if (n >= 16 && cap >= 16 && !serial) {
        prefill_block<16>(rest, next);
      } else if (n >= 8 && cap >= 8 && !serial) {
        prefill_block<8>(rest, next);
      } else if (n >= 4 && !serial) {
        prefill_block<4>(rest, next);
      } else if (n >= 2 && fold) {
        prefill_block<2>(rest, next);
      } else {
        auto result = forward<1>({rest.front()}, true, false, n > 1);
        if (n == 1)
          next = result[0];
        // Every prefill row publishes the row the first round's chain starts
        // from, including the last one, which drafts nothing.
        if (mtp && !sampler.active() && rest.size() > 1) {
          put_ids(ids_dev, &rest[1], 1);
          draft_dev(0, position - 1, dhid, true);
        }
      }
    }
    // Only steps after the prompt take part in decode calibration.
    if (reuse && save_at < 0) {
      if (last < position) {
        copy_recurrence(endpoint, Snapshot::Save);
        // Cache-only draft fills preserve the target hidden rows. Only
        // the final one feeds the LM head and the next draft.
        copy_snapshot(saved_hidden, dhid + size_t(position - last - 1) * D,
                      D, Snapshot::Save);
      }
      prompt_prefix.remember_at(ids, saved, drafts, edit_at ? edit_at : edit);
    }
    edit_at = 0;
    hcp_prompt_done = true;
    return next;
  }
};

} // namespace nano
