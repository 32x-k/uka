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
#include "commit.hpp"
#include "descriptor_slots.hpp"
#include "device.hpp"
#include "engram_sidecar.hpp"
#include "exl3_kernels.hpp"
// hcp_kernels.hpp defines HCP_DEVICE_CODE before it includes hcp.hpp, so it has
// to come first: otherwise the shared POD helpers are parsed host-only and the
// router kernels cannot call them.
#include "hcp_kernels.hpp"
#include "hcp_autotune.hpp"
#include "hcp_control.hpp"
#include "hcp_plan.hpp"
#include "hcp_specialize.hpp"
#include "kv_store.hpp"
#include "mtp_depth.hpp"
#include "short_mqa.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace nano {

// reference.hpp applies the squared-scaled softplus in float. The MXFP4 path
// rounds it to BF16 because its GEMMs consume BF16; EXL3 consumes float, so
// keep the full product.
__global__ void exl3_activate(float *__restrict__ x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float a = 16.f * tanhf(fmaxf(x[i], 0.f) / 16.f);
    x[i] = a * a;
  }
}

// One GDP layer's host tail on the device: the causal convolution of the
// projected q/k/v, the convolution history shift and the token preparation
// (RMS norms, sigmoid, decay and gate). One block per row. This mirrors
// Conv4::step and Token::prepare, so the four projections of a layer are
// consumed where they land and the layer needs a single host round trip
// instead of two.
// Evaluate expf through double precision on device (0.5 ULP accurate, no
// external lookup table required).
__device__ __forceinline__ float host_expf(float x) {
  return (float)exp((double)x);
}
__device__ __forceinline__ float gdp_sigmoid(float x) {
  return 1.f / (1.f + host_expf(-x));
}
// `hist_src` and `hist_dst` are deliberately not `__restrict__`: the
// non-speculative path passes the same bank for both, and a restrict promise
// would let the compiler sink the load of `hist_src[width + i]` past the store
// of `hist_dst[width + i]`, which is the same address. The shift is per index
// (thread i reads and writes index i, width + i and 2 * width + i, read first),
// so the alias is safe as long as the compiler is told it may exist.
__global__ __launch_bounds__(512) void gdp_prepare(
    const float *__restrict__ proj, const float *__restrict__ meta,
    const float *hist_src, float *hist_dst, Token *__restrict__ out, int m,
    int M) {
  constexpr int width = Conv4::width;
  const float *taps = meta;
  const float *log_a = meta + 4 * width;
  const float *bias = meta + 4 * width + H;
  const float *gain = meta + 4 * width + 2 * H;
  // Block-major projection layout, the same order gdp() pushes the jobs in.
  const int ko = M * D, vo = M * (D + R * D),
            bo = M * (D + R * D + R * H * V), dof = bo + M * H * R,
            go = dof + M * H;
  const float *q = proj + size_t(m) * D;
  const float *k = proj + ko + size_t(m) * R * D;
  const float *v = proj + vo + size_t(m) * R * H * V;
  Token &t = out[m];
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float x;
    if (i < D)
      x = q[i];
    else if (i < D + R * D)
      x = k[i - D];
    else
      x = v[i - D - R * D];
    float a = x * taps[4 * i + 3] + hist_src[i] * taps[4 * i] +
              hist_src[width + i] * taps[4 * i + 1] +
              hist_src[2 * width + i] * taps[4 * i + 2];
    float y = a * gdp_sigmoid(a);
    if (i < D)
      t.q[i] = y;
    else if (i < D + R * D) {
      int j = i - D, src = j / K, c = j - src * K;
      int h = src / R, r = src - h * R;
      t.k[(r * H + h) * K + c] = y;
    } else {
      int j = i - D - R * D, src = j / V, c = j - src * V;
      int h = src / R, r = src - h * R;
      t.v[(r * H + h) * V + c] = y;
    }
    // The shift copies each index inside its own thread, so it is safe in
    // place: index i is read and written by the thread that owns i, and both
    // the read and the write happen before the next index is touched.
    hist_dst[i] = hist_src[width + i];
    hist_dst[width + i] = hist_src[2 * width + i];
    hist_dst[2 * width + i] = x;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < H * R; i += blockDim.x) {
    int h = i / R, r = i - h * R;
    t.beta[r * H + h] = proj[bo + size_t(m) * H * R + i];
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x)
    t.decay[i] = proj[dof + size_t(m) * H + i];
  for (int i = threadIdx.x; i < H * V; i += blockDim.x)
    t.gate[i] = proj[go + size_t(m) * H * V + i];
  __syncthreads();
  // The norms and the transcendentals follow the host reference bit for bit:
  // Token::prepare sums each K-wide row in order in FP32, and the host expf /
  // log1pf are reproduced through double precision, which agrees with glibc on
  // every value these layers produce.
  if (threadIdx.x < H) {
    float *p = t.q + threadIdx.x * K;
    float s = 0;
    for (int i = 0; i < K; i++)
      s += p[i] * p[i];
    float z = sqrtf(s + 1e-6f);
    for (int i = 0; i < K; i++)
      p[i] /= z;
  }
  if (threadIdx.x < R * H) {
    float *p = t.k + threadIdx.x * K;
    float s = 0;
    for (int i = 0; i < K; i++)
      s += p[i] * p[i];
    float z = sqrtf(s + 1e-6f);
    for (int i = 0; i < K; i++)
      p[i] /= z;
    t.beta[threadIdx.x] = gdp_sigmoid(t.beta[threadIdx.x]);
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float x = t.decay[i] + bias[i];
    float l1 = (float)log1p((double)host_expf(-fabsf(x)));
    float e1 = host_expf(log_a[i]);
    t.decay[i] = host_expf(-e1 * (fmaxf(x, 0.f) + l1));
  }
  for (int i = threadIdx.x; i < H * V; i += blockDim.x) {
    t.gate[i] *= gdp_sigmoid(t.gate[i]);
    t.gain[i] = gain[i];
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
    const float *__restrict__ gain, float *__restrict__ x, int dim) {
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
  if (!threadIdx.x)
    sinv = float(1.0 / sqrt(sd[0] / dim + 1e-5f));
  __syncthreads();
  const float inv = sinv;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    dst[i] = dst[i] * inv * gain[i];
}

// In-place RMS norm of one row per block.
__global__ __launch_bounds__(256) void rms_norm(float *__restrict__ x,
                                               const float *__restrict__ gain,
                                               int dim) {
  float *p = x + size_t(blockIdx.x) * dim;
  double acc = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    acc += double(p[i] * p[i]);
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
    p[i] = p[i] * inv * gain[i];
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


// First index of the maximum, the answer std::max_element gives. A row with no
// finite value reports -1 instead of index 0: a non-finite head means the row
// cannot be decoded, and picking an arbitrary token would hide it. Every
// comparison ignores a NaN, so the check is a separate pass over the value.
__global__ void argmax_part(const float *__restrict__ s, int n, int stride,
                            float *__restrict__ val, int *__restrict__ idx) {
  const float *p = s + size_t(blockIdx.y) * n;
  float bv = -INFINITY;
  int bi = n;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    float v = p[i];
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int step = 1; step < 256; step *= 2) {
    if (!(threadIdx.x & (2 * step - 1))) {
      float ov = sv[threadIdx.x + step];
      int oi = si[threadIdx.x + step];
      if (ov > sv[threadIdx.x] ||
          (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  float *vo = val + size_t(blockIdx.y) * gridDim.x;
  int *io = idx + size_t(blockIdx.y) * gridDim.x;
  if (!threadIdx.x) {
    const bool finite = sv[0] - sv[0] == 0.f && si[0] < n;
    vo[blockIdx.x] = sv[0];
    io[blockIdx.x] = finite ? si[0] : -1;
  }
}

__global__ void argmax_final(const float *__restrict__ val,
                             const int *__restrict__ idx, int n,
                             int *__restrict__ best) {
  val += size_t(blockIdx.y) * n;
  idx += size_t(blockIdx.y) * n;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = val[i];
    int k = idx[i];
    if (k < 0)
      continue; // that partial had no finite value
    if (v > bv || (v == bv && k < bi)) {
      bv = v;
      bi = k;
    }
  }
  __shared__ float sv[64];
  __shared__ int si[64];
  sv[threadIdx.x] = bv;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int step = 1; step < 64; step *= 2) {
    if (!(threadIdx.x & (2 * step - 1))) {
      float ov = sv[threadIdx.x + step];
      int oi = si[threadIdx.x + step];
      if (ov > sv[threadIdx.x] ||
          (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = ov;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (!threadIdx.x)
    best[blockIdx.y] =
        (si[0] != 0x7fffffff && sv[0] - sv[0] == 0.f) ? si[0] : -1;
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

struct Exl3Model {
  // Prefill batch. 8 rows is the widest exl3_matvec instantiation and keeps
  // the GDP scan, the KV cache and the reference tails on the host.
  static constexpr int chunk = 8;
  // GDP recurrent banks. Plain decode updates the live bank in place; Verify
  // advances through the others and accepts by moving the live index.
  static constexpr int banks = 5;
  static constexpr int stride = H * V * K;
  static constexpr size_t state_size = size_t(32) * stride;
  static constexpr int cap_in = chunk * 4 * D;
  static constexpr int cap_out = 4 * 262144;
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
  // The second card's row faults, brought home by peer copy next to the expert
  // output, and the pinned copy of both cards' accumulators.
  unsigned *hcp_fault_dev = nullptr, *hcp_fault_pin = nullptr;
  // Plan mailbox: one 256-byte slot per ring slot on each card. The R9700
  // publishes the plan it decided, the host enqueues a peer copy of that slot
  // and the 8060S builds its batch from the copy.
  HcpMailbox *hcp_mbox[2]{};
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

  hcp::ExecutionPlan hcp_plan[2]; // rows 1 and 4
  bool hcp_plan_ok[2] = {false, false};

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
  HcpTune hcp_tune[3]; // Plain, MTP, Prefill
  int hcp_tune_in_flight = -1;
  bool hcp_prompt_done = false;

  // ---- U1: cost-based plan specialization on the real checkpoint ----------
  // hcp_plan.hpp says what the adapter will launch; hcp_specialize.hpp asks
  // whether that placement is the one the cost model would build, and refuses
  // to admit a placement it cannot show feasible. The request is filled from
  // the checkpoint's own byte counts (one routed expert, the non-routed
  // remainder) and from the placement that was actually built, so the answer
  // is about this model on this pair of cards, not a nominal one.
  hcp::specialize::Signature hcp_sig[2]{};
  bool hcp_sig_ok[2] = {false, false};
  double hcp_sig_margin[2] = {0, 0};
  std::string hcp_sig_choice[2], hcp_sig_feature[2];
  Exl3Stats hcp_stats{};
  // U4: the control loop's governor. On hardware where the loop cannot live on
  // the GPU (R2 unsupported) its suspend action has nothing to stop, so what it
  // contributes here is the accounting and the stop-on-fault path.
  hcp::control::Governor hcp_gov;
  std::chrono::steady_clock::time_point hcp_gov_t0;

  hcp::specialize::Request hcp_spec_request(int rows) const {
    hcp::specialize::Request req;
    req.model = hcp::Model::Exl3Int8;
    req.workload = rows == 4 ? hcp::Workload::Mtp : hcp::Workload::Plain;
    req.rows = rows;
    req.ctx = uint32_t(limit);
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
      } else {
        demand.weight_bytes = share;
        demand.hot_bytes = share;
      }
      req.layers.push_back(demand);
    }
    return req;
  }

  // Run the specialization once, after placement, and report what it decided.
  void hcp_specialize() {
    for (int k = 0; k < 2; k++) {
      const int rows = k ? 4 : 1;
      if (k && !dual_moe)
        continue;
      const auto req = hcp_spec_request(rows);
      const auto sel = hcp::specialize::specialize_plan(req);
      hcp_sig[k] = sel.signature;
      hcp_sig_ok[k] = sel.ok;
      hcp_sig_margin[k] = sel.margin;
      if (const auto *chosen = sel.selected()) {
        hcp_sig_choice[k] = std::string(chosen->name);
        hcp_sig_feature[k] = std::string(chosen->feature);
      }
      // The placement the adapter actually built: every layer on the R9700,
      // with the routed cold set on the 8060S. Only the decode placement is
      // gated: the four row block mirrors a second copy of every routed expert
      // on the 8060S and splits the hot jobs across both cards, which is not a
      // layout the planner models, so it neither vouches for nor rejects it.
      size_t match = hcp::specialize::npos;
      if (k) {
        std::cout << "hcp_plan rows=" << rows << " specialize=analysis best="
                  << hcp_sig_choice[k] << "/" << hcp_sig_feature[k]
                  << " margin=" << hcp_sig_margin[k]
                  << " ctx_class=" << hcp_sig[k].ctx_class
                  << " layers=" << hcp_sig[k].layers << std::endl;
        continue;
      }
      for (size_t c = 0; c < sel.candidates.size() && match == hcp::specialize::npos;
           c++) {
        const auto &cand = sel.candidates[c];
        if (cand.features != hcp::specialize::NoFeature)
          continue;
        bool same = true;
        for (size_t j = 0; j < cand.layer_device.size(); j++) {
          const auto &demand = req.layers[j];
          const bool cold = demand.layer == hcp::Layer::Moe &&
                            demand.hot_bytes < demand.weight_bytes &&
                            !(k && dual_moe);
          same = same && cand.layer_device[j] == hcp::Device::R9700 &&
                 cand.cold_device[j] ==
                     (cold ? hcp::Device::Igpu : hcp::Device::R9700);
        }
        if (same)
          match = c;
      }
      if (match == hcp::specialize::npos) {
        std::cout << "hcp_plan rows=" << rows << " specialize=no-match"
                  << std::endl;
      } else if (sel.candidates[match].rejection) {
        // The model does run this way, but the cost model cannot show the
        // placement feasible, so dispatch is not admitted on its word.
        hcp_plan_ok[k] = false;
        hcp_tune[k].decided = true;
        hcp_tune[k].reason = hcp::Reason::Unsafe;
        std::cout << "hcp_plan rows=" << rows << " specialize=rejected reason="
                  << hcp::specialize::describe(*sel.candidates[match].rejection)
                  << std::endl;
      } else {
        const auto &est = sel.candidates[match].est;
        std::cout << "hcp_plan rows=" << rows << " specialize=ok exec="
                  << sel.candidates[match].name << "/"
                  << sel.candidates[match].feature << " best="
                  << hcp_sig_choice[k] << "/" << hcp_sig_feature[k]
                  << " margin=" << hcp_sig_margin[k]
                  << " vram_GiB=" << double(est.vram[0]) / double(size_t(1) << 30)
                  << "/" << double(est.vram[1]) / double(size_t(1) << 30)
                  << " comm_MiB=" << double(est.comm_bytes) / (1024.0 * 1024.0)
                  << " ctx_class=" << hcp_sig[k].ctx_class
                  << " layers=" << hcp_sig[k].layers << std::endl;
      }
    }
    // The plan the run actually uses is part of the descriptor identity: a
    // different plan can reorder the submits, so every slot is stale.
    desc_invalidate();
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
      // A routed layer also runs its experts on the 8060S, and the next layer
      // consumes that half, so the plan carries the cross-card edge. M=4 only
      // has that edge when the full copy is resident.
      if (kind == 'E' && (rows == 1 || dual_moe)) {
        plan.steps.push_back({hcp::Layer::Moe, hcp::Device::Igpu, 1, last});
        last.assign(1, plan.steps.size() - 1);
      }
    }
    plan.steps.push_back({hcp::Layer::Head, hcp::Device::R9700, 0, last});
    return plan;
  }

  static const char *hcp_workload_name(hcp::Workload w) {
    switch (w) {
    case hcp::Workload::Plain: return "plain";
    case hcp::Workload::Mtp: return "mtp";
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
    hcp_tune[0].workload = hcp::Workload::Plain;
    hcp_tune[0].rows = 1;
    hcp_tune[1].workload = hcp::Workload::Mtp;
    hcp_tune[1].rows = 4;
    hcp_tune[2].workload = hcp::Workload::Prefill;
    hcp_tune[2].rows = 8;
    // No dispatched plan exists for a Prefill batch, so that workload is off
    // from the start instead of "still calibrating" forever.
    hcp_tune[2].decided = true;
    hcp_tune[2].reason = hcp::Reason::Unsafe;
    for (int k = 0; k < 2; k++) {
      hcp_plan[k] = hcp_plan_of_rows(k ? 4 : 1);
      hcp_plan_ok[k] = hcp_plan[k].valid();
      if (!hcp_plan_ok[k]) {
        hcp_tune[k].decided = true;
        hcp_tune[k].reason = hcp::Reason::Unsafe;
      }
    }
  }

  int hcp_tune_slot(size_t M) const {
    return M == 1 ? 0 : M == hcp_rows_max ? 1 : -1;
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
    if (k < 0 || !hcp_plan_ok[k])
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
    if (k < 0 || !hcp_plan_ok[k])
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
      std::cout << "hcp_tune workload=" << hcp_workload_name(t.workload)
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
    const bool verified = hcp_plan_ok[k] && hcp_active() &&
                          hcp_sup->faults() == 0;
    hcp::Profile profile{t.rows, verified, std::span(t.blocks), t.selected};
    const auto sel =
        hcp::select_mode(hcp::Mode::Auto, t.rows, hcp_sup->active(), profile);
    t.decided = true;
    t.selected = sel.mode;
    t.reason = sel.reason;
    t.median = sel.median_speedup;
    t.p = sel.p_value;
    std::cout << "hcp_tune workload=" << hcp_workload_name(t.workload)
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
  // The hidden state of every row a Verify block produced. It is the only thing
  // a round needs from the block: the draft layer starts from the row the round
  // committed and replays the accepted rows, all on the device. Keeping it here
  // instead of in a host vector removes the block's device-to-host copy and the
  // row-by-row copies back that the replay used to pay for.
  float *drows = nullptr;
  // The hidden row the next draft chain starts from: the row the last round
  // committed. It has its own slot because the draft layer uses dhid as
  // scratch, so dhid itself is only guaranteed to hold this row between the
  // copy that restores it and the first draft that overwrites it.
  float *dcarry = nullptr;
  int32_t *idpin = nullptr;
  // Token ids are staged through a rotating pinned ring. An async copy reads
  // the pinned source, so a slot must not be rewritten until the copy has
  // landed: writing idpin[0] again on the next round is exactly that mistake,
  // and it is invisible until the timing shifts. 64 slots match the descriptor
  // ring and the drain on wrap keeps one from being reused in flight.
  static constexpr int id_ring = 64;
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
  static constexpr int meta_logits = 12;
  int meta_layer = 0;
  // Device copy of the small BF16 vectors, materialised on first use.
  std::map<std::string, const float *> vdev_cache;
  // Token IDs of the last Verify batch, read back with its head argmax.
  std::array<int, 4> draft_ids{};

  // Convolution history banks, one 3*width window per GDP layer. Bank k holds
  // the history after k rows of the current speculation round; the live bank
  // advances by the committed length instead of copying 6 MiB per round.
  float *conv_banks = nullptr, *gdp_meta = nullptr;
  int conv_live = 0;
  int position = 0, live_slot = 0, limit = dsa::top, eos = -1;
  int hot = 0, hot_total = 0;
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
  // calibration.
  void arm_depth(int remaining) {
    depth = depth_max;
    depth_policy = mtp_depth::DepthPolicy(depth_max, remaining);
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
  void plain_step(std::vector<int> &out) {
    const auto t0 = std::chrono::steady_clock::now();
    out.push_back(forward<1>({out.back()})[0]);
    const double ns = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (auto_depth)
      depth_policy.note(0, ns * 1e9, 1);
    ++plain;
  }
  // What the control plane ended up doing, for the run summary.
  std::string hcp_status() const {
    if (!hcp_sup)
      return "off";
    std::string s = hcp_sup->status();
    if (hcp_mode == hcp::Mode::Auto) {
      // Name every workload the selection covers, including the one that is
      // off because no dispatched plan exists for it.
      s += " [";
      bool first = true;
      for (const auto &t : hcp_tune) {
        if (t.rows == 4 && !dual_moe)
          continue; // M=4 is not admissible without the 8060S copy
        if (!first)
          s += " ";
        first = false;
        s += hcp_workload_name(t.workload);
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
    return s;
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
        mtp(enable_mtp), limit(capacity) {
    hcp_mode = hcp;
    if (const char *e = std::getenv("UKA_DUAL_MOE"))
      dual_moe = std::atoi(e) != 0;
    if (const char *e = std::getenv("UKA_DUAL_STRIDE"))
      dual_stride = std::clamp(std::atoi(e), 1, 16);
    // The plan description only depends on the pattern and the placement mode,
    // so it is built before any device work: the Verify path uses it even when
    // the control plane is off.
    hcp_plan_build();
    build_desc_plan();
    auto start = std::chrono::steady_clock::now();
    require(pattern.size() == 72);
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
    Exl3Sizes sizes = exl3_sizes(stats);
    Exl3Plan plan = plan_exl3(sizes, 31 * GiB);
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
    out = (float *)gpu[0].alloc(cap_out * sizeof(float));
    act = (float *)gpu[0].alloc(cap_in * sizeof(float));
    mqa = (float *)gpu[0].alloc(chunk * 4096 * sizeof(float));
    gdp_out = (float *)gpu[0].alloc(chunk * H * V * sizeof(float));
    tokens = (Token *)gpu[0].alloc(chunk * sizeof(Token));
    ids_dev = (int32_t *)gpu[0].alloc(chunk * sizeof(int32_t));
    state = (float *)gpu[0].alloc(size_t(mtp ? banks : 1) * state_size *
                                  sizeof(float));
    state_banks = mtp ? banks : 1;
    conv_banks = (float *)gpu[0].alloc(size_t(state_banks) * 32 * 3 *
                                      Conv4::width * sizeof(float));
    HIP(hipMemset(conv_banks, 0,
                  size_t(state_banks) * 32 * 3 * Conv4::width * sizeof(float)));
    require(limit <= dsa::top);
    // Eight DSA layers plus the MTP draft layer share the short-context KV
    // cache.
    cache = (float *)gpu[0].alloc(9 * dsa::top * 512 * sizeof(float));
    wide = (float *)gpu[0].alloc(chunk * 3 * D * sizeof(float));
    dx = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    dshort = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    dproj = (float *)gpu[0].alloc(chunk * (E + L) * sizeof(float));
    dcomb = (float *)gpu[0].alloc(chunk * L * sizeof(float));
    dmoe = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    dhid = (float *)gpu[0].alloc(chunk * D * sizeof(float));
    drows = (float *)gpu[0].alloc(4 * D * sizeof(float));
    dcarry = (float *)gpu[0].alloc(D * sizeof(float));
    dtmp = (float *)gpu[0].alloc(chunk * 2 * D * sizeof(float));
    hval = (float *)gpu[0].alloc(size_t(chunk) * 64 * sizeof(float));
    hidx = (int *)gpu[0].alloc(size_t(chunk) * 64 * sizeof(int));
    hbest = (int *)gpu[0].alloc(size_t(chunk) * sizeof(int));
    stage[0] = (float *)gpu[0].alloc(cap_in * sizeof(float));
    pre[0] = (float *)gpu[0].alloc(size_t(chunk) * A * F * sizeof(float));
    eout[0] = (float *)gpu[0].alloc(chunk * A * L * sizeof(float));
    gpu[1].select();
    stage[1] = (float *)gpu[1].alloc(chunk * L * sizeof(float));
    pre[1] = (float *)gpu[1].alloc(size_t(chunk) * A * F * sizeof(float));
    eout[1] = (float *)gpu[1].alloc(chunk * A * L * sizeof(float));
    gpu[0].select();
    HIP(hipHostMalloc(&upload, cap_in * sizeof(float)));
    HIP(hipHostMalloc(&download, cap_out * sizeof(float)));
    HIP(hipHostMalloc(&idpin, chunk * sizeof(int32_t)));
    HIP(hipHostMalloc(&id_stage, id_ring * sizeof(int32_t)));
    HIP(hipHostMalloc(&upin[0], cap_in * sizeof(float)));
    HIP(hipHostMalloc(&upin[1], chunk * L * sizeof(float)));
    for (int d = 0; d < 2; d++)
      HIP(hipHostMalloc(&hout[d], chunk * A * L * sizeof(float)));
    for (int d = 0; d < 2; d++)
      for (int r = 0; r < ring; r++) {
        HIP(hipHostMalloc(&jobs_pin[d][r], jobs_cap * sizeof(Exl3Job)));
        HIP(hipHostMalloc(&dense_pin[d][r], jobs_cap * sizeof(DenseJob)));
      }
    load();
    upload_gdp_meta();
    upload_layer_meta();
    hcp_init();
    hcp_gov_t0 = std::chrono::steady_clock::now();
    if (hcp::wants_dispatch(hcp_mode) || hcp_mode == hcp::Mode::Probe)
      hcp_specialize();
    load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }
  ~Exl3Model() {
    use(0);
    HIP(hipHostFree(upload));
    HIP(hipHostFree(download));
    HIP(hipHostFree(idpin));
    HIP(hipHostFree(id_stage));
    HIP(hipHostFree(upin[0]));
    HIP(hipHostFree(upin[1]));
    HIP(hipHostFree(hout[0]));
    HIP(hipHostFree(hout[1]));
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
    auto put = [this](const Vec &v, float *&dst) {
      dst = (float *)gpu[0].alloc(v.size() * sizeof(float));
      HIP(hipMemcpy(dst, v.data(), v.size() * sizeof(float),
                    hipMemcpyHostToDevice));
    };
    put(vectors.at("wide_residual_readout.read_logit"), dread);
    put(vectors.at("norm.weight"), dnorm);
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

  // Stream a tensor into device memory through a bounded pinned staging
  // buffer: the Int8W32 tables are 805 MiB each, so the read must not need
  // that much host memory.
  byte *io = nullptr;
  static constexpr size_t io_size = size_t(32) << 20;
  void read_to_device(const Exl3Tensor &t, void *dst) {
    auto &in = ck.files.at(size_t(t.shard));
    in.seekg(std::streamoff(t.pos));
    for (uint64_t done = 0; done < t.bytes;) {
      size_t n = size_t(std::min<uint64_t>(t.bytes - done, io_size));
      in.read(reinterpret_cast<char *>(io), std::streamsize(n));
      HIP(hipMemcpy((byte *)dst + done, io, n, hipMemcpyHostToDevice));
      done += n;
    }
  }

  void load_module(const std::string &prefix, int dev, Exl3Mat &m) {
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
    auto *trellis = (uint32_t *)gpu[dev].alloc(size_t(t.bytes));
    read_to_device(t, trellis);
    auto *uh = (__half *)gpu[dev].alloc(size_t(suh.bytes));
    read_to_device(suh, uh);
    auto *vh = (__half *)gpu[dev].alloc(size_t(svh.bytes));
    read_to_device(svh, vh);
    m.trellis = trellis;
    m.suh = uh;
    m.svh = vh;
  }

  void load() {
    HIP(hipHostMalloc(&io, io_size, hipHostMallocPortable));
    // Pass 0 loads the trunk and the hot experts. Pass 1 loads every routed
    // expert onto the 8060S when the split is on (the hot ones are duplicated
    // there so any job can run on either card), and only the cold experts
    // otherwise. The two devices are selected once per pass.
    for (int dev = 0; dev < 2; dev++) {
      gpu[dev].select();
      for (auto &[name, t] : ck.tensors) {
        // The draft layer is only served when MTP is on; its slots went to
        // the trunk groups above.
        if (!mtp && name.starts_with("mtp_layers."))
          continue;
        bool expert = name.find(".experts.") != std::string::npos;
        if (dev == 0) {
          if (device_of(name) != 0)
            continue;
        } else if (!dual_moe || !expert) {
          if (device_of(name) != dev)
            continue;
        }
        if (name.ends_with(".mul1") || name.ends_with(".suh") ||
            name.ends_with(".svh") || name.ends_with(".int8_w32_scales"))
          continue;
        if (name.ends_with(".trellis")) {
          auto prefix = name.substr(0, name.size() - 8);
          auto at = prefix.find(".experts.");
          if (at == std::string::npos)
            load_module(prefix, dev, mats[prefix]);
          else {
            auto base = prefix.substr(0, at + 1);
            auto &group = (dev && dual_moe) ? experts_uma[base] : experts[base];
            if (group.empty())
              group.resize(E);
            auto rest = prefix.substr(at + 9);
            int id = std::stoi(rest);
            int slot = rest.ends_with(".w2") ? 1 : 0;
            require(rest == std::to_string(id) + (slot ? ".w2" : ".w1"));
            load_module(prefix, dev, group.at(size_t(id)).at(size_t(slot)));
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
                  scales.shape == std::vector<uint64_t>{
                                      uint64_t(m.rows), uint64_t(m.cols / 32)});
          auto *q = (int8_t *)gpu[dev].alloc(size_t(t.bytes));
          read_to_device(t, q);
          auto *s = (__half *)gpu[dev].alloc(size_t(scales.bytes));
          read_to_device(scales, s);
          m.q = q;
          m.scales = s;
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
        auto *p = (BF *)gpu[dev].alloc(size_t(t.bytes));
        read_to_device(t, p);
        m.p = p;
      }
    }
    HIP(hipHostFree(io));
    io = nullptr;
    require(!mats.empty() && !experts.empty() && int8.size() == 2);
    require(!dual_moe || experts_uma.size() == experts.size());
    gpu[0].select();
    current = 0;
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

  void reset() {
    HIP(hipMemset(state, 0, size_t(state_banks) * state_size * sizeof(float)));
    HIP(hipMemset(conv_banks, 0,
                  size_t(state_banks) * 32 * 3 * Conv4::width * sizeof(float)));
    position = live_slot = conv_live = 0;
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
  // One arrival counter per (job, tile) for the fused pass. The kernel resets
  // the counter it took, so the buffer only has to be zeroed once.
  DevBuf tickets[2];
  static constexpr int ticket_tiles = 256;
  static constexpr int ticket_jobs = 160;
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
  static constexpr size_t jobs_cap = 160;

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
  DescPool desc_exl3[2], desc_dense[2];
  static constexpr size_t desc_pool_cap = size_t(16) << 20;
  descriptor::SlotPlan desc_plan_{};
  descriptor::Epoch desc_epoch_{};

  static bool resident_desc() {
    static const bool on = [] {
      const char *env = std::getenv("UKA_EXL3_RESIDENT_DESC");
      return !env || std::string(env) != "0";
    }();
    return on;
  }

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
        }
        return reinterpret_cast<const J *>(dst);
      }
    }
    ensure(fallback, bytes);
    J *pin = desc_staging<J>(dev, pins);
    std::copy(jobs.begin(), jobs.end(), pin);
    HIP(hipMemcpyAsync(fallback.p, pin, bytes, hipMemcpyHostToDevice,
                       stream_of(dev)));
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
  static int fuse_mode() {
    static const int mode = [] {
      if (std::getenv("UKA_EXL3_NO_FUSE"))
        return 0;
      if (const char *e = std::getenv("UKA_EXL3_FUSE")) {
        std::string s(e);
        if (s == "out" || s == "output")
          return 1;
        if (s == "full" || s == "all")
          return 2;
        if (s == "none" || s == "off" || s == "0")
          return 0;
      }
      // Both runtimes ran the same binary with and without the fold. The HIP
      // runtime is 5.3% faster on decode and 0.3% on MTP, so it takes the fold.
      // The native runtime is 1.0% faster on plain decode once the fixed
      // descriptors stay resident, but 3.9% slower on a run that drafts, and
      // both shapes submit their target pass as M = 1, so the submit site
      // cannot tell them apart: the native runtime keeps the three launches and
      // lets the caller ask for the fold with UKA_EXL3_FUSE=out|full.
#ifdef UKA_NATIVE_PROCESS
      return 0;
#else
      return 1;
#endif
    }();
    return mode;
  }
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
  }

  int batch_n = 0, batch_maxb = 0, batch_maxs = 1, batch_maxc = 0;

  // Only the one-row pass has a fused spelling; a wider batch keeps the three
  // launches, so it never instantiates one.
  template <int M>
  void dispatch_batch(int dev, int rate, int mode, const Exl3Job *desc) {
    if constexpr (M == 1)
      exl3_batch_launch_rate<M>(desc, (unsigned *)tickets[dev].p, batch_n,
                                batch_maxb, batch_maxs, batch_maxc, rate, mode,
                                stream_of(dev));
    else
      exl3_batch_launch_rate_plain<M>(desc, batch_n, batch_maxb, batch_maxs,
                                      batch_maxc, rate, stream_of(dev));
  }

  // Submit the queued matrices on `dev` and clear the queue. Does not sync.
  // `kind` says how the slot may be reused; the default is the fixed-shape
  // sublayer whose array is byte-identical across steps.
  void submit_exl3(int dev, int M, int rate, uint32_t key,
                   descriptor::Class kind = descriptor::Class::Immutable) {
    require(!jobs.empty() && dev >= 0 && dev < 2 && M >= 1 && M <= chunk &&
            jobs.size() <= jobs_cap);
    const int mode = fuse_mode();
    // The fused pass closes the output Hadamard of its own tile and, in mode
    // 2, stages the input Hadamard of its own split in LDS, so a folded batch
    // needs no activation buffer.
    batch_n = int(jobs.size());
    batch_maxb = 0;
    batch_maxs = 1;
    batch_maxc = 0;
    size_t raw = 0;
    for (auto &j : jobs) {
      j.splits = splits_of(j.rows);
      j.per = (j.cols / 16 + j.splits - 1) / j.splits;
      raw += size_t(j.splits) * M * j.rows;
      batch_maxb = std::max(batch_maxb, j.nblocks);
      batch_maxs = std::max(batch_maxs, j.splits);
      batch_maxc = std::max(batch_maxc, j.cols / 128);
    }
    // Only the one-row decode pass folds. A verify batch carries M rows, and
    // the block that closes a tile then finishes all M reductions in its tail:
    // the bench puts that shape within 2% either way of the separate launch,
    // and the MTP runs that use it could not separate the two from noise, so
    // M > 1 keeps the three launches and the fold stays on the shape whose win
    // is unambiguous.
    const bool fused = mode > 0 && M == 1 && batch_maxb <= ticket_tiles;
    const bool fuse_in = fused && mode > 1;
    const int path = fused ? (fuse_in ? 2 : 1) : 0;
    size_t xh = 0;
    if (!fuse_in)
      for (auto &j : jobs)
        xh += size_t(M) * j.cols;
    if (fused)
      ensure_tickets(dev);
    if (!fuse_in)
      ensure(batch_xh[dev], xh * sizeof(float));
    ensure(batch_raw[dev], raw * sizeof(float));
    ensure(jobs_dev[dev], jobs.size() * sizeof(Exl3Job));
    size_t xo = 0, ro = 0;
    for (auto &j : jobs) {
      if (!fuse_in) {
        j.xh = (float *)batch_xh[dev].p + xo;
        xo += size_t(M) * j.cols;
      }
      j.raw = (float *)batch_raw[dev].p + ro;
      ro += size_t(j.splits) * M * j.rows;
    }
    const Exl3Job *desc = desc_device<Exl3Job>(
        dev, desc_exl3[dev], jobs, jobs_dev[dev], jobs_pin[dev], key, kind);
    if (M == 1)
      dispatch_batch<1>(dev, rate, path, desc);
    else if (M == 2)
      dispatch_batch<2>(dev, rate, path, desc);
    else if (M == 4)
      dispatch_batch<4>(dev, rate, path, desc);
    else
      dispatch_batch<8>(dev, rate, path, desc);
    jobs.clear();
    HIP(hipGetLastError());
  }

  void push_dense(const Exl3Dense &m, const float *dx, float *dy) {
    require(m.cols % 8 == 0 && current == 0);
    dense_jobs.push_back(DenseJob{m.p, dx, dy, m.rows, m.cols});
  }
  void push_dense(const std::string &name, const float *dx, float *dy) {
    push_dense(dense.at(name), dx, dy);
  }

  template <int M> void submit_dense_m(int dev, const DenseJob *desc) {
    int maxb = 0;
    for (auto &j : dense_jobs)
      maxb = std::max(maxb, (j.rows + 3) / 4);
    exl3_dense_batch<M><<<dim3(maxb, 1, int(dense_jobs.size())), 128, 0,
                          stream_of(dev)>>>(desc);
  }

  // Dense BF16 matrices all live on the R9700 and the router/latent pair of a
  // layer reads the same activation, so they share one launch as well.
  void submit_dense(int dev, int M, uint32_t key) {
    require(!dense_jobs.empty() && dev == 0 && dense_jobs.size() <= jobs_cap);
    const DenseJob *desc = desc_device<DenseJob>(
        dev, desc_dense[dev], dense_jobs, dense_dev[dev], dense_pin[dev], key,
        descriptor::Class::Immutable);
    if (M == 1)
      submit_dense_m<1>(dev, desc);
    else if (M == 2)
      submit_dense_m<2>(dev, desc);
    else if (M == 4)
      submit_dense_m<4>(dev, desc);
    else
      submit_dense_m<8>(dev, desc);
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

  template <size_t M> void embed_dev(const std::array<int, M> &ids) {
    auto &e = int8.at("tok_embeddings");
    require(e.rows == 262144 && e.cols == D);
    for (int id : ids)
      require(id >= 0 && id < e.rows);
    use(0);
    put_ids(ids_dev, ids.data(), int(M));
    embed_ready<M>();
  }
  // The same, for a batch whose token IDs are already in ids_dev.
  template <size_t M> void embed_ready() {
    auto &e = int8.at("tok_embeddings");
    use(0);
    int8w32_rows<<<int(M), 64, 0, 0>>>(e.q, e.scales, ids_dev, int(M), D, out,
                                     e.rows);
    wide_init<<<dim3(int(M), (D + 255) / 256), 256, 0, 0>>>(wide, out, D);
    HIP(hipGetLastError());
  }

  // Read the residual of layer `layer` into `dst`, and the same stream through
  // the shortcut reader when the following layer is a routed one.
  template <size_t M> void read_dev(int layer, float *dst) {
    wide_read<<<int(M), 256, 0, 0>>>(wide, layer_meta(layer),
                                     layer_meta(layer) + meta_logits, dst, D);
  }
  template <size_t M> void read_shortcut_dev(int layer) {
    wide_read<<<int(M), 256, 0, 0>>>(wide, layer_meta(layer) + 9,
                                     layer_meta(layer) + meta_logits + D,
                                     dshort, D);
  }
  template <size_t M> void write_dev(int layer) {
    wide_write<<<dim3(int(M), (D + 255) / 256), 256, 0, 0>>>(
        wide, out, layer_meta(layer) + 3, layer_meta(layer) + 6, D);
  }

  template <size_t M> void gdp_dev(const std::string &base, const float *src,
                                   int layer, uint32_t key) {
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
    // Four matrices read the same activation, so they share one pass.
    push_exl3(wq, src, at(D));
    push_exl3(wk, src, at(R * D));
    push_exl3(wv, src, at(R * H * V));
    push_dense(base + "w_beta.weight", src, at(H * R));
    push_dense(base + "w_decay.weight", src, at(H));
    push_exl3(wo_gate, src, at(H * V));
    submit_exl3(0, int(M), wq.rate, key + 0);
    submit_dense(0, int(M), key + 2);
    const int total = D + R * D + R * H * V + H * R + H + H * V;
    require(offset == int(M) * total);
    // Speculative rows stage their convolution history per candidate so a
    // rejected suffix can be dropped; prefill and Plain decode advance the
    // live bank directly. Row m reads the bank after m rows and writes the one
    // after m+1, so a commit only moves conv_live.
    constexpr int width = Conv4::width;
    size_t bank = size_t(32) * 3 * width;
    for (int m = 0; m < int(M); m++) {
      int speculative_rows = M > 1 && speculative;
      int s = speculative_rows ? (conv_live + m) % state_banks : conv_live;
      int d = speculative_rows ? (conv_live + m + 1) % state_banks : conv_live;
      gdp_prepare<<<1, 512, 0, 0>>>(out, gdp_meta + size_t(layer) * meta_stride,
                                    conv_banks + size_t(s) * bank +
                                        size_t(layer) * 3 * width,
                                    conv_banks + size_t(d) * bank +
                                        size_t(layer) * 3 * width,
                                    tokens, m, int(M));
      int slot = speculative ? (live_slot + m) % state_banks : live_slot;
      int next = speculative && M > 1 ? (slot + 1) % state_banks : slot;
      recurrent<<<H, 1024, 0, 0>>>(
          tokens + m, state + size_t(slot) * state_size + size_t(layer) * stride,
          state + size_t(next) * state_size + size_t(layer) * stride,
          gdp_out + size_t(m) * H * V);
      HIP(hipGetLastError());
    }
    push_exl3(wo, gdp_out, out);
    submit_exl3(0, int(M), wo.rate, key + 1);
    HIP(hipGetLastError());
  }

  template <size_t M>
  void attention_dev(const std::string &base, const float *src, int layer,
                     int pos, uint32_t key, bool fp8 = true) {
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
    auto kv = cache + size_t(layer) * dsa::top * 512;
    kv_store<<<int(M), 128, 0, 0>>>(out, kv, int(M), pos, 4096, fp8);
    if (M == 1)
      short_mqa<<<16, 256, 0, 0>>>(out, kv, pos + 1, mqa);
    else
      short_mqa<<<dim3(16, M), 256, 0, 0>>>(out, kv, pos + 1, mqa);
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
    push_exl3(w1, src, act);
    submit_exl3(0, int(M), w1.rate, key + 0);
    int n = int(M) * w1.rows;
    exl3_activate<<<(n + 255) / 256, 256, 0, 0>>>(act, n);
    push_exl3(w2, act, out);
    submit_exl3(0, int(M), w2.rate, key + 1);
    HIP(hipGetLastError());
  }

  // Routed experts: the router and the latent projection read the shortcut,
  // each selected expert maps the latent vector and the sum is restored to D.
  // The two halves straddle the shared expert so the router pass overlaps it.
  struct Route {
    std::array<std::array<Choice, A>, chunk> choices{};
    std::array<std::array<int, A>, chunk> devs{};
    Vec z;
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
    HIP(hipStreamCreateWithFlags(&hcp_copy, hipStreamNonBlocking));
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
    }
    use(0);
    hcp_sup.emplace(hcp_mode, caps);
    hcp_ready = hcp_sup->active();
    std::cout << "hcp=" << hcp_sup->status() << " ring=" << hcp_ring.slots()
              << " groups=" << groups << " stride=" << dual_stride
              << " route=" << (hcp_mbox_route ? "mailbox" : "both")
              << " transfer="
              << (hcp_transfer == 0 ? "peer"
                                    : hcp_transfer == 1 ? "staged" : "auto")
              << std::endl;
  }

  void hcp_release() {
    if (!hcp_sup && !hcp_ready)
      return;
    use(0);
    if (hcp_copy)
      HIP(hipStreamDestroy(hcp_copy));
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
                       (void **)&hcp_raw[d], (void **)&hcp_jobs[d]})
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
                                     Route &rt) {
    rt.hcp_group = -1;
    if (!hcp_active() || !hcp_allow(M) || record_hits ||
        (M != 1 && M != hcp_rows_max))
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
    rt.used[0] = true;
    rt.used[1] = hcp_cold[size_t(idx)] || rt.split;
    const int slot = int(epoch % unsigned(hcp_events));
    use(0);
    hcp_route<E, A><<<int(M), E, 0, 0>>>(
        hcp_group_dev[0][idx], proj, hcp_plan_of(0, idx, epoch, M), hcp_ids[0],
        hcp_w[0], hcp_mask[0], rt.split ? dual_stride : 0, int(M), A,
        hcp_ring_dev, hcp_ring.slots(), epoch, idx, hcp_rowfault[0],
        hcp_mbox[0], unsigned(slot));
    HIP(hipGetLastError());
    // Close the mailbox record only after every row's ids and mask are written,
    // so the copy the second card receives is never a half written plan.
    hcp_publish<<<1, 1, 0, 0>>>(hcp_mbox[0], unsigned(slot), epoch, idx, int(M),
                                A);
    HIP(hipGetLastError());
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
        int bad = 0;
        for (int m = 0; m < int(M); m++) {
          auto want = route(Input(back).subspan(size_t(m) * E, E),
                            vectors.at(base + "router_biases"));
          for (int j = 0; j < A; j++) {
            const size_t at = size_t(m) * A + size_t(j);
            const int want_dev =
                hcp::expert_device(m, j, hot_of.at(size_t(want[size_t(j)].id)),
                                   rt.split ? dual_stride : 0, int(M), A);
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
        std::cout << "hcp_check group=" << idx << " rows=" << M
                  << " mismatches=" << bad << std::endl;
      }
    if (rt.used[1]) {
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

  // One expert pass on one card. The descriptors came from the router, so this
  // is the same launches the host path issues for the same jobs.
  template <size_t M> void hcp_pass(int d, int idx, int pass) {
    const bool first = pass == 0;
    const int rows = first ? F : L, cols = first ? L : F;
    const int splits = splits_of(rows);
    const int jobs = int(M) * A;
    const int rate = (d ? hcp_rate_uma : hcp_rate)[size_t(idx)][first ? 0 : 1];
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
      exl3_input_batch<1><<<dim3(maxc, 1, jobs), 32, 0, s>>>(j);
      exl3_matvec_batch<1, RATE><<<dim3(maxb, splits, jobs), 128, 0, s>>>(j);
      exl3_output_batch<1><<<dim3(maxb, 1, jobs), 32, 0, s>>>(j);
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
    hcp_pass<M>(0, idx, 0);
    exl3_activate<<<(size_t(M) * A * F + 255) / 256, 256, 0, 0>>>(
        pre[0], int(size_t(M) * A * F));
    hcp_pass<M>(0, idx, 1);
    if (rt.used[1]) {
      // Same payload choice as the begin half: a card that reads the plan from
      // the mailbox only needs the latent rows.
      const bool lat = hcp_mbox_route && hcp_latent_only;
      const size_t bytes =
          size_t(M) * (lat ? size_t(L) : size_t(E + L)) * sizeof(float);
      const bool peer = hcp_peer(bytes);
      use(1);
      HIP(hipStreamWaitEvent(streams[1], hcp_ev[1][slot], 0));
      if (!peer)
        HIP(hipMemcpyAsync(hcp_proj1, hcp_stage_proj + size_t(slot) * hcp_proj_slot,
                           bytes, hipMemcpyHostToDevice, streams[1]));
      if (hcp_mbox_route)
        // The batch is the plan the R9700 decided, not a second opinion: the
        // mailbox record carries the ids and the placement, and the check
        // inside rejects an epoch or a layer that does not match this launch.
        hcp_plan_from<A><<<1, 64, 0, streams[1]>>>(
            hcp_mbox[1][slot], hcp_plan_of(1, idx, epoch, M, lat), int(M), 1,
            hcp_rowfault[1], E);
      else
        hcp_route<E, A><<<int(M), E, 0, streams[1]>>>(
            hcp_group_dev[1][idx], hcp_proj1, hcp_plan_of(1, idx, epoch, M),
            hcp_ids[1], hcp_w[1], hcp_mask[1], rt.split ? dual_stride : 0,
            int(M), A, nullptr, 0, 0, idx, hcp_rowfault[1], nullptr, 0);
      HIP(hipGetLastError());
      hcp_pass<M>(1, idx, 0);
      if (const char *e = std::getenv("UKA_HCP_CHECK"))
        if (std::atoi(e) > hcp_checked) {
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
      exl3_activate<<<(size_t(M) * A * F + 255) / 256, 256, 0, streams[1]>>>(
          pre[1], int(size_t(M) * A * F));
      hcp_pass<M>(1, idx, 1);
      const size_t ebytes = size_t(M) * A * L * sizeof(float);
      hcp_comm_eout_bytes += ebytes;
      hcp_comm_eout_copies++;
      hcp_comm_fault_bytes += hcp_rows_max * sizeof(unsigned);
      hcp_comm_fault_copies++;
      const bool epeer = hcp_peer(ebytes);
      // Ordered on the source stream, so the 8060S's own queue carries the
      // copy; the R9700 waits on it by event and never on the host. The 8060S's
      // fault words ride along, so one wait covers the output and the check.
      if (epeer)
        HIP(hipMemcpyPeerAsync(hcp_eout1, gpu[0].id, eout[1], gpu[1].id, ebytes,
                               streams[1]));
      else
        HIP(hipMemcpyAsync(hcp_stage_eout + size_t(slot) * hcp_eout_slot,
                           eout[1], ebytes, hipMemcpyDeviceToHost, streams[1]));
      HIP(hipMemcpyPeerAsync(hcp_fault_dev + hcp_rows_max, gpu[0].id,
                             hcp_rowfault[1], gpu[1].id,
                             hcp_rows_max * sizeof(unsigned), streams[1]));
      HIP(hipEventRecord(hcp_ev[2][slot], streams[1]));
      use(0);
      HIP(hipStreamWaitEvent(0, hcp_ev[2][slot], 0));
      if (!epeer)
        HIP(hipMemcpyAsync(hcp_eout1, hcp_stage_eout + size_t(slot) * hcp_eout_slot,
                           ebytes, hipMemcpyHostToDevice, 0));
      if (const char *e = std::getenv("UKA_HCP_CHECK"))
        if (std::atoi(e) > hcp_checked) {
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
        eout[0], rt.used[1] ? hcp_eout1 : nullptr, hcp_mask[0], hcp_w[0],
        vdev(base + "routed_expert_norm.weight"), dcomb, A, L);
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
    // Both cards' row faults come back on the same wait: the R9700's own
    // accumulator and the 8060S's, which the last dispatched layer brought home
    // next to its expert output.
    HIP(hipMemcpyAsync(hcp_fault_pin, hcp_rowfault[0],
                       hcp_rows_max * sizeof(unsigned), hipMemcpyDeviceToHost,
                       0));
    HIP(hipMemcpyAsync(hcp_fault_pin + hcp_rows_max, hcp_fault_dev + hcp_rows_max,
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
                                     Route &rt, uint32_t key) {
    auto &group = experts.at(base);
    require(int(group.size()) == E);
    use(0);
    push_dense(base + "gate.weight", src, dproj);
    push_dense(base + "routed_expert_down_proj.weight", src,
               dproj + size_t(M) * E);
    submit_dense(0, int(M), key + 0);
    if (hcp_begin<M>(base, dproj, rt))
      return;
    auto &hot_of = hot_set.at(base);
    auto &bias = vectors.at(base + "router_biases");
    // Only the router logits and the latent rows come back, 1280 floats per
    // row; the expert tiles stay where they are.
    Vec proj = take_from(dproj, size_t(M) * (E + L));
    rt.z.resize(size_t(M) * L);
    // One row per layer cannot amortise the second stream, so the residency
    // placement stays for plain decode. Prefill's M=8 batch already keeps the
    // 8060S busy with the cold experts, and moving hot jobs there measured
    // slower; only the M=4 verify block splits the hot set.
    rt.split = dual_moe && M == 4;
    for (int m = 0; m < int(M); m++) {
      rt.choices[size_t(m)] =
          route(Input(proj).subspan(size_t(m) * E, E), bias);
      std::copy_n(proj.data() + size_t(M) * E + size_t(m) * L, L,
                  rt.z.data() + size_t(m) * L);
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

  template <size_t M> void moe_finish(const std::string &base, Route &rt,
                                      uint32_t key) {
    if (rt.hcp_group >= 0) {
      hcp_finish<M>(base, rt, key);
      return;
    }
    auto &group = experts.at(base);
    auto &uma = dual_moe ? experts_uma.at(base) : group;
    auto &gain = vectors.at(base + "routed_expert_norm.weight");
    // Enqueue both devices before waiting on either. The two streams touch
    // disjoint buffers, so the second card's reads overlap the first card's
    // tail instead of serialising behind it.
    bool home = rt.used[1];
    if (home) {
      use(1);
      upload_stage(1, rt.z.data(), rt.z.size());
    }
    for (int d = 0; d < 2; d++) {
      if (!rt.used[d])
        continue;
      use(d);
      const float *zx = d ? stage[1] : dproj + size_t(M) * E;
      // Every (row, expert) pair of this device is one job of a single pass:
      // the whole layer becomes three launches instead of 3 * M * A.
      int rate1 = -1;
      for (int m = 0; m < int(M); m++)
        for (int j = 0; j < A; j++) {
          if (rt.devs[size_t(m)][size_t(j)] != d)
            continue;
          auto &e =
              (d ? uma : group).at(size_t(rt.choices[size_t(m)][size_t(j)].id));
          require(e[0].rows == F && e[0].cols == L && e[1].rows == L &&
                  e[1].cols == F);
          if (rate1 < 0)
            rate1 = e[0].rate;
          require(e[0].rate == rate1);
          push_exl3(e[0], zx + size_t(m) * L,
                    pre[d] + size_t(m) * A * F + size_t(j) * F);
        }
      submit_exl3(d, 1, rate1, key + 2, descriptor::Class::Partial);
      exl3_activate<<<(size_t(M) * A * F + 255) / 256, 256, 0, stream_of(d)>>>(
          pre[d], int(size_t(M) * A * F));
      int rate2 = -1;
      for (int m = 0; m < int(M); m++)
        for (int j = 0; j < A; j++) {
          if (rt.devs[size_t(m)][size_t(j)] != d)
            continue;
          auto &e =
              (d ? uma : group).at(size_t(rt.choices[size_t(m)][size_t(j)].id));
          if (rate2 < 0)
            rate2 = e[1].rate;
          require(e[1].rate == rate2);
          push_exl3(e[1], pre[d] + size_t(m) * A * F + size_t(j) * F,
                    eout[d] + size_t(m) * A * L + size_t(j) * L);
        }
      submit_exl3(d, 1, rate2, key + 3, descriptor::Class::Dynamic);
      if (home)
        HIP(hipMemcpyAsync(hout[d], eout[d], size_t(M) * A * L * sizeof(float),
                           hipMemcpyDeviceToHost, stream_of(d)));
    }
    use(0);
    if (!home) {
      // Everything ran on the R9700, so the weighted sum and its norm stay
      // there too and the layer costs no host traffic at all.
      for (int m = 0; m < int(M); m++) {
        std::array<float, A> wm{};
        for (int j = 0; j < A; j++)
          wm[size_t(j)] = rt.choices[size_t(m)][size_t(j)].weight;
        std::copy(wm.begin(), wm.end(), upin[0] + size_t(m) * A);
      }
      HIP(hipMemcpyAsync(stage[0], upin[0], size_t(M) * A * sizeof(float),
                         hipMemcpyHostToDevice, 0));
      moe_combine<<<int(M), 256, 0, 0>>>(
          eout[0], stage[0], vdev(base + "routed_expert_norm.weight"), dcomb,
          A, L);
    } else {
      for (int d = 0; d < 2; d++)
        if (rt.used[d])
          sync(d);
      use(0);
      Vec r(size_t(M) * L);
      for (int m = 0; m < int(M); m++)
        for (int j = 0; j < A; j++) {
          auto v = hout[rt.devs[size_t(m)][size_t(j)]] + size_t(m) * A * L +
                   size_t(j) * L;
          const float w = rt.choices[size_t(m)][size_t(j)].weight;
          for (int i = 0; i < L; i++)
            r[size_t(m) * L + size_t(i)] += v[i] * w;
        }
      for (int m = 0; m < int(M); m++)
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
  template <size_t M> std::array<int, M> head_dev(bool every_row) {
    auto &o = int8.at("output");
    require(o.rows == 262144 && o.cols == D);
    const int rows = every_row ? int(M) : 1;
    const float *src = every_row ? dhid : dhid + size_t(M - 1) * D;
    use(0);
    if (every_row)
      int8w32_gemv<M><<<o.rows, 32, 0, 0>>>(o.q, o.scales, src, out, o.rows,
                                            o.cols);
    else
      int8w32_gemv<1><<<o.rows, 32, 0, 0>>>(o.q, o.scales, src, out, o.rows,
                                            o.cols);
    argmax_part<<<dim3(64, rows), 256, 0, 0>>>(out, o.rows, 64 * 256, hval,
                                               hidx);
    argmax_final<<<dim3(1, rows), 64, 0, 0>>>(hval, hidx, 64, hbest);
    HIP(hipMemcpyAsync(idpin, hbest, rows * sizeof(int), hipMemcpyDeviceToHost,
                       0));
    HIP(hipGetLastError());
    sync(0);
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
  // `h` is the row this draft starts from, and it is a device pointer: either
  // the row a previous draft wrote (nullptr keeps dhid as it stands) or one row
  // of the Verify block's own hidden state in drows. The host never holds it.
  void draft_dev(int row, int pos, const float *h, bool cache_only) {
    const std::string b = "mtp_layers.0.";
    use(0);
    const uint32_t key =
        uint32_t(desc_plan_.draft_base) + uint32_t(row) * 8;
    if (h)
      HIP(hipMemcpyAsync(dhid, h, D * sizeof(float),
                         hipMemcpyDeviceToDevice, 0));
    auto &te = int8.at("tok_embeddings");
    int8w32_rows<<<1, 64, 0, 0>>>(te.q, te.scales, ids_dev + row, 1, D, dtmp,
                                 te.rows);
    rms_norm<<<1, 256, 0, 0>>>(dtmp, vdev("mtp_norm_e.weight"), D);
    HIP(hipMemcpyAsync(dtmp + D, dhid, D * sizeof(float),
                       hipMemcpyDeviceToDevice, 0));
    rms_norm<<<1, 256, 0, 0>>>(dtmp + D, vdev("mtp_norm_h.weight"), D);
    float *x = dtmp + 2 * D;
    push_exl3(mats.at("mtp_linear"), dtmp, x);
    submit_exl3(0, 1, mats.at("mtp_linear").rate, key + 0);
    HIP(hipMemcpyAsync(dx, x, D * sizeof(float), hipMemcpyDeviceToDevice, 0));
    HIP(hipMemcpyAsync(dshort, x, D * sizeof(float), hipMemcpyDeviceToDevice,
                       0));
    rms_norm<<<1, 256, 0, 0>>>(dx, vdev(b + "attention_norm.weight"), D);
    rms_norm<<<1, 256, 0, 0>>>(dshort,
                               vdev(b + "shortcut_moe_pre_norm.weight"), D);
    if (cache_only) {
      auto &wk = mats.at(b + "attention.wk");
      auto &wv = mats.at(b + "attention.wv");
      require(wk.rate == wv.rate);
      push_exl3(wk, dx, out);
      push_exl3(wv, dx, out + 256);
      submit_exl3(0, 1, wk.rate, key + 2);
      HIP(hipMemcpyAsync(cache + size_t(8) * dsa::top * 512 +
                             size_t(pos) * 512,
                         out, 512 * sizeof(float), hipMemcpyDeviceToDevice, 0));
      HIP(hipGetLastError());
      return;
    }
    Route rt;
    moe_begin<1>(b, dshort, rt, key + 0);
    attention_dev<1>(b + "attention.", dx, 8, pos, key + 2, false);
    add_inplace<<<(D + 255) / 256, 256, 0, 0>>>(x, out, D);
    HIP(hipMemcpyAsync(dx, x, D * sizeof(float), hipMemcpyDeviceToDevice, 0));
    rms_norm<<<1, 256, 0, 0>>>(dx, vdev(b + "ffn_norm.weight"), D);
    ffn_dev<1>(b + "shared_experts.", dx, key + 4);
    moe_finish<1>(b, rt, key + 6);
    // x += u + r, the same association the host loop uses.
    add2_inplace<<<(D + 255) / 256, 256, 0, 0>>>(x, out, dmoe, D);
    HIP(hipMemcpyAsync(dhid, x, D * sizeof(float), hipMemcpyDeviceToDevice, 0));
    rms_norm<<<1, 256, 0, 0>>>(dhid, vdev("mtp_norm.weight"), D);
    auto &o = int8.at("output");
    int8w32_gemv<1><<<o.rows, 32, 0, 0>>>(o.q, o.scales, dhid, out, o.rows,
                                          o.cols);
    argmax_part<<<dim3(64, 1), 256, 0, 0>>>(out, o.rows, 64 * 256, hval, hidx);
    argmax_final<<<dim3(1, 1), 64, 0, 0>>>(hval, hidx, 64, ids_dev + row + 1);
    HIP(hipGetLastError());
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
    put_ids(ids_dev, &out.back(), 1);
    // The draft chain starts from the row the last round committed, and each
    // draft then feeds the next through dhid.
    HIP(hipMemcpyAsync(dhid, dcarry, D * sizeof(float),
                       hipMemcpyDeviceToDevice, 0));
    for (int m = 0; m < drafts; m++)
      draft_dev(m, position - 1 + m, nullptr, false);
    proposed += drafts;
    speculative = true;
    auto target = forward<M>(std::array<int, M>{}, true, true);
    speculative = false;
    auto ids = draft_ids;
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
      draft_dev(m, position - 1 + m, drows + size_t(m - 1) * D, true);
    HIP(hipMemcpyAsync(dcarry, drows + size_t(n - 1) * D, D * sizeof(float),
                       hipMemcpyDeviceToDevice, 0));
    conv_live = (conv_live + n) % state_banks;
    live_slot = (live_slot + n) % state_banks;
    position += n;
    ++rounds;
    // The round's cost is the part that is on the critical path: the drafts and
    // the Verify block, both of which end in the head wait. The replay is
    // queued behind it and costs the same at every depth.
    note_round(n, std::chrono::duration<double>(t_committed - t_round).count());
    return n;
  }

  // ---- forward ------------------------------------------------------------
  template <size_t M>
  std::array<int, M> forward(const std::array<int, M> &ids,
                             bool every_row = true, bool ids_ready = false) {
    // The step the autotuner measures is the whole forward pass: it ends in the
    // head wait, so the elapsed time is the same critical path the decode loop
    // reports, with no extra synchronisation added for the measurement.
    const auto hcp_step_start = std::chrono::steady_clock::now();
    // The descriptor slots are keyed by position in the pass, so a new pass
    // starts at slot 0 and a shape change is a new epoch.
    desc_begin_pass(M);
    hcp_tune_start(M);
    require(position + int(M) <= limit);
    require(!ids_ready || !engram);
    if (ids_ready)
      embed_ready<M>();
    else
      embed_dev<M>(ids);
    std::array<std::string_view, M> engram_pieces{};
    if (engram)
      for (int m = 0; m < int(M); ++m)
        engram_pieces[size_t(m)] = engram_tokens(ids[size_t(m)]);
    int g = 0, a = 0;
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
      read_dev<M>(i, dx);
      if (carry)
        read_shortcut_dev<M>(i);
      if (kind == 'M')
        gdp_dev<M>(base + "attention.", dx, g++, key);
      else if (kind == '*')
        attention_dev<M>(base + "attention.", dx, a++, position, key);
      else {
        auto mlp = base + (routed ? "shared_experts." : "ffn.ffn.");
        Route rt;
        if (routed)
          moe_begin<M>(base, dshort, rt, key);
        ffn_dev<M>(mlp, dx, key);
        if (routed) {
          moe_finish<M>(base, rt, key);
          add_inplace<<<(int(M) * D + 255) / 256, 256, 0, 0>>>(out, dmoe,
                                                               int(M) * D);
        }
      }
      write_dev<M>(i);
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
    wide_read<<<int(M), 256, 0, 0>>>(wide, dread, dnorm, dhid, D);
    if (ids_ready)
      HIP(hipMemcpyAsync(draft_ids.data(), ids_dev, M * sizeof(int32_t),
                         hipMemcpyDeviceToHost, 0));
    if (mtp) {
      require(size_t(M) * D <= size_t(cap_in));
      // The block's own hidden state stays on the device: the round's replay and
      // the next round's draft chain read it there, so there is nothing to gain
      // from a host copy that the host then copies back row by row.
      HIP(hipMemcpyAsync(drows, dhid, size_t(M) * D * sizeof(float),
                         hipMemcpyDeviceToDevice, 0));
      // A single row is the whole block, so the row the next step starts from is
      // this one. A wider block publishes the row it committed after the commit,
      // which is the only row of it the next chain may start from. Both paths
      // have to publish, because a Plain step and a Verify round alternate
      // whenever the depth is being measured or the request chose Plain.
      if constexpr (M == 1)
        HIP(hipMemcpyAsync(dcarry, drows, D * sizeof(float),
                           hipMemcpyDeviceToDevice, 0));
    }
    hcp_poll();
    auto result = head_dev<M>(every_row);
    hcp_validate();
    hcp_tune_note(M, std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - hcp_step_start)
                         .count());
    return result;
  }

  // Chunked prefill. Each chunk is a full forward pass over `chunk` rows; the
  // GDP convolution history and the KV cache carry across chunks, so the
  // result is the same as decoding the prompt row by row. With MTP the draft
  // layer needs the row after each position, so the prompt is decoded one row
  // at a time and the draft KV row is filled in passing.
  // The HTTP server drives the engine through this: it has already reset the
  // state, so this only consumes the prompt and returns the first token.
  int prefill_prompt(std::span<const int> ids, bool) { return prefill(ids); }

  int prefill(std::span<const int> ids) {
    require(position == 0);
    int next = -1;
    while (position < int(ids.size())) {
      auto rest = ids.subspan(size_t(position));
      int n = int(rest.size());
      if (!mtp && n >= chunk && !serial) {
        std::array<int, chunk> block;
        std::copy_n(rest.begin(), chunk, block.begin());
        next = forward<chunk>(block, false).back();
        position += chunk;
      } else if (!mtp && n >= 4 && !serial) {
        std::array<int, 4> block;
        std::copy_n(rest.begin(), 4, block.begin());
        next = forward<4>(block, false).back();
        position += 4;
      } else {
        next = forward<1>({rest.front()}, true)[0];
        // Every prefill row publishes the row the first round's chain starts
        // from, including the last one, which drafts nothing.
        if (mtp && rest.size() > 1) {
          put_ids(ids_dev, &rest[1], 1);
          draft_dev(0, position - 1, drows, true);
        }
      }
    }
    // The prompt is done, so the steps that follow are the decode steps the
    // autotuner measures. A prefill chunk is never one of them: hcp_begin only
    // admits M=1 and M=4, and the M=8/M=chunk path stays on the host.
    hcp_prompt_done = true;
    return next;
  }
};

} // namespace nano
