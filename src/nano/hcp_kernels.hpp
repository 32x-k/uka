#pragma once
// Device half of uka-hcp. Inspired by Shelf's GPU-MCU (kusuriya-labs): the
// device publishes its own plan and dispatches the work instead of asking the
// CPU, which is what uka's decode loop still did for every MoE layer. Here that
// is one router kernel plus one descriptor kernel per card; the expert
// arithmetic stays in the batched trellis kernels, so a dispatched layer is bit
// identical to the host-routed one by construction.
#include "exl3_kernels.hpp"
#define HCP_DEVICE_CODE 1
#include "hcp.hpp"
#include "hcp_plan.hpp"

namespace nano {

using HcpRecord = hcp::Record;
using HcpMailbox = hcp::Mailbox;
// The mailbox is one 256-byte slot per ring slot and its fixed extents have to
// match the model's: A routed experts per row, at most four rows.
static_assert(hcp::max_top == A, "mailbox experts per row must match A");
static_assert(hcp::max_rows == 4, "mailbox rows must match the widest block");

// One routed expert as the device sees it: everything a batch descriptor needs,
// so the descriptor can be built from a device-resident table instead of from
// pointers the host assembled per (row, expert) pair.
struct HcpExpert {
  const uint32_t *trellis;
  const __half *suh, *svh;
  int rows, cols;
};

// The router inputs of one MoE group, resident on each card.
struct HcpGroup {
  const HcpExpert *experts;      // [E]
  const float *bias;             // [E]
  const unsigned char *hot;      // [E]
};

// The host router's sigmoid, evaluated with the same expression. A float expf
// here was the tempting spelling and is wrong: the device's float exp and the
// host's expf differ in the last bit for a small minority of inputs, which made
// the published weight a rounding step apart from the host's. Both libms round
// a double exponential to within half an ulp, so this expression is the same
// float on both sides; device_test.cpp proves it on the machine.
__device__ __forceinline__ float hcp_sigmoid(float x) {
  return hcp::sigmoid(x);
}

// A prefill row needs only the winning IDs and normalized weights on the
// host. Keep the HCP ordering (descending score, ascending ID on ties).
__global__ void prefill_choices(const float *proj, const float *bias,
                                Choice *choices, int pitch) {
  int m = blockIdx.x, t = threadIdx.x;
  auto *logits = proj + m * E;
  __shared__ float keys[E], weights[A], total;
  __shared__ int ids[E], invalid;
  if (!t)
    invalid = 0;
  float v = logits[t], b = bias[t];
  keys[t] = hcp_sigmoid(v) + b;
  ids[t] = t;
  __syncthreads();
  // The latent rows follow all gate logits. A peer transfer can bypass
  // the host entirely, so keep the finite check in the same fault mask.
  bool valid = __builtin_isfinite(v) && __builtin_isfinite(b);
  for (int i = t; i < L; i += E)
    valid &= __builtin_isfinite(proj[pitch * E + m * L + i]);
  if (!valid)
    atomicOr(&invalid, 1);
  for (int size = 2; size <= E; size *= 2) {
    for (int step = size / 2; step; step /= 2) {
      if (t < E / 2) {
        int i = t + (t / step) * step, j = i + step;
        float x = keys[i], y = keys[j];
        int a = ids[i], c = ids[j];
        bool better = x > y || (x == y && a < c);
        if (better != ((i & size) == 0)) {
          keys[i] = y;
          keys[j] = x;
          ids[i] = c;
          ids[j] = a;
        }
      }
      __syncthreads();
    }
  }
  if (t < A)
    weights[t] = hcp_sigmoid(logits[ids[t]]);
  __syncthreads();
  if (!t) {
    float z = 0;
    for (int i = 0; i < A; i++)
      z += weights[i];
    total = z;
    if (!(z > 0))
      invalid = 1;
  }
  __syncthreads();
  if (t < A)
    choices[m * A + t] = invalid ? Choice{-1, 0.f}
                                 : Choice{ids[t], weights[t] * (3.16f / total)};
}

// The host router (reference.hpp route(), exl3_int8.hpp exl3_route()) as a
// device kernel: one block per row, one thread per expert. An entry's rank is
// its position in the (key descending, id ascending) order, so a bitonic sort of
// the E (key, id) pairs yields the published order directly; that comparator is
// a strict total order, which is the stability the host's bounded insertion gets
// from scanning ids in ascending order.
//
// One pass of one expert: the shape of the matrix plus where the pass reads its
// input and where the per-card scratch for slot `job` lives.
struct HcpPass {
  const float *z;  // [rows][zcols]
  float *xh, *raw; // per-card scratch, indexed by the job's own slot
  float *y;        // [jobs][rows]
  int rows, cols, splits, per, zcols;
  int zjob;  // 0: the input row is job / per_row, 1: the input row is job
};

// Everything one card needs to turn the router's answer into its own batch.
struct HcpPlan {
  const HcpExpert *tab;  // both matrices of an expert, back to back
  const int8_t *dev;
  Exl3Job *jobs;  // [2][rows][experts]: the up pass first, then the down pass
  int per_row, m, dsel;
  HcpPass up, down;
  // The epoch and layer this plan belongs to, so the second card can check the
  // mailbox record against the layer it is about to run.
  unsigned epoch;
  int layer;
};

// Fill the descriptor of one job. A pair the other card owns keeps a zero shape
// so the launch grid still has a slot for it and nothing else has to know.
HCP_HOST_DEVICE inline void hcp_make_job(Exl3Job &j, const HcpPlan &p,
                                         const HcpPass &pass, int job, int id,
                                         int owned, int down) {
  j = Exl3Job{};
  if (!owned)
    return;
  const HcpExpert &e = p.tab[size_t(id) * 2 + size_t(down)];
  j.trellis = e.trellis;
  j.suh = e.suh;
  j.svh = e.svh;
  j.x = pass.z + (pass.zjob ? size_t(job) : size_t(job / p.per_row)) *
                     size_t(pass.zcols);
  j.xh = pass.xh + size_t(job) * size_t(p.m) * size_t(pass.cols);
  j.raw = pass.raw + size_t(job) * size_t(pass.splits) * size_t(p.m) *
                         size_t(pass.rows);
  j.y = pass.y + size_t(job) * size_t(pass.rows);
  j.rows = pass.rows;
  j.cols = pass.cols;
  j.nblocks = pass.rows / 128;
  j.splits = pass.splits;
  j.per = pass.per;
}

// Rebuild both descriptors before publication. No route weight or slot
// changes. An invalid row leaves the original faulted plan intact.
__global__ void hcp_balance_verify(HcpMailbox *mail, const unsigned *fault,
                                   const unsigned char *hot, int8_t *mask,
                                   HcpPlan plan, hcp::VerifyCost cost,
                                   unsigned *owned_count) {
  constexpr int jobs = hcp::max_rows * A;
  int i = threadIdx.x;
  __shared__ int ids[jobs];
  __shared__ int8_t placement[jobs];
  __shared__ int bad;
  if (i == 0)
    bad = 0;
  __syncthreads();
  if (i < jobs) {
    ids[i] = mail->ids[i];
    if (ids[i] < 0 || ids[i] >= E || fault[i / A])
      atomicOr(&bad, 1);
  }
  __syncthreads();
  if (bad)
    return;
  if (!i)
    hcp::balance_verify(ids, hot, placement, cost);
  __syncthreads();
  if (i < jobs) {
    mask[i] = mail->mask[i] = placement[i];
    int owned = !placement[i];
    if (owned_count && owned)
      atomicAdd(owned_count, 1u);
    hcp_make_job(plan.jobs[i], plan, plan.up, i, ids[i], owned, 0);
    hcp_make_job(plan.jobs[jobs + i], plan, plan.down, i, ids[i], owned, 1);
  }
}

// Preflight uses only ids with a verified copy in both tables.
__global__ void hcp_check_jobs(HcpPlan plan, const int *ids) {
  constexpr int jobs = hcp::max_rows * A;
  int i = threadIdx.x;
  if (i < jobs) {
    hcp_make_job(plan.jobs[i], plan, plan.up, i, ids[i], 1, 0);
    hcp_make_job(plan.jobs[jobs + i], plan, plan.down, i, ids[i], 1, 1);
  }
}

// Keep the best 16 of each sorted wave. A discarded entry has at least
// 16 predecessors in its own wave, so it cannot enter a top-10 result.
// Merging two such lists in opposite order needs only a bitonic merge.
__device__ __forceinline__ void hcp_compare(float &key, int &id, int lane,
                                             int size, int step) {
  const float other = __shfl_xor(key, step);
  const int peer = __shfl_xor(id, step);
  const bool first = key > other || (key == other && id < peer);
  const bool want_first = bool(lane & step) == bool(lane & size);
  if (first != want_first) {
    key = other;
    id = peer;
  }
}

template <int Width>
__device__ __forceinline__ void hcp_top16(float key, float *sk, int *si) {
  static_assert(Width >= 32 && !(Width & (Width - 1)));
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  int id = tid;
#pragma unroll
  for (int size = 2; size <= 32; size *= 2)
#pragma unroll
    for (int step = size / 2; step; step /= 2)
      hcp_compare(key, id, lane, size, step);
  if (lane < 16) {
    sk[wave * 16 + lane] = key;
    si[wave * 16 + lane] = id;
  }
  __syncthreads();
  // Each active wave consumes two private 16-entry runs, overwriting
  // only its own first run. The next stage doubles their spacing.
  for (int stride = 16; stride < Width / 2; stride *= 2) {
    if (wave < Width / (4 * stride)) {
      const int base = wave * (2 * stride);
      const int i = base + (lane < 16 ? lane : stride + 31 - lane);
      key = sk[i];
      id = si[i];
#pragma unroll
      for (int step = 16; step; step /= 2)
        hcp_compare(key, id, lane, 32, step);
      if (lane < 16) {
        sk[base + lane] = key;
        si[base + lane] = id;
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void hcp_stamp(
    HcpMailbox *mbox, unsigned slot, unsigned epoch, int layer, int rows,
    int per_row) {
  HcpMailbox &m = mbox[slot];
  m.epoch = epoch;
  m.tag = hcp::tag_magic ^ epoch;
  m.layer = layer;
  m.rows = rows;
  m.per_row = per_row;
  m.abort = 0;
  m.valid = 1;
}

// The plan it publishes is the layer's own decision: the top-A ids, their
// weights, which card each job runs on and the two descriptors of every job.
// `ring` is written only by the card that owns the completion ring (device 0),
// and so is the plan mailbox; the second card reads both. `rowfault` is a
// per-row accumulator: a row whose plan could not be trusted raises its bits,
// zeroes its weights and leaves every job of that row unowned, so a bad
// descriptor is never read and a non-finite weight never reaches the combine.
// The host reads the accumulator at the next wait it already performs and fails
// the request instead of emitting tokens from a plan it cannot trust.
template <int E_, int A_>
__global__ __launch_bounds__(E_) void hcp_route(
    const HcpGroup &g, const float *__restrict__ proj, const HcpPlan plan,
    int *__restrict__ ids, float *__restrict__ weight,
    int8_t *__restrict__ dev, int split, int rows, int per_row,
    HcpRecord *__restrict__ ring, unsigned slots, unsigned epoch, int layer,
    unsigned *__restrict__ rowfault, HcpMailbox *__restrict__ mbox,
    unsigned mslot, unsigned *__restrict__ owned_count,
    float *__restrict__ latents = nullptr, int local_limit = A_) {
  Exl3Job *jobs = plan.jobs;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  // The router pass writes the gate logits of all rows as one [M][E] block, so
  // a row starts at row * E, not at row * (E + L).
  const float *logits = proj + size_t(row) * E_;
  // The stream event exposes the mailbox after all producer writes.
  // Write the latent once, alongside the plan, for the other card's up pass.
  if (latents)
    for (int i = tid; i < L; i += E_)
      latents[row * L + i] = proj[rows * E_ + row * L + i];
  __shared__ float sk[E_ / 2];
  __shared__ int si[E_ / 2];
  __shared__ float sw[A_];
  __shared__ float ssum;
  __shared__ int sfault;
  const float raw = logits[tid], b = g.bias[tid];
  const float key = hcp_sigmoid(raw) + b;
  if (!tid)
    sfault = 0;
  __syncthreads();
  // reference.hpp's route() rejects a non-finite logit or bias. A +Inf logit
  // passes through sigmoid as 1, so testing the sigmoid output alone would
  // accept it; test the inputs the host tests.
  if (raw - raw != 0.f || b - b != 0.f)
    atomicOr(&sfault, int(hcp::fault_non_finite));
  static_assert(A_ <= 16);
  // On a faulted row keep the comparisons ordered even if a key is NaN.
  // The fault mask suppresses all weights and jobs for that row below.
  hcp_top16<E_>(key == key ? key : 0.f, sk, si);
  if (tid < A_)
    sw[tid] = hcp_sigmoid(logits[si[tid]]);
  __syncthreads();
  if (!tid) {
    float sum = 0;
    for (int i = 0; i < A_; i++)
      sum += sw[i];
    ssum = sum;
    if (!(sum > 0))
      sfault |= hcp::fault_empty_plan;
  }
  __syncthreads();
  // Every fault bit this row produced is visible here; a row that raised one
  // runs nothing, so neither card reads a descriptor it cannot trust.
  const unsigned rowf = unsigned(sfault);
  if (rowf && rowfault)
    atomicOr(rowfault + row, rowf);
  const bool bad = rowf != 0;
  if (tid < A_) {
    const int id = si[tid];
    const int job = row * A_ + tid;
    const int ok = id >= 0 && id < E_;
    if (!ok) {
      atomicOr(&sfault, int(hcp::fault_bad_expert));
      if (rowfault)
        atomicOr(rowfault + row, unsigned(hcp::fault_bad_expert));
    }
    // Nothing outside the table is read for an id the sort could not produce;
    // a fault bit is raised instead and the host path takes the next layer.
    const bool hot = ok && g.hot[id] != 0;
    int mine = ok ? hcp::expert_device(row, tid, hot, split, rows, per_row) : 0;
    if (local_limit < A_) {
      static_assert(A_ <= 32);
      // All selected entries are active lanes of one wave. Count only
      // preceding hot slots. A cold slot always stays on the secondary.
      const unsigned earlier = unsigned(__ballot(hot)) & ((1u << tid) - 1);
      if (hot && int(__popc(earlier)) >= local_limit)
        mine = 1;
    }
    ids[size_t(job)] = id;
    // A plan whose weights do not sum to a positive value cannot be scaled;
    // zero is the only weight that keeps the combine finite.
    weight[size_t(job)] = bad ? 0.f : sw[tid] * (3.16f / ssum);
    dev[size_t(job)] = int8_t(mine);
    if (mbox) {
      const int at = row * A_ + tid;
      mbox[mslot].ids[at] = id;
      mbox[mslot].mask[at] = int8_t(mine);
    }
    // The plan is filled here, from the answer this block just produced, so the
    // layer needs no second launch and no round trip to size its batch.
    const int owned = ok && !bad && mine == plan.dsel;
    // Diagnostic (UKA_NATIVE_KERNEL_BYTES): one increment per job this card
    // will actually read weights for, so the bytes an expert pass moved can be
    // counted without asking the host to inspect the plan.
    if (owned_count && owned)
      atomicAdd(owned_count, 1u);
    hcp_make_job(jobs[size_t(job)], plan, plan.up, job, id, owned, 0);
    hcp_make_job(jobs[size_t(rows) * size_t(per_row) + size_t(job)], plan,
                 plan.down, job, id, owned, 1);
  }
  if (ring && !row) {
    __syncthreads();
    if (!tid) {
      HcpRecord &r = ring[epoch % slots];
      unsigned f = unsigned(sfault);
      if (r.epoch != epoch - slots)
        f |= hcp::fault_ring_overrun;
      r.epoch = epoch;
      r.tag = hcp::tag_magic ^ epoch;
      r.layer = layer;
      r.rows = rows;
      r.fault = f;
      r.published = 1;
      if (rows == 1 && mbox)
        hcp_stamp(mbox, mslot, epoch, layer, rows, per_row);
    }
  }
}

// Close the mailbox record the router just filled. The header is written after
// every row's ids and mask, so the copy the second card receives can never be a
// half written plan; `valid` is the last field written.
__global__ void hcp_publish(HcpMailbox *mbox, unsigned slot, unsigned epoch,
                            int layer, int rows, int per_row) {
  hcp_stamp(mbox, slot, epoch, layer, rows, per_row);
}

// The second card turns the published plan into its own batch. One block is
// enough: the mailbox is 256 bytes and the descriptors are at most 2 * 4 * A.
// A rejected record leaves the card with an empty batch and a fault bit for
// every row, so the host fails the request at the next wait instead of running
// work the producer did not ask for.
template <int A_, bool Mapped = false>
__global__ __launch_bounds__(64) void hcp_plan_from(
    const HcpMailbox &m, const HcpPlan plan, int rows, int dsel,
    unsigned *__restrict__ rowfault, int experts,
    unsigned *__restrict__ owned_count) {
  __shared__ int ok;
  if (!threadIdx.x)
    ok = hcp::mailbox_ok(m, plan.epoch, plan.layer, rows, A_, experts) ? 1 : 0;
  __syncthreads();
  const int jobs = rows * A_;
  for (int job = int(threadIdx.x); job < jobs; job += int(blockDim.x)) {
    const int row = job / A_;
    const int id = ok ? m.ids[job] : 0;
    const int mine = ok ? m.mask[job] : 0;
    if (!ok && rowfault) {
      if constexpr (Mapped) {
        // One writer per row, one ordered secondary stream. This flag is
        // sticky until the next request and needs no atomic on host memory.
        if (job % A_ == 0)
          rowfault[row] = unsigned(hcp::fault_peer_plan);
      } else {
        atomicOr(rowfault + row, unsigned(hcp::fault_peer_plan));
      }
    }
    const int owned = ok && mine == dsel;
    if (owned_count && owned)
      atomicAdd(owned_count, 1u);
    hcp_make_job(plan.jobs[job], plan, plan.up, job, id, owned, 0);
    hcp_make_job(plan.jobs[jobs + job], plan, plan.down, job, id, owned, 1);
  }
}

// The up and down descriptors have fixed shape and share no partial
// products. Keep the split order, including the empty tail of down.
template <int Rate, bool Up>
__global__ void hcp_single(const Exl3Job *__restrict__ jobs) {
  const Exl3Job &j = jobs[blockIdx.z];
  if (!j.rows)
    return;
  constexpr int rows = Up ? F : L, cols = Up ? L : F;
  constexpr int splits = exl3_splits(rows);
  constexpr int per = (cols / 16 + splits - 1) / splits;
  int row = blockIdx.x * 128 + threadIdx.x, s = blockIdx.y;
  int first = s * per, end = min(cols / 16, first + per);
  float acc[1]{};
  int win[16]{};
#pragma unroll 2
  for (int kt = first; kt < end; kt++)
    exl3_matvec_range<1, Rate, true, true>(j.trellis, rows, win, 0, kt, kt + 1,
                                           row, j.xh, cols, acc);
  j.raw[s * rows + row] = acc[0];
}

// One slot owns both descriptors or neither. All up matvecs finish before
// this launch; the same xh arena can now hold the down inputs. The two
// rotations remain separated by the full FP32 postscale and activation.
template <bool Bridge>
__global__ void hcp_transform(const Exl3Job *__restrict__ jobs) {
  const Exl3Job &j = jobs[blockIdx.z];
  if (!j.rows)
    return;
  constexpr int rows = Bridge ? F : L;
  constexpr int splits = exl3_splits(rows);
  const int lane = threadIdx.x, row = blockIdx.x * 128 + lane * 4;
  float4 v{};
#pragma unroll 7
  for (int s = 0; s < splits; s++) {
    float4 t = *reinterpret_cast<const float4 *>(j.raw + s * rows + row);
    for (int i = 0; i < 4; i++)
      v[i] += t[i];
  }
  v = exl3_rotate128(v, lane);
  for (int i = 0; i < 4; i++)
    v[i] = (v[i] * float(j.svh[row + i])) * exl3_hscale;
  if constexpr (Bridge) {
    const Exl3Job &next = jobs[gridDim.z + blockIdx.z];
    v = exl3_activation_input(v, next.suh + row, lane);
    *reinterpret_cast<float4 *>(next.xh + row) = v;
  } else {
    *reinterpret_cast<float4 *>(j.y + row) = v;
  }
}


// r[m] = rms(sum_j weight[m][j] * eout[m][j], gain), where job j reads whichever
// card ran it. The norm is one double sum of the float squares, folded by the
// same tree moe_combine uses. The host path has two spellings of that sum (the
// per-thread double fold of moe_combine when every job is on the R9700, one
// ascending sum in rms() when a job ran on the 8060S); on this model's data the
// two land on the same double, and a probe that poisoned the norm whenever they
// differed reproduced every id of five 256-token runs, so one tree serves both
// and no thread has to walk the row alone.
// Each lane owns the same three float squares as the original reduction.
// Unrolling the expert loop exposes independent local or mapped peer loads.
// Only lane 0 consumes each adjacent-pair sum.
__global__ __launch_bounds__(256) void hcp_combine(
    const float *__restrict__ e0, const float *__restrict__ e1,
    const int8_t *__restrict__ dev, const float *__restrict__ weight,
    const float *__restrict__ gain, float *__restrict__ r) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int base = blockIdx.x * A;
  float acc[L / 256]{};
  static_assert(L % 256 == 0);
#pragma unroll
  for (int j = 0; j < A; j++) {
    const int job = base + j;
    const float *src = (dev[job] && e1 ? e1 : e0) + job * L + tid;
#pragma unroll
    for (int k = 0; k < L / 256; k++)
      acc[k] += src[k * 256] * weight[job];
  }
  double mass = 0;
#pragma unroll
  for (float v : acc)
    mass += double(v * v);
#pragma unroll
  for (int i = 1; i < 32; i *= 2)
    mass += __shfl_down(mass, i);
  __shared__ double sums[8];
  __shared__ float inv;
  if (!lane)
    sums[tid / 32] = mass;
  __syncthreads();
  if (tid < 32) {
    mass = lane < 8 ? sums[lane] : 0;
#pragma unroll
    for (int i = 1; i < 8; i *= 2)
      mass += __shfl_down(mass, i);
    if (!lane)
      inv = float(1.0 / sqrt(mass / L + 1e-5f));
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < L / 256; k++) {
    const int i = tid + k * 256;
    r[blockIdx.x * L + i] = acc[k] * inv * gain[i];
  }
}

} // namespace nano
