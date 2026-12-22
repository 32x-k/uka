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
#include "device.hpp"
#include "engram_sidecar.hpp"
#include "exl3_kernels.hpp"
#include "short_mqa.hpp"
#include <chrono>
#include <cstdlib>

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
__global__ __launch_bounds__(512) void gdp_prepare(
    const float *__restrict__ proj, const float *__restrict__ meta,
    const float *__restrict__ hist_src, float *__restrict__ hist_dst,
    Token *__restrict__ out, int m, int M) {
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
    // place: index i is read and written by the thread that owns i.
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

// The FP8 codebook of reference.hpp, evaluated instead of looked up.
__device__ __forceinline__ float exl3_fp8(byte x) {
  int m = x & 127, e = m >> 3;
  if (m == 127)
    return NAN;
  float v = ldexpf(float((m & 7) + (e ? 8 : 0)), max(1, e) - 10);
  return x & 128 ? -v : v;
}

// Interleave the k/v projections of one attention layer into the FP8 KV cache.
// The host interleaves k then v per row and runs quantize(k, 128); this does the
// same, one block per row, four 128-wide groups each.
__global__ __launch_bounds__(128) void kv_store(const float *__restrict__ qkv,
                                                float *__restrict__ kv,
                                                int rows, int pos, int query,
                                                bool fp8) {
  const float *k = qkv + size_t(rows) * query + size_t(blockIdx.x) * 256;
  const float *v = qkv + size_t(rows) * (query + 256) + size_t(blockIdx.x) * 256;
  float *dst = kv + size_t(pos + blockIdx.x) * 512;
  auto at = [&](int i) { return i < 256 ? k[i] : v[i - 256]; };
  for (int g = 0; g < 4; g++) {
    const int b = g * 128;
    __shared__ float sp[128];
    float peak = 0;
    for (int j = threadIdx.x; j < 128; j += blockDim.x)
      peak = fmaxf(peak, fabsf(at(b + j)));
    sp[threadIdx.x] = peak;
    __syncthreads();
    for (int step = 1; step < 128; step *= 2) {
      if (!(threadIdx.x & (2 * step - 1)))
        sp[threadIdx.x] = fmaxf(sp[threadIdx.x], sp[threadIdx.x + step]);
      __syncthreads();
    }
    peak = sp[0];
    if (!peak)
      continue;
    // The scale is a power of two, so a last-bit difference in log2f cannot
    // move it: the ceiling pins it and exp2f of an integer is exact.
    const float z = fp8 ? exp2f(ceilf(log2f(peak / 448.f))) : 1.f;
    for (int j = threadIdx.x; j < 128; j += blockDim.x) {
      float x = at(b + j);
      dst[b + j] = fp8 ? exl3_fp8(encode8(x / z)) * z : x;
    }
    __syncthreads();
  }
}

// First index of the maximum, the answer std::max_element gives.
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
    vo[blockIdx.x] = sv[0];
    io[blockIdx.x] = si[0];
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
    best[blockIdx.y] = si[0];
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
  int32_t *idpin = nullptr;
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
  std::array<Vec, chunk> hidden;
  int position = 0, live_slot = 0, limit = dsa::top, eos = -1;
  int hot = 0, hot_total = 0;
  double load_seconds = 0;
  // Speculative rows are candidates until Verify commits a prefix, so their
  // GDP convolution history and recurrent banks are staged separately.
  bool speculative = false;
  double mtp_threshold = 2.8;
  int state_banks = 1;
  int accepted = 0, proposed = 0, rounds = 0, plain = 0;
  std::array<int, 3> accepted_by_depth{};
  // Adaptive speculation keeps MTP only while the drafts of the last rounds
  // still pay for the extra Verify row.
  static constexpr int auto_window = 8;
  std::array<int, auto_window> recent{};
  int recent_at = 0, recent_n = 0;
  bool auto_on = true, auto_decided = false;
  double mtp_rate() const {
    int total = 0;
    for (int i = 0; i < recent_n; i++)
      total += recent[i];
    return recent_n ? double(total) / recent_n : 3;
  }
  // A Verify row of four costs about one Plain row here, because the trellis
  // tile is read once and reused, but every round also pays three draft rows
  // and three full 262144-row head passes. The measured break even on the
  // R9700 is 2.7 committed rows per round, so an automatic switch keeps MTP
  // only when the recent rounds clear that.
  bool want_mtp() {
    if (!auto_decided && recent_n == auto_window) {
      auto_decided = true;
      auto_on = mtp_rate() >= mtp_threshold;
    }
    return auto_on;
  }
  void note_round(int rows) {
    recent[size_t(recent_at)] = rows;
    recent_at = (recent_at + 1) % auto_window;
    recent_n = std::min(recent_n + 1, auto_window);
  }

  Exl3Model(Exl3Checkpoint &checkpoint, bool enable_mtp, int capacity,
            const std::map<std::string, std::array<uint64_t, E>> *profile =
                nullptr)
      : ck(checkpoint), cfg(checkpoint.cfg), pattern(checkpoint.cfg.pattern),
        mtp(enable_mtp), limit(capacity) {
    if (const char *e = std::getenv("UKA_DUAL_MOE"))
      dual_moe = std::atoi(e) != 0;
    if (const char *e = std::getenv("UKA_DUAL_STRIDE"))
      dual_stride = std::clamp(std::atoi(e), 1, 16);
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
    Exl3Stats stats = ck.stats();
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
    load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }
  ~Exl3Model() {
    HIP(hipHostFree(upload));
    HIP(hipHostFree(download));
    HIP(hipHostFree(idpin));
    HIP(hipHostFree(upin[0]));
    HIP(hipHostFree(upin[1]));
    HIP(hipHostFree(hout[0]));
    HIP(hipHostFree(hout[1]));
    for (int d = 0; d < 2; d++)
      for (int r = 0; r < ring; r++) {
        HIP(hipHostFree(jobs_pin[d][r]));
        HIP(hipHostFree(dense_pin[d][r]));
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
    recent.fill(0);
    recent_at = recent_n = 0;
    auto_on = true;
    auto_decided = false;
    for (auto &v : hidden)
      v.clear();
    if (engram)
      engram->reset_suffix();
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
  }
  // One warp per 32 rows, so a pass has rows/32 warps; the k dimension is
  // split to put enough warps in flight per matrix. A single decode row
  // launches only a handful of jobs and needs twice the split of a batch,
  // whose rows already fill the card; the batch keeps the original split so
  // its reduction order stays the one the reference run used.
  static int splits_of(int rows, int m_rows) {
    return m_rows == 1 ? std::clamp(32768 / rows, 1, 64)
                       : std::clamp(16384 / rows, 1, 16);
  }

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

  template <int M, int RATE> void submit_exl3_m(int dev) {
    auto *d = (const Exl3Job *)jobs_dev[dev].p;
    auto s = stream_of(dev);
    int maxb = 0, maxs = 1, maxc = 0;
    for (auto &j : jobs) {
      maxb = std::max(maxb, j.nblocks);
      maxs = std::max(maxs, j.splits);
      maxc = std::max(maxc, j.cols / 128);
    }
    int n = int(jobs.size());
    exl3_input_batch<M><<<dim3(maxc, M, n), 32, 0, s>>>(d);
    exl3_matvec_batch<M, RATE><<<dim3(maxb, maxs, n), 128, 0, s>>>(d);
    exl3_output_batch<M><<<dim3(maxb, M, n), 32, 0, s>>>(d);
  }

  template <int M> void dispatch_rate(int dev, int rate) {
    switch (rate) {
    case 6: submit_exl3_m<M, 6>(dev); break;
    case 7: submit_exl3_m<M, 7>(dev); break;
    case 8: submit_exl3_m<M, 8>(dev); break;
    case 12: submit_exl3_m<M, 12>(dev); break;
    default: throw std::invalid_argument("unsupported EXL3 rate");
    }
  }

  // Submit the queued matrices on `dev` and clear the queue. Does not sync.
  void submit_exl3(int dev, int M, int rate) {
    require(!jobs.empty() && dev >= 0 && dev < 2 && M >= 1 && M <= chunk &&
            jobs.size() <= jobs_cap);
    size_t xh = 0, raw = 0;
    for (auto &j : jobs) {
      j.splits = splits_of(j.rows, M);
      j.per = (j.cols / 16 + j.splits - 1) / j.splits;
      xh += size_t(M) * j.cols;
      raw += size_t(j.splits) * M * j.rows;
    }
    ensure(batch_xh[dev], xh * sizeof(float));
    ensure(batch_raw[dev], raw * sizeof(float));
    ensure(jobs_dev[dev], jobs.size() * sizeof(Exl3Job));
    size_t xo = 0, ro = 0;
    for (auto &j : jobs) {
      j.xh = (float *)batch_xh[dev].p + xo;
      xo += size_t(M) * j.cols;
      j.raw = (float *)batch_raw[dev].p + ro;
      ro += size_t(j.splits) * M * j.rows;
    }
    ring_slot(dev);
    Exl3Job *pin = jobs_pin[dev][ring_at[dev]];
    ring_at[dev] = (ring_at[dev] + 1) % ring;
    std::copy(jobs.begin(), jobs.end(), pin);
    HIP(hipMemcpyAsync(jobs_dev[dev].p, pin, jobs.size() * sizeof(Exl3Job),
                       hipMemcpyHostToDevice, stream_of(dev)));
    if (M == 1)
      dispatch_rate<1>(dev, rate);
    else if (M == 2)
      dispatch_rate<2>(dev, rate);
    else if (M == 4)
      dispatch_rate<4>(dev, rate);
    else
      dispatch_rate<8>(dev, rate);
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

  template <int M> void submit_dense_m(int dev) {
    int maxb = 0;
    for (auto &j : dense_jobs)
      maxb = std::max(maxb, (j.rows + 3) / 4);
    exl3_dense_batch<M><<<dim3(maxb, 1, int(dense_jobs.size())), 128, 0,
                          stream_of(dev)>>>((const DenseJob *)dense_dev[dev].p);
  }

  // Dense BF16 matrices all live on the R9700 and the router/latent pair of a
  // layer reads the same activation, so they share one launch as well.
  void submit_dense(int dev, int M) {
    require(!dense_jobs.empty() && dev == 0 && dense_jobs.size() <= jobs_cap);
    ensure(dense_dev[dev], dense_jobs.size() * sizeof(DenseJob));
    ring_slot(dev);
    DenseJob *pin = dense_pin[dev][ring_at[dev]];
    ring_at[dev] = (ring_at[dev] + 1) % ring;
    std::copy(dense_jobs.begin(), dense_jobs.end(), pin);
    HIP(hipMemcpyAsync(dense_dev[dev].p, pin, dense_jobs.size() * sizeof(DenseJob),
                       hipMemcpyHostToDevice, stream_of(dev)));
    if (M == 1)
      submit_dense_m<1>(dev);
    else if (M == 2)
      submit_dense_m<2>(dev);
    else if (M == 4)
      submit_dense_m<4>(dev);
    else
      submit_dense_m<8>(dev);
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
    std::memcpy(idpin, ids.data(), M * sizeof(int32_t));
    HIP(hipMemcpyAsync(ids_dev, idpin, M * sizeof(int32_t),
                       hipMemcpyHostToDevice, 0));
    embed_ready<M>();
  }
  // The same, for a batch whose token IDs are already in ids_dev.
  template <size_t M> void embed_ready() {
    auto &e = int8.at("tok_embeddings");
    use(0);
    int8w32_rows<<<int(M), 64, 0, 0>>>(e.q, e.scales, ids_dev, int(M), D, out);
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
                                   int layer) {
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
    submit_exl3(0, int(M), wq.rate);
    submit_dense(0, int(M));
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
    submit_exl3(0, int(M), wo.rate);
    HIP(hipGetLastError());
  }

  template <size_t M>
  void attention_dev(const std::string &base, const float *src, int layer,
                     int pos, bool fp8 = true) {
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
    submit_exl3(0, int(M), wq.rate);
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
    submit_exl3(0, int(M), wo.rate);
    HIP(hipGetLastError());
  }

  // Shared expert or dense FFN: the hidden activation stays on the device
  // between the two trellis passes.
  template <size_t M> void ffn_dev(const std::string &mlp, const float *src) {
    auto &w1 = mats.at(mlp + "w1");
    auto &w2 = mats.at(mlp + "w2");
    require(w1.cols == D && w2.rows == D && w2.cols == w1.rows);
    use(0);
    push_exl3(w1, src, act);
    submit_exl3(0, int(M), w1.rate);
    int n = int(M) * w1.rows;
    exl3_activate<<<(n + 255) / 256, 256, 0, 0>>>(act, n);
    push_exl3(w2, act, out);
    submit_exl3(0, int(M), w2.rate);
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
  };

  template <size_t M> void moe_begin(const std::string &base, const float *src,
                                     Route &rt) {
    auto &group = experts.at(base);
    require(int(group.size()) == E);
    use(0);
    push_dense(base + "gate.weight", src, dproj);
    push_dense(base + "routed_expert_down_proj.weight", src,
               dproj + size_t(M) * E);
    submit_dense(0, int(M));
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

  template <size_t M> void moe_finish(const std::string &base, Route &rt) {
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
      submit_exl3(d, 1, rate1);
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
      submit_exl3(d, 1, rate2);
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
    submit_dense(0, int(M));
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
  void draft_dev(int row, int pos, const Vec *h, bool cache_only) {
    const std::string b = "mtp_layers.0.";
    use(0);
    if (h) {
      require(h->size() == size_t(D));
      HIP(hipMemcpyAsync(dhid, h->data(), D * sizeof(float),
                         hipMemcpyHostToDevice, 0));
    }
    auto &te = int8.at("tok_embeddings");
    int8w32_rows<<<1, 64, 0, 0>>>(te.q, te.scales, ids_dev + row, 1, D, dtmp);
    rms_norm<<<1, 256, 0, 0>>>(dtmp, vdev("mtp_norm_e.weight"), D);
    HIP(hipMemcpyAsync(dtmp + D, dhid, D * sizeof(float),
                       hipMemcpyDeviceToDevice, 0));
    rms_norm<<<1, 256, 0, 0>>>(dtmp + D, vdev("mtp_norm_h.weight"), D);
    float *x = dtmp + 2 * D;
    push_exl3(mats.at("mtp_linear"), dtmp, x);
    submit_exl3(0, 1, mats.at("mtp_linear").rate);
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
      submit_exl3(0, 1, wk.rate);
      HIP(hipMemcpyAsync(cache + size_t(8) * dsa::top * 512 +
                             size_t(pos) * 512,
                         out, 512 * sizeof(float), hipMemcpyDeviceToDevice, 0));
      HIP(hipGetLastError());
      return;
    }
    Route rt;
    moe_begin<1>(b, dshort, rt);
    attention_dev<1>(b + "attention.", dx, 8, pos, false);
    add_inplace<<<(D + 255) / 256, 256, 0, 0>>>(x, out, D);
    HIP(hipMemcpyAsync(dx, x, D * sizeof(float), hipMemcpyDeviceToDevice, 0));
    rms_norm<<<1, 256, 0, 0>>>(dx, vdev(b + "ffn_norm.weight"), D);
    ffn_dev<1>(b + "shared_experts.", dx);
    moe_finish<1>(b, rt);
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

  // One MTP round: three drafts, one Verify row of four, then commit the
  // matching prefix. The recurrent banks and the convolution history advance
  // by the committed length only.
  int verify(std::vector<int> &out, bool repeat) {
    use(0);
    idpin[0] = out.back();
    HIP(hipMemcpyAsync(ids_dev, idpin, sizeof(int32_t), hipMemcpyHostToDevice,
                       0));
    // The draft chain starts from the row the last verify committed, which is
    // hidden[0]; dhid still holds row 0 of the target block that produced it.
    HIP(hipMemcpyAsync(dhid, hidden[0].data(), D * sizeof(float),
                       hipMemcpyHostToDevice, 0));
    for (int m = 0; m < 3; m++)
      draft_dev(m, position - 1 + m, nullptr, false);
    proposed += 3;
    speculative = true;
    auto target = forward<4>(std::array<int, 4>{}, true, true);
    speculative = false;
    auto ids = draft_ids;
    int n = 0;
    while (true) {
      out.push_back(target[size_t(n++)]);
      if (n == 4 || out.back() != ids[size_t(n)])
        break;
      ++accepted_by_depth[size_t(n - 1)];
      ++accepted;
      if (!repeat && out.back() == eos)
        break;
    }
    // Replay the committed rows through the draft layer so its KV cache holds
    // the accepted tokens instead of the rejected candidates.
    for (int m = 1; m < n; m++)
      draft_dev(m, position - 1 + m, &hidden[size_t(m - 1)], true);
    hidden[0] = hidden[size_t(n - 1)];
    conv_live = (conv_live + n) % state_banks;
    live_slot = (live_slot + n) % state_banks;
    position += n;
    ++rounds;
    note_round(n - 1);
    return n;
  }

  // ---- forward ------------------------------------------------------------
  template <size_t M>
  std::array<int, M> forward(const std::array<int, M> &ids,
                             bool every_row = true, bool ids_ready = false) {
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
      read_dev<M>(i, dx);
      if (carry)
        read_shortcut_dev<M>(i);
      if (kind == 'M')
        gdp_dev<M>(base + "attention.", dx, g++);
      else if (kind == '*')
        attention_dev<M>(base + "attention.", dx, a++, position);
      else {
        auto mlp = base + (routed ? "shared_experts." : "ffn.ffn.");
        Route rt;
        if (routed)
          moe_begin<M>(base, dshort, rt);
        ffn_dev<M>(mlp, dx);
        if (routed) {
          moe_finish<M>(base, rt);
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
      HIP(hipMemcpyAsync(download, dhid, size_t(M) * D * sizeof(float),
                         hipMemcpyDeviceToHost, 0));
    }
    auto result = head_dev<M>(every_row);
    if (mtp)
      for (int m = 0; m < int(M); m++)
        hidden[size_t(m)].assign(download + size_t(m) * D,
                                 download + size_t(m + 1) * D);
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
        if (mtp && rest.size() > 1) {
          idpin[0] = rest[1];
          HIP(hipMemcpyAsync(ids_dev, idpin, sizeof(int32_t),
                             hipMemcpyHostToDevice, 0));
          draft_dev(0, position - 1, &hidden[0], true);
        }
      }
    }
    return next;
  }
};

} // namespace nano
