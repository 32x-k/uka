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
// Bit-exact reproduction of the host libm expf: the exp2f-table algorithm with
// a 32 entry table and a cubic evaluated in double. The device expf disagrees
// with the host on a few percent of inputs by one ulp, which is enough to move
// a greedy argmax a few hundred tokens later, so the GDP tail has to ask the
// host's question and get the host's answer.
__device__ const unsigned long long expf_tab[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f,
    0x3fef9301d0125b51, 0x3fef72b83c7d517b, 0x3fef54873168b9aa,
    0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715,
    0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429,
    0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74,
    0x3feea11473eb0187, 0x3feea589994cce13, 0x3feeace5422aa0db,
    0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c,
    0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da, 0x3fefd0765b6e4540};
__device__ __forceinline__ float host_expf(float x) {
  unsigned abstop = (__float_as_uint(x) >> 20) & 0x7ff;
  if (abstop >= (__float_as_uint(88.0f) >> 20)) {
    if (__float_as_uint(x) == 0xff800000u)
      return 0.f;
    if (abstop >= 0x7f8u)
      return x + x;
    if (x > 0x1.62e42ep6f)
      return __int_as_float(0x7f800000);
    if (x < -0x1.9fe368p6f)
      return 0.f;
  }
  double z = 0x1.71547652b82fep+5 * (double)x;
  double kd = z + 0x1.8p52;
  unsigned long long ki = __double_as_longlong(kd);
  kd -= 0x1.8p52;
  double r = z - kd;
  double s = __longlong_as_double(expf_tab[ki % 32] + (ki << 47));
  double p = 0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13;
  double y = 0x1.62e42ff0c52d6p-6 * r + 1.0;
  y = p * (r * r) + y;
  return (float)(y * s);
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

  float *stage[2]{}, *zdev[2]{}, *pre[2]{}, *eout[2]{};
  float *out = nullptr, *act = nullptr, *mqa = nullptr, *gdp_out = nullptr;
  float *state = nullptr, *cache = nullptr;
  float *upload = nullptr, *download = nullptr, *upin[2]{}, *hout[2]{};
  Token *tokens = nullptr;
  int32_t *ids_dev = nullptr;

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
    stage[0] = (float *)gpu[0].alloc(cap_in * sizeof(float));
    zdev[0] = (float *)gpu[0].alloc(chunk * L * sizeof(float));
    pre[0] = (float *)gpu[0].alloc(size_t(chunk) * A * F * sizeof(float));
    eout[0] = (float *)gpu[0].alloc(chunk * A * L * sizeof(float));
    gpu[1].select();
    stage[1] = (float *)gpu[1].alloc(chunk * L * sizeof(float));
    zdev[1] = (float *)gpu[1].alloc(chunk * L * sizeof(float));
    pre[1] = (float *)gpu[1].alloc(size_t(chunk) * A * F * sizeof(float));
    eout[1] = (float *)gpu[1].alloc(chunk * A * L * sizeof(float));
    gpu[0].select();
    HIP(hipHostMalloc(&upload, cap_in * sizeof(float)));
    HIP(hipHostMalloc(&download, cap_out * sizeof(float)));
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
    load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
  }
  ~Exl3Model() {
    HIP(hipHostFree(upload));
    HIP(hipHostFree(download));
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

  Triple triple(const std::string &key) {
    auto &x = vectors.at(key);
    require(x.size() == 3);
    return {x[0], x[1], x[2]};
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
  // outlive the enqueue: a small ring is enough because a stream is never more
  // than a few batches ahead of the next sync.
  static constexpr int ring = 8;
  Exl3Job *jobs_pin[2][ring] = {};
  DenseJob *dense_pin[2][ring] = {};
  int ring_at[2] = {0, 0};
  std::vector<Exl3Job> jobs;
  std::vector<DenseJob> dense_jobs;
  static constexpr size_t jobs_cap = 160;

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

  Vec take(size_t n) {
    require(n <= size_t(cap_out));
    use(0);
    HIP(hipMemcpyAsync(download, out, n * sizeof(float), hipMemcpyDeviceToHost,
                       0));
    HIP(hipStreamSynchronize(0));
    Vec y(download, download + n);
    finite(y);
    return y;
  }

  Vec gemv(const Exl3Mat &m, const Vec &x) {
    require(m.dev == 0 && x.size() == size_t(m.cols));
    upload_stage(0, x.data(), x.size());
    push_exl3(m, stage[0], out);
    submit_exl3(0, 1, m.rate);
    return take(size_t(m.rows));
  }

  // ---- layer primitives ---------------------------------------------------
  // Wide residual read: the three streams weighted by the shared read logit,
  // then the sublayer input norm. Rows are contiguous.
  static Vec read_wide(const std::vector<Wide> &wide, Triple logits,
                       Input gain) {
    Vec x(wide.size() * D);
    for (size_t m = 0; m < wide.size(); m++) {
      auto row = std::span(x).subspan(m * D, D);
      for (int s = 0; s < 3; s++) {
        const float w = sigmoid(logits[size_t(s)]);
        for (int j = 0; j < D; j++)
          row[j] += w * wide[m].streams[size_t(s)][j];
      }
      rms(row, gain);
    }
    return x;
  }
  static Vec normalized(const Wide &wide, Triple logits, Input gain) {
    std::vector<Wide> one{wide};
    return read_wide(one, logits, gain);
  }

  template <size_t M> Vec embed(const std::array<int, M> &ids) {
    auto &e = int8.at("tok_embeddings");
    require(e.rows == 262144 && e.cols == D);
    for (int id : ids)
      require(id >= 0 && id < e.rows);
    use(0);
    std::memcpy(upload, ids.data(), M * sizeof(int32_t));
    HIP(hipMemcpyAsync(ids_dev, upload, M * sizeof(int32_t),
                       hipMemcpyHostToDevice, 0));
    int8w32_rows<<<int(M), 64, 0, 0>>>(e.q, e.scales, ids_dev, int(M), D,
                                     out);
    HIP(hipGetLastError());
    return take(size_t(M) * D);
  }

  Vec head_scores(Input h) {
    auto &o = int8.at("output");
    require(h.size() == size_t(D) && o.rows == 262144 && o.cols == D);
    upload_stage(0, h.data(), size_t(D));
    int8w32_gemv<1><<<o.rows, 32, 0, 0>>>(o.q, o.scales, stage[0], out, o.rows,
                                          o.cols);
    HIP(hipGetLastError());
    return take(size_t(o.rows));
  }
  int head(Input h) {
    auto scores = head_scores(h);
    return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
  }

  template <int M> std::array<int, M> head_rows(Input all) {
    auto &o = int8.at("output");
    require(all.size() == size_t(M) * D && o.rows == 262144 && o.cols == D);
    upload_stage(0, all.data(), all.size());
    int8w32_gemv<M><<<o.rows, 32, 0, 0>>>(o.q, o.scales, stage[0], out, o.rows,
                                          o.cols);
    HIP(hipGetLastError());
    auto scores = take(size_t(M) * o.rows);
    std::array<int, M> best{};
    for (int m = 0; m < int(M); m++) {
      auto first = scores.begin() + size_t(m) * o.rows;
      best[size_t(m)] = int(std::max_element(first, first + o.rows) - first);
    }
    return best;
  }

  template <size_t M> Vec gdp(const std::string &base, const Vec &x, int layer) {
    require(x.size() == size_t(M) * D);
    auto &wq = mats.at(base + "wq");
    auto &wk = mats.at(base + "wk");
    auto &wv = mats.at(base + "wv");
    auto &wo = mats.at(base + "wo");
    auto &wo_gate = mats.at(base + "wo_gate");
    require(wq.rows == D && wq.cols == D && wk.rows == R * D &&
            wk.cols == D && wv.rows == R * H * V && wv.cols == D);
    require(wo.rows == D && wo.cols == H * V && wo_gate.rows == H * V &&
            wo_gate.cols == D);
    // Block-major projection layout: each matrix owns M contiguous rows, the
    // same order gdp_prepare walks with a running offset.
    int offset = 0;
    auto at = [&](int n) {
      auto p = out + size_t(offset);
      offset += int(M) * n;
      return p;
    };
    require(wq.rate == wk.rate && wq.rate == wv.rate &&
            wq.rate == wo_gate.rate && wq.cols == D && wk.cols == D &&
            wv.cols == D && wo_gate.cols == D);
    upload_stage(0, x.data(), x.size());
    // Four matrices read the same activation, so they share one pass.
    push_exl3(wq, stage[0], at(D));
    push_exl3(wk, stage[0], at(R * D));
    push_exl3(wv, stage[0], at(R * H * V));
    push_dense(base + "w_beta.weight", stage[0], at(H * R));
    push_dense(base + "w_decay.weight", stage[0], at(H));
    push_exl3(wo_gate, stage[0], at(H * V));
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
      int src = speculative_rows ? (conv_live + m) % state_banks : conv_live;
      int dst = speculative_rows ? (conv_live + m + 1) % state_banks : conv_live;
      gdp_prepare<<<1, 512, 0, 0>>>(out, gdp_meta + size_t(layer) * meta_stride,
                                    conv_banks + size_t(src) * bank +
                                        size_t(layer) * 3 * width,
                                    conv_banks + size_t(dst) * bank +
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
    return take(size_t(M) * D);
  }

  template <size_t M>
  Vec attention(const std::string &base, const Vec &x, int layer, int pos,
                bool fp8 = true) {
    require(x.size() == size_t(M) * D);
    auto &wq = mats.at(base + "wq");
    auto &wk = mats.at(base + "wk");
    auto &wv = mats.at(base + "wv");
    auto &wo = mats.at(base + "wo");
    require(wq.rows == 4096 && wk.rows == 256 && wv.rows == 256 &&
            wo.rows == D && wo.cols == 4096);
    require(wq.rate == wk.rate && wq.rate == wv.rate && wq.cols == D &&
            wk.cols == D && wv.cols == D);
    upload_stage(0, x.data(), x.size());
    push_exl3(wq, stage[0], out);
    push_exl3(wk, stage[0], out + size_t(M) * 4096);
    push_exl3(wv, stage[0], out + size_t(M) * 4352);
    submit_exl3(0, int(M), wq.rate);
    Vec qkv = take(size_t(M) * 4608);
    Vec k(size_t(M) * 512);
    // The three projections are staged as one block-major buffer, so the
    // query rows are already contiguous while K and V follow after them.
    for (int m = 0; m < int(M); m++) {
      std::copy_n(qkv.data() + size_t(M) * 4096 + size_t(m) * 256, 256,
                  k.data() + size_t(m) * 512);
      std::copy_n(qkv.data() + size_t(M) * 4352 + size_t(m) * 256, 256,
                  k.data() + size_t(m) * 512 + 256);
    }
    // The short-context path keeps the KV cache in FP8, as the DSA indexer
    // does for the sparse path. The MTP draft layer is not quantized.
    if (fp8)
      quantize(k, 128);
    auto kv = cache + size_t(layer) * dsa::top * 512;
    HIP(hipMemcpyAsync(kv + size_t(pos) * 512, k.data(),
                       k.size() * sizeof(float), hipMemcpyHostToDevice, 0));
    std::copy_n(qkv.begin(), size_t(M) * 4096, upload);
    HIP(hipMemcpyAsync(stage[0], upload, size_t(M) * 4096 * sizeof(float),
                       hipMemcpyHostToDevice, 0));
    if (M == 1)
      short_mqa<<<16, 256, 0, 0>>>(stage[0], kv, pos + 1, mqa);
    else
      short_mqa<<<dim3(16, M), 256, 0, 0>>>(stage[0], kv, pos + 1, mqa);
    HIP(hipGetLastError());
    push_exl3(wo, mqa, out);
    submit_exl3(0, int(M), wo.rate);
    return take(size_t(M) * D);
  }

  // MTP draft: embed the next token, project with the draft linear layer and
  // run the single MTP layer (shortcut MoE plus DSA attention). With
  // cache_only the KV row is written and only the embedding is returned.
  Vec draft(Vec h, int id, int pos, bool cache_only = false) {
    const std::string b = "mtp_layers.0.";
    auto e = embed<1>({id});
    rms(e, vectors.at("mtp_norm_e.weight"));
    rms(h, vectors.at("mtp_norm_h.weight"));
    e.insert(e.end(), h.begin(), h.end());
    auto x = gemv(mats.at("mtp_linear"), e);
    auto shortcut = x, q = x;
    rms(shortcut, vectors.at(b + "shortcut_moe_pre_norm.weight"));
    rms(q, vectors.at(b + "attention_norm.weight"));
    if (cache_only) {
      upload_stage(0, q.data(), q.size());
      auto &wk = mats.at(b + "attention.wk");
      auto &wv = mats.at(b + "attention.wv");
      require(wk.rate == wv.rate);
      push_exl3(wk, stage[0], out);
      push_exl3(wv, stage[0], out + 256);
      submit_exl3(0, 1, wk.rate);
      auto kv = take(512);
      HIP(hipMemcpyAsync(cache + size_t(8) * dsa::top * 512 + size_t(pos) * 512,
                         kv.data(), kv.size() * sizeof(float),
                         hipMemcpyHostToDevice, 0));
      return {};
    }
    auto r = moe<1>(b, shortcut);
    auto a = attention<1>(b + "attention.", q, 8, pos, false);
    for (size_t j = 0; j < x.size(); j++)
      x[j] += a[j];
    auto u = x;
    rms(u, vectors.at(b + "ffn_norm.weight"));
    u = ffn<1>(b + "shared_experts.", u);
    for (size_t j = 0; j < x.size(); j++)
      x[j] += u[j] + r[j];
    rms(x, vectors.at("mtp_norm.weight"));
    return x;
  }

  // One MTP round: three drafts, one Verify row of four, then commit the
  // matching prefix. The recurrent banks and the convolution history advance
  // by the committed length only.
  int verify(std::vector<int> &out, bool repeat) {
    std::array<int, 4> ids{out.back()};
    Vec h = hidden[0];
    for (int m = 0; m < 3; m++) {
      h = draft(std::move(h), ids[size_t(m)], position - 1 + m);
      auto scores = head_scores(h);
      ids[size_t(m + 1)] =
          int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }
    proposed += 3;
    speculative = true;
    auto target = forward<4>(ids, true);
    speculative = false;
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
      draft(hidden[size_t(m - 1)], ids[size_t(m)], position - 1 + m, true);
    hidden[0] = hidden[size_t(n - 1)];
    conv_live = (conv_live + n) % state_banks;
    live_slot = (live_slot + n) % state_banks;
    position += n;
    ++rounds;
    note_round(n - 1);
    return n;
  }

  // Shared expert or dense FFN: keep the hidden activation on the device
  // between the two trellis passes.
  template <size_t M> Vec ffn(const std::string &mlp, const Vec &x) {
    require(x.size() == size_t(M) * D);
    auto &w1 = mats.at(mlp + "w1");
    auto &w2 = mats.at(mlp + "w2");
    require(w1.cols == D && w2.rows == D && w2.cols == w1.rows);
    upload_stage(0, x.data(), x.size());
    push_exl3(w1, stage[0], act);
    submit_exl3(0, int(M), w1.rate);
    int n = M * w1.rows;
    exl3_activate<<<(n + 255) / 256, 256, 0, 0>>>(act, n);
    HIP(hipGetLastError());
    push_exl3(w2, act, out);
    submit_exl3(0, int(M), w2.rate);
    return take(size_t(M) * D);
  }

  // Routed experts: the router and the latent projection read the shortcut,
  // each selected expert maps the latent vector and the sum is restored to D.
  template <size_t M> Vec moe(const std::string &base, const Vec &shortcut) {
    require(shortcut.size() == size_t(M) * D);
    auto &group = experts.at(base);
    require(int(group.size()) == E);
    // The 8060S holds every expert when the split is on; otherwise it holds
    // only the cold ones and `group` is the only map to read.
    auto &uma = dual_moe ? experts_uma.at(base) : group;
    auto &hot_of = hot_set.at(base);
    auto &bias = vectors.at(base + "router_biases");
    auto &gain = vectors.at(base + "routed_expert_norm.weight");
    upload_stage(0, shortcut.data(), shortcut.size());
    push_dense(base + "gate.weight", stage[0], out);
    push_dense(base + "routed_expert_down_proj.weight", stage[0],
               out + size_t(M) * E);
    submit_dense(0, int(M));
    Vec proj = take(size_t(M) * (E + L));
    std::array<std::array<Choice, A>, M> choices{};
    std::array<std::array<int, A>, M> devs{};
    bool used[2] = {false, false};
    // One row per layer cannot amortise the second stream, so the residency
    // placement stays for plain decode. Prefill's M=8 batch already keeps the
    // 8060S busy with the cold experts, and moving hot jobs there measured
    // slower; only the M=4 verify block splits the hot set.
    bool split = dual_moe && M == 4;
    Vec z(size_t(M) * L);
    for (int m = 0; m < int(M); m++) {
      choices[size_t(m)] = route(Input(proj).subspan(size_t(m) * E, E), bias);
      std::copy_n(proj.data() + size_t(M) * E + size_t(m) * L, L,
                  z.data() + size_t(m) * L);
      for (int j = 0; j < A; j++) {
        int id = choices[size_t(m)][size_t(j)].id;
        bool hot = hot_of.at(size_t(id));
        int d;
        if (!split)
          d = hot ? 0 : 1;
        else if (!hot)
          d = 1;
        else
          d = (m * A + j) % dual_stride == dual_stride - 1 ? 1 : 0;
        devs[size_t(m)][size_t(j)] = d;
        used[d] = true;
        if (record_hits)
          ++hits[base][size_t(id)];
      }
    }
    // Enqueue both devices before waiting on either. The two streams touch
    // disjoint buffers, so the second card's reads overlap the first card's
    // tail instead of serialising behind it.
    for (int d = 0; d < 2; d++) {
      if (!used[d])
        continue;
      upload_stage(d, z.data(), z.size());
      use(d);
      // Every (row, expert) pair of this device is one job of a single pass:
      // the whole layer becomes three launches instead of 3 * M * A.
      int rate1 = -1;
      for (int m = 0; m < int(M); m++)
        for (int j = 0; j < A; j++) {
          if (devs[size_t(m)][size_t(j)] != d)
            continue;
          auto &e = (d ? uma : group)
                        .at(size_t(choices[size_t(m)][size_t(j)].id));
          require(e[0].rows == F && e[0].cols == L && e[1].rows == L &&
                  e[1].cols == F);
          if (rate1 < 0)
            rate1 = e[0].rate;
          require(e[0].rate == rate1);
          push_exl3(e[0], stage[d] + size_t(m) * L, pre[d] + size_t(m) * A * F +
                                                      size_t(j) * F);
        }
      submit_exl3(d, 1, rate1);
      exl3_activate<<<(size_t(M) * A * F + 255) / 256, 256, 0, stream_of(d)>>>(
          pre[d], int(size_t(M) * A * F));
      HIP(hipGetLastError());
      int rate2 = -1;
      for (int m = 0; m < int(M); m++)
        for (int j = 0; j < A; j++) {
          if (devs[size_t(m)][size_t(j)] != d)
            continue;
          auto &e = (d ? uma : group)
                        .at(size_t(choices[size_t(m)][size_t(j)].id));
          if (rate2 < 0)
            rate2 = e[1].rate;
          require(e[1].rate == rate2);
          push_exl3(e[1], pre[d] + size_t(m) * A * F + size_t(j) * F,
                    eout[d] + size_t(m) * A * L + size_t(j) * L);
        }
      submit_exl3(d, 1, rate2);
      // The kernels and the copy are already ordered on this stream, so the
      // sync that used to precede the copy was empty: copy and wait once.
      HIP(hipMemcpyAsync(hout[d], eout[d], size_t(M) * A * L * sizeof(float),
                         hipMemcpyDeviceToHost, stream_of(d)));
    }
    for (int d = 0; d < 2; d++)
      if (used[d]) {
        use(d);
        HIP(hipStreamSynchronize(stream_of(d)));
      }
    Vec r(size_t(M) * L);
    for (int m = 0; m < int(M); m++)
      for (int j = 0; j < A; j++) {
        auto v = hout[devs[size_t(m)][size_t(j)]] + size_t(m) * A * L +
                 size_t(j) * L;
        const float w = choices[size_t(m)][size_t(j)].weight;
        for (int i = 0; i < L; i++)
          r[size_t(m) * L + size_t(i)] += v[i] * w;
      }
    for (int m = 0; m < int(M); m++)
      rms(std::span(r).subspan(size_t(m) * L, L), gain);
    upload_stage(0, r.data(), r.size());
    push_dense(base + "routed_expert_up_proj.weight", stage[0], out);
    submit_dense(0, int(M));
    return take(size_t(M) * D);
  }

  // ---- forward ------------------------------------------------------------
  template <size_t M>
  std::array<int, M> forward(const std::array<int, M> &ids,
                             bool every_row = true) {
    require(position + int(M) <= limit);
    auto rows = embed(ids);
    std::vector<Wide> wide;
    wide.reserve(M);
    for (int m = 0; m < int(M); m++)
      wide.emplace_back(
          Vec(rows.begin() + size_t(m) * D, rows.begin() + size_t(m + 1) * D));
    std::array<std::string_view, M> engram_pieces{};
    if (engram)
      for (int m = 0; m < int(M); ++m)
        engram_pieces[size_t(m)] = engram_tokens(ids[size_t(m)]);
    std::array<int, M> result{};
    int g = 0, a = 0;
    // The shortcut router reads the pre-attention residual of the layer that
    // owns the routed experts, so it is captured one iteration early and
    // consumed by the following 'E' layer.
    Vec shortcut;
    for (int i = 0; i < 72; i++) {
      char kind = pattern[size_t(i)];
      auto base = "layers." + std::to_string(i - (kind == 'E')) + ".";
      bool mixer = kind == 'M' || kind == '*';
      auto part = base + (mixer ? "attention" : "ffn");
      auto conn = part + "_connection.";
      Vec x = read_wide(wide, triple(conn + "reader.read_logit"),
                        vectors.at(part + "_norm.weight"));
      if (mixer && pattern[size_t(i) + 1] == 'E')
        shortcut = read_wide(wide, triple(base + "shortcut_moe_reader.read_logit"),
                             vectors.at(base + "shortcut_moe_pre_norm.weight"));
      Vec y;
      if (kind == 'M')
        y = gdp<M>(part + ".", x, g++);
      else if (kind == '*')
        y = attention<M>(part + ".", x, a++, position);
      else {
        auto mlp = base + (kind == 'E' ? "shared_experts." : "ffn.ffn.");
        y = ffn<M>(mlp, x);
        if (kind == 'E') {
          auto r = moe<M>(base, shortcut);
          for (size_t j = 0; j < y.size(); j++)
            y[j] += r[j];
        }
      }
      auto write = triple(conn + "writer.write_logit");
      auto retention = triple(conn + "writer.discount.retention_logit");
      for (int m = 0; m < int(M); m++)
        wide[size_t(m)].write(Input(y).subspan(size_t(m) * D, D), write,
                              retention);
      // Layer 1 mHC Stream 2 isolation. The sidecar writes only Stream 2 and
      // is skipped entirely when --engram was not requested.
      if (engram && i == 1)
        for (int m = 0; m < int(M); m++) {
          std::array<std::span<float>, 3> streams{
              wide[size_t(m)].streams[0], wide[size_t(m)].streams[1],
              wide[size_t(m)].streams[2]};
          engram->inject_with(
              std::span<const std::string_view>(engram_pieces.data(),
                                                size_t(m)),
              streams);
        }
      if (kind == 'E')
        shortcut.clear();
    }
    if (engram)
      for (int m = 0; m < int(M); m++)
        engram->append(engram_pieces[size_t(m)]);
    // A single decode row advances the position it was written at; wider
    // batches are advanced by the caller once the whole block is committed.
    if constexpr (M == 1)
      ++position;
    auto read = triple("wide_residual_readout.read_logit");
    auto &gain = vectors.at("norm.weight");
    Vec all;
    for (int m = 0; m < int(M); m++) {
      auto &h = hidden[size_t(m)];
      h = normalized(wide[size_t(m)], read, gain);
      if (every_row || m == M - 1)
        all.insert(all.end(), h.begin(), h.end());
    }
    if constexpr (M == 1)
      result[0] = head(all);
    else if constexpr (M == 4) {
      if (every_row)
        result = head_rows<4>(all);
      else
        result[M - 1] = head(all);
    } else
      result[M - 1] = head(all);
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
        if (mtp && rest.size() > 1)
          draft(hidden[0], rest[1], position - 1, true);
      }
    }
    return next;
  }
};

} // namespace nano
