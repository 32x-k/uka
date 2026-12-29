#pragma once

#include "uka/exl3_matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

namespace uka {

// Bitrate is represented in half-bit units throughout the kernel dispatch.
__host__ __device__ constexpr bool exl3_supported_rate(int rate) {
  return rate >= 3 && rate <= 16;
}

// Trellis tiles are circular streams stored most-significant-bit first in
// native 32-bit words. Each state is the 16 bits ending at its code position.
struct Exl3StateWindow {
  int current, previous, shift;
};

__host__ __device__ constexpr Exl3StateWindow
exl3_state_window(int position, int rate) {
  const int end = (position + 1) * rate / 2;
  const int word = (end - 1) / 32;
  return {word, word ? word - 1 : rate * 4 - 1, (32 - end % 32) % 32};
}

// Views returned by matrix() live as long as this checkpoint.
class Exl3Checkpoint {
  struct Impl;
  std::shared_ptr<Impl> impl;

public:
  bool open(const std::string &directory, std::string &error);
  // Normalized quantization identity and nominal model bitrate from
  // quantization_config.json (or the embedded config quantization_config).
  // They are metadata fingerprints only; tensor bytes remain authoritative.
  std::string quant_identity() const;
  double nominal_bpw() const;
  bool dense(const std::string &name, const std::vector<size_t>& shape,
             const void*& data, bool& bf16, std::string& error);
  bool matrix(const std::string &prefix, Exl3Matrix &result,
              std::string &error);
  // Candidate file spans for optional buffered reads, with exclusive ends.
  struct ReadRange {
    std::string path;
    size_t first, end;
  };
  std::vector<ReadRange> language_ranges(
      bool (*include_file)(const std::string &) = nullptr) const;
  // Maps a pointer returned by dense()/matrix() back to its shard file path
  // and byte offset within that file (for direct-I/O loaders).
  bool locate(const void *ptr, std::string &path, uint64_t &off) const;
};

void launch_exl3_embed(const uint16_t* row, float* residual, int hidden, int streams, hipStream_t stream);
void launch_exl3_embed_batch(const uint16_t* table, const int32_t* tok_ids, float* out, int T, int hidden, hipStream_t stream);
void launch_exl3_embed_batch_hc(const uint16_t* table, const int32_t* tok_ids, float* out, int T, int hidden, int hc, hipStream_t stream);
void launch_exl3_expand_qk(const float* qk, float* expanded, int groups, int heads, int dim, hipStream_t stream);
void launch_exl3_expand_qk_batch(const float* qk, float* expanded, int groups, int heads, int dim,
                                 int T, size_t in_stride, size_t out_stride, hipStream_t stream);

// Host reference returns row-major [N,K] weights, including both rotations and
// scales.
std::vector<float> exl3_dequantize(const Exl3Matrix &matrix);

// Lossless load-time tile permutations for RDNA wave32 kernels. The repacked
// payload has exactly the same byte count as the checkpoint tensor; no header,
// padding, duplicate weight copy, or requantization is introduced. Gfx1201
// groups four consecutive sets of eight K/N tiles for fdot2 GEMV.
// Gfx1151 groups the eight K tiles consumed by one 8-wave WMMA tile block.
enum class Exl3RepackLayout : uint8_t {
  Gfx1201Gemv,
  Gfx1151Wmma,
};
bool exl3_wave32_repack(const Exl3Matrix &matrix, Exl3RepackLayout layout,
                        std::vector<uint16_t> &repacked, std::string &error);
bool exl3_wave32_unrepack(const Exl3Matrix &matrix, Exl3RepackLayout layout,
                          const std::vector<uint16_t> &repacked,
                          std::vector<uint16_t> &native, std::string &error);
// Same host reference as exl3_dequantize(), but reads a trellis payload stored
// in the selected wave32 layout. Bitwise equality with exl3_dequantize() is a
// hard requirement of the format.
std::vector<float> exl3_wave32_dequantize(const Exl3Matrix &matrix,
                                         Exl3RepackLayout layout);

// Device buffers: x[M,K] fp16, y[M,N] fp32 and scratch[M,K] fp16.
// All launches are asynchronous on stream. WMMA supports gfx1201 and gfx1151.
hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const _Float16 *x, float *y,
                                _Float16 *scratch, int m,
                                hipStream_t stream = nullptr);
// Unsplit test projection for the Gfx1201Gemv repacked trellis layout.
// Production GEMV reads the checkpoint layout.
hipError_t launch_exl3_wave32_repack_probe(Exl3Matrix w, const _Float16 *x,
                                          float *y, int m,
                                          hipStream_t stream = nullptr);
// Explicit K-split count override (re-associates the dot products; only for
// callers whose outputs do not need m=1-equivalent bitwise order).
hipError_t launch_exl3_gemv_f16_sp(Exl3Matrix w, const _Float16 *x, float *y,
                                   _Float16 *scratch, int m, int splits,
                                   hipStream_t stream = nullptr);
// Multi-row unsplit projection that shares each decoded trellis tile across
// rows. DFlash2 draft-only: the output order differs from the split GEMV path.
hipError_t launch_exl3_gemv_f16_rows(Exl3Matrix w, const _Float16 *x, float *y,
                                     int m, hipStream_t stream = nullptr);
hipError_t launch_exl3_gemm_wmma(Exl3Matrix w, const _Float16 *x, float *y,
                                 _Float16 *scratch, int m,
                                 hipStream_t stream = nullptr, bool fp16_only = false);
hipError_t launch_exl3_shared_prefill(Exl3Matrix w, const _Float16 *x, float *y,
                                      _Float16 *scratch, int m, hipStream_t stream);
// Fused LM head + exact argmax (greedy): bit-exact vs
// launch_exl3_gemv_f16 + ban/repeat penalty + argmax with the
// lowest-token-id tie-break, but the full logits are never written.
// out_ids[m] receives the argmax token ids. Returns
// hipErrorNotSupported when the projection would K-split (only reachable via
// the UKA_SPLITS env override) so callers can fall back to the unfused path.
hipError_t launch_exl3_lmhead_argmax(Exl3Matrix w, const _Float16 *x, int m,
                                     const uint8_t *ban_mask, float ban_penalty,
                                     const uint32_t *tok_hist,
                                     float repeat_penalty, int32_t *out_ids,
                                     hipStream_t stream = nullptr);

// Deterministic split-K Flash-Next verification for one or two projections.
// Returns hipErrorNotSupported for shapes handled by the regular GEMV.
hipError_t launch_exl3_verify_dense(Exl3Matrix w, const _Float16 *x, float *y,
                                    int m, hipStream_t s, Exl3Matrix other = {},
                                    float *y1 = nullptr);

// gfx1201, 6-bit MUL1 verify only. Rotated scratch must hold m * 2560
// halves disjoint from the input. Unsupported shapes use the regular head.
hipError_t launch_exl3_verify_argmax(Exl3Matrix w, const _Float16 *x,
                                     _Float16 *rotated, int m,
                                     const uint8_t *ban_mask, float ban_penalty,
                                     const uint32_t *tok_hist,
                                     float repeat_penalty, int32_t *out_ids,
                                     hipStream_t s);

// Fused pair: two same-geometry EXL3 projections over the same input in a
// single launch set. Outputs are bitwise identical to two gemv_f16 calls.
// Falls back internally to separate launches when the pair has different
// rates, codebooks, input widths, or incompatible K splits.
hipError_t launch_exl3_gemv_f16_pair(Exl3Matrix w0, Exl3Matrix w1,
                                     const _Float16 *x, float *y0, float *y1,
                                     _Float16 *scratch, int m,
                                     hipStream_t stream = nullptr);
// Single-token, active experts in router order. All arrays reside on device.
// Gate/up [ffn,hidden] and down [hidden,ffn] matrices may mix
// codebooks/bitrates when mixed_codebook is true. Dimensions must be divisible
// by 128. Scratch holds count*ffn
// rotated halves. The second launch overwrites y[hidden] with the weighted
// expert sum.
struct Exl3Expert {
  Exl3Matrix gate, up, down;
};
hipError_t launch_exl3_moe_gate_up_swiglu(const Exl3Expert *experts, int count,
                                          int ffn, const _Float16 *x,
                                          _Float16 *scratch,
                                          hipStream_t stream = nullptr, bool low_rates_only = false,
                                          bool mixed_codebook = false);
hipError_t launch_exl3_moe_down_weighted(const Exl3Expert *experts, int count,
                                         int hidden, const _Float16 *scratch,
                                         const float *router, float *y,
                                         hipStream_t stream = nullptr, bool low_rates_only = false,
                                         bool mixed_codebook = false);
// low_rates_only requires every matrix in the launch to use MUL1 2 or 2.5 bpw.
// mixed_codebook selects the separate mixed-format instantiations; leave it
// false for uniform MUL1 models to preserve their original fast path.
// M=1 fixed grids use capacity for scratch strides and read active counts on-device.
struct Exl3M1Route {
  const int32_t* hot_slot;
  const Exl3Expert* experts;
  Exl3Expert* hot;
  float* hot_w;
  int* hot_count;
  Exl3Expert* cold;
  float* cold_w;
  int* cold_count;
  int32_t* routed_ids;
};
hipError_t launch_exl3_m1_route(const int32_t* ids, const float* weights, int capacity,
                               int n_experts, const int32_t* hot_slot, const Exl3Expert* experts,
                               Exl3Expert* hot, float* hot_w, int* hot_count,
                               Exl3Expert* cold, float* cold_w, int* cold_count,
                               int32_t* routed_ids, hipStream_t stream);
hipError_t launch_exl3_m1_experts(const Exl3Expert* experts, const float* weights,
                                 const int* count, int capacity, int hidden, int ffn,
                                 const _Float16* input, _Float16* scratch, _Float16* output,
                                 hipStream_t stream, bool low_rates_only = false,
                                 bool mixed_codebook = false);
// Expert-Union Grouped MoE for batched verify: pairs (token, expert) are
// grouped so all rows in a group share one trellis fetch+decode per tile.
// Each group must have one expert and identical gate/up and down K splits.
// max_rows bounds its largest group on the host. This keeps results bitwise identical
// to the per-token launches above. All arrays are device pointers:
// experts [groups], off [groups+1] pair offsets (pairs sorted by group,
// <=32 rows per group), tok/grp [pairs], splits [groups] K-split count.
// x[pairs-row t] = x + tok*t*cols; scratch is pairs*ffn rotated halves.
// Stage 2 scatters the router-weighted sum into y[t*hidden] via
// tpair[t*k_used+j] = pair index (or -1 when that pick lives elsewhere) and
// trw[t*k_used+j] = its router weight, both in router order.
hipError_t launch_exl3_moe_grouped_gate_up_swiglu(
    const Exl3Expert *experts, const int32_t *off, const int32_t *tok,
    const int32_t *grp, const int32_t *splits, int groups, int pairs,
    int splits_max, int ffn, const _Float16 *x, _Float16 *scratch,
    hipStream_t stream = nullptr, int max_rows = 32, bool low_rates_only = false,
    const int32_t *device_group_count = nullptr, const int32_t *device_pair_count = nullptr,
    int rate_x2 = 0, bool mixed_codebook = false);
// Pass exactly one output pointer. Both paths accumulate the same
// ordered FP32 sum. The rounded path converts only the final value.
hipError_t launch_exl3_moe_grouped_down_weighted(
    const Exl3Expert *experts, const int32_t *off, const int32_t *grp,
    const int32_t *splits, int groups, int pairs, int splits_max, int hidden,
    const _Float16 *scratch, const int32_t *tpair, const float *trw, int T,
    int k_used, float *y, hipStream_t stream = nullptr, bool low_rates_only = false,
    const int32_t *device_group_count = nullptr, int rate_x2 = 0,
    bool mixed_codebook = false, _Float16 *rounded = nullptr);

// Device-side low-batch tree MoE routing metadata build. The kernel reproduces
// the host bucketer's integer metadata exactly: bucket order is first-seen in
// (token, router-slot) order, each bucket is traversed in reverse insertion
// order, and groups contain at most 32 rows. counts is written both to
// counts_device (for primary-device consumers) and counts_pinned (for the
// helper through zero-copy pinned memory).
static constexpr int kExl3TreeMoeMaxK = 16;
enum Exl3TreeMoeCountIndex {
  kExl3TreeMoeHotGroups = 0,
  kExl3TreeMoeHotPairs = 1,
  kExl3TreeMoeColdGroups = 2,
  kExl3TreeMoeColdPairs = 3,
  kExl3TreeMoeCountInts = 8,
};
struct Exl3TreeMoeSplits {
  int32_t split_class[kExl3TreeMoeMaxK];
  int32_t gu[kExl3TreeMoeMaxK];
  int32_t down[kExl3TreeMoeMaxK];
};
hipError_t launch_exl3_tree_moe_group_build(
    const int32_t *rids, int T, int k_used, int n_exp,
    const int32_t *hot_slot, const Exl3Expert *experts,
    Exl3TreeMoeSplits splits, int max_pairs,
    Exl3Expert *hot_e, int32_t *hot_off, int32_t *hot_tok,
    int32_t *hot_grp, int32_t *hot_sgu, int32_t *hot_sdn, int32_t *hot_tpair,
    Exl3Expert *cold_e, int32_t *cold_off, int32_t *cold_tok,
    int32_t *cold_grp, int32_t *cold_sgu, int32_t *cold_sdn, int32_t *cold_tpair,
    int32_t *flags, int32_t *counts_device, int32_t *counts_pinned,
    int32_t *scratch, int scratch_ints, hipStream_t stream);
hipError_t launch_exl3_tree_moe_group_build_fused(
    const int32_t *rids, int T, int k_used, int n_exp,
    const int32_t *hot_slot, const Exl3Expert *experts,
    Exl3TreeMoeSplits splits, int max_pairs,
    Exl3Expert *hot_e, int32_t *hot_off, int32_t *hot_tok,
    int32_t *hot_grp, int32_t *hot_sgu, int32_t *hot_sdn, int32_t *hot_tpair,
    Exl3Expert *cold_e, int32_t *cold_off, int32_t *cold_tok,
    int32_t *cold_grp, int32_t *cold_sgu, int32_t *cold_sdn, int32_t *cold_tpair,
    int32_t *flags, int32_t *counts_device, int32_t *counts_pinned,
    hipStream_t stream);
// Prefill MoE gather/scatter (slot convention: cold pairs [0,pc) then hot
// pairs [pc,P); both buffers indexed by slot). gather copies x rows
// x[pair_src[p]] into cold_x (pinned, 8060S-visible) or hot_x (VRAM);
// scatter computes out[t] = sum pair_w[p]*out_row[p] over tok_off/tok_list in
// append order — bitwise identical to the host loop.
void launch_exl3_moe_gather(const _Float16 *x, const int32_t *pair_src,
                            _Float16 *cold_x, _Float16 *hot_x,
                            const int32_t *hdr, int p0,
                            int pairs, int width, hipStream_t stream,
                            bool hot_only = false);
// Copy one cold chunk into its original slot range in primary VRAM.
void launch_exl3_moe_stage_cold_rows(const float *cold_out, const int32_t *hdr,
                                    int width, int chunk, float *slots, hipStream_t stream);
void launch_exl3_moe_scatter(const float *cold_out, const float *hot_out,
                             const int32_t *hdr, const int32_t *tok_off,
                             const int32_t *tok_list, const float *pair_w,
                             int T, int width, float *out, hipStream_t stream,
                             bool cold_partial = false,
                             bool ordered_combine = false);
struct Exl3MoeMeta;
void launch_exl3_moe_cold_reduce(const float *cold_out, const int32_t *meta,
                                 Exl3MoeMeta lay, int T, int width,
                                 float *out, hipStream_t stream);
void launch_exl3_moe_cold_gather(const _Float16 *x, const int32_t *src,
                                 _Float16 *out, const int32_t *hdr, int mode,
                                 int capacity, int width, hipStream_t stream);
// Grouped prefill projection for routed hot or cold experts. The prep,
// projection and epilogue use the slot range for the requested mode.
// which: 0=gate, 1=up, 2=down. Task lists:
//   ata {g,row0,m<=64} FP8 WMMA tiles on gfx1201
//   bta {g,row0,m<=64} FP16 WMMA tiles
//   cpa {p}           per pair of m<8 slices (fused_reduce scatter map)
//   cta {g,row0,16}   per 16-row tile of fp16 tiled_gemm slices (gfx1151
//                     cold path: launch() picks tiled for m==16/64)
//   fta {g,p0,m,c0}   per m<8 slice (gmoe_fused_rows; c0 = cpa ordinal base)
// grp[p] maps hot pair slot p to a compact expert index into experts[];
// path[p] is 0/1/2 as above (>=2 = untouched by grouped prep/epilogue). x is
// the stage input (perm_x or hh), xr the per-pair rotated-input scratch
// (stride w.cols halves per slot), y the slot-indexed fp32 output
// (w.rows per slot).
// MoE meta block layout — static section offsets shared by the host-written
// and device-built forms. dev0 keeps the whole block in VRAM; the 8060S reads
// its cold sections (grp/path/cbta/ccpa/cta/cfta/hdr + compact expert table)
// through a pinned copy written at the same offsets.
struct Exl3MoeMeta {
  int mp, mt, capa, capb;
  __host__ __device__ int o_src()  const { return 0; }
  __host__ __device__ int o_w()    const { return mp; }
  __host__ __device__ int o_list() const { return 2 * mp; }
  __host__ __device__ int o_off()  const { return 3 * mp; }
  __host__ __device__ int o_grp()  const { return 3 * mp + mt + 1; }
  __host__ __device__ int o_path() const { return 4 * mp + mt + 1; }
  __host__ __device__ int o_ata()  const { return 5 * mp + mt + 1; }
  __host__ __device__ int o_bta()  const { return o_ata() + 3 * capa; }
  __host__ __device__ int o_cpa()  const { return o_bta() + 3 * capb; }
  __host__ __device__ int o_fta()  const { return o_cpa() + mp; }
  __host__ __device__ int o_cbta() const { return o_fta() + 4 * capb; }
  __host__ __device__ int o_ccpa() const { return o_cbta() + 3 * capb; }
  __host__ __device__ int o_cta()  const { return o_ccpa() + mp; }
  __host__ __device__ int o_cfta() const { return o_cta() + 3 * capa; }
  __host__ __device__ int o_hdr()  const { return o_cfta() + 4 * capb; }
  __host__ __device__ int total()  const { return o_hdr() + 32; }
};
// hdr ints: pair/task counts and the cold two-chunk split boundary that
// self-pruning kernels read at run time (host never learns them).
enum {
  kMoePc = 0, kMoePh, kMoeNa, kMoeNb, kMoeNc, kMoeNf,
  kMoeNbc, kMoeNcc, kMoeNct, kMoeNfc, kMoeSp, kMoeP, kMoeNg,
};
// Stage mode: -1 hot stage, 0 cold chunk A (pairs [0, sp or pc)),
// 1 cold chunk B (pairs [sp, pc) — empty when sp==0).
hipError_t launch_exl3_pf_moe_stage(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *hdr, int mode,
    const int32_t *ata, const int32_t *bta, const int32_t *cpa,
    const int32_t *cta, const int32_t *fta,
    int npairs, int n_exp, int which, int rows, int cols,
    const _Float16 *x, _Float16 *xr, float *y, hipStream_t stream,
    int part_id = 0, unsigned gcap = 128,
    const int32_t *token_src = nullptr, int rate_x2 = 0);
// Fused gate+up variant: runs both projections (which 0 -> y_g, 1 -> y_u) in
// one stage — one rotated-input prep pass over x into xr_g/xr_u (xr_u rows
// are skipped when an expert's gate.suh == up.suh since the fused gemm
// kernels then reuse the gate fragment), and the per-task gemm kernels carry
// dual accumulators so one decoded-tile pass produces both outputs. Per-row
// accumulation order is identical to two launch_exl3_pf_moe_stage calls, so
// results are bitwise identical. Hot path only: cta must be null.
hipError_t launch_exl3_pf_moe_stage_gu(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *hdr, int mode,
    const int32_t *ata, const int32_t *bta, const int32_t *cpa,
    const int32_t *fta,
    int npairs, int n_exp, int rows, int cols,
    const _Float16 *x, _Float16 *xr_g, _Float16 *xr_u,
    float *y_g, float *y_u, hipStream_t stream,
    int part_id = 0, unsigned gcap = 128);

// R9700, 2560 hidden channels, 640 expert channels. Requires GPU routes
// with FP8 tasks only. pairs bounds the slot count, including cold rows.
// xr and xr_up each hold pairs * 2560 half values.
// uniform_rate_x2 may be 4 or 5 only if all gate, up and down matrices
// share that rate. Zero retains the per-matrix dispatch.
hipError_t launch_exl3_pf_moe_fp8_hot(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *hdr, const int32_t *ata, int pairs, const _Float16 *x,
    _Float16 *xr, _Float16 *xr_up, float *gate, float *up, float *y,
    hipStream_t stream, int uniform_rate_x2 = 0);

// Range-limited element ops for cold chunks: element i belongs to pair
// i/ffn and is processed only when the pair falls in the chunk's slot
// range (same filter as the grouped kernels).
void launch_exl3_moe_swiglu_rng(float *g, const float *u,
                                const int32_t *hdr, int mode, int ffn,
                                int npairs, hipStream_t stream);
void launch_exl3_moe_f32_to_fp16_rng(const float *src, _Float16 *dst,
                                     const int32_t *hdr, int mode, int ffn,
                                     int npairs, hipStream_t stream);
// Device-side routing-table build: buckets the router top-k rows by expert
// (cold slices [0,pc), hot [pc,P), intra-bucket order = host's (token,j)
// scan, per-token list = expert-ascending), emits the slice task lists and
// the counts/split hdr. meta_p/exp_p are the dev0-visible pinned
// destinations the 8060S reads through to_d1. scratch layout (ints):
//   ecnt[n_exp] | vc[mt] | srec[16*n_exp] | slot[mp]
hipError_t launch_exl3_moe_meta_build(
    const int32_t *rids, const float *rw, int fT, int k_used, int n_exp,
    const int32_t *hot_slot, const Exl3Expert *exp_src,
    int32_t *meta_d, int32_t *meta_p,
    Exl3Expert *exp_d, Exl3Expert *exp_p,
    int32_t *scratch, Exl3MoeMeta lay, hipStream_t stream,
    bool mixed_wmma = false);
// Pre-grows the lazily sized shared MoE/partial scratch on the current device.
// Must be called before HIP graph capture so no allocation can ever move a
// pointer baked into captured kernel arguments.
void exl3_moe_reserve(size_t floats);
// Also initializes the persistent grouped MoE counters on this device.
hipError_t exl3_moe_reserve2(size_t floats);
} // namespace uka
