#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

namespace uka {

// Minimal EXL3 (Trellis) weight descriptor for Qwen3.8-Flash-Next-exl3.
// Matches safetensors layout: `<prefix>.{trellis,suh,svh,mul1}` (or `mcg`)
// and GPTQModel's RDNA4 `exl3_gemm_hip` interface.
enum class Exl3Codebook : uint8_t {
  ThreeInst = 2,
  MCG = 0,  // 32-bit MCG codebook
  MUL1 = 1, // 32-bit MUL1 codebook (used by Qwen3.8-Flash-Next-exl3)
};

struct Exl3Matrix {
  const void *trellis = nullptr; // packed trellis tiles (uint16_t stream)
  const void *suh = nullptr;     // input Hadamard sign vector [K] (fp16)
  const void *svh = nullptr;     // output Hadamard sign vector [N] (fp16)
  int32_t rows = 0;              // output dim N
  int32_t cols = 0;              // input dim K
  uint8_t bits = 0;              // integer part of bits per weight
  bool half_k = false;           // true for half-bit rates (e.g. 1.5 bpw)
  Exl3Codebook cb = Exl3Codebook::MUL1;
  size_t trellis_bytes = 0;

  __host__ __device__ int bits_x2() const { return 2 * bits + int(half_k); }

  bool valid() const {
    return trellis != nullptr && suh != nullptr && svh != nullptr;
  }
};

// Views returned by matrix() live as long as this checkpoint.
class Exl3Checkpoint {
  struct Impl;
  std::shared_ptr<Impl> impl;

public:
  bool open(const std::string &directory, std::string &error);
  bool dense(const std::string &name, const std::vector<size_t>& shape,
             const void*& data, bool& bf16, std::string& error);
  bool matrix(const std::string &prefix, Exl3Matrix &result,
              std::string &error);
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

// Device buffers: x[M,K] fp16, y[M,N] fp32 and scratch[M,K] fp16.
// All launches are asynchronous on stream. WMMA supports gfx1201 and gfx1151.
hipError_t launch_exl3_gemv_f16(Exl3Matrix w, const _Float16 *x, float *y,
                                _Float16 *scratch, int m,
                                hipStream_t stream = nullptr);
hipError_t launch_exl3_gemm_wmma(Exl3Matrix w, const _Float16 *x, float *y,
                                 _Float16 *scratch, int m,
                                 hipStream_t stream = nullptr);
// Fused pair: two same-geometry EXL3 projections over the same input in a
// single launch set. Outputs are bitwise identical to two gemv_f16 calls.
// Falls back internally to separate launches when the pair cannot share a
// K-split grid (mismatched splits or unsplittable shapes).
hipError_t launch_exl3_gemv_f16_pair(Exl3Matrix w0, Exl3Matrix w1,
                                     const _Float16 *x, float *y0, float *y1,
                                     _Float16 *scratch, int m,
                                     hipStream_t stream = nullptr);
// Single-token, active experts in router order. All arrays reside on device.
// Matrices must use 2.0 or 2.5 bpw MUL1, gate/up [ffn,hidden], down
// [hidden,ffn], with dimensions divisible by 128. Scratch holds count*ffn
// rotated halves. The second launch overwrites y[hidden] with the weighted
// expert sum.
struct Exl3Expert {
  Exl3Matrix gate, up, down;
};
hipError_t launch_exl3_moe_gate_up_swiglu(const Exl3Expert *experts, int count,
                                          int ffn, const _Float16 *x,
                                          _Float16 *scratch,
                                          hipStream_t stream = nullptr);
hipError_t launch_exl3_moe_down_weighted(const Exl3Expert *experts, int count,
                                         int hidden, const _Float16 *scratch,
                                         const float *router, float *y,
                                         hipStream_t stream = nullptr);
// Expert-Union Grouped MoE for batched verify: pairs (token, expert) are
// grouped so all rows in a group share one trellis fetch+decode per tile.
// Groups must be bucketed by (expert, token's expert count) so every row in a
// group has identical K-split params — this keeps results bitwise identical
// to the per-token launches above. All arrays are device pointers:
// experts [groups], off [groups+1] pair offsets (pairs sorted by group,
// <=8 rows per group), tok/grp [pairs], splits [groups] K-split count.
// x[pairs-row t] = x + tok*t*cols; scratch is pairs*ffn rotated halves.
// Stage 2 scatters the router-weighted sum into y[t*hidden] via
// tpair[t*k_used+j] = pair index (or -1 when that pick lives elsewhere) and
// trw[t*k_used+j] = its router weight, both in router order.
hipError_t launch_exl3_moe_grouped_gate_up_swiglu(
    const Exl3Expert *experts, const int32_t *off, const int32_t *tok,
    const int32_t *grp, const int32_t *splits, int groups, int pairs,
    int splits_max, int ffn, const _Float16 *x, _Float16 *scratch,
    hipStream_t stream = nullptr);
hipError_t launch_exl3_moe_grouped_down_weighted(
    const Exl3Expert *experts, const int32_t *off, const int32_t *grp,
    const int32_t *splits, int groups, int pairs, int splits_max, int hidden,
    const _Float16 *scratch, const int32_t *tpair, const float *trw, int T,
    int k_used, float *y, hipStream_t stream = nullptr);
// Prefill MoE gather/scatter (slot convention: cold pairs [0,pc) then hot
// pairs [pc,P); both buffers indexed by slot). gather copies x rows
// x[pair_src[p]] into cold_x (pinned, 8060S-visible) or hot_x (VRAM);
// scatter computes out[t] = sum pair_w[p]*out_row[p] over tok_off/tok_list in
// append order — bitwise identical to the host loop.
void launch_exl3_moe_gather(const _Float16 *x, const int32_t *pair_src,
                            _Float16 *cold_x, _Float16 *hot_x, int pc, int p0,
                            int pairs, int width, hipStream_t stream);
void launch_exl3_moe_scatter(const float *cold_out, const float *hot_out,
                             int pc, const int32_t *tok_off,
                             const int32_t *tok_list, const float *pair_w,
                             int T, int width, float *out, hipStream_t stream);
// Batched per-stage dispatch over every routed hot expert for prefill: emits
// prep -> (fp8 tiled | gemm | fused) GEMM -> epilogue launches covering all
// pair slots [pair0, pair0+ph) in one call per projection. Each pair follows
// the kernel path per-slice dispatch would use for its slice m, so results
// are bitwise identical. which: 0=gate,1=up,2=down. Task lists:
//   ata {g,row0,m<=16} per 16-row tile of m>=16 slices (fp8 tiled, gfx1201)
//   bta {g,row0,m}    per 8..15-row slice (gemm)
//   cpa {p}           per pair of m<8 slices (fused_reduce scatter map)
//   cta {g,row0,16}   per 16-row tile of fp16 tiled_gemm slices (gfx1151
//                     cold path: launch() picks tiled for m==16/64)
//   fta {g,p0,m,c0}   per m<8 slice (gmoe_fused_rows; c0 = cpa ordinal base)
// grp[p] maps hot pair slot p to a compact expert index into experts[];
// path[p] is 0/1/2 as above (>=2 = untouched by grouped prep/epilogue). x is
// the stage input (perm_x or hh), xr the per-pair rotated-input scratch
// (stride w.cols halves per slot), y the slot-indexed fp32 output
// (w.rows per slot).
hipError_t launch_exl3_pf_moe_stage(
    const Exl3Expert *experts, const int32_t *grp, const int32_t *path,
    const int32_t *ata, int nA, const int32_t *bta, int nB, const int32_t *cpa,
    int nC, const int32_t *cta, int nCt, const int32_t *fta, int nF, int npairs,
    int c0_base, int which, int pair0, int ph, int rows, int cols,
    const _Float16 *x, _Float16 *xr, float *y, hipStream_t stream,
    int part_id = 0);
// Pre-grows the lazily sized shared MoE/partial scratch on the current device.
// Must be called before HIP graph capture so no allocation can ever move a
// pointer baked into captured kernel arguments.
void exl3_moe_reserve(size_t floats);
} // namespace uka
