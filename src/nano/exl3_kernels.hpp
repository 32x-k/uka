#pragma once
// GPU kernels for the EXL3-INT8 and Int8W32 formats defined in exl3_int8.hpp.
//
// The layout the kernels consume is the one exl3_checkpoint.hpp reads off
// disk: rate*8 int16 of tail-biting trellis per 16x16 tile, MSB-first bit
// stream through the tile's 32-bit words, and the mul1 codebook
//
//   code = hfma(half_bits(0x6400 + byte_sum(state * 0x00DCD12D)),
//               half(0x1eee), half(0xc931))
//
// where 0x6400 + byte_sum is itself the FP16 encoding of 1024 + byte_sum.
//
// Both Hadamards move to the activations: one pass over the input before the
// matvec (suh folded in) and one over the output (svh folded in), exactly as
// Exl3::gemv in exl3_int8.hpp does.
#include "exl3_checkpoint.hpp"
#include "kernels.hpp"
#include <hip/hip_fp16.h>

namespace nano {

// Stream position of tile element (row, col): the tile is two 16x8 column
// halves stored row-major.
__device__ __forceinline__ int exl3_pos_dev(int row, int col) {
  return 8 * row + (col & 7) + 128 * (col >> 3);
}
// Sum of the four bytes of state * mul1, one v_dot4 on gfx12. The bytes are
// unsigned: the codebook covers 1024 + 0 .. 1024 + 1020 symmetrically, which
// is the quantizer's __dp4a against 0x01010101 only if it reads them so.
__device__ __forceinline__ uint32_t exl3_byte_sum(uint32_t x) {
  return __builtin_amdgcn_sudot4(false, int(x), false, 0x01010101, 0, false);
}
// FP16 encoding of 1024 + byte_sum, which is 0x6400 + byte_sum.
__device__ __forceinline__ __half exl3_state_half(uint32_t state) {
  return __ushort_as_half(uint16_t(0x6400u + exl3_byte_sum(state * exl3_mul1)));
}
// The 16 bits that end at bit `end` of the ring: word `a` holds the low half
// of the 64-bit window and word `b` the high half, so one funnel shift lands
// the code even when it wraps past the end of the ring.
__device__ __forceinline__ uint32_t exl3_window_dev(uint32_t a, uint32_t b,
                                                    int shift) {
  return uint32_t((((uint64_t(a) << 32) | uint64_t(b)) << shift) >> 48);
}
// One 128-wide Walsh-Hadamard over float4 per lane: the two in-register
// stages first and then the 32 lanes, in the same order as exl3_hadamard().
__device__ __forceinline__ float4 exl3_rotate128(float4 v, int lane) {
#pragma unroll
  for (int bit = 1; bit <= 2; bit *= 2) {
    float4 old = v;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = old[i ^ bit] + ((i & bit) ? -old[i] : old[i]);
  }
#pragma unroll
  for (int bit = 1; bit < 32; bit *= 2)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = __shfl_xor(v[i], bit, 32) + ((lane & bit) ? -v[i] : v[i]);
  return v;
}

// x [M][cols] -> xh [M][cols], each 128-wide block Hadamard-ed and scaled by
// suh * 1/sqrt(128). blockIdx.y selects the row of x.
__global__ void exl3_input(const float *__restrict__ x,
                           const __half *__restrict__ suh,
                           float *__restrict__ xh, int cols) {
  int lane = threadIdx.x;
  int col = blockIdx.x * 128 + lane * 4;
  size_t base = size_t(blockIdx.y) * cols + col;
  float4 v = *reinterpret_cast<const float4 *>(x + base);
  // W = svh * H * T * H * suh: the input scale comes before the first
  // Hadamard and the output scale after the second.
  for (int i = 0; i < 4; ++i)
    v[i] *= float(suh[col + i]) * exl3_hscale;
  v = exl3_rotate128(v, lane);
  *reinterpret_cast<float4 *>(xh + base) = v;
}

// out[split][M][rows]: the raw trellis dot product before the output
// Hadamard. A lane owns one row and walks the 16 tiles of the k dimension,
// so every row of a tile row is decoded exactly once per pass; the 16 code
// windows of a row are loop invariant and stay in registers.
//
// The body is shared by the single-matrix and the batched kernel so the
// arithmetic of a matrix does not depend on which launch shape drives it.
template <int M, int RATE>
__device__ __forceinline__ void exl3_matvec_body(
    const uint32_t *__restrict__ tiles, int rows, int cols,
    const float *__restrict__ xh, float *__restrict__ out, int per, int row,
    int split) {
  constexpr int words = RATE * 4, ring = words * 32;
  const int tiles_n = rows / 16;
  int rowc = row < rows - 1 ? row : rows - 1;
  int ktiles = cols / 16;
  int kt0 = split * per, kt1 = min(ktiles, kt0 + per);
  // The 16 windows are loop invariant; one packed word per window is enough
  // to rebuild the index, the shift and the wrap-around neighbour.
  int win[16];
#pragma unroll
  for (int c = 0; c < 16; c++) {
    int end = ((exl3_pos_dev(rowc & 15, c) + 1) * RATE) >> 1;
    int b = end - 16;
    if (b < 0)
      b += ring;
    win[c] = b;
  }
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++)
    acc[m] = 0;
  const uint32_t *t =
      tiles + size_t(kt0) * tiles_n * words + size_t(rowc >> 4) * words;
  for (int kt = kt0; kt < kt1; kt++, t += size_t(tiles_n) * words) {
    const float *x = xh + size_t(kt) * 16;
    // Decode the 16 code words first, then walk the rows with one uniform
    // base pointer: keeping M uniform row pointers live costs more SGPRs than
    // the wave has once M reaches 8.
    float code[16];
#pragma unroll
    for (int c = 0; c < 16; c += 2) {
      int b0 = win[c], b1 = win[c + 1];
      int i0 = b0 >> 5, i1 = b1 >> 5;
      __half2 state = __halves2half2(
          exl3_state_half(exl3_window_dev(
              t[i0], t[i0 + 1 == words ? 0 : i0 + 1], b0 & 31)),
          exl3_state_half(exl3_window_dev(
              t[i1], t[i1 + 1 == words ? 0 : i1 + 1], b1 & 31)));
      float2 v = __half22float2(__hfma2(
          state, __halves2half2(__ushort_as_half(0x1eee),
                               __ushort_as_half(0x1eee)),
          __halves2half2(__ushort_as_half(0xc931),
                         __ushort_as_half(0xc931))));
      code[c] = v.x;
      code[c + 1] = v.y;
    }
    const float *p = x;
#pragma unroll
    for (int m = 0; m < M; m++, p += cols) {
      float s = acc[m];
#pragma unroll
      for (int c = 0; c < 16; c++)
        s = fmaf(code[c], p[c], s);
      acc[m] = s;
    }
  }
  if (row < rows) {
    float *dst = out + size_t(split) * M * rows + row;
#pragma unroll
    for (int m = 0; m < M; m++)
      dst[size_t(m) * rows] = acc[m];
  }
}

template <int M, int RATE>
__global__ void exl3_matvec(const uint32_t *__restrict__ tiles, int rows,
                            int cols, const float *__restrict__ xh,
                            float *__restrict__ out, int splits) {
  int lane = threadIdx.x & 31;
  int row = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32 + lane;
  int per = (cols / 16 + splits - 1) / splits;
  exl3_matvec_body<M, RATE>(tiles, rows, cols, xh, out, per, row, blockIdx.y);
}

// Sum the splits, Hadamard each 128-wide block and scale by svh * 1/sqrt(128).
__global__ void exl3_output(const float *__restrict__ raw,
                            const __half *__restrict__ svh,
                            float *__restrict__ y, int rows, int splits) {
  int lane = threadIdx.x;
  int m = blockIdx.y, row = blockIdx.x * 128 + lane * 4;
  float4 v{};
  for (int s = 0; s < splits; s++)
    for (int i = 0; i < 4; ++i)
      v[i] += raw[(size_t(s) * gridDim.y + m) * rows + row + i];
  v = exl3_rotate128(v, lane);
  for (int i = 0; i < 4; ++i)
    v[i] = (v[i] * float(svh[row + i])) * exl3_hscale;
  *reinterpret_cast<float4 *>(y + size_t(m) * rows + row) = v;
}

// ---------------------------------------------------------------------------
// Batched GEMV: one launch per pass over a list of independent matrices.
//
// A decode step reads a few tens of megabytes per layer through one GEMV per
// projection, and a 4096x768 expert GEMV only produces 128 workgroups at one
// row per lane. Those launches are both too small to fill the R9700 and too
// many to dispatch (the expert path alone is 60 launches per MoE layer). One
// batch descriptor per matrix keeps every job's tile pointers, split count and
// workspace offsets, so each matrix is reduced exactly as before and the
// result is bit identical; only the launch count and the number of resident
// waves change. grid.z is the job, grid.y the split (or the row of x).
// ---------------------------------------------------------------------------
struct Exl3Job {
  const uint32_t *trellis;
  const __half *suh, *svh;
  const float *x;   // [M][cols]
  float *xh;        // [M][cols]
  float *raw;       // [splits][M][rows]
  float *y;         // [M][rows]
  int rows, cols, nblocks, splits, per;
};

// x [M][cols] -> xh [M][cols] for every job of the batch.
template <int M>
__global__ void exl3_input_batch(const Exl3Job *__restrict__ jobs) {
  const Exl3Job &j = jobs[blockIdx.z];
  int nb = j.cols / 128;
  if (int(blockIdx.x) >= nb)
    return;
  int lane = threadIdx.x;
  int col = blockIdx.x * 128 + lane * 4;
  size_t base = size_t(blockIdx.y) * j.cols + col;
  float4 v = *reinterpret_cast<const float4 *>(j.x + base);
  for (int i = 0; i < 4; ++i)
    v[i] *= float(j.suh[col + i]) * exl3_hscale;
  v = exl3_rotate128(v, lane);
  *reinterpret_cast<float4 *>(j.xh + base) = v;
}

template <int M, int RATE>
__global__ void exl3_matvec_batch(const Exl3Job *__restrict__ jobs) {
  const Exl3Job &j = jobs[blockIdx.z];
  if (int(blockIdx.x) >= j.nblocks || int(blockIdx.y) >= j.splits)
    return;
  int lane = threadIdx.x & 31;
  int row = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32 + lane;
  exl3_matvec_body<M, RATE>(j.trellis, j.rows, j.cols, j.xh, j.raw, j.per, row,
                            blockIdx.y);
}

// Sum the splits, Hadamard and scale, for every job of the batch.
template <int M>
__global__ void exl3_output_batch(const Exl3Job *__restrict__ jobs) {
  const Exl3Job &j = jobs[blockIdx.z];
  if (int(blockIdx.x) >= j.rows / 128)
    return;
  int lane = threadIdx.x;
  int m = blockIdx.y, row = blockIdx.x * 128 + lane * 4;
  float4 v{};
  for (int s = 0; s < j.splits; s++)
    for (int i = 0; i < 4; ++i)
      v[i] += j.raw[(size_t(s) * M + m) * j.rows + row + i];
  v = exl3_rotate128(v, lane);
  for (int i = 0; i < 4; ++i)
    v[i] = (v[i] * float(j.svh[row + i])) * exl3_hscale;
  *reinterpret_cast<float4 *>(j.y + size_t(m) * j.rows + row) = v;
}

// Dense BF16 batch, same shape rule as exl3_dense above.
struct DenseJob {
  const BF *w;
  const float *x;
  float *y;
  int rows, cols;
};

template <int M>
__device__ __forceinline__ void exl3_dense_body(const BF *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ y, int rows,
                                                int cols, int row, int lane) {
  if (row >= rows)
    return;
  const BF *wr = w + size_t(row) * cols;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++)
    acc[m] = 0;
  for (int col = lane * 8; col < cols; col += 256) {
    uint4 raw = *reinterpret_cast<const uint4 *>(wr + col);
    const BF *b = reinterpret_cast<const BF *>(&raw);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float wv = expand(b[i]);
#pragma unroll
      for (int m = 0; m < M; m++)
        acc[m] = fmaf(wv, x[size_t(m) * cols + col + i], acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = sum32(acc[m]);
    if (!lane)
      y[size_t(m) * rows + row] = v;
  }
}

template <int M>
__global__ void exl3_dense_batch(const DenseJob *__restrict__ jobs) {
  const DenseJob &j = jobs[blockIdx.z];
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  exl3_dense_body<M>(j.w, j.x, j.y, j.rows, j.cols, row, lane);
}

// Int8W32: symmetric int8 with one FP16 scale per 32 weights.
// out[id][col] = q[row][col] * scales[row][col / 32] for row = ids[id].
// An id outside the table (an argmax that found no finite logit reports -1)
// reads row 0 instead of past the end of the tensor: the row is a discarded
// draft candidate and the host rejects it on the comparison, but the read has
// to stay inside the allocation.
__global__ void int8w32_rows(const int8_t *__restrict__ q,
                             const __half *__restrict__ scales,
                             const int32_t *__restrict__ ids, int n_ids,
                             int cols, float *__restrict__ out,
                             int rows) {
  int id = blockIdx.x, lane = threadIdx.x;
  if (id >= n_ids)
    return;
  int row = ids[id];
  if (unsigned(row) >= unsigned(rows))
    row = 0;
  for (int col = lane * 4; col < cols; col += blockDim.x * 4) {
    float4 v;
    for (int i = 0; i < 4; ++i)
      v[i] = float(q[size_t(row) * cols + col + i]) *
             float(scales[size_t(row) * (cols / 32) + (col + i) / 32]);
    *reinterpret_cast<float4 *>(out + size_t(id) * cols + col) = v;
  }
}

// y[M][rows] = x[M][cols] * dequant(q)^T, one warp per row.
template <int M>
__global__ void int8w32_gemv(const int8_t *__restrict__ q,
                             const __half *__restrict__ scales,
                             const float *__restrict__ x, float *__restrict__ y,
                             int rows, int cols) {
  int lane = threadIdx.x & 31, row = blockIdx.x;
  const int8_t *qr = q + size_t(row) * cols;
  const __half *sr = scales + size_t(row) * (cols / 32);
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++)
    acc[m] = 0;
  // 16 contiguous weights per lane: a 16-byte load, 16-byte aligned because
  // rows start on a 32-byte boundary and one scale covers all of them.
  for (int col = lane * 16; col < cols; col += 512) {
    int4 w = *reinterpret_cast<const int4 *>(qr + col);
    float s = float(sr[col / 32]);
    const int8_t *b = reinterpret_cast<const int8_t *>(&w);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float wv = float(b[i]) * s;
#pragma unroll
      for (int m = 0; m < M; m++)
        acc[m] = fmaf(wv, x[size_t(m) * cols + col + i], acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float v = sum32(acc[m]);
    if (!lane)
      y[size_t(m) * rows + row] = v;
  }
}

// Dense BF16 matrix: y[M][rows] = x[M][cols] * W^T with W row-major
// [rows][cols]. One warp per row and one 16-byte weight load per lane, so a
// 768-wide latent projection is three iterations and the 512-wide router one.
template <int M>
__global__ void exl3_dense(const BF *__restrict__ w,
                           const float *__restrict__ x, float *__restrict__ y,
                           int rows, int cols) {
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  exl3_dense_body<M>(w, x, y, rows, cols, row, lane);
}

template <class T> struct DeviceBuffer {
  T *p = nullptr;
  size_t n = 0;
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer &) = delete;
  ~DeviceBuffer() {
    if (p)
      (void)hipFree(p);
  }
  void resize(size_t count) {
    if (count <= n)
      return;
    if (p)
      HIP(hipFree(p));
    HIP(hipMalloc(&p, count * sizeof(T)));
    n = count;
  }
  void upload(const T *src, size_t count) {
    resize(count);
    HIP(hipMemcpy(p, src, count * sizeof(T), hipMemcpyHostToDevice));
  }
  void download(T *dst, size_t count) const {
    HIP(hipMemcpy(dst, p, count * sizeof(T), hipMemcpyDeviceToHost));
  }
};

// One EXL3 matrix resident on the device, with the activation buffer and the
// per-split partial sums the two Hadamard passes need.
struct Exl3Gpu {
  int rows = 0, cols = 0, rate = 0, m = 0, splits = 1;
  DeviceBuffer<uint32_t> trellis;
  DeviceBuffer<__half> suh, svh;
  DeviceBuffer<float> xh, raw, y, dx;

  void load(const Exl3Module &w) {
    require(w.rows % 128 == 0 && w.cols % 128 == 0 &&
            w.trellis.size() % 2 == 0);
    rows = w.rows;
    cols = w.cols;
    rate = w.rate;
    // The host tile is int16; copy through uint32 so the device reads the
    // ring as whole words without relying on the host alignment.
    std::vector<uint32_t> words(w.trellis.size() / 2);
    std::memcpy(words.data(), w.trellis.data(), w.trellis.size() * 2);
    trellis.upload(words.data(), words.size());
    suh.upload(reinterpret_cast<const __half *>(w.suh.data()), w.suh.size());
    svh.upload(reinterpret_cast<const __half *>(w.svh.data()), w.svh.size());
  }
  // Enough workgroups to give every CU a few waves: the wide 6.0 bpw
  // matrices only produce 24 warps at one row per lane.
  // One warp per 32 rows, so a pass has rows/32 warps; the k dimension is
  // split to put about 512 warps in flight, which measured best for both
  // expert shapes (4 for 4096 rows, 16 for 768).
  int default_splits(int m_rows) const {
    (void)m_rows;
    return std::clamp(16384 / rows, 1, 16);
  }
  void prepare(int m_rows, int split = 0) {
    m = m_rows;
    splits = split ? split : default_splits(m);
    xh.resize(size_t(m) * cols);
    raw.resize(size_t(splits) * m * rows);
    y.resize(size_t(m) * rows);
  }
  // x is [m][cols] on the host; out receives [m][rows].
  void run(const float *x, float *out, int m_rows, int split = 0) {
    prepare(m_rows, split);
    dx.upload(x, size_t(m) * cols);
    run_device(out);
  }
  template <int RATE> void launch_rate(hipStream_t stream) {
    dim3 grid((rows + 127) / 128, splits);
    if (m == 1)
      exl3_matvec<1, RATE><<<grid, 128, 0, stream>>>(trellis.p, rows, cols,
                                                     xh.p, raw.p, splits);
    else if (m == 2)
      exl3_matvec<2, RATE><<<grid, 128, 0, stream>>>(trellis.p, rows, cols,
                                                     xh.p, raw.p, splits);
    else if (m == 4)
      exl3_matvec<4, RATE><<<grid, 128, 0, stream>>>(trellis.p, rows, cols,
                                                     xh.p, raw.p, splits);
    else
      exl3_matvec<8, RATE><<<grid, 128, 0, stream>>>(trellis.p, rows, cols,
                                                     xh.p, raw.p, splits);
  }
  // Launches the three kernels on `stream` without synchronizing.
  void launch(hipStream_t stream = nullptr) {
    exl3_input<<<dim3(cols / 128, m), 32, 0, stream>>>(dx.p, suh.p, xh.p, cols);
    switch (rate) {
    case 6: launch_rate<6>(stream); break;
    case 7: launch_rate<7>(stream); break;
    case 8: launch_rate<8>(stream); break;
    case 12: launch_rate<12>(stream); break;
    default:
      throw std::invalid_argument("unsupported EXL3 rate on the GPU path");
    }
    exl3_output<<<dim3(rows / 128, m), 32, 0, stream>>>(raw.p, svh.p, y.p, rows,
                                                        splits);
  }
  // Same, with x already in the member buffer. Synchronizes before returning.
  void run_device(float *out) {
    launch();
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    y.download(out, size_t(m) * rows);
  }
};

// One Int8W32 matrix on the device.
struct Int8Gpu {
  int rows = 0, cols = 0;
  DeviceBuffer<int8_t> q;
  DeviceBuffer<__half> scales;
  DeviceBuffer<float> y;

  void load(const Int8Module &w) {
    require(w.cols % 32 == 0);
    rows = w.rows;
    cols = w.cols;
    q.upload(w.q.data(), w.q.size());
    scales.upload(reinterpret_cast<const __half *>(w.scales.data()),
                  w.scales.size());
  }
  // Launches on `stream` without synchronizing; x is already on the device.
  void launch(const float *dx, int m_rows, hipStream_t stream = nullptr) {
    require(m_rows >= 1 && m_rows <= 8);
    y.resize(size_t(m_rows) * rows);
    if (m_rows == 1)
      int8w32_gemv<1><<<rows, 32, 0, stream>>>(q.p, scales.p, dx, y.p, rows,
                                               cols);
    else if (m_rows == 2)
      int8w32_gemv<2><<<rows, 32, 0, stream>>>(q.p, scales.p, dx, y.p, rows,
                                               cols);
    else if (m_rows == 4)
      int8w32_gemv<4><<<rows, 32, 0, stream>>>(q.p, scales.p, dx, y.p, rows,
                                               cols);
    else
      int8w32_gemv<8><<<rows, 32, 0, stream>>>(q.p, scales.p, dx, y.p, rows,
                                               cols);
  }
  void gemv(const float *x, float *out, int m_rows) {
    DeviceBuffer<float> dx;
    dx.upload(x, size_t(m_rows) * cols);
    launch(dx.p, m_rows);
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    y.download(out, size_t(m_rows) * rows);
  }
  void lookup(const std::vector<int32_t> &ids, float *out) {
    DeviceBuffer<int32_t> di;
    DeviceBuffer<float> dy;
    di.upload(ids.data(), ids.size());
    dy.resize(ids.size() * cols);
    int8w32_rows<<<int(ids.size()), 64>>>(q.p, scales.p, di.p, int(ids.size()),
                                          cols, dy.p, rows);
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    dy.download(out, ids.size() * cols);
  }
};

} // namespace nano
