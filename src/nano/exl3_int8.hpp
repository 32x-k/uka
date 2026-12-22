#pragma once
// EXL3-INT8 tensors, the on-disk layout of the published
// kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8 "3.25bpw" revision,
// plus the CPU reference the GPU kernels are checked against.
//
// Every quantized matrix is a grid of 16x16 tail-biting trellis tiles:
//
//   trellis  I16 [cols/16][rows/16][rate*8]   rate = 2 * bits per weight
//   suh      F16 [cols]                       input Hadamard scale
//   svh      F16 [rows]                       output Hadamard scale
//   mul1     I32 []                           0x00DCD12D
//
// rate counts half bits per weight, so 3.0, 3.5, 4.0 and 6.0 map to 6, 7, 8
// and 12. One tile is rate*16 bytes holding 128*rate bits, and the code at
// stream position p owns the half-bit range [p*rate, (p+1)*rate), i.e. three
// bits at 3.0 bpw and an alternating three and four at 3.5, so a 3.5 bpw tile
// is 56 int16 and 28 words. Bits run most significant first through the
// 32-bit words of the tile and the 16-bit state of a code is the window that
// ends at its last bit, wrapping around the tile. The low bits of that state
// are the weight's trellis index.
//
// The codebook is the "mul1" 24-bit multiplier (0x00DCD12D) used by
// kusuriya-labs/shelf tools/quantize/exl3_int8, with the WMMA int8 B-fragment
// tile order. It is *not* interchangeable with the 32-bit mul1 EXL3 layout in
// src/exl3.cpp (0x83DCD12D, different tile order, integer rates only).
//
//   code(state) = half((1024 + byte_sum(state * 0x00DCD12D)) * 1/147.7 - 10.39)
//
// Embeddings and the LM head use Int8W32 instead: symmetric int8 with one F16
// scale per 32 contiguous weights.
#include "reference.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace nano {

// ---------------------------------------------------------------------------
// Format constants
// ---------------------------------------------------------------------------
inline constexpr uint32_t exl3_mul1 = 0x00DCD12Du;
inline constexpr int exl3_tile = 16;                          // tile edge
inline constexpr int exl3_codes = exl3_tile * exl3_tile;      // codes per tile
inline constexpr float exl3_hscale = 0.08838834764831845f;    // 1/sqrt(128)
inline constexpr int exl3_min_rate = 6, exl3_max_rate = 16;

inline bool exl3_rate_ok(int rate) {
  return rate >= exl3_min_rate && rate <= exl3_max_rate;
}
// A tile is rate*8 int16, i.e. rate*4 32-bit words: 48 and 24 for 3.0 bpw, 56
// and 28 for 3.5, 64 and 32 for 4.0, 96 and 48 for 6.0.
inline int exl3_units(int rate) { return rate * 8; }
inline int exl3_words(int rate) { return rate * 4; }
inline size_t exl3_tile_bytes(int rate) { return size_t(rate) * 16; }

// The k-split count of one EXL3 pass, i.e. how many partial reductions a row is
// cut into. It depends on the matrix's row count only and never on the batch
// width: a reduction order that changes with M makes the same token reach a
// different rounding step in Plain decode (M=1), a Verify block (M=4) and a
// prefill chunk (M=8), and the three stop agreeing token by token. One rule for
// every M keeps the paths bit identical; the count is the one a single decode
// row already needed to fill the card.
inline int exl3_splits(int rows) {
  return std::clamp(32768 / (rows > 0 ? rows : 1), 1, 64);
}

inline _Float16 exl3_half(uint16_t bits) { return std::bit_cast<_Float16>(bits); }
inline uint16_t exl3_bits(_Float16 v) { return std::bit_cast<uint16_t>(v); }

// Codebook entry for a 16-bit trellis state. The GPU kernel evaluates the same
// expression with __hfma2, so both round the affine result exactly once.
inline _Float16 exl3_code16(uint16_t state) {
  uint32_t x = uint32_t(state) * exl3_mul1;
  int sum = int(x & 255) + int((x >> 8) & 255) + int((x >> 16) & 255) +
            int(x >> 24);
  // 0x6400 is 1024.0 in half precision and one ulp is 1.0 there, so adding
  // the byte sum to the bit pattern adds it to the value exactly.
  return _Float16(std::fma(double(exl3_half(uint16_t(0x6400 + sum))),
                           double(exl3_half(0x1eee)),
                           double(exl3_half(0xc931))));
}
inline float exl3_code(uint16_t state) { return float(exl3_code16(state)); }

// ---------------------------------------------------------------------------
// Tile geometry
// ---------------------------------------------------------------------------
// Stream position (0..255) -> tile row/column: the tile is stored as two
// 16x8 column halves, each row-major, so the stream runs down the rows of the
// first half and then down the rows of the second.
inline int exl3_row(int pos) { return (pos >> 3) & 15; }
inline int exl3_col(int pos) { return (pos & 7) + 8 * ((pos >> 7) & 1); }
inline int exl3_pos(int row, int col) {
  return 8 * row + (col & 7) + 128 * (col >> 3);
}

// The 16-bit state ending at the code stored at stream position pos. Codes
// occupy pos*rate up to (pos+1)*rate half bits of a ring that is read most
// significant bit first from consecutive 32-bit words.
inline uint32_t exl3_window(const uint16_t *tile, int rate, int pos) {
  int words = exl3_words(rate);  // 32-bit words in the ring
  int ring = words * 32;
  int end = ((pos + 1) * rate) >> 1;
  int b = ((end - exl3_tile) % ring + ring) % ring;
  const uint32_t *w = reinterpret_cast<const uint32_t *>(tile);
  int i = b >> 5, off = b & 31;
  uint64_t pair = (uint64_t(w[i]) << 32) | uint64_t(w[(i + 1) % words]);
  return uint32_t((pair << off) >> 48) & 0xffffu;
}

// In-place Walsh-Hadamard transform of one 128-wide block.
inline void exl3_hadamard(std::span<float> x) {
  require(x.size() == 128);
  for (int h = 1; h < 128; h <<= 1)
    for (int i = 0; i < 128; i += 2 * h)
      for (int j = i; j < i + h; j++) {
        float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
}

// ---------------------------------------------------------------------------
// Weight views
// ---------------------------------------------------------------------------
struct Exl3 {
  int rows = 0, cols = 0, rate = 0;
  const uint16_t *trellis = nullptr;
  const _Float16 *suh = nullptr, *svh = nullptr;

  bool valid() const {
    return rows > 0 && cols > 0 && rows % 128 == 0 && cols % 128 == 0 &&
           exl3_rate_ok(rate) && trellis && suh && svh;
  }
  int tiles_n() const { return rows / exl3_tile; }
  int tiles_k() const { return cols / exl3_tile; }
  const uint16_t *tile(int kt, int nt) const {
    return trellis + (size_t(kt) * tiles_n() + nt) * exl3_units(rate);
  }
  uint32_t window(int kt, int nt, int row, int col) const {
    return exl3_window(tile(kt, nt), rate,
                       exl3_pos(row & 15, col & 15));
  }
  // Raw codebook value of one tile element, before either Hadamard.
  float code(int kt, int nt, int row, int col) const {
    return exl3_code(uint16_t(window(kt, nt, row, col)));
  }
  // Tile codes in row-major tile order, the inverse of the stream mapping.
  void codes(int kt, int nt, std::span<float> out) const {
    require(out.size() == size_t(exl3_codes));
    const uint16_t *t = tile(kt, nt);
    for (int p = 0; p < exl3_codes; p++)
      out[size_t(exl3_row(p)) * exl3_tile + exl3_col(p)] =
          exl3_code(uint16_t(exl3_window(t, rate, p)));
  }

  // Dense dequantized weights, rows*cols floats, row-major.
  Vec dequantize() const {
    require(valid());
    Vec w(size_t(rows) * cols);
    std::array<float, exl3_codes> raw{};
    for (int kt = 0; kt < tiles_k(); kt++)
      for (int nt = 0; nt < tiles_n(); nt++) {
        codes(kt, nt, raw);
        for (int r = 0; r < exl3_tile; r++)
          for (int c = 0; c < exl3_tile; c++)
            w[size_t(nt * exl3_tile + r) * cols + (kt * exl3_tile + c)] =
                raw[size_t(r) * exl3_tile + c];
      }
    // W = svh * H * T * H * suh, so both Hadamards sit inside the scales and
    // the input scale multiplies the columns of the result.
    std::span<float> all(w);
    for (int n = 0; n < rows; n++)
      for (int k0 = 0; k0 < cols; k0 += 128)
        exl3_hadamard(all.subspan(size_t(n) * cols + k0, 128));
    for (int k = 0; k < cols; k++) {
      const float su = float(suh[k]) * exl3_hscale;
      for (int n0 = 0; n0 < rows; n0 += 128) {
        std::array<float, 128> block{};
        for (int i = 0; i < 128; i++)
          block[i] = all[size_t(n0 + i) * cols + k];
        exl3_hadamard(block);
        for (int i = 0; i < 128; i++)
          all[size_t(n0 + i) * cols + k] =
              block[i] * float(svh[n0 + i]) * exl3_hscale * su;
      }
    }
    return w;
  }

  // Reference matrix-vector product through the dense dequantization.
  Vec gemv_dense(Input x) const {
    require(x.size() == size_t(cols));
    Vec w = dequantize();
    Vec y(size_t(rows), 0.f);
    for (int n = 0; n < rows; n++) {
      double acc = 0;
      for (int k = 0; k < cols; k++)
        acc += double(w[size_t(n) * cols + k]) * double(x[k]);
      y[n] = float(acc);
    }
    return y;
  }

  // Reference matrix-vector product without materializing the weights: the
  // Hadamards move to the activations, exactly as the GPU kernel does.
  Vec gemv(Input x) const {
    require(valid() && x.size() == size_t(cols));
    Vec xh(x.begin(), x.end()), raw(size_t(rows), 0.f);
    // W = svh * H * T * H * suh, so the input scale comes before the first
    // Hadamard and the output scale after the second, as in prepare_fp8.
    for (int k0 = 0; k0 < cols; k0 += 128) {
      auto block = std::span<float>(xh).subspan(k0, 128);
      for (int i = 0; i < 128; i++)
        block[i] *= float(suh[k0 + i]) * exl3_hscale;
      exl3_hadamard(block);
    }
    std::array<float, exl3_codes> codes{};
    for (int kt = 0; kt < tiles_k(); kt++)
      for (int nt = 0; nt < tiles_n(); nt++) {
        this->codes(kt, nt, codes);
        for (int r = 0; r < exl3_tile; r++)
          for (int c = 0; c < exl3_tile; c++)
            raw[nt * exl3_tile + r] +=
                codes[size_t(r) * exl3_tile + c] * xh[kt * exl3_tile + c];
      }
    Vec y(size_t(rows), 0.f);
    for (int n0 = 0; n0 < rows; n0 += 128) {
      std::array<float, 128> block{};
      for (int i = 0; i < 128; i++)
        block[i] = raw[n0 + i];
      exl3_hadamard(block);
      for (int i = 0; i < 128; i++)
        y[n0 + i] = block[i] * float(svh[n0 + i]) * exl3_hscale;
    }
    return y;
  }
};

struct Int8W32 {
  int rows = 0, cols = 0;
  const int8_t *q = nullptr;
  const _Float16 *scales = nullptr;  // rows x cols/32

  bool valid() const {
    return rows > 0 && cols > 0 && cols % 32 == 0 && q && scales;
  }
  float at(int row, int col) const {
    return float(q[size_t(row) * cols + col]) *
           float(scales[size_t(row) * (cols / 32) + col / 32]);
  }
  Vec row(int r) const {
    Vec v(size_t(cols), 0.f);
    for (int i = 0; i < cols; i++)
      v[i] = at(r, i);
    return v;
  }
  Vec gemv(Input x) const {
    require(valid() && x.size() == size_t(cols));
    Vec y = Vec(size_t(rows));
    for (int r = 0; r < rows; r++) {
      double acc = 0;
      for (int i = 0; i < cols; i++)
        acc += double(at(r, i)) * double(x[i]);
      y[r] = float(acc);
    }
    return y;
  }
};

// BF16 is stored as the top 16 bits of the float.
inline float exl3_bf16(uint16_t bits) {
  return std::bit_cast<float>(uint32_t(bits) << 16);
}

// BF16 or F32 matrix in row-major order.
struct Dense {
  int rows = 0, cols = 0;
  bool bf16 = true;
  const byte *data = nullptr;

  bool valid() const {
    return rows > 0 && cols > 0 && data;
  }
  float at(int r, int c) const {
    size_t i = size_t(r) * cols + c;
    if (!bf16) {
      float v;
      std::memcpy(&v, data + 4 * i, 4);
      return v;
    }
    uint16_t h;
    std::memcpy(&h, data + 2 * i, 2);
    return exl3_bf16(h);
  }
  Vec gemv(Input x) const {
    require(valid() && x.size() == size_t(cols));
    Vec y = Vec(size_t(rows));
    for (int r = 0; r < rows; r++) {
      double acc = 0;
      for (int i = 0; i < cols; i++)
        acc += double(at(r, i)) * double(x[i]);
      y[r] = float(acc);
    }
    return y;
  }
};

// ---------------------------------------------------------------------------
// Routing and one MoE step, generic in the dimensions of the weights
// ---------------------------------------------------------------------------
// Mirrors reference.hpp route(): top-k by (sigmoid(logit) + bias), ties in
// ascending expert order, weights normalized to `scale`.
inline std::vector<Choice> exl3_route(Input logits, Input bias, int top,
                                      float scale) {
  require(logits.size() == bias.size() && top > 0 &&
          size_t(top) <= logits.size());
  std::vector<Choice> picked;
  std::vector<float> keys;
  for (size_t i = 0; i < logits.size(); i++) {
    require(std::isfinite(logits[i]) && std::isfinite(bias[i]));
    Choice c{int(i), sigmoid(logits[i])};
    float key = c.weight + bias[i];
    size_t p = 0;
    while (p < picked.size() && !(key > keys[p]))
      p++;
    if (p == picked.size()) {
      if (int(picked.size()) < top) {
        picked.push_back(c);
        keys.push_back(key);
      }
      continue;
    }
    if (int(picked.size()) < top) {
      picked.push_back(c);
      keys.push_back(key);
    }
    for (size_t k = picked.size() - 1; k > p; k--) {
      picked[k] = picked[k - 1];
      keys[k] = keys[k - 1];
    }
    picked[p] = c;
    keys[p] = key;
  }
  float sum = 0;
  for (auto &c : picked)
    sum += c.weight;
  require(sum > 0);
  for (auto &c : picked)
    c.weight *= scale / sum;
  return picked;
}

// Routed experts of one MoE layer plus the projections and router that sit
// outside them, laid out the way the EXL3-INT8 checkpoint stores them.
struct Exl3Moe {
  int experts = 0, latent = 0, hidden = 0, dim = 0, top = 10;
  const Exl3 *w1 = nullptr, *w2 = nullptr;  // [experts] of [hidden,latent]
  Exl3 shared1, shared2;                    // [hidden,dim], [dim,hidden]
  Dense up, down, gate;          // [latent,dim], [dim,latent], [E,dim]
  const uint16_t *norm = nullptr;  // routed_expert_norm BF16, [latent]
  float routed_scale = 3.16f;

  bool valid() const {
    return experts > 0 && latent > 0 && hidden > 0 && dim > 0 && w1 && w2 &&
           up.rows == latent && up.cols == dim && down.rows == dim &&
           down.cols == latent && gate.rows == experts && gate.cols == dim &&
           norm;
  }
  Vec expert(int id, Input z) const {
    require(valid() && id >= 0 && id < experts && z.size() == size_t(latent));
    auto a = w1[id].gemv(z);
    require(a.size() == size_t(hidden));
    for (auto &v : a)
      v = activation(v);
    return w2[id].gemv(a);
  }
  Vec shared(Input x) const {
    require(x.size() == size_t(dim));
    auto a = shared1.gemv(x);
    for (auto &v : a)
      v = activation(v);
    return shared2.gemv(a);
  }
  // shortcut -> latent -> routed + shared -> back to the residual stream.
  Vec step(Input shortcut, Input bias) const {
    require(valid() && shortcut.size() == size_t(dim) &&
            bias.size() == size_t(experts));
    Vec z = up.gemv(shortcut), out(size_t(latent), 0.f);
    require(z.size() == size_t(latent));
    for (auto c : exl3_route(gate.gemv(shortcut), bias, top, routed_scale)) {
      auto v = expert(c.id, z);
      for (int i = 0; i < latent; i++)
        out[i] += v[i] * c.weight;
    }
    Vec gain(size_t(latent), 0.f);
    for (int i = 0; i < latent; i++)
      gain[i] = exl3_bf16(norm[i]);
    rms(out, gain);
    Vec y = down.gemv(out), s = shared(shortcut);
    for (int i = 0; i < dim; i++)
      y[i] += s[i];
    return y;
  }
};

} // namespace nano
