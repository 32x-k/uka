#pragma once
#include "reference.hpp"

using nano::byte;

// The E4M3 encoder and the packed long-context blocks are shared by the host
// reference and the device kernels, so they live in a header that does not
// pull in the HIP runtime: the CPU fixtures include this one alone.
#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define UKA_HD __host__ __device__
#else
#define UKA_HD
#endif

// Round to E4M3 with saturation, including subnormals and ties to even.
UKA_HD inline byte encode8(float x) {
  float a = fminf(448.f, fabsf(x));
  unsigned b = __builtin_bit_cast(unsigned, a);
  unsigned code = a < 0.015625f ? unsigned(nearbyintf(a * 512.f))
                                : ((b + 0x7ffff + ((b >> 20) & 1)) >> 20) - 960;
  return byte(code | (x < 0 ? 128 : 0));
}

// One power-of-two scale per 128 E4M3 elements, as in quantize(k,128).
struct Block8 {
  byte codes[128];
  float scale;
  void pack(const float *p) {
    float peak = 0;
    for (int i = 0; i < 128; i++)
      peak = std::max(peak, std::abs(p[i]));
    scale = peak ? std::exp2(std::ceil(std::log2(peak / 448.f))) : 1;
    for (int i = 0; i < 128; i++)
      codes[i] = encode8(p[i] / scale);
  }
};
struct Row8 {
  Block8 key, kv[4];
};
struct Index8 {
  Block8 key;
};
struct Payload8 {
  Block8 kv[4];
};
static_assert(sizeof(Index8) + sizeof(Payload8) == sizeof(Row8));
static_assert(sizeof(Row8) == 660);

// Partition a single arena reservation. Only the active representation is
// populated. Both planes include all layers and use the original row indices.
struct Cache8 {
  Row8 *rows = nullptr;
  Index8 *keys = nullptr;
  Payload8 *values = nullptr;
  void bind(byte *storage, size_t count, bool soa) {
    if (soa) {
      keys = reinterpret_cast<Index8 *>(storage);
      values = reinterpret_cast<Payload8 *>(storage + count * sizeof(Index8));
    } else {
      rows = reinterpret_cast<Row8 *>(storage);
    }
  }
};
struct Query8 {
  Block8 heads[4];
  float mix[4];
};

// Refresh both the index key and KV payload for every synthetic token.
template <class Generator, class Distribution>
inline Row8 benchmark_row(Generator &gen, Distribution &normal) {
  float values[128];
  Row8 row;
  auto fill = [&](Block8 &b) {
    for (float &v : values)
      v = normal(gen);
    b.pack(values);
  };
  fill(row.key);
  for (auto &b : row.kv)
    fill(b);
  return row;
}
