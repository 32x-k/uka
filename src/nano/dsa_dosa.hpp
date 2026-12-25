#pragma once
#include "dsa.hpp"
#include "dsa_block.hpp"

namespace nano::dsa::dosa {
constexpr int block = 2, pool = top + top / 2;
constexpr bool use_tile(int rows, int keys) { return rows > 1 && keys > top; }
struct Range {
  float lo, hi;
  UKA_HD void add(float x) {
    lo = fminf(lo, x);
    hi = fmaxf(hi, x);
  }
  UKA_HD float endpoint(bool lower) const { return lower ? lo : hi; }
};
UKA_HD inline float bound_term(float q, Range k, float mix) {
  return q * k.endpoint((q < 0) != (mix < 0));
}
UKA_HD inline float contribution(float dot, float scale, float mix, Range ks) {
  return mix * fmaxf(0.f, dot * scale * ks.endpoint(mix < 0));
}
// The first two stages of sum32 pair lanes 16 apart, then 8 apart.
UKA_HD inline float fold(const float (&a)[4]) {
  return (a[0] + a[2]) + (a[1] + a[3]);
}
} // namespace nano::dsa::dosa
