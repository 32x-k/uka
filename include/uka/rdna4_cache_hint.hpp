#pragma once

#include <hip/hip_runtime.h>
#include <type_traits>

namespace uka::rdna4 {

using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
static_assert(sizeof(u32x2) == sizeof(uint2));
static_assert(sizeof(u32x4) == sizeof(uint4));

template <typename T>
__device__ __forceinline__ T nontemporal_load(const T* p) {
  if constexpr (std::is_same_v<T, uint2>) {
    const auto v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return __builtin_bit_cast(T, v);
  } else if constexpr (std::is_same_v<T, uint4>) {
    const auto v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return __builtin_bit_cast(T, v);
  } else if constexpr (std::is_same_v<T, float4>) {
    const auto v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return __builtin_bit_cast(T, v);
  } else {
    return __builtin_nontemporal_load(p);
  }
}

} // namespace uka::rdna4

#if defined(__gfx1201__) && defined(UKA_RDNA4_NT_QSA_KV)
#define UKA_RDNA4_QSA_KV_LOAD(p) ::uka::rdna4::nontemporal_load(p)
#else
#define UKA_RDNA4_QSA_KV_LOAD(p) (*(p))
#endif

#if defined(__gfx1201__) && defined(UKA_RDNA4_NT_WEIGHTS) && UKA_RDNA4_NT_WEIGHTS
#define UKA_RDNA4_WEIGHT_LOAD(p) ::uka::rdna4::nontemporal_load(p)
#else
#define UKA_RDNA4_WEIGHT_LOAD(p) (*(p))
#endif
