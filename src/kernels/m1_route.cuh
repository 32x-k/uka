#pragma once

#include "uka/exl3.hpp"
#include <hip/hip_runtime.h>

namespace uka {

// One lane per rank. Prefix popcounts preserve rank order within each
// device, including equal scores and the all-hot or all-cold cases.
__device__ __forceinline__ void partition_m1(int id, float w, int capacity, int n_experts,
                                             const Exl3M1Route& route) {
  const int lane = threadIdx.x;
  const auto& [hot_slot, experts, hot, hot_w, hot_count, cold, cold_w, cold_count, routed_ids] = route;
  const bool valid = unsigned(id) < unsigned(n_experts) && isfinite(w);
  const bool is_hot = valid && hot_slot[id] >= 0;
  const bool is_cold = valid && !is_hot;
  const uint32_t hot_mask = __ballot(is_hot);
  const uint32_t cold_mask = __ballot(is_cold);
  const uint32_t lower = (uint32_t(1) << lane) - 1;
  if (lane < capacity) routed_ids[lane] = valid ? id : -1;
  if (is_hot) {
    const int slot = __popc(hot_mask & lower);
    hot[slot] = experts[id];
    hot_w[slot] = w;
  }
  if (is_cold) {
    const int slot = __popc(cold_mask & lower);
    cold[slot] = experts[id];
    cold_w[slot] = w;
  }
  if (lane == 0) {
    hot_count[0] = __popc(hot_mask);
    hot_count[1] = (hot_mask ? 1 : 0) | (cold_mask ? 2 : 0);
    *cold_count = __popc(cold_mask);
  }
}

} // namespace uka
