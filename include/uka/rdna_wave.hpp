#pragma once
#include <hip/hip_runtime.h>

// Wave32 operations for full waves. Each DPP row contains 16 lanes.
namespace uka::rdna {
// Only the first lane of each 8-lane group consumes the result. None
// of the inputs to these lanes ever cross the group boundary.
__device__ __forceinline__ float sum8_lane0(float x) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x104, 15, 15, true));
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x102, 15, 15, true));
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x101, 15, 15, true));
#else
  for (int i = 4; i; i >>= 1)
    x += __shfl_down(x, i, 8);
#endif
  return x;
}

// DPP_ROW_SL shifts within 16 lanes. The first lane receives the
// scalar shuffle-down sum in exactly the original 8,4,2,1 order.
__device__ __forceinline__ float row_sum(float x) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x108, 15, 15, true));
#else
  x += __shfl_down(x, 8, 16);
#endif
  return sum8_lane0(x);
}

__device__ __forceinline__ float sum16(float x) {
  x = row_sum(x);
  // DPP_ROW_SHARE0 broadcasts the first lane of each row.
#if defined(__gfx1201__) || defined(__gfx1151__)
  return __int_as_float(__hip_move_dpp(__float_as_int(x), 0x150, 15, 15, true));
#else
  return __shfl(x, 0, 16);
#endif
}

__device__ __forceinline__ float sum32_lane0(float x) {
  return row_sum(x + __shfl_down(x, 16, 32));
}

// Descending XOR all-reduce. PERMLANEX16 exchanges the two rows
// (selector lanes 0..15), then DPP_ROW_XMASK stays within each row.
__device__ __forceinline__ float xor_sum32(float x) {
#if defined(__gfx1201__) || defined(__gfx1151__)
  x += __int_as_float(__builtin_amdgcn_permlanex16(
      0, __float_as_int(x), 0x76543210, 0xfedcba98, false, true));
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x168, 15, 15, true));
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x164, 15, 15, true));
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x162, 15, 15, true));
  x += __int_as_float(__hip_move_dpp(__float_as_int(x), 0x161, 15, 15, true));
#else
#pragma unroll
  for (int shift = 16; shift; shift >>= 1)
    x += __shfl_xor(x, shift, 32);
#endif
  return x;
}
} // namespace uka::rdna
