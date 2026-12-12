#pragma once

#include <hip/hip_runtime.h>

namespace uka::kernels {

// Reduce 32 dot products together. At each step a lane retains the
// accumulator matching its destination bit and sends the other one to
// its XOR partner. This preserves the original 16,8,4,2,1 reduction.
__device__ __forceinline__ float reduce_4x8_tile(const float (&v)[4][8]) {
    float sums[32];
    #pragma unroll
    for (unsigned i = 0; i < 32; ++i)
        sums[i] = v[i % 4][i / 4];
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1) {
        #pragma unroll
        for (unsigned i = 0; i < d; ++i) {
            const float a = sums[i], b = sums[i + d];
            const bool hi = (threadIdx.x & 31) & d;
            sums[i] = (hi ? b : a) + __shfl_xor(hi ? a : b, d, 32);
        }
    }
    return sums[0];
}

} // namespace uka::kernels
