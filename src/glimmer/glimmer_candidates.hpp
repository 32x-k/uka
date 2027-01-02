#pragma once

#include "glimmer_draft_selection.hpp"

#include <hip/hip_runtime.h>

#include <climits>
#include <cstdint>

namespace uka::glimmer::gpu::candidates {

constexpr int group = 512;

__device__ __forceinline__ Choice better(Choice a, Choice b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}
__device__ __forceinline__ Choice wave_best(Choice value) {
#pragma unroll
    for (int d = 16; d; d /= 2) {
        Choice other{__shfl_xor(value.score, d, 32), __shfl_xor(value.id, d, 32)};
        value = better(value, other);
    }
    return value;
}

// Only the first NaN can win a strict left-to-right scan. A real -inf
// beats padding, and equal scores (including +/-0) retain the lower id.
template <bool Final>
static __global__ void select_one(const float* scores, int vocab, int groups, Choice* partial,
                                  int32_t* result) {
    const int lane = threadIdx.x;
    const int row = blockIdx.y;
    const float* input = scores + row * vocab;
    Choice best{-INFINITY, INT_MAX};
    if constexpr (Final) {
        for (int i = lane; i < groups; i += 32) best = better(best, partial[row * groups + i]);
    } else {
        const int start = blockIdx.x * group;
#pragma unroll
        for (int k = 0; k < group; k += 32) {
            const int i = start + lane + k;
            if (i >= vocab) break;
            const float x = input[i];
            if (!isnan(x)) best = better(best, {x, i});
        }
    }
    best = wave_best(best);
    if (lane == 0) {
        if constexpr (Final) result[row] = isnan(input[0]) ? 0 : best.id;
        else partial[row * groups + blockIdx.x] = best;
    }
}

inline void argmax(hipStream_t stream, const float* scores, int rows, int vocab,
                   float* scratch, int32_t* ids) {
    const int groups = (vocab + group - 1) / group;
    auto* tmp = reinterpret_cast<Choice*>(scratch);
    select_one<false><<<dim3(groups, rows), 32, 0, stream>>>(scores, vocab, groups, tmp, ids);
    select_one<true><<<dim3(1, rows), 32, 0, stream>>>(scores, vocab, groups, tmp, ids);
}

// Each wave covers up to 512 consecutive vocabulary ids or 32 consecutive
// shortlists. A discarded score already has 16 winners ahead of it, so it
// cannot occur in the global top 16. Reject the entire compact path if any
// original score was non-finite. INT_MAX is padding and -1 signals fallback.
template <bool Raw>
static __global__ void select_many(const float* scores, const Choice* input,
                                   int columns, Choice* dst) {
    const int lane = threadIdx.x;
    const int start = blockIdx.x * group;
    const int row = blockIdx.y;
    Choice local[group / 32];
    bool invalid = false;
#pragma unroll
    for (int j = 0; j < group / 32; ++j) {
        const int i = start + j * 32 + lane;
        local[j] = {-INFINITY, INT_MAX};
        if (i >= columns) continue;
        if constexpr (Raw) {
            const float value = scores[row * columns + i];
            invalid |= !isfinite(value);
            local[j] = {value, i};
        } else {
            local[j] = input[row * columns + i];
            invalid |= local[j].id < 0;
        }
    }
    dst += (row * gridDim.x + blockIdx.x) * keep;
    if (__any(invalid)) {
        if (lane < keep) dst[lane] = {0.0f, -1};
        return;
    }
#pragma unroll 1
    for (int rank = 0; rank < keep; ++rank) {
        Choice best = local[0];
#pragma unroll
        for (int j = 1; j < group / 32; ++j) best = better(best, local[j]);
        best = wave_best(best);
        if (lane == 0) dst[rank] = best;
#pragma unroll
        for (int j = 0; j < group / 32; ++j) {
            if (local[j].id == best.id) local[j] = {-INFINITY, INT_MAX};
        }
    }
}

inline int width(int count) {
    return ((count + group - 1) / group) * keep;
}

inline void shortlist(hipStream_t stream, const float* scores, int rows, int vocab,
                      float* scratch, float* result) {
    const int size = width(vocab);
    auto* tmp = reinterpret_cast<Choice*>(scratch);
    select_many<true><<<dim3(size / keep, rows), 32, 0, stream>>>(scores, nullptr, vocab, tmp);
    select_many<false><<<dim3(width(size) / keep, rows), 32, 0, stream>>>(
        nullptr, tmp, size, reinterpret_cast<Choice*>(result));
}

} // namespace uka::glimmer::gpu::candidates
