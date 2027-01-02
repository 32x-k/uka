#pragma once

#include "glimmer_candidates.hpp"
#include "glimmer_feedback.hpp"

namespace uka::glimmer::gpu::spec {

using candidates::Choice;
using candidates::keep;
constexpr int rank = 256;

// A row depends on one of 16 possible predecessors. Score all those
// transitions independently so that only a short lookup is sequential.
// Preserve drafter_select's FP64 order, and round exactly once before
// adding the raw FP32 score.
static __global__ void score_pairs(const State* state, const Choice* best, const uint16_t* pred,
                                   const uint16_t* succ, const float* gates, float* scores) {
    const int row = blockIdx.y;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = pair / keep;
    const int b = pair % keep;
    const int from = row ? best[(row - 1) * keep + a].id : state->anchor;
    const Choice x = best[row * keep + b];
    float score = NAN;
    if (from >= 0 && from < state->vocab && x.id >= 0 && x.id < state->vocab) {
        const uint16_t* p = pred + from * rank;
        const uint16_t* s = succ + x.id * rank;
        const float* g = gates + row * rank;
        double v = 0;
#pragma unroll 8
        for (int i = 0; i < rank; ++i) {
            double l = __uint_as_float(static_cast<uint32_t>(p[i]) << 16);
            double r = __uint_as_float(static_cast<uint32_t>(s[i]) << 16);
            v += l * static_cast<double>(g[i]) * r;
        }
        score = x.score + static_cast<float>(v);
    }
    scores[row * keep * keep + pair] = score;
}

// A single wave follows the actual prefix. Reject bad candidates before
// exposing token IDs to the target embedding, including duplicate IDs.
static __global__ void choose_pairs(State* state, const Choice* best, const float* scores, int n) {
    const int lane = threadIdx.x;
    int prev = 0;
    for (int row = 0; row < n; ++row) {
        int id = best[row * keep + lane % keep].id;
        const float score = scores[(row * keep + prev) * keep + lane % keep];
        bool bad = id < 0 || id >= state->vocab || !isfinite(score);
#pragma unroll
        for (int i = 0; i < keep - 1; ++i) {
            int other = __shfl(id, i, 32);
            bad |= (lane % keep > i && id == other);
        }
        if (__any(bad)) {
            if (lane == 0) state->fail(4);
            return;
        }
        auto choice = candidates::wave_best({score, id});
        prev = __ffs(static_cast<unsigned>(__ballot(id == choice.id))) - 1;
        if (lane == 0) state->tokens[row + 1] = choice.id;
    }
}

inline void rerank(hipStream_t stream, State* state, const Choice* best, int n,
                   const uint16_t* pred, const uint16_t* succ, const float* gates, float* scores) {
    score_pairs<<<dim3(keep * keep / 64, n), 64, 0, stream>>>(state, best, pred, succ, gates,
                                                              scores);
    choose_pairs<<<1, 32, 0, stream>>>(state, best, scores, n);
}

} // namespace uka::glimmer::gpu::spec
