#pragma once

#include <hip/hip_runtime.h>

namespace uka::kernels {

struct QsaTileCandidate {
    float score;
    int id;
};

// Keep each lane's best unselected tile and cache each wave's winner. A
// selection changes only the owning lane's scan and the owning wave's reduction.
// Prefill breaks ties by ascending tile ID. Decode retains its original
// reduction order. When rescoring, prefill passes candidates sorted by ID.
template<bool LowId = false>
__device__ __forceinline__ void qsa_select_tiles_wave32(
    float* scores, int begin, int end, int count, float empty_score, int32_t* selected) {
    __shared__ QsaTileCandidate winners[2][8];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int wave = tid / 32;
    QsaTileCandidate local{empty_score, -1};
    QsaTileCandidate wave_best = local;
    int previous = -1;

    for (int k = 0; k < count; ++k) {
        if (k == 0 || (previous - begin) % 256 == tid) {
            local = {empty_score, -1};
            for (int i = begin + tid; i < end; i += 256) {
                const float score = scores[i];
                if (score > local.score) local = {score, i};
            }
        }

        if (k == 0 || (previous >= begin && ((previous - begin) % 256) / 32 == wave)) {
            wave_best = local;
            // The legacy reduction uses descending offsets and keeps the
            // left operand on ties. Lane 0 sees the same order here.
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                const float score = __shfl_xor(wave_best.score, offset, 32);
                const int id = __shfl_xor(wave_best.id, offset, 32);
                if (score > wave_best.score ||
                    (LowId && score == wave_best.score && id >= 0 && id < wave_best.id))
                    wave_best = {score, id};
            }
        }

        auto* round = winners[k & 1];
        if (lane == 0) round[wave] = wave_best;
        // Alternate buffers so the next round can publish while other waves
        // still read this round. The next barrier protects reuse of this slot.
        __syncthreads();

        QsaTileCandidate best = round[lane & 7];
        // Ascending offsets give lane 0 the legacy ascending wave tie order.
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            const float score = __shfl_xor(best.score, offset, 8);
            const int id = __shfl_xor(best.id, offset, 8);
            if (score > best.score ||
                    (LowId && score == best.score && id >= 0 && id < best.id))
                    best = {score, id};
        }
        previous = __shfl(best.id, 0, 32);
        if (tid == 0) selected[k] = previous >= 0 ? previous : 0;
        if (previous >= begin && (previous - begin) % 256 == tid)
            scores[previous] = empty_score;
    }
}

} // namespace uka::kernels
