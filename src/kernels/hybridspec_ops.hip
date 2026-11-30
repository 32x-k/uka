#include "uka/hybridspec.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace uka::kernels {

namespace {

// Router-boundary prune decision, entirely on-device: reads the layer-0
// batched-router top-k ids for every candidate row and emits the kept-prefix
// length plus the unscaled layer-0 marginal ms (calibrator input). One thread
// is enough — the whole pass is O(T * (k_used + kExpertWords)) integer work.
// `out` lives in dev0-visible pinned memory so the host picks the result up
// behind the router's existing completion event; no dedicated host sync.
__global__ void hybridspec_decide_kernel(const int32_t* __restrict__ l0_ids,
                                         HybridSpecDecideParams p,
                                         int32_t* __restrict__ out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float l0_ms = 0.0f;
    const int vr = hybridspec_decide_rows(l0_ids, p, &l0_ms);
    out[0] = vr;
    out[1] = __float_as_int(l0_ms);
}

} // namespace

void launch_hybridspec_decide(const int32_t* l0_ids, const HybridSpecDecideParams& p,
                              int32_t* out, hipStream_t stream) {
    hipLaunchKernelGGL(hybridspec_decide_kernel, dim3(1), dim3(32), 0, stream,
                       l0_ids, p, out);
}

} // namespace uka::kernels
