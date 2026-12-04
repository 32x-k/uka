#pragma once
#include "uka/tree_spec.hpp"
#include <hip/hip_runtime.h>

namespace uka::kernels {
// Per-layer API. TreeSpec is host-resident. Arrays are FP32 on device.
// Packed rows [N,C] contain Q[16,128], K[16,128], V[HV,128] for HV in {32,48}.
// History is [C,3] oldest first, weights [C,4] oldest first.
void launch_treewy_conv(const TreeSpec &, const float *history,
                        const float *raw, const float *weights, float *packed,
                        float eps, hipStream_t, int hv = 48);
// Terminal -1 means empty acceptance. History and state commits are in-place;
// the _ooc variants write the new committed values to a separate output buffer
// (parity-pool staging slot) while reading the immutable base.
void launch_treewy_commit_conv(const TreeSpec &, int terminal, float *history,
                               const float *raw, hipStream_t, int hv = 48);
void launch_treewy_commit_conv_ooc(const TreeSpec &, int terminal,
                                   const float *history_in, float *history_out,
                                   const float *raw, hipStream_t, int hv = 48);
// log_alpha and post-sigmoid beta [N,HV], state [HV,Dv,Dk], gamma [128].
// z, u and normalized gated output y are [N,HV,128]. Arrays must be disjoint.
// scratch contains ell[N,HV] followed by two coefficient tables [N,HV,N].
// Retain packed, ell and u until commit; each layer owns its own S0.
inline constexpr size_t treewy_scratch_floats(int n, int hv = 48) {
  return size_t(n) * size_t(hv) * size_t(1 + 2 * n);
}
void launch_treewy_gdn_verify(const TreeSpec &, const float *packed,
                              const float *log_alpha, const float *beta,
                              const float *state, const float *z,
                              const float *gamma, float *scratch, float *u,
                              float *y, float eps, hipStream_t, int hv = 48);
void launch_treewy_gdn_commit_state(const TreeSpec &, int terminal,
                                    const float *packed, const float *scratch,
                                    const float *u, float *state, hipStream_t, int hv = 48);
void launch_treewy_gdn_commit_state_ooc(const TreeSpec &, int terminal,
                                        const float *packed, const float *scratch,
                                        const float *u, const float *state_in,
                                        float *state_out, hipStream_t, int hv = 48);
} // namespace uka::kernels
