// N2-N4 direct-execution probe kernels.
//
// These kernels exist so the native direct path can be checked against a CPU
// reference without a model or the HIP shim: a single compute chain, an SDMA
// copy feeding a compute step, and the hot/cold/combine shape of one routed
// MoE layer. All arithmetic is unsigned integer, so "exact" means the same
// bits, not a tolerance.
#include <hip/hip_runtime.h>
#include <cstdint>

extern "C" __global__ void uka_nd_step(const std::uint32_t *in,
                                       std::uint32_t *out, std::uint32_t n,
                                       std::uint32_t mul, std::uint32_t add) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = in[i] * mul + add;
}

extern "C" __global__ void uka_nd_combine(const std::uint32_t *hot,
                                          const std::uint32_t *cold,
                                          std::uint32_t *out,
                                          std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = hot[i] + cold[i];
}

// One spelling for both expert passes and the combine step, so a single
// registry identity can cover the hot, cold and join dispatches of a routed
// MoE section. mode 0 is the expert transform, mode 1 is the combine.
extern "C" __global__ void uka_nd_moe(const std::uint32_t *a,
                                      const std::uint32_t *b,
                                      std::uint32_t *out, std::uint32_t n,
                                      std::uint32_t mode, std::uint32_t mul,
                                      std::uint32_t add) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = mode == 0 ? a[i] * mul + add : a[i] + b[i];
}
