#include <cstdint>
#include <hip/hip_runtime.h>

extern "C" __global__ void parity_vector_add(const uint32_t *a,
                                             const uint32_t *b, uint32_t *out) {
  const unsigned i = blockIdx.x * 64u + threadIdx.x;
  out[i] = a[i] + b[i];
}
