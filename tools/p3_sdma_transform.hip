#include "p3_sdma_workload.hpp"
#include <hip/hip_runtime.h>

extern "C" __global__ void p3_sdma_transform(const uint32_t *input,
                                             uint32_t *output) {
  const unsigned i = blockIdx.x * p3work::threads + threadIdx.x;
  output[i] = p3work::transform(input[i], i);
}
