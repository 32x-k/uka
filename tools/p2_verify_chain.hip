#include <cstdint>
#include <hip/hip_runtime.h>

extern "C" __global__ void p2_verify_step(const uint32_t *input,
                                          uint32_t *output, uint64_t width,
                                          uint64_t round) {
  const unsigned i = blockIdx.x * 64u + threadIdx.x;
  if (i < unsigned(width)) {
    const uint32_t r = uint32_t(round);
    const uint32_t operand = r * 0x9e3779b9u + (i ^ (r << 5));
    output[i] = output[i] + (input[i] ^ operand);
  }
}
