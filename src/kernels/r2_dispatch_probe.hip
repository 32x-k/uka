// R2 capability probe kernels. Not used by the serving path.
//
// The author kernel makes the device-side decision that R2 is about: it reads
// the queue write pointer, picks one of two pre-built indirect buffers from a
// device-resident checksum, and writes a complete PM4 INDIRECT_BUFFER packet
// plus the advanced write pointer. It can also ring the queue doorbell itself
// when the process doorbell page has been mapped into this GPU's VM.
//
// The chain kernel is the same mechanism without host involvement after the
// first launch: every invocation publishes the next INDIRECT_BUFFER, advances
// the write pointer, rings the doorbell, and exits. A step limit and a host
// stop flag bound the chain.
#include <hip/hip_runtime.h>
#include <cstdint>

extern "C" __global__ void uka_r2_write_a(std::uint32_t *out,
                                          std::uint64_t *launches) {
  if (blockIdx.x || threadIdx.x)
    return;
  out[0] = 0xa5a5a5a5u;
  if (launches)
    *launches += 1;
}

extern "C" __global__ void uka_r2_write_b(std::uint32_t *out,
                                          std::uint64_t *launches) {
  if (blockIdx.x || threadIdx.x)
    return;
  out[0] = 0x5a5a5a5au;
  if (launches)
    *launches += 1;
}

// A kernel with no body and no arguments. The boundary probe launches this
// back to back inside one indirect buffer, so the measured time is the packet
// sequence around a dispatch and not the work inside it.
extern "C" __global__ void uka_r2_nop() {}

extern "C" __global__ void uka_r2_author(
    std::uint64_t *ring, std::uint64_t ring_dwords, std::uint64_t *wptr,
    const std::uint64_t *selector, std::uint64_t selector_words,
    std::uint64_t ib_a, std::uint64_t ib_a_dwords, std::uint64_t ib_b,
    std::uint64_t ib_b_dwords, std::uint64_t *status,
    std::uint64_t *doorbell, std::uint64_t ring_doorbell) {
  if (blockIdx.x || threadIdx.x)
    return;
  const std::uint64_t position = *wptr;
  const std::uint64_t index = position & (ring_dwords - 1);
  std::uint64_t checksum = 0;
  for (std::uint64_t i = 0; i < selector_words; ++i)
    checksum ^= selector[i] + i * 0x9e3779b97f4a7c15ull;
  const std::uint32_t choice = std::uint32_t(checksum & 1ull);
  const std::uint64_t ib = choice ? ib_b : ib_a;
  const std::uint64_t dwords = choice ? ib_b_dwords : ib_a_dwords;
  status[0] = 0xffffffffffffffffull;
  status[1] = checksum;
  status[2] = position;
  status[3] = choice;
  if (index + 4 > ring_dwords)
    return; // the probe never wraps the ring
  volatile std::uint32_t *packet =
      reinterpret_cast<volatile std::uint32_t *>(ring) + index;
  packet[0] = 0xc0023f00u;
  packet[1] = std::uint32_t(ib & 0xffffffffull);
  packet[2] = std::uint32_t(ib >> 32);
  packet[3] = std::uint32_t(dwords) | (1u << 23);
  // Publish the packet and the pointer to system scope before the doorbell.
  // The command processor fetches from memory, not from this shader's L2 copy.
  __threadfence_system();
  *wptr = position + 4;
  __threadfence_system();
  if (ring_doorbell)
    *reinterpret_cast<volatile std::uint64_t *>(doorbell) = position + 4;
  status[0] = 0;
}

// One link of a device-side chain. The host launches step 0 only; every later
// step is dispatched by the packet this kernel publishes. `position` must equal
// 4 + 4 * step, which turns a missed or duplicated dispatch into an error
// instead of a silent extra launch.
extern "C" __global__ void uka_r2_chain(
    std::uint64_t *ring, std::uint64_t ring_dwords, std::uint64_t *wptr,
    std::uint64_t ib_a, std::uint64_t ib_a_dwords, std::uint64_t ib_b,
    std::uint64_t ib_b_dwords, std::uint64_t *doorbell, std::uint64_t *status,
    std::uint64_t max_steps, const std::uint32_t *stop, std::uint64_t *steps,
    std::uint32_t *out, std::uint64_t *history, std::uint64_t *launches) {
  if (blockIdx.x || threadIdx.x)
    return;
  const std::uint64_t step = *steps;
  *steps = step + 1;
  status[0] = 0x1111111111111111ull;
  status[1] = step + 1;
  // Step 0 runs without a preceding A/B kernel, so it writes A itself. Later
  // steps read the output the A/B kernel wrote just before this one.
  if (step == 0) {
    out[0] = 0xa5a5a5a5u;
    if (launches)
      *launches += 1;
  }
  history[step] = out[0];
  const std::uint64_t position = *wptr;
  if (position != 4ull + 4ull * step) {
    status[0] = 0xeeeeeeeeeeeeeee0ull;
    __threadfence_system();
    return;
  }
  if (step + 1 >= max_steps || (stop && *stop)) {
    status[0] = 0xffffffffffffffffull;
    __threadfence_system();
    return;
  }
  const std::uint64_t index = position & (ring_dwords - 1);
  if (index + 4 > ring_dwords) {
    status[0] = 0xeeeeeeeeeeeeeee1ull;
    __threadfence_system();
    return;
  }
  const std::uint32_t next = std::uint32_t((step + 1) & 1ull);
  const std::uint64_t ib = next ? ib_b : ib_a;
  const std::uint64_t dwords = next ? ib_b_dwords : ib_a_dwords;
  volatile std::uint32_t *packet =
      reinterpret_cast<volatile std::uint32_t *>(ring) + index;
  packet[0] = 0xc0023f00u;
  packet[1] = std::uint32_t(ib & 0xffffffffull);
  packet[2] = std::uint32_t(ib >> 32);
  packet[3] = std::uint32_t(dwords) | (1u << 23);
  __threadfence_system();
  *wptr = position + 4;
  __threadfence_system();
  *reinterpret_cast<volatile std::uint64_t *>(doorbell) = position + 4;
}
