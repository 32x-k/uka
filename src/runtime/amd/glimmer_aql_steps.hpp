#pragma once
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include "../../glimmer/glimmer_feedback.hpp"

namespace uka::glimmer::gpu::chain {
struct Path {
    const hsa_kernel_dispatch_packet_t* list;
    uint32_t count;
};
// Owned by the submitting worker until both the bootstrap dispatch
// and a terminal packet have completed. Kernel arguments and packet
// templates are immutable. Only the scheduler decrements remaining.
struct Program {
    hsa_queue_t* queue;
    spec::Route* route;
    uint32_t remaining;
    uint32_t limit;
    uint32_t finished;
    Path paths[spec::stop + 1];
};
} // namespace uka::glimmer::gpu::chain
