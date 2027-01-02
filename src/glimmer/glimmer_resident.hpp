#pragma once

#include "glimmer_feedback.hpp"
#include "uka/glimmer_speculative_gpu.hpp"

namespace uka::glimmer::gpu::spec {

// Each row is a complete verify input and its target prediction. Only
// allocated for diagnostics. Normal replay needs just the next Route.
struct Record {
    int position = 0;
    int width = 0;
    int committed = 0;
    int input[16]{};
    int target[16]{};
};

struct Buffers {
    State* state = nullptr;
    int32_t* ids = nullptr;
    int32_t* eos = nullptr;
    int nends = 0;
    Record* trace = nullptr;
};

bool prepare(Model& model, std::span<const int64_t> layers, float*& residuals, std::string& error);
bool verify(Model& model, Cache& cache, std::span<const int64_t> layers, int n, Buffers buffers,
            std::string& error);

// Optional ROCr callback. The HIP and direct KFD workers link neither
// ROCr nor the queue publisher. In those workers only the 8-byte route
// crosses the device boundary between two verified rounds.
using Submit = hipError_t (*)(hipGraphExec_t*, Route*, uint32_t, uint32_t*);

bool decode(Model& model, Cache& cache, const GlimmerConfig& config, Drafter& drafter,
            DrafterCache& history, std::span<const int32_t> prompt, int64_t max_new, int64_t fixed,
            std::span<const int32_t> eos, SpeculativeResult& out, std::string& error,
            Submit submit);
} // namespace uka::glimmer::gpu::spec

#ifdef UKA_GLIMMER_AQL
extern "C" hipError_t uka_glimmer_submit_steps(hipGraphExec_t* graphs,
                                               uka::glimmer::gpu::spec::Route* route,
                                               uint32_t limit, uint32_t* executed);
#endif
