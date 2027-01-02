#pragma once
#include "uka/common_sampling.hpp"

#include <cstdint>
#include <string>

// OpenAI-compatible HTTP front end for the Muse Glimmer 1.5 runner.
namespace uka::glimmer {

struct GlimmerServerOptions {
    SamplingParams sampling;
    std::string host = "127.0.0.1";
    int port = 18080;
    std::string model_id = "muse-glimmer-1.5-30b-int4";
    std::string model_dir;
    std::string drafter_dir;
    std::string pclq_cache;
    std::string bf16_dir;
    bool pclq_dense = false;
    std::string tokenizer_path;
    int device = 0;
    int64_t max_seq = 32768;
    int64_t chunk = 0; // 0 = the model's ring slack
    int64_t draft_width = 0;
    bool adaptive_draft = false;
    std::string hcp; // empty: UKA_GLIMMER_HCP or off
    bool reuse_prefix = false; // Only for a single trusted client (timing leaks prompt matches).
};

// Loads the model, serves until SIGINT/SIGTERM, and returns 0 on a clean stop.
int run_glimmer_server(const GlimmerServerOptions& options);

} // namespace uka::glimmer
