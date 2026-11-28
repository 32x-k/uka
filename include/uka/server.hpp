#pragma once
#include "uka/engine.hpp"

#include <string>

namespace uka {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string model_id = "qwen3.8-flash-next";
    SamplingParams default_sampling{};
    int default_max_tokens = 2048;
};

// Zero-dependency POSIX-socket OpenAI-compatible HTTP server
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (SSE stream + JSON + Multi-turn Prefix Cache)
int run_http_server(UkaEngine& engine, const ServerConfig& cfg);

} // namespace uka
