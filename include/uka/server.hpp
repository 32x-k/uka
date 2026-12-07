#pragma once
#include "uka/engine.hpp"
#include "uka/server_format.hpp"
#include "uka/translate.hpp"

#include <string>

namespace uka {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "qwen3.8-flash-next";
    SamplingParams default_sampling{};
    int default_max_tokens = 2048;
    int max_batch_size = 1;
    ToolCallPromptFormat tool_call_format = ToolCallPromptFormat::LegacyJson;
    TranslateConfig translate{};
};

// Zero-dependency POSIX-socket OpenAI-compatible HTTP server
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions and /v1/completions (SSE stream + JSON + Multi-turn Prefix Cache)
int run_http_server(UkaEngine& engine, const ServerConfig& cfg);

} // namespace uka
