#include "uka/structured_output.hpp"
#include "uka/sampling_options.hpp"
#include "uka/glimmer_server.hpp"

#include "uka/glimmer_chat.hpp"
#include "uka/server_format.hpp"
#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/glimmer_graph.hpp"
#include "uka/glimmer_loader.hpp"
#include "uka/glimmer_speculative_gpu.hpp"
#include "uka/glimmer_tokenizer.hpp"

#include "glimmer_hcp.hpp"
#include "glimmer_prefix.hpp"

#include <hip/hip_runtime.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <functional>
#include <memory>
#include <span>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

namespace uka::glimmer {
namespace {

volatile sig_atomic_t g_stopping = 0;

void handle_signal(int) { g_stopping = 1; }

bool gpu_arch_present(const char* arch) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) return false;
    for (int index = 0; index < count; ++index) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, index) == hipSuccess &&
            std::strstr(prop.gcnArchName, arch) != nullptr) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------
struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& text) {
    return send_all(fd, text.data(), text.size());
}

bool send_response(int fd, int status, const char* reason, const char* content_type,
                   const std::string& body) {
    char header[512];
    const int n = std::snprintf(header, sizeof(header),
                                "HTTP/1.1 %d %s\r\n"
                                "Content-Type: %s\r\n"
                                "Content-Length: %zu\r\n"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Access-Control-Allow-Headers: *\r\n"
                                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                                "Connection: close\r\n\r\n",
                                status, reason, content_type, body.size());
    if (n <= 0) return false;
    return send_all(fd, header, static_cast<size_t>(n)) && send_str(fd, body);
}

bool send_json(int fd, int status, const char* reason, const std::string& body) {
    return send_response(fd, status, reason, "application/json; charset=utf-8", body);
}

bool send_sse_headers(int fd) {
    const char* header =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, header, std::strlen(header));
}

bool read_request(int fd, HttpRequest& request) {
    std::string raw;
    raw.reserve(8192);
    char buffer[8192];
    size_t header_end = std::string::npos;
    size_t content_length = 0;
    constexpr size_t kMaxBody = 64u << 20;
    while (true) {
        const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
        if (n <= 0) return false;
        raw.append(buffer, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string headers = raw.substr(0, header_end);
                for (char& ch : headers) {
                    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                const size_t at = headers.find("content-length:");
                if (at != std::string::npos) {
                    const char* cursor = raw.c_str() + at + std::strlen("content-length:");
                    while (*cursor == ' ' || *cursor == '\t') ++cursor;
                    content_length = static_cast<size_t>(std::strtoull(cursor, nullptr, 10));
                    if (content_length > kMaxBody) return false;
                }
            }
        }
        if (header_end != std::string::npos &&
            raw.size() >= header_end + 4 + content_length) {
            break;
        }
        if (raw.size() > kMaxBody) return false;
    }
    const size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    const std::string line = raw.substr(0, line_end);
    const size_t first = line.find(' ');
    if (first == std::string::npos) return false;
    const size_t second = line.find(' ', first + 1);
    if (second == std::string::npos) return false;
    request.method = line.substr(0, first);
    request.path = line.substr(first + 1, second - first - 1);
    const size_t query = request.path.find('?');
    if (query != std::string::npos) request.path.resize(query);
    request.body = raw.substr(header_end + 4, content_length);
    return true;
}

// ---------------------------------------------------------------------------
// JSON request helpers
// ---------------------------------------------------------------------------
const JsonValue* member(const JsonValue* object, const char* key) {
    return object == nullptr ? nullptr : object->find(key);
}

bool string_member(const JsonValue* object, const char* key, std::string& out) {
    const JsonValue* value = member(object, key);
    if (value == nullptr || !value->is_string()) return false;
    out = value->string;
    return true;
}

bool int_member(const JsonValue* object, const char* key, int64_t& out) {
    const JsonValue* value = member(object, key);
    if (value == nullptr || !value->is_number()) return false;
    out = value->is_integer ? value->integer : static_cast<int64_t>(value->number);
    return true;
}

bool bool_member(const JsonValue* object, const char* key, bool& out) {
    const JsonValue* value = member(object, key);
    if (value == nullptr || !value->is_bool()) return false;
    out = value->boolean;
    return true;
}

bool content_text(const JsonValue* content, std::string& out, std::string& error) {
    out.clear();
    if (content == nullptr || content->is_null()) return true;
    if (content->is_string()) {
        out = content->string;
        return true;
    }
    if (!content->is_array()) {
        error = "message content must be a string or an array of parts";
        return false;
    }
    for (const JsonValue& part : content->array) {
        std::string type = "text";
        const JsonValue* type_value = part.find("type");
        if (type_value != nullptr && type_value->is_string()) type = type_value->string;
        if (type == "text" || type == "input_text" || type == "output_text") {
            const JsonValue* text = part.find("text");
            if (!text || !text->is_string() || part.find("image_url") || part.find("video_url")) {
                error = "invalid text content part";
                return false;
            }
            out += text->string;
        } else if (type == "image" || type == "input_image" || type == "image_url") {
            error = "image inputs are not supported by this text runner";
            return false;
        } else if (type == "video" || type == "input_video" || type == "video_url") {
            error = "video inputs are not supported by this text runner";
            return false;
        } else {
            error = "unsupported content part";
            return false;
        }
    }
    return true;
}

struct ChatRequest {
    std::vector<GlimmerChatMessage> messages;
    std::vector<GlimmerToolDef> tools;
    std::vector<std::string> stop;
    GlimmerChatOptions chat;
    ToolPolicy policy;
    int64_t max_new = 256;
    bool stream = false;
    bool include_usage = false;
};

bool parse_chat_request(const JsonValue& root, const JsonVal& controls,
                        ChatRequest& out, std::string& error) {
    const JsonValue* messages = root.find("messages");
    if (messages == nullptr || !messages->is_array() || messages->array.empty()) {
        error = "messages must be a non-empty array";
        return false;
    }
    for (const JsonValue& message : messages->array) {
        GlimmerChatMessage parsed;
        if (!string_member(&message, "role", parsed.role) || parsed.role.empty()) {
            error = "each message needs a role";
            return false;
        }
        const JsonValue* content = message.find("content");
        if (!content_text(content, parsed.content, error)) return false;
        string_member(&message, "name", parsed.name);
        string_member(&message, "tool_call_id", parsed.tool_call_id);
        if (!string_member(&message, "reasoning_content", parsed.reasoning_content)) {
            string_member(&message, "reasoning", parsed.reasoning_content);
        }
        const JsonValue* calls = message.find("tool_calls");
        if (calls != nullptr && calls->is_array()) {
            for (const JsonValue& call : calls->array) {
                GlimmerToolCall tool_call;
                string_member(&call, "id", tool_call.id);
                const JsonValue* function = call.find("function");
                if (function == nullptr) function = &call;
                if (!string_member(function, "name", tool_call.name) ||
                    tool_call.name.empty()) {
                    error = "tool_calls[].function.name is required";
                    return false;
                }
                const JsonValue* arguments = function->find("arguments");
                if (arguments != nullptr) {
                    if (arguments->is_string()) tool_call.arguments = arguments->string;
                    else tool_call.arguments = glimmer_json_dump(*arguments);
                }
                if (tool_call.arguments.empty()) tool_call.arguments = "{}";
                parsed.tool_calls.push_back(std::move(tool_call));
            }
        }
        string_member(&message, "recipient", parsed.recipient);
        string_member(&message, "commentary", parsed.commentary);
        if (!glimmer_read_events(message, parsed, error)) return false;
        out.messages.push_back(std::move(parsed));
    }

    for (const auto& t : out.policy.selected.arr) {
        const auto& fn = ToolPolicy::function(t);
        auto& def = out.tools.emplace_back();
        def.name = fn.get("name")->sval;
        if (auto desc = fn.get("description")) def.description = desc->sval;
        if (auto params = fn.get("parameters")) def.parameters_json = json_template_python(*params);
    }
    out.chat.tool_instruction = out.policy.instruction();

    int64_t max_new = 256;
    if (!int_member(&root, "max_completion_tokens", max_new)) {
        int_member(&root, "max_tokens", max_new);
    }
    if (max_new <= 0) {
        error = "max_tokens must be positive";
        return false;
    }
    out.max_new = max_new;
    bool_member(&root, "stream", out.stream);
    if (auto opts = root.find("stream_options")) bool_member(opts, "include_usage", out.include_usage);

    const JsonValue* stop = root.find("stop");
    if (stop != nullptr) {
        if (stop->is_string()) {
            out.stop.push_back(stop->string);
        } else if (stop->is_array()) {
            for (const JsonValue& item : stop->array) {
                if (item.is_string()) out.stop.push_back(item.string);
            }
        }
    }

    if (auto kwargs = root.find("chat_template_kwargs"))
        string_member(kwargs, "current_date", out.chat.current_date);
    reasoning::Options request;
    return reasoning::parse(controls, request, error) &&
           glimmer_prepare(out.messages, request, out.chat, error);
}

std::string error_json(std::string_view message) {
    return "{\"error\":{\"message\":" + glimmer_json_escape(message) +
           ",\"type\":\"invalid_request_error\",\"code\":null}}";
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------
class SseWriter {
public:
    SseWriter(int fd, std::string id, std::string model, const ChatRequest& request)
        : fd_(fd), id_(std::move(id)), model_(std::move(model)),
          parser_(request.policy, request.stop), required_(request.policy.required) {}

    bool ok() const { return ok_; }

    void push_role() { send_chunk("{\"role\":\"assistant\"}", nullptr); }

    void push_json(std::string piece) {
        json_pending_ += piece;
        const size_t n = utf8_complete_prefix_len(json_pending_);
        if (!n) return;
        send_chunk("{\"content\":" + glimmer_json_escape(json_pending_.substr(0, n)) + "}", nullptr);
        json_pending_.erase(0, n);
    }

    void push(int32_t token, const GlimmerTokenizer& tokenizer) {
        if (!ok_ || finished_) return;
        parser_.feed(tokenizer.decode_token(token, false));
        drain();
    }

    void finish_with_error(const std::string& message) {
        if (!ok_) return;
        send_raw("data: " + error_json(message) + "\n\n");
        send_raw("data: [DONE]\n\n");
        finished_ = true;
    }

    // `length_limited` means max_new was reached without a stop token.
    void finish(bool length_limited, std::string usage) {
        usage_ = std::move(usage);
        if (!ok_) return;
        parser_.feed({}, true);
        drain();
        const auto& output = parser_.output();
        if (required_ && output.tool_calls.empty()) {
            finish_with_error("model did not produce the required tool call");
            return;
        }
        send_chunk("{}", !output.tool_calls.empty() ? "tool_calls" :
                   (length_limited && !output.stop_hit ? "length" : "stop"));
        send_raw("data: [DONE]\n\n");
        finished_ = true;
    }

private:
    void send_raw(const std::string& text) {
        if (ok_ && !send_str(fd_, text)) ok_ = false;
    }

    void send_chunk(const std::string& delta, const char* finish_reason) {
        if (!ok_) return;
        std::string chunk = "data: {\"id\":" + glimmer_json_escape(id_) +
                            ",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created_) + ",\"model\":" +
                            glimmer_json_escape(model_) + ",\"choices\":[{\"index\":0,\"delta\":" +
                            delta + ",\"finish_reason\":";
        if (finish_reason == nullptr) chunk += "null";
        else chunk += glimmer_json_escape(finish_reason);
        chunk += "}]";
        if (finish_reason && !usage_.empty()) chunk += ",\"usage\":" + usage_;
        chunk += "}\n\n";
        send_raw(chunk);
    }

    void drain() {
        for (const auto& delta : cursor_.drain(parser_.output())) send_chunk(delta, nullptr);
    }

    int fd_;
    std::string id_;
    std::string model_;
    GlimmerParser parser_;
    GlimmerStreamCursor cursor_;
    bool required_;
    std::string json_pending_;
    std::string usage_;
    bool finished_ = false;
    bool ok_ = true;
    int64_t created_ = static_cast<int64_t>(std::time(nullptr));
};

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------
struct Server {
    GlimmerServerOptions options;
    GlimmerConfig config;
    GlimmerWeights weights;
    DrafterConfig drafter_config;
    DrafterWeights drafter_weights;
    GlimmerTokenizer tokenizer;
    gpu::Model* model = nullptr;
    gpu::Cache* cache = nullptr;
    gpu::Drafter* drafter = nullptr;
    gpu::DrafterCache* drafter_cache = nullptr;
    bool have_drafter = false;
    int64_t chunk = 0;
    int64_t capacity = 0;
    hcp::Adapter hcp_adapter;
    GlimmerPrefix prefix;
};

int32_t argmax(const float* values, int64_t count) {
    int64_t best = 0;
    for (int64_t i = 1; i < count; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return static_cast<int32_t>(best);
}

bool is_eos(int32_t token) { return token == 200001 || token == 200008; }

bool prefill_plain(Server& server, std::span<const int32_t> prompt, std::vector<float>& logits,
                   std::string& error) {
    const int64_t count = static_cast<int64_t>(prompt.size());
    int64_t position = server.options.reuse_prefix
        ? server.prefix.take(prompt, server.chunk, server.config) : 0;
    logits.resize(static_cast<size_t>(server.config.vocab));
    while (position < count) {
        const int64_t rows = std::min(server.chunk, count - position);
        const bool last = position + rows >= count;
        const auto batch = prompt.subspan(position, rows);
        const std::span<float> out_logits =
            last ? std::span<float>(logits.data(), logits.size()) : std::span<float>();
        if (!gpu::forward(*server.model, *server.cache, batch, position, last ? 1 : -1,
                          out_logits, error)) {
            return false;
        }
        server.hcp_adapter.observe({hcp::specialize::PlanPhase::Prefill,
                                    static_cast<uint32_t>(rows),
                                    static_cast<uint32_t>(position + rows)});
        position += rows;
    }
    return true;
}

bool generate_plain(Server& server, const SamplingParams& params, std::span<const int32_t> prompt, int64_t max_new,
                    const std::function<void(int32_t)>& on_token,
                    std::vector<int32_t>& generated, bool& stopped, std::string& error) {
    std::vector<float> logits;
    auto& first = server.options.reuse_prefix ? server.prefix.logits : logits;
    if (!prefill_plain(server, prompt, first, error)) return false;
    sampling::Sampler sampler;
    sampler.reset(params, prompt);
    auto pick = [&](const std::vector<float>& row) {
        return sampler.active() ? sampler.next(row) : argmax(row.data(), server.config.vocab);
    };
    int32_t next = pick(first);
    int64_t position = static_cast<int64_t>(prompt.size());
    for (int64_t step = 0; step < max_new; ++step) {
        if (next < 0) { error = "no eligible token"; return false; }
        generated.push_back(next);
        if (on_token) on_token(next);
        if (is_eos(next)) {
            stopped = true;
            break;
        }
        // The last token already went to the client. There is no consumer for
        // another logits row or sampler step once this request hits its limit.
        if (step + 1 == max_new) break;
        if (logits.empty()) logits.resize(first.size());
        if (!gpu::forward_decode(*server.model, *server.cache, next, position, logits, error)) {
            return false;
        }
        server.hcp_adapter.observe({hcp::specialize::PlanPhase::Decode, 1,
                                    static_cast<uint32_t>(position + 1)});
        ++position;
        next = pick(logits);
    }
    if (server.options.reuse_prefix) server.prefix.remember(prompt, position);
    return true;
}

bool generate_speculative(Server& server, std::span<const int32_t> prompt, int64_t max_new,
                          const std::function<void(int32_t)>& on_token,
                          std::vector<int32_t>& generated, bool& stopped, std::string& error) {
    server.prefix.clear();
    gpu::drafter_cache_truncate(*server.drafter_cache, 0);
    std::vector<int64_t> taps(server.drafter_config.target_layer_ids.begin(),
                              server.drafter_config.target_layer_ids.end());
    gpu::GpuSpecTarget target(*server.model, *server.cache, server.config, taps, server.chunk);
    gpu::GpuSpecDrafter spec_drafter(*server.drafter, *server.drafter_cache, *server.model,
                                     server.drafter_config);
    SpeculativeResult result;
    const std::vector<int32_t> eos{200001, 200008};
    std::unique_ptr<hcp::TxTarget> tx_target;
    SpecTarget* spec_target = &target;
    if (server.hcp_adapter.active()) {
        tx_target = std::make_unique<hcp::TxTarget>(target, server.hcp_adapter, server.config, 0,
                                                    server.capacity);
        spec_target = tx_target.get();
    }
    bool ok = false;
    if (server.options.adaptive_draft) {
        AdaptiveDraftWidth policy;
        ok = speculative_greedy_adaptive(*spec_target, spec_drafter, prompt, max_new, policy, eos,
                                         result, error, on_token);
    } else {
        ok = speculative_greedy(*spec_target, spec_drafter, prompt, max_new,
                                server.options.draft_width, eos, result, error, on_token);
    }
    if (!ok) return false;
    generated = std::move(result.tokens);
    stopped = result.stopped_on_eos;
    return true;
}

std::string make_completion_id() {
    static uint64_t counter = 0;
    ++counter;
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "chatcmpl-%lld-%llx",
                  static_cast<long long>(std::time(nullptr)),
                  static_cast<unsigned long long>(counter * 0x9E3779B97F4A7C15ull));
    return std::string(buffer);
}

std::string tool_calls_json(const std::vector<GlimmerToolCall>& calls) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i != 0) out += ",";
        out += "{\"id\":" + glimmer_json_escape(calls[i].id) +
               ",\"type\":\"function\",\"function\":{\"name\":" +
               glimmer_json_escape(calls[i].name) + ",\"arguments\":" +
               glimmer_json_escape(calls[i].arguments) + "}}";
    }
    out += "]";
    return out;
}

bool run_request(Server& server, int fd, const HttpRequest& request) {
    JsonValue root;
    std::string error;
    JsonLimits limits;
    limits.max_string_bytes = 32u << 20;
    limits.max_values = 8u << 20;
    if (!parse_json(request.body, root, error, limits)) {
        send_json(fd, 400, "Bad Request", error_json(error));
        return false;
    }
    if (!root.is_object()) {
        send_json(fd, 400, "Bad Request", error_json("request body must be an object"));
        return false;
    }
    SamplingParams params = server.options.sampling;
    // Keep strict Glimmer JSON validation above. Reuse the common request
    // view for sampling, tool policy and reasoning.
    JsonVal controls;
    if (!parse_json_document(request.body, controls)) {
        send_json(fd, 400, "Bad Request", error_json("invalid request controls"));
        return false;
    }
    if (!sampling::read_json(controls, params)) {
        send_json(fd, 400, "Bad Request", error_json("invalid sampling parameters"));
        return false;
    }
    std::unique_ptr<structured::Grammar> grammar;
    if (!structured::parse(controls, grammar, error, request.body)) {
        send_json(fd, 400, "Bad Request", error_json(error));
        return false;
    }
    if (grammar) {
        grammar->bind(server.config.vocab, server.tokenizer.eos_id(), [&](int32_t id) {
            return server.tokenizer.decode_token(id);
        });
        params.grammar = grammar.get();
    }
    ChatRequest parsed;
    if (!parsed.policy.parse(controls, error) || !parse_chat_request(root, controls, parsed, error)) {
        send_json(fd, 400, "Bad Request", error_json(error));
        return false;
    }

    const std::string prompt_text = glimmer_render_chat(parsed.messages, parsed.tools, parsed.chat);
    std::vector<int32_t> prompt = server.tokenizer.encode(prompt_text);
    if (prompt.empty()) {
        send_json(fd, 400, "Bad Request", error_json("the rendered prompt is empty"));
        return false;
    }
    int64_t max_new = parsed.max_new;
    const int64_t room = server.capacity - static_cast<int64_t>(prompt.size()) - 1;
    if (room <= 0) {
        send_json(fd, 400, "Bad Request",
                  error_json("prompt does not fit --max-seq (" +
                             std::to_string(server.capacity) + " tokens)"));
        return false;
    }
    if (max_new > room) max_new = room;
    if (max_new <= 0) {
        send_json(fd, 400, "Bad Request", error_json("no room left for a completion"));
        return false;
    }

    const std::string id = make_completion_id();
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    std::vector<int32_t> generated;
    bool stopped = false;
    SseWriter writer(fd, id, server.options.model_id, parsed);
    std::function<void(int32_t)> on_token;
    if (parsed.stream) {
        if (!send_sse_headers(fd)) return false;
        // Send the role delta before the first token.
        writer.push_role();
        if (grammar) on_token = [&](int32_t token) { writer.push_json(server.tokenizer.decode_token(token)); };
        else on_token = [&](int32_t token) { writer.push(token, server.tokenizer); };
    }

    bool ok = false;
    if (params.plain_argmax() && server.have_drafter && (server.options.adaptive_draft || server.options.draft_width > 0)) {
        ok = generate_speculative(server, prompt, max_new, on_token, generated, stopped, error);
    } else {
        ok = generate_plain(server, params, prompt, max_new, on_token, generated, stopped, error);
    }
    if (!ok) {
        if (parsed.stream) {
            writer.finish_with_error(error);
        } else {
            send_json(fd, 500, "Internal Server Error", error_json(error));
        }
        return false;
    }

    // Exclude the terminal control ID consistently with Nano and Qwen.
    const size_t completion_tokens = generated.size() -
        size_t(!generated.empty() && is_eos(generated.back()));
    if (parsed.stream) {
        writer.finish(!stopped && static_cast<int64_t>(generated.size()) >= max_new,
                      parsed.include_usage ? reasoning::usage(prompt.size(), completion_tokens) : "");
        return writer.ok();
    }

    const std::string raw = server.tokenizer.decode(generated, false);
    GlimmerParser parser(parsed.policy, parsed.stop);
    GlimmerAssistantOutput output;
    if (grammar) output.content = server.tokenizer.decode(generated);
    else {
        parser.feed(raw, true);
        output = parser.output();
    }
    if (parsed.policy.required && output.tool_calls.empty()) {
        send_json(fd, 500, "Internal Server Error", error_json("model did not produce the required tool call"));
        return false;
    }
    const auto& content = output.content;
    const bool length_limited =
        !stopped && static_cast<int64_t>(generated.size()) >= max_new && !output.stop_hit;
    const char* finish_reason = !output.tool_calls.empty()
                                    ? "tool_calls"
                                    : (length_limited ? "length" : "stop");

    std::string message = "{\"role\":\"assistant\",\"content\":";
    if (content.empty() && !output.tool_calls.empty()) message += "null";
    else message += glimmer_json_escape(content);
    if (!output.events.empty()) message += ",\"events\":" + glimmer_events_json(output.events);
    if (!output.commentary.empty()) message += ",\"commentary\":" + glimmer_json_escape(output.commentary);
    if (!output.reasoning.empty()) {
        message += ",\"reasoning_content\":" + glimmer_json_escape(output.reasoning);
    }
    if (!output.tool_calls.empty()) {
        message += ",\"tool_calls\":" + tool_calls_json(output.tool_calls);
    }
    message += "}";
    std::string body = "{\"id\":" + glimmer_json_escape(id) +
                       ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                       ",\"model\":" + glimmer_json_escape(server.options.model_id) +
                       ",\"choices\":[{\"index\":0,\"message\":" + message +
                       ",\"finish_reason\":" + glimmer_json_escape(finish_reason) +
                       "}],\"usage\":" + reasoning::usage(prompt.size(), completion_tokens) + "}";
    return send_json(fd, 200, "OK", body);
}

bool handle_client(Server& server, int fd) {
    HttpRequest request;
    if (!read_request(fd, request)) return false;
    if (request.method == "OPTIONS") {
        return send_response(fd, 204, "No Content", "text/plain", "");
    }
    if (request.method == "GET" && request.path == "/v1/models") {
        const int64_t created = static_cast<int64_t>(std::time(nullptr));
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" +
                           glimmer_json_escape(server.options.model_id) +
                           ",\"object\":\"model\",\"created\":" + std::to_string(created) +
                           ",\"owned_by\":\"local\"," + reasoning::metadata(reasoning::glimmer) + "}]}";
        return send_json(fd, 200, "OK", body);
    }
    if (request.method == "GET" && (request.path == "/health" || request.path == "/v1/health")) {
        return send_json(fd, 200, "OK", "{\"status\":\"ok\"}");
    }
    if (request.method == "POST" && request.path == "/v1/chat/completions") {
        return run_request(server, fd, request);
    }
    return send_json(fd, 404, "Not Found", error_json("unknown endpoint"));
}

} // namespace

int run_glimmer_server(const GlimmerServerOptions& options) {
    Server server;
    server.options = options;
    if (options.model_dir.empty()) {
        std::printf("error: --serve needs --model\n");
        return 2;
    }
    if (options.max_seq <= 0) {
        std::printf("error: --max-seq must be positive\n");
        return 2;
    }
    if (options.drafter_dir.empty() &&
        (options.adaptive_draft || options.draft_width > 0)) {
        std::printf("error: speculative serving needs --drafter\n");
        return 2;
    }

    std::string error;
    if (!load_glimmer_config(options.model_dir, server.config, error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    GlimmerLoadStats stats;
    if (!load_glimmer_weights(options.model_dir, server.config, server.weights, error, &stats,
                              options.pclq_cache, options.bf16_dir)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    if (!server.weights.validate(error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    const std::string tokenizer_path = options.tokenizer_path.empty()
                                           ? options.model_dir + "/tokenizer.json"
                                           : options.tokenizer_path;
    if (!server.tokenizer.load(tokenizer_path, error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }

    if (!options.drafter_dir.empty()) {
        if (!load_drafter_config(options.drafter_dir, server.drafter_config, error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        DrafterLoadStats drafter_stats;
        if (!load_drafter_weights(options.drafter_dir, server.drafter_config,
                                  server.drafter_weights, error, &drafter_stats)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        if (!server.drafter_weights.validate(error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        if (server.drafter_config.hidden != server.config.hidden ||
            server.drafter_config.vocab != server.config.vocab) {
            std::printf("error: the drafter does not match the target hidden/vocab\n");
            return 1;
        }
        server.have_drafter = true;
    }

    if (hipSetDevice(options.device) != hipSuccess) {
        std::printf("error: cannot select HIP device %d\n", options.device);
        return 1;
    }
    const char* hcp_env = std::getenv("UKA_GLIMMER_HCP");
    const auto hcp_mode = nano::hcp::resolve_mode(
        options.hcp.empty() ? std::nullopt : std::optional<std::string_view>(options.hcp),
        hcp_env ? std::optional<std::string_view>(hcp_env) : std::nullopt);
    if (!hcp_mode) {
        std::printf("error: --hcp must be off, probe, dispatch or auto\n");
        return 2;
    }
    const bool r9700_present = gpu_arch_present("gfx1201");
    const bool igpu_present = gpu_arch_present("gfx1151");
    server.capacity = options.max_seq;
    server.weights.pclq_dense = options.pclq_dense;
    if (!gpu::check_pclq_memory(server.weights, server.capacity, server.have_drafter,
                                r9700_present, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    server.hcp_adapter = hcp::Adapter(*hcp_mode, server.config, r9700_present, igpu_present,
                                      static_cast<uint64_t>(server.capacity));
    server.hcp_adapter.validate_weights(server.weights,
                                        r9700_present ? hcp::Device::R9700
                                                      : hcp::Device::Igpu);
    if (*hcp_mode != nano::hcp::Mode::Off) {
        std::printf("hcp: %s (%llu matrices, %.2f GiB packed)\n",
                    server.hcp_adapter.status().c_str(),
                    static_cast<unsigned long long>(server.hcp_adapter.matrices()),
                    static_cast<double>(server.hcp_adapter.payload_bytes()) /
                        (1024.0 * 1024.0 * 1024.0));
    }
    server.model = gpu::create_model(server.weights, error);
    if (server.model == nullptr) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    server.cache = gpu::create_cache(server.config, server.capacity, error);
    if (server.cache == nullptr) {
        std::printf("error: %s\n", error.c_str());
        gpu::destroy_model(server.model);
        return 1;
    }
    server.chunk = options.chunk > 0 ? std::min(options.chunk, server.config.slack_rows)
                                     : server.config.slack_rows;
    if (server.have_drafter) {
        server.drafter = gpu::create_drafter(server.drafter_weights, error);
        if (server.drafter == nullptr) {
            std::printf("error: %s\n", error.c_str());
            gpu::destroy_cache(server.cache);
            gpu::destroy_model(server.model);
            return 1;
        }
        server.drafter_cache =
            gpu::create_drafter_cache(server.drafter_config, server.capacity, error,
                                      !server.weights.pclq_cache.empty());
        if (server.drafter_cache == nullptr) {
            std::printf("error: %s\n", error.c_str());
            gpu::destroy_drafter(server.drafter);
            gpu::destroy_cache(server.cache);
            gpu::destroy_model(server.model);
            return 1;
        }
    }

    const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::printf("error: cannot create a socket\n");
        return 1;
    }
    int one = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(options.port));
    if (::inet_pton(AF_INET, options.host.c_str(), &address.sin_addr) != 1) {
        std::printf("error: invalid --serve host %s\n", options.host.c_str());
        ::close(listen_fd);
        return 2;
    }
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        std::printf("error: cannot bind %s:%d: %s\n", options.host.c_str(), options.port,
                    std::strerror(errno));
        ::close(listen_fd);
        return 1;
    }
    if (::listen(listen_fd, 16) != 0) {
        std::printf("error: cannot listen: %s\n", std::strerror(errno));
        ::close(listen_fd);
        return 1;
    }

    // No SA_RESTART: the accept loop must see EINTR so SIGINT can stop an idle
    // server. (glibc's signal() sets SA_RESTART, which would hide it.)
    struct sigaction action {};
    action.sa_handler = handle_signal;
    ::sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    ::sigaction(SIGINT, &action, nullptr);
    ::sigaction(SIGTERM, &action, nullptr);
    ::signal(SIGPIPE, SIG_IGN);

    std::printf("serving http://%s:%d model=%s max_seq=%lld draft=%s\n", options.host.c_str(),
                options.port, options.model_id.c_str(),
                static_cast<long long>(server.capacity),
                server.have_drafter
                    ? (options.adaptive_draft ? "auto"
                                              : std::to_string(options.draft_width).c_str())
                    : "off");
    std::fflush(stdout);

    while (!g_stopping) {
        sockaddr_in peer{};
        socklen_t peer_length = sizeof(peer);
        const int client = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_length);
        if (client < 0) {
            if (errno == EINTR) continue;
            if (g_stopping) break;
            continue;
        }
        timeval timeout{};
        timeout.tv_sec = 60;
        ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        ::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        (void)handle_client(server, client);
        ::close(client);
    }

    ::close(listen_fd);
    if (server.drafter_cache != nullptr) gpu::destroy_drafter_cache(server.drafter_cache);
    if (server.drafter != nullptr) gpu::destroy_drafter(server.drafter);
    if (server.cache != nullptr) gpu::destroy_cache(server.cache);
    if (server.model != nullptr) gpu::destroy_model(server.model);
    if (*hcp_mode != nano::hcp::Mode::Off) {
        std::printf("hcp: %s\n", server.hcp_adapter.summary().c_str());
    }
    std::printf("server stopped\n");
    return 0;
}

} // namespace uka::glimmer
