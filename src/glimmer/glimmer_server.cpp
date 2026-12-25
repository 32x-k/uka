#include "uka/sampling_options.hpp"
#include "uka/glimmer_server.hpp"

#include "uka/glimmer_chat.hpp"
#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/glimmer_graph.hpp"
#include "uka/glimmer_loader.hpp"
#include "uka/glimmer_speculative_gpu.hpp"
#include "uka/glimmer_tokenizer.hpp"

#include "glimmer_hcp.hpp"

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
            if (text != nullptr && text->is_string()) out += text->string;
        } else if (type == "image" || type == "input_image" || type == "image_url") {
            error = "image inputs are not supported by this text runner";
            return false;
        } else if (type == "video" || type == "input_video" || type == "video_url") {
            error = "video inputs are not supported by this text runner";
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
    int64_t max_new = 256;
    bool stream = false;
    bool include_usage = false;
};

bool parse_tool_defs(const JsonValue* tools, const JsonValue* tool_choice,
                     std::vector<GlimmerToolDef>& out, std::string& error) {
    out.clear();
    if (tools == nullptr || tools->is_null()) return true;
    if (!tools->is_array()) {
        error = "tools must be an array";
        return false;
    }
    std::string only;
    bool none = false;
    if (tool_choice != nullptr) {
        if (tool_choice->is_string()) {
            if (tool_choice->string == "none") none = true;
            if (tool_choice->string == "required" || tool_choice->string == "auto") {
                // no filter
            }
        } else if (tool_choice->is_object()) {
            const JsonValue* function = tool_choice->find("function");
            if (function != nullptr) string_member(function, "name", only);
        }
    }
    if (none) return true;
    for (const JsonValue& tool : tools->array) {
        const JsonValue* function = tool.find("function");
        const JsonValue* definition = function != nullptr ? function : &tool;
        GlimmerToolDef def;
        if (!string_member(definition, "name", def.name) || def.name.empty()) {
            error = "each tool needs a function.name";
            return false;
        }
        if (!only.empty() && def.name != only) continue;
        string_member(definition, "description", def.description);
        const JsonValue* parameters = member(definition, "parameters");
        if (parameters != nullptr && !parameters->is_null()) {
            def.parameters_json = glimmer_json_dump(*parameters);
        }
        out.push_back(std::move(def));
    }
    return true;
}

bool parse_chat_request(const JsonValue& root, ChatRequest& out, std::string& error) {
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
                if (function == nullptr) continue;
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
        out.messages.push_back(std::move(parsed));
    }

    if (!parse_tool_defs(root.find("tools"), root.find("tool_choice"), out.tools, error)) {
        return false;
    }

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
    // Keep the strict Glimmer JSON reader for the message payload. Only copy
    // the three controls and template kwargs into the common request view.
    JsonVal controls;
    controls.type = JsonVal::Object;
    for (const auto& [key, value] : root.object) {
        if (key != "reasoning_effort" && key != "enable_thinking" &&
            key != "preserve_thinking" && key != "chat_template_kwargs") continue;
        auto text = glimmer_json_dump(value);
        JsonParser parser{text.data(), text.data()+text.size()};
        controls.obj_keys.push_back(key);
        if (!parser.parse_value(controls.obj_vals.emplace_back())) {
            error = "invalid reasoning controls";
            return false;
        }
    }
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
size_t valid_utf8_prefix(const std::string& text) {
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t len = 1;
        if ((c & 0x80) == 0) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > text.size()) break;
        bool valid = true;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            ++i;
            continue;
        }
        i += len;
    }
    return i;
}

class SseWriter {
public:
    SseWriter(int fd, std::string id, std::string model, std::vector<std::string> stops)
        : fd_(fd), id_(std::move(id)), model_(std::move(model)), stops_(std::move(stops)) {
        for (const std::string& stop : stops_) {
            max_stop_ = std::max(max_stop_, stop.size());
        }
    }

    bool ok() const { return ok_; }
    const std::string& raw() const { return raw_; }
    bool stop_hit() const { return stop_hit_; }

    void push_role() { send_chunk("{\"role\":\"assistant\"}", nullptr); }

    void push(int32_t token, const GlimmerTokenizer& tokenizer) {
        if (!ok_ || finished_) return;
        raw_ += tokenizer.decode_token(token, false);
        process(false);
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
        if (!finished_) process(true);
        const GlimmerAssistantOutput parsed = glimmer_parse_assistant(raw_);
        if (!parsed.tool_calls.empty()) {
            std::string delta = "{\"tool_calls\":[";
            for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                if (i != 0) delta += ",";
                delta += "{\"index\":" + std::to_string(i) + ",\"id\":" +
                         glimmer_json_escape(parsed.tool_calls[i].id) +
                         ",\"type\":\"function\",\"function\":{\"name\":" +
                         glimmer_json_escape(parsed.tool_calls[i].name) +
                         ",\"arguments\":" +
                         glimmer_json_escape(parsed.tool_calls[i].arguments) + "}}";
            }
            delta += "]}";
            send_chunk(delta, nullptr);
            send_chunk("{}", "tool_calls");
        } else {
            flush_visible(true);
            const char* reason = stop_hit_ ? "stop" : (length_limited ? "length" : "stop");
            send_chunk("{}", reason);
        }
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

    void emit_text(const std::string& text, bool reasoning) {
        if (text.empty() || !ok_) return;
        std::string delta = "{\"";
        delta += reasoning ? "reasoning_content" : "content";
        delta += "\":";
        delta += glimmer_json_escape(text);
        delta += "}";
        send_chunk(delta, nullptr);
    }

    void append_visible(const std::string& text) {
        visible_ += text;
        flush_visible(false);
    }

    void flush_visible(bool final) {
        if (!ok_ || stop_hit_) return;
        size_t limit = visible_.size();
        if (mode_ == Mode::kReasoning) {
            auto chunk = visible_.substr(emitted_);
            chunk.resize(valid_utf8_prefix(chunk));
            emit_text(chunk, true);
            emitted_ += chunk.size();
            return;
        }
        if (!final && max_stop_ > 1) {
            // Hold back enough bytes that a stop sequence spanning two chunks
            // is still detected before any of it is sent.
            limit = visible_.size() >= max_stop_ - 1 ? visible_.size() - (max_stop_ - 1) : 0;
        }
        size_t stop_at = std::string::npos;
        for (const std::string& stop : stops_) {
            if (stop.empty()) continue;
            const size_t at = visible_.find(stop);
            if (at != std::string::npos && at < stop_at) stop_at = at;
        }
        if (stop_at != std::string::npos) {
            limit = stop_at;
            stop_hit_ = true;
        }
        if (limit <= emitted_) return;
        std::string chunk = visible_.substr(emitted_, limit - emitted_);
        if (!final) {
            const size_t valid = valid_utf8_prefix(chunk);
            chunk.resize(valid);
            limit = emitted_ + valid;
        }
        if (chunk.empty()) return;
        emitted_ = limit;
        emit_text(chunk, mode_ == Mode::kReasoning);
    }

    void process(bool final) {
        while (ok_ && !finished_) {
            if (!header_done_) {
                std::string_view rest(raw_.data() + cursor_, raw_.size() - cursor_);
                if (rest.rfind("<|start|>", 0) == 0) {
                    cursor_ += std::strlen("<|start|>");
                    continue;
                }
                // The model sometimes omits <|start|> between segments, so
                // accept a bare "assistant" at the start of a header too.
                if (rest.rfind("assistant", 0) == 0) {
                    cursor_ += std::strlen("assistant");
                    continue;
                }
                if (rest.rfind("<|eot|>", 0) == 0 || rest.rfind("<|end_of_text|>", 0) == 0) {
                    finished_ = true;
                    return;
                }
                if (rest.rfind("<|eom|>", 0) == 0) {
                    cursor_ += std::strlen("<|eom|>");
                    continue;
                }
                size_t i = cursor_;
                while (i < raw_.size() && raw_[i] == ' ') ++i;
                const std::string_view after(raw_.data() + i, raw_.size() - i);
                if (after.rfind("to=", 0) == 0) {
                    const size_t marker = raw_.find("<|message|>", i);
                    if (marker == std::string::npos) {
                        if (final) {
                            // No header terminator: treat the rest as content.
                            mode_ = Mode::kContent;
                            header_done_ = true;
                            continue;
                        }
                        return;
                    }
                    recipient_ = raw_.substr(i + 3, marker - (i + 3));
                    while (!recipient_.empty() && recipient_.back() == ' ') {
                        recipient_.pop_back();
                    }
                    cursor_ = marker + std::strlen("<|message|>");
                    header_done_ = true;
                    if (recipient_ == "self") mode_ = Mode::kReasoning;
                    else if (recipient_ == "user" || recipient_ == "commentary") mode_ = Mode::kContent;
                    else mode_ = Mode::kTool;
                    continue;
                }
                if (!final && is_header_prefix(after)) {
                    return; // wait for more of the header
                }
                mode_ = Mode::kContent;
                header_done_ = true;
                continue;
            }

            if (mode_ == Mode::kTool) {
                const size_t term = find_terminator(cursor_);
                if (term == std::string::npos) {
                    if (!final) return;
                    cursor_ = raw_.size();
                    return;
                }
                const size_t length = terminator_length(term);
                cursor_ = term + length;
                header_done_ = false;
                mode_ = Mode::kContent;
                continue;
            }

            const size_t term = find_terminator(cursor_);
            if (term == std::string::npos) {
                append_visible(raw_.substr(cursor_));
                cursor_ = raw_.size();
                if (final) {
                    flush_visible(true);
                    finished_ = true;
                }
                return;
            }
            append_visible(raw_.substr(cursor_, term - cursor_));
            flush_visible(true);
            visible_.clear();
            emitted_ = 0;
            const size_t length = terminator_length(term);
            const std::string_view token(raw_.data() + term, length);
            cursor_ = term + length;
            header_done_ = false;
            if (token == "<|eot|>" || token == "<|end_of_text|>") {
                flush_visible(true);
                finished_ = true;
                return;
            }
            mode_ = Mode::kContent;
        }
    }

    static bool is_header_prefix(std::string_view rest) {
        if (rest.empty()) return true;
        constexpr std::string_view target = "to=";
        if (rest.size() > target.size()) return false;
        return target.substr(0, rest.size()) == rest;
    }

    size_t find_terminator(size_t from) const {
        size_t best = std::string::npos;
        for (const char* token : {"<|eot|>", "<|eom|>", "<|end_of_text|>"}) {
            const size_t at = raw_.find(token, from);
            if (at != std::string::npos && at < best) best = at;
        }
        return best;
    }

    size_t terminator_length(size_t at) const {
        for (const char* token : {"<|eot|>", "<|eom|>", "<|end_of_text|>"}) {
            if (raw_.compare(at, std::strlen(token), token) == 0) {
                return std::strlen(token);
            }
        }
        return 0;
    }

    enum class Mode { kContent, kReasoning, kTool };

    int fd_;
    std::string id_;
    std::string model_;
    std::vector<std::string> stops_;
    size_t max_stop_ = 0;
    std::string raw_;
    std::string usage_;
    size_t cursor_ = 0;
    bool header_done_ = false;
    Mode mode_ = Mode::kContent;
    std::string recipient_;
    std::string visible_;
    size_t emitted_ = 0;
    bool stop_hit_ = false;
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
    int64_t position = 0;
    for (int64_t offset = 0; offset < count; offset += server.chunk) {
        const int64_t rows = std::min(server.chunk, count - offset);
        const bool last = offset + rows >= count;
        const std::span<const int32_t> batch(prompt.data() + offset, static_cast<size_t>(rows));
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
    std::vector<float> logits(static_cast<size_t>(server.config.vocab), 0.0f);
    if (!prefill_plain(server, prompt, logits, error)) return false;
    sampling::Sampler sampler;
    sampler.reset(params, prompt);
    auto pick = [&] {
        return sampler.active() ? sampler.next(logits) : argmax(logits.data(), server.config.vocab);
    };
    int32_t next = pick();
    int64_t position = static_cast<int64_t>(prompt.size());
    for (int64_t step = 0; step < max_new; ++step) {
        if (next < 0) { error = "no eligible token"; return false; }
        generated.push_back(next);
        if (on_token) on_token(next);
        if (is_eos(next)) {
            stopped = true;
            break;
        }
        if (!gpu::forward_decode(*server.model, *server.cache, next, position, logits, error)) {
            return false;
        }
        server.hcp_adapter.observe({hcp::specialize::PlanPhase::Decode, 1,
                                    static_cast<uint32_t>(position + 1)});
        ++position;
        next = pick();
    }
    return true;
}

bool generate_speculative(Server& server, std::span<const int32_t> prompt, int64_t max_new,
                          const std::function<void(int32_t)>& on_token,
                          std::vector<int32_t>& generated, bool& stopped, std::string& error) {
    gpu::drafter_cache_truncate(*server.drafter_cache, 0);
    std::vector<int64_t> taps(server.drafter_config.target_layer_ids.begin(),
                              server.drafter_config.target_layer_ids.end());
    gpu::GpuSpecTarget target(*server.model, *server.cache, server.config, taps);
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
    JsonVal fields;
    fields.type = JsonVal::Object;
    for (const auto& [key, value] : root.object) {
        fields.obj_keys.push_back(key);
        auto& field = fields.obj_vals.emplace_back();
        if (value.is_number()) {
            field.type = JsonVal::Number;
            field.nval = value.number;
        }
    }
    if (!sampling::read_json(fields, params)) {
        send_json(fd, 400, "Bad Request", error_json("invalid sampling parameters"));
        return false;
    }
    ChatRequest parsed;
    if (!parse_chat_request(root, parsed, error)) {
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
    SseWriter writer(fd, id, server.options.model_id, parsed.stop);
    std::function<void(int32_t)> on_token;
    if (parsed.stream) {
        if (!send_sse_headers(fd)) return false;
        // Send the role delta before the first token.
        writer.push_role();
        on_token = [&](int32_t token) { writer.push(token, server.tokenizer); };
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
    const GlimmerAssistantOutput output = glimmer_parse_assistant(raw);
    std::string content = output.content;
    const auto boundary = reasoning::stop_boundary(content, 0, parsed.stop);
    const bool stop_hit = boundary.stopped;
    if (stop_hit) content.resize(boundary.visible);
    const bool length_limited =
        !stopped && static_cast<int64_t>(generated.size()) >= max_new && !stop_hit;
    const char* finish_reason = !output.tool_calls.empty()
                                    ? "tool_calls"
                                    : (length_limited ? "length" : "stop");

    std::string message = "{\"role\":\"assistant\",\"content\":";
    if (content.empty() && !output.tool_calls.empty()) message += "null";
    else message += glimmer_json_escape(content);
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
    if (!load_glimmer_weights(options.model_dir, server.config, server.weights, error, &stats)) {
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
            gpu::create_drafter_cache(server.drafter_config, server.capacity, error);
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
