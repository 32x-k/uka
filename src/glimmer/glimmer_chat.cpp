#include "uka/glimmer_chat.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

namespace uka::glimmer {
namespace {

constexpr std::string_view kBos = "<|begin_of_text|>";
constexpr std::string_view kStart = "<|start|>";
constexpr std::string_view kMessage = "<|message|>";
constexpr std::string_view kEot = "<|eot|>";
constexpr std::string_view kEom = "<|eom|>";

std::string trim_copy(std::string_view text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return std::string(text.substr(begin, end - begin));
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

std::string escape_text(std::string_view text) {
    std::string out(text);
    replace_all(out, "<|", "< |");
    replace_all(out, "<image>", "< image>");
    replace_all(out, "<video>", "< video>");
    return out;
}

std::string escape_header(std::string_view text) {
    std::string out = escape_text(text);
    for (char& ch : out) {
        if (ch == '\r' || ch == '\n') ch = ' ';
    }
    return out;
}

std::string escape_attr(std::string_view text) {
    std::string out = escape_header(text);
    replace_all(out, "&", "&amp;");
    replace_all(out, "\"", "&quot;");
    replace_all(out, "'", "&#39;");
    replace_all(out, "<", "&lt;");
    replace_all(out, ">", "&gt;");
    return out;
}

std::string unescape_attr(std::string text) {
    replace_all(text, "&quot;", "\"");
    replace_all(text, "&#39;", "'");
    replace_all(text, "&lt;", "<");
    replace_all(text, "&gt;", ">");
    replace_all(text, "&amp;", "&");
    return text;
}

std::string today_string() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02d", local.tm_year + 1900,
                  local.tm_mon + 1, local.tm_mday);
    return std::string(buffer);
}

std::string value_to_text(const JsonValue& value) {
    switch (value.type) {
        case JsonValue::Type::kNull:
            return "null";
        case JsonValue::Type::kBool:
            return value.boolean ? "true" : "false";
        case JsonValue::Type::kNumber:
            return glimmer_json_dump(value);
        case JsonValue::Type::kString:
            return value.string;
        default:
            return glimmer_json_dump(value);
    }
}

std::string render_atem(const GlimmerToolCall& call) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
    out += escape_attr(call.name);
    out += "\">\n";
    JsonValue args;
    std::string error;
    const bool parsed =
        !call.arguments.empty() && parse_json(call.arguments, args, error) && args.is_object();
    if (parsed) {
        for (const auto& entry : args.object) {
            out += "<atem:parameter name=\"";
            out += escape_attr(entry.first);
            out += "\">";
            out += escape_text(value_to_text(entry.second));
            out += "</atem:parameter>\n";
        }
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string fn_line(const GlimmerToolDef& tool) {
    std::string parameters = tool.parameters_json;
    if (parameters.empty()) {
        parameters = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    }
    std::string out = "\n{\"name\": ";
    out += glimmer_json_escape(tool.name);
    out += ", \"description\": ";
    out += glimmer_json_escape(tool.description);
    out += ", \"parameters\": ";
    out += parameters;
    out += "}";
    return out;
}

std::string render_tool_defs(const std::vector<GlimmerToolDef>& tools) {
    std::string out =
        "In this environment you have access to a set of tools you can use to answer the "
        "user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the "
        "following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should "
        "use JSON format. Note that spaces for string values are not stripped. The output is not "
        "expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n";
    out += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}";
    out += "\n// Function schemas";
    for (const GlimmerToolDef& tool : tools) out += fn_line(tool);
    out +=
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool "
        "calls, emit each call as its own message (one tool call per message) in consecutive "
        "messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as "
        "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
        "that can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in "
        "parallel, emit them across separate messages in the same assistant turn, one per "
        "message.";
    return out;
}

std::string render_valid_recipients(const std::vector<GlimmerToolDef>& tools) {
    std::string out =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue "
        "working, including messages sent to the user before or between tool calls.\n";
    std::vector<std::string> recipients{"\"self\"", "\"commentary\""};
    if (!tools.empty()) {
        recipients.push_back("\"[func_name] (e.g., " + escape_header(tools.front().name) + ")\"");
        std::vector<std::string> names;
        for (const GlimmerToolDef& tool : tools) names.push_back(tool.name);
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const std::string& name : names) recipients.push_back("\"" + escape_header(name) + "\"");
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out +=
        "- \"user\": messages that end the assistant turn, such as a completed response or "
        "clarification question that waits for the user's reply; do not use for pre-tool updates "
        "or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i != 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

std::string find_tool_name(const std::vector<GlimmerChatMessage>& messages,
                           std::string_view tool_call_id) {
    if (tool_call_id.empty()) return std::string();
    for (const GlimmerChatMessage& message : messages) {
        for (const GlimmerToolCall& call : message.tool_calls) {
            if (call.id == tool_call_id) return call.name;
        }
    }
    return std::string();
}

std::string extract_attr(std::string_view tag, std::string_view name) {
    const std::string key = std::string(name) + "=\"";
    size_t pos = tag.find(key);
    if (pos == std::string_view::npos) return std::string();
    pos += key.size();
    const size_t end = tag.find('"', pos);
    if (end == std::string_view::npos) return std::string();
    return unescape_attr(std::string(tag.substr(pos, end - pos)));
}

bool looks_like_number(std::string_view text) {
    if (text.empty()) return false;
    char* end = nullptr;
    const std::string copy(text);
    std::strtod(copy.c_str(), &end);
    return end != nullptr && *end == '\0';
}

std::string parameter_value_to_json(std::string_view raw) {
    std::string value(raw);
    while (!value.empty() && (value.front() == '\n' || value.front() == '\r')) {
        value.erase(value.begin());
    }
    const std::string trimmed = trim_copy(value);
    if (trimmed.empty()) return "\"\"";
    if (trimmed.front() == '{' || trimmed.front() == '[') {
        JsonValue parsed;
        std::string error;
        if (parse_json(trimmed, parsed, error)) return glimmer_json_dump(parsed);
    }
    if (trimmed == "true" || trimmed == "false" || trimmed == "null") return trimmed;
    if (looks_like_number(trimmed)) return trimmed;
    return glimmer_json_escape(value);
}

std::string make_call_id(size_t index) {
    static std::atomic<uint32_t> counter{0};
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "call_%zu_%08x", index, ++counter * 2654435761u);
    return std::string(buffer);
}

void parse_atem_calls(std::string_view body, std::string_view fallback_name,
                      std::vector<GlimmerToolCall>& calls) {
    size_t pos = 0;
    while ((pos = body.find("<atem:function_calls>", pos)) != std::string_view::npos) {
        const size_t block_end = body.find("</atem:function_calls>", pos);
        if (block_end == std::string_view::npos) return;
        const size_t block_limit = block_end;
        size_t invoke = pos + std::strlen("<atem:function_calls>");
        while (invoke < block_limit &&
               (invoke = body.find("<atem:invoke", invoke)) != std::string_view::npos &&
               invoke < block_limit) {
            const size_t tag_end = body.find('>', invoke);
            if (tag_end == std::string_view::npos || tag_end > block_limit) break;
            const std::string_view tag = body.substr(invoke, tag_end - invoke + 1);
            std::string name = extract_attr(tag, "name");
            if (name.empty()) name = std::string(fallback_name);
            size_t invoke_end = body.find("</atem:invoke>", tag_end);
            if (invoke_end == std::string_view::npos || invoke_end > block_limit) {
                return;
            }
            const std::string_view invoke_body =
                body.substr(tag_end + 1, invoke_end - (tag_end + 1));
            std::string args = "{";
            bool first = true;
            size_t param = 0;
            while ((param = invoke_body.find("<atem:parameter", param)) !=
                   std::string_view::npos) {
                const size_t param_tag_end = invoke_body.find('>', param);
                if (param_tag_end == std::string_view::npos) return;
                const std::string_view param_tag =
                    invoke_body.substr(param, param_tag_end - param + 1);
                const std::string param_name = extract_attr(param_tag, "name");
                const size_t param_close =
                    invoke_body.find("</atem:parameter>", param_tag_end);
                if (param_close == std::string_view::npos || param_name.empty()) return;
                const std::string_view param_value =
                    invoke_body.substr(param_tag_end + 1,
                                       param_close - (param_tag_end + 1));
                if (!first) args += ", ";
                args += glimmer_json_escape(param_name);
                args += ": ";
                args += parameter_value_to_json(param_value);
                first = false;
                param = param_close + std::strlen("</atem:parameter>");
            }
            args += "}";
            GlimmerToolCall call;

            call.name = name;
            call.arguments = args;
            calls.push_back(std::move(call));
            invoke = invoke_end + std::strlen("</atem:invoke>");
        }
        pos = block_end + std::strlen("</atem:function_calls>");
    }
}

} // namespace

std::string glimmer_json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    static const char* kHex = "0123456789abcdef";
    for (const char raw : text) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[ch >> 4]);
                    out.push_back(kHex[ch & 0xF]);
                } else {
                    out.push_back(raw);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string glimmer_json_dump(const JsonValue& value) {
    switch (value.type) {
        case JsonValue::Type::kNull:
            return "null";
        case JsonValue::Type::kBool:
            return value.boolean ? "true" : "false";
        case JsonValue::Type::kNumber: {
            if (value.is_integer) return std::to_string(value.integer);
            if (!std::isfinite(value.number)) return "null";
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%.17g", value.number);
            return std::string(buffer);
        }
        case JsonValue::Type::kString:
            return glimmer_json_escape(value.string);
        case JsonValue::Type::kArray: {
            std::string out = "[";
            for (size_t i = 0; i < value.array.size(); ++i) {
                if (i != 0) out += ", ";
                out += glimmer_json_dump(value.array[i]);
            }
            out += "]";
            return out;
        }
        case JsonValue::Type::kObject: {
            std::string out = "{";
            for (size_t i = 0; i < value.object.size(); ++i) {
                if (i != 0) out += ", ";
                out += glimmer_json_escape(value.object[i].first);
                out += ": ";
                out += glimmer_json_dump(value.object[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

bool glimmer_prepare(const std::vector<GlimmerChatMessage>& messages,
                     const reasoning::Options& request, GlimmerChatOptions& options,
                     std::string& error) {
    reasoning::Settings settings;
    if (!reasoning::resolve(reasoning::glimmer, request, settings, error)) return false;
    constexpr int strengths[] = {8, 32, 256, 512};
    const auto& levels = reasoning::glimmer.levels;
    options.reasoning_strength = strengths[std::find(levels.begin(), levels.end(), settings.effort) - levels.begin()];
    if (messages.empty() || (messages.front().role != "system" && messages.front().role != "developer"))
        return true;
    std::string text = messages.front().content;
    for (char& ch : text) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    replace_all(text, "reasoning effort:", "reasoning strength:");
    // An existing directive wins only when no conflicting effort was requested.
    bool specified = request.effort.has_value();
    constexpr std::string_view marker = "reasoning strength:";
    for (size_t pos = 0; (pos = text.find(marker, pos)) != std::string::npos;) {
        pos += marker.size();
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        int value = 0;
        const auto end = text.data() + text.size();
        const auto [ptr, ec] = std::from_chars(text.data() + pos, end, value);
        if (ec != std::errc{} || std::find(std::begin(strengths), std::end(strengths), value) == std::end(strengths) ||
            (ptr != end && !std::isspace(static_cast<unsigned char>(*ptr)) &&
             !(*ptr == '.' && (ptr+1 == end || std::isspace(static_cast<unsigned char>(ptr[1]))))) ||
            (specified && value != options.reasoning_strength)) {
            error = "invalid or conflicting system reasoning strength";
            return false;
        }
        options.reasoning_strength = value;
        specified = true;
    }
    return true;
}

std::string glimmer_render_chat(const std::vector<GlimmerChatMessage>& messages,
                                const std::vector<GlimmerToolDef>& tools,
                                const GlimmerChatOptions& options) {
    size_t first = 0;
    std::string instructions;
    if (!messages.empty() &&
        (messages[0].role == "system" || messages[0].role == "developer")) {
        instructions = escape_text(messages[0].content);
        first = 1;
        replace_all(instructions, "Reasoning effort", "Reasoning strength");
        replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        replace_all(instructions, "reasoning effort", "reasoning strength");
        replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
    }

    std::vector<std::string> parts;
    parts.emplace_back(
        "You are an open source large language model trained by Meta Superintelligence Labs");
    parts.push_back("Knowledge cutoff: " + options.cutoff_date + ".");
    const std::string current_date =
        options.current_date.empty() ? today_string() : options.current_date;
    if (!current_date.empty()) parts.push_back("Current date: " + current_date + ".");
    if (!instructions.empty()) parts.push_back(instructions);
    if (!tools.empty()) parts.push_back(trim_copy(render_tool_defs(tools)));
    if (!options.tool_instruction.empty()) parts.push_back(escape_text(options.tool_instruction));
    std::string lowered = instructions;
    for (char& ch : lowered) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lowered.find("reasoning strength:") == std::string::npos) {
        parts.push_back("Reasoning strength: " + std::to_string(options.reasoning_strength) + ".");
    }
    parts.push_back(trim_copy(render_valid_recipients(tools)));

    std::string out(kBos);
    out += kStart;
    out += "system";
    out += kMessage;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i != 0) out += "\n\n";
        out += parts[i];
    }
    out += kEot;

    for (size_t index = first; index < messages.size(); ++index) {
        const GlimmerChatMessage& message = messages[index];
        const std::string_view role = message.role;
        const bool last = index + 1 == messages.size();
        const std::string end_token =
            (!last && messages[index + 1].role == message.role) ? std::string(kEom)
                                                                : std::string(kEot);
        if (role == "system" || role == "developer") {
            out += kStart;
            out += role;
            out += kMessage;
            out += escape_text(message.content);
            out += kEot;
        } else if (role == "user") {
            out += kStart;
            out += "user";
            out += kMessage;
            out += escape_text(message.content);
            out += kEot;
        } else if (role == "tool") {
            std::string name = message.name;
            if (name.empty()) name = find_tool_name(messages, message.tool_call_id);
            if (name.empty()) name = message.tool_call_id;
            out += kStart;
            out += "tool ";
            out += escape_header(name);
            out += kMessage;
            out += "<tool_output name=\"";
            out += escape_attr(name);
            out += "\">\n";
            out += escape_text(message.content);
            out += "\n</tool_output>";
            out += kEot;
        } else if (role == "assistant") {
            if (!message.events.empty()) {
                for (const auto& event : message.events) {
                    out += kStart;
                    out += "assistant to=";
                    if (event.call_index != std::string::npos) {
                        const auto& call = message.tool_calls.at(event.call_index);
                        out += escape_header(call.name);
                        out += kMessage;
                        out += render_atem(call);
                    } else {
                        out += escape_header(event.recipient);
                        out += kMessage;
                        out += escape_text(event.content);
                    }
                    out += event.end_turn ? kEot : kEom;
                }
                continue;
            }
            if (!message.reasoning_content.empty()) {
                out += kStart;
                out += "assistant to=self";
                out += kMessage;
                out += escape_text(message.reasoning_content);
                out += kEom;
            }
            if (!message.commentary.empty()) {
                out += "<|start|>assistant to=commentary<|message|>";
                out += escape_text(message.commentary);
                out += kEom;
            }
            const std::string body = escape_text(message.content);
            if (!message.tool_calls.empty()) {
                if (!body.empty()) {
                    out += kStart;
                    out += "assistant to=commentary";
                    out += kMessage;
                    out += body;
                    out += kEom;
                }
                for (size_t call = 0; call < message.tool_calls.size(); ++call) {
                    const GlimmerToolCall& tool_call = message.tool_calls[call];
                    out += kStart;
                    out += "assistant to=";
                    out += escape_header(tool_call.name);
                    out += kMessage;
                    out += render_atem(tool_call);
                    out += (call + 1 == message.tool_calls.size()) ? end_token
                                                                  : std::string(kEom);
                }
            } else if (!body.empty() || (message.reasoning_content.empty() && message.commentary.empty())) {
                out += kStart;
                out += "assistant to=" + (message.recipient.empty() ? "user" : escape_header(message.recipient));
                out += kMessage;
                out += body;
                out += message.recipient.empty() || message.recipient == "user" ? kEot : kEom;
            }
        }
    }
    if (options.add_generation_prompt) {
        out += kStart;
        out += "assistant";
    }
    return out;
}

std::string glimmer_events_json(const std::vector<GlimmerEvent>& events) {
    std::string json = "[";
    for (const auto& event : events) {
        if (json.size() > 1) json += ",";
        json += "{\"recipient\":" + glimmer_json_escape(event.recipient);
        if (event.call_index == std::string::npos)
            json += ",\"content\":" + glimmer_json_escape(event.content);
        else json += ",\"tool_call_index\":" + std::to_string(event.call_index);
        json += event.end_turn ? ",\"end_turn\":true}" : ",\"end_turn\":false}";
    }
    return json + "]";
}

bool glimmer_read_events(const JsonValue& message, GlimmerChatMessage& out, std::string& error) {
    auto events = message.find("events");
    if (!events) return true;
    error = "invalid assistant events or tool call order";
    if (!events->is_array() || events->array.empty() || out.role != "assistant") return false;
    size_t next = 0;
    std::vector<GlimmerEvent> validated;
    for (const auto& item : events->array) {
        auto recipient = item.find("recipient"), end = item.find("end_turn");
        auto text = item.find("content"), index = item.find("tool_call_index");
        if (!recipient || !recipient->is_string() || !end || !end->is_bool() ||
            (end->boolean && &item != &events->array.back())) return false;
        auto& event = validated.emplace_back();
        event.recipient = recipient->string;
        event.end_turn = end->boolean;
        if (event.recipient == "tool") {
            if (!index || !index->is_integer || index->integer != static_cast<int64_t>(next) ||
                next >= out.tool_calls.size() || text) return false;
            event.call_index = next++;
        } else {
            if (!text || !text->is_string() || index || (event.recipient != "self" &&
                event.recipient != "commentary" && event.recipient != "user")) return false;
            event.content = text->string;
        }
    }
    if (next != out.tool_calls.size()) return false;
    out.events = std::move(validated);
    error.clear();
    return true;
}

GlimmerParser::GlimmerParser(ToolPolicy tools, std::vector<std::string> markers, std::string name)
    : policy(std::move(tools)), stops(std::move(markers)), fallback(std::move(name)) {}

void GlimmerParser::segment(std::string_view text, bool complete, bool end_turn) {
    if (recipient.empty()) {
        auto header = text;
        for (auto prefix : {kStart, std::string_view("assistant"), std::string_view("to=")}) {
            while (header.starts_with(' ')) header.remove_prefix(1);
            if (!complete && prefix.starts_with(header)) return;
            if (!header.starts_with(prefix)) continue;
            header.remove_prefix(prefix.size());
            if (prefix == "to=") {
                const auto pos = header.find(kMessage);
                if (pos == std::string_view::npos) {
                    if (!complete) return;
                    header = text;
                    break;
                }
                recipient = trim_copy(header.substr(0, pos));
                header.remove_prefix(pos + kMessage.size());
            }
        }
        if (recipient.empty()) {
            if (header.empty()) return;
            constexpr std::string_view atem = "<atem:function_calls>";
            if (!complete && atem.starts_with(header)) return;
            recipient = header.starts_with(atem) ? "tool" : "user";
        }
        text = header;
    }

    if (recipient != "user" && recipient != "self" && recipient != "commentary") {
        if (!complete) {
            pending.erase(0, pending.size() - text.size());
            return;
        }
        std::vector<GlimmerToolCall> calls;
        parse_atem_calls(text, recipient == "tool" ? fallback : recipient, calls);
        for (auto& call : calls) {
            if (call.name.empty() || !policy.accepts(call.name, result.tool_calls.size())) continue;
            call.id = make_call_id(result.tool_calls.size());
            result.events.push_back({"tool", {}, result.tool_calls.size(), false});
            result.tool_calls.push_back(std::move(call));
        }
    } else {
        if (!started) {
            result.events.push_back({recipient, {}, std::string::npos, false});
            started = true;
        }
        auto& event = result.events.back();
        auto& aggregate = recipient == "self" ? result.reasoning :
                          recipient == "commentary" ? result.commentary : result.content;
        size_t visible = text.size();
        if (recipient == "user") {
            auto boundary = reasoning::stop_boundary(text, 0, stops);
            if (!complete || boundary.stopped) visible = boundary.visible;
            result.stop_hit = boundary.stopped;
        }
        std::string chunk(text.substr(0, visible));
        chunk.resize(utf8_complete_prefix_len(chunk));
        event.content += chunk;
        aggregate += chunk;
        if (!complete) pending.erase(0, pending.size() - text.size() + chunk.size());
    }
    if (end_turn && !result.events.empty()) result.events.back().end_turn = true;
}

void GlimmerParser::feed(std::string_view piece, bool final) {
    if (result.end_of_turn || result.stop_hit) return;
    pending += piece;
    while (!pending.empty()) {
        size_t pos = std::string::npos;
        std::string_view marker;
        size_t hold = 0;
        for (auto token : {kEom, kEot, std::string_view("<|end_of_text|>")}) {
            if (auto at = pending.find(token); at < pos) {
                pos = at;
                marker = token;
            }
            if (!final) {
                for (size_t n = 1; n < token.size() && n <= pending.size(); ++n)
                    if (pending.ends_with(token.substr(0, n))) hold = std::max(hold, n);
            }
        }
        if (pos == std::string::npos) {
            // Keep a possible split terminator out of the visible text.
            auto suffix = pending.substr(pending.size() - hold);
            pending.resize(pending.size() - hold);
            segment(pending, final, false);
            if (final) pending.clear();
            pending += suffix;
            return;
        }
        result.end_of_turn = marker != kEom;
        segment(std::string_view(pending).substr(0, pos), true, result.end_of_turn);
        pending.erase(0, pos + marker.size());
        recipient.clear();
        started = false;
        if (result.end_of_turn || result.stop_hit) return;
    }
}

GlimmerAssistantOutput glimmer_parse_assistant(std::string_view raw,
                                               std::string_view fallback_tool_name) {
    GlimmerParser parser({}, {}, std::string(fallback_tool_name));
    parser.feed(raw, true);
    return parser.output();
}

std::vector<std::string> GlimmerStreamCursor::drain(const GlimmerAssistantOutput& output) {
    std::vector<std::string> deltas;
    while (index < output.events.size()) {
        const auto& event = output.events[index];
        auto delta = "{\"event_index\":" + std::to_string(index) +
                     ",\"recipient\":" + glimmer_json_escape(event.recipient);
        if (event.call_index != std::string::npos) {
            const auto& call = output.tool_calls[event.call_index];
            delta += ",\"tool_calls\":[{\"index\":" + std::to_string(event.call_index) +
                     ",\"id\":" + glimmer_json_escape(call.id) +
                     ",\"type\":\"function\",\"function\":{\"name\":" + glimmer_json_escape(call.name) +
                     ",\"arguments\":" + glimmer_json_escape(call.arguments) + "}}]}";
            deltas.push_back(std::move(delta));
        } else {
            if (event.content.size() > offset) {
                delta += event.recipient == "self" ? ",\"reasoning_content\":" :
                         event.recipient == "commentary" ? ",\"commentary\":" : ",\"content\":";
                delta += glimmer_json_escape(std::string_view(event.content).substr(offset)) + "}";
                deltas.push_back(std::move(delta));
                offset = event.content.size();
            }
            if (index + 1 == output.events.size()) break;
        }
        ++index;
        offset = 0;
    }
    return deltas;
}

} // namespace uka::glimmer
