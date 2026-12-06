#pragma once

#include "uka/server_json.hpp"

#include <cctype>
#include <string>
#include <vector>

namespace uka {

struct PromptRenderPart {
    std::string text;
    bool image_url = false;
    bool recognize_thinking_tags = false;
};

inline std::string chat_role(const JsonVal& message) {
    const JsonVal* role = message.get("role");
    return role && role->type == JsonVal::String ? role->sval : std::string();
}

inline std::string chat_content_text(const JsonVal& message) {
    const JsonVal* content = message.get("content");
    if (!content) return {};
    if (content->type == JsonVal::String) return content->sval;
    if (content->type != JsonVal::Array) return {};
    std::string out;
    for (const JsonVal& part : content->arr) {
        const JsonVal* text = part.get("text");
        if (text && text->type == JsonVal::String) out += text->sval;
    }
    return out;
}

inline void append_prompt_text(std::vector<PromptRenderPart>& parts, const std::string& text,
                               bool recognize_thinking_tags = false) {
    if (text.empty()) return;
    parts.push_back({text, false, recognize_thinking_tags});
}

inline void append_chat_content_parts(const JsonVal& message, std::vector<PromptRenderPart>& parts) {
    const JsonVal* content = message.get("content");
    if (!content) return;
    if (content->type == JsonVal::String) {
        append_prompt_text(parts, content->sval);
        return;
    }
    if (content->type != JsonVal::Array) return;
    for (const JsonVal& part : content->arr) {
        const JsonVal* type = part.get("type");
        if (type && type->type == JsonVal::String && type->sval == "image_url") {
            const JsonVal* image_url = part.get("image_url");
            const JsonVal* url = (image_url && image_url->type == JsonVal::Object) ? image_url->get("url") : image_url;
            if (url && url->type == JsonVal::String && !url->sval.empty()) {
                parts.push_back({url->sval, true, false});
            }
            continue;
        }
        const JsonVal* text = part.get("text");
        if (text && text->type == JsonVal::String) append_prompt_text(parts, text->sval);
    }
}

inline std::string trim_newlines_copy(std::string text) {
    while (!text.empty() && text.front() == '\n') text.erase(0, 1);
    while (!text.empty() && text.back() == '\n') text.pop_back();
    return text;
}

inline std::string canonical_tools_system_prompt(const JsonVal& tools, const std::string& forced_tool) {
    std::string out =
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>";
    if (tools.type == JsonVal::Array) {
        for (const JsonVal& tool : tools.arr) {
            out += '\n';
            out += json_canonical(tool);
        }
    }
    out += "\n</tools>\n";
    if (!forced_tool.empty()) {
        out += "\nYou must call the function \"" + json_escape(forced_tool) + "\" to assist with the user query.\n";
    }
    out +=
        "\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>";
    return out;
}

inline void append_historical_tool_calls(const JsonVal& message, std::vector<PromptRenderPart>& parts,
                                         bool has_content) {
    const JsonVal* tool_calls = message.get("tool_calls");
    if (!tool_calls || tool_calls->type != JsonVal::Array) return;
    bool first = true;
    for (const JsonVal& call : tool_calls->arr) {
        const JsonVal* function = call.get("function");
        const JsonVal* source = (function && function->type == JsonVal::Object) ? function : &call;
        const JsonVal* name = source->get("name");
        if (!name || name->type != JsonVal::String || name->sval.empty()) continue;
        std::string arguments = "{}";
        if (const JsonVal* args = source->get("arguments")) {
            if (args->type == JsonVal::String) arguments = args->sval;
            else if (args->type != JsonVal::Null) arguments = json_canonical(*args);
        }
        if ((first && has_content) || !first) append_prompt_text(parts, "\n");
        append_prompt_text(parts,
            "<tool_call>\n{\"name\": \"" + json_escape(name->sval) + "\", \"arguments\": " + arguments +
            "}\n</tool_call>");
        first = false;
    }
}

inline bool render_qwen_chat_prompt(const JsonVal& root, std::vector<PromptRenderPart>& parts, std::string& err) {
    parts.clear();
    err.clear();
    const JsonVal* messages = root.get("messages");
    if (!messages || messages->type != JsonVal::Array || messages->arr.empty()) {
        err = "Missing messages array";
        return false;
    }

    const bool first_system = chat_role(messages->arr.front()) == "system";
    const JsonVal* tools = root.get("tools");
    const JsonVal* tool_choice = root.get("tool_choice");
    bool tools_none = false;
    std::string forced_tool;
    if (tool_choice) {
        if (tool_choice->type == JsonVal::String) {
            tools_none = tool_choice->sval == "none";
        } else if (tool_choice->type == JsonVal::Object) {
            const JsonVal* function = tool_choice->get("function");
            const JsonVal* name = function && function->type == JsonVal::Object ? function->get("name") : tool_choice->get("name");
            if (name && name->type == JsonVal::String) forced_tool = name->sval;
        }
    }
    const bool use_tools = tools && tools->type == JsonVal::Array && !tools->arr.empty() && !tools_none;

    if (use_tools) {
        std::string system = "<|im_start|>system\n";
        if (first_system) system += chat_content_text(messages->arr.front()) + "\n\n";
        system += canonical_tools_system_prompt(*tools, forced_tool);
        system += "<|im_end|>\n";
        append_prompt_text(parts, system);
    } else if (first_system) {
        append_prompt_text(parts, "<|im_start|>system\n");
        append_prompt_text(parts, chat_content_text(messages->arr.front()));
        append_prompt_text(parts, "<|im_end|>\n");
    }

    for (size_t i = 0; i < messages->arr.size(); ++i) {
        const JsonVal& message = messages->arr[i];
        const std::string role = chat_role(message);
        if (role.empty() || (i == 0 && first_system)) continue;

        if (role == "tool") {
            const bool prev_tool = i > 0 && chat_role(messages->arr[i - 1]) == "tool";
            const bool next_tool = i + 1 < messages->arr.size() && chat_role(messages->arr[i + 1]) == "tool";
            if (!prev_tool) append_prompt_text(parts, "<|im_start|>user");
            append_prompt_text(parts, "\n<tool_response>\n");
            append_prompt_text(parts, chat_content_text(message));
            append_prompt_text(parts, "\n</tool_response>");
            if (!next_tool) append_prompt_text(parts, "<|im_end|>\n");
            continue;
        }

        if (role == "assistant") {
            append_prompt_text(parts, "<|im_start|>assistant\n");
            std::string content = chat_content_text(message);
            std::string reasoning;
            if (const JsonVal* rc = message.get("reasoning_content"); rc && rc->type == JsonVal::String) {
                reasoning = rc->sval;
            } else {
                const size_t close = content.find("</think>");
                const size_t open = close == std::string::npos ? std::string::npos : content.rfind("<think>", close);
                if (open != std::string::npos) {
                    reasoning = content.substr(open + 7, close - open - 7);
                    content = content.substr(close + 8);
                    while (!content.empty() && content.front() == '\n') content.erase(0, 1);
                }
            }
            if (!reasoning.empty()) {
                append_prompt_text(parts, "<think>\n" + trim_newlines_copy(reasoning) + "\n</think>\n\n");
            }
            append_prompt_text(parts, content);
            append_historical_tool_calls(message, parts, !content.empty());
            append_prompt_text(parts, "<|im_end|>\n");
            continue;
        }

        append_prompt_text(parts, "<|im_start|>" + role + "\n");
        append_chat_content_parts(message, parts);
        append_prompt_text(parts, "<|im_end|>\n");
    }

    const JsonVal* template_kwargs = root.get("chat_template_kwargs");
    const JsonVal* enable_thinking = template_kwargs ? template_kwargs->get("enable_thinking") : nullptr;
    const JsonVal* reasoning_effort = root.get("reasoning_effort");
    const bool thinking_off =
        (enable_thinking && enable_thinking->type == JsonVal::Bool && !enable_thinking->bval) ||
        (reasoning_effort && reasoning_effort->type == JsonVal::String && reasoning_effort->sval == "none");
    append_prompt_text(parts, "<|im_start|>assistant\n");
    if (thinking_off) append_prompt_text(parts, "<think>\n\n</think>\n\n", true);
    return true;
}

struct ParsedToolCall {
    size_t index = 0;
    std::string name;
    std::string arguments;
};

struct ChatOutputEvent {
    enum Type { Content, Reasoning, ToolCall } type = Content;
    std::string text;
    ParsedToolCall tool;
};

inline std::string trim_ascii_ws_copy(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r' || text[begin] == '\n')) ++begin;
    size_t end = text.size();
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r' || text[end - 1] == '\n')) --end;
    return text.substr(begin, end - begin);
}

inline bool parse_tool_call_payload(const std::string& raw, size_t index, ParsedToolCall& out) {
    const std::string trimmed = trim_ascii_ws_copy(raw);
    JsonVal root;
    JsonParser parser{trimmed.data(), trimmed.data() + trimmed.size()};
    if (!parser.parse_value(root) || root.type != JsonVal::Object) return false;
    parser.skip_ws();
    if (parser.p != parser.end) return false;
    const JsonVal* name = root.get("name");
    if (!name || name->type != JsonVal::String || name->sval.empty()) return false;
    out.index = index;
    out.name = name->sval;
    out.arguments = "{}";
    if (const JsonVal* arguments = root.get("arguments")) {
        if (arguments->type == JsonVal::String) out.arguments = arguments->sval;
        else if (arguments->type != JsonVal::Null) out.arguments = json_canonical(*arguments);
    }
    return true;
}

class ChatMarkupParser {
public:
    void feed(const std::string& piece, std::vector<ChatOutputEvent>& events) {
        for (char c : piece) process_char(c, events);
        flush_text(events);
    }

    void finish(std::vector<ChatOutputEvent>& events) {
        if (mode_ == Mode::Normal) {
            if (!look_.empty()) {
                append_normal_string(look_);
                look_.clear();
            }
        } else if (mode_ == Mode::Think) {
            if (!look_.empty()) {
                think_buf_ += look_;
                look_.clear();
            }
        } else if (mode_ == Mode::Tool) {
            std::string raw = "<tool_call>" + tool_raw_ + look_;
            append_normal_string(raw);
            tool_raw_.clear();
            look_.clear();
            mode_ = Mode::Normal;
        }
        if (!normal_ws_.empty()) {
            if (!emitted_tool_) append_normal_string(normal_ws_);
            normal_ws_.clear();
        }
        flush_text(events);
    }

private:
    enum class Mode { Normal, Think, Tool };
    enum class TagMatch { No, Prefix, Exact };

    Mode mode_ = Mode::Normal;
    std::string look_;
    std::string normal_buf_;
    std::string normal_ws_;
    std::string think_buf_;
    std::string tool_raw_;
    size_t next_tool_index_ = 0;
    bool emitted_tool_ = false;
    bool suppress_ws_after_think_ = false;

    static TagMatch match_tag(const std::string& text, const std::string& tag) {
        if (text == tag) return TagMatch::Exact;
        if (text.size() < tag.size() && tag.compare(0, text.size(), text) == 0) return TagMatch::Prefix;
        return TagMatch::No;
    }

    static bool ascii_space(char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    }

    void append_normal_char(char c) {
        if (suppress_ws_after_think_) {
            if (ascii_space(c)) return;
            suppress_ws_after_think_ = false;
        }
        if (ascii_space(c) && normal_buf_.empty()) {
            normal_ws_.push_back(c);
            return;
        }
        if (!ascii_space(c) && !normal_ws_.empty()) {
            normal_buf_ += normal_ws_;
            normal_ws_.clear();
        }
        normal_buf_.push_back(c);
    }

    void append_normal_string(const std::string& text) {
        for (char c : text) append_normal_char(c);
    }

    void flush_text(std::vector<ChatOutputEvent>& events) {
        if (!normal_buf_.empty()) {
            events.push_back({ChatOutputEvent::Content, normal_buf_, {}});
            normal_buf_.clear();
        }
        if (!think_buf_.empty()) {
            events.push_back({ChatOutputEvent::Reasoning, think_buf_, {}});
            think_buf_.clear();
        }
    }

    void process_char(char c, std::vector<ChatOutputEvent>& events) {
        if (mode_ == Mode::Normal) {
            if (look_.empty()) {
                if (c == '<') look_ = "<";
                else append_normal_char(c);
                return;
            }
            if (c == '<') {
                append_normal_string(look_);
                look_ = "<";
                return;
            }
            look_.push_back(c);
            const TagMatch think = match_tag(look_, "<think>");
            const TagMatch tool = match_tag(look_, "<tool_call>");
            if (think == TagMatch::Exact) {
                normal_ws_.clear();
                look_.clear();
                flush_text(events);
                mode_ = Mode::Think;
            } else if (tool == TagMatch::Exact) {
                normal_ws_.clear();
                look_.clear();
                flush_text(events);
                mode_ = Mode::Tool;
                tool_raw_.clear();
            } else if (think == TagMatch::No && tool == TagMatch::No) {
                append_normal_string(look_);
                look_.clear();
            }
            return;
        }

        if (mode_ == Mode::Think) {
            if (look_.empty()) {
                if (c == '<') look_ = "<";
                else think_buf_.push_back(c);
                return;
            }
            if (c == '<') {
                think_buf_ += look_;
                look_ = "<";
                return;
            }
            look_.push_back(c);
            const TagMatch close = match_tag(look_, "</think>");
            if (close == TagMatch::Exact) {
                look_.clear();
                flush_text(events);
                mode_ = Mode::Normal;
                suppress_ws_after_think_ = true;
            } else if (close == TagMatch::No) {
                think_buf_ += look_;
                look_.clear();
            }
            return;
        }

        if (look_.empty()) {
            if (c == '<') look_ = "<";
            else tool_raw_.push_back(c);
            return;
        }
        if (c == '<') {
            tool_raw_ += look_;
            look_ = "<";
            return;
        }
        look_.push_back(c);
        const TagMatch close = match_tag(look_, "</tool_call>");
        if (close == TagMatch::Exact) {
            look_.clear();
            flush_text(events);
            ParsedToolCall parsed;
            if (parse_tool_call_payload(tool_raw_, next_tool_index_, parsed)) {
                events.push_back({ChatOutputEvent::ToolCall, {}, parsed});
                ++next_tool_index_;
                emitted_tool_ = true;
            } else {
                append_normal_string("<tool_call>" + tool_raw_ + "</tool_call>");
            }
            tool_raw_.clear();
            mode_ = Mode::Normal;
        } else if (close == TagMatch::No) {
            tool_raw_ += look_;
            look_.clear();
        }
    }
};

struct ParsedChatOutput {
    std::string content;
    std::string reasoning_content;
    std::vector<ParsedToolCall> tool_calls;
};

inline ParsedChatOutput parse_chat_output(const std::string& text) {
    ChatMarkupParser parser;
    std::vector<ChatOutputEvent> events;
    parser.feed(text, events);
    parser.finish(events);
    ParsedChatOutput out;
    for (const ChatOutputEvent& event : events) {
        if (event.type == ChatOutputEvent::Content) out.content += event.text;
        else if (event.type == ChatOutputEvent::Reasoning) out.reasoning_content += event.text;
        else out.tool_calls.push_back(event.tool);
    }
    if (!out.tool_calls.empty() &&
        out.content.find_first_not_of(" \t\r\n") == std::string::npos) {
        out.content.clear();
    }
    return out;
}

} // namespace uka
