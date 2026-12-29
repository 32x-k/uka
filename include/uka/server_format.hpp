#pragma once

#include "uka/tool_policy.hpp"

#include <cctype>
#include <charconv>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace uka {

enum class ToolCallPromptFormat {
    LegacyJson,
    NativeXml,
};

inline bool chat_template_uses_native_xml_tools(const std::string& chat_template) {
    return chat_template.find("<function=") != std::string::npos &&
           chat_template.find("<parameter=") != std::string::npos &&
           chat_template.find("If you choose to call a function ONLY reply in the following format with NO suffix") != std::string::npos &&
           chat_template.find("<IMPORTANT>") != std::string::npos;
}

inline std::string trim_ascii_ws_copy(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r' || text[begin] == '\n')) ++begin;
    size_t end = text.size();
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r' || text[end - 1] == '\n')) --end;
    return text.substr(begin, end - begin);
}

struct PromptRenderPart {
    std::string text;
    bool image_url = false;
    bool recognize_thinking_tags = false;
    bool fixed_prefix = false;
    // The token position right after this part is a chat branch point: the end
    // of an `<|im_start|>assistant\n` header. The next turn re-renders it
    // unchanged and only diverges in the historical assistant content.
    bool branch_point = false;
    bool ordinary = false;
};

inline std::string chat_role(const JsonVal& message) {
    const JsonVal* role = message.get("role");
    return role && role->type == JsonVal::String ? role->sval : std::string();
}

inline bool chat_instruction_role(std::string_view role) {
    return role == "system" || role == "developer";
}

inline bool chat_text_part(const JsonVal& part) {
    const auto* type = part.get("type");
    const auto* text = part.get("text");
    return text && text->type == JsonVal::String && !part.get("image_url") && !part.get("video_url") &&
           (!type || (type->type == JsonVal::String && std::ranges::count(part.obj_keys, "type") == 1 &&
                      (type->sval == "text" || type->sval == "input_text" || type->sval == "output_text")));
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
                               bool recognize_thinking_tags = false, bool fixed_prefix = false,
                               bool branch_point = false) {
    if (text.empty()) return;
    parts.push_back({text, false, recognize_thinking_tags, fixed_prefix, branch_point});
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

// Match json.dumps for explicitly floating-point values, including 1.0.
// Integer lexemes can be wider than double and must survive a round trip.
inline std::string json_template_number(const JsonVal& value) {
    if (!value.integer_text.empty()) return value.integer_text;
    const double magnitude = std::abs(value.nval);
    const auto format = magnitude >= 1e16 || (magnitude != 0 && magnitude < 1e-4)
                            ? std::chars_format::scientific : std::chars_format::fixed;
    char buf[64];
    const auto result = std::to_chars(buf, buf + sizeof(buf), value.nval, format);
    if (result.ec != std::errc()) return json_canonical(value);
    std::string text(buf, result.ptr);
    if (value.is_float && text.find_first_of(".e") == std::string::npos) text += ".0";
    return text;
}

inline std::string json_template_python(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Null: return "null";
        case JsonVal::Bool: return v.bval ? "true" : "false";
        case JsonVal::Number: return json_template_number(v);
        case JsonVal::String: return "\"" + json_escape(v.sval) + "\"";
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += json_template_python(v.arr[i]);
            }
            out += ']';
            return out;
        }
        case JsonVal::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj_keys.size(); ++i) {
                if (i) out += ", ";
                out += "\"" + json_escape(v.obj_keys[i]) + "\": " + json_template_python(v.obj_vals[i]);
            }
            out += '}';
            return out;
        }
    }
    return "null";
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

inline std::string native_xml_tools_system_prompt(const JsonVal& tools, const std::string& forced_tool) {
    std::string out =
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>";
    if (tools.type == JsonVal::Array) {
        for (const JsonVal& tool : tools.arr) {
            out += '\n';
            out += json_template_python(tool);
        }
    }
    out += "\n</tools>";
    if (!forced_tool.empty()) {
        out += "\n\nYou must call the function \"" + json_escape(forced_tool) + "\" to assist with the user query.";
    }
    out +=
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>";
    return out;
}

inline void append_historical_tool_calls(const JsonVal& message, std::vector<PromptRenderPart>& parts,
                                         bool has_content, ToolCallPromptFormat format) {
    const JsonVal* tool_calls = message.get("tool_calls");
    if (!tool_calls || tool_calls->type != JsonVal::Array) return;
    bool first = true;
    for (const JsonVal& call : tool_calls->arr) {
        const JsonVal* function = call.get("function");
        const JsonVal* source = (function && function->type == JsonVal::Object) ? function : &call;
        const JsonVal* name = source->get("name");
        if (!name || name->type != JsonVal::String || name->sval.empty()) continue;

        if (format == ToolCallPromptFormat::NativeXml) {
            std::string block;
            if (first && has_content) block = "\n\n";
            else if (!first) block = "\n";
            block += "<tool_call>\n<function=" + name->sval + ">\n";
            if (const JsonVal* args = source->get("arguments")) {
                const JsonVal* arguments_object = nullptr;
                JsonVal parsed_arguments;
                if (args->type == JsonVal::Object) {
                    arguments_object = args;
                } else if (args->type == JsonVal::String && !args->sval.empty() &&
                           parse_json_document(args->sval, parsed_arguments) &&
                           parsed_arguments.type == JsonVal::Object) {
                    arguments_object = &parsed_arguments;
                }
                if (arguments_object) {
                    for (size_t argi = 0; argi < arguments_object->obj_keys.size(); ++argi) {
                        const JsonVal& value = arguments_object->obj_vals[argi];
                        block += "<parameter=" + arguments_object->obj_keys[argi] + ">\n";
                        block += value.type == JsonVal::String ? value.sval : json_template_python(value);
                        block += "\n</parameter>\n";
                    }
                }
            }
            block += "</function>\n</tool_call>";
            append_prompt_text(parts, block);
            first = false;
            continue;
        }

        std::string arguments = "{}";
        if (const JsonVal* args = source->get("arguments"); !ToolPolicy::empty_arguments(args)) {
            arguments = args->type == JsonVal::String ? args->sval : json_canonical(*args);
        }
        if ((first && has_content) || !first) append_prompt_text(parts, "\n");
        append_prompt_text(parts,
            "<tool_call>\n{\"name\": \"" + json_escape(name->sval) + "\", \"arguments\": " + arguments +
            "}\n</tool_call>");
        first = false;
    }
}

inline bool render_qwen_chat_prompt(const JsonVal& root, std::vector<PromptRenderPart>& parts, std::string& err,
                                    ToolCallPromptFormat tool_format = ToolCallPromptFormat::LegacyJson) {
    parts.clear();
    err.clear();
    if (const JsonVal* chat_template = root.get("chat_template");
        chat_template && chat_template->type == JsonVal::String) {
        tool_format = chat_template_uses_native_xml_tools(chat_template->sval)
            ? ToolCallPromptFormat::NativeXml
            : ToolCallPromptFormat::LegacyJson;
    }
    const JsonVal* messages = root.get("messages");
    if (!messages || messages->type != JsonVal::Array || messages->arr.empty()) {
        err = "Missing messages array";
        return false;
    }

    const bool first_system = chat_role(messages->arr.front()) == "system";
    ToolPolicy policy;
    if (!policy.parse(root, err)) return false;
    if (const auto* tools = policy.tools()) {
        std::string system = "<|im_start|>system\n";
        if (tool_format == ToolCallPromptFormat::NativeXml) {
            system += native_xml_tools_system_prompt(*tools, {});
            if (first_system) {
                const std::string content = trim_ascii_ws_copy(chat_content_text(messages->arr.front()));
                if (!content.empty()) system += "\n\n" + content;
            }
        } else {
            if (first_system) system += chat_content_text(messages->arr.front()) + "\n\n";
            system += canonical_tools_system_prompt(*tools, {});
        }
        if (auto hint = policy.instruction(); !hint.empty()) system += "\n\n" + hint;
        system += "<|im_end|>\n";
        append_prompt_text(parts, system, false, true);
    } else if (first_system) {
        append_prompt_text(parts, "<|im_start|>system\n", false, true);
        append_prompt_text(parts, chat_content_text(messages->arr.front()), false, true);
        append_prompt_text(parts, "<|im_end|>\n", false, true);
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
            const std::string tool_content = chat_content_text(message);
            append_prompt_text(parts, tool_format == ToolCallPromptFormat::NativeXml
                ? trim_ascii_ws_copy(tool_content) : tool_content);
            append_prompt_text(parts, "\n</tool_response>");
            if (!next_tool) append_prompt_text(parts, "<|im_end|>\n");
            continue;
        }

        if (role == "assistant") {
            append_prompt_text(parts, "<|im_start|>assistant\n", false, false, true);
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
            if (tool_format == ToolCallPromptFormat::NativeXml) {
                reasoning = trim_ascii_ws_copy(reasoning);
                content = trim_ascii_ws_copy(content);
            }
            if (!reasoning.empty()) {
                append_prompt_text(parts, "<think>\n" + trim_newlines_copy(reasoning) + "\n</think>\n\n");
            }
            append_prompt_text(parts, content);
            const bool has_tool_content = !content.empty();
            append_historical_tool_calls(message, parts, has_tool_content, tool_format);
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
    append_prompt_text(parts, "<|im_start|>assistant\n", false, false, true);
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

inline const JsonVal* find_tool_parameters_schema(const JsonVal* tools, const std::string& name) {
    if (!tools || tools->type != JsonVal::Array) return nullptr;
    for (const JsonVal& tool : tools->arr) {
        const JsonVal* function = tool.get("function");
        const JsonVal* source = (function && function->type == JsonVal::Object) ? function : &tool;
        const JsonVal* tool_name = source->get("name");
        if (!tool_name || tool_name->type != JsonVal::String || tool_name->sval != name) continue;
        const JsonVal* parameters = source->get("parameters");
        return parameters && parameters->type == JsonVal::Object ? parameters : nullptr;
    }
    return nullptr;
}

inline std::string xml_parameter_schema_type(const JsonVal* tools, const std::string& tool_name,
                                             const std::string& parameter_name) {
    const JsonVal* parameters = find_tool_parameters_schema(tools, tool_name);
    if (!parameters) return {};
    const JsonVal* properties = parameters->get("properties");
    if (!properties || properties->type != JsonVal::Object) return {};
    const JsonVal* property = properties->get(parameter_name.c_str());
    if (!property || property->type != JsonVal::Object) return {};
    const JsonVal* type = property->get("type");
    return type && type->type == JsonVal::String ? type->sval : std::string();
}

inline bool schema_type_needs_json_parse(const std::string& type) {
    return type == "number" || type == "integer" || type == "boolean" ||
           type == "object" || type == "array";
}

inline JsonVal xml_parameter_json_value(const std::string& value, const std::string& schema_type) {
    if (schema_type_needs_json_parse(schema_type)) {
        JsonVal parsed;
        if (parse_json_document(value, parsed)) return parsed;
    }
    JsonVal out;
    out.type = JsonVal::String;
    out.sval = value;
    return out;
}

inline void set_json_object_member(JsonVal& object, const std::string& key, JsonVal value) {
    object.type = JsonVal::Object;
    for (size_t i = 0; i < object.obj_keys.size(); ++i) {
        if (object.obj_keys[i] == key) {
            object.obj_vals[i] = std::move(value);
            return;
        }
    }
    object.obj_keys.push_back(key);
    object.obj_vals.push_back(std::move(value));
}

inline bool xml_consume(const std::string& text, size_t& pos, const std::string& literal) {
    if (text.compare(pos, literal.size(), literal) != 0) return false;
    pos += literal.size();
    return true;
}

inline void xml_skip_ws(const std::string& text, size_t& pos) {
    while (pos < text.size() &&
           (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) {
        ++pos;
    }
}

inline std::string trim_one_outer_newline_copy(std::string value) {
    if (value.rfind("\r\n", 0) == 0) value.erase(0, 2);
    else if (!value.empty() && value.front() == '\n') value.erase(0, 1);
    if (value.size() >= 2 && value.compare(value.size() - 2, 2, "\r\n") == 0) {
        value.resize(value.size() - 2);
    } else if (!value.empty() && value.back() == '\n') value.pop_back();
    return value;
}

inline bool xml_has_declared_tool(const JsonVal* tools, const std::string& fn_name) {
    if (!tools || tools->type != JsonVal::Array) return false;
    for (const auto& entry : tools->arr) {
        if (entry.type != JsonVal::Object) continue;
        const JsonVal* fn = entry.get("function");
        const JsonVal* name = (fn && fn->type == JsonVal::Object) ? fn->get("name") : entry.get("name");
        if (name && name->type == JsonVal::String && name->sval == fn_name) return true;
    }
    return false;
}

inline std::string xml_infer_unique_tool(const JsonVal* tools,
                                         const std::vector<std::pair<std::string, std::string>>& params) {
    if (!tools || tools->type != JsonVal::Array || params.empty()) return {};
    std::string matched;
    for (const auto& entry : tools->arr) {
        if (entry.type != JsonVal::Object) continue;
        const JsonVal* fn = entry.get("function");
        const JsonVal* holder = (fn && fn->type == JsonVal::Object) ? fn : &entry;
        const JsonVal* name = holder->get("name");
        const JsonVal* schema = holder->get("parameters");
        if (!name || name->type != JsonVal::String || name->sval.empty() ||
            !schema || schema->type != JsonVal::Object) continue;
        const JsonVal* props = schema->get("properties");
        if (!props || props->type != JsonVal::Object) continue;
        bool all_present = true;
        for (const auto& kv : params) {
            if (!props->get(kv.first.c_str())) {
                all_present = false;
                break;
            }
        }
        if (all_present) {
            if (!matched.empty() && matched != name->sval) return {};
            matched = name->sval;
        }
    }
    return matched;
}

inline bool xml_consume_attr_tag_open(const std::string& s, size_t& pos,
                                      const char* tag, std::string& val) {
    size_t p = pos;
    if (!xml_consume(s, p, tag)) return false;
    const size_t before_ws = p;
    xml_skip_ws(s, p);
    if (p == before_ws) return false;
    if (!xml_consume(s, p, "name=")) return false;
    if (p >= s.size() || (s[p] != '"' && s[p] != '\'')) return false;
    const char quote = s[p++];
    const size_t q_end = s.find(quote, p);
    if (q_end == std::string::npos || q_end == p) return false;
    val = s.substr(p, q_end - p);
    p = q_end + 1;
    xml_skip_ws(s, p);
    if (p >= s.size() || s[p] != '>') return false;
    pos = p + 1;
    return true;
}

inline bool xml_consume_invoke_open(const std::string& s, size_t& pos, std::string& name) {
    return xml_consume_attr_tag_open(s, pos, "<invoke", name) ||
           xml_consume_attr_tag_open(s, pos, "<antml:invoke", name);
}

inline bool xml_consume_param_open(const std::string& s, size_t& pos, std::string& key) {
    size_t p = pos;
    if (xml_consume(s, p, "<parameter=") || xml_consume(s, p, "<antml:parameter=")) {
        const size_t end = s.find('>', p);
        if (end == std::string::npos || end == p) return false;
        key = s.substr(p, end - p);
        pos = end + 1;
        return true;
    }
    return xml_consume_attr_tag_open(s, pos, "<parameter", key) ||
           xml_consume_attr_tag_open(s, pos, "<antml:parameter", key);
}

inline size_t xml_find_next_param_open(const std::string& s, size_t pos) {
    size_t best = std::string::npos;
    for (const char* needle : {"<parameter=", "<parameter ", "<parameter\t",
                               "<antml:parameter=", "<antml:parameter ", "<antml:parameter\t"}) {
        const size_t found = s.find(needle, pos);
        if (found != std::string::npos) best = std::min(best, found);
    }
    return best;
}

inline bool parse_xml_tool_call_payload(const std::string& trimmed, size_t index,
                                        const JsonVal* tools, ParsedToolCall& out) {
    size_t pos = 0;
    std::string name;
    bool is_invoke = false;
    if (xml_consume(trimmed, pos, "<function=")) {
        const size_t name_end = trimmed.find('>', pos);
        if (name_end == std::string::npos) return false;
        name = trimmed.substr(pos, name_end - pos);
        if (name.empty()) return false;
        pos = name_end + 1;
    } else if (xml_consume_invoke_open(trimmed, pos, name)) {
        if (!xml_has_declared_tool(tools, name)) return false;
        is_invoke = true;
    } else {
        size_t probe = 0;
        std::string first_key;
        if (!xml_consume_param_open(trimmed, probe, first_key)) return false;
        if (xml_has_declared_tool(tools, first_key)) {
            name = first_key;
            pos = probe;
        } else {
            // Missing <function=NAME>: parse parameters and infer tool uniquely from schema.
            pos = 0;
        }
    }

    std::vector<std::pair<std::string, std::string>> raw_params;
    bool closed_invoke = false;
    while (true) {
        xml_skip_ws(trimmed, pos);
        if (pos == trimmed.size()) break;
        if (is_invoke) {
            if (xml_consume(trimmed, pos, "</invoke>") || xml_consume(trimmed, pos, "</antml:invoke>")) {
                xml_skip_ws(trimmed, pos);
                if (pos != trimmed.size()) return false;
                closed_invoke = true;
                break;
            }
        } else if (xml_consume(trimmed, pos, "</function>")) {
            xml_skip_ws(trimmed, pos);
            if (pos != trimmed.size()) return false;
            break;
        }
        std::string key;
        if (!xml_consume_param_open(trimmed, pos, key)) return false;
        const size_t close_param = trimmed.find("</parameter>", pos);
        const size_t close_antml_param = trimmed.find("</antml:parameter>", pos);
        const size_t next_param = xml_find_next_param_open(trimmed, pos);
        const size_t close_fn = is_invoke ? std::min(trimmed.find("</invoke>", pos), trimmed.find("</antml:invoke>", pos))
                                          : trimmed.find("</function>", pos);
        size_t value_end = trimmed.size();
        size_t close_len = 0;
        if (close_param != std::string::npos && close_param < value_end) {
            value_end = close_param;
            close_len = std::string("</parameter>").size();
        }
        if (close_antml_param != std::string::npos && close_antml_param < value_end) {
            value_end = close_antml_param;
            close_len = std::string("</antml:parameter>").size();
        }
        if (next_param != std::string::npos && next_param < value_end) {
            value_end = next_param;
            close_len = 0;
        }
        if (close_fn != std::string::npos && close_fn < value_end) {
            value_end = close_fn;
            close_len = 0;
        }
        const std::string value = trim_one_outer_newline_copy(trimmed.substr(pos, value_end - pos));
        pos = value_end + close_len;
        raw_params.emplace_back(std::move(key), value);
    }

    if (is_invoke && !closed_invoke) return false;
    if (name.empty()) {
        name = xml_infer_unique_tool(tools, raw_params);
        if (name.empty()) return false;
    }

    JsonVal arguments;
    arguments.type = JsonVal::Object;
    for (const auto& kv : raw_params) {
        const std::string schema_type = xml_parameter_schema_type(tools, name, kv.first);
        set_json_object_member(arguments, kv.first, xml_parameter_json_value(kv.second, schema_type));
    }
    out.index = index;
    out.name = name;
    out.arguments = json_canonical(arguments);
    return true;
}

inline bool parse_json_tool_call(const JsonVal& root, size_t index, ParsedToolCall& out) {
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

inline bool parse_tool_call_payload(const std::string& raw, size_t index, ParsedToolCall& out,
                                    const JsonVal* tools = nullptr) {
    const std::string trimmed = trim_ascii_ws_copy(raw);
    if (!trimmed.empty() && trimmed.front() == '<') {
        return parse_xml_tool_call_payload(trimmed, index, tools, out);
    }
    JsonVal root;
    if (!parse_json_document(trimmed, root) || root.type != JsonVal::Object) return false;
    return parse_json_tool_call(root, index, out);
}

class ChatMarkupParser {
public:
    explicit ChatMarkupParser(const JsonVal* tools = nullptr) : tools_(tools) {}

    void begin_reasoning() { mode_ = Mode::Think; }

    void set_tools(const JsonVal* tools) {
        tools_ = tools;
    }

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
            const std::string payload = tool_raw_ + look_;
            ParsedToolCall parsed;
            if (parse_tool_call_payload(payload, next_tool_index_, parsed, tools_)) {
                flush_text(events);
                events.push_back({ChatOutputEvent::ToolCall, {}, parsed});
                ++next_tool_index_;
                emitted_tool_ = true;
            } else {
                append_normal_string(tool_open_tag_ + payload);
            }
            tool_open_tag_.clear();
            tool_raw_.clear();
            look_.clear();
            mode_ = Mode::Normal;
        } else if (mode_ == Mode::Mistral) {
            append_normal_string("[TOOL_CALLS]" + tool_raw_);
            tool_raw_.clear();
            mode_ = Mode::Normal;
        } else if (mode_ == Mode::Invoke) {
            if (!pending_fn_calls_open_.empty()) {
                append_normal_string(pending_fn_calls_open_);
                pending_fn_calls_open_.clear();
            }
            append_normal_string(tool_raw_ + look_);
            tool_raw_.clear();
            look_.clear();
            mode_ = Mode::Normal;
        }
        if (!pending_fn_calls_open_.empty()) {
            append_normal_string(pending_fn_calls_open_);
            pending_fn_calls_open_.clear();
        }
        if (!normal_ws_.empty()) {
            if (!emitted_tool_) append_normal_string(normal_ws_);
            normal_ws_.clear();
        }
        flush_text(events);
    }

private:
    enum class Mode { Normal, Think, Tool, Invoke, Mistral };
    enum class TagMatch { No, Prefix, Exact };

    Mode mode_ = Mode::Normal;
    std::string look_;
    std::string normal_buf_;
    std::string normal_ws_;
    std::string think_buf_;
    std::string tool_open_tag_;
    std::string tool_raw_;
    std::string pending_fn_calls_open_;
    const JsonVal* tools_ = nullptr;
    size_t next_tool_index_ = 0;
    size_t array_depth_ = 0;
    bool quoted_ = false;
    bool escaped_ = false;
    bool emitted_tool_ = false;
    bool after_invoke_ = false;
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

    // Validate the entire array before emitting anything. A malformed suffix
    // must never execute an otherwise valid prefix of the batch.
    bool emit_mistral(std::vector<ChatOutputEvent>& events) {
        JsonVal array;
        if (!parse_json_document(tool_raw_, array) || array.type != JsonVal::Array ||
            array.arr.empty()) return false;
        std::vector<ParsedToolCall> calls;
        for (const auto& item : array.arr) {
            if (std::count(item.obj_keys.begin(), item.obj_keys.end(), "name") != 1 ||
                std::count(item.obj_keys.begin(), item.obj_keys.end(), "arguments") > 1) return false;
            if (const JsonVal* args = item.get("arguments")) {
                JsonVal decoded;
                if (args->type != JsonVal::Object &&
                    !(args->type == JsonVal::String && parse_json_document(args->sval, decoded) &&
                      decoded.type == JsonVal::Object)) return false;
            }
            ParsedToolCall call;
            if (!parse_json_tool_call(item, next_tool_index_ + calls.size(), call)) return false;
            calls.push_back(std::move(call));
        }
        normal_ws_.clear();
        flush_text(events);
        for (auto& call : calls) events.push_back({ChatOutputEvent::ToolCall, {}, std::move(call)});
        next_tool_index_ += calls.size();
        emitted_tool_ = true;
        return true;
    }

    void process_char(char c, std::vector<ChatOutputEvent>& events) {
        if (mode_ == Mode::Mistral) {
            if (!array_depth_ && !ascii_space(c) && c != '[') {
                append_normal_string("[TOOL_CALLS]" + tool_raw_);
                tool_raw_.clear();
                mode_ = Mode::Normal;
                process_char(c, events);
                return;
            }
            tool_raw_.push_back(c);
            if (escaped_) escaped_ = false;
            else if (quoted_ && c == '\\') escaped_ = true;
            else if (c == '"') quoted_ = !quoted_;
            else if (!quoted_ && c == '[') ++array_depth_;
            else if (!quoted_ && c == ']' && --array_depth_ == 0) {
                if (!emit_mistral(events)) append_normal_string("[TOOL_CALLS]" + tool_raw_);
                tool_raw_.clear();
                mode_ = Mode::Normal;
            }
            return;
        }
        if (mode_ == Mode::Normal) {
            if (look_.empty()) {
                if (c == '<' || c == '[') look_ = c;
                else append_normal_char(c);
                return;
            }
            if (c == '<' || c == '[') {
                append_normal_string(look_);
                look_ = c;
                return;
            }
            look_.push_back(c);
            if (look_.front() == '[') {
                const TagMatch tag = match_tag(look_, "[TOOL_CALLS]");
                if (tag == TagMatch::Prefix) return;
                if (tag == TagMatch::Exact) {
                    mode_ = Mode::Mistral;
                    array_depth_ = 0;
                    escaped_ = quoted_ = false;
                    tool_raw_.clear();
                } else append_normal_string(look_);
                look_.clear();
                return;
            }
            const TagMatch think = match_tag(look_, "<think>");
            const TagMatch tool = match_tag(look_, "<tool_call>");
            const TagMatch param_call = match_tag(look_, "<parameter_call>");
            const TagMatch bare_param = tools_ ? match_tag(look_, "<parameter=") : TagMatch::No;
            const TagMatch invoke_open = tools_ ? match_tag(look_, "<invoke ") : TagMatch::No;
            const TagMatch antml_invoke_open = tools_ ? match_tag(look_, "<antml:invoke ") : TagMatch::No;
            const TagMatch fn_calls_open = tools_ ? match_tag(look_, "<function_calls>") : TagMatch::No;
            const TagMatch antml_fn_calls_open = tools_ ? match_tag(look_, "<antml:function_calls>") : TagMatch::No;
            const TagMatch fn_calls_close = after_invoke_ ? match_tag(look_, "</function_calls>") : TagMatch::No;
            const TagMatch antml_fn_calls_close = after_invoke_ ? match_tag(look_, "</antml:function_calls>") : TagMatch::No;
            const TagMatch stray_tool_close = after_invoke_ ? match_tag(look_, "</tool_call>") : TagMatch::No;
            if (think == TagMatch::Exact) {
                normal_ws_.clear();
                look_.clear();
                flush_text(events);
                mode_ = Mode::Think;
            } else if (tool == TagMatch::Exact || param_call == TagMatch::Exact) {
                tool_open_tag_ = look_;
                normal_ws_.clear();
                look_.clear();
                flush_text(events);
                mode_ = Mode::Tool;
                tool_raw_.clear();
            } else if (bare_param == TagMatch::Exact) {
                tool_open_tag_.clear();
                normal_ws_.clear();
                flush_text(events);
                mode_ = Mode::Tool;
                tool_raw_ = look_;
                look_.clear();
            } else if (invoke_open == TagMatch::Exact || antml_invoke_open == TagMatch::Exact) {
                normal_ws_.clear();
                flush_text(events);
                mode_ = Mode::Invoke;
                tool_raw_ = look_;
                look_.clear();
            } else if (fn_calls_open == TagMatch::Exact || antml_fn_calls_open == TagMatch::Exact) {
                if (!pending_fn_calls_open_.empty()) append_normal_string(pending_fn_calls_open_);
                pending_fn_calls_open_ = look_;
                look_.clear();
            } else if (fn_calls_close == TagMatch::Exact || antml_fn_calls_close == TagMatch::Exact ||
                       stray_tool_close == TagMatch::Exact) {
                normal_ws_.clear();
                look_.clear();
            } else if (think == TagMatch::No && tool == TagMatch::No &&
                       param_call == TagMatch::No && bare_param == TagMatch::No &&
                       invoke_open == TagMatch::No && antml_invoke_open == TagMatch::No &&
                       fn_calls_open == TagMatch::No && antml_fn_calls_open == TagMatch::No &&
                       fn_calls_close == TagMatch::No && antml_fn_calls_close == TagMatch::No &&
                       stray_tool_close == TagMatch::No) {
                if (!pending_fn_calls_open_.empty()) {
                    append_normal_string(pending_fn_calls_open_);
                    pending_fn_calls_open_.clear();
                }
                after_invoke_ = false;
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

        if (mode_ == Mode::Invoke) {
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
            const TagMatch close1 = match_tag(look_, "</invoke>");
            const TagMatch close2 = match_tag(look_, "</antml:invoke>");
            if (close1 == TagMatch::Exact || close2 == TagMatch::Exact) {
                tool_raw_ += look_;
                look_.clear();
                flush_text(events);
                ParsedToolCall parsed;
                if (parse_tool_call_payload(tool_raw_, next_tool_index_, parsed, tools_)) {
                    pending_fn_calls_open_.clear();
                    events.push_back({ChatOutputEvent::ToolCall, {}, parsed});
                    ++next_tool_index_;
                    emitted_tool_ = true;
                    after_invoke_ = true;
                } else {
                    if (!pending_fn_calls_open_.empty()) {
                        append_normal_string(pending_fn_calls_open_);
                        pending_fn_calls_open_.clear();
                    }
                    append_normal_string(tool_raw_);
                }
                tool_raw_.clear();
                mode_ = Mode::Normal;
            } else if (close1 == TagMatch::No && close2 == TagMatch::No) {
                tool_raw_ += look_;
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
            if (parse_tool_call_payload(tool_raw_, next_tool_index_, parsed, tools_)) {
                events.push_back({ChatOutputEvent::ToolCall, {}, parsed});
                ++next_tool_index_;
                emitted_tool_ = true;
            } else {
                append_normal_string(tool_open_tag_ + tool_raw_ + "</tool_call>");
            }
            tool_open_tag_.clear();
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

inline ParsedChatOutput parse_chat_output(const std::string& text, const JsonVal* tools = nullptr, bool prefilled = false) {
    ChatMarkupParser parser(tools);
    if (prefilled) parser.begin_reasoning();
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

// Lightweight state-machine logit mask that prevents two high-frequency tool-calling
// failures without adding measurable latency:
// 1. Inside <think>...</think>, ban tool-call opening tokens (<tool_call>, <invoke,
//    <function_calls>, [TOOL_CALLS]) so the model must close </think> before calling tools.
// 2. Immediately after <tool_call> (before <function= or {), ban <parameter= and
//    <parameter_call> so the model emits a proper function header instead of skipping it.
class ToolCallLogitGuard {
public:
    void init_from_pieces(const std::vector<std::string>& pieces) {
        // BPE can split a tag anywhere. Index tokens that complete each
        // possible prefix, including the empty prefix (one-piece tags).
        auto index = [&](auto& bans, std::initializer_list<std::string_view> tags) {
            bans.clear();
            for (const auto tag : tags) {
                for (size_t n = 0; n < tag.size(); ++n) {
                    auto& ids = bans.emplace_back(std::string(tag.substr(0, n)), std::vector<int32_t>{}).second;
                    for (size_t id = 0; id < pieces.size(); ++id) {
                        const auto& piece = pieces[id];
                        if (n ? piece.starts_with(tag.substr(n)) : piece.find(tag) != std::string::npos)
                            ids.push_back(static_cast<int32_t>(id));
                    }
                }
            }
        };
        index(think_bans_, {"<tool_call>", "<parameter_call>", "<invoke", "<function_calls>", "[TOOL_CALLS]"});
        index(header_bans_, {"<parameter=", "<parameter_call>", "<parameter "});
    }

    void reset(bool start_in_think = false) {
        in_think_ = start_in_think;
        awaiting_fn_header_ = false;
        tail_.clear();
    }

    void observe_piece(std::string_view piece) {
        tail_.append(piece.data(), piece.size());
        if (tail_.size() > 64) tail_.erase(0, tail_.size() - 64);

        const size_t open_think = tail_.rfind("<think>");
        const size_t close_think = tail_.rfind("</think>");
        if (open_think != std::string::npos &&
            (close_think == std::string::npos || open_think > close_think)) {
            in_think_ = true;
            awaiting_fn_header_ = false;
            return;
        }
        if (close_think != std::string::npos &&
            (open_think == std::string::npos || close_think > open_think)) {
            in_think_ = false;
        }
        if (in_think_) return;

        const size_t open_tc = tail_.rfind("<tool_call>");
        const size_t close_tc = tail_.rfind("</tool_call>");
        if (open_tc != std::string::npos &&
            (close_tc == std::string::npos || open_tc > close_tc)) {
            const std::string after = tail_.substr(open_tc + std::string("<tool_call>").size());
            if (after.find("<function=") != std::string::npos || after.find('{') != std::string::npos) {
                awaiting_fn_header_ = false;
            } else {
                awaiting_fn_header_ = true;
            }
        } else if (close_tc != std::string::npos) {
            awaiting_fn_header_ = false;
        }
    }

    bool in_think() const { return in_think_; }
    bool awaiting_fn_header() const { return awaiting_fn_header_; }

    void apply_logit_mask(float* logits, int vocab_size, float masked = -1e30f) const {
        if (!logits || vocab_size <= 0) return;
        if (!in_think_ && !awaiting_fn_header_) return;
        for (const auto& [prefix, ids] : in_think_ ? think_bans_ : header_bans_) {
            if (!tail_.ends_with(prefix)) continue;
            for (int32_t id : ids) {
                if (id >= 0 && id < vocab_size) logits[id] = masked;
            }
        }
    }

private:
    using Bans = std::vector<std::pair<std::string, std::vector<int32_t>>>;
    Bans think_bans_, header_bans_;
    bool in_think_ = false;
    bool awaiting_fn_header_ = false;
    std::string tail_;
};

} // namespace uka
