#pragma once

#include "uka/glimmer_json.hpp"
#include "uka/reasoning.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// Rendering and parsing for the official Muse Glimmer 1.5 chat template.
//
// The template is a Jinja file, but its structure is small and fixed:
//   <|begin_of_text|><|start|>system<|message|>...<|eot|>
//   <|start|>user<|message|>...<|eot|>
//   <|start|>assistant to=user<|message|>...<|eot|>
// Assistant tool calls use the `atem:function_calls` XML-ish block.
namespace uka::glimmer {

struct GlimmerToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object text
};

struct GlimmerToolDef {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON object text; empty means no parameters
};

struct GlimmerChatMessage {
    std::string role; // system | developer | user | assistant | tool
    std::string content;
    std::string name;
    std::string tool_call_id;
    std::string reasoning_content;
    std::vector<GlimmerToolCall> tool_calls;
};

struct GlimmerChatOptions {
    int reasoning_strength = 512;
    std::string cutoff_date = "2026-02-28";
    std::string current_date; // empty means today's local date
    bool add_generation_prompt = true;
};

struct GlimmerAssistantOutput {
    std::string content;
    std::string reasoning;
    std::vector<GlimmerToolCall> tool_calls;
    bool end_of_turn = true;
};

bool glimmer_prepare(const std::vector<GlimmerChatMessage>& messages,
                     const reasoning::Options& request, GlimmerChatOptions& options,
                     std::string& error);

// Renders the full prompt, including the leading <|begin_of_text|>.
std::string glimmer_render_chat(const std::vector<GlimmerChatMessage>& messages,
                                const std::vector<GlimmerToolDef>& tools,
                                const GlimmerChatOptions& options);

// Parses the decoded generation (special tokens kept) into content/reasoning
// and any atem tool calls.  `fallback_tool_name` is used when an invoke block
// has no name attribute.
GlimmerAssistantOutput glimmer_parse_assistant(std::string_view raw,
                                               std::string_view fallback_tool_name = {});

// JSON helpers shared by the renderer and the HTTP server.
std::string glimmer_json_escape(std::string_view text);
std::string glimmer_json_dump(const JsonValue& value);

} // namespace uka::glimmer
