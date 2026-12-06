#include "uka/server.hpp"
#include "uka/server_format.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    if (ok) {
        std::printf("PASS %s\n", name);
    } else {
        std::printf("FAIL %s\n", name);
        ++failures;
    }
}

uka::JsonVal parse_json(const std::string& text) {
    uka::JsonVal root;
    uka::JsonParser parser{text.data(), text.data() + text.size()};
    if (!parser.parse_value(root)) {
        std::printf("FAIL test JSON parse\n");
        ++failures;
    }
    return root;
}

std::string render_text(const uka::JsonVal& root) {
    std::vector<uka::PromptRenderPart> parts;
    std::string err;
    if (!uka::render_qwen_chat_prompt(root, parts, err)) {
        std::printf("FAIL render_qwen_chat_prompt: %s\n", err.c_str());
        ++failures;
        return {};
    }
    std::string out;
    for (const auto& part : parts) {
        if (!part.image_url) out += part.text;
    }
    return out;
}

void test_default_bind() {
    uka::ServerConfig cfg;
    check(cfg.host == "127.0.0.1", "default bind is loopback");
}

void test_canonical_json() {
    const uka::JsonVal value = parse_json(R"({"b":1,"a":{"z":2,"y":[true,null,"x"]}})");
    check(uka::json_canonical(value) == R"({"a":{"y":[true,null,"x"],"z":2},"b":1})",
          "canonical JSON sorts object keys recursively");
}

void test_simple_prompt_regression() {
    const uka::JsonVal root = parse_json(R"({"messages":[{"role":"user","content":"Hello"}]})");
    check(render_text(root) == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
          "simple chat prompt keeps legacy byte format");
}

void test_tools_prompt_deterministic() {
    const uka::JsonVal first = parse_json(R"({
        "messages":[{"role":"system","content":"Be precise."},{"role":"user","content":"Weather?"}],
        "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
    })");
    const uka::JsonVal reordered = parse_json(R"({
        "tools":[{"function":{"parameters":{"properties":{"city":{"type":"string"}},"type":"object"},"description":"Get weather","name":"get_weather"},"type":"function"}],
        "messages":[{"content":"Be precise.","role":"system"},{"content":"Weather?","role":"user"}]
    })");
    const std::string a = render_text(first);
    const std::string b = render_text(reordered);
    check(a == b, "tools prompt is stable across JSON key order");
    check(a.find("<|im_start|>system\nBe precise.\n\n# Tools\n\n") == 0,
          "tools are added to the first system message");
    check(a.find("<tools>\n{\"function\":{\"description\":\"Get weather\",\"name\":\"get_weather\"") != std::string::npos,
          "tool definitions are canonically serialized inside tools tags");
    check(a.find("</tools>\n\nFor each function call") != std::string::npos,
          "Qwen tool-call instructions are rendered");
}

void test_tool_choice() {
    const uka::JsonVal base = parse_json(R"({
        "messages":[{"role":"user","content":"Weather?"}],
        "tools":[{"type":"function","function":{"name":"get_weather","parameters":{}}}],
        "tool_choice":"none"
    })");
    check(render_text(base).find("<tools>") == std::string::npos,
          "tool_choice none omits tool definitions");

    const uka::JsonVal forced = parse_json(R"({
        "messages":[{"role":"user","content":"Weather?"}],
        "tools":[{"type":"function","function":{"name":"get_weather","parameters":{}}}],
        "tool_choice":{"type":"function","function":{"name":"get_weather"}}
    })");
    check(render_text(forced).find("You must call the function \"get_weather\"") != std::string::npos,
          "specific tool_choice adds a deterministic function hint");
}

void test_tool_history_prompt() {
    const uka::JsonVal root = parse_json(R"({
        "messages":[
          {"role":"user","content":"Weather?"},
          {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
          {"role":"tool","tool_call_id":"call_1","name":"get_weather","content":"72F"},
          {"role":"tool","tool_call_id":"call_2","name":"get_weather","content":"sunny"},
          {"role":"user","content":"thanks"}
        ]
    })");
    const std::string expected =
        "<|im_start|>user\nWeather?<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}\n</tool_call>"
        "<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n72F\n</tool_response>\n"
        "<tool_response>\nsunny\n</tool_response><|im_end|>\n"
        "<|im_start|>user\nthanks<|im_end|>\n"
        "<|im_start|>assistant\n";
    const std::string actual = render_text(root);
    if (actual != expected) std::printf("actual:\n%s\n", actual.c_str());
    check(actual == expected, "assistant tool_calls and grouped tool responses use Qwen format");
}

void test_output_parser() {
    const std::string input =
        "<think>why</think>\n\nAnswer"
        "<tool_call>{\"name\":\"one\",\"arguments\":{\"b\":2,\"a\":1}}</tool_call>\n"
        "<tool_call>{\"name\":\"two\",\"arguments\":\"{\\\"x\\\":3}\"}</tool_call>";
    const uka::ParsedChatOutput parsed = uka::parse_chat_output(input);
    check(parsed.reasoning_content == "why", "think block becomes reasoning_content");
    check(parsed.content == "Answer", "content excludes think and tool-call markup");
    check(parsed.tool_calls.size() == 2, "multiple tool calls are parsed");
    if (parsed.tool_calls.size() == 2) {
        check(parsed.tool_calls[0].name == "one" && parsed.tool_calls[0].arguments == R"({"a":1,"b":2})",
              "object arguments are canonical JSON strings");
        check(parsed.tool_calls[1].name == "two" && parsed.tool_calls[1].arguments == R"({"x":3})",
              "string arguments are preserved");
    }
}

void test_split_streaming_parser() {
    uka::ChatMarkupParser parser;
    std::vector<uka::ChatOutputEvent> events;
    for (const std::string piece : {
             "<th", "ink>sp", "lit</th", "ink>Hel", "lo<tool", "_c",
             "all>\n{\"name\":\"f\",\"argum", "ents\":{\"z\":1}}\n</tool", "_call>"}) {
        parser.feed(piece, events);
    }
    parser.finish(events);
    std::string content;
    std::string reasoning;
    std::vector<uka::ParsedToolCall> tools;
    for (const auto& event : events) {
        if (event.type == uka::ChatOutputEvent::Content) content += event.text;
        if (event.type == uka::ChatOutputEvent::Reasoning) reasoning += event.text;
        if (event.type == uka::ChatOutputEvent::ToolCall) tools.push_back(event.tool);
    }
    check(reasoning == "split", "split think tags produce reasoning increments");
    check(content == "Hello", "split tool tags never leak into content");
    check(tools.size() == 1 && tools[0].name == "f" && tools[0].arguments == R"({"z":1})",
          "split tool-call JSON is parsed after the closing tag");
}

void test_malformed_and_nested_lt() {
    const uka::ParsedChatOutput nested = uka::parse_chat_output("<<think>x</think>");
    check(nested.content == "<" && nested.reasoning_content == "x",
          "a stray less-than does not hide a following think tag");
    const uka::ParsedChatOutput malformed = uka::parse_chat_output("<tool_call>{not json}</tool_call>");
    check(malformed.tool_calls.empty() && malformed.content == "<tool_call>{not json}</tool_call>",
          "malformed tool JSON remains ordinary content");
}

} // namespace

int main() {
    test_default_bind();
    test_canonical_json();
    test_simple_prompt_regression();
    test_tools_prompt_deterministic();
    test_tool_choice();
    test_tool_history_prompt();
    test_output_parser();
    test_split_streaming_parser();
    test_malformed_and_nested_lt();
    return failures == 0 ? 0 : 1;
}
