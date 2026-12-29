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

std::string render_text(const uka::JsonVal& root,
                        uka::ToolCallPromptFormat format = uka::ToolCallPromptFormat::LegacyJson) {
    std::vector<uka::PromptRenderPart> parts;
    std::string err;
    if (!uka::render_qwen_chat_prompt(root, parts, err, format)) {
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

void test_json_string_boundaries() {
    bool exact = true, rejected = true;
    for (int n = 0; n <= 33; ++n) {
        const std::string prefix(n, 'p');
        const std::string suffix = "日本語" + std::string(32, 's');
        const std::string special = "\"\\\b\f\n\r\t" + std::string("\0\x1f", 2);
        const std::string text = prefix + special + suffix;
        const std::string wire = prefix + R"(\"\\\b\f\n\r\t\u0000\u001f)" + suffix;
        uka::JsonVal value;
        exact &= uka::json_escape(text) == wire &&
                 uka::parse_json_document("\"" + wire + "\"", value) && value.sval == text;
        for (int control = 0; control < 32; ++control) {
            uka::JsonVal bad;
            rejected &= !uka::parse_json_document("\"" + prefix + char(control) + suffix + "\"", bad);
        }
        for (const char* end : {"", "\\", "\\u123", "\\uD800\"", "\\z\""}) {
            uka::JsonVal bad;
            rejected &= !uka::parse_json_document("\"" + prefix + end, bad);
        }
    }
    check(exact, "string runs preserve UTF-8, escapes and embedded nulls across block boundaries");
    check(rejected, "string runs reject raw controls, missing quotes and invalid escapes");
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
    const std::string batch = R"([TOOL_CALLS] [{"name":"a","arguments":{"k":["\"]",1]}},{"name":"b","arguments":"{}"}])";
    auto mixed = uka::parse_chat_output("text" + batch + R"(<tool_call>{"name":"c"}</tool_call>)");
    check(mixed.content == "text" && mixed.tool_calls.size() == 3 &&
          mixed.tool_calls[0].arguments == R"({"k":["\"]",1]})" &&
          mixed.tool_calls[1].name == "b" && mixed.tool_calls[2].index == 2,
          "Mistral array, escaped bracket and Qwen call");
    uka::ChatMarkupParser stream;
    std::vector<uka::ChatOutputEvent> events;
    for (char c : batch) stream.feed(std::string(1, c), events);
    check(events.size() == 2 && events[1].tool.index == 1, "stream array before EOF");
    for (std::string bad : {"[TOOL_CALLS] []", R"([TOOL_CALLS][{"name":"a"},{}])",
                            R"([TOOL_CALLS][{"name":"a","name":"b"}])",
                            R"([TOOL_CALLS][{"name":"a","arguments":"oops"}])",
                            "[TOOL_CALLS] [", "[TOOL_CALLS] prose", "[TOOL_C"}) {
        auto result = uka::parse_chat_output(bad);
        check(result.tool_calls.empty() && result.content == bad, "preserve invalid Mistral batch");
    }
    check(uka::parse_chat_output("<think>" + batch + "</think>").reasoning_content == batch,
          "Mistral markup in reasoning is inert");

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

void test_xml_output_parser() {
    const std::string input =
        "<tool_call>\n<function=bash>\n<parameter=command>\nfind . -maxdepth 1\n</parameter>\n</function>\n</tool_call>"
        "<tool_call><function=calc><parameter=expression>1+1</parameter><parameter=mode>fast</parameter></function></tool_call>";
    const uka::ParsedChatOutput parsed = uka::parse_chat_output(input);
    check(parsed.content.empty(), "XML tool-only output has no ordinary content");
    check(parsed.tool_calls.size() == 2, "multiple XML tool calls in one turn are parsed");
    if (parsed.tool_calls.size() == 2) {
        check(parsed.tool_calls[0].name == "bash" &&
              parsed.tool_calls[0].arguments == R"({"command":"find . -maxdepth 1"})",
              "XML tool call parses a single parameter");
        check(parsed.tool_calls[1].name == "calc" &&
              parsed.tool_calls[1].arguments == R"({"expression":"1+1","mode":"fast"})",
              "XML tool call parses multiple parameters");
    }
}

void test_xml_multiline_values() {
    const std::string input =
        "<tool_call>\n<function=bash>\n<parameter=command>\n\nfirst\nsecond\n\n</parameter>\n</function>\n</tool_call>";
    const uka::ParsedChatOutput parsed = uka::parse_chat_output(input);
    check(parsed.tool_calls.size() == 1 &&
          parsed.tool_calls[0].arguments == R"({"command":"\nfirst\nsecond\n"})",
          "XML multiline values trim exactly one outer newline");
}

void test_xml_schema_typed_parameters() {
    const uka::JsonVal tools_root = parse_json(R"({"tools":[{"type":"function","function":{"name":"complex","parameters":{"type":"object","properties":{
        "count":{"type":"number"},
        "enabled":{"type":"boolean"},
        "config":{"type":"object"},
        "items":{"type":"array"},
        "note":{"type":"string"},
        "broken":{"type":"object"}
    }}}}]})");
    const uka::JsonVal* tools = tools_root.get("tools");
    const std::string input =
        "<tool_call>\n<function=complex>\n"
        "<parameter=count>\n42.5\n</parameter>\n"
        "<parameter=enabled>\ntrue\n</parameter>\n"
        "<parameter=config>\n{\"z\":2,\"a\":1}\n</parameter>\n"
        "<parameter=items>\n[1,\"x\"]\n</parameter>\n"
        "<parameter=note>\ntrue\n</parameter>\n"
        "<parameter=broken>\n{not json\n</parameter>\n"
        "</function>\n</tool_call>";
    const uka::ParsedChatOutput parsed = uka::parse_chat_output(input, tools);
    check(parsed.tool_calls.size() == 1 &&
          parsed.tool_calls[0].arguments == R"({"broken":"{not json","config":{"a":1,"z":2},"count":42.5,"enabled":true,"items":[1,"x"],"note":"true"})",
          "XML parameters use schema types and keep invalid JSON as strings");
}

void test_split_streaming_xml_parser() {
    const uka::JsonVal tools_root = parse_json(R"({"tools":[{"type":"function","function":{"name":"complex","parameters":{"properties":{"count":{"type":"number"}},"type":"object"}}}]})");
    uka::ChatMarkupParser parser(tools_root.get("tools"));
    std::vector<uka::ChatOutputEvent> events;
    for (const std::string piece : {
             "Run <tool", "_call>\n<func", "tion=complex>\n<param",
             "eter=count>\n7\n</para", "meter>\n</function>\n</tool", "_call>"}) {
        parser.feed(piece, events);
    }
    parser.finish(events);
    std::string content;
    std::vector<uka::ParsedToolCall> tools;
    for (const auto& event : events) {
        if (event.type == uka::ChatOutputEvent::Content) content += event.text;
        if (event.type == uka::ChatOutputEvent::ToolCall) tools.push_back(event.tool);
    }
    check(content == "Run ", "split XML tool tags never leak into streamed content");
    check(tools.size() == 1 && tools[0].name == "complex" && tools[0].arguments == R"({"count":7})",
          "split XML tool call is parsed after the closing tag");
}

void test_malformed_xml_fallback() {
    const std::string unclosed =
        "<tool_call><function=bash><parameter=command>x</tool_call>";
    const uka::ParsedChatOutput missing_close = uka::parse_chat_output(unclosed);
    check(missing_close.tool_calls.size() == 1 &&
          missing_close.tool_calls[0].name == "bash" &&
          missing_close.tool_calls[0].arguments == R"({"command":"x"})",
          "unclosed XML parameter and function tags are recovered");
    const uka::JsonVal tools = parse_json(R"([
        {"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}
    ])");
    const std::string param_as_fn =
        "<tool_call>\n"
        "<parameter=bash>\n"
        "<parameter=command>\nls -la\n"
        "<parameter=timeout>\n300\n"
        "</tool_call>";
    const uka::ParsedChatOutput recovered = uka::parse_chat_output(param_as_fn, &tools);
    check(recovered.tool_calls.size() == 1 &&
          recovered.tool_calls[0].name == "bash" &&
          recovered.tool_calls[0].arguments == R"({"command":"ls -la","timeout":300})",
          "parameter tag matching a declared tool name with missing closing tags is recovered");
    const uka::ParsedChatOutput unknown_param_fn = uka::parse_chat_output(param_as_fn);
    check(unknown_param_fn.tool_calls.empty() && unknown_param_fn.content == param_as_fn,
          "parameter tag without a matching declared tool remains ordinary content");
    const std::string param_call_open =
        "<parameter_call>\n"
        "<function=bash>\n"
        "<parameter=command>\necho hi\n"
        "<parameter=timeout>\n90\n"
        "</tool_call>";
    const uka::ParsedChatOutput recovered_open = uka::parse_chat_output(param_call_open, &tools);
    check(recovered_open.tool_calls.size() == 1 &&
          recovered_open.tool_calls[0].name == "bash" &&
          recovered_open.tool_calls[0].arguments == R"({"command":"echo hi","timeout":90})",
          "<parameter_call> opening tag with missing closing tags is recovered");
    const uka::JsonVal multi_tools = parse_json(R"([
        {"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}},
        {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"}}}}},
        {"type":"function","function":{"name":"ls","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}
    ])");
    const std::string missing_fn_unique =
        "<tool_call>\n"
        "<parameter=command>\necho ok\n"
        "<parameter=timeout>\n30\n"
        "</tool_call>";
    const uka::ParsedChatOutput inferred = uka::parse_chat_output(missing_fn_unique, &multi_tools);
    check(inferred.tool_calls.size() == 1 &&
          inferred.tool_calls[0].name == "bash" &&
          inferred.tool_calls[0].arguments == R"({"command":"echo ok","timeout":30})",
          "missing <function=NAME> is inferred when exactly one tool matches all parameter keys");
    const std::string missing_fn_ambiguous =
        "<tool_call>\n<parameter=path>\n/tmp/a\n</tool_call>";
    const uka::ParsedChatOutput ambiguous = uka::parse_chat_output(missing_fn_ambiguous, &multi_tools);
    check(ambiguous.tool_calls.empty() && ambiguous.content == missing_fn_ambiguous,
          "missing <function=NAME> with ambiguous parameter keys stays plain text");
    const std::string attr_form =
        "<tool_call>\n<function=bash>\n<parameter name=\"command\">ls -la</parameter>\n"
        "<parameter name=\"timeout\">60</parameter>\n</function>\n</tool_call>";
    const uka::ParsedChatOutput attr_parsed = uka::parse_chat_output(attr_form, &multi_tools);
    check(attr_parsed.tool_calls.size() == 1 &&
          attr_parsed.tool_calls[0].name == "bash" &&
          attr_parsed.tool_calls[0].arguments == R"({"command":"ls -la","timeout":60})",
          "attribute form <parameter name=\"KEY\"> is parsed");
    const std::string bare_param_fn =
        "<parameter=bash>\n<parameter=command>\npwd\n<parameter=timeout>\n15\n";
    const uka::ParsedChatOutput bare_parsed = uka::parse_chat_output(bare_param_fn, &multi_tools);
    check(bare_parsed.tool_calls.size() == 1 &&
          bare_parsed.tool_calls[0].name == "bash" &&
          bare_parsed.tool_calls[0].arguments == R"({"command":"pwd","timeout":15})",
          "bare <parameter=NAME> without <tool_call> wrapper is recovered at end of message");
    const std::string in_think =
        "<think>\n<tool_call>\n<function=bash>\n<parameter=command>echo nope</parameter>\n</function>\n</tool_call>\n</think>\nDone.";
    const uka::ParsedChatOutput think_parsed = uka::parse_chat_output(in_think, &multi_tools);
    check(think_parsed.tool_calls.empty() && think_parsed.content == "Done.",
          "tool calls inside <think> blocks are never parsed");
    const std::string invoke_basic =
        "<invoke name=\"bash\">\n"
        "<parameter name=\"command\">cd /tmp/wine-test; sleep 10; tail -4 logs/regadd.log</parameter>\n"
        "<parameter name=\"timeout\">40</parameter>\n"
        "</invoke>";
    const uka::ParsedChatOutput invoke_parsed = uka::parse_chat_output(invoke_basic, &multi_tools);
    check(invoke_parsed.tool_calls.size() == 1 && invoke_parsed.content.empty() &&
          invoke_parsed.tool_calls[0].name == "bash" &&
          invoke_parsed.tool_calls[0].arguments ==
              R"({"command":"cd /tmp/wine-test; sleep 10; tail -4 logs/regadd.log","timeout":40})",
          "Anthropic-style <invoke> block is parsed with schema typing");
    const std::string invoke_two =
        "<function_calls>\n"
        "<invoke name=\"bash\"><parameter name=\"command\">pwd</parameter></invoke>\n"
        "<invoke name=\"read\"><parameter name=\"path\">/tmp/a</parameter><parameter name=\"offset\">5</parameter></invoke>\n"
        "</function_calls>";
    const uka::ParsedChatOutput invoke_two_parsed = uka::parse_chat_output(invoke_two, &multi_tools);
    check(invoke_two_parsed.tool_calls.size() == 2 && invoke_two_parsed.content.empty() &&
          invoke_two_parsed.tool_calls[0].name == "bash" &&
          invoke_two_parsed.tool_calls[0].arguments == R"({"command":"pwd"})" &&
          invoke_two_parsed.tool_calls[1].name == "read" &&
          invoke_two_parsed.tool_calls[1].arguments == R"({"offset":5,"path":"/tmp/a"})",
          "two <invoke> blocks wrapped in <function_calls> are parsed");
    const std::string invoke_antml =
        "<antml:function_calls>\n"
        "<antml:invoke name=\"bash\">\n"
        "<antml:parameter name=\"command\">echo antml</antml:parameter>\n"
        "<antml:parameter name=\"timeout\">12</antml:parameter>\n"
        "</antml:invoke>\n"
        "</antml:function_calls>";
    const uka::ParsedChatOutput invoke_antml_parsed = uka::parse_chat_output(invoke_antml, &multi_tools);
    check(invoke_antml_parsed.tool_calls.size() == 1 && invoke_antml_parsed.content.empty() &&
          invoke_antml_parsed.tool_calls[0].name == "bash" &&
          invoke_antml_parsed.tool_calls[0].arguments == R"({"command":"echo antml","timeout":12})",
          "antml:-prefixed <invoke> block is parsed");
    const std::string invoke_stray_close =
        "<invoke name=\"bash\">\n<parameter name=\"command\">ls</parameter>\n</invoke>\n</tool_call>";
    const uka::ParsedChatOutput invoke_stray_parsed = uka::parse_chat_output(invoke_stray_close, &multi_tools);
    check(invoke_stray_parsed.tool_calls.size() == 1 && invoke_stray_parsed.content.empty() &&
          invoke_stray_parsed.tool_calls[0].name == "bash" &&
          invoke_stray_parsed.tool_calls[0].arguments == R"({"command":"ls"})",
          "stray </tool_call> after </invoke> is consumed");
    const std::string invoke_unknown =
        "<invoke name=\"unknown_tool\"><parameter name=\"x\">1</parameter></invoke>";
    const uka::ParsedChatOutput invoke_unknown_parsed = uka::parse_chat_output(invoke_unknown, &multi_tools);
    check(invoke_unknown_parsed.tool_calls.empty() && invoke_unknown_parsed.content == invoke_unknown,
          "unknown tool name in <invoke> remains unchanged content");
    const std::string invoke_unterminated =
        "<invoke name=\"bash\"><parameter name=\"command\">ls</parameter>";
    const uka::ParsedChatOutput invoke_unterm_parsed = uka::parse_chat_output(invoke_unterminated, &multi_tools);
    check(invoke_unterm_parsed.tool_calls.empty() && invoke_unterm_parsed.content == invoke_unterminated,
          "unterminated <invoke> block remains unchanged content");

    uka::ToolCallLogitGuard guard;
    const std::vector<std::string> vocab = {
        "hello", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<function=", "<parameter=", "<parameter_call>", "<invoke", "[TOOL_CALLS]", "_call>", "=", "=>", "unchanged"
    };
    guard.init_from_pieces(vocab);
    guard.reset(true);
    std::vector<float> logits(vocab.size(), 1.0f);
    guard.apply_logit_mask(logits.data(), static_cast<int>(logits.size()));
    check(logits[3] < -1e20f && logits[8] < -1e20f && logits[9] < -1e20f && logits[2] == 1.0f,
          "ToolCallLogitGuard bans tool-call opening tokens inside <think>");
    guard.observe_piece("</think>\n<tool_call>\n");
    std::fill(logits.begin(), logits.end(), 1.0f);
    guard.apply_logit_mask(logits.data(), static_cast<int>(logits.size()));
    check(logits[6] < -1e20f && logits[7] < -1e20f && logits[5] == 1.0f,
          "ToolCallLogitGuard bans <parameter= immediately after <tool_call>");
    guard.observe_piece("<function=bash>\n");
    std::fill(logits.begin(), logits.end(), 1.0f);
    guard.apply_logit_mask(logits.data(), static_cast<int>(logits.size()));
    check(logits[6] == 1.0f && logits[5] == 1.0f,
          "ToolCallLogitGuard unmasks <parameter= once <function= header is emitted");
    guard.reset();
    guard.observe_piece("<thi");
    guard.observe_piece("nk>some text <tool");
    guard.apply_logit_mask(logits.data(), int(logits.size()));
    check(logits[10] < -1e20f && logits[11] == 1, "split tool opener is masked inside reasoning");
    guard.observe_piece("</think><tool_call>\n<parameter");
    std::fill(logits.begin(), logits.end(), 1);
    guard.apply_logit_mask(logits.data(), int(logits.size()));
    check(logits[11] < -1e20f && logits[12] < -1e20f && logits[13] == 1,
          "split parameter tag cannot precede function header");
    guard.reset();
    std::fill(logits.begin(), logits.end(), 1);
    guard.apply_logit_mask(logits.data(), int(logits.size()));
    check(logits[3] == 1 && logits[11] == 1, "reset clears previous request state");
    const std::string junk =
        "<tool_call><function=bash>junk</function></tool_call>";
    const uka::ParsedChatOutput bad_body = uka::parse_chat_output(junk);
    check(bad_body.tool_calls.empty() && bad_body.content == junk,
          "non-parameter XML function content remains ordinary content");
}

void test_native_xml_tools_prompt() {
    const uka::JsonVal root = parse_json(R"({
        "messages":[{"role":"system","content":"  Be precise.  "},{"role":"user","content":"Weather?"}],
        "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    })");
    const std::string expected =
        "<|im_start|>system\n"
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>\n"
        "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n"
        "</tools>"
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
        "</IMPORTANT>\n\n"
        "Be precise.<|im_end|>\n"
        "<|im_start|>user\nWeather?<|im_end|>\n"
        "<|im_start|>assistant\n";
    const std::string actual = render_text(root, uka::ToolCallPromptFormat::NativeXml);
    if (actual != expected) std::printf("actual:\n%s\n", actual.c_str());
    check(actual == expected, "native XML tools system prompt matches the model chat template");
}

void test_native_xml_history_byte_exact() {
    const uka::JsonVal root = parse_json(R"({
        "messages":[
          {"role":"user","content":"Weather?"},
          {"role":"assistant","content":"Checking.","tool_calls":[
            {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"units\":\"c\",\"city\":\"Paris\",\"details\":{\"wind\":4},\"active\":true}"}},
            {"id":"call_2","type":"function","function":{"name":"calc","arguments":"{}"}}
          ]},
          {"role":"tool","tool_call_id":"call_1","name":"get_weather","content":"72F"},
          {"role":"user","content":"thanks"}
        ]
    })");
    const std::string expected =
        "<|im_start|>user\nWeather?<|im_end|>\n"
        "<|im_start|>assistant\nChecking.\n\n"
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=units>\nc\n</parameter>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=details>\n{\"wind\": 4}\n</parameter>\n"
        "<parameter=active>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=calc>\n"
        "</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n72F\n</tool_response><|im_end|>\n"
        "<|im_start|>user\nthanks<|im_end|>\n"
        "<|im_start|>assistant\n";
    const std::string first = render_text(root, uka::ToolCallPromptFormat::NativeXml);
    const std::string second = render_text(root, uka::ToolCallPromptFormat::NativeXml);
    if (first != expected) std::printf("actual:\n%s\n", first.c_str());
    check(first == expected, "native XML assistant tool history matches the model chat template bytes");
    check(second == first, "native XML history rendering is byte-identical across repeated renders");
}

void test_embedded_chat_template_detection() {
    const uka::JsonVal root = parse_json(R"({
        "chat_template":"<function=example>\n<parameter=x>\n</parameter>\n</function>\n</tool_call>\nIf you choose to call a function ONLY reply in the following format with NO suffix\n<IMPORTANT>",
        "messages":[{"role":"user","content":"Weather?"}],
        "tools":[{"type":"function","function":{"name":"get_weather","parameters":{}}}]
    })");
    check(render_text(root).find("You have access to the following functions:") != std::string::npos,
          "an embedded native chat template selects the XML prompt path");
}

} // namespace

int main() {
    test_default_bind();
    test_canonical_json();
    test_json_string_boundaries();
    test_simple_prompt_regression();
    test_tools_prompt_deterministic();
    test_tool_choice();
    test_tool_history_prompt();
    test_output_parser();
    test_split_streaming_parser();
    test_malformed_and_nested_lt();
    test_xml_output_parser();
    test_xml_multiline_values();
    test_xml_schema_typed_parameters();
    test_split_streaming_xml_parser();
    test_malformed_xml_fallback();
    test_native_xml_tools_prompt();
    test_native_xml_history_byte_exact();
    test_embedded_chat_template_detection();
    return failures == 0 ? 0 : 1;
}
