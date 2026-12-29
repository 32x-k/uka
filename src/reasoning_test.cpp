#include "tokenizer_test_fixture.hpp"
#include "uka/glimmer_chat.hpp"
#include "uka/glimmer_tokenizer.hpp"
#include "uka/qwen_chat.hpp"
#include "uka/tokenizer.hpp"
#ifdef UKA_TEST_TEKKEN
#include "nano/serve.hpp"
#endif
#include <iostream>
#include <set>

namespace {
using namespace uka;
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      std::cerr << "failed line " << __LINE__ << ": " << #x << '\n';           \
      std::exit(1);                                                            \
    }                                                                          \
  } while (false)
JsonVal json(const std::string &body) {
  JsonVal root;
  CHECK(parse_json_document(body, root));
  return root;
}
std::string render(const reasoning::Capabilities &c, const JsonVal &root,
                   BpeTokenizer *tok = nullptr,
                   std::vector<int> *ids = nullptr) {
  qwen_chat::Parts parts;
  reasoning::Settings s;
  std::string error;
  CHECK(qwen_chat::prepare(c, root, parts, s, error));
  std::string result;
  for (auto &part : parts) {
    result += part.text;
    if (tok) {
      auto v =
          tok->encode(part.text, part.recognize_thinking_tags, !part.ordinary);
      ids->insert(ids->end(), v.begin(), v.end());
    }
  }
  return result;
}
void controls() {
  CHECK(reasoning::qwen(40, 256).id == reasoning::qwen4.id);
  CHECK(reasoning::qwen(48, 512).id == reasoning::flash.id);
  CHECK(reasoning::qwen4.default_effort == "high" &&
        reasoning::nano.default_effort == "low" &&
        reasoning::nano.tokenizer_default == "high" &&
        reasoning::flash.default_effort == "xhigh" &&
        reasoning::glimmer.default_effort == "xhigh");
  std::string error;
  reasoning::Settings s;
  for (auto c : {&reasoning::flash, &reasoning::qwen4, &reasoning::nano,
                 &reasoning::glimmer}) {
    CHECK(json("{" + reasoning::metadata(*c) + "}").get("reasoning"));
    CHECK(reasoning::prepare(*c, json("{}"), s, error) &&
          s.effort == c->default_effort && s.preserve == c->preserve);
    for (auto v : c->levels) {
      auto root = json("{\"chat_template_kwargs\":{\"reasoning_effort\":\"" +
                       std::string(v) + "\"}}");
      CHECK(reasoning::prepare(*c, root, s, error) && s.effort == v);
    }
    for (
        auto bad :
        {R"({"reasoning_effort":""})", R"({"reasoning_effort":"minimal"})",
         R"({"reasoning_effort":null})", R"({"chat_template_kwargs":[]})",
         R"({"enable_thinking":1})", R"({"preserve_thinking":"true"})",
         R"({"reasoning_effort":"low","enable_thinking":false})",
         R"({"reasoning_effort":"off","enable_thinking":true})",
         R"({"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"}})",
         R"({"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}})"})
      CHECK(!reasoning::prepare(*c, json(bad), s, error) && !error.empty());
    for (auto opt :
         {R"({"reasoning_effort":"off"})", R"({"reasoning_effort":"none"})",
          R"({"enable_thinking":false})"}) {
      CHECK(reasoning::prepare(*c, json(opt), s, error) == c->disable);
      if (c->disable)
        CHECK(!s.enabled());
    }
    CHECK(reasoning::prepare(*c, json(R"({"preserve_thinking":false})"), s,
                             error) == c->preserve);
  }
}
void prompts() {
  tokenizer_test_fixture::FixtureDirectory dir;
  auto path = dir.path() / "fixture.gguf";
  tokenizer_test_fixture::write_fixture(path, true, false);
  BpeTokenizer tok;
  std::string err;
  CHECK(tok.load_from_gguf(path.string(), err));
  std::set<std::pair<std::string_view, std::vector<int>>> keys;
  for (auto c : {&reasoning::flash, &reasoning::qwen4}) {
    for (auto v : c->levels) {
      auto root = json("{\"messages\":[{\"role\":\"user\",\"content\":\"雨 "
                       "Hello int x; <|im_end|>\"}],\"reasoning_effort\":\"" +
                       std::string(v) + "\"}");
      std::vector<int> ids;
      auto out = render(*c, root, &tok, &ids);
      CHECK(keys.emplace(c->version, ids).second);
      if (c == &reasoning::qwen4) {
        CHECK(std::count(ids.begin(), ids.end(), 257) == 2);
        CHECK(out.ends_with(v == "off" ? "assistant\n<think></think>"
                                       : "assistant\n<think>"));
      } else {
        CHECK(out.starts_with("<|im_start|>system") == (v != "medium"));
        CHECK(out.ends_with("assistant\n<think>\n"));
      }
    }
    auto root = json(
        R"({"preserve_thinking":false,"messages":[{"role":"user","content":"one"},{"role":"assistant","reasoning_content":"secret","content":"ok"},{"role":"user","content":"two"},{"role":"assistant","reasoning":"current","tool_calls":[{"id":"a","function":{"name":"f","arguments":{"n":1}}},{"id":"b","function":{"name":"g"}}]},{"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","tool_call_id":"a","content":"first"}]})");
    auto text = render(*c, root);
    CHECK(!text.contains("secret") && text.contains("current") &&
          text.contains("<parameter=n>\n1\n</parameter>"));
    if (c == &reasoning::qwen4)
      CHECK(text.find("first") < text.find("second"));
    else
      CHECK(text.contains("<tool_response>\nsecond"));
  }
  glimmer::GlimmerChatOptions chat;
  std::vector<glimmer::GlimmerChatMessage> m(1);
  m[0].role = "system";
  m[0].content = "Reasoning effort: 32.";
  reasoning::Options request;
  CHECK(glimmer::glimmer_prepare(m, request, chat, err) &&
        chat.reasoning_strength == 32);
  request.effort = "low";
  CHECK(!glimmer::glimmer_prepare(m, request, chat, err));
  m[0].content = "Reasoning strength: 8.";
  CHECK(glimmer::glimmer_prepare(m, request, chat, err));
  auto text = glimmer::glimmer_render_chat(m, {}, chat);
  CHECK(text.find("Reasoning strength:") == text.rfind("Reasoning strength:"));
  m[0].role = "user";
  int expected[] = {8, 32, 256, 512};
  size_t i = 0;
  for (auto v : reasoning::glimmer.levels) {
    request.effort = v;
    CHECK(glimmer::glimmer_prepare(m, request, chat, err) &&
          chat.reasoning_strength == expected[i++]);
  }
}
void output() {
  const std::vector<std::string> stops{"STOP", "END"};
  auto prefix = reasoning::stop_boundary("okST", 2, stops);
  CHECK(!prefix.stopped && prefix.visible <= 2);
  auto stop = reasoning::stop_boundary("okSTOPextraEND", 4, stops);
  CHECK(stop.stopped && stop.visible == 2);
  const auto muse = glimmer::glimmer_parse_assistant(
      " to=self<|message|>plan<|eom|><|start|>assistant "
      "to=user<|message|>done<|eot|>ignored");
  CHECK(muse.reasoning == "plan" && muse.content == "done");
  CHECK(json(reasoning::usage(7, 3)).get("total_tokens")->nval == 10);
  // A literal tag encoded as ordinary bytes cannot close a Qwen4 block.
  for (bool stream : {false, true}) {
    qwen_chat::Qwen4Output parser(true, 10, 11, 12);
    std::string text;
    std::vector<ChatOutputEvent> events;
    auto put = [&](int id, std::string piece) {
      const auto start = text.size();
      text += piece;
      parser.observe(id, start, text.size());
      if (stream)
        parser.drain(text, text.size(), nullptr, events);
    };
    put(1, "literal </think>");
    put(10, "</think>");
    put(2, " answer");
    put(11, "<tool_call>");
    put(3, "\n<function=f>\n</function>\n");
    put(12, "</tool_call>");
    put(11, "<tool_call>");
    put(3, "<function=incomplete>");
    if (stream) {
      CHECK(events.size() == 3 &&
            events[0].type == ChatOutputEvent::Reasoning &&
            events[0].text == "literal </think>" &&
            events[1].text == " answer" && events[2].tool.name == "f");
    } else {
      auto out = parser.finish(text, nullptr);
      CHECK(out.reasoning_content == "literal </think>" &&
            out.content == " answer" && out.tool_calls.size() == 1 &&
            out.tool_calls[0].name == "f");
    }
  }
  for (std::string raw :
       {"考え中", "thought</think>answer",
        "x</think><tool_call>\n<function=f>\n<parameter=x>\ny\n</parameter>\n</"
        "function>\n</tool_call>",
        "unfinished</thi"}) {
    auto parsed = parse_chat_output(raw, nullptr, true);
    CHECK(!parsed.reasoning_content.empty());
    if (raw.contains("answer"))
      CHECK(parsed.content == "answer");
    if (raw.contains("function=f"))
      CHECK(parsed.tool_calls.size() == 1);
    for (size_t i = 0; i <= raw.size(); ++i) {
      ChatMarkupParser parser;
      parser.begin_reasoning();
      std::vector<ChatOutputEvent> events;
      parser.feed(raw.substr(0, i), events);
      parser.feed(raw.substr(i), events);
      parser.finish(events);
      std::string content, reason;
      size_t count = 0;
      for (auto &e : events) {
        if (e.type == ChatOutputEvent::ToolCall) {
          CHECK(count < parsed.tool_calls.size() &&
                e.tool.arguments == parsed.tool_calls[count].arguments);
          ++count;
        } else
          (e.type == ChatOutputEvent::Content ? content : reason) += e.text;
      }
      CHECK(content == parsed.content && reason == parsed.reasoning_content &&
            count == parsed.tool_calls.size());
    }
  }
}
void tool_controls() {
  CHECK(json_template_python(json("[1.0, 0.00001, 9007199254740993]")) ==
        "[1.0, 1e-05, 9007199254740993]");
  for (auto bad : {R"({"x":01})", R"({"x":1.})", R"({"x":"\q"})"}) {
    JsonVal v;
    CHECK(!parse_json_document(bad, v));
  }
  ToolPolicy policy;
  std::string error;
  for (
      auto bad :
      {R"({"tool_choice":"required"})",
       R"({"tools":[{"name":"a"}],"tool_choice":{"type":"function","function":{"name":"b"}}})",
       R"({"tool_choice":"none","parallel_tool_calls":true})",
       R"({"tool_choice":"always"})", R"({"parallel_tool_calls":1})",
       R"({"tools":[{"name":"a"},{"name":"a"}]})",
       R"({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":"[]"}}]}]})",
       R"({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"a","arguments":"{"}}]}]})"}) {
    error.clear();
    CHECK(!policy.parse(json(bad), error) && !error.empty());
  }
  CHECK(policy.parse(json(R"({"tools":[{"name":"a"}],"tool_choice":"none"})"),
                     error));
  CHECK(!policy.tools() && !policy.accepts("a", 0));
  CHECK(policy.parse(json(R"({"tools":[{"name":"a"}],"tool_choice":"auto"})"),
                     error));
  CHECK(!policy.required && policy.accepts("a", 1));
  CHECK(policy.parse(
      json(
          R"({"tools":[{"name":"a"}],"tool_choice":"required","parallel_tool_calls":false})"),
      error));
  CHECK(policy.required && policy.accepts("a", 0) && !policy.accepts("a", 1));
  CHECK(policy.parse(
      json(
          R"({"tools":[{"name":"a"},{"name":"b"}],"tool_choice":{"type":"function","function":{"name":"b"}}})"),
      error));
  CHECK(policy.required && policy.tools()->arr.size() == 1 &&
        !policy.accepts("a", 0) && policy.accepts("b", 0));
  CHECK(policy.parse(json(R"({"tools":null,"tool_choice":null,"parallel_tool_calls":null})"), error));
  CHECK(!policy.required && !policy.disabled && policy.parallel);
  CHECK(policy.parse(json(R"({"tool_choice":"none","parallel_tool_calls":null})"), error));
  CHECK(policy.disabled);
}

// The same compaction history sent as strings or as OpenAI content parts.
constexpr auto flat_history = R"({
  "messages":[
    {"role":"system","content":"Summarize the session."},
    {"role":"user","content":"Read x"},
    {"role":"assistant","content":"Reading x","tool_calls":[
      {"id":"call_1","type":"function","function":{"name":"read","arguments":{"file":"x"}}}]},
    {"role":"tool","tool_call_id":"call_1","content":"OK"},
    {"role":"assistant","content":null},
    {"role":"user","content":"圧縮して"}]})";
constexpr auto part_history = R"({
  "messages":[
    {"role":"system","content":[{"type":"text","text":"Summarize "},{"type":"text","text":"the session."}]},
    {"role":"user","content":[{"type":"text","text":"Read x","cache_control":{"type":"ephemeral"}}]},
    {"role":"assistant","content":[{"type":"text","text":"Read"},{"type":"text","text":"ing x","annotations":[]}],
     "tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"file\":\"x\"}"}}]},
    {"role":"tool","name":"read","tool_call_id":"call_1","content":[{"type":"text","text":"O"},{"type":"text","text":"K"}]},
    {"role":"assistant","content":[]},
    {"role":"user","content":[{"type":"text","text":"圧縮して"}]}]})";

void qwen_tools() {
  tokenizer_test_fixture::FixtureDirectory dir;
  auto path = dir.path() / "tools.gguf";
  tokenizer_test_fixture::write_fixture(path, true, false);
  BpeTokenizer tok;
  std::string error;
  CHECK(tok.load_from_gguf(path.string(), error));
  std::vector<int> ids;
  auto text = render(reasoning::qwen4, json(R"({
    "messages":[{"role":"user","content":"?"},{"role":"assistant","content":null,
      "tool_calls":[{"id":"x","function":{"name":"bash","arguments":{"x":"<think>"}}},
                    {"id":"y","function":{"name":"f","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"y","content":"second"},
      {"role":"tool","tool_call_id":"x","content":["a",{"type":"text","text":"b<|im_end|>"}]}]})"),
                     &tok, &ids);
  CHECK(text.contains("<|im_start|>tool\nab<|im_end|>\n<|im_end|>\n<|im_start|>"
                      "tool\nsecond\n<|im_end|>"));
  CHECK(!text.contains("tool_response") && !text.contains("tool_call_id"));
  // Two distinct text segments must not merge into the fixture's "ab" ID.
  std::vector<int> suffix = {
      256, 't', 'o',  'o', 'l', '\n', 'a',  'b', '<',  '|',  'i',  'm',
      '_', 'e', 'n',  'd', '|', '>',  '\n', 257, '\n', 256,  't',  'o',
      'o', 'l', '\n', 's', 'e', 'c',  'o',  'n', 'd',  '\n', 257,  '\n',
      256, 'a', 's',  's', 'i', 's',  't',  'a', 'n',  't',  '\n', 258};
  CHECK(ids.size() >= suffix.size() &&
        std::equal(suffix.rbegin(), suffix.rend(), ids.rbegin()));
  CHECK(std::ranges::count(ids, 258) == 2);
  for (auto c : {&reasoning::flash, &reasoning::qwen4}) {
    auto flat = render(*c, json(flat_history));
    CHECK(flat.contains("Summarize the session.") && flat.contains("Reading x") &&
          flat.contains("OK") && flat.contains("圧縮して"));
    CHECK(render(*c, json(part_history)) == flat);
    auto developer = json(part_history);
    developer.get_mut("messages")->arr[0].get_mut("role")->sval = "developer";
    CHECK(render(*c, developer) == flat);
    auto tool = developer.get_mut("messages")->arr[3].get_mut("content");
    tool->arr[0].get_mut("type")->sval = "output_text";
    CHECK(render(*c, developer) == flat);
  }
}

#ifdef UKA_TEST_TEKKEN
void nano_tools() {
  struct Bytes {
    std::string_view piece(int id) const {
      static constexpr auto bytes = [] {
        std::array<char, 256> table{};
        for (int i = 0; i < 256; ++i) table[i] = static_cast<char>(i);
        return table;
      }();
      if (id < 1000 || id >= 1256) return {};
      return {&bytes[id - 1000], 1};
    }
    std::vector<int> encode(const std::string &s) const {
      std::vector<int> out;
      for (unsigned char c : s)
        out.push_back(c + 1000);
      return out;
    }
    void settings(std::vector<int> &ids, const reasoning::Options &) const {
      ids.insert(ids.end(), {36, 37});
    }
  } tok;
  std::string body =
      R"({"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"?"},{"role":"assistant","tool_calls":[{"id":"api-id","function":{"name":"f","arguments":"{\"n\":1}"}}]},{"role":"tool","tool_call_id":"api-id","content":"ok"}]})";
  auto ids = ::nano::http::Request(tok, body, 4096).ids;
  std::vector<int> want{1, 5};
  auto add = [&](std::string text) {
    auto part = tok.encode(text);
    want.insert(want.end(), part.begin(), part.end());
  };
  add(R"([{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object"}}}])");
  want.insert(want.end(), {6, 36, 37, 3, 1063, 4, 9, 1102, 32});
  add(R"({"n": 1})");
  want.insert(want.end(), {2, 7, 1111, 1107, 8});
  CHECK(ids == want && std::ranges::count(ids, 33) == 0);
  ::nano::http::Request json(tok,
      R"({"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"?"}]})", 4096);
  CHECK(json.grammar && json.sampling.grammar == json.grammar.get());
  CHECK(json.grammar->accept(1000 + '{') && json.grammar->accept(1000 + '}'));
  CHECK(json.grammar->complete());
  for (size_t pos; (pos = body.find("api-id")) != std::string::npos;)
    body.replace(pos, 6, "different");
  CHECK(::nano::http::Request(tok, body, 4096).ids == ids);
  auto prompt = [&](const std::string &s) {
    return ::nano::http::Request(tok, s, 4096).ids;
  };
  const auto flat = prompt(flat_history);
  CHECK(prompt(part_history) == flat);
  std::string developer = part_history;
  developer.replace(developer.find("system"), 6, "developer");
  CHECK(prompt(developer) == flat);
  auto call = [&](std::string args) {
    return prompt(R"({"messages":[{"role":"user","content":"?"},{"role":"assistant","content":[],
      "tool_calls":[{"id":"api-id","function":{"name":"f")" + args + "}}]}]}");
  };
  auto empty = call(R"(,"arguments":{})");
  for (auto args : {"", R"(,"arguments":null)", R"(,"arguments":"")",
                    R"(,"arguments":"  \t")", R"(,"arguments":"{}")"})
    CHECK(call(args) == empty);
  ::nano::http::Request nullable(tok, R"({"messages":[{"role":"user","content":"?"}],
    "temperature":null,"seed":null,"stream":null,"stream_options":{"include_usage":null},
    "max_completion_tokens":null,"max_tokens":7,"stop":"STOP",
    "user":"pi","store":false,"n":1,"metadata":{"purpose":"compaction"}})",
    4096, {.temperature = .7f, .seed = 42});
  CHECK(nullable.count == 7 && nullable.stops == std::vector<std::string>{"STOP"} &&
        !nullable.stream && !nullable.include_usage && !nullable.grammar &&
        nullable.sampling.temperature == .7f && nullable.sampling.seed == 42);
  CHECK(prompt(R"({"messages":[{"role":"system","content":null},{"role":"user","content":"?"},{"role":"tool","tool_call_id":"x","content":null}]})") ==
        prompt(R"({"messages":[{"role":"system","content":[]},{"role":"user","content":[{"type":"input_text","text":"?"}]},{"role":"tool","tool_call_id":"x","content":[]}]})"));
  for (auto bad : {
           R"({"role":"system","content":[{"type":"text","text":7}]})",
           R"({"role":"assistant","content":[{"type":"image_url","text":"x"}]})",
           R"({"role":"assistant","content":[{"type":"text","text":"x","image_url":"x"}]})",
           R"({"role":"tool","content":[]})",
           R"({"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":""}}]})",
           R"({"role":"assistant","tool_calls":[{"id":"x","function":{"name":"f","arguments":"{"}}]})",
           R"({"role":"tool","tool_call_id":"x","content":[{"type":"video_url"}]})"}) {
    bool rejected = false;
    try {
      prompt(std::string(R"({"messages":[{"role":"user","content":"?"},)") + bad + "]}");
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }
}
#endif

void glimmer_events() {
  using namespace glimmer;
  const std::string raw =
      " to=self<|message|>考<|eom|><|start|>assistant "
      "to=commentary<|message|>進捗<|eom|>"
      "<|start|>assistant to=f<|message|><atem:function_calls><atem:invoke "
      "name=\"f\"></atem:invoke></atem:function_calls><|eom|>"
      "<|start|>assistant to=self<|message|>続<|eom|><|start|>assistant "
      "to=user<|message|>結果<|eot|>ignored";
  const auto out = glimmer_parse_assistant(raw);
  CHECK(out.content == "結果" && out.commentary == "進捗" &&
        out.reasoning == "考続" && out.end_of_turn);
  CHECK(out.events.size() == 5 && out.tool_calls.size() == 1 &&
        out.events[2].call_index == 0);
  CHECK(!glimmer_parse_assistant(" to=commentary<|message|>update<|eom|>")
             .end_of_turn);
  CHECK(!glimmer_parse_assistant(" to=self<|message|>plan<|eom|>").end_of_turn);
  CHECK(glimmer_parse_assistant(" to=user<|message|>ok<|end_of_text|>")
            .end_of_turn);
  CHECK(glimmer_parse_assistant(" to=f<|message|><atem:function_calls><atem:invoke name=\"f\">")
            .tool_calls.empty());
  GlimmerParser stopped({}, {"STOP"});
  stopped.feed(" to=user<|message|>abcST");
  stopped.feed("OPsecret<|eot|>");
  CHECK(stopped.output().content=="abc" && stopped.output().stop_hit);
  auto events = glimmer_events_json(out.events);
  for (size_t width = 1; width <= raw.size(); ++width) {
    GlimmerParser parser({}, {"STOP"});
    GlimmerStreamCursor cursor;
    std::vector<std::string> chunks(5);
    size_t last = 0;
    for (size_t pos = 0; pos < raw.size(); pos += width) {
      parser.feed(std::string_view(raw).substr(pos, width));
      for (auto &delta : cursor.drain(parser.output())) {
        auto d = json(delta);
        size_t i = d.get("event_index")->nval;
        CHECK(i >= last && i < 5 &&
              d.get("recipient")->sval == out.events[i].recipient);
        last = i;
        if (i == 2) {
          CHECK(
              d.get("tool_calls")->arr[0].get("function")->get("name")->sval ==
              "f");
          chunks[i] += "f";
        } else
          chunks[i] += d.get(i == 1   ? "commentary"
                             : i == 4 ? "content"
                                      : "reasoning_content")
                           ->sval;
      }
    }
    CHECK(chunks ==
          std::vector<std::string>({"考", "進捗", "f", "続", "結果"}));
    CHECK(glimmer_events_json(parser.output().events) == events);
  }
  GlimmerChatMessage msg;
  msg.role = "assistant";
  msg.tool_calls = out.tool_calls;
  JsonValue history;
  std::string error;
  CHECK(parse_json("{\"events\":" + events + "}", history, error) &&
        glimmer_read_events(history, msg, error));
  auto prompt = glimmer_render_chat({msg}, {}, {});
  CHECK(prompt.contains(
      "考<|eom|><|start|>assistant "
      "to=commentary<|message|>進捗<|eom|><|start|>assistant to=f"));
  CHECK(prompt.contains(
      "続<|eom|><|start|>assistant to=user<|message|>結果<|eot|>"));
  msg.tool_calls.clear();
  CHECK(!glimmer_read_events(history, msg, error));
}

// Optional JSONL oracle generated locally with the original tokenizers.
// No weights, Python or network are needed by the normal test lane.
void compare(const char *gguf, const char *muse, const char *tekken) {
  BpeTokenizer tok;
  glimmer::GlimmerTokenizer gt;
  std::string err, line;
  CHECK(tok.load_from_gguf(gguf, err) && gt.load(muse, err));
#ifdef UKA_TEST_TEKKEN
  ::nano::Tekken t(tekken);
#else
  (void)tekken;
#endif
  int count = 0;
  while (std::getline(std::cin, line)) {
    auto row = json(line);
    CHECK(row.get("model") && row.get("request") && row.get("ids") &&
          row.get("text"));
    auto model = row.get("model")->sval;
    CHECK(model == "flash" || model == "qwen4" || model == "nano" ||
          model == "glimmer");
    const auto &root = *row.get("request");
    std::vector<int> ids;
    std::string text;
    if (model == "nano") {
#ifdef UKA_TEST_TEKKEN
      ids = ::nano::http::Request(t, json_template_python(root), 4096).ids;
      text = t.decode(ids, true);
#else
      CHECK(false);
#endif
    } else if (model == "glimmer") {
      glimmer::GlimmerChatOptions opts;
      opts.current_date = "2026-01-01";
      std::vector<glimmer::GlimmerChatMessage> messages;
      for (auto &m : root.get("messages")->arr) {
        auto &msg = messages.emplace_back();
        msg.role = chat_role(m);
        msg.content = chat_content_text(m);
        msg.reasoning_content = reasoning::history(m);
      }
      reasoning::Options o;
      CHECK(reasoning::parse(root, o, err) &&
            glimmer::glimmer_prepare(messages, o, opts, err));
      text = glimmer::glimmer_render_chat(messages, {}, opts);
      ids = gt.encode(text);
    } else
      text = render(model == "flash" ? reasoning::flash : reasoning::qwen4,
                    root, &tok, &ids);
    std::vector<int> want;
    for (auto &v : row.get("ids")->arr)
      want.push_back(int(v.nval));
    ++count;
    if (text != row.get("text")->sval || ids != want) {
      auto idx = std::mismatch(ids.begin(), ids.end(), want.begin(), want.end())
                     .first -
                 ids.begin();
      std::cerr << model << " row " << count
                << " text_equal=" << (text == row.get("text")->sval)
                << " first_diff=" << idx << " got=" << ids.size()
                << " expected=" << want.size() << "\n"
                << text << "\n";
      std::exit(1);
    }
  }
  CHECK(!std::cin.bad() && count == 100);
  std::cout << count << " exact prompt and token matches\n";
}
} // namespace
int main(int argc, char **argv) {
  if (argc == 4)
    compare(argv[1], argv[2], argv[3]);
  else if (argc == 2 && std::string_view(argv[1]) == "--tools") {
    tool_controls();
    qwen_tools();
#ifdef UKA_TEST_TEKKEN
    nano_tools();
#endif
    glimmer_events();
  } else if (argc == 2)
    tokenizer_test_fixture::write_fixture(argv[1], true, false);
  else {
    CHECK(argc == 1);
    controls();
    prompts();
    output();
  }
}
