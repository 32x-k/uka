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
      ids = ::nano::http::Request(t, json_canonical(root), 4096).ids;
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
  CHECK(!std::cin.bad() && count == 91);
  std::cout << count << " exact prompt and token matches\n";
}
} // namespace
int main(int argc, char **argv) {
  if (argc == 4)
    compare(argv[1], argv[2], argv[3]);
  else if (argc == 2)
    tokenizer_test_fixture::write_fixture(argv[1], true, false);
  else {
    CHECK(argc == 1);
    controls();
    prompts();
    output();
  }
}
