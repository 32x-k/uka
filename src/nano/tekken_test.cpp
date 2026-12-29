#include "checkpoint.hpp"
#include "serve.hpp"
#include <iostream>
using namespace nano;
int main(int argc, char **argv) try {
  require(argc == 2);
  Tekken t(std::string(argv[1]) + "/tekken.json");
  auto check = [&](std::string s, std::vector<int> ids) {
    require(t.encode(s) == ids && t.decode(ids) == s);
  };
  check("Hello, world!", {21424, 1044, 7451, 1033});
  check("こんにちは、世界！", {158785, 2506, 41869, 2223});
  check("[INST]", {1091, 213975, 1093});
  check("ABCdef 1234567🌧️",
        {54896, 2884, 1032, 1049, 16557, 28299, 126957, 1167, 24062});
  // Long pieces must merge ties in left-to-right byte order.
  std::string repeated;
  for (int i = 0; i < 38; ++i)
    repeated += "ab";
  std::vector<int> merged(19, 151532);
  merged.insert(merged.end(), 3, 36296);
  check(repeated + "abcabcabc", merged);
  std::string paragraph;
  std::vector<int> expected;
  for (int i = 0; i < 80; ++i) {
    paragraph += "こんにちは、世界！";
    expected.insert(expected.end(), {158785, 2506, 41869, 2223});
  }
  check(paragraph, expected);
  auto ids = t.chat("雨");
  uka::reasoning::Options low;
  low.effort = "low";
  require(t.cli_chat("雨", low) == ids);
  require(t.decode(t.cli_chat("雨", {}), true) == "<s>[INST]雨[/INST]");
  ids.push_back(Tekken::eos);
  require(t.decode(ids, true) == R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]雨[/INST]</s>)" &&
          t.decode(ids) == R"({"reasoning_effort": "low"}雨)");
  bool rejected = false;
  try {
    t.encode("\xff");
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected);
  rejected = false;
  try {
    t.decode(std::array{262144});
  } catch (const std::out_of_range &) {
    rejected = true;
  }
  require(rejected);
  std::string body =
      R"({"messages":[{"role":"user","content":"雨"}],"max_tokens":1,"stream":true})";
  http::Request req(t, body, int(ids.size()-1));
  require(req.ids == t.chat("雨") && req.count == 1 && req.stream);
  // Splitting a word across API parts must not split a Tekken token.
  http::Request flat(t, R"({"messages":[{"role":"system","content":"Hello"},{"role":"user","content":"雨"},{"role":"assistant","content":"Hello"}]})", 64);
  http::Request parts(t, R"({"messages":[
    {"role":"developer","content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo"}]},
    {"role":"user","content":[{"type":"text","text":"雨"}]},
    {"role":"assistant","content":[{"type":"text","text":"He"},{"type":"text","text":"llo"}]}]})", 64);
  require(flat.ids == parts.ids && std::count(parts.ids.begin(), parts.ids.end(), 21424) == 2);
  for (auto &bad : std::vector<std::string>{
           body, R"({"messages":[]})",
           R"({"messages":[{"role":"user","content":3}]})"}) {
    rejected = false;
    try {
      http::Request invalid(t, bad, 3);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected);
  }
  for (auto &payload : std::vector<std::string>{
           R"(weather[ARGS]{"city":"東京"})",
           R"([{"name":"weather","arguments":{"city":"東京"}}])"}) {
    auto parsed = uka::parse_chat_output(http::tool_markup(payload));
    require(parsed.tool_calls.size() == 1 &&
            parsed.tool_calls.front().name == "weather" &&
            str(document(parsed.tool_calls.front().arguments), "city") ==
                "東京");
  }
  for (auto bad :
       {"weather[ARGS]{", "weather[ARGS][]", "[{\"name\":\"x\"},false]"})
    require(uka::parse_chat_output(http::tool_markup(bad)).tool_calls.empty());
  Checkpoint ck(argv[1]);
  ck.weights.at("layers.5.experts.1.w2.weight").shape[0]++;
  rejected = false;
  try {
    ck.validate();
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected);
  Checkpoint full(argv[1], true);
  require(full.weights.size() == ck.weights.size() + 2081);
  full.weights.at("mtp_linear.weight").shape[1]--;
  rejected = false;
  try {
    full.validate(true);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected);
  std::cout << "Tekken v15 OK\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
