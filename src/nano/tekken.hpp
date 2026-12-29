#pragma once
#include "native.hpp"
#include "uka/reasoning.hpp"
#include "uka/piece_cache.hpp"
#include <fstream>
#include <memory>
#include <queue>
#include <unordered_map>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

namespace nano {
inline std::string unbase64(const std::string &s) {
  static const std::string alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  require(!s.empty() && s.size() % 4 == 0);
  std::string out;
  unsigned acc = 0, bits = 0;
  size_t i = 0;
  for (; i < s.size() && s[i] != '='; i++) {
    auto n = alphabet.find(s[i]);
    require(n < 64);
    acc = (acc << 6) | n;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += char(acc >> bits);
    }
  }
  require(s.size() - i <= 2 &&
          s.find_first_not_of('=', i) == std::string::npos &&
          (acc & ((1u << bits) - 1)) == 0);
  return out;
}
class Tekken {
  std::vector<std::string> tokens;
  std::unordered_map<std::string, int> ranks;
  std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> pattern{
      nullptr, pcre2_code_free};
  // Only the two neighbors of a merge can change rank. Track intervals
  // in the original bytes so that equal ranks always prefer the leftmost
  // pair, just like the short-piece scan below.
  void long_piece(const std::string &s, std::vector<int> &ids) const {
    struct Part {
      size_t prev, next;
    };
    struct Pair {
      int rank;
      size_t start, mid, end;
      bool operator<(const Pair &b) const {
        return rank != b.rank ? rank > b.rank : start > b.start;
      }
    };
    std::vector<Part> parts(s.size());
    std::priority_queue<Pair> queue;
    auto offer = [&](size_t start) {
      const auto mid = parts[start].next;
      if (mid == s.size())
        return;
      const auto end = parts[mid].next;
      if (auto it = ranks.find(s.substr(start, end - start)); it != ranks.end())
        queue.push({it->second, start, mid, end});
    };
    for (size_t i = 0; i < s.size(); ++i)
      parts[i] = {i ? i - 1 : s.size(), i + 1};
    for (size_t i = 0; i < s.size(); ++i)
      offer(i);
    while (!queue.empty()) {
      auto [rank, start, mid, end] = queue.top();
      queue.pop();
      // A removed start points to itself. Live intervals only grow.
      if (parts[start].next != mid || parts[mid].next != end)
        continue;
      parts[mid].next = mid;
      parts[start].next = end;
      if (end < s.size())
        parts[end].prev = start;
      if (start)
        offer(parts[start].prev);
      offer(start);
    }
    for (size_t i = 0; i < s.size(); i = parts[i].next)
      ids.push_back(ranks.at(s.substr(i, parts[i].next - i)));
  }

  void piece(const std::string &s, std::vector<int> &ids) const {
    if (auto it = ranks.find(s); it != ranks.end()) {
      ids.push_back(it->second);
      return;
    }
    if (s.size() >= 32)
      return long_piece(s, ids);
    std::vector<std::string> parts;
    for (char c : s)
      parts.emplace_back(1, c);
    while (parts.size() > 1) {
      int best = 262144;
      size_t at = 0;
      for (size_t i = 1; i < parts.size(); i++) {
        auto it = ranks.find(parts[i - 1] + parts[i]);
        if (it != ranks.end() && it->second < best) {
          best = it->second;
          at = i;
        }
      }
      if (!at)
        break;
      parts[at - 1] += parts[at];
      parts.erase(parts.begin() + at);
    }
    for (auto &p : parts)
      ids.push_back(ranks.at(p));
  }

public:
  static constexpr int bos = 1, eos = 2;
  static constexpr int tools = 5, results = 7, call = 9, args = 32;
  explicit Tekken(const std::string &path) {
    std::ifstream in(path);
    auto j = document(std::string(std::istreambuf_iterator<char>(in), {}));
    auto &cfg = field(j, "config");
    require(str(cfg, "version") == "v15" &&
            number(cfg, "default_num_special_tokens") == 1000 &&
            number(cfg, "default_vocab_size") == 262144);
    auto regex = str(cfg, "pattern");
    int error;
    size_t offset;
    pattern.reset(pcre2_compile((PCRE2_SPTR)regex.data(), regex.size(),
                                PCRE2_UTF | PCRE2_UCP, &error, &offset,
                                nullptr));
    require(bool(pattern));
    for (auto &v : field(j, "special_tokens", Json::Array).arr) {
      require(number(v, "rank") == tokens.size());
      tokens.push_back(str(v, "token_str"));
    }
    require(tokens.size() == 1000 && tokens[bos] == "<s>" &&
            tokens[eos] == "</s>" && tokens[3] == "[INST]" &&
            tokens[4] == "[/INST]" &&
            tokens[tools] == "[AVAILABLE_TOOLS]" && tokens[tools+1] == "[/AVAILABLE_TOOLS]" &&
            tokens[results] == "[TOOL_RESULTS]" && tokens[results+1] == "[/TOOL_RESULTS]" &&
            tokens[call] == "[TOOL_CALLS]" && tokens[args] == "[ARGS]");
    const auto &spec = field(field(j, "model_settings_builder"), "reasoning_effort");
    const auto &values = field(spec, "values", Json::Array).arr;
    const auto &caps = uka::reasoning::nano;
    require(tokens[36] == "[MODEL_SETTINGS]" && tokens[37] == "[/MODEL_SETTINGS]" &&
            str(spec, "type") == "enum" && str(spec, "default") == caps.tokenizer_default &&
            flag(spec, "accepts_none") && values.size() == caps.levels.size());
    for (auto level : caps.levels)
      require(std::count_if(values.begin(), values.end(), [&](const auto &v) {
        return v.type == Json::String && v.sval == level;
      }) == 1);
    for (auto &v : field(j, "vocab", Json::Array).arr) {
      require(number(v, "rank") + 1000 == tokens.size());
      auto bytes = unbase64(str(v, "token_bytes"));
      require(ranks.emplace(bytes, tokens.size()).second);
      tokens.push_back(std::move(bytes));
    }
    require(tokens.size() == 262144);
    for (int i = 0; i < 256; i++)
      require(ranks.contains(std::string(1, char(i))));
  }
  std::vector<int> encode(const std::string &s) const {
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
        pcre2_match_data_create_from_pattern(pattern.get(), nullptr),
        pcre2_match_data_free);
    require(bool(data));
    std::vector<int> ids;
    uka::detail::PieceCache cache(s.size());
    // The first match validates the entire immutable UTF-8 subject.
    for (size_t i = 0; i < s.size();) {
      require(pcre2_match(pattern.get(), (PCRE2_SPTR)s.data(), s.size(), i,
                          PCRE2_ANCHORED | (i ? PCRE2_NO_UTF_CHECK : 0),
                          data.get(), nullptr) > 0);
      auto end = pcre2_get_ovector_pointer(data.get())[1];
      require(end > i);
      auto bytes = std::string_view(s).substr(i, end - i);
      cache.append(bytes, ids, [&] { piece(std::string(bytes), ids); });
      i = end;
    }
    return ids;
  }
  void settings(std::vector<int> &ids, const uka::reasoning::Options &opt) const {
    uka::reasoning::Settings resolved;
    std::string error;
    require(uka::reasoning::resolve(uka::reasoning::nano, opt, resolved, error));
    auto json = encode("{\"reasoning_effort\": \"" + resolved.effort + "\"}");
    ids.push_back(36);
    ids.insert(ids.end(), json.begin(), json.end());
    ids.push_back(37);
  }
  std::vector<int> chat(const std::string &s, const uka::reasoning::Options &opt = {}) const {
    return instruction(s, &opt);
  }
  // Keep the original one-shot prompt when no CLI control was supplied.
  std::vector<int> cli_chat(const std::string &s, const uka::reasoning::Options &opt) const {
    return instruction(s, opt.effort || opt.enable || opt.preserve ? &opt : nullptr);
  }
  std::vector<int> instruction(const std::string &s, const uka::reasoning::Options *opt) const {
    std::vector<int> ids{bos};
    if (opt)
      settings(ids, *opt);
    ids.push_back(3);
    auto body = encode(s);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(4);
    return ids;
  }
  std::string decode(std::span<const int> ids, bool controls = false) const {
    std::string s;
    for (int id : ids) {
      auto &v = tokens.at(id);
      if (controls || id >= 1000)
        s += v;
    }
    return s;
  }
  // Exact UTF-8 bytes of one vocabulary entry, including special tokens.
  std::string_view piece(int id) const { return tokens.at(size_t(id)); }
};
} // namespace nano
