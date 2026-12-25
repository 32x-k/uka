#pragma once
#include "uka/server_json.hpp"
#include <optional>
#include <string_view>

namespace uka::reasoning {
struct Capabilities {
  std::string_view id, tokenizer, version, default_effort;
  std::vector<std::string_view> levels;
  bool disable, preserve;
  std::string_view tokenizer_default{};
};
inline const Capabilities nano{
    "mistral-5-nano",       "tekken-v15", "nano-v15.1", "low",
    {"low", "high", "max"}, false,        false,        "high"};
inline const Capabilities flash{"qwen3.8-flash-next",
                                "Qwen2Tokenizer",
                                "flash-next.1",
                                "xhigh",
                                {"low", "medium", "xhigh"},
                                true,
                                true};
inline const Capabilities qwen4{"qwen4-35b-a3b",
                                "qwen4",
                                "qwen4.1",
                                "high",
                                {"off", "low", "high", "xhigh"},
                                true,
                                true};
inline const Capabilities glimmer{"muse-glimmer-1.5",
                                  "TokenizersBackend",
                                  "glimmer-1.5.1",
                                  "xhigh",
                                  {"low", "medium", "high", "xhigh"},
                                  false,
                                  false};

inline const Capabilities &qwen(unsigned layers, unsigned experts) {
  return layers == 40 && experts == 256 ? qwen4 : flash;
}
inline std::string metadata(const Capabilities &c) {
  std::string levels;
  for (auto level : c.levels) {
    if (!levels.empty())
      levels += ',';
    levels += "\"" + std::string(level) + "\"";
  }
  return "\"reasoning\":{\"model\":\"" + std::string(c.id) +
         "\",\"tokenizer\":\"" + std::string(c.tokenizer) +
         "\",\"template_version\":\"" + std::string(c.version) +
         "\",\"default\":\"" + std::string(c.default_effort) +
         "\",\"tokenizer_default\":\"" +
         std::string(c.tokenizer_default.empty() ? c.default_effort
                                                 : c.tokenizer_default) +
         "\",\"levels\":[" + levels +
         "],\"can_disable\":" + (c.disable ? "true" : "false") +
         ",\"preserve_thinking\":" + (c.preserve ? "true" : "false") + "}";
}

// The caller retains the uncommitted suffix. Search only new bytes plus
// the longest possible overlap with a previous token.
struct StopBoundary {
  size_t visible;
  bool stopped;
};
inline StopBoundary stop_boundary(std::string_view text, size_t previous,
                                  const std::vector<std::string> &stops) {
  size_t stop = std::string::npos, hold = 0;
  for (const auto &marker : stops) {
    if (marker.empty())
      continue;
    const size_t overlap = marker.size() - 1;
    stop = std::min(stop,
                    text.find(marker, previous - std::min(previous, overlap)));
    hold = std::max(hold, overlap);
  }
  if (stop != std::string::npos)
    return {stop, true};
  return {text.size() - std::min(hold, text.size()), false};
}

inline std::string usage(size_t prompt, size_t completion) {
  return "{\"prompt_tokens\":" + std::to_string(prompt) +
         ",\"completion_tokens\":" + std::to_string(completion) +
         ",\"total_tokens\":" + std::to_string(prompt + completion) + "}";
}

struct Options {
  std::optional<std::string> effort;
  std::optional<bool> enable, preserve;
};
struct Settings {
  std::string effort;
  bool preserve = false;
  bool enabled() const { return effort != "off"; }
};
inline bool resolve(const Capabilities &c, const Options &opt, Settings &out,
                    std::string &error) {
  auto fail = [&](const char *why) {
    error = why;
    return false;
  };
  if (opt.preserve && !c.preserve)
    return fail("preserve_thinking is unavailable for this model");
  std::string level = opt.effort.value_or(std::string(c.default_effort));
  if (level == "none")
    level = "off";
  if (opt.enable && opt.effort && *opt.enable == (level == "off"))
    return fail("enable_thinking conflicts with reasoning_effort");
  if (!opt.enable.value_or(true))
    level = "off";
  if (level == "off" ? !c.disable
                     : std::find(c.levels.begin(), c.levels.end(), level) ==
                           c.levels.end())
    return fail("unsupported reasoning_effort for this model");
  out = {level, opt.preserve.value_or(c.preserve)};
  return true;
}

inline bool parse(const JsonVal &root, Options &o, std::string &error) {
  o = {};
  auto read = [&](const JsonVal &obj) {
    if (obj.type != JsonVal::Object) {
      error = "expected object for chat_template_kwargs";
      return false;
    }
    for (size_t i = 0; i < obj.obj_keys.size(); ++i) {
      const auto &k = obj.obj_keys[i];
      const auto &v = obj.obj_vals[i];
      if (k == "reasoning_effort") {
        auto level = v.sval == "none" ? "off" : v.sval;
        if (v.type == JsonVal::String && (!o.effort || *o.effort == level)) {
          o.effort = level;
          continue;
        }
      } else if (k == "enable_thinking" || k == "preserve_thinking") {
        auto &dest = k == "enable_thinking" ? o.enable : o.preserve;
        if (v.type == JsonVal::Bool && (!dest || *dest == v.bval)) {
          dest = v.bval;
          continue;
        }
      } else
        continue;
      error = "invalid or conflicting " + k;
      return false;
    }
    return true;
  };
  if (!read(root))
    return false;
  for (size_t i = 0; i < root.obj_keys.size(); ++i)
    if (root.obj_keys[i] == "chat_template_kwargs" && !read(root.obj_vals[i]))
      return false;
  return true;
}
inline bool prepare(const Capabilities &c, const JsonVal &root, Settings &out,
                    std::string &error) {
  Options o;
  return parse(root, o, error) && resolve(c, o, out, error);
}
inline std::string history(const JsonVal &m) {
  auto v = m.get("reasoning_content");
  if (!v)
    v = m.get("reasoning");
  if (!v)
    return {};
  if (v->type == JsonVal::String)
    return v->sval;
  std::string text;
  for (const auto &part : v->arr) {
    if (part.type == JsonVal::String)
      text += part.sval;
    else if (auto t = part.get("text"))
      text += t->sval;
  }
  return text;
}
} // namespace uka::reasoning
