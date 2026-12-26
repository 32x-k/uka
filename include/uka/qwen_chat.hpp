#pragma once
#include "uka/reasoning.hpp"
#include "uka/server_format.hpp"
#include <map>

namespace uka {
namespace qwen_chat {
using Parts = std::vector<PromptRenderPart>;
inline std::string flash_instruction(std::string_view effort) {
  if (effort == "low")
    return "Reasoning effort is set to low. Keep your thinking brief and "
           "focused, moving directly to the conclusion without unnecessary "
           "elaboration.";
  if (effort == "xhigh")
    return "Reasoning effort is set to xhigh. Please think carefully through "
           "the task, validate key assumptions, consider plausible "
           "alternatives, and prioritize correctness, consistency, and clarity "
           "in the final answer.";
  return {};
}
inline bool render_flash(const JsonVal &messages, const ToolPolicy &policy,
                         const reasoning::Settings &s, Parts &parts,
                         std::string &err) {
  std::string system = flash_instruction(s.effort);
  auto add = [&](std::string text) {
    if (text.empty())
      return;
    if (!system.empty())
      system += "\n\n";
    system += text;
  };
  if (auto tools = policy.tools())
    add(native_xml_tools_system_prompt(*tools, {}));
  add(policy.instruction());
  if (chat_role(messages.arr.front()) == "system")
    add(trim_ascii_ws_copy(chat_content_text(messages.arr.front())));
  if (!system.empty())
    append_prompt_text(parts, "<|im_start|>system\n" + system + "<|im_end|>\n",
                       true, true);
  size_t last = messages.arr.size();
  for (size_t i = 0; i < messages.arr.size(); ++i) {
    if (chat_role(messages.arr[i]) != "user")
      continue;
    auto text = trim_ascii_ws_copy(chat_content_text(messages.arr[i]));
    if (!text.starts_with("<tool_response>") ||
        !text.ends_with("</tool_response>"))
      last = i;
  }
  if (last == messages.arr.size()) {
    err = "missing user query";
    return false;
  }
  for (size_t i = 0; i < messages.arr.size(); ++i) {
    const auto &m = messages.arr[i];
    auto role = chat_role(m);
    auto text = trim_ascii_ws_copy(chat_content_text(m));
    if (role == "system" && i == 0)
      continue;
    if (role == "tool") {
      if (!i || chat_role(messages.arr[i - 1]) != "tool")
        append_prompt_text(parts, "<|im_start|>user");
      append_prompt_text(parts,
                         "\n<tool_response>\n" + text + "\n</tool_response>");
      if (i + 1 == messages.arr.size() ||
          chat_role(messages.arr[i + 1]) != "tool")
        append_prompt_text(parts, "<|im_end|>\n");
      continue;
    }
    if (role == "assistant") {
      append_prompt_text(parts, "<|im_start|>assistant\n", false, false, true);
      if (s.preserve || i > last)
        append_prompt_text(parts,
                           "<think>\n" +
                               trim_ascii_ws_copy(reasoning::history(m)) +
                               "\n</think>\n\n",
                           true);
      append_prompt_text(parts, text);
      append_historical_tool_calls(m, parts, !text.empty(),
                                   ToolCallPromptFormat::NativeXml);
    } else if (role == "user") {
      append_prompt_text(parts, "<|im_start|>user\n");
      Parts body;
      append_chat_content_parts(m, body);
      if (std::ranges::any_of(body, &PromptRenderPart::image_url))
        parts.insert(parts.end(), body.begin(), body.end());
      else
        append_prompt_text(parts, text);
    } else {
      err = "invalid message role or system position";
      return false;
    }
    append_prompt_text(parts, "<|im_end|>\n");
  }
  append_prompt_text(parts, "<|im_start|>assistant\n", false, false, true);
  append_prompt_text(
      parts, s.enabled() ? "<think>\n" : "<think>\n\n</think>\n\n", true);
  // Flash tokenizes the rendered template with all added tokens enabled.
  for (auto &part : parts)
    part.recognize_thinking_tags = true;
  return true;
}

// Qwen4 encodes each ordinary segment independently, including the entire
// function body. Never scan user data for protocol delimiters.
class Qwen4Encoder {
  Parts &parts;
  bool fixed = true;
  void control(const std::string &text, bool branch = false) {
    append_prompt_text(parts, text, true, fixed, branch);
  }
  void data(const std::string &text) {
    if (!text.empty())
      parts.push_back({text, false, false, fixed, false, true});
  }
  static std::string association(const JsonVal &id) {
    return id.type == JsonVal::String ? id.sval : json_template_python(id);
  }
  void schemas(const JsonVal &tools) {
    control("\n\n");
    control("# Tools\n\nYou may call one or more functions to assist with the "
            "user query.\n\nYou are provided with function signatures within "
            "<tools></tools> XML tags:\n<tools>\n");
    for (const auto &t : tools.arr) {
      auto fn = t.get("function"), type = t.get("type");
      if (fn && type && type->sval == "function")
        data(json_template_python(t));
      else
        data("{\"type\": \"function\", \"function\": " +
             json_template_python(fn ? *fn : t) + "}");
      control("\n");
    }
    control("</tools>\n\nIf you choose to call a function, use exactly this "
            "format:\n");
    control("<tool_call>\n");
    data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-"
         "value}\n</parameter>\n</function>\n");
    control("</tool_call>");
  }
  bool call(const JsonVal &tc) {
    auto fn = tc.get("function");
    if (!fn)
      fn = &tc;
    auto name = fn->get("name");
    if (!name || name->sval.empty())
      return false;
    std::string body = "<function=" + name->sval + ">\n";
    auto params = [&](const JsonVal &obj) {
      if (obj.type != JsonVal::Object)
        return false;
      for (size_t i = 0; i < obj.obj_keys.size(); ++i) {
        const auto &v = obj.obj_vals[i];
        body += "<parameter=" + obj.obj_keys[i] + ">\n" +
                (v.type == JsonVal::String ? v.sval : json_template_python(v)) +
                "\n</parameter>\n";
      }
      return true;
    };
    auto a = fn->get("arguments");
    JsonVal parsed;
    if (a && a->type == JsonVal::String) {
      if (trim_ascii_ws_copy(a->sval).empty())
        a = nullptr;
      else {
        if (!parse_json_document(a->sval, parsed))
          return false;
        a = &parsed;
      }
    }
    if (a && a->type == JsonVal::Array) {
      for (const auto &item : a->arr)
        if (!params(item))
          return false;
    } else if (a && a->type != JsonVal::Null && !params(*a))
      return false;
    control("<tool_call>\n");
    data(body + "</function>\n");
    control("</tool_call>");
    return true;
  }

public:
  explicit Qwen4Encoder(Parts &p) : parts(p) {}
  bool render(const JsonVal &messages, const ToolPolicy &policy,
              const reasoning::Settings &s, std::string &err) {
    control("<|im_start|>system\n");
    data("Reasoning effort is set to " + s.effort + ".");
    if (auto tools = policy.tools())
      schemas(*tools);
    if (auto text = policy.instruction(); !text.empty())
      data("\n\n" + text);
    control("<|im_end|>\n");
    fixed = false;
    size_t last = 0;
    for (size_t i = 0; i < messages.arr.size(); ++i)
      if (chat_role(messages.arr[i]) == "user")
        last = i;
    std::map<std::string, size_t> order;
    for (size_t i = 0; i < messages.arr.size(); ++i) {
      const auto &m = messages.arr[i];
      auto role = chat_role(m);
      if (role == "developer")
        role = "system";
      if (role == "tool") {
        std::vector<const JsonVal *> run;
        auto key = [](const JsonVal *msg) {
          auto id = msg->get("tool_call_id");
          if (!id)
            id = msg->get("id");
          return id && id->type != JsonVal::Null ? association(*id)
                                                 : std::string{};
        };
        do {
          run.push_back(&messages.arr[i++]);
        } while (i < messages.arr.size() &&
                 chat_role(messages.arr[i]) == "tool");
        --i;
        if (std::ranges::all_of(run,
                                [&](auto t) { return order.contains(key(t)); }))
          std::stable_sort(run.begin(), run.end(), [&](auto a, auto b) {
            return order.at(key(a)) < order.at(key(b));
          });
        for (auto t : run) {
          control("<|im_start|>tool\n");
          // Every content part has its own BPE boundary (including adjacent
          // text parts). Never interpret literal protocol tags in results.
          if (auto content = t->get("content");
              content && content->type == JsonVal::Array) {
            for (const auto &part : content->arr) {
              auto kind = part.get("type"), text = part.get("text");
              if (part.type == JsonVal::String)
                data(part.sval);
              else if (kind && kind->sval == "text" && text &&
                       text->type == JsonVal::String)
                data(text->sval);
              else if (kind && kind->sval == "image_url" &&
                       part.get("image_url")) {
                auto url = part.get("image_url");
                if (url->get("url"))
                  url = url->get("url");
                if (url->sval.empty()) {
                  err = "invalid tool image URL";
                  return false;
                }
                parts.push_back({url->sval, true});
              } else {
                err = "invalid Qwen4 tool content part";
                return false;
              }
            }
          } else if (content && content->type != JsonVal::Null)
            data(content->type == JsonVal::String
                     ? content->sval
                     : json_template_python(*content));
          control("\n<|im_end|>\n");
        }
        continue;
      }
      bool assistant = role == "assistant";
      if (!assistant && role != "user" && role != "system") {
        err = "invalid Qwen4 role";
        return false;
      }
      control("<|im_start|>" + role + "\n", assistant);
      if (assistant) {
        control("<think>");
        if (s.preserve || i >= last)
          data(trim_ascii_ws_copy(reasoning::history(m)));
        control("</think>");
      }
      Parts body;
      append_chat_content_parts(m, body);
      for (size_t j = 0; j < body.size(); ++j) {
        auto &part = body[j];
        if (part.image_url) {
          parts.push_back(part);
          continue;
        }
        if (assistant && j == 0)
          part.text.erase(0, part.text.find_first_not_of(" \n\t\r"));
        if (assistant && j + 1 == body.size())
          part.text.erase(part.text.find_last_not_of(" \n\t\r") + 1);
        data(part.text);
      }
      if (assistant) {
        order.clear();
        if (auto calls = m.get("tool_calls"))
          for (auto &tc : calls->arr) {
            if (auto id = tc.get("id"); id && id->type != JsonVal::Null)
              order.emplace(association(*id), order.size());
            if (!call(tc)) {
              err = "invalid Qwen4 tool call";
              return false;
            }
          }
        control("<|im_end|>");
        control("\n");
      } else
        control("<|im_end|>\n");
    }
    control("<|im_start|>assistant\n", true);
    control("<think>");
    if (!s.enabled())
      control("</think>");
    return true;
  }
};
// Record control *IDs*, never tag spellings in user-visible text. A stop
// sequence can span tokens, so consume only events below the safe byte limit.
class Qwen4Output {
  struct Boundary {
    size_t start, end;
    int id;
  };
  std::vector<Boundary> marks;
  size_t next = 0, cursor = 0, call_count = 0;
  bool thinking, calling = false;
  std::string body;
  int close_think, open_call, close_call;

public:
  Qwen4Output(bool enabled, int end_think, int start_call, int end_call)
      : thinking(enabled), close_think(end_think), open_call(start_call),
        close_call(end_call) {}
  void observe(int id, size_t start, size_t end) {
    if (id == close_think || id == open_call || id == close_call)
      marks.push_back({start, end, id});
  }
  void drain(const std::string &text, size_t end, const JsonVal *tools,
             std::vector<ChatOutputEvent> &events) {
    auto append = [&](size_t until) {
      if (until <= cursor)
        return;
      if (calling)
        body.append(text, cursor, until - cursor);
      else
        events.push_back(
            {thinking ? ChatOutputEvent::Reasoning : ChatOutputEvent::Content,
             text.substr(cursor, until - cursor),
             {}});
      cursor = until;
    };
    while (next < marks.size() && marks[next].start < end) {
      const auto &m = marks[next];
      append(m.start);
      if (m.end > end)
        return;
      if (m.id == close_think)
        thinking = false;
      else if (m.id == open_call && !thinking) {
        calling = true;
        body.clear();
      } else if (m.id == close_call && calling) {
        ParsedToolCall call;
        const auto raw = trim_ascii_ws_copy(body);
        if (raw.starts_with("<function=") && raw.ends_with("</function>") &&
            parse_xml_tool_call_payload(raw, call_count, tools, call)) {
          events.push_back({ChatOutputEvent::ToolCall, {}, std::move(call)});
          ++call_count;
        } else
          events.push_back({ChatOutputEvent::Content, body, {}});
        calling = false;
        body.clear();
      }
      cursor = m.end;
      ++next;
    }
    append(end);
  }
  ParsedChatOutput finish(const std::string &text, const JsonVal *tools) {
    std::vector<ChatOutputEvent> events;
    drain(text, text.size(), tools, events);
    ParsedChatOutput out;
    for (auto &event : events) {
      if (event.type == ChatOutputEvent::ToolCall)
        out.tool_calls.push_back(std::move(event.tool));
      else
        (event.type == ChatOutputEvent::Reasoning ? out.reasoning_content
                                                  : out.content) += event.text;
    }
    return out;
  }
};

inline bool render(const reasoning::Capabilities &c, const JsonVal &root,
                   Parts &parts, const reasoning::Settings &s, std::string &err,
                   const ToolPolicy *validated = nullptr) {
  parts.clear();
  err.clear();
  auto messages = root.get("messages");
  ToolPolicy local;
  if (!validated && !local.parse(root, err, c.id == reasoning::qwen4.id))
    return false;
  const auto &policy = validated ? *validated : local;
  if (!messages || messages->arr.empty()) {
    err = "missing messages";
    return false;
  }
  // Validate before templates flatten arrays into text, including history.
  for (const auto &message : messages->arr) {
    auto content = message.get("content");
    if (content && content->type == JsonVal::Object && chat_role(message) != "tool") {
      err = "expected string or array of content parts";
      return false;
    }
    if (!content || content->type != JsonVal::Array)
      continue;
    for (const auto &part : content->arr) {
      if (part.type == JsonVal::String && chat_role(message) == "tool" &&
          c.id == reasoning::qwen4.id)
        continue;
      auto type = part.get("type"), image = part.get("image_url");
      if (type && type->type != JsonVal::String) {
        err = "invalid content part type";
        return false;
      }
      if (type && type->sval == "image_url" && !part.get("video_url")) {
        auto url = image && image->type == JsonVal::Object ? image->get("url") : image;
        if (url && url->type == JsonVal::String && !url->sval.empty() &&
            (c.id == reasoning::qwen4.id || chat_role(message) == "user"))
          continue;
        err = "invalid image_url or unsupported image role";
        return false;
      }
      auto text = part.get("text");
      if (image || part.get("video_url") || !text || text->type != JsonVal::String ||
          (type && type->sval != "text" && type->sval != "input_text" &&
           type->sval != "output_text")) {
        err = "unsupported or malformed chat content part";
        return false;
      }
    }
  }
  if (c.id == reasoning::qwen4.id)
    return Qwen4Encoder(parts).render(*messages, policy, s, err);
  if (c.id == reasoning::flash.id)
    return render_flash(*messages, policy, s, parts, err);
  err = "expected a Qwen chat model";
  return false;
}
inline bool prepare(const reasoning::Capabilities &c, const JsonVal &root,
                    Parts &parts, reasoning::Settings &s, std::string &err) {
  return reasoning::prepare(c, root, s, err) && render(c, root, parts, s, err);
}
} // namespace qwen_chat
} // namespace uka
