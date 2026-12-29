#include "uka/structured_output.hpp"
#pragma once
#include "uka/sampling_options.hpp"
#include "tekken.hpp"
#include "vision.hpp"
#include "uka/server_format.hpp"
#include <arpa/inet.h>
#include <ctime>
#include <iostream>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

namespace nano::http {
inline volatile sig_atomic_t stopping = 0;
inline void interrupt(int) { stopping = 1; }

// Adapted from the private HTTP helpers in src/server.cpp. Keep the Nano
// binary independent of the native engine and its GPU runtime.
bool send_all(int fd, const char *data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0)
      return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool send_str(int fd, const std::string &s) {
  return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const char *status_text,
                    const std::string &body) {
  char hdr[512];
  int n = std::snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json; charset=utf-8\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        status, status_text, body.size());
  if (n > 0)
    send_all(fd, hdr, static_cast<size_t>(n));
  send_str(fd, body);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string body;
};

bool read_http_request(int fd, HttpRequest &req) {
  std::string raw;
  raw.reserve(4096);
  char buf[4096];
  size_t hdr_end = std::string::npos;
  size_t content_len = 0;

  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0)
      return false;
    raw.append(buf, static_cast<size_t>(n));
    if (hdr_end == std::string::npos) {
      hdr_end = raw.find("\r\n\r\n");
      if (hdr_end != std::string::npos) {
        // Parse Content-Length (case-insensitive)
        std::string hdrs = raw.substr(0, hdr_end);
        std::string low = hdrs;
        for (char &ch : low)
          ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        size_t cl_pos = low.find("content-length:");
        if (cl_pos != std::string::npos) {
          const char *p = hdrs.c_str() + cl_pos + 15;
          while (*p == ' ' || *p == '\t')
            ++p;
          content_len = static_cast<size_t>(std::strtoull(p, nullptr, 10));
          if (content_len > 64ULL * 1024 * 1024)
            return false;
        }
      }
    }
    if (hdr_end != std::string::npos &&
        raw.size() >= hdr_end + 4 + content_len) {
      break;
    }
    if (raw.size() > 64ULL * 1024 * 1024)
      return false; // 64 MiB safety cap
  }

  size_t line_end = raw.find("\r\n");
  if (line_end == std::string::npos)
    return false;
  std::string req_line = raw.substr(0, line_end);
  size_t sp1 = req_line.find(' ');
  if (sp1 == std::string::npos)
    return false;
  size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos)
    return false;
  req.method = req_line.substr(0, sp1);
  req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  size_t qm = req.path.find('?');
  if (qm != std::string::npos)
    req.path.resize(qm);
  req.body = raw.substr(hdr_end + 4, content_len);
  return true;
}

using std::string;
inline string quote(const string &s) {
  return "\"" + uka::json_escape(s) + "\"";
}

// System and assistant text form a single Tekken segment. In user/tool
// messages keep the existing per-part boundaries, including image positions.
inline string content_text(const Json &m, bool optional = false) {
  auto c = m.get("content");
  if (!c && optional) return {};
  if (c && c->type == Json::Null) {
    field(m, "content", Json::Null);
    return {};
  }
  if (c && c->type == Json::Array) {
    string result;
    for (const auto &part : field(m, "content", Json::Array).arr) {
      require(uka::chat_text_part(part));
      result += str(part, "text");
    }
    return result;
  }
  return str(m, "content");
}

struct Request {
  Json root;
  uka::ToolPolicy policy;
  uka::SamplingParams sampling;
  std::unique_ptr<uka::structured::Grammar> grammar;
  std::vector<int> ids{Tekken::bos};
  std::vector<uka::VisionInjection> injections;
  int count;
  bool stream;
  bool include_usage = false;
  std::vector<string> stops;
  string model;
  template<class Tokenizer>
  Request(const Tokenizer &t, const string &body, int limit,
          uka::SamplingParams defaults = {},
          const vision::Config *vision_config = nullptr)
      : root(document(body)), sampling(defaults) {
    require(uka::sampling::read_json(root, sampling));
    stream = root.get_non_null("stream") && flag(root, "stream");
    if (auto opts = root.get("stream_options"); opts && opts->get_non_null("include_usage"))
      include_usage = flag(*opts, "include_usage");
    if (auto stop = root.get("stop"); stop && stop->type != Json::Null) {
      if (stop->type == Json::String) stops.push_back(stop->sval);
      else {
        require(stop->type == Json::Array);
        for (const auto &item : stop->arr) {
          require(item.type == Json::String);
          stops.push_back(item.sval);
        }
      }
    }
    model = root.get_non_null("model") ? str(root, "model") : "mistral-5-nano";
    auto text = [&](const string &s) {
      auto part = t.encode(s);
      ids.insert(ids.end(), part.begin(), part.end());
    };
    auto section = [&](int id, const string &s) {
      ids.push_back(id);
      text(s);
      ids.push_back(id + 1);
    };
    auto &messages = field(root, "messages", Json::Array).arr;
    require(!messages.empty());
    uka::reasoning::Options options;
    string error;
    require(uka::reasoning::parse(root, options, error));
    if (!policy.parse(root, error)) throw std::invalid_argument(error);
    auto instruction = policy.instruction();
    if (!instruction.empty() &&
        !uka::chat_instruction_role(str(messages.front(), "role")))
      section(17, instruction);
    require(uka::structured::parse(root, grammar, error, body));
    if (grammar) {
      grammar->bind(262144, Tekken::eos, [&](int id) {
        return id < 1000 ? std::string_view{} : t.piece(id);
      });
      sampling.grammar = grammar.get();
    }
    std::vector<vision::Image> images;
    size_t decoded_bytes = 0;
    bool first_user = true;
    for (auto &m : messages) {
      auto role = str(m, "role");
      if (uka::chat_instruction_role(role)) {
        auto body = content_text(m);
        if (&m == &messages.front() && !instruction.empty())
          body += "\n\n" + instruction;
        section(17, body);
      } else if (role == "user") {
        if (first_user && policy.tools()) {
          // V15 inherits the V13 wire format. Function.strict is API-only.
          const auto &list = *policy.tools();
          string schemas;
          for (auto &tool : list.arr) {
            auto &fn = uka::ToolPolicy::function(tool);
            if (!schemas.empty()) schemas += ", ";
            schemas += "{\"type\": \"function\", \"function\": {\"name\": " +
                       quote(str(fn, "name")) + ", \"description\": " +
                       quote(fn.get("description") ? str(fn, "description") : "") +
                       ", \"parameters\": " + (fn.get("parameters") ? uka::json_template_python(*fn.get("parameters")) : "{}") + "}}";
          }
          if (!schemas.empty()) section(Tekken::tools, "[" + schemas + "]");
        }
        if (first_user) t.settings(ids, options);
        first_user = false;
        if (auto c = m.get("content"); c && c->type == Json::Array) {
          ids.push_back(3);
          for (const auto &part : field(m, "content", Json::Array).arr) {
            if (uka::chat_text_part(part)) {
              text(str(part, "text"));
            } else if (vision_config && str(part, "type") == "image_url" &&
                       !part.get("video_url")) {
              auto url = part.get("image_url");
              require(url);
              images.push_back(vision::inline_image(ids.size(),
                  url->type == Json::String ? url->sval : str(*url, "url")));
              decoded_bytes += images.back().media.rgb.size();
              if (decoded_bytes > 256u * 1024 * 1024)
                throw std::invalid_argument("decoded images exceed 256 MiB");
            } else {
              throw std::invalid_argument("unsupported Nano content part (video is not supported)");
            }
          }
          ids.push_back(4);
        } else {
          section(3, str(m, "content"));
        }
      } else if (role == "assistant") {
        auto thought = uka::reasoning::history(m);
        if (!thought.empty()) section(34, thought);
        text(content_text(m, true));
        if (auto calls = m.get("tool_calls"); calls && calls->type != Json::Null) {
          for (auto &call : field(m, "tool_calls", Json::Array).arr) {
            const auto &fn = call.get("function") ? field(call, "function") : call;
            auto id = call.get("id");
            if (!id || id->sval.empty() || id->sval == "null")
              throw std::invalid_argument("Nano requires a tool call id");
            ids.push_back(Tekken::call);
            text(str(fn, "name"));
            ids.push_back(Tekken::args);
            auto args = fn.get("arguments");
            if (uka::ToolPolicy::empty_arguments(args))
              text("{}");
            else
              text(uka::json_template_python(args->type == Json::String ? document(args->sval) : *args));
          }
        }
        ids.push_back(Tekken::eos);
      } else if (role == "tool") {
        if (!m.get("tool_call_id") || m.get("tool_call_id")->sval.empty())
          throw std::invalid_argument("Nano requires tool_call_id for tool results");
        ids.push_back(Tekken::results);
        if (auto body = m.get("content"); body && body->type == Json::Array) {
          for (const auto &chunk : field(m, "content", Json::Array).arr) {
            require(uka::chat_text_part(chunk));
            text(str(chunk, "text"));
          }
        } else text(content_text(m));
        ids.push_back(Tekken::results + 1);
      } else
        require(false);
    }
    require(!first_user && ids.size() <= size_t(limit));
    const char *budget = root.get_non_null("max_completion_tokens") ? "max_completion_tokens"
                         : root.get_non_null("max_tokens") ? "max_tokens" : nullptr;
    auto n = budget ? number(root, budget) : 1;
    require(n > 0 && n <= limit - ids.size() + 1);
    if (!images.empty())
      injections = vision::prepare(*vision_config, ids, std::move(images),
                                   limit - int(n) + 1);
    count = budget ? int(n) : std::min(1024, limit - int(ids.size()) + 1);
  }
};

// Tekken v15 may produce name[ARGS]{...} or the JSON array form.
// Convert only complete argument objects, preserving malformed text.
inline string tool_markup(const string &raw) {
  auto split = raw.find("[ARGS]");
  if (split == string::npos || raw.starts_with("["))
    return "[TOOL_CALLS]" + raw;
  Json args;
  auto name = uka::trim_ascii_ws_copy(raw.substr(0, split));
  if (name.empty() || !uka::parse_json_document(raw.substr(split + 6), args) ||
      args.type != Json::Object)
    return "[TOOL_CALLS]" + raw;
  return "[TOOL_CALLS][{\"name\":" + quote(name) +
         ",\"arguments\":" + uka::json_canonical(args) + "}]";
}

// One Plain step. The timed step is what the depth policy divides a round by,
// so it is taken only while a policy is running: without one the served path is
// the same forward<1> it has always been, down to the transaction it does not
// open.
template <class Engine>
void plain_token(Engine &engine, std::vector<int> &out, int remaining) {
  if constexpr (requires(Engine &e) { e.plain_step(out, remaining, false); }) {
    if (engine.auto_depth && !engine.sampler.active()) {
      engine.plain_step(out, remaining, false);
      return;
    }
  }
  out.push_back(engine.template forward<1>({out.back()})[0]);
}

// One step of the decode. An engine with a depth policy (the EXL3 engine when
// --mtp-auto was given) answers with the depth the request measured; 0 means
// this step is Plain. An engine without one always takes a single row, which is
// the path the server has always run.
template <class Engine>
void step_tokens(Engine &engine, std::vector<int> &out, int remaining) {
  // The policy is only asked when the draft layer is loaded and the request
  // opted in: a fixed depth on a model without MTP would verify rows against
  // weights that were never loaded, so the served default stays Plain.
  if constexpr (requires(Engine &e) { e.next_depth(0); e.mtp; e.auto_depth; }) {
    if (engine.mtp && engine.auto_depth && !engine.sampler.active()) {
      const int d = engine.next_depth(remaining);
      if (d > 0) {
        engine.verify(out, false, remaining);
        return;
      }
    }
  }
  plain_token(engine, out, remaining);
}

template <class Engine>
void complete(int fd, const Request &r, const Tekken &t, Engine &engine) {
  static unsigned seq = 0;
  string prefix = "{\"id\":\"chatcmpl-" + std::to_string(++seq) +
                  "\",\"created\":" + std::to_string(std::time(nullptr)) +
                  ",\"model\":" + quote(r.model) +
                  ",\"object\":\"chat.completion";
  int used = 0;
  auto delta = [&](string fields, string reason = "null") {
    string usage;
    if (r.include_usage && reason != "null")
      usage = ",\"usage\":" + uka::reasoning::usage(r.ids.size(), used);
    return send_str(fd, "data: " + prefix +
                            ".chunk\",\"choices\":[{\"index\":0,\"delta\":{" +
                            fields + "},\"finish_reason\":" + reason +
                            "}]" + usage + "}\n\n");
  };
  if (r.stream &&
      (!send_str(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
                     "charset=utf-8\r\nCache-Control: no-cache\r\nConnection: "
                     "close\r\n\r\n") ||
       !delta("\"role\":\"assistant\"")))
    return;
  if constexpr (requires { engine.reset(r.ids); })
    engine.reset(r.injections.empty() ? std::span<const int>(r.ids) : std::span<const int>{});
  else
    engine.reset();
  engine.sampler.reset(r.sampling, r.ids);
  // The depth policy is armed per request, so a decision taken for an earlier
  // request cannot leak into this one: a new prompt is a new measurement
  // context, and the tokens an answer commits at a given depth depend on that
  // answer's acceptance, not on the previous one's.
  if constexpr (requires(Engine &e) { e.arm_depth(0); })
    if (engine.auto_depth && !engine.sampler.active())
      engine.arm_depth(r.count - 1);
  // The request's tokens live here, in commit order: a Plain step appends one,
  // an MTP round appends the prefix it committed. The loop below turns them
  // into events one at a time, so a round that commits several tokens still
  // produces the same ordered stream a Plain step would have produced.
  auto prefill = [&] {
    if constexpr (requires { engine.prefill_images(r.ids, r.injections); })
      if (!r.injections.empty())
        return engine.prefill_images(r.ids, r.injections);
    require(r.injections.empty());
    return engine.prefill_prompt(r.ids, false);
  };
  std::vector<int> toks{prefill()};
  size_t next = 0;
  uka::ChatMarkupParser parser(r.policy.tools());
  size_t accepted = 0;
  string content, reasoning, calls, pending, raw;
  bool tool = false, stop_hit = false;
  auto flush = [&](size_t limit, std::vector<uka::ChatOutputEvent> &events) {
    auto chunk = pending.substr(0, limit);
    chunk.resize(uka::utf8_complete_prefix_len(chunk));
    if (r.grammar) {
      if (!chunk.empty()) events.push_back({uka::ChatOutputEvent::Content, chunk, {}});
    } else parser.feed(chunk, events);
    pending.erase(0, chunk.size());
  };
  for (; !stopping;) {
    // Run another step only once every committed token has been emitted. The
    // step is given the budget that is left, so a round cannot run past the
    // request's count.
    while (!stopping && next == toks.size() && int(toks.size()) < r.count) {
      const int remaining = r.count - int(toks.size());
      const size_t before = toks.size();
      step_tokens(engine, toks, remaining);
      if (toks.size() == before)
        break; // a step that commits nothing ends the request, not the loop
    }
    const bool have = !stopping && next < toks.size() && int(next) < r.count;
    const int id = have ? toks[next] : -1;
    const bool done = !have || id == Tekken::eos;
    std::vector<uka::ChatOutputEvent> events;
    if (done) {
      if (!pending.empty()) flush(pending.size(), events);
      if (tool)
        parser.feed(tool_markup(raw), events);
      raw.clear();
      tool = true;
      parser.finish(events);
    } else {
      // Every non-EOS token consumes one of the request's tokens, whether it
      // starts a tool call (id 9, which is a marker and not text) or is text.
      ++next;
      ++used;
      if (id == Tekken::call) {
        if (!pending.empty()) flush(pending.size(), events);
        if (tool)
          parser.feed(tool_markup(raw), events);
        raw.clear();
        tool = true;
      } else {
        auto piece = id == 34   ? "<think>"
                     : id == 35 ? "</think>"
                                : t.decode(std::span(&id, 1), true);
        if (tool)
          raw += piece;
        else {
          const auto previous = pending.size();
          pending += piece;
          const auto boundary = uka::reasoning::stop_boundary(pending, previous, r.stops);
          flush(boundary.visible, events);
          if (boundary.stopped) {
            stop_hit = true;
            parser.finish(events);
          }
        }
      }
    }
    for (auto &e : events) {
      string field;
      if (e.type == uka::ChatOutputEvent::ToolCall) {
        if (!r.policy.accepts(e.tool.name, accepted)) continue;
        auto i = std::to_string(accepted++);
        string call = "\"id\":\"call_" + std::to_string(seq) + "_" + i +
                      "\",\"type\":\"function\",\"function\":{\"name\":" +
                      quote(e.tool.name) +
                      ",\"arguments\":" + quote(e.tool.arguments) + "}";
        if (!calls.empty())
          calls += ",";
        calls += "{" + call + "}";
        field = "\"tool_calls\":[{\"index\":" + i + "," + call + "}]";
      } else {
        bool think = e.type == uka::ChatOutputEvent::Reasoning;
        (think ? reasoning : content) += e.text;
        field = string(think ? "\"reasoning_content\":" : "\"content\":") +
                quote(e.text);
      }
      if (r.stream && !delta(field))
        return;
    }
    if (done || stop_hit)
      break;
  }
  if (stopping)
    return;
  // The depth policy's per-request summary, on stderr like the generator's:
  // the counters are cleared by reset(), so this is the request's own rounds
  // and the decision it took for them. A request that ran Plain all the way
  // reports zero rounds, which is the honest answer for a short answer.
  if constexpr (requires(Engine &e) { e.rounds; e.plain; e.chosen_depth(); }) {
    if (engine.mtp && engine.auto_depth && !engine.sampler.active())
      std::cerr << "mtp tokens=" << used << " rounds=" << engine.rounds
                << " plain_steps=" << engine.plain << " accepted="
                << engine.accepted << "/" << engine.proposed
                << " depth=" << engine.chosen_depth() << " "
                << engine.depth_status() << std::endl;
  }
  if (r.policy.required && !accepted) {
    string error = R"({"error":{"message":"model did not produce the required tool call"}})";
    if (r.stream) send_str(fd, "data: " + error + "\n\ndata: [DONE]\n\n");
    else send_http_json(fd, 500, "Internal Server Error", error);
    return;
  }
  if constexpr (requires { engine.remember_answer(r.ids, toks); })
    if (r.injections.empty())
      engine.remember_answer(r.ids, toks);
  auto finish = quote(!calls.empty()    ? "tool_calls"
                      : !stop_hit && used == r.count ? "length"
                                        : "stop");
  if (r.stream) {
    if (delta("", finish))
      send_str(fd, "data: [DONE]\n\n");
  } else {
    string msg = "\"role\":\"assistant\",\"content\":" + quote(content);
    if (!reasoning.empty())
      msg += ",\"reasoning_content\":" + quote(reasoning);
    if (!calls.empty())
      msg += ",\"tool_calls\":[" + calls + "]";
    send_http_json(
        fd, 200, "OK",
        prefix + "\",\"choices\":[{\"index\":0,\"message\":{" + msg +
            "},\"finish_reason\":" + finish +
            "}],\"usage\":" + uka::reasoning::usage(r.ids.size(), used) + "}");
  }
}

struct Socket {
  int fd;
  ~Socket() {
    if (fd >= 0)
      close(fd);
  }
};
template <class Engine> int serve(Engine &engine, const Tekken &t, int port,
                                 uka::SamplingParams defaults = {},
                                 const vision::Config *vision_config = nullptr) {
  struct sigaction sa{};
  sa.sa_handler = interrupt;
  sigemptyset(&sa.sa_mask);
  require(sigaction(SIGINT, &sa, nullptr) == 0);
  Socket listener{socket(AF_INET, SOCK_STREAM, 0)};
  int yes = 1;
  require(setsockopt(listener.fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes) ==
          0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  require(bind(listener.fd, (sockaddr *)&addr, sizeof addr) == 0 &&
          listen(listener.fd, 8) == 0);
  std::cout << "listening 127.0.0.1:" << port << std::endl;
  while (!stopping) {
    pollfd p{listener.fd, POLLIN, 0};
    int ready = poll(&p, 1, 200);
    if (stopping)
      break;
    require(ready >= 0);
    if (!ready)
      continue;
    Socket client{accept(listener.fd, nullptr, nullptr)};
    if (client.fd < 0)
      continue;
    timeval tv{10, 0};
    for (int opt : {SO_RCVTIMEO, SO_SNDTIMEO})
      require(setsockopt(client.fd, SOL_SOCKET, opt, &tv, sizeof tv) == 0);
    HttpRequest req;
    if (!read_http_request(client.fd, req))
      continue;
    if (req.method == "OPTIONS") {
      send_str(client.fd, "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
      continue;
    }
    if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
      send_http_json(client.fd, 200, "OK", R"({"status":"ok"})");
      continue;
    }
    if (req.method == "GET" && req.path == "/v1/models") {
      send_http_json(client.fd, 200, "OK",
                     R"({"object":"list","data":[{"id":"mistral-5-nano",)"
                     R"("object":"model","owned_by":"local",)" +
                     uka::reasoning::metadata(uka::reasoning::nano) + "}]}");
      continue;
    }
    if (req.method != "POST" || req.path != "/v1/chat/completions") {
      send_http_json(client.fd, 404, "Not Found",
                     R"({"error":{"message":"unknown endpoint"}})");
      continue;
    }
    std::unique_ptr<Request> request;
    try {
      request = std::make_unique<Request>(t, req.body, engine.limit, defaults, vision_config);
    } catch (const std::invalid_argument &ex) {
      send_http_json(
          client.fd, 400, "Bad Request",
          "{\"error\":{\"message\":" + quote(string(ex.what()) == "invalid Nano tensor"
                  ? "invalid chat request or context limit exceeded" : ex.what()) + "}}");
      continue;
    } catch (const std::exception &ex) {
      std::cerr << "Nano request failed: " << ex.what() << '\n';
      send_http_json(client.fd, 500, "Internal Server Error",
                     R"({"error":{"message":"failed to prepare request"}})");
      continue;
    }
    complete(client.fd, *request, t, engine);
  }
  return 0;
}
} // namespace nano::http
