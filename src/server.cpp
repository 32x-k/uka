#include "uka/server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace uka {

namespace {

// ---- Minimal Zero-Dependency JSON Parser & Escaper (-fno-exceptions safe) ----

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonVal> obj_vals;

    const JsonVal* get(const char* key) const {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            uint32_t v = 0;
            if (c >= '0' && c <= '9') v = uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v = uint32_t(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v = uint32_t(10 + c - 'A');
            else return false;
            out = (out << 4) | v;
        }
        p += 4;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '\"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '\"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '\"': out.push_back('\"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '\"') {
            out.type = JsonVal::String;
            return parse_string(out.sval);
        }
        if (c == '{') {
            ++p;
            out.type = JsonVal::Object;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal val;
                if (!parse_value(val)) return false;
                out.obj_keys.push_back(std::move(key));
                out.obj_vals.push_back(std::move(val));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            out.type = JsonVal::Array;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal val;
                if (!parse_value(val)) return false;
                out.arr.push_back(std::move(val));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; out.type = JsonVal::Bool; out.bval = true; return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; out.type = JsonVal::Bool; out.bval = false; return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; out.type = JsonVal::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* next = nullptr;
            out.nval = std::strtod(p, &next);
            if (next == p) return false;
            p = next;
            out.type = JsonVal::Number;
            return true;
        }
        return false;
    }
};

// Return length of complete valid UTF-8 prefix of s (so incomplete trailing multi-byte char stays buffered)
size_t utf8_complete_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    // Walk back at most 3 bytes to find lead byte of trailing sequence
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) {
        --i;
        if (n - i >= 4) return n;
    }
    if (i == 0) return n;
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u) expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    const size_t actual = n - (i - 1);
    return (actual < expected) ? (i - 1) : n;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[512];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, body.size());
    if (n > 0) send_all(fd, hdr, static_cast<size_t>(n));
    send_str(fd, body);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                // Parse Content-Length (case-insensitive)
                std::string hdrs = raw.substr(0, hdr_end);
                std::string low = hdrs;
                for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                size_t cl_pos = low.find("content-length:");
                if (cl_pos != std::string::npos) {
                    const char* p = hdrs.c_str() + cl_pos + 15;
                    while (*p == ' ' || *p == '\t') ++p;
                    content_len = static_cast<size_t>(std::strtoull(p, nullptr, 10));
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) {
            break;
        }
        if (raw.size() > 64ULL * 1024 * 1024) return false; // 64 MiB safety cap
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);
    req.body = raw.substr(hdr_end + 4, content_len);
    return true;
}

std::vector<uint8_t> decode_base64(const std::string& in) {
    static constexpr int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = kLut[c];
        if (d < 0) continue;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

volatile sig_atomic_t g_stop_server = 0;

void handle_stop_signal(int) {
    g_stop_server = 1;
}

} // namespace

int run_http_server(UkaEngine& engine, const ServerConfig& cfg) {
    g_stop_server = 0;
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_stop_signal);
    ::signal(SIGTERM, handle_stop_signal);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::fprintf(stderr, "[uka-server] socket() failed\n");
        return 1;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "[uka-server] bind(%s:%d) failed\n", cfg.host.c_str(), cfg.port);
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 16) < 0) {
        std::fprintf(stderr, "[uka-server] listen() failed\n");
        ::close(srv_fd);
        return 1;
    }

    std::fprintf(stderr, "[uka-server] Listening on http://%s:%d (model=%s, max_seq=%d, prefix_cache=ON)\n",
                 cfg.host.c_str(), cfg.port, cfg.model_id.c_str(), engine.max_seq());
    std::fflush(stderr);

    uint64_t req_seq = 0;

    while (!g_stop_server) {
        pollfd pfd{};
        pfd.fd = srv_fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;

        sockaddr_in cli{};
        socklen_t cli_len = sizeof(cli);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (cfd < 0) continue;
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        HttpRequest req;
        if (!read_http_request(cfd, req)) {
            ::close(cfd);
            continue;
        }

        if (req.method == "OPTIONS") {
            const char* resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, resp, std::strlen(resp));
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && req.path == "/health") {
            send_http_json(cfd, 200, "OK", "{\"status\":\"ok\"}");
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                               "\",\"object\":\"model\",\"owned_by\":\"uka\"}]}";
            send_http_json(cfd, 200, "OK", body);
            ::close(cfd);
            continue;
        }

        if (req.method != "POST" || req.path != "/v1/chat/completions") {
            send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
            ::close(cfd);
            continue;
        }

        JsonParser jp{req.body.data(), req.body.data() + req.body.size()};
        JsonVal root;
        if (!jp.parse_value(root) || root.type != JsonVal::Object) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            ::close(cfd);
            continue;
        }

        const JsonVal* msgs = root.get("messages");
        if (!msgs || msgs->type != JsonVal::Array || msgs->arr.empty()) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
            ::close(cfd);
            continue;
        }

        // Format Qwen3 chat template (supports both text and OpenAI Vision image_url base64/file!)
        std::vector<int32_t> prompt_ids;
        std::vector<VisionInjection> vis_injs;
        std::string vis_err;
        auto append_text = [&](const std::string& s, bool recognize_thinking_tags = false) {
            if (s.empty()) return;
            auto ids = engine.tokenizer().encode(s, recognize_thinking_tags);
            prompt_ids.insert(prompt_ids.end(), ids.begin(), ids.end());
        };
        for (const auto& m : msgs->arr) {
            const JsonVal* r = m.get("role");
            const JsonVal* c = m.get("content");
            if (!r || r->type != JsonVal::String) continue;
            append_text("<|im_start|>" + r->sval + "\n");
            if (c && c->type == JsonVal::String) {
                append_text(c->sval);
            } else if (c && c->type == JsonVal::Array) {
                for (const auto& part : c->arr) {
                    const JsonVal* ptype = part.get("type");
                    if (ptype && ptype->type == JsonVal::String && ptype->sval == "image_url") {
                        const JsonVal* iu = part.get("image_url");
                        const JsonVal* urlv = (iu && iu->type == JsonVal::Object) ? iu->get("url") : iu;
                        if (urlv && urlv->type == JsonVal::String && !urlv->sval.empty()) {
                            if (!engine.has_vision()) {
                                vis_err = "Image input requires server started with --mmproj <path>";
                                break;
                            }
                            VisionInjection inj{};
                            bool ok = false;
                            const std::string& u = urlv->sval;
                            const size_t b64_pos = u.find("base64,");
                            if (u.rfind("data:", 0) == 0 && b64_pos != std::string::npos) {
                                auto raw = decode_base64(u.substr(b64_pos + 7));
                                ok = engine.vision().encode_image_bytes(
                                    raw.data(), raw.size(), inj.embeds, inj.n_tokens,
                                    engine.runtime().primary_stream(), vis_err);
                            } else {
                                ok = engine.vision().encode_image_file(
                                    u, inj.embeds, inj.n_tokens,
                                    engine.runtime().primary_stream(), vis_err);
                            }
                            if (!ok) break;
                            prompt_ids.push_back(VisionEncoder::kVisionStartId);
                            inj.start_pos = static_cast<int>(prompt_ids.size());
                            prompt_ids.insert(prompt_ids.end(), inj.n_tokens, VisionEncoder::kImagePadId);
                            prompt_ids.push_back(VisionEncoder::kVisionEndId);
                            vis_injs.push_back(std::move(inj));
                        }
                    } else {
                        const JsonVal* txt = part.get("text");
                        if (txt && txt->type == JsonVal::String) append_text(txt->sval);
                    }
                }
            }
            if (!vis_err.empty()) break;
            append_text("<|im_end|>\n");
        }
        if (!vis_err.empty()) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(vis_err) + "\"}}");
            ::close(cfd);
            continue;
        }
        const JsonVal* template_kwargs = root.get("chat_template_kwargs");
        const JsonVal* enable_thinking = template_kwargs ? template_kwargs->get("enable_thinking") : nullptr;
        const JsonVal* reasoning_effort = root.get("reasoning_effort");
        const bool thinking_off =
            (enable_thinking && enable_thinking->type == JsonVal::Bool && !enable_thinking->bval) ||
            (reasoning_effort && reasoning_effort->type == JsonVal::String && reasoning_effort->sval == "none");
        append_text("<|im_start|>assistant\n");
        if (thinking_off) append_text("<think>\n\n</think>\n\n", true);

        int max_tokens = cfg.default_max_tokens;
        if (const JsonVal* v = root.get("max_tokens"); v && v->type == JsonVal::Number && v->nval > 0) {
            max_tokens = static_cast<int>(v->nval);
        } else if (const JsonVal* v2 = root.get("max_completion_tokens"); v2 && v2->type == JsonVal::Number && v2->nval > 0) {
            max_tokens = static_cast<int>(v2->nval);
        }

        SamplingParams sp = cfg.default_sampling;
        if (const JsonVal* v = root.get("temperature"); v && v->type == JsonVal::Number) {
            sp.temperature = static_cast<float>(v->nval);
        }
        if (const JsonVal* v = root.get("top_p"); v && v->type == JsonVal::Number) {
            sp.top_p = static_cast<float>(v->nval);
        }
        if (const JsonVal* v = root.get("top_k"); v && v->type == JsonVal::Number) {
            sp.top_k = static_cast<int>(v->nval);
        }
        if (const JsonVal* v = root.get("repeat_penalty"); v && v->type == JsonVal::Number) {
            sp.repeat_penalty = static_cast<float>(v->nval);
        }
        if (const JsonVal* v = root.get("draft_temperature"); v && v->type == JsonVal::Number) {
            sp.draft_temperature = static_cast<float>(v->nval);
        }
        if (const JsonVal* v = root.get("seed"); v && v->type == JsonVal::Number) {
            sp.seed = static_cast<uint64_t>(v->nval);
        }

        bool stream = false;
        if (const JsonVal* v = root.get("stream"); v && v->type == JsonVal::Bool) {
            stream = v->bval;
        }
        bool return_token_ids = false;
        if (const JsonVal* v = root.get("return_token_ids"); v && v->type == JsonVal::Bool) {
            return_token_ids = v->bval;
        }
        const JsonVal* stream_options = root.get("stream_options");
        const JsonVal* include_usage = stream_options ? stream_options->get("include_usage") : nullptr;
        const bool stream_include_usage = include_usage && include_usage->type == JsonVal::Bool && include_usage->bval;

        std::vector<std::string> stops;
        if (const JsonVal* v = root.get("stop")) {
            if (v->type == JsonVal::String && !v->sval.empty()) stops.push_back(v->sval);
            else if (v->type == JsonVal::Array) {
                for (const auto& sv : v->arr) {
                    if (sv.type == JsonVal::String && !sv.sval.empty()) stops.push_back(sv.sval);
                }
            }
        }

        // Optional checkpoint save key: after prefill the committed state is
        // snapshotted to RAM under this key (UKA_CKPT_MAX_MB-bounded, LRU-evicted).
        // Restore is automatic: prefill_tokens_cached picks the stored checkpoint
        // with the longest prompt prefix when it beats the live KV state.
        std::string ckpt_key;
        if (const JsonVal* v = root.get("checkpoint_key"); v && v->type == JsonVal::String) {
            ckpt_key = v->sval;
        }

        engine.set_sampling(sp);
        const int prompt_tokens = static_cast<int>(prompt_ids.size());
        if (prompt_tokens >= engine.max_seq()) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_seq\"}}");
            ::close(cfd);
            continue;
        }
        max_tokens = std::min(max_tokens, engine.max_seq() - prompt_tokens);

        const std::string comp_id = "chatcmpl-uka-" + std::to_string(++req_seq);
        const auto created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        auto t_pf0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        int cache_hit = 0;
        std::string err;
        if (!engine.prefill_tokens_cached(prompt_ids, next_tok, cache_hit, err, vis_injs.empty() ? nullptr : &vis_injs)) {
            send_http_json(cfd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
            ::close(cfd);
            continue;
        }
        auto t_pf1 = std::chrono::steady_clock::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        // Explicit ("checkpoint_key") or env-gated RAM snapshot of the
        // post-prefill state. UKA_PREFIX_CHECKPOINT=1 is the feature-level
        // opt-in; UKA_CKPT_AUTOSAVE=1 remains as the narrower legacy alias.
        // next_tok is stored as the exact-match hint.
        static const bool ckpt_autosave = []() {
            const char* e = std::getenv("UKA_CKPT_AUTOSAVE");
            const char* p = std::getenv("UKA_PREFIX_CHECKPOINT");
            return (e && e[0] == '1') || (p && p[0] == '1');
        }();
        if (!ckpt_key.empty() || ckpt_autosave) {
            std::string ck_err;
            if (!engine.save_checkpoint(ckpt_key, ck_err, next_tok, !vis_injs.empty())) {
                std::fprintf(stderr, "[uka-server] checkpoint save failed: %s\n", ck_err.c_str());
            }
        }

        if (stream) {
            const char* sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(cfd, sse_hdr, std::strlen(sse_hdr))) {
                ::close(cfd);
                continue;
            }
        }

        auto t_dec0 = std::chrono::steady_clock::now();
        int generated = 0;
        int spec_steps = 0, spec_drafts = 0, spec_accepted = 0;
        std::vector<int32_t> generated_ids;
        std::string full_text;
        std::string pending_utf8;
        std::string finish_reason = "length";
        bool client_alive = true;

        auto emit_piece = [&](const std::string& piece) -> bool {
            full_text += piece;
            // Check stop strings
            for (const auto& st : stops) {
                if (full_text.size() >= st.size() &&
                    full_text.compare(full_text.size() - st.size(), st.size(), st) == 0) {
                    full_text.resize(full_text.size() - st.size());
                    finish_reason = "stop";
                    return false;
                }
            }
            if (stream) {
                pending_utf8 += piece;
                const size_t ready = utf8_complete_prefix_len(pending_utf8);
                if (ready > 0) {
                    std::string chunk_txt = pending_utf8.substr(0, ready);
                    pending_utf8.erase(0, ready);
                    std::string sse = "data: {\"id\":\"" + comp_id +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
                        ",\"model\":\"" + json_escape(cfg.model_id) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(chunk_txt) +
                        "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, sse)) {
                        client_alive = false;
                        return false;
                    }
                }
            }
            return true;
        };

        const int32_t eos_id = engine.tokenizer().eos_id();
        if (engine.has_speculator()) {
            while (generated < max_tokens && client_alive) {
                if (next_tok == eos_id) { finish_reason = "stop"; break; }
                ++generated;
                generated_ids.push_back(next_tok);
                if (!emit_piece(engine.tokenizer().decode(next_tok))) break;
                if (generated >= max_tokens) break;

                std::vector<int32_t> batch_out;
                int nd = 0, na = 0;
                if (!engine.speculative_step(next_tok, batch_out, nd, na, err)) break;
                ++spec_steps;
                spec_drafts += nd;
                spec_accepted += na;

                bool stop_now = false;
                for (size_t j = 0; j + 1 < batch_out.size() && generated < max_tokens; ++j) {
                    if (batch_out[j] == eos_id) { finish_reason = "stop"; stop_now = true; break; }
                    ++generated;
                    generated_ids.push_back(batch_out[j]);
                    if (!emit_piece(engine.tokenizer().decode(batch_out[j]))) { stop_now = true; break; }
                }
                if (stop_now) break;
                next_tok = batch_out.back();
            }
        } else {
            for (int step = 0; step < max_tokens && client_alive; ++step) {
                if (next_tok == eos_id) { finish_reason = "stop"; break; }
                ++generated;
                generated_ids.push_back(next_tok);
                if (!emit_piece(engine.tokenizer().decode(next_tok))) break;
                if (step + 1 < max_tokens) {
                    int32_t cur = next_tok;
                    if (!engine.forward_token(cur, next_tok, err)) break;
                }
            }
        }

        auto t_dec1 = std::chrono::steady_clock::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        const double tok_s  = (dec_ms > 0.0) ? (generated * 1000.0 / dec_ms) : 0.0;

        char tbuf[256];
        std::snprintf(tbuf, sizeof(tbuf),
                      "{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.2f,\"cache_hit_tokens\":%d,\"spec_steps\":%d,\"spec_drafts\":%d,\"spec_accepted\":%d}",
                      pf_ms, dec_ms, tok_s, cache_hit, spec_steps, spec_drafts, spec_accepted);
        const std::string usage =
            "{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(generated) +
            ",\"total_tokens\":" + std::to_string(prompt_tokens + generated) + "}";
        std::string token_ids_json;
        if (return_token_ids) {
            token_ids_json = ",\"token_ids\":[";
            for (size_t i = 0; i < generated_ids.size(); ++i) {
                if (i) token_ids_json += ',';
                token_ids_json += std::to_string(generated_ids[i]);
            }
            token_ids_json += ']';
        }

        if (stream && client_alive) {
            if (!pending_utf8.empty()) {
                std::string sse = "data: {\"id\":\"" + comp_id +
                    "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
                    ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(pending_utf8) +
                    "\"},\"finish_reason\":null}]}\n\n";
                send_str(cfd, sse);
            }
            std::string done_chunk = "data: {\"id\":\"" + comp_id +
                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]" +
                ",\"timings\":" + tbuf;
            if (stream_include_usage) done_chunk += ",\"usage\":" + usage;
            done_chunk += "}\n\ndata: [DONE]\n\n";
            send_str(cfd, done_chunk);
        } else if (!stream) {
            std::string resp =
                "{\"id\":\"" + comp_id +
                "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                json_escape(full_text) + "\"},\"finish_reason\":\"" + finish_reason +
                "\"}],\"usage\":" + usage + ",\"timings\":" + tbuf + token_ids_json + "}";
            send_http_json(cfd, 200, "OK", resp);
        }

        // UKA_PREFIX_CHECKPOINT=1 / UKA_CKPT_AUTOSAVE=1: also snapshot
        // prompt+generated state so the next multi-turn request prefix-matches
        // (committed tokens = prompt + reply).
        if (ckpt_autosave && client_alive) {
            std::string ck_err;
            if (!engine.save_checkpoint("", ck_err, next_tok, !vis_injs.empty())) {
                std::fprintf(stderr, "[uka-server] checkpoint save failed: %s\n", ck_err.c_str());
            }
        }

        std::fprintf(stderr, "[uka-server] #%llu POST /v1/chat/completions | prompt=%d (cache_hit=%d) | gen=%d | pf=%.0fms | dec=%.2f tok/s | stream=%d\n",
                     static_cast<unsigned long long>(req_seq), prompt_tokens, cache_hit, generated, pf_ms, tok_s, stream ? 1 : 0);
        std::fflush(stderr);
        ::close(cfd);
    }

    ::close(srv_fd);
    return 0;
}

} // namespace uka
