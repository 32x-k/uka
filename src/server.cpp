#include "uka/server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

struct InferenceJob {
    int fd = -1;
    uint64_t seq = 0;
    bool chat = true;
    JsonVal root;

    int max_tokens = 0;
    SamplingParams sp{};
    bool stream = false;
    bool return_token_ids = false;
    bool stream_include_usage = false;
    std::vector<std::string> stops;
    std::string ckpt_key;

    std::vector<int32_t> prompt_ids;
    std::vector<VisionInjection> vis_injs;
    int prompt_tokens = 0;
    int32_t next_tok = 0;
    int cache_hit = 0;
    double pf_ms = 0.0;
    std::chrono::steady_clock::time_point decode_start{};
    int generated = 0;
    int spec_steps = 0;
    int spec_drafts = 0;
    int spec_accepted = 0;
    std::vector<int32_t> generated_ids;
    std::string full_text;
    std::string pending_utf8;
    std::string finish_reason = "length";
    bool client_alive = true;
    bool stream_header_sent = false;
    bool terminal = false;
    bool canceled = false;
    int slot = -1;

    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
};

using JobPtr = std::shared_ptr<InferenceJob>;

void mark_done(const JobPtr& job) {
    {
        std::lock_guard<std::mutex> lock(job->mu);
        job->done = true;
    }
    job->cv.notify_all();
}

bool parse_options(InferenceJob& job, const ServerConfig& cfg, std::string& err) {
    const JsonVal& root = job.root;
    job.max_tokens = cfg.default_max_tokens;
    if (const JsonVal* v = root.get("max_tokens"); v && v->type == JsonVal::Number && v->nval > 0) {
        job.max_tokens = static_cast<int>(v->nval);
    } else if (const JsonVal* v2 = root.get("max_completion_tokens"); v2 && v2->type == JsonVal::Number && v2->nval > 0) {
        job.max_tokens = static_cast<int>(v2->nval);
    }

    job.sp = cfg.default_sampling;
    if (const JsonVal* v = root.get("temperature"); v && v->type == JsonVal::Number) {
        job.sp.temperature = static_cast<float>(v->nval);
    }
    if (const JsonVal* v = root.get("top_p"); v && v->type == JsonVal::Number) {
        job.sp.top_p = static_cast<float>(v->nval);
    }
    if (const JsonVal* v = root.get("top_k"); v && v->type == JsonVal::Number) {
        job.sp.top_k = static_cast<int>(v->nval);
    }
    if (const JsonVal* v = root.get("repeat_penalty"); v && v->type == JsonVal::Number) {
        job.sp.repeat_penalty = static_cast<float>(v->nval);
    }
    if (const JsonVal* v = root.get("draft_temperature"); v && v->type == JsonVal::Number) {
        job.sp.draft_temperature = static_cast<float>(v->nval);
    }
    if (const JsonVal* v = root.get("seed"); v && v->type == JsonVal::Number) {
        job.sp.seed = static_cast<uint64_t>(v->nval);
    }

    if (const JsonVal* v = root.get("stream"); v && v->type == JsonVal::Bool) {
        job.stream = v->bval;
    }
    if (const JsonVal* v = root.get("return_token_ids"); v && v->type == JsonVal::Bool) {
        job.return_token_ids = v->bval;
    }
    const JsonVal* stream_options = root.get("stream_options");
    const JsonVal* include_usage = stream_options ? stream_options->get("include_usage") : nullptr;
    job.stream_include_usage = include_usage && include_usage->type == JsonVal::Bool && include_usage->bval;

    if (const JsonVal* v = root.get("stop")) {
        if (v->type == JsonVal::String && !v->sval.empty()) job.stops.push_back(v->sval);
        else if (v->type == JsonVal::Array) {
            for (const auto& sv : v->arr) {
                if (sv.type == JsonVal::String && !sv.sval.empty()) job.stops.push_back(sv.sval);
            }
        }
    }
    if (const JsonVal* v = root.get("checkpoint_key"); v && v->type == JsonVal::String) {
        job.ckpt_key = v->sval;
    }
    if (job.max_tokens <= 0) {
        err = "max_tokens must be positive";
        return false;
    }
    return true;
}

class EngineScheduler {
public:
    EngineScheduler(UkaEngine& engine, const ServerConfig& cfg)
        : engine_(engine), cfg_(cfg), max_batch_(std::clamp(cfg.max_batch_size, 1, int(kPlainBatchSlots))) {}

    ~EngineScheduler() {
        stop();
    }

    void start() {
        worker_ = std::thread([this] { run(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) return;
            stopped_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    void submit(const JobPtr& job) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            pending_.push_back(job);
        }
        cv_.notify_one();
    }

private:
    UkaEngine& engine_;
    const ServerConfig& cfg_;
    int max_batch_ = 1;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<JobPtr> pending_;
    bool stopped_ = false;
    JobPtr single_;
    std::array<JobPtr, kPlainBatchSlots> batch_{};
    bool batch_mode_ = false;
    bool batch_disabled_ = false;

    bool batch_capable() const {
        return max_batch_ > 1 && !batch_disabled_ && engine_.plain_batch_capable();
    }

    static bool greedy_compatible(const InferenceJob& job) {
        return job.sp.temperature == 0.0f && job.sp.repeat_penalty == 1.0f;
    }

    bool batch_compatible(const InferenceJob& job) const {
        return batch_capable() && greedy_compatible(job);
    }

    JobPtr pop_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        if (pending_.empty()) return nullptr;
        JobPtr job = pending_.front();
        pending_.pop_front();
        return job;
    }

    bool have_batchable_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& job : pending_) {
            if (batch_compatible(*job)) return true;
        }
        return false;
    }

    JobPtr pop_batchable_pending() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (batch_compatible(**it)) {
                JobPtr job = *it;
                pending_.erase(it);
                return job;
            }
        }
        return nullptr;
    }

    size_t pending_count() {
        std::lock_guard<std::mutex> lock(mu_);
        return pending_.size();
    }

    int active_batch_count() const {
        int count = 0;
        for (const auto& job : batch_) count += job ? 1 : 0;
        return count;
    }

    int free_batch_slot() const {
        for (int i = 0; i < max_batch_; ++i) {
            if (!batch_[size_t(i)]) return i;
        }
        return -1;
    }

    bool client_disconnected(const InferenceJob& job) const {
        pollfd pfd{};
        pfd.fd = job.fd;
        pfd.events = POLLIN | POLLERR | POLLHUP;
        const int pr = ::poll(&pfd, 1, 0);
        if (pr <= 0) return false;
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
        if ((pfd.revents & POLLIN) != 0) {
            char byte;
            const ssize_t n = ::recv(job.fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
            return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
        }
        return false;
    }

    void cancel_job(const JobPtr& job) {
        job->client_alive = false;
        job->canceled = true;
        job->terminal = true;
    }

    bool prepare_prompt(const JobPtr& job, std::string& err) {
        const JsonVal& root = job->root;
        job->prompt_ids.clear();
        job->vis_injs.clear();
        if (job->chat) {
            const JsonVal* msgs = root.get("messages");
            if (!msgs || msgs->type != JsonVal::Array || msgs->arr.empty()) {
                err = "Missing messages array";
                return false;
            }

            std::string vis_err;
            auto append_text = [&](const std::string& s, bool recognize_thinking_tags = false) {
                if (s.empty()) return;
                auto ids = engine_.tokenizer().encode(s, recognize_thinking_tags);
                job->prompt_ids.insert(job->prompt_ids.end(), ids.begin(), ids.end());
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
                                if (!engine_.has_vision()) {
                                    vis_err = "Image input requires server started with --mmproj <path>";
                                    break;
                                }
                                VisionInjection inj{};
                                bool ok = false;
                                const std::string& u = urlv->sval;
                                const size_t b64_pos = u.find("base64,");
                                if (u.rfind("data:", 0) == 0 && b64_pos != std::string::npos) {
                                    auto raw = decode_base64(u.substr(b64_pos + 7));
                                    ok = engine_.vision().encode_image_bytes(
                                        raw.data(), raw.size(), inj.embeds, inj.n_tokens,
                                        engine_.runtime().primary_stream(), vis_err);
                                } else {
                                    ok = engine_.vision().encode_image_file(
                                        u, inj.embeds, inj.n_tokens,
                                        engine_.runtime().primary_stream(), vis_err);
                                }
                                if (!ok) break;
                                job->prompt_ids.push_back(VisionEncoder::kVisionStartId);
                                inj.start_pos = static_cast<int>(job->prompt_ids.size());
                                job->prompt_ids.insert(job->prompt_ids.end(), inj.n_tokens, VisionEncoder::kImagePadId);
                                job->prompt_ids.push_back(VisionEncoder::kVisionEndId);
                                job->vis_injs.push_back(std::move(inj));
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
                err = vis_err;
                return false;
            }
            const JsonVal* template_kwargs = root.get("chat_template_kwargs");
            const JsonVal* enable_thinking = template_kwargs ? template_kwargs->get("enable_thinking") : nullptr;
            const JsonVal* reasoning_effort = root.get("reasoning_effort");
            const bool thinking_off =
                (enable_thinking && enable_thinking->type == JsonVal::Bool && !enable_thinking->bval) ||
                (reasoning_effort && reasoning_effort->type == JsonVal::String && reasoning_effort->sval == "none");
            append_text("<|im_start|>assistant\n");
            if (thinking_off) append_text("<think>\n\n</think>\n\n", true);
        } else {
            const JsonVal* prompt = root.get("prompt");
            if (!prompt || prompt->type != JsonVal::String) {
                err = "Missing string prompt";
                return false;
            }
            job->prompt_ids = engine_.tokenizer().encode(prompt->sval);
        }

        job->prompt_tokens = static_cast<int>(job->prompt_ids.size());
        if (job->prompt_tokens == 0) {
            err = "Empty prompt";
            return false;
        }
        if (job->prompt_tokens >= engine_.max_seq()) {
            err = "Prompt exceeds max_seq";
            return false;
        }
        job->max_tokens = std::min(job->max_tokens, engine_.max_seq() - job->prompt_tokens);
        return true;
    }

    bool prefill_job(const JobPtr& job, std::string& err) {
        engine_.set_sampling(job->sp);
        const auto t_pf0 = std::chrono::steady_clock::now();
        if (!engine_.prefill_tokens_cached(job->prompt_ids, job->next_tok, job->cache_hit, err,
                                           job->vis_injs.empty() ? nullptr : &job->vis_injs)) {
            return false;
        }
        const auto t_pf1 = std::chrono::steady_clock::now();
        job->pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        // Explicit ("checkpoint_key") or env-gated RAM snapshot of the
        // post-prefill state. UKA_PREFIX_CHECKPOINT=1 is the feature-level
        // opt-in; UKA_CKPT_AUTOSAVE=1 remains as the narrower legacy alias.
        static const bool ckpt_autosave = []() {
            const char* e = std::getenv("UKA_CKPT_AUTOSAVE");
            const char* p = std::getenv("UKA_PREFIX_CHECKPOINT");
            return (e && e[0] == '1') || (p && p[0] == '1');
        }();
        if (!job->ckpt_key.empty() || ckpt_autosave) {
            std::string ck_err;
            if (!engine_.save_checkpoint(job->ckpt_key, ck_err, job->next_tok, !job->vis_injs.empty())) {
                std::fprintf(stderr, "[uka-server] checkpoint save failed: %s\n", ck_err.c_str());
            }
        }
        job->decode_start = std::chrono::steady_clock::now();
        return true;
    }

    bool prepare_and_prefill(const JobPtr& job) {
        std::string err;
        if (!prepare_prompt(job, err)) {
            fail_job(job, err, 400, "Bad Request");
            return false;
        }
        if (!prefill_job(job, err)) {
            fail_job(job, err);
            return false;
        }
        return true;
    }

    bool send_stream_header(const JobPtr& job) {
        if (!job->stream || job->stream_header_sent) return true;
        const char* sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(job->fd, sse_hdr, std::strlen(sse_hdr))) {
            job->client_alive = false;
            job->canceled = true;
            job->terminal = true;
            return false;
        }
        job->stream_header_sent = true;
        return true;
    }

    void fail_job(const JobPtr& job, const std::string& err, int status = 500, const char* status_text = "Internal Server Error") {
        if (!job->stream_header_sent) {
            send_http_json(job->fd, status, status_text,
                           "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
        }
        job->terminal = true;
        mark_done(job);
    }

    bool emit_piece(const JobPtr& job, const std::string& piece) {
        job->full_text += piece;
        for (const auto& st : job->stops) {
            if (job->full_text.size() >= st.size() &&
                job->full_text.compare(job->full_text.size() - st.size(), st.size(), st) == 0) {
                job->full_text.resize(job->full_text.size() - st.size());
                job->finish_reason = "stop";
                return false;
            }
        }
        if (job->stream) {
            job->pending_utf8 += piece;
            const size_t ready = utf8_complete_prefix_len(job->pending_utf8);
            if (ready > 0) {
                std::string chunk_txt = job->pending_utf8.substr(0, ready);
                job->pending_utf8.erase(0, ready);
                const std::string sse = make_stream_chunk(job, chunk_txt, false);
                if (!send_str(job->fd, sse)) {
                    job->client_alive = false;
                    job->canceled = true;
                    return false;
                }
            }
        }
        return true;
    }

    std::string make_stream_chunk(const JobPtr& job, const std::string& text, bool final) const {
        const auto created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string out = "data: {\"id\":\"" + completion_id(job) +
            "\",\"object\":\"" + std::string(job->chat ? "chat.completion.chunk" : "text_completion.chunk") +
            "\",\"created\":" + std::to_string(created_ts) +
            ",\"model\":\"" + json_escape(cfg_.model_id) + "\",\"choices\":[{\"index\":0,";
        if (job->chat) {
            if (final) out += "\"delta\":{}";
            else out += "\"delta\":{\"content\":\"" + json_escape(text) + "\"}";
        } else {
            out += "\"text\":\"" + json_escape(final ? std::string() : text) + "\"";
        }
        out += ",\"finish_reason\":";
        if (final) out += "\"" + job->finish_reason + "\"";
        else out += "null";
        out += "}]";
        if (final) {
            const double dec_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - job->decode_start).count();
            const double tok_s = (dec_ms > 0.0) ? (job->generated * 1000.0 / dec_ms) : 0.0;
            char tbuf[256];
            std::snprintf(tbuf, sizeof(tbuf),
                          "{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.2f,\"cache_hit_tokens\":%d,\"spec_steps\":%d,\"spec_drafts\":%d,\"spec_accepted\":%d}",
                          job->pf_ms, dec_ms, tok_s, job->cache_hit, job->spec_steps, job->spec_drafts, job->spec_accepted);
            out += ",\"timings\":" + std::string(tbuf);
            if (job->stream_include_usage) out += ",\"usage\":" + usage_json(job);
            if (job->return_token_ids) {
                out += ",\"token_ids\":[";
                for (size_t i = 0; i < job->generated_ids.size(); ++i) {
                    if (i) out += ',';
                    out += std::to_string(job->generated_ids[i]);
                }
                out += ']';
            }
        }
        out += "}\n\n";
        return out;
    }

    std::string completion_id(const JobPtr& job) const {
        return std::string(job->chat ? "chatcmpl-uka-" : "cmpl-uka-") + std::to_string(job->seq);
    }

    std::string usage_json(const JobPtr& job) const {
        return "{\"prompt_tokens\":" + std::to_string(job->prompt_tokens) +
               ",\"completion_tokens\":" + std::to_string(job->generated) +
               ",\"total_tokens\":" + std::to_string(job->prompt_tokens + job->generated) + "}";
    }

    void finish_job(const JobPtr& job) {
        if (!job->canceled && job->client_alive && send_stream_header(job)) {
            if (job->stream) {
                if (!job->pending_utf8.empty()) {
                    send_str(job->fd, make_stream_chunk(job, job->pending_utf8, false));
                    job->pending_utf8.clear();
                }
                std::string done_chunk = make_stream_chunk(job, "", true) + "data: [DONE]\n\n";
                send_str(job->fd, done_chunk);
            } else if (!job->stream_header_sent) {
                const auto created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                const double dec_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - job->decode_start).count();
                const double tok_s = (dec_ms > 0.0) ? (job->generated * 1000.0 / dec_ms) : 0.0;
                char tbuf[256];
                std::snprintf(tbuf, sizeof(tbuf),
                              "{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.2f,\"cache_hit_tokens\":%d,\"spec_steps\":%d,\"spec_drafts\":%d,\"spec_accepted\":%d}",
                              job->pf_ms, dec_ms, tok_s, job->cache_hit, job->spec_steps, job->spec_drafts, job->spec_accepted);
                std::string token_ids_json;
                if (job->return_token_ids) {
                    token_ids_json = ",\"token_ids\":[";
                    for (size_t i = 0; i < job->generated_ids.size(); ++i) {
                        if (i) token_ids_json += ',';
                        token_ids_json += std::to_string(job->generated_ids[i]);
                    }
                    token_ids_json += ']';
                }
                std::string resp;
                if (job->chat) {
                    resp = "{\"id\":\"" + completion_id(job) +
                        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts) +
                        ",\"model\":\"" + json_escape(cfg_.model_id) +
                        "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                        json_escape(job->full_text) + "\"},\"finish_reason\":\"" + job->finish_reason +
                        "\"}],\"usage\":" + usage_json(job) + ",\"timings\":" + tbuf + token_ids_json + "}";
                } else {
                    resp = "{\"id\":\"" + completion_id(job) +
                        "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                        ",\"model\":\"" + json_escape(cfg_.model_id) +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(job->full_text) +
                        "\",\"finish_reason\":\"" + job->finish_reason +
                        "\"}],\"usage\":" + usage_json(job) + ",\"timings\":" + tbuf + token_ids_json + "}";
                }
                send_http_json(job->fd, 200, "OK", resp);
            }
        }

        const double dec_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - job->decode_start).count();
        const double tok_s = (dec_ms > 0.0) ? (job->generated * 1000.0 / dec_ms) : 0.0;
        std::fprintf(stderr, "[uka-server] #%llu POST %s | prompt=%d (cache_hit=%d) | gen=%d | pf=%.0fms | dec=%.2f tok/s | stream=%d%s\n",
                     static_cast<unsigned long long>(job->seq), job->chat ? "/v1/chat/completions" : "/v1/completions",
                     job->prompt_tokens, job->cache_hit, job->generated, job->pf_ms, tok_s, job->stream ? 1 : 0,
                     job->canceled ? " | canceled=1" : "");
        std::fflush(stderr);
        mark_done(job);
    }

    bool emit_current_token(const JobPtr& job) {
        if (job->next_tok == engine_.tokenizer().eos_id()) {
            job->finish_reason = "stop";
            job->terminal = true;
            return false;
        }
        ++job->generated;
        job->generated_ids.push_back(job->next_tok);
        const bool keep_going = emit_piece(job, engine_.tokenizer().decode(job->next_tok));
        if (!keep_going || job->generated >= job->max_tokens) {
            job->terminal = true;
            return false;
        }
        return true;
    }

    void single_decode_step(const JobPtr& job) {
        std::string err;
        if (engine_.has_speculator()) {
            if (!emit_current_token(job)) return;
            std::vector<int32_t> batch_out;
            int nd = 0, na = 0;
            if (!engine_.speculative_step(job->next_tok, batch_out, nd, na, err)) {
                job->terminal = true;
                return;
            }
            ++job->spec_steps;
            job->spec_drafts += nd;
            job->spec_accepted += na;
            for (size_t j = 0; j + 1 < batch_out.size() && job->generated < job->max_tokens; ++j) {
                if (batch_out[j] == engine_.tokenizer().eos_id()) {
                    job->finish_reason = "stop";
                    job->terminal = true;
                    break;
                }
                ++job->generated;
                job->generated_ids.push_back(batch_out[j]);
                if (!emit_piece(job, engine_.tokenizer().decode(batch_out[j]))) {
                    job->terminal = true;
                    break;
                }
            }
            if (job->generated >= job->max_tokens) job->terminal = true;
            if (!job->terminal) job->next_tok = batch_out.back();
            return;
        }

        if (!emit_current_token(job)) return;
        const int32_t cur = job->next_tok;
        if (!engine_.forward_token(cur, job->next_tok, err)) {
            job->terminal = true;
        }
    }

    bool seed_current_job(const JobPtr& job, int slot) {
        std::string err;
        if (!engine_.seed_batch_slot(size_t(slot), err)) {
            std::fprintf(stderr, "[uka-server] batch seed failed on slot %d: %s; falling back to serialized decode\n",
                         slot, err.c_str());
            batch_disabled_ = true;
            return false;
        }
        job->slot = slot;
        batch_[size_t(slot)] = job;
        return true;
    }

    bool transition_single_to_batch() {
        if (!single_ || !batch_compatible(*single_)) return false;
        const int slot = free_batch_slot();
        if (slot < 0) return false;
        if (!seed_current_job(single_, slot)) return false;
        single_.reset();
        batch_mode_ = true;
        SamplingParams greedy{};
        greedy.temperature = 0.0f;
        greedy.repeat_penalty = 1.0f;
        engine_.set_sampling(greedy);
        admit_batch_jobs();
        return true;
    }

    void admit_batch_jobs() {
        while (batch_mode_ && free_batch_slot() >= 0) {
            JobPtr job = pop_batchable_pending();
            if (!job) return;
            if (!prepare_and_prefill(job)) continue;
            const int slot = free_batch_slot();
            if (slot < 0 || !engine_.plain_batch_capable() || !greedy_compatible(*job) || !job->vis_injs.empty()) {
                single_ = job;
                return;
            }
            if (!seed_current_job(job, slot)) {
                single_ = job;
                return;
            }
            send_stream_header(job);
        }
    }

    void batch_decode_round() {
        admit_batch_jobs();
        std::vector<BatchReq> requests;
        for (auto& slot_job : batch_) {
            if (!slot_job) continue;
            if (client_disconnected(*slot_job)) cancel_job(slot_job);
            if (!slot_job->terminal) emit_current_token(slot_job);
            if (slot_job->terminal) {
                finish_job(slot_job);
                batch_[size_t(slot_job->slot)].reset();
                continue;
            }
            if (slot_job->generated < slot_job->max_tokens) {
                requests.push_back({size_t(slot_job->slot), slot_job->next_tok});
            }
        }
        if (requests.empty()) return;
        std::vector<int32_t> predictions;
        std::string err;
        if (!engine_.forward_batch_plain(requests, predictions, err)) {
            std::fprintf(stderr, "[uka-server] batch decode failed: %s\n", err.c_str());
            for (const auto& req : requests) {
                auto& job = batch_[req.slot];
                if (job) {
                    job->terminal = true;
                    finish_job(job);
                    job.reset();
                }
            }
            batch_disabled_ = true;
            return;
        }
        for (size_t row = 0; row < requests.size(); ++row) {
            auto& job = batch_[requests[row].slot];
            if (job) job->next_tok = predictions[row];
        }
    }

    void finish_single_if_terminal() {
        if (single_ && single_->terminal) {
            finish_job(single_);
            single_.reset();
        }
    }

    void run() {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                if (stopped_) return;
                if (!single_ && !batch_mode_ && pending_.empty()) {
                    cv_.wait_for(lock, std::chrono::milliseconds(50));
                    if (stopped_) return;
                    if (pending_.empty()) continue;
                }
            }

            if (!single_ && !batch_mode_) {
                JobPtr job = pop_pending();
                if (!job) continue;
                if (!prepare_and_prefill(job)) continue;
                if (batch_compatible(*job) && have_batchable_pending()) {
                    const int slot = free_batch_slot();
                    if (slot >= 0 && seed_current_job(job, slot)) {
                        batch_mode_ = true;
                        send_stream_header(job);
                        admit_batch_jobs();
                        continue;
                    }
                }
                single_ = job;
                send_stream_header(job);
                continue;
            }

            if (single_) {
                if (client_disconnected(*single_)) cancel_job(single_);
                if (!single_->terminal && batch_compatible(*single_) && have_batchable_pending() &&
                    transition_single_to_batch()) {
                    continue;
                }
                if (!single_->terminal) single_decode_step(single_);
                finish_single_if_terminal();
                continue;
            }

            if (batch_mode_) {
                batch_decode_round();
                if (active_batch_count() == 0) {
                    batch_mode_ = false;
                    for (auto& job : batch_) job.reset();
                }
                continue;
            }
        }
    }
};

void handle_connection(int cfd, EngineScheduler& scheduler, const ServerConfig& cfg, std::atomic<uint64_t>& req_seq) {
    HttpRequest req;
    if (!read_http_request(cfd, req)) {
        ::close(cfd);
        return;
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
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        send_http_json(cfd, 200, "OK", "{\"status\":\"ok\"}");
        ::close(cfd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                           "\",\"object\":\"model\",\"owned_by\":\"uka\"}]}";
        send_http_json(cfd, 200, "OK", body);
        ::close(cfd);
        return;
    }

    const bool chat = req.path == "/v1/chat/completions";
    const bool completion = req.path == "/v1/completions";
    if (req.method != "POST" || (!chat && !completion)) {
        send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        ::close(cfd);
        return;
    }

    JsonParser jp{req.body.data(), req.body.data() + req.body.size()};
    auto job = std::make_shared<InferenceJob>();
    job->fd = cfd;
    job->seq = ++req_seq;
    job->chat = chat;
    if (!jp.parse_value(job->root) || job->root.type != JsonVal::Object) {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
        ::close(cfd);
        return;
    }
    std::string opt_err;
    if (!parse_options(*job, cfg, opt_err)) {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(opt_err) + "\"}}");
        ::close(cfd);
        return;
    }
    scheduler.submit(job);
    std::unique_lock<std::mutex> lock(job->mu);
    job->cv.wait(lock, [&] { return job->done; });
    ::close(cfd);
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

    const int max_batch = std::clamp(cfg.max_batch_size, 1, int(kPlainBatchSlots));
    std::fprintf(stderr, "[uka-server] Listening on http://%s:%d (model=%s, max_seq=%d, prefix_cache=ON, max_batch=%d)\n",
                 cfg.host.c_str(), cfg.port, cfg.model_id.c_str(), engine.max_seq(), max_batch);
    std::fflush(stderr);

    EngineScheduler scheduler(engine, cfg);
    scheduler.start();
    std::atomic<uint64_t> req_seq{0};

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
        std::thread([cfd, &scheduler, &cfg, &req_seq] { handle_connection(cfd, scheduler, cfg, req_seq); }).detach();
    }

    scheduler.stop();
    ::close(srv_fd);
    return 0;
}

} // namespace uka
