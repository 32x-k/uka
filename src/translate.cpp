#include "uka/translate.hpp"

#include "uka/server_json.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>

namespace uka {

namespace {

using Clock = std::chrono::steady_clock;

bool ascii_ieq(char a, char b) {
    return std::tolower(static_cast<unsigned char>(a)) ==
           std::tolower(static_cast<unsigned char>(b));
}

bool starts_with_ci(const std::string& s, size_t pos, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (pos + n > s.size()) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!ascii_ieq(s[pos + i], prefix[i])) return false;
    }
    return true;
}

bool is_space(unsigned char c) {
    return std::isspace(c) != 0;
}

uint32_t decode_utf8_at(std::string_view s, size_t pos, size_t& width) {
    if (pos >= s.size()) {
        width = 0;
        return 0;
    }
    const auto lead = static_cast<unsigned char>(s[pos]);
    if (lead < 0x80u) {
        width = 1;
        return lead;
    }
    size_t need = 0;
    uint32_t cp = 0;
    if ((lead & 0xE0u) == 0xC0u) {
        need = 2;
        cp = lead & 0x1Fu;
    } else if ((lead & 0xF0u) == 0xE0u) {
        need = 3;
        cp = lead & 0x0Fu;
    } else if ((lead & 0xF8u) == 0xF0u) {
        need = 4;
        cp = lead & 0x07u;
    } else {
        width = 1;
        return lead;
    }
    if (pos + need > s.size()) {
        width = 1;
        return lead;
    }
    for (size_t i = 1; i < need; ++i) {
        const auto c = static_cast<unsigned char>(s[pos + i]);
        if ((c & 0xC0u) != 0x80u) {
            width = 1;
            return lead;
        }
        cp = (cp << 6) | (c & 0x3Fu);
    }
    width = need;
    return cp;
}

struct ParsedUrl {
    std::string host;
    std::string port = "80";
    std::string base_path;
};

bool parse_http_url(const std::string& url, ParsedUrl& out, std::string& err) {
    if (url.rfind("https://", 0) == 0) {
        err = "https translate URLs are not supported by the lightweight POSIX client";
        return false;
    }
    if (url.rfind("http://", 0) != 0) {
        err = "translate URL must start with http://";
        return false;
    }
    size_t pos = 7;
    const size_t slash = url.find('/', pos);
    std::string authority = url.substr(pos, slash == std::string::npos ? std::string::npos : slash - pos);
    out.base_path = slash == std::string::npos ? std::string() : url.substr(slash);
    while (!out.base_path.empty() && out.base_path.back() == '/') out.base_path.pop_back();
    if (authority.empty()) {
        err = "translate URL has no host";
        return false;
    }
    if (authority.front() == '[') {
        const size_t close = authority.find(']');
        if (close == std::string::npos) {
            err = "invalid IPv6 translate URL";
            return false;
        }
        out.host = authority.substr(1, close - 1);
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') {
                err = "invalid translate URL authority";
                return false;
            }
            out.port = authority.substr(close + 2);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon == std::string::npos) {
            out.host = authority;
        } else {
            out.host = authority.substr(0, colon);
            out.port = authority.substr(colon + 1);
        }
    }
    if (out.host.empty() || out.port.empty() ||
        !std::all_of(out.port.begin(), out.port.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
        err = "invalid translate URL host or port";
        return false;
    }
    return true;
}

int remaining_ms(Clock::time_point deadline) {
    const auto now = Clock::now();
    if (now >= deadline) return 0;
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()) + 1;
}

bool wait_fd(int fd, short events, Clock::time_point deadline) {
    while (true) {
        const int ms = remaining_ms(deadline);
        if (ms <= 0) return false;
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = events;
        const int rc = ::poll(&pfd, 1, ms);
        if (rc > 0) return (pfd.revents & (events | POLLERR | POLLHUP)) != 0;
        if (rc == 0) return false;
        if (errno != EINTR) return false;
    }
}

bool write_all_timeout(int fd, const char* data, size_t len, Clock::time_point deadline) {
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::send(fd, data + done, len - done, MSG_NOSIGNAL);
        if (n > 0) {
            done += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!wait_fd(fd, POLLOUT, deadline)) return false;
            continue;
        }
        return false;
    }
    return true;
}

class FdGuard {
public:
    explicit FdGuard(int fd = -1) : fd_(fd) {}
    ~FdGuard() { if (fd_ >= 0) ::close(fd_); }
    int get() const { return fd_; }
    int release() { const int fd = fd_; fd_ = -1; return fd; }
    void reset(int fd) {
        if (fd_ >= 0) ::close(fd_);
        fd_ = fd;
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
private:
    int fd_;
};

int connect_timeout(const addrinfo* addresses, Clock::time_point deadline) {
    for (const addrinfo* ai = addresses; ai; ai = ai->ai_next) {
        FdGuard fd(::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol));
        if (fd.get() < 0) continue;
        const int flags = ::fcntl(fd.get(), F_GETFL, 0);
        if (flags < 0 || ::fcntl(fd.get(), F_SETFL, flags | O_NONBLOCK) < 0) continue;
        int rc = ::connect(fd.get(), ai->ai_addr, ai->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            if (!wait_fd(fd.get(), POLLOUT, deadline)) continue;
            int so_error = 0;
            socklen_t len = sizeof(so_error);
            if (::getsockopt(fd.get(), SOL_SOCKET, SO_ERROR, &so_error, &len) < 0 || so_error != 0) continue;
        } else if (rc < 0) {
            continue;
        }
        return fd.release();
    }
    return -1;
}

bool decode_chunked_body(const std::string& encoded, std::string& body) {
    body.clear();
    size_t pos = 0;
    while (true) {
        const size_t eol = encoded.find("\r\n", pos);
        if (eol == std::string::npos) return false;
        const std::string size_text = encoded.substr(pos, eol - pos);
        char* endptr = nullptr;
        const unsigned long size = std::strtoul(size_text.c_str(), &endptr, 16);
        if (endptr == size_text.c_str()) return false;
        pos = eol + 2;
        if (pos + size + 2 > encoded.size()) return false;
        if (size == 0) return true;
        body.append(encoded, pos, size);
        pos += size;
        if (encoded.compare(pos, 2, "\r\n") != 0) return false;
        pos += 2;
    }
}

bool read_http_response(int fd, std::string& status_line, std::string& body,
                        Clock::time_point deadline, std::string& err) {
    std::string raw;
    raw.reserve(8192);
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_length = std::string::npos;
    bool chunked = false;
    bool complete = false;

    while (!complete) {
        if (remaining_ms(deadline) <= 0) {
            err = "timed out waiting for translate response";
            return false;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!wait_fd(fd, POLLIN, deadline)) {
                err = "timed out waiting for translate response";
                return false;
            }
            continue;
        }
        if (n == 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 16ULL * 1024 * 1024) {
            err = "translate response exceeds safety limit";
            return false;
        }
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string headers = raw.substr(0, header_end);
                std::string lower = headers;
                for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                const size_t cl = lower.find("\r\ncontent-length:");
                if (cl != std::string::npos) {
                    const char* value = headers.c_str() + cl + std::strlen("\r\ncontent-length:");
                    while (*value == ' ' || *value == '\t') ++value;
                    content_length = static_cast<size_t>(std::strtoull(value, nullptr, 10));
                }
                chunked = lower.find("transfer-encoding:") != std::string::npos &&
                          lower.find("chunked") != std::string::npos;
            }
        }
        if (header_end != std::string::npos) {
            const size_t body_start = header_end + 4;
            if (content_length != std::string::npos && raw.size() >= body_start + content_length) {
                raw.resize(body_start + content_length);
                complete = true;
            } else if (chunked && raw.find("\r\n0\r\n", body_start) != std::string::npos) {
                complete = true;
            }
        }
    }

    if (header_end == std::string::npos) {
        err = "malformed translate HTTP response";
        return false;
    }
    const size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos || line_end > header_end) {
        err = "malformed translate HTTP status line";
        return false;
    }
    status_line = raw.substr(0, line_end);
    body = raw.substr(header_end + 4);
    if (chunked) {
        std::string decoded;
        if (!decode_chunked_body(body, decoded)) {
            err = "malformed chunked translate response";
            return false;
        }
        body = std::move(decoded);
    } else if (content_length != std::string::npos && body.size() > content_length) {
        body.resize(content_length);
    }
    return true;
}

void trim_translation_result(std::string& text) {
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    size_t first = 0;
    while (first < text.size() && (text[first] == '\n' || text[first] == '\r')) ++first;
    if (first) text.erase(0, first);
}

const char* language_name(TranslationDirection direction, bool source) {
    if (direction == TranslationDirection::JapaneseToEnglish) return source ? "Japanese" : "English";
    return source ? "English" : "Japanese";
}

bool parse_fence_line(const std::string& line, char& fence_char, size_t& fence_len) {
    size_t pos = 0;
    size_t spaces = 0;
    while (pos < line.size() && line[pos] == ' ' && spaces < 4) {
        ++pos;
        ++spaces;
    }
    if (spaces > 3 || pos >= line.size()) return false;
    const char c = line[pos];
    if (c != '`' && c != '~') return false;
    size_t len = 0;
    while (pos + len < line.size() && line[pos + len] == c) ++len;
    if (len < 3) return false;
    fence_char = c;
    fence_len = len;
    return true;
}

bool could_be_fence_prefix(const std::string& text) {
    size_t pos = 0;
    size_t spaces = 0;
    while (pos < text.size() && text[pos] == ' ' && spaces < 4) {
        ++pos;
        ++spaces;
    }
    if (spaces > 3) return false;
    if (pos >= text.size()) return true;
    const char c = text[pos];
    if (c != '`' && c != '~') return false;
    size_t len = 0;
    while (pos + len < text.size() && text[pos + len] == c) ++len;
    return pos + len == text.size() || len >= 3;
}

void append_prose_segments(const std::string& text, bool translate_think,
                           std::vector<MarkupSegment>& out) {
    size_t prose_start = 0;
    size_t pos = 0;
    auto flush_prose_until = [&](size_t end) {
        if (end > prose_start) {
            out.push_back({MarkupSegmentKind::Prose, text.substr(prose_start, end - prose_start)});
        }
    };

    while (pos < text.size()) {
        if (text.compare(pos, 7, "<think>") == 0) {
            if (!translate_think) {
                const size_t close = text.find("</think>", pos + 7);
                const size_t end = close == std::string::npos ? text.size() : close + 8;
                flush_prose_until(pos);
                out.push_back({MarkupSegmentKind::Think, text.substr(pos, end - pos)});
                pos = end;
                prose_start = pos;
                continue;
            }
            flush_prose_until(pos);
            out.push_back({MarkupSegmentKind::Think, text.substr(pos, 7)});
            pos += 7;
            prose_start = pos;
            continue;
        }
        if (text.compare(pos, 8, "</think>") == 0) {
            flush_prose_until(pos);
            out.push_back({MarkupSegmentKind::Think, text.substr(pos, 8)});
            pos += 8;
            prose_start = pos;
            continue;
        }
        if (text[pos] == '`') {
            size_t run = 1;
            while (pos + run < text.size() && text[pos + run] == '`') ++run;
            const std::string marker(run, '`');
            const size_t close = text.find(marker, pos + run);
            if (close != std::string::npos) {
                const size_t end = close + run;
                flush_prose_until(pos);
                out.push_back({MarkupSegmentKind::InlineCode, text.substr(pos, end - pos)});
                pos = end;
                prose_start = pos;
                continue;
            }
        }
        const bool url_start = starts_with_ci(text, pos, "http://") || starts_with_ci(text, pos, "https://");
        if (url_start) {
            size_t end = pos;
            while (end < text.size()) {
                const unsigned char c = static_cast<unsigned char>(text[end]);
                if (is_space(c) || c == '<' || c == '>' || c == '(' || c == ')' ||
                    c == '[' || c == ']' || c == '\"' || c == '\'') break;
                ++end;
            }
            if (end > pos) {
                flush_prose_until(pos);
                out.push_back({MarkupSegmentKind::Url, text.substr(pos, end - pos)});
                pos = end;
                prose_start = pos;
                continue;
            }
        }
        ++pos;
    }
    flush_prose_until(text.size());
}

size_t suffix_prefix_len(const std::string& text, const std::string& needle) {
    const size_t max_len = std::min(text.size(), needle.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (text.compare(text.size() - len, len, needle, 0, len) == 0) return len;
    }
    return 0;
}

bool url_context_start(const std::string& text, size_t pos) {
    if (pos == 0) return true;
    const unsigned char prev = static_cast<unsigned char>(text[pos - 1]);
    return is_space(prev) || prev == '(' || prev == '[' || prev == '<' || prev == '\"' || prev == '\'';
}

size_t find_sentence_boundary(const std::string& text, size_t limit) {
    bool in_code = false;
    size_t code_len = 0;
    bool in_url = false;
    for (size_t i = 0; i < limit; ++i) {
        const char c = text[i];
        if (in_url) {
            if (is_space(static_cast<unsigned char>(c))) in_url = false;
            continue;
        }
        if (in_code) {
            if (c == '`') {
                size_t run = 1;
                while (i + run < limit && text[i + run] == '`') ++run;
                if (run == code_len) in_code = false;
                i += run - 1;
            }
            continue;
        }
        if (c == '`') {
            code_len = 1;
            while (i + code_len < limit && text[i + code_len] == '`') ++code_len;
            in_code = true;
            i += code_len - 1;
            continue;
        }
        if ((starts_with_ci(text, i, "http://") || starts_with_ci(text, i, "https://")) &&
            url_context_start(text, i)) {
            in_url = true;
            continue;
        }
        if ((c == '.' || c == '!' || c == '?') && i + 1 < limit &&
            is_space(static_cast<unsigned char>(text[i + 1]))) {
            return i;
        }
    }
    return std::string::npos;
}

} // namespace

TranslateConfig translate_config_from_env() {
    TranslateConfig cfg;
    if (const char* value = std::getenv("UKA_TRANSLATE_URL")) cfg.url = value;
    if (const char* value = std::getenv("UKA_TRANSLATE_MODEL"); value && *value) cfg.model = value;
    if (const char* value = std::getenv("UKA_TRANSLATE_ENDPOINT"); value && *value) cfg.endpoint = value;
    if (const char* value = std::getenv("UKA_TRANSLATE_THINK")) {
        cfg.translate_think = value[0] == '1' || value[0] == 't' || value[0] == 'T' ||
                              value[0] == 'y' || value[0] == 'Y';
    }
    if (const char* value = std::getenv("UKA_TRANSLATE_TIMEOUT_MS")) {
        const int timeout = std::atoi(value);
        if (timeout > 0) cfg.timeout_ms = timeout;
    }
    return cfg;
}

bool text_has_japanese(std::string_view text) {
    for (size_t pos = 0; pos < text.size();) {
        size_t width = 0;
        const uint32_t cp = decode_utf8_at(text, pos, width);
        pos += width ? width : 1;
        if ((cp >= 0x3040u && cp <= 0x30FFu) ||
            (cp >= 0x3400u && cp <= 0x9FFFu) ||
            (cp >= 0xF900u && cp <= 0xFAFFu) ||
            (cp >= 0x20000u && cp <= 0x2FA1Fu)) return true;
    }
    return false;
}

bool text_has_latin(std::string_view text) {
    for (unsigned char c : text) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    }
    return false;
}

std::vector<MarkupSegment> split_markup_segments(const std::string& text, bool translate_think) {
    std::vector<MarkupSegment> line_segments;
    bool in_fence = false;
    char fence_char = '`';
    size_t fence_len = 0;
    size_t prose_start = 0;
    size_t protected_start = 0;
    size_t pos = 0;

    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        end = end == std::string::npos ? text.size() : end + 1;
        std::string line = text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\n') line.pop_back();
        if (!line.empty() && line.back() == '\r') line.pop_back();
        char line_char = '`';
        size_t line_len = 0;
        const bool is_fence = parse_fence_line(line, line_char, line_len);
        if (!in_fence && is_fence) {
            if (pos > prose_start) {
                append_prose_segments(text.substr(prose_start, pos - prose_start), translate_think, line_segments);
            }
            protected_start = pos;
            in_fence = true;
            fence_char = line_char;
            fence_len = line_len;
        } else if (in_fence && is_fence && line_char == fence_char && line_len >= fence_len) {
            line_segments.push_back({MarkupSegmentKind::FencedCode, text.substr(protected_start, end - protected_start)});
            in_fence = false;
            prose_start = end;
        }
        pos = end;
    }
    if (in_fence) {
        line_segments.push_back({MarkupSegmentKind::FencedCode, text.substr(protected_start)});
    } else if (prose_start < text.size()) {
        append_prose_segments(text.substr(prose_start), translate_think, line_segments);
    }
    return line_segments;
}

TranslateClient::TranslateClient(TranslateConfig cfg) : cfg_(std::move(cfg)) {}

bool TranslateClient::translate(const std::string& text, TranslationDirection direction,
                                std::string& out, std::string& err) const {
    out.clear();
    err.clear();
    if (!cfg_.enabled()) {
        err = "translate URL is not configured";
        return false;
    }
    ParsedUrl parsed;
    if (!parse_http_url(cfg_.url, parsed, err)) return false;

    std::string endpoint = cfg_.endpoint.empty() ? "/v1/chat/completions" : cfg_.endpoint;
    if (endpoint.front() != '/') endpoint.insert(endpoint.begin(), '/');
    const std::string path = parsed.base_path + endpoint;
    const bool chat_endpoint = path.find("/chat/completions") != std::string::npos;

    const std::string prompt =
        "<|plamo:op|>dataset\ntranslation\n<|plamo:op|>input lang=" +
        std::string(language_name(direction, true)) + "\n" + text +
        "\n<|plamo:op|>output lang=" + language_name(direction, false) + "\n";

    const int max_tokens = std::clamp<int>(static_cast<int>(text.size() / 2) + 512, 512, 2048);
    std::string payload = "{\"model\":\"" + json_escape(cfg_.model) + "\",";
    if (chat_endpoint) {
        payload += "\"messages\":[{\"role\":\"user\",\"content\":\"" + json_escape(prompt) + "\"}],";
    } else {
        payload += "\"prompt\":\"" + json_escape(prompt) + "\",";
    }
    payload += "\"temperature\":0,\"max_tokens\":" + std::to_string(max_tokens) +
               ",\"stream\":false,\"stop\":[\"<|plamo:op|>\"]}";

    const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(std::max(cfg_.timeout_ms, 1));
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* addresses = nullptr;
    if (::getaddrinfo(parsed.host.c_str(), parsed.port.c_str(), &hints, &addresses) != 0) {
        err = "could not resolve translate host " + parsed.host;
        return false;
    }
    FdGuard fd(connect_timeout(addresses, deadline));
    ::freeaddrinfo(addresses);
    if (fd.get() < 0) {
        err = "could not connect to translate sidecar " + parsed.host + ":" + parsed.port;
        return false;
    }

    const std::string host_header = parsed.port == "80" ? parsed.host : parsed.host + ":" + parsed.port;
    const std::string request =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: " + host_header + "\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Accept: application/json\r\n"
        "Content-Length: " + std::to_string(payload.size()) + "\r\n"
        "Connection: close\r\n\r\n" + payload;
    if (!write_all_timeout(fd.get(), request.data(), request.size(), deadline)) {
        err = "timed out or failed writing translate request";
        return false;
    }

    std::string status_line;
    std::string body;
    if (!read_http_response(fd.get(), status_line, body, deadline, err)) return false;
    int status = 0;
    if (std::sscanf(status_line.c_str(), "HTTP/%*d.%*d %d", &status) != 1) {
        err = "malformed translate HTTP status";
        return false;
    }
    if (status < 200 || status >= 300) {
        err = "translate sidecar returned HTTP " + std::to_string(status);
        return false;
    }

    JsonParser parser{body.data(), body.data() + body.size()};
    JsonVal root;
    if (!parser.parse_value(root) || root.type != JsonVal::Object) {
        err = "translate sidecar returned invalid JSON";
        return false;
    }
    const JsonVal* choices = root.get("choices");
    if (!choices || choices->type != JsonVal::Array || choices->arr.empty()) {
        err = "translate response has no choices";
        return false;
    }
    const JsonVal& choice = choices->arr.front();
    const JsonVal* content = nullptr;
    if (chat_endpoint) {
        const JsonVal* message = choice.get("message");
        content = message ? message->get("content") : nullptr;
    } else {
        content = choice.get("text");
    }
    if (!content || content->type != JsonVal::String) {
        err = "translate response choice has no text content";
        return false;
    }
    out = content->sval;
    trim_translation_result(out);
    return true;
}

Translator::Translator(TranslateConfig cfg) : cfg_(std::move(cfg)), client_(cfg_) {}

bool Translator::translate_markup(const std::string& text, TranslationDirection direction,
                                  std::string& out, std::string& err,
                                  bool* used_translation) const {
    out.clear();
    err.clear();
    if (used_translation) *used_translation = false;
    const auto segments = split_markup_segments(text, cfg_.translate_think);
    for (const MarkupSegment& segment : segments) {
        if (segment.protected_text()) {
            out += segment.text;
            continue;
        }

        const std::string& prose = segment.text;
        size_t first = 0;
        while (first < prose.size() && is_space(static_cast<unsigned char>(prose[first]))) ++first;
        size_t last = prose.size();
        while (last > first && is_space(static_cast<unsigned char>(prose[last - 1]))) --last;
        out += prose.substr(0, first);
        const std::string core = prose.substr(first, last - first);
        const bool needed = direction == TranslationDirection::JapaneseToEnglish
            ? text_has_japanese(core)
            : text_has_latin(core);
        if (!core.empty() && needed) {
            std::string translated;
            if (!client_.translate(core, direction, translated, err)) return false;
            if (used_translation) *used_translation = true;
            out += translated;
        } else {
            out += core;
        }
        out += prose.substr(last);
    }
    return true;
}

StreamingTranslator::StreamingTranslator(TranslateConfig cfg)
    : cfg_(std::move(cfg)), translator_(cfg_) {}

void StreamingTranslator::flush_prose(const std::string& unit, std::string& out) {
    if (unit.empty()) return;
    if (failed_) {
        out += unit;
        return;
    }
    std::string translated;
    std::string err;
    if (!translator_.translate_markup(unit, TranslationDirection::EnglishToJapanese,
                                      translated, err)) {
        failed_ = true;
        out += unit;
        if (!error_reported_) {
            std::fprintf(stderr, "[uka-translate] output translation unavailable: %s; falling back to source text\n",
                         err.c_str());
            error_reported_ = true;
        }
        return;
    }
    out += translated;
}

std::string StreamingTranslator::consume_fence_input(const std::string& input, std::string& out) {
    for (size_t i = 0; i < input.size(); ++i) {
        const char c = input[i];
        out.push_back(c);
        if (c == '\n') {
            char line_char = '`';
            size_t line_len = 0;
            if (parse_fence_line(fence_line_, line_char, line_len) &&
                line_char == fence_char_ && line_len >= fence_len_) {
                state_ = fence_return_state_;
                fence_line_.clear();
                return input.substr(i + 1);
            }
            fence_line_.clear();
        } else if (c != '\r') {
            fence_line_.push_back(c);
        }
    }
    return {};
}

std::string StreamingTranslator::consume_think_raw_input(const std::string& input, std::string& out) {
    static const std::string close_tag = "</think>";
    think_raw_buf_ += input;
    const size_t close = think_raw_buf_.find(close_tag);
    if (close == std::string::npos) {
        const size_t keep = close_tag.size() - 1;
        if (think_raw_buf_.size() > keep) {
            const size_t emit_len = think_raw_buf_.size() - keep;
            out += think_raw_buf_.substr(0, emit_len);
            think_raw_buf_.erase(0, emit_len);
        }
        return {};
    }
    const size_t emit_len = close + close_tag.size();
    out += think_raw_buf_.substr(0, emit_len);
    std::string rest = think_raw_buf_.substr(emit_len);
    think_raw_buf_.clear();
    state_ = State::Normal;
    return rest;
}

void StreamingTranslator::process_buffer(std::string& out, bool final) {
    while (!buf_.empty() && (state_ == State::Normal || state_ == State::ThinkTranslate)) {
        const std::string tag = state_ == State::Normal ? "<think>" : "</think>";
        const size_t tag_pos = buf_.find(tag);
        if (tag_pos != std::string::npos) {
            if (tag_pos > 0) flush_prose(buf_.substr(0, tag_pos), out);
            out += tag;
            buf_.erase(0, tag_pos + tag.size());
            if (state_ == State::Normal) {
                state_ = cfg_.translate_think ? State::ThinkTranslate : State::ThinkRaw;
            } else {
                state_ = State::Normal;
            }
            buf_line_start_ = false;
            return;
        }

        size_t limit = buf_.size();
        if (!final) {
            const size_t suffix = suffix_prefix_len(buf_, tag);
            if (suffix >= limit) break;
            limit -= suffix;
        }
        if (limit == 0) break;

        const size_t newline = buf_.find('\n');
        if (newline < limit) {
            const std::string line = buf_.substr(0, newline);
            char line_char = '`';
            size_t line_len = 0;
            if (buf_line_start_ && parse_fence_line(line, line_char, line_len)) {
                out += line;
                out.push_back('\n');
                buf_.erase(0, newline + 1);
                fence_return_state_ = state_;
                state_ = State::Fence;
                fence_char_ = line_char;
                fence_len_ = line_len;
                fence_line_.clear();
                buf_line_start_ = true;
                return;
            }
            flush_prose(line, out);
            out.push_back('\n');
            buf_.erase(0, newline + 1);
            buf_line_start_ = true;
            continue;
        }

        const bool possible_fence = state_ == State::Normal && buf_line_start_ &&
                                    could_be_fence_prefix(buf_.substr(0, limit));
        if (!possible_fence) {
            const size_t boundary = find_sentence_boundary(buf_, limit);
            if (boundary != std::string::npos) {
                flush_prose(buf_.substr(0, boundary + 1), out);
                buf_.erase(0, boundary + 1);
                buf_line_start_ = false;
                continue;
            }
        }

        if (!final) break;
        if (state_ == State::Normal && buf_line_start_) {
            char line_char = '`';
            size_t line_len = 0;
            if (parse_fence_line(buf_.substr(0, limit), line_char, line_len)) {
                out += buf_.substr(0, limit);
                buf_.erase(0, limit);
                break;
            }
        }
        flush_prose(buf_.substr(0, limit), out);
        buf_.erase(0, limit);
    }
}

std::string StreamingTranslator::feed(const std::string& piece) {
    std::string out;
    std::string input = piece;
    while (!input.empty()) {
        if (state_ == State::Fence) {
            input = consume_fence_input(input, out);
            continue;
        }
        if (state_ == State::ThinkRaw) {
            input = consume_think_raw_input(input, out);
            continue;
        }

        buf_ += input;
        input.clear();
        process_buffer(out, false);
        if ((state_ == State::Fence || state_ == State::ThinkRaw) && !buf_.empty()) {
            input = buf_;
            buf_.clear();
        }
    }
    if (state_ == State::Normal || state_ == State::ThinkTranslate) {
        process_buffer(out, false);
    }
    return out;
}

std::string StreamingTranslator::finish() {
    std::string out;
    if (state_ == State::ThinkRaw) {
        out += think_raw_buf_;
        think_raw_buf_.clear();
    }
    if (!buf_.empty()) {
        process_buffer(out, true);
        if (!buf_.empty()) {
            if (state_ == State::Fence || failed_) out += buf_;
            else flush_prose(buf_, out);
            buf_.clear();
        }
    }
    return out;
}

} // namespace uka
